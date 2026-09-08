import copy
from dataclasses import dataclass
from typing import Literal, Optional

import torch
from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY
from gsplat import quat_scale_to_covar_preci
from torch import Tensor, nn

from ...dataset.shims.normalize_shim import normalize_image
from ...dataset.types import BatchedExample, DataShim
from ..types import Gaussians
from .encoder import Encoder


@dataclass
class EncoderDA3SplatCfg:
    name: Literal["da3splat"]
    da3_model: str = "da3-giant"


class DepthAnything3(nn.Module):
    """Builds the Depth Anything 3 network from its bundled preset config.

    No weights are downloaded here: the released AirSplat checkpoint contains the
    complete backbone and is loaded through ``checkpointing.pretrained_model``.
    """

    def __init__(self, model_name: str = "da3-giant"):
        super().__init__()
        self.model_name = model_name
        self.config = load_config(MODEL_REGISTRY[model_name])
        self.model = create_object(self.config)


class EncoderDA3Splat(Encoder[EncoderDA3SplatCfg]):
    def __init__(self, cfg: EncoderDA3SplatCfg) -> None:
        super().__init__(cfg)
        self.full_model = DepthAnything3(cfg.da3_model)
        net = self.full_model.model

        # AirSplat keeps a frozen copy of the DA3 Gaussian head ("ref") next to the
        # fine-tuned one; both are stored in the released checkpoint.
        if getattr(net, "gs_head", None) is not None:
            net.ref_gs_head = copy.deepcopy(net.gs_head)
        else:
            print("Warning: gs_head not found in model.")
        if getattr(net, "gs_adapter", None) is not None:
            net.ref_gs_adapter = copy.deepcopy(net.gs_adapter)
        else:
            print("Warning: gs_adapter not found in model.")

        for param in self.parameters():
            param.requires_grad = False
        for param in net.gs_head.parameters():
            param.requires_grad = True

    def forward_da3(
        self,
        context: dict,
        global_step: int,
        target: Optional[dict] = None,
        reference_view: Optional[Tensor] = None,
        infer_gs: bool = True,
    ):
        device = context["image"].device
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        if target is None:  # context views only
            context_input = {
                "image": normalize_image(context["image"], mean=mean, std=std),
                "extrinsics": context["extrinsics"],
                "intrinsics": context["intrinsics"],
            }
        else:  # context + target views (target poses are predicted, then aligned)
            context_input = {
                "image": normalize_image(
                    torch.cat([context["image"], target["image"]], dim=1), mean=mean, std=std
                ),
                "extrinsics": torch.cat([context["extrinsics"], target["extrinsics"]], dim=1),
                "intrinsics": torch.cat([context["intrinsics"], target["intrinsics"]], dim=1),
            }

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            out = self.full_model.model(
                context_input["image"],
                infer_gs=infer_gs,
                use_ray_pose=True,
                v_ctx=context_input["image"].shape[1],
                reference_view=reference_view,
            )
        return out

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
        target: Optional[dict] = None,
        distill: bool = False,  # training-only flag, ignored at inference
        reference_view: Optional[Tensor] = None,
        infer_gs: bool = True,
    ):
        ret = {}
        v_ctx = context["image"].shape[1]
        da3_out = self.forward_da3(
            context, global_step, target=target, reference_view=reference_view, infer_gs=infer_gs
        )

        b, v, _, h, w = context["image"].shape
        device = context["image"].device
        center_views = torch.arange(v, device=device)[None].repeat(b, 1)

        if infer_gs:
            for key, g in (("gaussians", da3_out.gaussians), ("ref_gaussians", da3_out.ref_gaussians)):
                covariances, _ = quat_scale_to_covar_preci(
                    g.rotations, g.scales, compute_covar=True, compute_preci=False, triu=False
                )
                ret[key] = Gaussians(
                    g.means,
                    covariances,
                    g.harmonics,
                    g.opacities,
                    extra_info={"center_views": center_views},
                )

        ret["depth_da3"] = da3_out.depth
        ret["reference_view"] = da3_out.reference_view

        extrinsics = da3_out.extrinsics
        pred_w2c = torch.zeros((extrinsics.shape[0], extrinsics.shape[1], 4, 4), device=device)
        pred_w2c[:, :, :3, :4] = extrinsics
        pred_w2c[:, :, 3, 3] = 1.0
        pred_c2w = torch.inverse(pred_w2c)
        # Project rotation back onto SO(3) to remove numerical drift from the inverse.
        U, _, Vh = torch.linalg.svd(pred_c2w[:, :, :3, :3])
        pred_c2w[:, :, :3, :3] = U @ Vh

        intrinsics = da3_out.intrinsics.clone()
        intrinsics[..., 0, :] /= w
        intrinsics[..., 1, :] /= h

        ret["intrinsics"] = {"c": intrinsics[:, :v_ctx]}
        ret["extrinsics"] = {"c": pred_c2w[:, :v_ctx]}
        if target is not None:
            ret["intrinsics"]["cwt"] = intrinsics
            ret["extrinsics"]["cwt"] = pred_c2w
        return ret

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            return batch

        return data_shim

    @property
    def sampler(self):
        return None
