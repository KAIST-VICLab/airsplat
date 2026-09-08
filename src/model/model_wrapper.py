from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import moviepy.editor as mpy
import torch
import wandb
from einops import pack, rearrange, repeat, einsum
from jaxtyping import Float
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.utilities import rank_zero_only
from torch import Tensor, nn, optim
import numpy as np
import json
import os
import time
from tqdm import tqdm
import torch.nn.functional as F
import math

from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..dataset import DatasetCfg
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..misc.benchmarker import Benchmarker
from ..misc.image_io import prep_image, save_image, save_video
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.step_tracker import StepTracker
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from ..visualization.validation_in_3d import render_cameras, render_projections
from .decoder.decoder import Decoder, DepthRenderingMode, DecoderOutput
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from src.visualization.vis_depth import viz_depth_tensor
from PIL import Image
from ..misc.stablize_camera import render_stabilization_path

from ..misc.center_filter import center_filter
from .ply_export import save_gaussian_ply
# from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix

import torch.nn.functional as F
import copy

def _skew(w: torch.Tensor) -> torch.Tensor:
    """
    w: [..., 3]
    returns: [..., 3, 3]
    """
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    O = torch.zeros_like(wx)
    return torch.stack([
        torch.stack([ O, -wz,  wy], dim=-1),
        torch.stack([ wz,  O, -wx], dim=-1),
        torch.stack([-wy, wx,  O], dim=-1),
    ], dim=-2)

def so3_log(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    R: [..., 3, 3] (rotation matrix)
    returns: [..., 3] axis-angle vector (log map)
    """
    # trace-based angle
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = (tr - 1.0) * 0.5
    cos_theta = cos_theta.clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos_theta)  # [...,]

    # vee of (R - R^T) / 2
    W = 0.5 * (R - R.transpose(-1, -2))
    w = torch.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], dim=-1)  # [...,3]

    # For small angles, use first-order approx: log(R) ≈ vee(R-R^T)/2
    small = theta < 1e-4
    # scale = theta / (sin(theta))  (since w = sin(theta) * axis)
    sin_theta = torch.sin(theta).clamp_min(eps)
    scale = theta / sin_theta  # [...,]
    w_large = w * scale.unsqueeze(-1)

    w_small = w  # already ~ theta * axis when small
    return torch.where(small.unsqueeze(-1), w_small, w_large)

def so3_exp(w: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    w: [..., 3] axis-angle vector
    returns: [..., 3, 3] rotation matrix
    """
    theta = torch.linalg.norm(w, dim=-1).clamp_min(eps)  # [...,]
    k = w / theta.unsqueeze(-1)  # [...,3]
    K = _skew(k)                 # [...,3,3]

    # Rodrigues
    I = torch.eye(3, device=w.device, dtype=w.dtype).view(*([1] * (w.dim() - 1)), 3, 3)
    s = torch.sin(theta).unsqueeze(-1).unsqueeze(-1)
    c = torch.cos(theta).unsqueeze(-1).unsqueeze(-1)
    R = I + s * K + (1.0 - c) * (K @ K)

    # small angle: exp(w) ≈ I + skew(w)
    small = theta < 1e-4
    if small.any():
        W = _skew(w)
        R_small = I + W
        R = torch.where(small.unsqueeze(-1).unsqueeze(-1), R_small, R)
    return R

def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """
    T: [..., 4, 4]
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    Rt = R.transpose(-1, -2)
    tinv = -(Rt @ t)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3:4] = tinv
    out[..., 3, 3] = 1.0
    return out

def se3_mul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    A,B: [..., 4, 4]
    """
    return A @ B

def se3_log(T: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Log map for SE(3) -> se(3) twist (w, v) as 6D vector.
    T: [...,4,4]
    returns xi: [...,6] where xi=[w(3), v(3)]
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3]

    w = so3_log(R, eps=eps)  # [...,3]
    theta = torch.linalg.norm(w, dim=-1).clamp_min(eps)  # [...,]

    W = _skew(w / theta.unsqueeze(-1))  # skew of unit axis
    I = torch.eye(3, device=T.device, dtype=T.dtype).view(*([1] * (T.dim() - 2)), 3, 3)

    # Left Jacobian inverse for SO(3)
    # J^{-1} = I - 0.5*[w] + (1/theta^2)*(1 - theta*sin(theta)/(2*(1-cos(theta))))*[w]^2
    half = 0.5
    sin_t = torch.sin(theta).clamp_min(eps)
    cos_t = torch.cos(theta)
    A = (1.0 - (theta * sin_t) / (2.0 * (1.0 - cos_t).clamp_min(eps))) / (theta * theta)
    A = A.unsqueeze(-1).unsqueeze(-1)

    w_hat = _skew(w)  # [...,3,3]
    Jinv = I - half * w_hat + A * (w_hat @ w_hat)

    v = (Jinv @ t.unsqueeze(-1)).squeeze(-1)  # [...,3]
    return torch.cat([w, v], dim=-1)

def se3_exp(xi: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Exp map for se(3) -> SE(3)
    xi: [...,6] where xi=[w(3), v(3)]
    returns T: [...,4,4]
    """
    w = xi[..., :3]
    v = xi[..., 3:]

    R = so3_exp(w, eps=eps)

    theta = torch.linalg.norm(w, dim=-1).clamp_min(eps)
    I = torch.eye(3, device=xi.device, dtype=xi.dtype).view(*([1] * (xi.dim() - 1)), 3, 3)

    w_hat = _skew(w)
    w_hat2 = w_hat @ w_hat

    sin_t = torch.sin(theta).unsqueeze(-1).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1).unsqueeze(-1)
    theta2 = (theta * theta).unsqueeze(-1).unsqueeze(-1)
    theta3 = (theta * theta * theta).unsqueeze(-1).unsqueeze(-1)

    # Left Jacobian J for SO(3)
    J = I + (1.0 - cos_t) / theta2 * w_hat + (theta.unsqueeze(-1).unsqueeze(-1) - sin_t) / theta3 * w_hat2

    t = (J @ v.unsqueeze(-1)).squeeze(-1)

    T = torch.zeros(*xi.shape[:-1], 4, 4, device=xi.device, dtype=xi.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T

def estimate_x0_from_x1x2x3_se3(
    T1: torch.Tensor,   # [B, V, 4, 4]  (x1: pose from real target)
    T2: torch.Tensor,   # [B, V, 4, 4]  (x2: pose from 1st rendered target)
    T3: torch.Tensor,   # [B, V, 4, 4]  (x3: pose from 2nd rendered target)
    rho_clip: float = 0.95,
    rho_eps: float = 1e-3,
    max_gamma: float = 10.0,
    mix: float = 1.0,
) -> torch.Tensor:
    """
    Returns T0_hat: [B, V, 4, 4]
    Implements contraction-aware back-extrapolation in se(3):

      δ1 = log(T2 * inv(T1))
      δ2 = log(T3 * inv(T2))
      ρ  ≈ ||δ2|| / ||δ1||
      γ  = 1 / (ρ - 1)
      T0_hat = exp(- mix * γ * δ1) * T1

    If ρ ≈ 1, γ blows up; we clamp / stabilize.
    mix in [0,1] lets you soften the correction (mix=1 full).
    """
    # Relative motions
    dT1 = se3_mul(T2, se3_inverse(T1))  # T2 * inv(T1)
    dT2 = se3_mul(T3, se3_inverse(T2))  # T3 * inv(T2)

    xi1 = se3_log(dT1)  # [B,V,6]
    xi2 = se3_log(dT2)  # [B,V,6]

    # Use twist norms to estimate contraction ratio
    n1 = torch.linalg.norm(xi1, dim=-1).clamp_min(1e-8)  # [B,V]
    n2 = torch.linalg.norm(xi2, dim=-1)                  # [B,V]
    rho = (n2 / n1).clamp(0.0, rho_clip)                 # [B,V]

    # gamma = 1/(rho-1) is negative (since rho<1). That's OK: it back-extrapolates.
    denom = (rho - 1.0)
    # Avoid division near zero
    denom = torch.where(denom.abs() < rho_eps, denom.sign() * rho_eps, denom)
    gamma = 1.0 / denom                                  # [B,V]
    gamma = gamma.clamp(-max_gamma, max_gamma)
    gamma = torch.abs(gamma)  # use absolute value to avoid instability

    # Back-extrapolate from T1 toward T0
    xi_back = (-mix) * gamma.unsqueeze(-1) * xi1          # [B,V,6]
    T_back = se3_exp(xi_back)                              # exp(-mix*gamma*xi1)
    T0_hat = se3_mul(T_back, T1)                           # exp(...) * T1

    return T0_hat

def estimate_x0_from_x1x2_se3(
    T1: torch.Tensor,   # [B, V, 4, 4]  (x1: pose from real target)
    T2: torch.Tensor,   # [B, V, 4, 4]  (x2: pose from rendered target using x1)
    beta: float = 1.0,  # scale of backstep (beta=1 is the pure first-order assumption)
    max_step: float = 1.0,  # clamp twist magnitude for stability (in radians/meters scale)
) -> torch.Tensor:
    """
    First-order bias correction in SE(3):
      Δ = log(T2 * inv(T1))
      T0_hat = exp(-beta * clamp(Δ)) * T1

    beta=1.0 corresponds to the direct SE(3) analogue of x1 - (x2 - x1).
    max_step clamps the magnitude of Δ per view to prevent instability.
    """
    # Relative motion from T1 to T2
    dT = se3_mul(T2, se3_inverse(T1))  # T2 * inv(T1)
    xi = se3_log(dT)                   # [B, V, 6]

    # Clamp the twist norm to avoid huge jumps
    n = torch.linalg.norm(xi, dim=-1, keepdim=True).clamp_min(1e-8)  # [B,V,1]
    scale = (max_step / n).clamp_max(1.0)
    # xi_clamped = xi * scale
    xi_clamped = xi

    # Backstep from T1 toward T0
    T_back = se3_exp(-beta * xi_clamped)    # exp(-beta * Δ)
    T0_hat = se3_mul(T_back, T1)            # exp(...) * T1
    return T0_hat

def closed_form_inverse_se3(se3, R=None, T=None):
    """
    Compute the inverse of each 4x4 (or 3x4) SE3 matrix in a batch.

    If `R` and `T` are provided, they must correspond to the rotation and translation
    components of `se3`. Otherwise, they will be extracted from `se3`.

    Args:
        se3: Nx4x4 or Nx3x4 array or tensor of SE3 matrices.
        R (optional): Nx3x3 array or tensor of rotation matrices.
        T (optional): Nx3x1 array or tensor of translation vectors.

    Returns:
        Inverted SE3 matrices with the same type and device as `se3`.

    Shapes:
        se3: (N, 4, 4)
        R: (N, 3, 3)
        T: (N, 3, 1)
    """
    # Check if se3 is a numpy array or a torch tensor
    is_numpy = isinstance(se3, np.ndarray)

    # Validate shapes
    if se3.shape[-2:] != (4, 4) and se3.shape[-2:] != (3, 4):
        raise ValueError(f"se3 must be of shape (N,4,4), got {se3.shape}.")

    # Extract R and T if not provided
    if R is None:
        R = se3[:, :3, :3]  # (N,3,3)
    if T is None:
        T = se3[:, :3, 3:]  # (N,3,1)

    # Transpose R
    if is_numpy:
        # Compute the transpose of the rotation for NumPy
        R_transposed = np.transpose(R, (0, 2, 1))
        # -R^T t for NumPy
        top_right = -np.matmul(R_transposed, T)
        inverted_matrix = np.tile(np.eye(4), (len(R), 1, 1))
    else:
        R_transposed = R.transpose(1, 2)  # (N,3,3)
        top_right = -torch.bmm(R_transposed, T)  # (N,3,1)
        inverted_matrix = torch.eye(4, 4)[None].repeat(len(R), 1, 1)
        inverted_matrix = inverted_matrix.to(R.dtype).to(R.device)

    inverted_matrix[:, :3, :3] = R_transposed
    inverted_matrix[:, :3, 3:] = top_right

    return inverted_matrix

@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    lr_monodepth: float
    weight_decay: float


@dataclass
class TestCfg:
    output_path: Path
    compute_scores: bool
    save_image: bool
    save_video: bool
    eval_time_skip_steps: int
    save_gt_image: bool
    save_input_images: bool
    save_gaussian: bool
    save_depth: bool
    save_depth_concat_img: bool
    save_depth_npy: bool
    render_chunk_size: int | None
    stablize_camera: bool
    stab_camera_kernel: int
    align_pose: bool
    pose_align_steps: int
    opt_lr: float


@dataclass
class TrainCfg:
    depth_mode: DepthRenderingMode | None
    extended_visualization: bool
    print_log_every_n_steps: int
    eval_model_every_n_val: int
    eval_data_length: int
    eval_deterministic: bool
    eval_time_skip_steps: int
    eval_save_model: bool
    l1_loss: bool
    intermediate_loss_weight: float
    no_viz_video: bool
    viz_depth: bool
    forward_depth_only: bool
    train_ignore_large_loss: float
    no_log_projections: bool
    distill: bool = False


@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],  # extrinsics
        Float[Tensor, "batch view 3 3"],  # intrinsics
    ]:
        pass


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    encoder: nn.Module
    encoder_visualizer: Optional[EncoderVisualizer]
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None
    eval_data_cfg: Optional[DatasetCfg | None]

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        encoder_visualizer: Optional[EncoderVisualizer],
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
        eval_data_cfg: Optional[DatasetCfg | None] = None,
    ) -> None:
        super().__init__()
        self.strict_loading = False
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker
        self.eval_data_cfg = eval_data_cfg

        # Set up the model.
        self.encoder = encoder
        self.encoder_visualizer = encoder_visualizer
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)

        # This is used for testing.
        self.benchmarker = Benchmarker()
        self.eval_cnt = 0

        if self.test_cfg.compute_scores:
            self.test_step_outputs = {}
            self.time_skip_steps_dict = {"encoder": 0, "decoder": 0}
            self.test_step_outputs_perscene = {}
        
        self.psnr_list = []
        self.training_strategy = "scpa"

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        state = checkpoint.get("state_dict", checkpoint)
        # Drop teacher weights — teacher loads its own pretrained weights independently.
        # Removes shape mismatches when switching teacher architecture (e.g. DepthSplat → MVSplat).
        for key in [k for k in list(state.keys()) if k.startswith("encoder.teacher.")]:
            del state[key]

    def training_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        self._current_train_scenes = batch["scene"]
        b, _, _, h, w = batch["target"]["image"].shape
        v_ctx = batch["context"]["image"].shape[1]
        supervise_intermediate_depth = False

        # Run the model.
        gaussians = self.encoder(
            batch["context"], self.global_step, False, scene_names=batch["scene"], target=None, distill=(self.training_strategy == "scpa")
        )

        latent_z = None
        ref_gaussians = None
        if isinstance(gaussians, dict):
            encoder_output = gaussians
            ref_gaussians = gaussians.get("ref_gaussians")
            gaussians = gaussians["gaussians"]

        if self.training_strategy == "context": # target is also context
            batch["target"] = copy.deepcopy(batch["context"])
            batch['target']['intrinsics'] = encoder_output['intrinsics']['c']
            batch['target']['extrinsics'] = encoder_output['extrinsics']['c']
            output_first = None
            # all_index = torch.arange(v_ctx, device=self.device)
            # test_index = all_index[1:-1:2]
            # test_mask = torch.isin(all_index, test_index)
            # using_mask = torch.isin(all_index, test_index, invert=True)
            # # gather the gs at the using index
            # gaussians = Gaussians(
            #         rearrange(
            #             rearrange(gaussians.means, "b (n r srf spp) xyz -> b n r srf spp xyz", b=b,n=v_ctx,srf=h,spp=w)[:,using_mask],
            #             "b n r srf spp xyz -> b (n r srf spp) xyz",
            #         ),
            #         rearrange(
            #             rearrange(gaussians.covariances, "b (n r srf spp) i j -> b n r srf spp i j", b=b,n=v_ctx,srf=h,spp=w)[:,using_mask],
            #             "b n r srf spp i j -> b (n r srf spp) i j",
            #         ),
            #         rearrange(
            #             rearrange(gaussians.harmonics, "b (n r srf spp) c d_sh -> b n r srf spp c d_sh", b=b,n=v_ctx,srf=h,spp=w)[:,using_mask],
            #             "b n r srf spp c d_sh -> b (n r srf spp) c d_sh",
            #         ),
            #         rearrange(
            #             rearrange(gaussians.opacities, "b (n r srf spp) -> b n r srf spp", b=b,n=v_ctx,srf=h,spp=w)[:,using_mask],
            #             "b n r srf spp -> b (n r srf spp)",
            #         ),
            #         extra_info=gaussians.extra_info,
            #     )

            # for k, value in batch['target'].items():
            #     batch['target'][k] =  value[:,test_mask]

        else:
            # scpa and context-target compute pose
            reference_view = encoder_output["reference_view"] if "reference_view" in encoder_output else None
            with torch.no_grad():
                encoder_output_all = self.encoder(                
                        batch["context"],
                        self.global_step,
                        deterministic=False,
                        scene_names=batch["scene"], 
                        target=batch["target"],
                        reference_view=reference_view,
                        infer_gs=False,)

            if self.training_strategy == "scpa": # refine pose with scpa            
                if ref_gaussians is None:
                    raise RuntimeError(
                        "SCPA training requires encoder_output['ref_gaussians'], but "
                        "the encoder did not return a frozen reference Gaussian group."
                    )
                with torch.no_grad():
                    output_first = self.decoder.forward(
                        ref_gaussians,
                        # gaussians,
                        encoder_output_all['extrinsics']['cwt'][:,v_ctx:],
                        encoder_output_all['intrinsics']['cwt'][:,v_ctx:],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                        depth_mode=self.train_cfg.depth_mode,
                    )
                
                    proxy_target = copy.deepcopy(batch["target"])
                    proxy_target["image"] = output_first.color.clone().detach()

                    encoder_output_all_refine = self.encoder(                
                            batch["context"],
                            self.global_step,
                            deterministic=False,
                            scene_names=batch["scene"], 
                            target=proxy_target,
                            reference_view=reference_view,
                            infer_gs=False,)
                    
                    corrected_extrinsics_first = estimate_x0_from_x1x2_se3(
                        encoder_output_all['extrinsics']['cwt'][:,v_ctx:], 
                        encoder_output_all_refine['extrinsics']['cwt'][:,v_ctx:]
                        )

                batch['target']['intrinsics'] = encoder_output_all['intrinsics']['cwt'][:,v_ctx:]
                batch['target']['extrinsics'] = corrected_extrinsics_first
            
                output_first = self.decoder.forward(
                    gaussians,
                    encoder_output_all['extrinsics']['cwt'][:,v_ctx:].detach(),
                    encoder_output_all['intrinsics']['cwt'][:,v_ctx:].detach(),
                    batch["target"]["near"],
                    batch["target"]["far"],
                    (h, w),
                    depth_mode=self.train_cfg.depth_mode,
                )
            else:
                batch['target']['intrinsics'] = encoder_output_all['intrinsics']['cwt'][:,v_ctx:]
                batch['target']['extrinsics'] = encoder_output_all['extrinsics']['cwt'][:,v_ctx:]
                output_first = None


        output = self.decoder.forward(
            gaussians,
            batch['target']['extrinsics'],
            batch['target']['intrinsics'],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
            depth_mode="depth",
        )

        # Compute metrics.
        target_gt = batch["target"]["image"]
        psnr_probabilistic = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
        )
        self.log("train/psnr", psnr_probabilistic.mean())
        self.psnr_list.append(psnr_probabilistic.mean())
        if self.training_strategy == "scpa":
            da3_psnr_probabilistic = compute_psnr(
                rearrange(target_gt, "b v c h w -> (b v) c h w"),
                rearrange(output_first.color, "b v c h w -> (b v) c h w"),
            )
            if self.global_rank == 0:
                print("PSNR --> DA3: {} / Corr: {} / Mean: {}".format(
                    da3_psnr_probabilistic.mean(), psnr_probabilistic.mean(), torch.tensor(self.psnr_list).mean()))

        # Calculate the number of Gaussian points
        num_gaussians = gaussians.means.size(1)
        self.log("train/num_gaussians", num_gaussians)

        # Compute and log loss.
        total_loss = 0

        valid_depth_mask = None

        for loss_fn in self.losses:
            if loss_fn.name == "mse":
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    l1_loss=self.train_cfg.l1_loss,
                    clamp_large_error=self.train_cfg.train_ignore_large_loss,
                    valid_depth_mask=valid_depth_mask,
                    predictions_first=output_first,
                    # predictions_first=None,
                )
                    
            elif loss_fn.name == "ib":
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    latent_z=latent_z,
                )
            elif loss_fn.name == "c3d":
                loss = loss_fn.forward(
                    encoder_output,
                    batch,
                    gaussians,
                    output,
                    decoder=self.decoder,
                )
            elif loss_fn.name == "entropy":
                loss = loss_fn.forward(
                    gaussians,
                )
            else:
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    valid_depth_mask=valid_depth_mask,
                    predictions_first=output_first,
                    # predictions_first=None,
                )
            self.log(f"loss/{loss_fn.name}", loss)
            total_loss = total_loss + loss



        # if self.global_rank == 0 and self.global_step % 1000 == 0:
        #     for index in range(output.color.shape[1]):
        #         color = output.color[0][index]
        #         self.save_output(color, "color", index)

        #         color = output_first.color[0][index]
        #         self.save_output(color, "color_da3", index)
            
        #         color_gt = target_gt[0][index]
        #         self.save_output(color_gt, "color_gt", index)

                # gs_depth = output.depth[0][index].cpu().detach()
                # depth_viz = viz_depth_tensor(
                #     1.0 / gs_depth, return_numpy=False
                # ).float() / 255

                # self.save_output(depth_viz, "depth_gs", index)

                # da3_depth_ctx = encoder_output_all["depth_da3"][0][v_ctx+index].cpu().detach()
                # depth_viz = viz_depth_tensor(
                #     1.0 / da3_depth_ctx, return_numpy=False
                # ).float() / 255
                # self.save_output(depth_viz, "depth_da3", index)

        # color loss on intermediate output
        if supervise_intermediate_depth:
            for loss_fn in self.losses:
                if output_intermediate.color.size(0) != batch_size:
                    assert output_intermediate.color.size(0) % batch_size == 0
                    num_intermediate = output_intermediate.color.size(0) // batch_size
                    intermediate_loss = 0
                    for i in range(num_intermediate):
                        curr_output = DecoderOutput(
                            color=output_intermediate.color[
                                (batch_size * i) : (batch_size * (i + 1))
                            ],
                            depth=(
                                output_intermediate.depth[
                                    (batch_size * i) : (batch_size * (i + 1))
                                ]
                                if output_intermediate.depth is not None
                                else None
                            ),
                        )
                        curr_loss_weight = self.train_cfg.intermediate_loss_weight ** (
                            num_intermediate - i
                        )

                        if loss_fn.name == "mse":
                            loss = loss_fn.forward(
                                curr_output,
                                batch,
                                gaussians,
                                self.global_step,
                                l1_loss=self.train_cfg.l1_loss,
                                clamp_large_error=self.train_cfg.train_ignore_large_loss,
                                valid_depth_mask=valid_depth_mask,
                            )
                        else:
                            loss = loss_fn.forward(
                                curr_output,
                                batch,
                                gaussians,
                                self.global_step,
                                valid_depth_mask=valid_depth_mask,
                            )

                        intermediate_loss = intermediate_loss + curr_loss_weight * loss

                    self.log(f"loss/{loss_fn.name}_intermediate", intermediate_loss)
                    total_loss = total_loss + intermediate_loss
                else:
                    if loss_fn.name == "mse":
                        loss = loss_fn.forward(
                            output_intermediate,
                            batch,
                            gaussians,
                            self.global_step,
                            l1_loss=self.train_cfg.l1_loss,
                            clamp_large_error=self.train_cfg.train_ignore_large_loss,
                            valid_depth_mask=valid_depth_mask,
                        )
                    else:
                        loss = loss_fn.forward(
                            output_intermediate,
                            batch,
                            gaussians,
                            self.global_step,
                            valid_depth_mask=valid_depth_mask,
                        )
                    self.log(f"loss/{loss_fn.name}_intermediate", loss)
                    total_loss = (
                        total_loss + self.train_cfg.intermediate_loss_weight * loss
                    )

        self.log("loss/total", total_loss)

        # unused_params = []
        # for name, param in self.encoder.named_parameters():
        #     if param.requires_grad and param.grad is None:
        #         unused_params.append(name)
        # if unused_params and self.global_rank == 0:
        #     print(f"Found {len(unused_params)} unused parameters:")
        #     for name in unused_params:
        #         print(f"  - {name}")
        #     print("-------------------")

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            print(
                f"train step {self.global_step}; "
                f"scene = {[x for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"target = {batch['target']['index'].tolist()}; "
                f"bound = [{batch['context']['near'].detach().cpu().numpy().mean()} "
                f"{batch['context']['far'].detach().cpu().numpy().mean()}]; "
                f"loss = {total_loss:.6f};"
                f"psnr = {psnr_probabilistic.mean():.6f}"
            )
        self.log("info/near", batch["context"]["near"].detach().cpu().numpy().mean())
        self.log("info/far", batch["context"]["far"].detach().cpu().numpy().mean())
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        if self.global_step == 5 and self.global_rank == 0:
            os.system("nvidia-smi")

        # ignore bad samples
        if self.train_cfg.train_ignore_large_loss > 0:
            if total_loss > self.train_cfg.train_ignore_large_loss:
                print("ignore bad sample")
                return 0.0 * total_loss

        self.update_ema_variables()

        return total_loss

    def save_output(self, output, dir_name, index):
        save_image(
            output,
            self.train_cfg.output_dir
            / "train"
            / str(self.global_step)
            / f"{dir_name}/{index:0>6}_{dir_name}.png",
        )
    
    def depth_pearson_loss(self, pred, target, eps=1e-8):
        b, v, h, w = pred.shape
        pred = pred.view(b * v, -1)
        target = target.view(b * v, -1)

        # 2. Mean subtraction (Centering)
        mu_pred = pred.mean(dim=1, keepdim=True)
        mu_target = target.mean(dim=1, keepdim=True)
        
        diff_pred = pred - mu_pred
        diff_target = target - mu_target

        # 3. Covariance & Standard Deviation
        # E[(X-muX)(Y-muY)] / (sigmaX * sigmaY)
        cov = (diff_pred * diff_target).mean(dim=1, keepdim=True)
        
        var_pred = (diff_pred**2).mean(dim=1, keepdim=True)
        var_target = (diff_target**2).mean(dim=1, keepdim=True)
        
        std_pred = torch.sqrt(var_pred + eps)
        std_target = torch.sqrt(var_target + eps)

        # 4. Pearson Correlation Coefficient (rho)
        corr = cov / (std_pred * std_target + eps)

        # 5. Loss = 1 - rho
        # 상관관계가 1(완전 일치)일 때 Loss는 0이 됩니다.
        loss = 1.0 - corr
        
        return loss.mean()

    def depth_scale_invariant(self, pred, target, eps=1e-8):
        log_pred = torch.log(pred + eps)
        log_target = torch.log(target + eps)

        b, v, h, w = pred.shape
        d = log_pred.view(b * v, -1) - log_target.view(b * v, -1)

        term1 = (d**2).mean(dim=1)
        term2 = (d.mean(dim=1))**2
        
        loss = term1 - term2
        
        return loss.mean()

    @torch.no_grad()
    def update_ema_variables(self):
        ema_decay = 0.999
        full = self.encoder.full_model

        # Collect (ref_module, trainable_module) pairs. DA3 nests heads under
        # full_model.model.{gs_head, gs_adapter}; WM puts them at
        # full_model.gs_head and full_model.gs_renderer.gs_head.
        pairs = []
        if hasattr(full, "model") and hasattr(full.model, "gs_head"):
            net = full.model
            if hasattr(net, "ref_gs_head"):
                pairs.append((net.ref_gs_head, net.gs_head))
            if hasattr(net, "ref_gs_adapter") and hasattr(net, "gs_adapter"):
                pairs.append((net.ref_gs_adapter, net.gs_adapter))
        else:
            # WM: gs_head at model root + gs_renderer.gs_head
            if hasattr(full, "ref_gs_head") and hasattr(full, "gs_head"):
                pairs.append((full.ref_gs_head, full.gs_head))
            if (hasattr(full, "gs_renderer")
                    and hasattr(full.gs_renderer, "ref_gs_head")
                    and hasattr(full.gs_renderer, "gs_head")):
                pairs.append((full.gs_renderer.ref_gs_head, full.gs_renderer.gs_head))
            # SPFSplat: center heads (downstream_head1/2) + GS param heads
            if hasattr(full, "ref_downstream_head1") and hasattr(full, "downstream_head1"):
                pairs.append((full.ref_downstream_head1, full.downstream_head1))
            if hasattr(full, "ref_downstream_head2") and hasattr(full, "downstream_head2"):
                pairs.append((full.ref_downstream_head2, full.downstream_head2))
            if hasattr(full, "ref_gaussian_param_head") and hasattr(full, "gaussian_param_head"):
                pairs.append((full.ref_gaussian_param_head, full.gaussian_param_head))
            if hasattr(full, "ref_gaussian_param_head2") and hasattr(full, "gaussian_param_head2"):
                pairs.append((full.ref_gaussian_param_head2, full.gaussian_param_head2))

        for ref_mod, trn_mod in pairs:
            for ema_p, model_p in zip(ref_mod.parameters(), trn_mod.parameters()):
                ema_p.data.mul_(ema_decay).add_(model_p.data, alpha=1 - ema_decay)

    def test_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape
        v_cxt = batch["context"]["image"].shape[1]
        assert b == 1

        scene = batch["scene"][0]
        print(f"[test_step] scene={scene} context_views={v_cxt} target_views={v}")

        pred_depths = None

        # if batch["scene"][0] != '0a485338bbdaf19ba9090b874bb36ef0599a9c9a475a382c22903cf5981c6ea6':
        #     return

        # save input views for visualization
        if self.test_cfg.save_input_images:
            (scene,) = batch["scene"]
            self.test_cfg.output_path = os.path.join(get_cfg()["output_dir"], "test")
            path = Path(get_cfg()["output_dir"])

            input_images = batch["context"]["image"][0]  # [V, 3, H, W]
            index = batch["context"]["index"][0]
            for idx, color in zip(index, input_images):
                save_image(color, path / scene / f"input/{idx:0>6}.png")

        # save depth vis
        if self.test_cfg.save_depth or self.test_cfg.save_gaussian:
            visualization_dump = {}
        else:
            visualization_dump = None

        per_view_align = True
        if per_view_align:
            pred_color = []
            for target_view in range(v):
                target_data = {
                    "image": batch["target"]["image"][:, target_view : target_view + 1],
                    "intrinsics": batch["target"]["intrinsics"][
                        :, target_view : target_view + 1
                    ],
                    "extrinsics": batch["target"]["extrinsics"][
                        :, target_view : target_view + 1
                    ],
                    "near": batch["target"]["near"][:, target_view : target_view + 1],
                    "far": batch["target"]["far"][:, target_view : target_view + 1],
                }
                encoder_output_all = self.encoder(
                    batch["context"],
                    self.global_step,
                    deterministic=False,
                    visualization_dump=visualization_dump,
                    target=target_data,
                )

                # Render Gaussians.
                with self.benchmarker.time("encoder"):
                    gaussians = self.encoder(
                        batch["context"],
                        self.global_step,
                        deterministic=False,
                        visualization_dump=visualization_dump,
                    )

                    if "intrinsics" in gaussians:
                        pred_extrinsics_cwt = encoder_output_all["extrinsics"]["cwt"]
                        pred_intrinsics_cwt = encoder_output_all["intrinsics"]["cwt"]
                        target_intrinsics = pred_intrinsics_cwt[:, v_cxt:]

                        pred_context_pose = gaussians["extrinsics"]["c"]
                        pred_all_c2w = pred_extrinsics_cwt
                        pred_context_c2w = pred_all_c2w[:, :v_cxt]
                        pred_target_c2w = pred_all_c2w[:, v_cxt:]
                        all_to_context_transform = pred_context_pose[:, :1].matmul(
                            closed_form_inverse_se3(pred_context_c2w[0, :1])[None]
                        )
                        target_c2w_init = all_to_context_transform.matmul(
                            pred_target_c2w
                        )

                    if isinstance(gaussians, dict):
                        # pred_depths = gaussians["depths"]
                        if "depth" in batch["context"]:
                            depth_gt = batch["context"]["depth"]
                        ref_gaussians = gaussians["ref_gaussians"]
                        gaussians = gaussians["gaussians"]

                with self.benchmarker.time("decoder", num_calls=v):
                    output, updated_extrinsics = self.test_step_align(
                        target_data,
                        gaussians,
                        target_intrinsics,
                        initial_extrinsics=target_c2w_init,
                    )
                pred_color.append(output.color)
            output.color = torch.cat(pred_color, dim=1)
        else:
            encoder_output_all = self.encoder(
                batch["context"],
                self.global_step,
                deterministic=False,
                visualization_dump=visualization_dump,
                target=batch["target"],
            )

            # Render Gaussians.
            with self.benchmarker.time("encoder"):
                gaussians = self.encoder(
                    batch["context"],
                    self.global_step,
                    deterministic=False,
                    visualization_dump=visualization_dump,
                )
                reference_view = (
                    gaussians["reference_view"]
                    if "reference_view" in gaussians
                    else None
                )

                # encoder_output_all = self.encoder(
                #     batch["context"],
                #     self.global_step,
                #     deterministic=False,
                #     visualization_dump=visualization_dump,
                #     target=batch["target"],
                #     reference_view=reference_view,
                #     )

                if "intrinsics" in gaussians:
                    pred_extrinsics_cwt = encoder_output_all["extrinsics"]["cwt"]
                    pred_intrinsics_cwt = encoder_output_all["intrinsics"]["cwt"]
                    target_intrinsics = pred_intrinsics_cwt[:, v_cxt:]

                    pred_context_pose = gaussians["extrinsics"]["c"]
                    pred_all_c2w = pred_extrinsics_cwt
                    pred_context_c2w = pred_all_c2w[:, :v_cxt]
                    pred_target_c2w = pred_all_c2w[:, v_cxt:]
                    all_to_context_transform = pred_context_pose[:, :1].matmul(
                        closed_form_inverse_se3(pred_context_c2w[0, :1])[None]
                    )
                    target_c2w_init = all_to_context_transform.matmul(pred_target_c2w)

                    # batch['target']['intrinsics'] = gaussians['intrinsics']['c']
                    # batch['target']['extrinsics'] = gaussians['extrinsics']['c']

                    batch["target"]["intrinsics"] = target_intrinsics
                    batch["target"]["extrinsics"] = target_c2w_init

                if isinstance(gaussians, dict):
                    # pred_depths = gaussians["depths"]
                    if "depth" in batch["context"]:
                        depth_gt = batch["context"]["depth"]
                    ref_gaussians = gaussians["ref_gaussians"]
                    gaussians = gaussians["gaussians"]

                center_views = gaussians.extra_info["center_views"]

            # save gaussians
            if self.test_cfg.save_gaussian:
                scene = batch["scene"][0]
                extrinsics = center_filter(batch["context"]["extrinsics"], center_views)
                save_path = (
                    Path(get_cfg()["output_dir"]) / "gaussians" / (scene + ".ply")
                )
                v_in = (
                    center_views.shape[1]
                    if center_views is not None
                    else batch["context"]["image"].shape[1]
                )
                save_gaussian_ply(
                    gaussians, visualization_dump, extrinsics, save_path, v_in, h, w
                )

            if not self.train_cfg.forward_depth_only:
                with self.benchmarker.time("decoder", num_calls=v):
                    camera_poses = batch["target"]["extrinsics"]

                    if self.test_cfg.stablize_camera:
                        stable_poses = render_stabilization_path(
                            camera_poses[0].detach().cpu().numpy(),
                            k_size=self.test_cfg.stab_camera_kernel,
                        )

                        stable_poses = list(
                            map(
                                lambda x: np.concatenate(
                                    (x, np.array([[0.0, 0.0, 0.0, 1.0]])), axis=0
                                ),
                                stable_poses,
                            )
                        )
                        stable_poses = torch.from_numpy(
                            np.stack(stable_poses, axis=0)
                        ).to(camera_poses)
                        camera_poses = stable_poses.unsqueeze(0)

                    if self.test_cfg.render_chunk_size is not None:
                        chunk_size = self.test_cfg.render_chunk_size
                        num_chunks = math.ceil(camera_poses.shape[1] / chunk_size)

                        output = None
                        for i in range(num_chunks):
                            start = chunk_size * i
                            end = chunk_size * (i + 1)

                            render_intrinsics = batch["target"]["intrinsics"]
                            render_near = batch["target"]["near"]
                            render_far = batch["target"]["far"]

                            curr_output = self.decoder.forward(
                                gaussians,
                                camera_poses[:, start:end],
                                render_intrinsics[:, start:end],
                                render_near[:, start:end],
                                render_far[:, start:end],
                                (h, w),
                                depth_mode=None,
                            )

                            if i == 0:
                                output = curr_output
                            else:
                                # ignore depth
                                output.color = torch.cat(
                                    (output.color, curr_output.color), dim=1
                                )

                    else:
                        output = self.decoder.forward(
                            gaussians,
                            camera_poses,
                            batch["target"]["intrinsics"],
                            batch["target"]["near"],
                            batch["target"]["far"],
                            (h, w),
                            depth_mode=None,
                        )

                        output, updated_extrinsics = self.test_step_align(
                            batch["target"],
                            gaussians,
                            target_intrinsics,
                            initial_extrinsics=camera_poses,
                        )
                        # output, output_first = self.test_step_pose_corr(batch, gaussians, ref_gaussians, encoder_output_all, reference_view, h, w, v_cxt)

        (scene,) = batch["scene"]
        self.test_cfg.output_path = os.path.join(get_cfg()["output_dir"], "test")
        path = Path(get_cfg()["output_dir"])

        # save depth
        if self.test_cfg.save_depth:
            if self.train_cfg.forward_depth_only:
                depth = pred_depths[0].cpu().detach()  # [V, H, W]
            else:
                depth = (
                    visualization_dump["depth"][0, :, :, :, 0, 0].cpu().detach()
                )  # [V, H, W]

            # index = batch["context"]["index"][0]
            index = center_filter(batch["context"]["index"], center_views)[0]

            if self.test_cfg.save_depth_concat_img:
                # concat (img0, img1, depth0, depth1)
                # image = batch['context']['image'][0]  # [V, 3, H, W] in [0,1]
                image = center_filter(batch["context"]["image"], center_views)[
                    0
                ]  # [V, 3, H, W] in [0,1]
                image = rearrange(image, "b c h w -> h (b w) c")  # [H, VW, 3]
                image_concat = (image.detach().cpu().numpy() * 255).astype(
                    np.uint8
                )  # [H, VW, 3]

                depth_concat = []

            for idx, depth_i in zip(index, depth):
                depth_viz = viz_depth_tensor(
                    1.0 / depth_i, return_numpy=True
                )  # [H, W, 3]

                if self.test_cfg.save_depth_concat_img:
                    depth_concat.append(depth_viz)
                else:
                    save_path = path / scene / f"{idx:0>6}.png"
                    save_dir = os.path.dirname(save_path)
                    os.makedirs(save_dir, exist_ok=True)
                    Image.fromarray(depth_viz).save(save_path)

                # save depth as npy
                if self.test_cfg.save_depth_npy:
                    depth_npy = depth_i.deach().cpu().numpy()
                    save_path = path / scene / f"{idx:0>6}.npy"
                    np.save(save_path, depth_npy)

            if self.test_cfg.save_depth_concat_img:
                depth_concat = np.concatenate(depth_concat, axis=1)  # [H, VW, 3]
                concat = np.concatenate(
                    (image_concat, depth_concat), axis=0
                )  # [2H, VW, 3]

                save_path = path / f"{scene}.png"
                path.mkdir(parents=True, exist_ok=True)
                Image.fromarray(concat).save(save_path)

            if self.train_cfg.forward_depth_only:
                return

        images_prob = output.color[0]
        rgb_gt = batch["target"]["image"][0]

        # Save images.
        if self.test_cfg.save_image:
            if self.test_cfg.save_gt_image:
                for index, color, gt in zip(
                    batch["target"]["index"][0], images_prob, rgb_gt
                ):
                    save_image(color, path / scene / f"color/{index:0>6}.png")
                    save_image(gt, path / scene / f"gt/{index:0>6}_gt.png")
            else:
                for index, color in zip(batch["target"]["index"][0], images_prob):
                    save_image(color, path / scene / f"color/{index:0>6}.png")

        # save video
        if self.test_cfg.save_video:
            frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
            save_video(
                [a for a in images_prob],
                path / "video" / f"{scene}_frame_{frame_str}.mp4",
            )

        # compute scores
        if self.test_cfg.compute_scores:
            if batch_idx < self.test_cfg.eval_time_skip_steps:
                self.time_skip_steps_dict["encoder"] += 1
                self.time_skip_steps_dict["decoder"] += v

            if not self.train_cfg.forward_depth_only:
                rgb = images_prob

                if f"psnr" not in self.test_step_outputs:
                    self.test_step_outputs[f"psnr"] = []
                if f"ssim" not in self.test_step_outputs:
                    self.test_step_outputs[f"ssim"] = []
                if f"lpips" not in self.test_step_outputs:
                    self.test_step_outputs[f"lpips"] = []

                self.test_step_outputs[f"psnr"].append(
                    compute_psnr(rgb_gt, rgb).mean().item()
                )
                self.test_step_outputs[f"ssim"].append(
                    compute_ssim(rgb_gt, rgb).mean().item()
                )
                self.test_step_outputs[f"lpips"].append(
                    compute_lpips(rgb_gt, rgb).mean().item()
                )

                self.test_step_outputs_perscene[scene] = []
                self.test_step_outputs_perscene[scene] += [
                    self.test_step_outputs[f"psnr"][-1],
                    self.test_step_outputs[f"ssim"][-1],
                    self.test_step_outputs[f"lpips"][-1],
                ]
                print(
                    self.test_step_outputs[f"psnr"][-1],
                    self.test_step_outputs[f"ssim"][-1],
                    self.test_step_outputs[f"lpips"][-1],
                )

    def test_step_pose_corr(self, batch, gaussians, ref_gaussians, encoder_output_all, reference_view, h, w, v_ctx):

        with torch.no_grad():
            output_first = self.decoder.forward(
                ref_gaussians,
                encoder_output_all['extrinsics']['cwt'][:,v_ctx:],
                encoder_output_all['intrinsics']['cwt'][:,v_ctx:],
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
                depth_mode=self.train_cfg.depth_mode,
            )
        
            proxy_target = copy.deepcopy(batch["target"])
            proxy_target["image"] = output_first.color.clone().detach()

            encoder_output_all_refine = self.encoder(                
                    batch["context"],
                    self.global_step,
                    deterministic=False,
                    scene_names=batch["scene"], 
                    target=proxy_target,
                    reference_view=reference_view,
                    infer_gs=False,)
            
            corrected_extrinsics_first = estimate_x0_from_x1x2_se3(
                encoder_output_all['extrinsics']['cwt'][:,v_ctx:], 
                encoder_output_all_refine['extrinsics']['cwt'][:,v_ctx:]
                )

        batch['target']['intrinsics'] = encoder_output_all['intrinsics']['cwt'][:,v_ctx:] #! DONT CORRECT INTRINSICS WHY????
        batch['target']['extrinsics'] = corrected_extrinsics_first
        print(corrected_extrinsics_first[..., :3, 3].norm())

        output = self.decoder.forward(
            gaussians,
            batch['target']['extrinsics'],
            batch['target']['intrinsics'],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )
        return output, output_first

    def test_step_align(self, target, gaussians, intrinsics, initial_extrinsics=None):
        self.encoder.eval()
        # freeze all parameters
        for param in self.encoder.parameters():
            param.requires_grad = False

        b, v, _, h, w = target["image"].shape
        device = target["image"].device
        with torch.set_grad_enabled(True):
            if initial_extrinsics is not None:
                extrinsics = nn.Parameter(initial_extrinsics)
            else:
                extrinsics = nn.Parameter(target["extrinsics"])

            opt_params = []
            opt_params.append(
                {
                    "params": [extrinsics],
                    "lr": self.test_cfg.opt_lr,
                }
            )

            pose_optimizer = torch.optim.Adam(opt_params)

            # with self.benchmarker.time("optimize"):
            for i in range(self.test_cfg.pose_align_steps):
                pose_optimizer.zero_grad()

                output = self.decoder.forward(
                    gaussians,
                    extrinsics,
                    intrinsics,
                    target["near"],
                    target["far"],
                    (h, w)
                )

                # Compute and log loss.
                total_loss = 0
                for loss_fn in self.losses:
                    if loss_fn.name in ["mse", "lpips"]:
                        if loss_fn.name == "mse":
                            loss = loss_fn.forward(
                                output,
                                {'target':target},
                                gaussians,
                                self.global_step,
                                l1_loss=self.train_cfg.l1_loss,
                                clamp_large_error=self.train_cfg.train_ignore_large_loss,
                                valid_depth_mask=None,
                            )
                        else:
                            loss = loss_fn.forward(
                                output,
                                {'target':target},
                                gaussians,
                                self.global_step,
                                valid_depth_mask=None,
                            )
                        total_loss = total_loss + loss

                total_loss.backward()

                if (i == 0) or (i % 50 == 0) or (i == self.test_cfg.pose_align_steps - 1):
                    print(i, total_loss.item())

                pose_optimizer.step()

        return output, extrinsics        
        
                
    def on_test_end(self) -> None:
        out_dir = Path(self.test_cfg.output_path)
        saved_scores = {}
        print("TEST FINISHED, result path: ", out_dir)
        print("Memory usage: ", torch.cuda.memory_stats()["allocated_bytes.all.peak"])
        if self.test_cfg.compute_scores:
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.dump(out_dir / "benchmark.json")

            with (out_dir  / f"scores_all.json").open("w") as f:
                json.dump(self.test_step_outputs_perscene, f, indent=2)

            for metric_name, metric_scores in self.test_step_outputs.items():
                avg_scores = sum(metric_scores) / len(metric_scores)
                saved_scores[metric_name] = avg_scores
                print(metric_name, avg_scores)
                with (out_dir / f"scores_{metric_name}_all.json").open("w") as f:
                    json.dump(metric_scores, f)
                metric_scores.clear()

            for tag, times in self.benchmarker.execution_times.items():
                times = times[int(self.time_skip_steps_dict[tag]) :]
                saved_scores[tag] = [len(times), np.mean(times)]
                print(
                    f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call"
                )
                self.time_skip_steps_dict[tag] = 0

            with (out_dir / f"scores_all_avg.json").open("w") as f:
                json.dump(saved_scores, f)
            self.benchmarker.clear_history()
        else:
            self.benchmarker.dump(out_dir / "benchmark.json")
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.summarize()

    @rank_zero_only
    def validation_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)

        if self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {[a[:20] for a in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}"
            )

        # Render Gaussians.
        b, _, _, h, w = batch["target"]["image"].shape
        v_ctx = batch["context"]["image"].shape[1]
        assert b == 1
        gaussians_softmax = self.encoder(
            batch["context"],
            self.global_step,
            deterministic=False,
            target=batch["target"],
        )
        center_views = gaussians_softmax["gaussians"].extra_info["center_views"]

        if 'intrinsics' in gaussians_softmax:
            batch['target']['intrinsics'] = gaussians_softmax['intrinsics']['cwt'][:,v_ctx:]
            batch['target']['extrinsics'] = gaussians_softmax['extrinsics']['cwt'][:,v_ctx:]
            # batch['target']['image'] = batch['context']['image'] # ! no mem so just train context to test
            # batch["target"]["near"] = batch["context"]["near"]
            # batch["target"]["far"] = batch["context"]["far"]

        pred_depths = None

        if isinstance(gaussians_softmax, dict):
            # pred_depths = gaussians_softmax["depths"]
            if "depth" in batch["context"]:
                depth_gt = batch["context"]["depth"]  # [B, V, H, W]
            gaussians_softmax = gaussians_softmax["gaussians"]

        if not self.train_cfg.forward_depth_only:
            output_softmax = self.decoder.forward(
                gaussians_softmax,
                batch["target"]["extrinsics"],
                batch["target"]["intrinsics"],
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
            )
            rgb_softmax = output_softmax.color[0]

            # Compute validation metrics.
            rgb_gt = batch["target"]["image"][0]
            for tag, rgb in zip(("val",), (rgb_softmax,)):
                psnr = compute_psnr(rgb_gt, rgb).mean()
                self.log(f"val/psnr_{tag}", psnr)
                lpips = compute_lpips(rgb_gt, rgb).mean()
                self.log(f"val/lpips_{tag}", lpips)
                ssim = compute_ssim(rgb_gt, rgb).mean()
                self.log(f"val/ssim_{tag}", ssim)

        # viz depth
        if pred_depths is not None:
            # only visualize predicted depth
            pred_depths = pred_depths[0]  # [V, H, W]

            # gaussian downsample
            if pred_depths.shape[1:] != batch["context"]["image"].shape[-2:]:
                pred_depths = F.interpolate(
                    pred_depths.unsqueeze(1),
                    size=batch["context"]["image"].shape[-2:],
                    mode="bilinear",
                    align_corners=True,
                ).squeeze(1)

            inverse_depth_pred = 1.0 / pred_depths

            concat = []
            for i in range(inverse_depth_pred.size(0)):
                concat.append(inverse_depth_pred[i])

            concat = torch.cat(concat, dim=1)  # [H, W*N]

            depth_viz = viz_depth_tensor(concat.cpu().detach())  # [3, H, W*N]

            # also concat images
            input_images = center_filter(batch["context"]["image"], center_views)[0]
            # input_images = batch["context"]["image"][0]  # [N, 3, H, W]
            concat_img = [img for img in input_images]
            concat_img = torch.cat(concat_img, dim=-1) * 255  # [3, H, W*N]

            concat = torch.cat(
                (concat_img.cpu().detach(), depth_viz), dim=1
            )  # [3, H*2, W*N]

            self.logger.log_image(
                "depth",
                [concat],
                step=self.global_step,
                caption=batch["scene"],
            )

        if not self.train_cfg.forward_depth_only:
            # Construct comparison image.
            comparison = hcat(
                add_label(vcat(*batch["context"]["image"][0]), "Context"),
                add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
                add_label(vcat(*rgb_softmax), "Target (Prediction)"),
            )
            self.logger.log_image(
                "comparison",
                [prep_image(add_border(comparison))],
                step=self.global_step,
                caption=batch["scene"],
            )

            if not self.train_cfg.no_log_projections:
                # Render projections and construct projection image.
                projections = hcat(
                    *render_projections(
                        gaussians_softmax,
                        256,
                        extra_label="(Prediction)",
                    )[0]
                )
                self.logger.log_image(
                    "projection",
                    [prep_image(add_border(projections))],
                    step=self.global_step,
                )

                # Draw cameras.
                cameras = hcat(*render_cameras(batch, 256))
                self.logger.log_image(
                    "cameras", [prep_image(add_border(cameras))], step=self.global_step
                )

            if self.encoder_visualizer is not None:
                for k, image in self.encoder_visualizer.visualize(
                    batch["context"], self.global_step
                ).items():
                    self.logger.log_image(k, [prep_image(image)], step=self.global_step)

            # Run video validation step.
            if not self.train_cfg.no_viz_video:
                self.render_video_interpolation(batch)
                self.render_video_wobble(batch)
                if self.train_cfg.extended_visualization:
                    self.render_video_interpolation_exaggerated(batch)

    def on_validation_epoch_end(self) -> None:
        """hack to run the full validation"""
        if self.trainer.sanity_checking and self.global_rank == 0:
            print(self.encoder)  # log the model to wandb log files

        if (not self.trainer.sanity_checking) and (self.eval_data_cfg is not None):
            self.eval_cnt = self.eval_cnt + 1
            if self.eval_cnt % self.train_cfg.eval_model_every_n_val == 0:
                # backup current ckpt before running full test sets eval
                if self.train_cfg.eval_save_model:
                    ckpt_saved_path = (
                        self.trainer.checkpoint_callback.format_checkpoint_name(
                            dict(
                                epoch=self.trainer.current_epoch,
                                step=self.trainer.global_step,
                            )
                        )
                    )
                    backup_dir = str(
                        Path(ckpt_saved_path).parent.parent / "checkpoints_backups"
                    )
                    if self.global_rank == 0:
                        os.makedirs(backup_dir, exist_ok=True)
                    # ckpt_saved_path = os.path.join(
                    #     backup_dir, os.path.basename(ckpt_saved_path)
                    # )
                    
                    ckpt_saved_path = os.path.join(
                        backup_dir, "latest.ckpt"
                    )
                    
                    # call save_checkpoint on ALL process as suggested by pytorch_lightning
                    self.trainer.save_checkpoint(
                        ckpt_saved_path,
                        weights_only=True,
                    )
                    if self.global_rank == 0:
                        print(f"backup model to {ckpt_saved_path}.")

                # run full test sets eval on rank=0 device
                self.run_full_test_sets_eval()

    @rank_zero_only
    def run_full_test_sets_eval(self) -> None:
        start_t = time.time()
        return

        pred_depths = None
        depth_gt = None

        full_testsets = self.trainer.datamodule.test_dataloader(
            # dataset_cfg=self.eval_data_cfg
        )
        scores_dict = {}

        if not self.train_cfg.forward_depth_only:
            for score_tag in ("psnr", "ssim", "lpips"):
                scores_dict[score_tag] = {}
                for method_tag in ("deterministic", "probabilistic"):
                    scores_dict[score_tag][method_tag] = []

        # evaluate depth
        if self.train_cfg.viz_depth:
            for score_tag in ("abs_rel", "rmse", "a1"):
                scores_dict[score_tag] = {}
                for method_tag in ("deterministic", "probabilistic"):
                    scores_dict[score_tag][method_tag] = []

        self.benchmarker.clear_history()
        time_skip_first_n_steps = min(
            self.train_cfg.eval_time_skip_steps, len(full_testsets)
        )
        time_skip_steps_dict = {"encoder": 0, "decoder": 0}
        for batch_idx, batch in tqdm(
            enumerate(full_testsets),
            total=min(len(full_testsets), self.train_cfg.eval_data_length),
        ):
            if batch_idx >= self.train_cfg.eval_data_length:
                break

            batch = self.data_shim(batch)
            batch = self.transfer_batch_to_device(batch, "cuda", dataloader_idx=0)

            # Render Gaussians.
            b, v, _, h, w = batch["target"]["image"].shape
            assert b == 1
            if batch_idx < time_skip_first_n_steps:
                time_skip_steps_dict["encoder"] += 1
                time_skip_steps_dict["decoder"] += v

            with self.benchmarker.time("encoder"):
                gaussians_probabilistic = self.encoder(
                    batch["context"],
                    self.global_step,
                    deterministic=False,
                )

                if isinstance(gaussians_probabilistic, dict):
                    # pred_depths = gaussians_probabilistic["depths"]
                    # if "depth" in batch["context"]:
                    #     depth_gt = batch["context"]["depth"]
                    gaussians_probabilistic = gaussians_probabilistic["gaussians"]

            if not self.train_cfg.forward_depth_only:
                with self.benchmarker.time("decoder", num_calls=v):
                    output_probabilistic = self.decoder.forward(
                        gaussians_probabilistic,
                        batch["target"]["extrinsics"],
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                    )
                rgbs = [output_probabilistic.color[0]]
                tags = ["probabilistic"]

                if self.train_cfg.eval_deterministic:
                    gaussians_deterministic = self.encoder(
                        batch["context"],
                        self.global_step,
                        deterministic=True,
                    )
                    output_deterministic = self.decoder.forward(
                        gaussians_deterministic,
                        batch["target"]["extrinsics"],
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                    )
                    rgbs.append(output_deterministic.color[0])
                    tags.append("deterministic")

                # Compute validation metrics.
                rgb_gt = batch["target"]["image"][0]
                for tag, rgb in zip(tags, rgbs):
                    scores_dict["psnr"][tag].append(
                        compute_psnr(rgb_gt, rgb).mean().item()
                    )
                    scores_dict["lpips"][tag].append(
                        compute_lpips(rgb_gt, rgb).mean().item()
                    )
                    scores_dict["ssim"][tag].append(
                        compute_ssim(rgb_gt, rgb).mean().item()
                    )

        # summarise scores and log to logger
        for score_tag, methods in scores_dict.items():
            for method_tag, cur_scores in methods.items():
                if len(cur_scores) > 0:
                    cur_mean = sum(cur_scores) / len(cur_scores)
                    self.log(f"test/{score_tag}", cur_mean)
        # summarise run time
        for tag, times in self.benchmarker.execution_times.items():
            times = times[int(time_skip_steps_dict[tag]) :]
            print(f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call")
            self.log(f"test/runtime_avg_{tag}", np.mean(times))
        self.benchmarker.clear_history()

        overall_eval_time = time.time() - start_t
        print(f"Eval total time cost: {overall_eval_time:.3f}s")
        self.log("test/runtime_all", overall_eval_time)

    @rank_zero_only
    def render_video_wobble(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(
                batch["context"]["extrinsics"][:, 0],
                delta * 0.25,
                t,
            )
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        return self.render_video_generic(batch, trajectory_fn, "wobble", num_frames=60)

    @rank_zero_only
    def render_video_interpolation(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, -1]
                ),
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, -1]
                ),
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(batch, trajectory_fn, "rgb")

    @rank_zero_only
    def render_video_interpolation_exaggerated(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(
                delta * 0.5,
                t,
                5,
                scale_radius_with_t=False,
            )
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        return self.render_video_generic(
            batch,
            trajectory_fn,
            "interpolation_exagerrated",
            num_frames=300,
            smooth=False,
            loop_reverse=False,
        )

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: TrajectoryFn,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
    ) -> None:
        # Render probabilistic estimate of scene.
        gaussians_prob = self.encoder(batch["context"], self.global_step, False)
        # gaussians_det = self.encoder(batch["context"], self.global_step, True)

        if isinstance(gaussians_prob, dict):
            gaussians_prob = gaussians_prob["gaussians"]

        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t)

        _, _, _, h, w = batch["context"]["image"].shape

        # Color-map the result.
        def depth_map(result):
            near = result[result > 0][:16_000_000].quantile(0.01).log()
            far = result.view(-1)[:16_000_000].quantile(0.99).log()
            result = result.log()
            result = 1 - (result - near) / (far - near)
            return apply_color_map_to_image(result, "turbo")

        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)
        output_prob = self.decoder.forward(
            gaussians_prob, extrinsics, intrinsics, near, far, (h, w), "depth"
        )
        images_prob = [
            vcat(rgb, depth)
            for rgb, depth in zip(output_prob.color[0], depth_map(output_prob.depth[0]))
        ]

        images = [
            add_border(
                hcat(
                    add_label(image_prob, "Prediction"),
                )
            )
            for image_prob, _ in zip(images_prob, images_prob)
        ]

        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]
        visualizations = {
            f"video/{name}": wandb.Video(video[None], fps=30, format="mp4")
        }

        # Since the PyTorch Lightning doesn't support video logging, log to wandb directly.
        try:
            wandb.log(visualizations)
        except Exception:
            assert isinstance(self.logger, LocalLogger)
            for key, value in visualizations.items():
                tensor = value._prepare_video(value.data)
                clip = mpy.ImageSequenceClip(list(tensor), fps=value._fps)
                dir = LOG_PATH / key
                dir.mkdir(exist_ok=True, parents=True)
                clip.write_videofile(
                    str(dir / f"{self.global_step:0>6}.mp4"), logger=None
                )

    def configure_optimizers(self):
        if self.optimizer_cfg.lr_monodepth > 0:
            new_params, new_param_names = [], []
            pretrained_params, pretrained_param_names = [], []

            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue

                if False:
                    new_params.append(param)
                    new_param_names.append(name)
                else:
                    pretrained_params.append(param)
                    pretrained_param_names.append(name)

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": pretrained_params,
                        "lr": self.optimizer_cfg.lr_monodepth,
                    },
                    {"params": new_params, "lr": self.optimizer_cfg.lr},
                ],
                weight_decay=self.optimizer_cfg.weight_decay,
            )

            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                [self.optimizer_cfg.lr_monodepth, self.optimizer_cfg.lr],
                self.trainer.max_steps + 10,
                pct_start=0.01,
                cycle_momentum=False,
                anneal_strategy="cos",
            )

        else:
            optimizer = optim.AdamW(
                self.parameters(),
                lr=self.optimizer_cfg.lr,
                weight_decay=self.optimizer_cfg.weight_decay,
            )

            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                self.optimizer_cfg.lr,
                self.trainer.max_steps + 10,
                pct_start=0.01,
                cycle_momentum=False,
                anneal_strategy="cos",
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
