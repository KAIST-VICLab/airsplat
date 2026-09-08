from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor
import torch

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossMseCfg:
    weight: float


@dataclass
class LossMseCfgWrapper:
    mse: LossMseCfg


class LossMse(Loss[LossMseCfg, LossMseCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        l1_loss: bool,
        clamp_large_error: float,
        valid_depth_mask: Tensor | None,
        predictions_first: DecoderOutput | None = None,
    ) -> Float[Tensor, ""] | tuple[Float[Tensor, ""], Tensor]:
        delta = prediction.color - batch["target"]["image"]

        if valid_depth_mask is not None and valid_depth_mask.max() > 0.5 and valid_depth_mask.min() < 0.5:
            delta = delta[~valid_depth_mask]

        if clamp_large_error > 0:
            valid_mask = (delta ** 2) < clamp_large_error
            delta = delta[valid_mask]
        
        if predictions_first is not None:
            delta_first = predictions_first.color - batch["target"]["image"]

            if valid_depth_mask is not None and valid_depth_mask.max() > 0.5 and valid_depth_mask.min() < 0.5:
                delta_first = delta_first[~valid_depth_mask]

            if clamp_large_error > 0:
                valid_mask = (delta_first ** 2) < clamp_large_error
                delta_first = delta_first[valid_mask]
            
            if l1_loss:
                delta = delta.abs().mean(dim=[2,3,4])
                delta_first = delta_first.abs().mean(dim=[2,3,4])
                delta = torch.where(delta_first < delta, delta_first, delta)
                return self.cfg.weight * delta.mean()
            else:
                delta = (delta**2).mean(dim=[2,3,4])
                delta_first = (delta_first**2).mean(dim=[2,3,4])
                delta = torch.where(delta_first < delta, delta_first, delta)
                return self.cfg.weight * delta.mean()
        else:
            if l1_loss:
                return self.cfg.weight * (delta.abs()).mean()
            return self.cfg.weight * (delta**2).mean()
