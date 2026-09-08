from typing import Optional

from .encoder import Encoder
from .encoder_da3splat import EncoderDA3Splat, EncoderDA3SplatCfg
from .visualization.encoder_visualizer import EncoderVisualizer

ENCODERS = {
    "da3splat": (EncoderDA3Splat, None),
}

EncoderCfg = EncoderDA3SplatCfg


def get_encoder(cfg: EncoderCfg) -> tuple[Encoder, Optional[EncoderVisualizer]]:
    encoder, visualizer = ENCODERS[cfg.name]
    encoder = encoder(cfg)
    if visualizer is not None:
        visualizer = visualizer(cfg.visualizer, encoder)
    return encoder, visualizer
