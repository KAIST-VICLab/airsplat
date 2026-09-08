import os
import warnings
from pathlib import Path

import hydra
import torch
from colorama import Fore
from jaxtyping import install_import_hook
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.plugins.environments import LightningEnvironment

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def main(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    if cfg.mode != "test":
        raise ValueError(
            "This release contains the inference code only; run with mode=test."
        )

    # Output directory: scores and renderings go to <output_dir>/test.
    if cfg_dict.output_dir is None:
        output_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])
    else:
        output_dir = Path(cfg_dict.output_dir)
        os.makedirs(output_dir, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))
    cfg.train.output_dir = output_dir

    if cfg_dict.wandb.mode != "disabled":
        logger = WandbLogger(
            entity=cfg_dict.wandb.entity,
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=cfg_dict.wandb.name,
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
        )
    else:
        logger = LocalLogger()

    step_tracker = StepTracker()
    trainer = Trainer(
        max_epochs=-1,
        accelerator="gpu",
        logger=logger,
        devices=torch.cuda.device_count(),
        strategy="ddp_find_unused_parameters_true" if torch.cuda.device_count() > 1 else "auto",
        enable_progress_bar=True,
        plugins=LightningEnvironment() if cfg.use_plugins else None,
        # Test-time pose alignment optimises target poses with gradients.
        inference_mode=not cfg.test.align_pose,
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        step_tracker,
    )
    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
    )

    if cfg.checkpointing.pretrained_model is not None:
        pretrained = torch.load(cfg.checkpointing.pretrained_model, map_location="cpu")
        if "state_dict" in pretrained:
            pretrained = pretrained["state_dict"]
        model_wrapper.load_state_dict(pretrained, strict=not cfg.checkpointing.no_strict_load)
        print(cyan(f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}"))

    trainer.test(
        model_wrapper,
        datamodule=data_module,
        ckpt_path=cfg.checkpointing.load,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("high")
    main()
