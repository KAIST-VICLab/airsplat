import random
import warnings
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

import numpy as np
import torch
from pytorch_lightning import LightningDataModule
from torch import Generator, nn
from torch.utils.data import DataLoader, Dataset, IterableDataset
from torch.utils.data.dataloader import default_collate

from ..misc.step_tracker import StepTracker
from . import DatasetCfg, get_dataset
from .types import DataShim, Stage
from .validation_wrapper import ValidationWrapper


def get_data_shim(encoder: nn.Module) -> DataShim:
    """Get functions that modify the batch. It's sometimes necessary to modify batches
    outside the data loader because GPU computations are required to modify the batch or
    because the modification depends on something outside the data loader.
    """

    shims: list[DataShim] = []
    if hasattr(encoder, "get_data_shim"):
        shims.append(encoder.get_data_shim())

    def combined_shim(batch):
        for shim in shims:
            batch = shim(batch)
        return batch

    return combined_shim


@dataclass
class DataLoaderStageCfg:
    batch_size: int
    num_workers: int
    persistent_workers: bool
    seed: int | None
    dynamic_batch: bool = False
    dynamic_context_counts: list[int] = field(default_factory=list)
    dynamic_target_counts: list[int] = field(default_factory=list)
    dynamic_view_budget: int = 0


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg
    test: DataLoaderStageCfg
    val: DataLoaderStageCfg


DatasetShim = Callable[[Dataset, Stage], Dataset]


def dynamic_collate_fn(batch, view_budget: int = 0):
    """Collate function for dynamic batch mode.

    The DataLoader pulls a fixed ``effective_batch_size`` items, while the dataset
    emits variable-length runs (one run per bucket), so a batch routinely spans a
    bucket boundary. Two corrections are applied:

    1. Mixed context counts are reduced to the modal count, since the model needs a
       uniform view count across the batch.
    2. The batch is then capped so ``len(batch) * context_views <= view_budget``.
       Without this cap, consecutive runs that happen to draw the same context count
       yield a full ``max(dyn_batch_sizes)`` batch at that count - up to 3x the view
       budget - which overflows 32-bit indexing in the full-resolution convs and
       raises "input tensor must fit into 32-bit index math".
    """
    counts = [b["context"]["extrinsics"].shape[0] for b in batch]
    if len(set(counts)) > 1:
        modal = Counter(counts).most_common(1)[0][0]
        warnings.warn(
            f"dynamic_batch: mixed context counts {counts} in one batch; "
            f"keeping count={modal}",
            stacklevel=2,
        )
        batch = [b for b in batch if b["context"]["extrinsics"].shape[0] == modal]
    else:
        modal = counts[0]
    if view_budget > 0:
        max_items = max(1, view_budget // modal)
        batch = batch[:max_items]
    return default_collate(batch)


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


class DataModule(LightningDataModule):
    dataset_cfg: DatasetCfg
    data_loader_cfg: DataLoaderCfg
    step_tracker: StepTracker | None
    dataset_shim: DatasetShim
    global_rank: int

    def __init__(
        self,
        dataset_cfg: DatasetCfg,
        data_loader_cfg: DataLoaderCfg,
        step_tracker: StepTracker | None = None,
        dataset_shim: DatasetShim = lambda dataset, _: dataset,
        global_rank: int = 0,
    ) -> None:
        super().__init__()
        self.dataset_cfg = dataset_cfg
        self.data_loader_cfg = data_loader_cfg
        self.step_tracker = step_tracker
        self.dataset_shim = dataset_shim
        self.global_rank = global_rank

    def get_persistent(self, loader_cfg: DataLoaderStageCfg) -> bool | None:
        return None if loader_cfg.num_workers == 0 else loader_cfg.persistent_workers

    def get_generator(self, loader_cfg: DataLoaderStageCfg) -> torch.Generator | None:
        if loader_cfg.seed is None:
            return None
        generator = Generator()
        generator.manual_seed(loader_cfg.seed + self.global_rank)
        return generator

    def train_dataloader(self):
        dataset = get_dataset(self.dataset_cfg, "train", self.step_tracker)
        dataset = self.dataset_shim(dataset, "train")

        train_cfg = self.data_loader_cfg.train
        collate = None
        if train_cfg.dynamic_batch:
            assert train_cfg.dynamic_context_counts and train_cfg.dynamic_target_counts, (
                "dynamic_batch requires both dynamic_context_counts and dynamic_target_counts"
            )
            assert len(train_cfg.dynamic_context_counts) == len(train_cfg.dynamic_target_counts), (
                "dynamic_context_counts and dynamic_target_counts must have the same length"
            )
            if train_cfg.dynamic_view_budget > 0:
                dyn_batch_sizes = [
                    max(1, train_cfg.dynamic_view_budget // c)
                    for c in train_cfg.dynamic_context_counts
                ]
                effective_batch_size = max(dyn_batch_sizes)
            else:
                dyn_batch_sizes = [train_cfg.batch_size] * len(train_cfg.dynamic_context_counts)
                effective_batch_size = train_cfg.batch_size
            dataset.enable_dynamic_batch(
                train_cfg.dynamic_context_counts,
                train_cfg.dynamic_target_counts,
                dyn_batch_sizes,
            )
            collate = partial(
                dynamic_collate_fn, view_budget=train_cfg.dynamic_view_budget
            )
        else:
            effective_batch_size = train_cfg.batch_size

        return DataLoader(
            dataset,
            effective_batch_size,
            shuffle=not isinstance(dataset, IterableDataset),
            num_workers=train_cfg.num_workers,
            generator=self.get_generator(train_cfg),
            worker_init_fn=worker_init_fn,
            persistent_workers=self.get_persistent(train_cfg),
            collate_fn=collate,
        )

    def val_dataloader(self):
        dataset = get_dataset(self.dataset_cfg, "val", self.step_tracker)
        dataset = self.dataset_shim(dataset, "val")
        return DataLoader(
            ValidationWrapper(dataset, 1),
            self.data_loader_cfg.val.batch_size,
            num_workers=self.data_loader_cfg.val.num_workers,
            generator=self.get_generator(self.data_loader_cfg.val),
            worker_init_fn=worker_init_fn,
            persistent_workers=self.get_persistent(self.data_loader_cfg.val),
        )

    def test_dataloader(self, dataset_cfg=None):
        dataset = get_dataset(
            self.dataset_cfg if dataset_cfg is None else dataset_cfg,
            "test",
            self.step_tracker,
        )
        dataset = self.dataset_shim(dataset, "test")
        return DataLoader(
            dataset,
            self.data_loader_cfg.test.batch_size,
            num_workers=self.data_loader_cfg.test.num_workers,
            generator=self.get_generator(self.data_loader_cfg.test),
            worker_init_fn=worker_init_fn,
            persistent_workers=self.get_persistent(self.data_loader_cfg.test),
            shuffle=False,
        )
