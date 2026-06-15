# 文件路径：code/utils/dataloader.py

import platform
from typing import Tuple

from torch.utils.data import DataLoader

from code.utils.dataset import PUDataset
from code.utils.config import Config


def _get_num_workers(config: Config, split: str) -> int:
    """
    根据 split 和运行环境返回 DataLoader num_workers。

    说明：
    - train 使用 NUM_WORKERS_TRAIN；
    - val/test 使用 NUM_WORKERS_EVAL；
    - Windows 上多进程 DataLoader 更容易遇到 spawn 相关问题；
    - 如果遇到卡死或报错，可以在 config.py 中设置：
        FORCE_SINGLE_PROCESS_DATALOADER = True
    """
    if split == "train":
        workers = int(getattr(config, "NUM_WORKERS_TRAIN", 4))
    elif split in {"val", "test", "eval"}:
        workers = int(getattr(config, "NUM_WORKERS_EVAL", 2))
    else:
        raise ValueError(
            f"split 必须是 train / val / test / eval 之一，但收到: {split}"
        )

    force_single_process = bool(
        getattr(config, "FORCE_SINGLE_PROCESS_DATALOADER", False)
    )

    if force_single_process:
        return 0

    if workers < 0:
        raise ValueError(
            f"num_workers 不能为负数，但收到: {workers}"
        )

    # Windows 下如果用户没有正确使用 if __name__ == "__main__":，
    # 多进程 DataLoader 可能报错。你的 train.py 已经有 main guard，
    # 所以这里不强制改为 0，只给配置开关控制。
    return workers


def _validate_loader_config(config: Config) -> None:
    """
    检查 DataLoader 相关配置是否合法。
    """
    batch_size = int(getattr(config, "BATCH_SIZE", 64))

    if batch_size <= 0:
        raise ValueError(
            f"BATCH_SIZE 必须大于 0，但收到: {batch_size}"
        )

    num_workers_train = int(getattr(config, "NUM_WORKERS_TRAIN", 4))
    num_workers_eval = int(getattr(config, "NUM_WORKERS_EVAL", 2))

    if num_workers_train < 0:
        raise ValueError(
            f"NUM_WORKERS_TRAIN 不能为负数，但收到: {num_workers_train}"
        )

    if num_workers_eval < 0:
        raise ValueError(
            f"NUM_WORKERS_EVAL 不能为负数，但收到: {num_workers_eval}"
        )

    active_modalities = getattr(config, "ACTIVE_MODALITIES", "both")
    valid_modalities = {"both", "modality_1_only", "modality_2_only"}

    if active_modalities not in valid_modalities:
        raise ValueError(
            f"ACTIVE_MODALITIES 必须是 {sorted(valid_modalities)} 之一，"
            f"但收到: {active_modalities}"
        )


def _build_dataset(
    config: Config,
    root_dir: str,
    split: str,
) -> PUDataset:
    """
    构建单个 split 的 Dataset。
    """
    dataset = PUDataset(
        root_dir=root_dir,
        split=split,
        seed=int(getattr(config, "DATA_SPLIT_SEED", 42)),
        config=config,
    )

    if len(dataset) == 0:
        raise RuntimeError(
            f"{split} dataset 为空，请检查数据路径、类别映射、工况条件和样本划分设置。"
        )

    return dataset


def _build_dataloader(
    dataset: PUDataset,
    config: Config,
    split: str,
) -> DataLoader:
    """
    根据 Dataset 构建 DataLoader。
    """
    batch_size = int(getattr(config, "BATCH_SIZE", 64))

    if split == "train":
        shuffle = True
        drop_last = bool(getattr(config, "DROP_LAST_TRAIN", False))
        num_workers = _get_num_workers(config, split="train")
    elif split in {"val", "test"}:
        shuffle = False
        drop_last = False
        num_workers = _get_num_workers(config, split="eval")
    else:
        raise ValueError(
            f"split 必须是 train / val / test 之一，但收到: {split}"
        )

    pin_memory = bool(getattr(config, "PIN_MEMORY", True))
    persistent_workers = bool(getattr(config, "PERSISTENT_WORKERS", False))

    # persistent_workers=True 只有 num_workers > 0 时才合法
    persistent_workers = persistent_workers and num_workers > 0

    # prefetch_factor 只有 num_workers > 0 时才允许设置
    if num_workers > 0:
        prefetch_factor = int(getattr(config, "PREFETCH_FACTOR", 2))

        if prefetch_factor <= 0:
            raise ValueError(
                f"PREFETCH_FACTOR 必须大于 0，但收到: {prefetch_factor}"
            )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=False,
        )

    return loader


def get_dataloaders(
    config: Config,
    root_dir: str,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    构建 train / val / test DataLoader。

    当前实现对齐 PU 文献单工况实验：
    - 每类固定 SAMPLES_PER_CLASS 个样本；
    - train/val/test 数量由 config 控制；
    - 样本长度由 SEQUENCE_LENGTH 控制；
    - 窗口步长由 WINDOW_STRIDE 控制；
    - Dataset 永远返回：
        modality_1, modality_2, label
      单模态消融由 train.py 的 _prepare_batch() 控制。
    """
    _validate_loader_config(config)

    train_dataset = _build_dataset(
        config=config,
        root_dir=root_dir,
        split="train",
    )

    val_dataset = _build_dataset(
        config=config,
        root_dir=root_dir,
        split="val",
    )

    test_dataset = _build_dataset(
        config=config,
        root_dir=root_dir,
        split="test",
    )

    train_loader = _build_dataloader(
        dataset=train_dataset,
        config=config,
        split="train",
    )

    val_loader = _build_dataloader(
        dataset=val_dataset,
        config=config,
        split="val",
    )

    test_loader = _build_dataloader(
        dataset=test_dataset,
        config=config,
        split="test",
    )

    batch_size = int(getattr(config, "BATCH_SIZE", 64))
    num_workers_train = _get_num_workers(config, split="train")
    num_workers_eval = _get_num_workers(config, split="eval")

    print("\n📦 DataLoader 构建完成:")
    print(f"  Root dir:          {root_dir}")
    print(f"  Active modalities: {getattr(config, 'ACTIVE_MODALITIES', 'both')}")
    print(f"  Train samples:     {len(train_dataset)}")
    print(f"  Val samples:       {len(val_dataset)}")
    print(f"  Test samples:      {len(test_dataset)}")
    print(f"  Batch size:        {batch_size}")
    print(f"  Train workers:     {num_workers_train}")
    print(f"  Eval workers:      {num_workers_eval}")
    print(f"  Pin memory:        {bool(getattr(config, 'PIN_MEMORY', True))}")
    print(f"  Platform:          {platform.system()}")

    return train_loader, val_loader, test_loader