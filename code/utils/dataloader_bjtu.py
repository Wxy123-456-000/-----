import torch
from torch.utils.data import DataLoader
from code.utils.dataset_bjtu import BJTUDataset
from code.utils.config_bjtu import BJTUConfig
import numpy as np
import random

def get_dataloaders_bjtu(root_dir="data/raw/bjtu", batch_size=None, seed=42):
    config = BJTUConfig()
    batch_size = batch_size or getattr(config, 'BATCH_SIZE', 64)

    print("\n" + "="*50)
    print(f"📦 构建 BJTU 多模态数据集 (Leakage-free Split)...")

    # -------------------------------
    # 训练、验证、测试 Dataset
    # -------------------------------
    train_ds = BJTUDataset(root_dir, split='train', seed=seed)
    val_ds = BJTUDataset(root_dir, split='val', seed=seed)
    test_ds = BJTUDataset(root_dir, split='test', seed=seed)

    print("-" * 50)
    print(f"   Train 样本数: {len(train_ds)}")
    print(f"   Val   样本数: {len(val_ds)}")
    print(f"   Test  样本数: {len(test_ds)}")
    print("="*50 + "\n")

    # -------------------------------
    # Worker 初始化函数，保证每个 worker 随机独立
    # -------------------------------
    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator
    )

    return train_loader, val_loader, test_loader