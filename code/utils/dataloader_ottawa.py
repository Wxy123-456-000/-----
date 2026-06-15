import torch
from torch.utils.data import DataLoader
from code.utils.dataset_ottawa import OttawaDataset
from code.utils.config_ottawa import OttawaConfig

def get_dataloaders_ottawa(root_dir="data/raw/ottawa", batch_size=None, seed=42):
    config = OttawaConfig()
    batch_size = batch_size or getattr(config, 'BATCH_SIZE', 64)
    
    print("\n" + "="*50)
    print(f"📦 正在构建 Ottawa 多模态数据集 (Leakage-free Split)...")
    
    # 物理隔离
    train_ds = OttawaDataset(root_dir, split='train', seed=seed)
    val_ds = OttawaDataset(root_dir, split='val', seed=seed)
    test_ds = OttawaDataset(root_dir, split='test', seed=seed)
    
    print("-" * 50)
    print(f"   Train 样本数: {len(train_ds)}")
    print(f"   Val   样本数: {len(val_ds)}")
    print(f"   Test  样本数: {len(test_ds)}")
    print("="*50 + "\n")
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader, test_loader