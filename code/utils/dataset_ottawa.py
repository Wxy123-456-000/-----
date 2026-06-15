# 文件路径：code/utils/dataset_ottawa.py

import os
import torch
import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset
from code.utils.config_ottawa import OttawaConfig

class OttawaDataset(Dataset):
    """
    渥太华 (Ottawa) 数据集 (死区隔离 & 双重随机架构)
    🚀 核心重构：单文件“死区隔离”方案 (Dead Zone Isolation)
    1. 宏观物理截断：剔除瞬态后，按 Train(45%)-Dead(5%)-Val(15%)-Dead(5%)-Test(30%) 物理切断。
    2. 彻底丢弃交界数据（死区），彻底阻断网络感受野的任何重叠。
    3. 废除全局下采样，精确控制虚拟容量 (Train 120, Val 55, Test 110)。
    4. [已修复] 移除了破坏物理能量绝对差异的 Instance Z-Score，保留真实物理振幅特征。
    🚀 [终极隐患修复] 废除局部的 self.rng 实例，强制调用全局 np.random，彻底解决多进程克隆带来的伪随机现象。
    """
    def __init__(self, root_dir: str, split: str = 'train', seed: int = 42):
        super().__init__()
        self.config = OttawaConfig()
        self.root_dir = root_dir
        self.split = split
        
        # 🚀 修复：不再创建局部 self.rng = np.random.default_rng(seed)
        # 转而依赖全局 np.random，使其受 dataloader 中 worker_init_fn 的保护
        
        self.steady_pools_v = {}
        self.steady_pools_a = {}
        self.index_map = [] 
        
        self._build_dataset()

    def _extract_label(self, filename: str) -> int:
        base_name = os.path.splitext(filename)[0]
        matched_target = next((t for t in self.config.TARGET_FILES if t in base_name), None)
        if not matched_target: return -1
        return self.config.DATASET_CLASS_MAP.get(matched_target, -1)

    def _read_ottawa_mat(self, file_path):
        try:
            mat_data = sio.loadmat(file_path)
            data_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            if not data_keys: return None, None
            data = mat_data[data_keys[0]]
            
            if data.shape[0] > data.shape[1]: data = data.T 
            return data[0:1, :].astype(np.float32), data[1:2, :].astype(np.float32)
        except Exception as e:
            return None, None

    def _build_dataset(self):
        print(f"🔍 正在构建 OttawaDataset [{self.split.upper()} 集] (死区隔离方案)...")
        seq_len = self.config.SEQUENCE_LENGTH
        transient_ratio = getattr(self.config, 'TRANSIENT_RATIO', 0.05)
        
        for root, _, files in os.walk(self.root_dir):
            for filename in sorted(files):
                if not filename.endswith('.mat'): continue
                label = self._extract_label(filename)
                if label == -1: continue
                
                file_path = os.path.join(root, filename)
                vib, acu = self._read_ottawa_mat(file_path)
                if vib is None: continue
                
                # 1. 瞬态剔除 (首尾各切除 5%)
                total_len = vib.shape[1]
                trans_len = int(total_len * transient_ratio)
                vib_steady = vib[:, trans_len : total_len - trans_len]
                acu_steady = acu[:, trans_len : total_len - trans_len]
                
                # 2. 物理死区隔离硬性划分
                # Train (45%) | Dead Zone 1 (5%) | Val (15%) | Dead Zone 2 (5%) | Test (30%)
                steady_len = vib_steady.shape[1]
                
                idx_train_end = int(steady_len * 0.45)        # 170,100
                idx_val_start = int(steady_len * 0.50)        # 189,000 (170100~189000 被直接丢弃)
                idx_val_end   = int(steady_len * 0.65)        # 245,700
                idx_test_start = int(steady_len * 0.70)       # 264,600 (245700~264600 被直接丢弃)
                
                # 按 split 硬切断，保留绝对安全的独立数据流
                if self.split == 'train':
                    self.steady_pools_v[label] = vib_steady[:, :idx_train_end]
                    self.steady_pools_a[label] = acu_steady[:, :idx_train_end]
                elif self.split == 'val':
                    self.steady_pools_v[label] = vib_steady[:, idx_val_start:idx_val_end]
                    self.steady_pools_a[label] = acu_steady[:, idx_val_start:idx_val_end]
                else: # test
                    self.steady_pools_v[label] = vib_steady[:, idx_test_start:]
                    self.steady_pools_a[label] = acu_steady[:, idx_test_start:]
                    
                # 3. 分配虚拟容量或生成占位符
                pool_len = self.steady_pools_v[label].shape[1]
                if self.split == 'train':
                    # Train：只分配动态裁剪的“白板占位符”，推迟到 __getitem__ 再切
                    train_capacity = getattr(self.config, 'TRAIN_CAPACITY', 120)
                    self.index_map.extend([(label, -1)] * train_capacity)
                else:
                    # Val / Test：在对应的安全池内满载执行固定步长全覆盖
                    starts = np.arange(0, pool_len - seq_len + 1, seq_len)
                    for s in starts: 
                        self.index_map.append((label, s))

        print(f"✅ [{self.split.upper()} 集] 稳态池构建完毕！数据切片容量: {len(self.index_map)}")

    def __len__(self) -> int: 
        return len(self.index_map)
        
    def _add_awgn(self, tensor_data, snr_min, snr_max):
        # 🚀 修复：直接使用 np.random.uniform，受 worker_init_fn 保护
        snr = np.random.uniform(snr_min, snr_max)
        sig_power = torch.mean(tensor_data ** 2)
        noise_power = sig_power / (10 ** (snr / 10.0))
        return tensor_data + torch.randn_like(tensor_data) * torch.sqrt(noise_power)

    def __getitem__(self, idx: int):
        label, start_idx = self.index_map[idx]
        seq_len = self.config.SEQUENCE_LENGTH
        
        pool_v = self.steady_pools_v[label]
        pool_a = self.steady_pools_a[label]

        # 🚀 修复：直接使用 np.random.randint，受 worker_init_fn 保护
        if start_idx == -1:
            max_start = pool_v.shape[1] - seq_len
            start_idx = np.random.randint(0, max_start + 1)
            
        v_crop = pool_v[:, start_idx : start_idx + seq_len].copy()
        a_crop = pool_a[:, start_idx : start_idx + seq_len].copy()

        # 直接转化为张量，依靠模型内部第一层的 BatchNorm 进行特征级安全缩放
        v_tensor = torch.from_numpy(v_crop).float()
        a_tensor = torch.from_numpy(a_crop).float()
        l_tensor = torch.tensor(label).long()
        
        # 实时加噪增强
        if self.split == 'train' and getattr(self.config, 'TRAIN_NOISE_AUGMENT', False):
            v_tensor = self._add_awgn(v_tensor, self.config.TRAIN_NOISE_SNR_MIN, self.config.TRAIN_NOISE_SNR_MAX)
            a_tensor = self._add_awgn(a_tensor, self.config.TRAIN_NOISE_SNR_MIN, self.config.TRAIN_NOISE_SNR_MAX)

        return v_tensor, a_tensor, l_tensor