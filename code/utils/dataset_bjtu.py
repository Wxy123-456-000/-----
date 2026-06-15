import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from code.utils.config_bjtu import BJTUConfig

class BJTUDataset(Dataset):
    """
    BJTU 数据集 (电机振动+电流，Dead Zone 隔离，支持跨工况)
    """
    def __init__(self, root_dir: str, split: str = 'train', seed: int = 42):
        super().__init__()
        self.config = BJTUConfig()
        self.root_dir = root_dir
        self.split = split
        self.seed = seed

        # 多进程随机安全
        np.random.seed(self.seed)
        self.index_map = []

        # 存储训练/验证/测试稳定序列
        self.steady_pool_vib = {}
        self.steady_pool_cur = {}

        self._build_dataset()

    def _extract_label(self, file_path: str) -> int:
        # 仅保留 SOURCE_CONDITIONS 或 TARGET_CONDITIONS
        for cond in self.config.SOURCE_CONDITIONS + self.config.TARGET_CONDITIONS:
            if cond in file_path:
                for label_code, label_idx in self.config.DATASET_CLASS_MAP.items():
                    if label_code in file_path:
                        return label_idx
        return -1

    def _build_dataset(self):
        print(f"🔍 构建 BJTUDataset [{self.split.upper()} 集] ...")
        file_dict = {i: [] for i in range(self.config.NUM_CLASSES)}

        # 遍历 CSV 文件，只挑选电机相关 CSV（data_motor_*.csv）
        for root, _, files in os.walk(self.root_dir):
            for fname in sorted(files):
                if not fname.endswith('.csv'): 
                    continue
                if 'data_motor_' not in fname: 
                    continue
                fpath = os.path.join(root, fname)
                label = self._extract_label(fpath)
                if label != -1:
                    file_dict[label].append(fpath)

        seq_len = self.config.SEQUENCE_LENGTH
        transient_ratio = getattr(self.config, 'TRANSIENT_RATIO', 0.05)

        for label in range(self.config.NUM_CLASSES):
            class_files = sorted(file_dict[label])
            if not class_files:
                continue

            vib_list, cur_list = [], []
            for fpath in class_files:
                try:
                    df = pd.read_csv(fpath)
                    # 电机振动 CH1-CH3
                    vib = df.iloc[:, [0, 1, 2]].values.astype(np.float32).T
                    # 电机电流 CH7-CH9
                    cur = df.iloc[:, [6, 7, 8]].values.astype(np.float32).T
                    vib_list.append(vib)
                    cur_list.append(cur)
                except Exception:
                    continue

            if not vib_list:
                continue

            vib_raw = np.concatenate(vib_list, axis=1)
            cur_raw = np.concatenate(cur_list, axis=1)

            # 瞬态剔除
            total_len = vib_raw.shape[1]
            trans_len = int(total_len * transient_ratio)
            vib_steady = vib_raw[:, trans_len : total_len - trans_len]
            cur_steady = cur_raw[:, trans_len : total_len - trans_len]

            steady_len = vib_steady.shape[1]
            idx_train_end = int(steady_len * 0.45)
            idx_val_start = int(steady_len * 0.50)
            idx_val_end = int(steady_len * 0.65)
            idx_test_start = int(steady_len * 0.70)

            if self.split == 'train':
                self.steady_pool_vib[label] = vib_steady[:, :idx_train_end]
                self.steady_pool_cur[label] = cur_steady[:, :idx_train_end]
            elif self.split == 'val':
                self.steady_pool_vib[label] = vib_steady[:, idx_val_start:idx_val_end]
                self.steady_pool_cur[label] = cur_steady[:, idx_val_start:idx_val_end]
            else:  # test
                self.steady_pool_vib[label] = vib_steady[:, idx_test_start:]
                self.steady_pool_cur[label] = cur_steady[:, idx_test_start:]

            # 构建索引 map
            pool_len = self.steady_pool_vib[label].shape[1]
            if self.split == 'train':
                capacity = getattr(self.config, 'TRAIN_CAPACITY', 200)
                self.index_map.extend([(label, -1)] * capacity)
            else:
                starts = np.arange(0, pool_len - seq_len + 1, seq_len)
                for s in starts:
                    self.index_map.append((label, s))

        print(f"✅ [{self.split.upper()} 集] 构建完毕，样本切片数量: {len(self.index_map)}")

    def __len__(self):
        return len(self.index_map)

    def _add_awgn(self, tensor_data, snr_min, snr_max):
        snr = np.random.uniform(snr_min, snr_max)
        sig_power = torch.mean(tensor_data ** 2)
        noise_power = sig_power / (10 ** (snr / 10.0))
        return tensor_data + torch.randn_like(tensor_data) * torch.sqrt(noise_power)

    def __getitem__(self, idx):
        label, start_idx = self.index_map[idx]
        seq_len = self.config.SEQUENCE_LENGTH

        pool_vib = self.steady_pool_vib[label]
        pool_cur = self.steady_pool_cur[label]

        if start_idx == -1:
            max_start = pool_vib.shape[1] - seq_len
            start_idx = np.random.randint(0, max_start + 1)

        vib_crop = pool_vib[:, start_idx : start_idx + seq_len].copy()
        cur_crop = pool_cur[:, start_idx : start_idx + seq_len].copy()

        vib_tensor = torch.from_numpy(vib_crop).float()
        cur_tensor = torch.from_numpy(cur_crop).float()
        label_tensor = torch.tensor(label).long()

        # 训练加噪
        if self.split == 'train' and getattr(self.config, 'TRAIN_NOISE_AUGMENT', False):
            vib_tensor = self._add_awgn(vib_tensor, self.config.TRAIN_NOISE_SNR_MIN, self.config.TRAIN_NOISE_SNR_MAX)
            cur_tensor = self._add_awgn(cur_tensor, self.config.TRAIN_NOISE_SNR_MIN, self.config.TRAIN_NOISE_SNR_MAX)

        return vib_tensor, cur_tensor, label_tensor