# 文件路径：code/utils/dataset.py

import csv
import os
import random
import re
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
from scipy.signal import filtfilt, iirnotch
from torch.utils.data import Dataset

from code.utils.config import Config


class PUDataset(Dataset):
    """
    Paderborn University Bearing Dataset 单工况数据集。

    当前版本首先服务于实验 1：
        四工况混合 + 三分类 + 五折留一轴承。

    Dataset 每次只处理一个 TARGET_CONDITION，四个工况的合并仍由
    dataloader_domain.py 完成。对于同一个 fold：

    1. 每类固定 3 个训练轴承、1 个完整未见验证轴承、1 个完整未见测试轴承；
    2. train / val / test 按轴承身份严格隔离，不再在训练轴承内部切验证文件；
    3. 每个 split、每个工况、每个类别固定抽取配置中的窗口数量；
    4. 窗口额度先在轴承之间均衡，再在文件之间均衡；
    5. 坏文件先跳过，再根据剩余可读文件重新分配窗口额度。

    实验 1 的 domain DataLoader 返回：
        vibration, current, class_label, domain_label, bearing_id, file_path

    单工况旧入口可通过 RETURN_SAMPLE_METADATA=False 保持三/四元组兼容。
    """

    VALID_SPLITS = {"train", "val", "test"}
    VALID_SPLIT_MODES = {"leave_one_bearing_out"}
    VALID_SAMPLE_SELECTIONS = {
        "balanced_across_files",
        "balanced_across_bearings_and_files",
    }

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        seed: Optional[int] = None,
        config: Optional[Config] = None,
    ):
        super().__init__()

        if split not in self.VALID_SPLITS:
            raise ValueError(
                f"split 必须是 {sorted(self.VALID_SPLITS)} 之一，但收到: {split}"
            )

        self.config = config if config is not None else Config()
        self.root_dir = os.path.abspath(root_dir)
        self.split = str(split)
        self.seed = int(
            seed
            if seed is not None
            else getattr(self.config, "DATA_SPLIT_SEED", 42)
        )

        # ------------------------------------------------------------
        # 基础信号参数
        # ------------------------------------------------------------
        self.seq_len = int(getattr(self.config, "SEQUENCE_LENGTH", 1024))
        self.window_stride = int(
            getattr(self.config, "WINDOW_STRIDE", self.seq_len)
        )
        self.sample_rate = int(getattr(self.config, "SAMPLE_RATE", 64000))
        self.target_condition = str(
            getattr(self.config, "TARGET_CONDITION", "")
        ).strip()
        self.domain_label = self._resolve_domain_label(self.target_condition)

        if self.seq_len <= 0:
            raise ValueError(
                f"SEQUENCE_LENGTH 必须大于 0，但收到: {self.seq_len}"
            )
        if self.window_stride <= 0:
            raise ValueError(
                f"WINDOW_STRIDE 必须大于 0，但收到: {self.window_stride}"
            )
        if self.sample_rate <= 0:
            raise ValueError(
                f"SAMPLE_RATE 必须大于 0，但收到: {self.sample_rate}"
            )
        if not self.target_condition:
            raise ValueError("TARGET_CONDITION 不能为空。")

        # ------------------------------------------------------------
        # 三分类与轴承映射
        # ------------------------------------------------------------
        self.num_classes = int(getattr(self.config, "NUM_CLASSES", 3))
        self.class_names = self._read_class_names()
        self.class_to_bearings = self._read_class_to_bearings()
        self.bearing_to_class = self._read_bearing_to_class()
        self.bearing_to_id = {
            str(code): int(bearing_id)
            for code, bearing_id in getattr(self.config, "BEARING_TO_ID", {}).items()
        }

        self._validate_class_mapping()
        expected_codes = set(self.bearing_to_class.keys())
        if set(self.bearing_to_id.keys()) != expected_codes:
            raise ValueError("BEARING_TO_ID 必须完整覆盖 CLASS_TO_BEARINGS 中的 15 个轴承。")

        # 保留旧属性名，减少工程内其他代码的兼容问题。
        self.class_map = dict(self.bearing_to_class)
        self.idx_to_code = {
            class_id: list(bearings)
            for class_id, bearings in self.class_to_bearings.items()
        }

        # ------------------------------------------------------------
        # 实验协议
        # ------------------------------------------------------------
        self.split_mode = str(
            getattr(self.config, "SPLIT_MODE", "leave_one_bearing_out")
        )
        self.sample_selection = str(
            getattr(
                self.config,
                "SAMPLE_SELECTION",
                "balanced_across_bearings_and_files",
            )
        )

        if self.split_mode not in self.VALID_SPLIT_MODES:
            raise ValueError(
                f"SPLIT_MODE 必须是 {sorted(self.VALID_SPLIT_MODES)} 之一，"
                f"但收到: {self.split_mode}"
            )
        if self.sample_selection not in self.VALID_SAMPLE_SELECTIONS:
            raise ValueError(
                "SAMPLE_SELECTION 必须是 "
                f"{sorted(self.VALID_SAMPLE_SELECTIONS)} 之一，"
                f"但收到: {self.sample_selection}"
            )

        self.use_dedicated_val_bearing = bool(
            getattr(self.config, "USE_DEDICATED_VAL_BEARING", True)
        )
        self.fold_index = int(getattr(self.config, "LOBO_FOLD_INDEX", 0))
        self.fold_definition = self._resolve_lobo_fold(self.fold_index)
        self.val_bearings = self.fold_definition["val_bearings"]
        self.test_bearings = self.fold_definition["test_bearings"]
        self.train_bearings = (
            self.fold_definition["train_bearings"]
            if self.use_dedicated_val_bearing
            else self.fold_definition["source_bearings"]
        )

        self.val_file_ratio = float(
            getattr(self.config, "LOBO_VAL_FILE_RATIO", 0.20)
        )
        self.file_split_seed = int(
            getattr(self.config, "LOBO_FILE_SPLIT_SEED", self.seed)
        )
        self.min_train_files_per_bearing = int(
            getattr(self.config, "LOBO_MIN_TRAIN_FILES_PER_BEARING", 1)
        )
        self.min_val_files_per_bearing = int(
            getattr(self.config, "LOBO_MIN_VAL_FILES_PER_BEARING", 1)
        )
        self.strict_test_bearing_isolation = bool(
            getattr(self.config, "STRICT_TEST_BEARING_ISOLATION", True)
        )

        # 以上文件级划分参数仅为旧实验兼容保留；3/1/1 协议不再使用。

        # ------------------------------------------------------------
        # 每个 split 的目标窗口数
        # ------------------------------------------------------------
        self.samples_per_class = int(
            getattr(self.config, "SAMPLES_PER_CLASS", 1000)
        )
        self.train_samples_per_class = int(
            getattr(self.config, "TRAIN_SAMPLES_PER_CLASS", 500)
        )
        self.val_samples_per_class = int(
            getattr(self.config, "VAL_SAMPLES_PER_CLASS", 200)
        )
        self.test_samples_per_class = int(
            getattr(self.config, "TEST_SAMPLES_PER_CLASS", 300)
        )

        expected_total = (
            self.train_samples_per_class
            + self.val_samples_per_class
            + self.test_samples_per_class
        )
        if expected_total != self.samples_per_class:
            raise ValueError(
                "样本数量配置不一致："
                f"TRAIN({self.train_samples_per_class}) + "
                f"VAL({self.val_samples_per_class}) + "
                f"TEST({self.test_samples_per_class}) = {expected_total}，"
                f"但 SAMPLES_PER_CLASS={self.samples_per_class}。"
            )

        self.target_samples_per_class = {
            "train": self.train_samples_per_class,
            "val": self.val_samples_per_class,
            "test": self.test_samples_per_class,
        }[self.split]

        if self.target_samples_per_class <= 0:
            raise ValueError(
                f"{self.split} 的每类目标样本数必须大于 0，"
                f"但收到: {self.target_samples_per_class}"
            )

        # ------------------------------------------------------------
        # 归一化与预处理
        # ------------------------------------------------------------
        self.normalization = str(
            getattr(self.config, "NORMALIZATION", "instance_zscore")
        )
        if self.normalization not in {"instance_zscore", "none"}:
            raise ValueError(
                "NORMALIZATION 必须是 'instance_zscore' 或 'none'，"
                f"但收到: {self.normalization}"
            )

        self.use_transient_rejection = bool(
            getattr(self.config, "USE_TRANSIENT_REJECTION", False)
        )
        self.transient_ratio = float(
            getattr(self.config, "TRANSIENT_RATIO", 0.0)
        )
        if not self.use_transient_rejection:
            self.transient_ratio = 0.0
        if self.transient_ratio < 0.0 or self.transient_ratio >= 0.5:
            raise ValueError(
                f"TRANSIENT_RATIO 必须在 [0, 0.5) 内，但收到: {self.transient_ratio}"
            )

        self.filter_power_freq = bool(
            getattr(self.config, "FILTER_POWER_FREQ", False)
        )
        if self.filter_power_freq:
            power_freq = float(getattr(self.config, "POWER_FREQ", 50.0))
            if power_freq <= 0 or power_freq >= self.sample_rate / 2:
                raise ValueError(
                    f"POWER_FREQ={power_freq} 不合法，必须位于 (0, SAMPLE_RATE/2)。"
                )
            self.notch_b, self.notch_a = iirnotch(
                power_freq,
                30,
                self.sample_rate,
            )
        else:
            self.notch_b, self.notch_a = None, None

        # ------------------------------------------------------------
        # 坏文件处理
        # ------------------------------------------------------------
        self.allow_skip_bad_files = bool(
            getattr(self.config, "ALLOW_SKIP_BAD_FILES", True)
        )
        self.log_skipped_files = bool(
            getattr(self.config, "LOG_SKIPPED_FILES", True)
        )
        self.require_full_class_balance = bool(
            getattr(self.config, "REQUIRE_FULL_CLASS_BALANCE", True)
        )
        self.raise_if_insufficient_valid_files = bool(
            getattr(self.config, "RAISE_IF_INSUFFICIENT_VALID_FILES", True)
        )
        self.raise_if_insufficient_samples = bool(
            getattr(self.config, "RAISE_IF_INSUFFICIENT_SAMPLES", True)
        )

        self.skipped_files: List[Dict[str, Any]] = []
        self._skipped_file_keys = set()

        # ------------------------------------------------------------
        # 数据增强
        # ------------------------------------------------------------
        self.train_noise_augment = bool(
            getattr(self.config, "TRAIN_NOISE_AUGMENT", False)
        )
        self.train_noise_snr_min = float(
            getattr(self.config, "TRAIN_NOISE_SNR_MIN", 0.0)
        )
        self.train_noise_snr_max = float(
            getattr(self.config, "TRAIN_NOISE_SNR_MAX", 20.0)
        )
        if self.train_noise_snr_min > self.train_noise_snr_max:
            raise ValueError(
                "TRAIN_NOISE_SNR_MIN 不能大于 TRAIN_NOISE_SNR_MAX。"
            )

        self.use_domain_augment = bool(
            getattr(self.config, "USE_DOMAIN_AUGMENT", False)
        )
        self.domain_aug_train_only = bool(
            getattr(self.config, "DOMAIN_AUG_TRAIN_ONLY", True)
        )
        self.domain_aug_prob = float(
            getattr(self.config, "DOMAIN_AUG_PROB", 0.5)
        )
        self.aug_amp_scale_min = float(
            getattr(self.config, "AUG_AMP_SCALE_MIN", 0.85)
        )
        self.aug_amp_scale_max = float(
            getattr(self.config, "AUG_AMP_SCALE_MAX", 1.15)
        )
        self.aug_amp_scale_per_modality = bool(
            getattr(self.config, "AUG_AMP_SCALE_PER_MODALITY", True)
        )
        self.aug_time_shift_max = int(
            getattr(self.config, "AUG_TIME_SHIFT_MAX", 64)
        )
        self.aug_time_shift_sync_modalities = bool(
            getattr(self.config, "AUG_TIME_SHIFT_SYNC_MODALITIES", True)
        )

        if not 0.0 <= self.domain_aug_prob <= 1.0:
            raise ValueError(
                f"DOMAIN_AUG_PROB 必须在 [0, 1] 内，但收到: {self.domain_aug_prob}"
            )
        if self.aug_amp_scale_min <= 0 or self.aug_amp_scale_max <= 0:
            raise ValueError("AUG_AMP_SCALE_MIN/MAX 必须大于 0。")
        if self.aug_amp_scale_min > self.aug_amp_scale_max:
            raise ValueError("AUG_AMP_SCALE_MIN 不能大于 AUG_AMP_SCALE_MAX。")
        if self.aug_time_shift_max < 0:
            raise ValueError("AUG_TIME_SHIFT_MAX 必须大于等于 0。")

        self.return_domain_label = bool(
            getattr(self.config, "RETURN_DOMAIN_LABEL", False)
        )
        self.return_sample_metadata = bool(
            getattr(self.config, "RETURN_SAMPLE_METADATA", False)
        )
        apply_in_single = bool(
            getattr(
                self.config,
                "APPLY_DOMAIN_AUGMENT_IN_SINGLE_CONDITION",
                False,
            )
        )
        self.enable_domain_augment_for_this_dataset = (
            self.use_domain_augment
            and (self.return_domain_label or apply_in_single)
            and (self.split == "train" or not self.domain_aug_train_only)
        )

        # ------------------------------------------------------------
        # 索引表与文件缓存
        # ------------------------------------------------------------
        self.samples: List[Dict[str, Any]] = []

        # 只保留少量最近使用的完整信号文件，避免多工况 + 多 worker 时
        # 把数百个 .mat 文件全部常驻内存。
        self.file_cache_max_files = int(
            getattr(self.config, "FILE_CACHE_MAX_FILES", 8)
        )
        if self.file_cache_max_files < 0:
            raise ValueError("FILE_CACHE_MAX_FILES 不能为负数。")
        self._file_cache: "OrderedDict[str, Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        self._build_dataset()

    # =====================================================================
    # 配置读取与协议检查
    # =====================================================================

    def _read_class_names(self) -> Dict[int, str]:
        raw = getattr(self.config, "CLASS_NAMES", None)
        if not isinstance(raw, dict) or not raw:
            return {idx: f"class_{idx}" for idx in range(self.num_classes)}
        return {int(k): str(v) for k, v in raw.items()}

    def _read_class_to_bearings(self) -> Dict[int, List[str]]:
        raw = getattr(self.config, "CLASS_TO_BEARINGS", None)

        if isinstance(raw, dict) and raw:
            return {
                int(class_id): [str(code).strip() for code in bearing_codes]
                for class_id, bearing_codes in raw.items()
            }

        # 兼容只配置了 bearing -> class 的旧式写法。
        bearing_map = getattr(self.config, "DATASET_CLASS_MAP", None)
        if not isinstance(bearing_map, dict) or not bearing_map:
            raise ValueError(
                "必须配置 CLASS_TO_BEARINGS，或至少配置 DATASET_CLASS_MAP。"
            )

        out = {class_id: [] for class_id in range(self.num_classes)}
        for bearing_code, class_id in bearing_map.items():
            out[int(class_id)].append(str(bearing_code).strip())
        return out

    def _read_bearing_to_class(self) -> Dict[str, int]:
        raw = getattr(self.config, "BEARING_TO_CLASS", None)
        if raw is None:
            raw = getattr(self.config, "DATASET_CLASS_MAP", None)

        if isinstance(raw, dict) and raw:
            return {
                str(bearing_code).strip(): int(class_id)
                for bearing_code, class_id in raw.items()
            }

        return {
            bearing_code: int(class_id)
            for class_id, bearing_codes in self.class_to_bearings.items()
            for bearing_code in bearing_codes
        }

    def _validate_class_mapping(self) -> None:
        expected_ids = list(range(self.num_classes))

        if sorted(self.class_names.keys()) != expected_ids:
            raise ValueError(
                f"CLASS_NAMES 的类别编号必须是 {expected_ids}，"
                f"但收到: {sorted(self.class_names.keys())}"
            )
        if sorted(self.class_to_bearings.keys()) != expected_ids:
            raise ValueError(
                f"CLASS_TO_BEARINGS 的类别编号必须是 {expected_ids}，"
                f"但收到: {sorted(self.class_to_bearings.keys())}"
            )

        all_bearings: List[str] = []
        for class_id in expected_ids:
            bearings = self.class_to_bearings[class_id]
            if not bearings:
                raise ValueError(f"类别 {class_id} 没有配置任何轴承。")
            if len(set(bearings)) != len(bearings):
                raise ValueError(
                    f"类别 {class_id} 的轴承列表存在重复项: {bearings}"
                )
            all_bearings.extend(bearings)

        if len(set(all_bearings)) != len(all_bearings):
            raise ValueError("同一个轴承不能同时属于多个类别。")

        generated = {
            bearing_code: class_id
            for class_id, bearing_codes in self.class_to_bearings.items()
            for bearing_code in bearing_codes
        }
        if generated != self.bearing_to_class:
            raise ValueError(
                "BEARING_TO_CLASS / DATASET_CLASS_MAP 与 "
                "CLASS_TO_BEARINGS 不一致。"
            )

    def _resolve_lobo_fold(self, fold_index: int) -> Dict[str, Any]:
        raw_test_folds = getattr(self.config, "LOBO_FOLDS", None)
        raw_val_folds = getattr(self.config, "LOBO_VAL_FOLDS", None)
        if not isinstance(raw_test_folds, (list, tuple)) or not raw_test_folds:
            raise ValueError("LOBO_FOLDS 必须是非空 list/tuple。")
        if not isinstance(raw_val_folds, (list, tuple)) or len(raw_val_folds) != len(raw_test_folds):
            raise ValueError("LOBO_VAL_FOLDS 必须与 LOBO_FOLDS 等长。")
        if fold_index < 0 or fold_index >= len(raw_test_folds):
            raise ValueError(
                f"LOBO_FOLD_INDEX 必须在 [0, {len(raw_test_folds) - 1}] 内，但收到: {fold_index}"
            )

        raw_test = raw_test_folds[fold_index]
        raw_val = raw_val_folds[fold_index]
        if not isinstance(raw_test, dict) or not isinstance(raw_val, dict):
            raise ValueError("LOBO_FOLDS 与 LOBO_VAL_FOLDS 的每一折都必须是 dict。")

        test_bearings = {int(k): str(v).strip() for k, v in raw_test.items()}
        val_bearings = {int(k): str(v).strip() for k, v in raw_val.items()}
        expected_ids = list(range(self.num_classes))
        if sorted(test_bearings.keys()) != expected_ids or sorted(val_bearings.keys()) != expected_ids:
            raise ValueError(f"第 {fold_index + 1} 折必须为每个类别同时指定验证与测试轴承。")

        train_bearings: Dict[int, List[str]] = {}
        source_bearings: Dict[int, List[str]] = {}
        for class_id in expected_ids:
            test_code = test_bearings[class_id]
            val_code = val_bearings[class_id]
            all_codes = self.class_to_bearings[class_id]
            if test_code not in all_codes or val_code not in all_codes:
                raise ValueError(
                    f"第 {fold_index + 1} 折类别 {class_id} 的 val/test 轴承不属于 {all_codes}。"
                )
            if test_code == val_code:
                raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 的验证与测试轴承相同。")
            source_codes = [code for code in all_codes if code != test_code]
            train_codes = [code for code in all_codes if code not in {test_code, val_code}]
            if len(train_codes) != 3:
                raise ValueError(
                    f"类别 {class_id} 应有 3 个训练轴承，但得到 {train_codes}。"
                )
            train_bearings[class_id] = train_codes
            source_bearings[class_id] = source_codes

        return {
            "fold_index": int(fold_index),
            "test_bearings": test_bearings,
            "val_bearings": val_bearings,
            "train_bearings": train_bearings,
            "source_bearings": source_bearings,
        }

    def _resolve_domain_label(self, condition: str) -> int:
        domain_to_id = getattr(self.config, "DOMAIN_TO_ID", None)
        if isinstance(domain_to_id, dict) and condition in domain_to_id:
            return int(domain_to_id[condition])

        conditions = getattr(self.config, "DOMAIN_CONDITIONS", None)
        if isinstance(conditions, (list, tuple)) and condition in conditions:
            return int(list(conditions).index(condition))

        return 0

    # =====================================================================
    # 路径扫描与标签提取
    # =====================================================================

    @staticmethod
    def _natural_sort_key(text: str) -> List[Any]:
        return [
            int(piece) if piece.isdigit() else piece.lower()
            for piece in re.split(r"([0-9]+)", text)
        ]

    def _extract_label_and_code(
        self,
        file_path: str,
    ) -> Tuple[int, Optional[str]]:
        """
        从路径中识别工况和轴承代码。

        返回：
            (class_label, bearing_code)
            未匹配时返回 (-1, None)
        """
        normalized_path = file_path.replace("\\", "/")
        basename = os.path.basename(file_path)

        if self.target_condition not in normalized_path:
            return -1, None

        # 先匹配文件名，再匹配完整路径；按长度倒序可避免潜在前缀冲突。
        codes = sorted(self.bearing_to_class.keys(), key=len, reverse=True)
        for bearing_code in codes:
            if bearing_code in basename:
                return int(self.bearing_to_class[bearing_code]), bearing_code

        for bearing_code in codes:
            if bearing_code in normalized_path:
                return int(self.bearing_to_class[bearing_code]), bearing_code

        return -1, None

    def _scan_files_by_bearing(self) -> Dict[int, Dict[str, List[str]]]:
        if not os.path.isdir(self.root_dir):
            raise FileNotFoundError(
                f"root_dir 不存在或不是目录: {self.root_dir}\n"
                "请检查 config.DATA_DIR。"
            )

        file_dict: Dict[int, Dict[str, List[str]]] = {
            class_id: {
                bearing_code: []
                for bearing_code in self.class_to_bearings[class_id]
            }
            for class_id in range(self.num_classes)
        }

        for root, _, files in os.walk(self.root_dir):
            for filename in files:
                if not filename.upper().endswith(".MAT"):
                    continue

                file_path = os.path.join(root, filename)
                label, bearing_code = self._extract_label_and_code(file_path)
                if label == -1 or bearing_code is None:
                    continue

                file_dict[label][bearing_code].append(file_path)

        for class_id in range(self.num_classes):
            for bearing_code in self.class_to_bearings[class_id]:
                file_dict[class_id][bearing_code] = sorted(
                    file_dict[class_id][bearing_code],
                    key=self._natural_sort_key,
                )

        return file_dict

    # =====================================================================
    # 坏文件记录
    # =====================================================================

    def _register_skipped_file(
        self,
        file_path: str,
        reason: str,
        error: Optional[Any] = None,
    ) -> None:
        label, bearing_code = self._extract_label_and_code(file_path)
        key = (file_path, reason, "" if error is None else str(error))
        if key in self._skipped_file_keys:
            return
        self._skipped_file_keys.add(key)

        row = {
            "fold": int(self.fold_index + 1),
            "condition": self.target_condition,
            "domain_label": int(self.domain_label),
            "split": self.split,
            "label": int(label),
            "bearing_code": bearing_code or "UNKNOWN",
            "file_path": file_path,
            "reason": reason,
            "error": "" if error is None else str(error),
        }
        self.skipped_files.append(row)

        print(f"⚠️ 跳过文件: {file_path}")
        print(f"   原因: {reason}")
        if error is not None:
            print(f"   错误: {error}")

    def _skip_or_raise(
        self,
        file_path: str,
        reason: str,
        error: Optional[Any] = None,
    ) -> Tuple[None, None]:
        if self.allow_skip_bad_files:
            self._register_skipped_file(file_path, reason, error)
            return None, None

        message = (
            f"文件读取失败且 ALLOW_SKIP_BAD_FILES=False: {file_path}\n"
            f"原因: {reason}"
        )
        if error is not None:
            message += f"\n原始错误: {error}"
        raise RuntimeError(message)

    # =====================================================================
    # .mat 读取与信号处理
    # =====================================================================

    def _matlab_value_to_string(self, value: Any) -> str:
        if value is None:
            return ""

        try:
            arr = np.asarray(value).squeeze()
            if arr.size == 0:
                return ""
            if arr.dtype.kind in {"U", "S"}:
                return "".join(arr.reshape(-1).astype(str).tolist())
            if arr.dtype == object:
                parts = [
                    self._matlab_value_to_string(item)
                    for item in arr.reshape(-1)
                ]
                return " ".join(part for part in parts if part)
            return str(arr.item() if arr.size == 1 else arr)
        except Exception:
            return str(value)

    @staticmethod
    def _safe_to_1d_float32(array_like: Any) -> np.ndarray:
        arr = np.asarray(array_like)

        if arr.dtype == object:
            pieces: List[np.ndarray] = []
            for item in arr.reshape(-1):
                item_arr = np.asarray(item).squeeze()
                if item_arr.size > 0:
                    pieces.append(item_arr.reshape(-1))
            if not pieces:
                return np.array([], dtype=np.float32)
            arr = np.concatenate(pieces, axis=0)
        else:
            arr = arr.squeeze()

        return np.ascontiguousarray(
            np.asarray(arr, dtype=np.float32).reshape(-1)
        )

    def _load_mat(
        self,
        file_path: str,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        返回：
            vibration: (1, L)
            current:   (IN_CHANNELS_CUR, L)
        """
        try:
            data = sio.loadmat(file_path)
            struct_key = next(
                (key for key in data.keys() if not key.startswith("__")),
                None,
            )
            if struct_key is None:
                return self._skip_or_raise(file_path, "未找到有效 struct_key")

            struct_arr = data[struct_key]
            if not isinstance(struct_arr, np.ndarray) or struct_arr.size == 0:
                return self._skip_or_raise(file_path, "struct 内容为空")

            struct_content = struct_arr[0, 0]
            if not (
                hasattr(struct_content, "dtype")
                and struct_content.dtype.names is not None
            ):
                return self._skip_or_raise(file_path, "struct 格式异常")
            if "Y" not in struct_content.dtype.names:
                return self._skip_or_raise(file_path, "未找到 Y 字段")

            vibration: Optional[np.ndarray] = None
            current_channels: List[np.ndarray] = []

            for item in struct_content["Y"].flat:
                if not (
                    hasattr(item, "dtype")
                    and item.dtype.names is not None
                    and "Data" in item.dtype.names
                ):
                    continue

                channel_data = self._safe_to_1d_float32(item["Data"])
                if channel_data.size == 0:
                    continue

                name_str = ""
                if "Name" in item.dtype.names:
                    name_str = self._matlab_value_to_string(
                        item["Name"]
                    ).lower()

                if "vibration" in name_str or "schwingung" in name_str:
                    vibration = channel_data
                elif "current" in name_str or "strom" in name_str:
                    current_channels.append(channel_data)

            in_channels_cur = int(getattr(self.config, "IN_CHANNELS_CUR", 2))
            if in_channels_cur <= 0:
                raise ValueError("IN_CHANNELS_CUR 必须大于 0。")

            if vibration is None:
                return self._skip_or_raise(
                    file_path,
                    "未找到 vibration/schwingung 通道",
                )
            if len(current_channels) < in_channels_cur:
                return self._skip_or_raise(
                    file_path,
                    "current/strom 通道不足；"
                    f"需要 {in_channels_cur} 个，但只找到 {len(current_channels)} 个。",
                )

            current_channels = current_channels[:in_channels_cur]
            min_len = min(
                int(vibration.shape[0]),
                *[int(channel.shape[0]) for channel in current_channels],
            )
            if min_len < self.seq_len:
                return self._skip_or_raise(
                    file_path,
                    f"信号长度不足一个窗口: min_len={min_len}, "
                    f"SEQUENCE_LENGTH={self.seq_len}",
                )

            vibration_out = (
                vibration[:min_len].reshape(1, -1).astype(np.float32)
            )
            current_out = np.vstack(
                [
                    channel[:min_len].reshape(1, -1)
                    for channel in current_channels
                ]
            ).astype(np.float32)

            return (
                np.ascontiguousarray(vibration_out),
                np.ascontiguousarray(current_out),
            )

        except Exception as exc:
            return self._skip_or_raise(
                file_path,
                "解析 .mat 文件异常",
                error=exc,
            )

    def _process_channels(
        self,
        vibration: np.ndarray,
        current: np.ndarray,
        file_path: Optional[str] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if vibration is None or current is None:
            return vibration, current

        try:
            if vibration.ndim != 2 or current.ndim != 2:
                raise ValueError(
                    "vibration/current 必须是二维数组，"
                    f"但收到 {vibration.shape} 和 {current.shape}。"
                )

            if vibration.shape[1] != current.shape[1]:
                min_len = min(vibration.shape[1], current.shape[1])
                vibration = vibration[:, :min_len]
                current = current[:, :min_len]

            if self.filter_power_freq:
                current = filtfilt(
                    self.notch_b,
                    self.notch_a,
                    current,
                    axis=1,
                ).astype(np.float32)

            total_len = int(vibration.shape[1])
            if self.use_transient_rejection and self.transient_ratio > 0:
                transient_len = int(total_len * self.transient_ratio)
                remain_len = total_len - 2 * transient_len
                if remain_len < self.seq_len:
                    raise ValueError(
                        "瞬态剔除后长度不足一个窗口: "
                        f"remain={remain_len}, seq_len={self.seq_len}"
                    )
                vibration = vibration[
                    :, transient_len: total_len - transient_len
                ]
                current = current[:, transient_len: total_len - transient_len]

            if (
                vibration.shape[1] < self.seq_len
                or current.shape[1] < self.seq_len
            ):
                raise ValueError(
                    "预处理后信号长度不足: "
                    f"vib={vibration.shape[1]}, cur={current.shape[1]}, "
                    f"seq_len={self.seq_len}"
                )

            return (
                np.ascontiguousarray(vibration.astype(np.float32)),
                np.ascontiguousarray(current.astype(np.float32)),
            )

        except Exception as exc:
            if file_path is not None:
                return self._skip_or_raise(
                    file_path,
                    "信号预处理失败",
                    error=exc,
                )
            raise

    def _load_and_process_file(
        self,
        file_path: str,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        vibration, current = self._load_mat(file_path)
        if vibration is None or current is None:
            return None, None
        return self._process_channels(
            vibration,
            current,
            file_path=file_path,
        )

    # =====================================================================
    # 文件验证、文件级 train/val 划分
    # =====================================================================

    def _get_window_starts(self, signal_length: int) -> np.ndarray:
        max_start = int(signal_length) - self.seq_len
        if max_start < 0:
            return np.array([], dtype=np.int64)
        return np.arange(
            0,
            max_start + 1,
            self.window_stride,
            dtype=np.int64,
        )

    def _validate_files_for_bearing(
        self,
        class_id: int,
        bearing_code: str,
        file_paths: Sequence[str],
    ) -> List[Dict[str, Any]]:
        valid_infos: List[Dict[str, Any]] = []

        for original_file_idx, file_path in enumerate(file_paths):
            vibration, current = self._load_and_process_file(file_path)
            if vibration is None or current is None:
                continue

            starts = self._get_window_starts(vibration.shape[1])
            if len(starts) == 0:
                self._register_skipped_file(
                    file_path,
                    "无法生成窗口："
                    f"signal_length={vibration.shape[1]}, "
                    f"SEQUENCE_LENGTH={self.seq_len}, "
                    f"WINDOW_STRIDE={self.window_stride}",
                )
                continue

            # 构建索引时只保存窗口元数据，不把完整信号常驻内存。
            valid_infos.append(
                {
                    "class_id": int(class_id),
                    "bearing_code": bearing_code,
                    "file_path": file_path,
                    "original_file_idx": int(original_file_idx),
                    "signal_length": int(vibration.shape[1]),
                    "num_windows": int(len(starts)),
                    "starts": starts,
                }
            )

        return valid_infos

    def _stable_bearing_seed(self, class_id: int, bearing_code: str) -> int:
        code_value = sum(
            (idx + 1) * ord(char)
            for idx, char in enumerate(bearing_code)
        )
        return int(
            self.file_split_seed
            + self.fold_index * 1_000_003
            + self.domain_label * 100_003
            + class_id * 10_007
            + code_value
        )

    def _split_train_val_files(
        self,
        class_id: int,
        bearing_code: str,
        valid_infos: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        对单个训练轴承的可读文件做确定性的文件级划分。

        train Dataset 与 val Dataset 会独立构建，但由于排序和随机种子相同，
        两次构建得到的文件集合完全一致。
        """
        infos = sorted(
            list(valid_infos),
            key=lambda item: self._natural_sort_key(item["file_path"]),
        )
        n_files = len(infos)
        min_required = (
            self.min_train_files_per_bearing
            + self.min_val_files_per_bearing
        )
        if n_files < min_required:
            message = (
                f"工况 {self.target_condition}，类别 {class_id}，轴承 {bearing_code} "
                f"只有 {n_files} 个可读文件，无法满足至少 "
                f"{self.min_train_files_per_bearing} 个 train 文件和 "
                f"{self.min_val_files_per_bearing} 个 val 文件。"
            )
            if self.raise_if_insufficient_valid_files:
                raise RuntimeError(message)
            print(f"⚠️ {message}")

        raw_n_val = int(round(n_files * self.val_file_ratio))
        max_n_val = max(0, n_files - self.min_train_files_per_bearing)
        n_val = max(self.min_val_files_per_bearing, raw_n_val)
        n_val = min(n_val, max_n_val)

        if n_val < self.min_val_files_per_bearing:
            raise RuntimeError(
                f"轴承 {bearing_code} 无法分出足够的验证文件: n_val={n_val}。"
            )

        rng = random.Random(self._stable_bearing_seed(class_id, bearing_code))
        shuffled_indices = list(range(n_files))
        rng.shuffle(shuffled_indices)
        val_index_set = set(shuffled_indices[:n_val])

        train_infos = [
            info for idx, info in enumerate(infos) if idx not in val_index_set
        ]
        val_infos = [
            info for idx, info in enumerate(infos) if idx in val_index_set
        ]

        if len(train_infos) < self.min_train_files_per_bearing:
            raise RuntimeError(
                f"轴承 {bearing_code} 的训练文件数不足: {len(train_infos)}。"
            )
        if len(val_infos) < self.min_val_files_per_bearing:
            raise RuntimeError(
                f"轴承 {bearing_code} 的验证文件数不足: {len(val_infos)}。"
            )

        train_paths = {info["file_path"] for info in train_infos}
        val_paths = {info["file_path"] for info in val_infos}
        overlap = train_paths & val_paths
        if overlap:
            raise RuntimeError(
                f"文件级划分发生泄漏，train/val 重叠文件: {sorted(overlap)}"
            )

        return train_infos, val_infos

    def _select_valid_infos_for_split(
        self,
        scanned: Dict[int, Dict[str, List[str]]],
    ) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
        """
        实验 1 使用完整轴承 3/1/1；其他兼容协议继续在四个 source 轴承内做文件级 train/val。
        """
        selected: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
            class_id: {} for class_id in range(self.num_classes)
        }

        for class_id in range(self.num_classes):
            if self.use_dedicated_val_bearing:
                if self.split == "train":
                    allowed_bearings = list(self.fold_definition["train_bearings"][class_id])
                elif self.split == "val":
                    allowed_bearings = [self.val_bearings[class_id]]
                elif self.split == "test":
                    allowed_bearings = [self.test_bearings[class_id]]
                else:
                    raise ValueError(f"未知 split: {self.split}")
            else:
                allowed_bearings = (
                    [self.test_bearings[class_id]]
                    if self.split == "test"
                    else list(self.fold_definition["source_bearings"][class_id])
                )

            for bearing_code in allowed_bearings:
                matched_files = scanned[class_id].get(bearing_code, [])
                if not matched_files:
                    raise FileNotFoundError(
                        f"没有找到工况 {self.target_condition}、轴承 {bearing_code} 对应的 .mat 文件。"
                    )
                valid_infos = self._validate_files_for_bearing(
                    class_id=class_id,
                    bearing_code=bearing_code,
                    file_paths=matched_files,
                )
                if not valid_infos:
                    raise RuntimeError(f"轴承 {bearing_code} 没有任何可读文件。")

                if not self.use_dedicated_val_bearing and self.split in {"train", "val"}:
                    train_infos, val_infos = self._split_train_val_files(
                        class_id=class_id,
                        bearing_code=bearing_code,
                        valid_infos=valid_infos,
                    )
                    selected[class_id][bearing_code] = (
                        train_infos if self.split == "train" else val_infos
                    )
                else:
                    selected[class_id][bearing_code] = list(valid_infos)

        return selected

    # =====================================================================
    # 分层均衡窗口抽样
    # =====================================================================

    @staticmethod
    def _select_indices_uniformly(
        total_count: int,
        select_count: int,
    ) -> np.ndarray:
        if select_count <= 0:
            return np.array([], dtype=np.int64)
        if total_count < select_count:
            raise ValueError(
                f"候选窗口不足: total_count={total_count}, "
                f"select_count={select_count}"
            )
        if select_count == 1:
            return np.array([total_count // 2], dtype=np.int64)

        raw = np.linspace(0, total_count - 1, select_count)
        indices = np.rint(raw).astype(np.int64)
        indices = np.clip(indices, 0, total_count - 1)

        if len(np.unique(indices)) != select_count:
            chosen: List[int] = []
            used = set()
            all_indices = np.arange(total_count, dtype=np.int64)
            for position in raw:
                for idx in np.argsort(np.abs(all_indices - position)):
                    idx_int = int(idx)
                    if idx_int not in used:
                        used.add(idx_int)
                        chosen.append(idx_int)
                        break
            indices = np.asarray(sorted(chosen), dtype=np.int64)

        if len(indices) != select_count or len(np.unique(indices)) != select_count:
            raise RuntimeError(
                "均匀窗口索引生成失败: "
                f"total_count={total_count}, select_count={select_count}"
            )
        return indices

    @staticmethod
    def _round_robin_allocate(
        keys: Sequence[str],
        capacities: Dict[str, int],
        total_count: int,
        rng: random.Random,
    ) -> Dict[str, int]:
        if total_count < 0:
            raise ValueError("total_count 不能为负数。")
        if not keys and total_count > 0:
            raise ValueError("没有可用对象，无法分配样本。")

        allocation = {key: 0 for key in keys}
        total_capacity = sum(max(0, int(capacities[key])) for key in keys)
        if total_capacity < total_count:
            raise ValueError(
                f"总窗口容量不足: capacity={total_capacity}, required={total_count}"
            )

        remaining = int(total_count)
        while remaining > 0:
            active = [
                key
                for key in keys
                if allocation[key] < int(capacities[key])
            ]
            if not active:
                raise RuntimeError(
                    f"样本分配失败，仍有 {remaining} 个样本未分配。"
                )

            cycle = list(active)
            rng.shuffle(cycle)
            for key in cycle:
                if remaining <= 0:
                    break
                if allocation[key] >= int(capacities[key]):
                    continue
                allocation[key] += 1
                remaining -= 1

        return allocation

    def _build_samples_for_class(
        self,
        class_id: int,
        infos_by_bearing: Dict[str, List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        if not infos_by_bearing:
            raise RuntimeError(f"类别 {class_id} 当前 split 没有可用轴承。")

        bearing_codes = sorted(infos_by_bearing.keys(), key=self._natural_sort_key)
        bearing_capacities = {
            bearing_code: sum(
                int(info["num_windows"])
                for info in infos_by_bearing[bearing_code]
            )
            for bearing_code in bearing_codes
        }

        total_capacity = sum(bearing_capacities.values())
        if total_capacity < self.target_samples_per_class:
            message = (
                f"工况 {self.target_condition}，split={self.split}，"
                f"类别 {class_id} 的候选窗口不足："
                f"capacity={total_capacity}, "
                f"required={self.target_samples_per_class}。"
            )
            if self.raise_if_insufficient_samples:
                raise RuntimeError(message)
            print(f"⚠️ {message}")

        rng_bearing = random.Random(
            self.seed
            + self.fold_index * 2_000_003
            + self.domain_label * 200_003
            + class_id * 20_011
            + {"train": 101, "val": 211, "test": 307}[self.split]
        )

        if self.sample_selection == "balanced_across_bearings_and_files":
            allocation_by_bearing = self._round_robin_allocate(
                keys=bearing_codes,
                capacities=bearing_capacities,
                total_count=self.target_samples_per_class,
                rng=rng_bearing,
            )
        else:
            # 旧策略：将所有文件看作同一层级。这里先按容量比例给轴承，
            # 最终仍会在文件之间 round-robin。
            allocation_by_bearing = {code: 0 for code in bearing_codes}
            remaining = self.target_samples_per_class
            ordered = list(bearing_codes)
            while remaining > 0:
                progressed = False
                for bearing_code in ordered:
                    if (
                        allocation_by_bearing[bearing_code]
                        < bearing_capacities[bearing_code]
                    ):
                        allocation_by_bearing[bearing_code] += 1
                        remaining -= 1
                        progressed = True
                        if remaining == 0:
                            break
                if not progressed:
                    raise RuntimeError("按文件均衡策略分配失败。")

        selected_samples: List[Dict[str, Any]] = []

        for bearing_position, bearing_code in enumerate(bearing_codes):
            target_for_bearing = int(allocation_by_bearing[bearing_code])
            if target_for_bearing <= 0:
                continue

            file_infos = list(infos_by_bearing[bearing_code])
            file_infos = sorted(
                file_infos,
                key=lambda item: self._natural_sort_key(item["file_path"]),
            )
            file_keys = [info["file_path"] for info in file_infos]
            file_capacities = {
                info["file_path"]: int(info["num_windows"])
                for info in file_infos
            }
            rng_files = random.Random(
                self.seed
                + self.fold_index * 3_000_017
                + self.domain_label * 300_007
                + class_id * 30_013
                + bearing_position * 3_007
                + {"train": 401, "val": 503, "test": 601}[self.split]
            )
            allocation_by_file = self._round_robin_allocate(
                keys=file_keys,
                capacities=file_capacities,
                total_count=target_for_bearing,
                rng=rng_files,
            )

            for file_idx, info in enumerate(file_infos):
                file_path = info["file_path"]
                required_count = int(allocation_by_file[file_path])
                if required_count <= 0:
                    continue

                starts = info["starts"]
                chosen_indices = self._select_indices_uniformly(
                    total_count=len(starts),
                    select_count=required_count,
                )
                for local_index in chosen_indices:
                    start = int(starts[int(local_index)])
                    selected_samples.append(
                        {
                            "split": self.split,
                            "fold": int(self.fold_index + 1),
                            "label": int(class_id),
                            "class_name": self.class_names[class_id],
                            "bearing_code": bearing_code,
                            "bearing_id": int(self.bearing_to_id[bearing_code]),
                            "bearing_role": (
                                f"{self.split}_bearing"
                                if self.use_dedicated_val_bearing
                                else ("test_bearing" if self.split == "test" else "train_bearing")
                            ),
                            "file_path": file_path,
                            "file_idx": int(file_idx),
                            "original_file_idx": int(
                                info["original_file_idx"]
                            ),
                            "start": start,
                            "end": start + self.seq_len,
                            "condition": self.target_condition,
                            "domain_label": int(self.domain_label),
                        }
                    )

        if (
            self.require_full_class_balance
            and len(selected_samples) != self.target_samples_per_class
        ):
            raise RuntimeError(
                f"类别 {class_id} 最终生成 {len(selected_samples)} 个样本，"
                f"但期望 {self.target_samples_per_class} 个。"
            )

        # 固定打乱，避免同一轴承/文件的窗口连续排列。
        rng_output = random.Random(
            self.seed
            + self.fold_index * 4_000_037
            + self.domain_label * 400_009
            + class_id * 40_009
            + {"train": 701, "val": 809, "test": 907}[self.split]
        )
        rng_output.shuffle(selected_samples)
        return selected_samples

    # =====================================================================
    # 泄漏检查与日志
    # =====================================================================

    def _assert_bearing_isolation(self, samples: Sequence[Dict[str, Any]]) -> None:
        if self.split_mode != "leave_one_bearing_out":
            return

        for class_id in range(self.num_classes):
            actual = {
                sample["bearing_code"]
                for sample in samples
                if int(sample["label"]) == class_id
            }
            if self.use_dedicated_val_bearing:
                if self.split == "train":
                    expected = set(self.fold_definition["train_bearings"][class_id])
                elif self.split == "val":
                    expected = {self.val_bearings[class_id]}
                else:
                    expected = {self.test_bearings[class_id]}
            else:
                expected = (
                    {self.test_bearings[class_id]}
                    if self.split == "test"
                    else set(self.fold_definition["source_bearings"][class_id])
                )
            if actual != expected:
                raise RuntimeError(
                    f"{self.split} 集类别 {class_id} 轴承集合错误：actual={actual}, expected={expected}"
                )

    def _manifest_path(self) -> str:
        processed_dir = str(
            getattr(self.config, "PROCESSED_DATA_PATH", "data/processed/")
        )
        os.makedirs(processed_dir, exist_ok=True)
        protocol = str(
            getattr(self.config, "DATA_PROTOCOL", "pu_multi_condition")
        )
        filename = (
            f"{protocol}_experiment1_lobo_"
            f"fold{self.fold_index + 1}_"
            f"{self.target_condition}_{self.split}_"
            f"seed{self.seed}_len{self.seq_len}_stride{self.window_stride}_"
            f"manifest.csv"
        )
        return os.path.join(processed_dir, filename)

    def _save_manifest(self) -> None:
        path = self._manifest_path()
        fieldnames = [
            "split",
            "fold",
            "condition",
            "domain_label",
            "label",
            "class_name",
            "bearing_code",
            "bearing_id",
            "bearing_role",
            "file_path",
            "file_idx",
            "original_file_idx",
            "start",
            "end",
        ]

        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for sample in self.samples:
                writer.writerow({key: sample.get(key, "") for key in fieldnames})

        print(f"📝 样本清单已保存: {path}")

    def _skipped_files_path(self) -> str:
        log_dir = str(
            getattr(
                self.config,
                "SKIPPED_FILES_LOG_DIR",
                "results/skipped_files",
            )
        )
        os.makedirs(log_dir, exist_ok=True)

        base_name = str(
            getattr(
                self.config,
                "SKIPPED_FILES_LOG_NAME",
                "pu_skipped_files.csv",
            )
        )
        stem, ext = os.path.splitext(base_name)
        ext = ext or ".csv"
        filename = (
            f"{stem}_fold{self.fold_index + 1}_"
            f"{self.target_condition}_{self.split}_seed{self.seed}{ext}"
        )
        return os.path.join(log_dir, filename)

    def _save_skipped_files_log(self) -> None:
        if not self.log_skipped_files:
            return

        path = self._skipped_files_path()
        fieldnames = [
            "fold",
            "condition",
            "domain_label",
            "split",
            "label",
            "bearing_code",
            "file_path",
            "reason",
            "error",
        ]
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.skipped_files:
                writer.writerow({key: row.get(key, "") for key in fieldnames})

        print(
            f"🧾 坏文件日志已保存: {path} | skipped={len(self.skipped_files)}"
        )

    # =====================================================================
    # 主构建流程
    # =====================================================================

    def _print_protocol_header(self) -> None:
        protocol_title = (
            f"Experiment 1 3/1/1 Fold {self.fold_index + 1}"
            if self.use_dedicated_val_bearing
            else f"Compatible source-file validation Fold {self.fold_index + 1}"
        )
        validation_unit = (
            "complete unseen bearing"
            if self.use_dedicated_val_bearing
            else "independent .mat files inside source bearings"
        )
        print("\n" + "=" * 100)
        print(f"🔍 构建 PU Dataset [{self.split.upper()}] | {protocol_title}")
        print("-" * 100)
        print(f"Root dir:             {self.root_dir}")
        print(f"Condition:            {self.target_condition}")
        print(f"Domain label:         {self.domain_label}")
        print(f"Split mode:           {self.split_mode}")
        print(f"Target/class:         {self.target_samples_per_class}")
        print(f"Sequence length:      {self.seq_len}")
        print(f"Window stride:        {self.window_stride}")
        print(f"Validation unit:      {validation_unit}")
        print(f"Sample selection:     {self.sample_selection}")
        print(f"Normalization:        {self.normalization}")
        print(f"Return domain label:  {self.return_domain_label}")
        print(f"Return metadata:      {self.return_sample_metadata}")
        print(f"Domain augmentation:  {self.enable_domain_augment_for_this_dataset}")

        for class_id in range(self.num_classes):
            if self.use_dedicated_val_bearing:
                split_text = (
                    f"train={self.train_bearings[class_id]} | "
                    f"val={self.val_bearings[class_id]} | "
                    f"test={self.test_bearings[class_id]}"
                )
            else:
                split_text = (
                    f"source_train_val={self.train_bearings[class_id]} | "
                    f"test={self.test_bearings[class_id]}"
                )
            print(f"Class {class_id} ({self.class_names[class_id]}): {split_text}")
        print("=" * 100)

    def _build_dataset(self) -> None:
        self._print_protocol_header()
        scanned = self._scan_files_by_bearing()

        print("\n📁 当前工况文件扫描结果：")
        for class_id in range(self.num_classes):
            for bearing_code in self.class_to_bearings[class_id]:
                count = len(scanned[class_id][bearing_code])
                if bearing_code == self.test_bearings[class_id]:
                    role = "TEST"
                elif self.use_dedicated_val_bearing and bearing_code == self.val_bearings[class_id]:
                    role = "VAL"
                else:
                    role = "TRAIN"
                print(
                    f"  Class {class_id} | {bearing_code:>4s} | "
                    f"role={role:<5s} | matched_files={count}"
                )

        selected_infos = self._select_valid_infos_for_split(scanned)

        print("\n🧩 当前 split 可用文件：")
        for class_id in range(self.num_classes):
            for bearing_code, infos in selected_infos[class_id].items():
                capacity = sum(int(info["num_windows"]) for info in infos)
                print(
                    f"  {self.split.upper():>5s} | Class {class_id} | "
                    f"{bearing_code:>4s} | files={len(infos):2d} | "
                    f"window_capacity={capacity}"
                )

        all_samples: List[Dict[str, Any]] = []
        for class_id in range(self.num_classes):
            class_samples = self._build_samples_for_class(
                class_id=class_id,
                infos_by_bearing=selected_infos[class_id],
            )
            all_samples.extend(class_samples)

            bearing_counts: Dict[str, int] = {}
            for sample in class_samples:
                code = sample["bearing_code"]
                bearing_counts[code] = bearing_counts.get(code, 0) + 1

            print(
                f"  ✅ {self.split.upper():>5s} | Class {class_id} "
                f"({self.class_names[class_id]}) | "
                f"samples={len(class_samples)} | "
                f"bearing_counts={bearing_counts}"
            )

        # 固定打乱整个 split，类别之间也不连续。
        rng_all = random.Random(
            self.seed
            + self.fold_index * 5_000_057
            + self.domain_label * 500_009
            + {"train": 1009, "val": 1103, "test": 1201}[self.split]
        )
        rng_all.shuffle(all_samples)
        self.samples = all_samples

        self._assert_bearing_isolation(self.samples)

        expected_total = self.target_samples_per_class * self.num_classes
        if self.require_full_class_balance and len(self.samples) != expected_total:
            raise RuntimeError(
                f"当前 split 总样本数为 {len(self.samples)}，"
                f"但期望 {expected_total}。"
            )

        self._save_manifest()
        self._save_skipped_files_log()

        print("\n📊 当前 split 汇总：")
        for class_id in range(self.num_classes):
            class_samples = [
                sample
                for sample in self.samples
                if int(sample["label"]) == class_id
            ]
            bearings = sorted(
                {sample["bearing_code"] for sample in class_samples},
                key=self._natural_sort_key,
            )
            files = {sample["file_path"] for sample in class_samples}
            print(
                f"  Class {class_id} ({self.class_names[class_id]}): "
                f"samples={len(class_samples)}, bearings={bearings}, "
                f"used_files={len(files)}"
            )

        print(
            f"\n✅ Fold {self.fold_index + 1} | {self.target_condition} | "
            f"{self.split.upper()} 总样本数: {len(self.samples)}"
        )
        print("=" * 100 + "\n")

    # =====================================================================
    # 归一化与增强
    # =====================================================================

    @staticmethod
    def _normalize_instance_zscore(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / (std + 1e-8)

    def _apply_normalization(
        self,
        vibration: torch.Tensor,
        current: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.normalization == "none":
            return vibration, current
        if self.normalization == "instance_zscore":
            return (
                self._normalize_instance_zscore(vibration),
                self._normalize_instance_zscore(current),
            )
        raise ValueError(f"未知 NORMALIZATION: {self.normalization}")

    @staticmethod
    def _add_awgn(
        tensor_data: torch.Tensor,
        snr_min: float,
        snr_max: float,
    ) -> torch.Tensor:
        snr = float(np.random.uniform(snr_min, snr_max))
        signal_power = torch.mean(tensor_data ** 2)
        if signal_power.item() <= 1e-12:
            return tensor_data
        noise_power = signal_power / (10 ** (snr / 10.0))
        noise = torch.randn_like(tensor_data) * torch.sqrt(
            noise_power + 1e-12
        )
        return tensor_data + noise

    @staticmethod
    def _sample_uniform_float(low: float, high: float) -> float:
        if abs(high - low) <= 1e-12:
            return float(low)
        return float(torch.empty(1).uniform_(low, high).item())

    def _apply_domain_augment(
        self,
        vibration: torch.Tensor,
        current: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.enable_domain_augment_for_this_dataset:
            return vibration, current
        if torch.rand(1).item() > self.domain_aug_prob:
            return vibration, current

        if self.aug_amp_scale_per_modality:
            vibration_scale = self._sample_uniform_float(
                self.aug_amp_scale_min,
                self.aug_amp_scale_max,
            )
            current_scale = self._sample_uniform_float(
                self.aug_amp_scale_min,
                self.aug_amp_scale_max,
            )
        else:
            shared_scale = self._sample_uniform_float(
                self.aug_amp_scale_min,
                self.aug_amp_scale_max,
            )
            vibration_scale = shared_scale
            current_scale = shared_scale

        vibration = vibration * vibration_scale
        current = current * current_scale

        if self.aug_time_shift_max > 0:
            shift = int(
                torch.randint(
                    low=-self.aug_time_shift_max,
                    high=self.aug_time_shift_max + 1,
                    size=(1,),
                ).item()
            )
            if shift != 0:
                vibration = torch.roll(vibration, shifts=shift, dims=1)
                if self.aug_time_shift_sync_modalities:
                    current = torch.roll(current, shifts=shift, dims=1)
                else:
                    current_shift = int(
                        torch.randint(
                            low=-self.aug_time_shift_max,
                            high=self.aug_time_shift_max + 1,
                            size=(1,),
                        ).item()
                    )
                    current = torch.roll(
                        current,
                        shifts=current_shift,
                        dims=1,
                    )

        return vibration, current

    # =====================================================================
    # PyTorch Dataset API
    # =====================================================================

    def __len__(self) -> int:
        return len(self.samples)

    def _get_file_from_cache(
        self,
        file_path: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if file_path in self._file_cache:
            vibration, current = self._file_cache.pop(file_path)
            self._file_cache[file_path] = (vibration, current)
            return vibration, current

        vibration, current = self._load_and_process_file(file_path)
        if vibration is None or current is None:
            raise RuntimeError(f"读取样本文件失败: {file_path}")

        if self.file_cache_max_files > 0:
            self._file_cache[file_path] = (vibration, current)
            while len(self._file_cache) > self.file_cache_max_files:
                self._file_cache.popitem(last=False)

        return vibration, current

    def __getitem__(self, index: int):
        sample = self.samples[index]
        file_path = sample["file_path"]
        start = int(sample["start"])
        end = int(sample["end"])
        label = int(sample["label"])
        domain_label = int(sample.get("domain_label", self.domain_label))
        bearing_id = int(sample["bearing_id"])

        vibration, current = self._get_file_from_cache(file_path)
        if end > vibration.shape[1] or end > current.shape[1]:
            raise RuntimeError(
                f"窗口越界: {file_path}, start={start}, end={end}, "
                f"vib_len={vibration.shape[1]}, cur_len={current.shape[1]}"
            )

        vibration_crop = vibration[:, start:end].copy()
        current_crop = current[:, start:end].copy()
        if (
            vibration_crop.shape[1] != self.seq_len
            or current_crop.shape[1] != self.seq_len
        ):
            raise RuntimeError(
                f"窗口长度异常: {file_path}, "
                f"vibration={vibration_crop.shape}, current={current_crop.shape}, "
                f"expected={self.seq_len}"
            )

        vibration_tensor = torch.from_numpy(vibration_crop).float()
        current_tensor = torch.from_numpy(current_crop).float()
        label_tensor = torch.tensor(label, dtype=torch.long)
        domain_tensor = torch.tensor(domain_label, dtype=torch.long)
        bearing_tensor = torch.tensor(bearing_id, dtype=torch.long)

        vibration_tensor, current_tensor = self._apply_normalization(
            vibration_tensor,
            current_tensor,
        )
        vibration_tensor, current_tensor = self._apply_domain_augment(
            vibration_tensor,
            current_tensor,
        )

        if self.split == "train" and self.train_noise_augment:
            vibration_tensor = self._add_awgn(
                vibration_tensor,
                self.train_noise_snr_min,
                self.train_noise_snr_max,
            )
            current_tensor = self._add_awgn(
                current_tensor,
                self.train_noise_snr_min,
                self.train_noise_snr_max,
            )

        if self.return_sample_metadata:
            return (
                vibration_tensor,
                current_tensor,
                label_tensor,
                domain_tensor,
                bearing_tensor,
                file_path,
            )

        if self.return_domain_label:
            return vibration_tensor, current_tensor, label_tensor, domain_tensor

        return vibration_tensor, current_tensor, label_tensor
