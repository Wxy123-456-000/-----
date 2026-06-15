# 文件路径：code/utils/config.py

import torch


class Config:
    """
    PU 四工况三分类实验统一配置。

    当前首先实现实验 1：多工况留一轴承五折交叉验证。

    三分类：
        0 = 健康
        1 = 内圈故障
        2 = 外圈故障

    每一折：
        - 每类 5 个轴承中固定 3 个训练、1 个完整未见验证、1 个完整未见测试；
        - train / val / test 按轴承身份严格隔离；
        - 测试轴承的所有工况、文件和窗口均不得进入训练或验证；
        - 四个工况全部参与训练、验证和测试。

    实验 2 的跨工况配置暂时保留，后续在实验 1 跑通后继续修改。
    """

    # ============================================================
    # Basic signal settings
    # ============================================================
    SAMPLE_RATE = 64000
    SEQUENCE_LENGTH = 4096
    WINDOW_STRIDE = 4096

    # ============================================================
    # Dataset / protocol settings
    # ============================================================
    DATA_PROTOCOL = "pu_multi_condition_experiments"

    # 单工况 baseline 默认工况，只影响 train.py。
    TARGET_CONDITION = "N15_M07_F10"

    # 四个工况必须全部保留。
    DOMAIN_CONDITIONS = [
        "N15_M07_F10",
        "N09_M07_F10",
        "N15_M07_F04",
        "N15_M01_F10",
    ]

    DOMAIN_TO_ID = {
        "N15_M07_F10": 0,
        "N09_M07_F10": 1,
        "N15_M07_F04": 2,
        "N15_M01_F10": 3,
    }

    ID_TO_DOMAIN = {
        0: "N15_M07_F10",
        1: "N09_M07_F10",
        2: "N15_M07_F04",
        3: "N15_M01_F10",
    }

    NUM_DOMAINS = len(DOMAIN_CONDITIONS)

    # 主实验模式：
    #   "single_condition"      : 单工况 baseline，不作为主结论
    #   "mixed_condition"       : 实验 1，四工况混合闭集
    #   "leave_one_domain_out"  : 实验 2，四工况留一跨工况泛化
    #   "ablation"              : 消融实验，当前轮次不展开
    EXPERIMENT_MODE = "mixed_condition"
    DOMAIN_TRANSFER_MODE = "mixed_condition"

    VALID_EXPERIMENT_MODES = {
        "single_condition",
        "mixed_condition",
        "leave_one_domain_out",
        "ablation",
    }

    MIXED_CONDITION_MODE_NAME = "mixed_condition"
    LEAVE_ONE_DOMAIN_OUT_MODE_NAME = "leave_one_domain_out"

    # leave-one-domain-out 中使用 source-domain balanced validation 做模型选择。
    USE_DOMAIN_BALANCED_VAL = True
    MODEL_SELECTION_METRIC = "val_macro_f1"
    MODEL_SELECTION_TIE_BREAKER = "val_loss"
    MIXED_MODEL_SELECTION_METRIC = "val_macro_f1"
    MIXED_MODEL_SELECTION_TIE_BREAKER = "val_loss"
    LODO_MODEL_SELECTION_METRIC = "domain_balanced_val_accuracy"
    LODO_MODEL_SELECTION_TIE_BREAKER = "domain_balanced_val_loss"

    # target domain 严格隔离。
    STRICT_TARGET_DOMAIN_ISOLATION = True

    # ============================================================
    # Experiment 1 / Experiment 2 switches
    # ============================================================
    # 实验 1：四工况混合、未见轴承验证与测试。
    MIXED_USE_SUPCON = True
    MIXED_USE_DOMAIN_AUGMENT = True

    # 实验 2：leave-one-domain-out 跨工况泛化。
    # 默认启用 SupCon + light domain augment，作为主跨域泛化实验。
    LODO_USE_SUPCON = True
    LODO_USE_DOMAIN_AUGMENT = True

    # 正式实验不允许悄悄跳过失败的 LODO 任务。
    # 如果某个 target task 失败，应直接报错，方便定位问题。
    SKIP_FAILED_DOMAIN_TASKS = False

    # CLI 临时强制关闭开关。默认不启用；由 train_domain_transfer.py / train_ablation.py 设置。
    FORCE_DISABLE_SUPCON = False
    FORCE_DISABLE_DOMAIN_AUGMENT = False

    # ============================================================
    # Experiment 1: multi-condition leave-one-bearing-out protocol
    # ============================================================
    # 保持 mixed_condition 作为实验模式名称；真正的数据划分协议由 SPLIT_MODE 指定。
    MIXED_CONDITION_SPLIT_PROTOCOL = "leave_one_bearing_out"
    SPLIT_MODE = "leave_one_bearing_out"

    # 实验 1 使用完整未见验证轴承；LODO clone 会将其临时关闭以保留旧文件级验证。
    USE_DEDICATED_VAL_BEARING = True

    # 五折中的当前折，取值 0~4。训练入口后续会自动循环 5 折；
    # 单独调试 Dataset 时可直接修改该值。
    LOBO_NUM_FOLDS = 5
    LOBO_FOLD_INDEX = 0

    # 固定五折测试轴承；每个轴承恰好作为测试轴承一次。
    LOBO_FOLDS = [
        {0: "K001", 1: "KI04", 2: "KA04"},
        {0: "K002", 1: "KI14", 2: "KA15"},
        {0: "K003", 1: "KI16", 2: "KA16"},
        {0: "K004", 1: "KI18", 2: "KA22"},
        {0: "K005", 1: "KI21", 2: "KA30"},
    ]

    # 与测试折循环错开一位，形成固定 3/1/1 训练/验证/测试轴承划分。
    LOBO_VAL_FOLDS = [
        {0: "K002", 1: "KI14", 2: "KA15"},
        {0: "K003", 1: "KI16", 2: "KA16"},
        {0: "K004", 1: "KI18", 2: "KA22"},
        {0: "K005", 1: "KI21", 2: "KA30"},
        {0: "K001", 1: "KI04", 2: "KA04"},
    ]

    # 以下文件级验证参数仅为旧协议/实验 2 兼容保留；实验 1 不再使用。
    LOBO_VAL_FILE_RATIO = 0.20
    LOBO_FILE_SPLIT_SEED = 42
    LOBO_MIN_TRAIN_FILES_PER_BEARING = 1
    LOBO_MIN_VAL_FILES_PER_BEARING = 1
    STRICT_TEST_BEARING_ISOLATION = True

    # 每个工况、每个三分类类别的固定窗口数。
    TRAIN_SAMPLES_PER_CLASS = 3000
    VAL_SAMPLES_PER_CLASS = 1000
    TEST_SAMPLES_PER_CLASS = 1000
    SAMPLES_PER_CLASS = (
        TRAIN_SAMPLES_PER_CLASS + VAL_SAMPLES_PER_CLASS + TEST_SAMPLES_PER_CLASS
    )

    SAMPLE_SELECTION = "balanced_across_bearings_and_files"

    USE_TRANSIENT_REJECTION = False
    TRANSIENT_RATIO = 0.0

    NORMALIZATION = "instance_zscore"

    # ============================================================
    # Bad-file handling
    # ============================================================
    ALLOW_SKIP_BAD_FILES = True
    MIN_VALID_FILES_PER_CLASS = 15
    REQUIRE_FULL_CLASS_BALANCE = True

    LOG_SKIPPED_FILES = True
    SAVE_SKIPPED_FILES = True
    SKIPPED_FILES_LOG_DIR = "results/skipped_files"
    SKIPPED_FILES_LOG_NAME = "pu_skipped_files.csv"

    RAISE_IF_INSUFFICIENT_VALID_FILES = True
    RAISE_IF_INSUFFICIENT_SAMPLES = True

    # ============================================================
    # Data augmentation
    # ============================================================
    # 普通 AWGN 噪声增强默认关闭。
    TRAIN_NOISE_AUGMENT = False
    TRAIN_NOISE_SNR_MIN = 0
    TRAIN_NOISE_SNR_MAX = 20

    # 轻量工况扰动增强。
    # 具体是否启用由实验协议覆盖：
    #   实验 1 mixed_condition      -> MIXED_USE_DOMAIN_AUGMENT
    #   实验 2 leave_one_domain_out -> LODO_USE_DOMAIN_AUGMENT
    USE_DOMAIN_AUGMENT = True
    DOMAIN_AUG_TRAIN_ONLY = True
    DOMAIN_AUG_PROB = 0.5

    AUG_AMP_SCALE_MIN = 0.90
    AUG_AMP_SCALE_MAX = 1.10
    AUG_AMP_SCALE_PER_MODALITY = True

    AUG_TIME_SHIFT_MAX = 256
    AUG_TIME_SHIFT_SYNC_MODALITIES = True

    APPLY_DOMAIN_AUGMENT_IN_SINGLE_CONDITION = False

    USE_TIME_STRETCH = False
    USE_FREQUENCY_MASKING = False
    USE_STRONG_RANDOM_CROP = False

    FILTER_POWER_FREQ = False
    POWER_FREQ = 50

    # ============================================================
    # Modality settings
    # ============================================================
    IN_CHANNELS_VIB = 1
    IN_CHANNELS_CUR = 2

    IN_CHANNELS_MODALITY_1 = IN_CHANNELS_VIB
    IN_CHANNELS_MODALITY_2 = IN_CHANNELS_CUR

    MODALITY_1_NAME = "Vibration"
    MODALITY_2_NAME = "Current"

    # 可选：
    #   "both"
    #   "modality_1_only"
    #   "modality_2_only"
    ACTIVE_MODALITIES = "both"

    RETURN_DOMAIN_LABEL = False
    DOMAIN_DATALOADER_RETURN_DOMAIN_LABEL = True
    RETURN_SAMPLE_METADATA = False
    DOMAIN_DATALOADER_RETURN_SAMPLE_METADATA = True

    # ============================================================
    # Three-class bearing mapping
    # ============================================================
    CLASS_NAMES = {
        0: "healthy",
        1: "inner_race_fault",
        2: "outer_race_fault",
    }

    CLASS_TO_BEARINGS = {
        0: ["K001", "K002", "K003", "K004", "K005"],
        1: ["KI04", "KI14", "KI16", "KI18", "KI21"],
        2: ["KA04", "KA15", "KA16", "KA22", "KA30"],
    }

    # bearing code -> three-class label。
    # 保留 DATASET_CLASS_MAP 名称，减少对现有工程其他文件的改动。
    BEARING_TO_CLASS = {
        bearing_code: class_id
        for class_id, bearing_codes in CLASS_TO_BEARINGS.items()
        for bearing_code in bearing_codes
    }
    DATASET_CLASS_MAP = dict(BEARING_TO_CLASS)

    BEARING_TO_ID = {
        "K001": 0, "K002": 1, "K003": 2, "K004": 3, "K005": 4,
        "KI04": 5, "KI14": 6, "KI16": 7, "KI18": 8, "KI21": 9,
        "KA04": 10, "KA15": 11, "KA16": 12, "KA22": 13, "KA30": 14,
    }
    ID_TO_BEARING = {bearing_id: code for code, bearing_id in BEARING_TO_ID.items()}

    NUM_CLASSES = len(CLASS_NAMES)

    # ============================================================
    # Random seed
    # ============================================================
    DATA_SPLIT_SEED = 42
    MODEL_SEED = 42

    # ============================================================
    # Model architecture
    # ============================================================
    HIDDEN_DIM = 64

    CNN_DROPOUT = 0.15

    ATTENTION_HEADS = 4
    ATTENTION_DROPOUT = 0.1

    FUSION_TYPE = "gated"
    USE_GATED_FUSION = True
    FUSION_INIT_BIAS = 0.0

    USE_BIMAMBA = True
    MAMBA_D_STATE = 16
    MAMBA_D_CONV = 4
    MAMBA_EXPAND = 2
    MAMBA_DROPOUT = 0.15

    USE_MOE = True
    MOE_NUM_EXPERTS = 3
    MOE_TOP_K = 2
    MOE_DROPOUT = 0.15
    MOE_EXPERT_HIDDEN = None
    MOE_BALANCE_ALPHA = 0.01

    STATIC_MLP_DROPOUT = 0.3

    CLASSIFIER_HIDDEN_DIM = 128
    CLASSIFIER_DROPOUT = 0.50
    CLASSIFIER_POOLING = "mean"

    RETURN_FEATURES_FOR_SUPCON = True
    FEATURE_FOR_SUPCON = "pooled"

    # ============================================================
    # Loss settings
    # ============================================================
    LABEL_SMOOTHING = 0.05

    USE_CE_LOSS = True
    USE_MOE_BALANCE_LOSS = True

    # 具体是否启用由实验协议覆盖：
    #   实验 1 mixed_condition      -> MIXED_USE_SUPCON
    #   实验 2 leave_one_domain_out -> LODO_USE_SUPCON
    USE_SUPCON = True
    LAMBDA_SUPCON = 0.10
    SUPCON_TEMPERATURE = 0.1
    SUPCON_BASE_TEMPERATURE = 0.1
    SUPCON_NORMALIZE_FEATURES = True

    # False 表示 SupCon 在 batch 内按类别构造正样本；
    # 如果后续想强制只使用跨 domain 的同类样本，可在 loss / trainer 中扩展。
    SUPCON_CROSS_DOMAIN_ONLY = False
    SUPCON_CROSS_BEARING_ONLY = True
    SUPCON_WARMUP_EPOCHS = 10

    APPLY_SUPCON_IN_SINGLE_CONDITION = False

    # ============================================================
    # Optimizer and training hyperparameters
    # ============================================================
    BATCH_SIZE = 18
    GRAD_ACCUMULATION_STEPS = 2
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 5e-4

    TOTAL_EPOCHS = 180
    PATIENCE = 20
    WARMUP_EPOCHS = 5

    ETA_MIN = 1e-6
    MAX_GRAD_NORM = 1.0
    USE_AMP = True

    # 轴承均衡 batch 仅用于实验 1；实验 2 保持原随机 batch，避免无意改变既有协议。
    USE_BEARING_BALANCED_BATCH_SAMPLER = True
    MIXED_USE_BEARING_BALANCED_BATCH_SAMPLER = True
    LODO_USE_BEARING_BALANCED_BATCH_SAMPLER = False
    BATCH_SAMPLES_PER_BEARING = 2
    BATCH_BALANCE_CONDITIONS = True

    DOMAIN_PRINT_EVERY = 1

    # ============================================================
    # Evaluation / saving settings
    # ============================================================
    SAVE_BEST_CHECKPOINT = True
    SAVE_LAST_CHECKPOINT = False
    SAVE_HISTORY_CSV = True
    SAVE_SUMMARY_CSV = True
    SAVE_CONFUSION_MATRIX = True
    SAVE_PER_CLASS_METRICS = True

    EVAL_METRICS = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
        "per_class_metrics",
    ]

    # ============================================================
    # Ablation settings
    # ============================================================
    # 消融实验必须复用多工况 / leave-one-domain-out 协议，
    # 具体执行入口为 code/train_ablation.py 或 code/model/train_domain_transfer.py --mode ablation。
    MODALITY_ABLATIONS = [
        "modality_1_only",
        "modality_2_only",
        "both",
    ]

    MODEL_COMPONENT_ABLATIONS = [
        {
            "name": "full_model",
            "use_bimamba": True,
            "use_moe": True,
            "fusion_type": "gated",
        },
        {
            "name": "without_bimamba",
            "use_bimamba": False,
            "use_moe": True,
            "fusion_type": "gated",
        },
        {
            "name": "without_moe",
            "use_bimamba": True,
            "use_moe": False,
            "fusion_type": "gated",
        },
        {
            "name": "simple_fusion",
            "use_bimamba": True,
            "use_moe": True,
            "fusion_type": "average",
        },
    ]

    GENERALIZATION_ABLATIONS = [
        {
            "name": "ce_only",
            "use_supcon": False,
            "use_domain_augment": False,
        },
        {
            "name": "ce_supcon",
            "use_supcon": True,
            "use_domain_augment": False,
        },
        {
            "name": "ce_light_augment",
            "use_supcon": False,
            "use_domain_augment": True,
        },
        {
            "name": "ce_supcon_light_augment",
            "use_supcon": True,
            "use_domain_augment": True,
        },
    ]

    # ============================================================
    # DataLoader settings
    # ============================================================
    NUM_WORKERS_TRAIN = 4
    NUM_WORKERS_EVAL = 2

    PIN_MEMORY = True
    FORCE_SINGLE_PROCESS_DATALOADER = False
    PERSISTENT_WORKERS = False
    PREFETCH_FACTOR = 2
    DROP_LAST_TRAIN = True

    # ============================================================
    # Paths
    # ============================================================
    DATA_DIR = "data/raw/paderborn"
    PROCESSED_DATA_PATH = "data/processed/"

    CHECKPOINT_DIR = "checkpoints"
    RESULTS_DIR = "results"

    DOMAIN_CHECKPOINT_DIR = "checkpoints/domain_transfer"
    DOMAIN_RESULTS_DIR = "results/domain_transfer"

    MIXED_CONDITION_RESULTS_DIR = "results/domain_transfer/mixed_condition"
    EXPERIMENT1_LOBO_RESULTS_DIR = "results/experiment1_leave_one_bearing_out"
    LODO_RESULTS_DIR = "results/domain_transfer/leave_one_domain_out"
    ABLATION_RESULTS_DIR = "results/domain_transfer/ablation"

    # ============================================================
    # Device
    # ============================================================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ============================================================
    # Helper methods
    # ============================================================
    @classmethod
    def get_domain_to_id(cls):
        """
        返回工况名到 domain id 的映射。
        """
        return {cond: idx for idx, cond in enumerate(cls.DOMAIN_CONDITIONS)}

    @classmethod
    def get_id_to_domain(cls):
        """
        返回 domain id 到工况名的映射。
        """
        return {idx: cond for idx, cond in enumerate(cls.DOMAIN_CONDITIONS)}

    @classmethod
    def get_bearing_to_class(cls):
        """返回轴承代码到三分类标签的映射。"""
        return dict(cls.BEARING_TO_CLASS)

    @classmethod
    def get_class_to_bearings(cls):
        """返回三分类标签到轴承代码列表的映射。"""
        return {
            int(class_id): list(bearing_codes)
            for class_id, bearing_codes in cls.CLASS_TO_BEARINGS.items()
        }

    @classmethod
    def get_lobo_fold(cls, fold_index=None):
        """
        返回指定留一轴承折的信息。

        返回格式：
            {
                "fold_index": 0,
                "test_bearings": {0: "K001", 1: "KI04", 2: "KA04"},
                "train_bearings": {
                    0: ["K002", "K003", "K004", "K005"],
                    1: [...],
                    2: [...],
                },
            }
        """
        if fold_index is None:
            fold_index = cls.LOBO_FOLD_INDEX

        fold_index = int(fold_index)
        if fold_index < 0 or fold_index >= len(cls.LOBO_FOLDS):
            raise ValueError(
                f"fold_index 必须在 [0, {len(cls.LOBO_FOLDS) - 1}]，"
                f"但收到: {fold_index}"
            )

        raw_test_bearings = cls.LOBO_FOLDS[fold_index]
        test_bearings = {
            int(class_id): str(bearing_code)
            for class_id, bearing_code in raw_test_bearings.items()
        }

        train_bearings = {}
        for class_id, all_bearings in cls.CLASS_TO_BEARINGS.items():
            held_out = test_bearings[int(class_id)]
            train_bearings[int(class_id)] = [
                code for code in all_bearings if code != held_out
            ]

        return {
            "fold_index": fold_index,
            "test_bearings": test_bearings,
            "train_bearings": train_bearings,
        }

    @classmethod
    def get_leave_one_bearing_out_tasks(cls):
        """返回实验 1 的五个留一轴承任务。"""
        return [cls.get_lobo_fold(i) for i in range(len(cls.LOBO_FOLDS))]

    @classmethod
    def get_leave_one_domain_out_tasks(cls):
        """
        生成 leave-one-domain-out 任务列表。

        每个任务格式：
            {
                "target": target_condition,
                "sources": [source_condition_1, ...]
            }
        """
        tasks = []
        for target in cls.DOMAIN_CONDITIONS:
            sources = [cond for cond in cls.DOMAIN_CONDITIONS if cond != target]
            tasks.append(
                {
                    "target": target,
                    "sources": sources,
                }
            )
        return tasks

    # ============================================================
    # Validation helper
    # ============================================================
    @classmethod
    def validate(cls):
        """
        配置检查函数。

        使用方式：
            Config.validate()
        """

        # --------------------------------------------------------
        # Experiment modes
        # --------------------------------------------------------
        if cls.EXPERIMENT_MODE not in cls.VALID_EXPERIMENT_MODES:
            raise ValueError(
                f"EXPERIMENT_MODE 必须是 {sorted(cls.VALID_EXPERIMENT_MODES)} 之一，"
                f"但收到: {cls.EXPERIMENT_MODE}"
            )

        if cls.DOMAIN_TRANSFER_MODE not in cls.VALID_EXPERIMENT_MODES:
            raise ValueError(
                f"DOMAIN_TRANSFER_MODE 必须是 {sorted(cls.VALID_EXPERIMENT_MODES)} 之一，"
                f"但收到: {cls.DOMAIN_TRANSFER_MODE}"
            )

        if not isinstance(cls.DOMAIN_CONDITIONS, (list, tuple)):
            raise ValueError("DOMAIN_CONDITIONS 必须是 list 或 tuple。")

        if len(cls.DOMAIN_CONDITIONS) != 4:
            raise ValueError(
                "当前 PU 四工况方案要求 DOMAIN_CONDITIONS 包含 4 个工况，"
                f"但收到 {len(cls.DOMAIN_CONDITIONS)} 个: {cls.DOMAIN_CONDITIONS}"
            )

        if len(set(cls.DOMAIN_CONDITIONS)) != len(cls.DOMAIN_CONDITIONS):
            raise ValueError(
                f"DOMAIN_CONDITIONS 中存在重复工况: {cls.DOMAIN_CONDITIONS}"
            )

        if cls.TARGET_CONDITION not in cls.DOMAIN_CONDITIONS:
            raise ValueError(
                f"TARGET_CONDITION={cls.TARGET_CONDITION} 不在 DOMAIN_CONDITIONS 中。"
            )

        generated_domain_to_id = cls.get_domain_to_id()
        if cls.DOMAIN_TO_ID != generated_domain_to_id:
            raise ValueError(
                "DOMAIN_TO_ID 与 DOMAIN_CONDITIONS 顺序不一致。\n"
                f"DOMAIN_TO_ID={cls.DOMAIN_TO_ID}\n"
                f"Expected={generated_domain_to_id}"
            )

        generated_id_to_domain = cls.get_id_to_domain()
        if cls.ID_TO_DOMAIN != generated_id_to_domain:
            raise ValueError(
                "ID_TO_DOMAIN 与 DOMAIN_CONDITIONS 顺序不一致。\n"
                f"ID_TO_DOMAIN={cls.ID_TO_DOMAIN}\n"
                f"Expected={generated_id_to_domain}"
            )

        if cls.NUM_DOMAINS != len(cls.DOMAIN_CONDITIONS):
            raise ValueError(
                f"NUM_DOMAINS={cls.NUM_DOMAINS} 与 DOMAIN_CONDITIONS 数量不一致。"
            )

        if not isinstance(cls.STRICT_TARGET_DOMAIN_ISOLATION, bool):
            raise ValueError("STRICT_TARGET_DOMAIN_ISOLATION 必须是 bool。")

        if not isinstance(cls.SKIP_FAILED_DOMAIN_TASKS, bool):
            raise ValueError("SKIP_FAILED_DOMAIN_TASKS 必须是 bool。")

        if not isinstance(cls.FORCE_DISABLE_SUPCON, bool):
            raise ValueError("FORCE_DISABLE_SUPCON 必须是 bool。")

        if not isinstance(cls.FORCE_DISABLE_DOMAIN_AUGMENT, bool):
            raise ValueError("FORCE_DISABLE_DOMAIN_AUGMENT 必须是 bool。")

        if not isinstance(cls.MIXED_USE_SUPCON, bool):
            raise ValueError("MIXED_USE_SUPCON 必须是 bool。")

        if not isinstance(cls.MIXED_USE_DOMAIN_AUGMENT, bool):
            raise ValueError("MIXED_USE_DOMAIN_AUGMENT 必须是 bool。")

        if not isinstance(cls.LODO_USE_SUPCON, bool):
            raise ValueError("LODO_USE_SUPCON 必须是 bool。")

        if not isinstance(cls.LODO_USE_DOMAIN_AUGMENT, bool):
            raise ValueError("LODO_USE_DOMAIN_AUGMENT 必须是 bool。")

        # --------------------------------------------------------
        # Basic data settings
        # --------------------------------------------------------
        if cls.SAMPLE_RATE <= 0:
            raise ValueError("SAMPLE_RATE 必须大于 0。")

        if cls.SEQUENCE_LENGTH <= 0:
            raise ValueError("SEQUENCE_LENGTH 必须大于 0。")

        if cls.WINDOW_STRIDE <= 0:
            raise ValueError("WINDOW_STRIDE 必须大于 0。")

        split_total = (
            cls.TRAIN_SAMPLES_PER_CLASS
            + cls.VAL_SAMPLES_PER_CLASS
            + cls.TEST_SAMPLES_PER_CLASS
        )

        if split_total != cls.SAMPLES_PER_CLASS:
            raise ValueError(
                "样本划分数量不一致："
                f"TRAIN + VAL + TEST = {split_total}, "
                f"但 SAMPLES_PER_CLASS = {cls.SAMPLES_PER_CLASS}"
            )

        valid_split_modes = {"sample_level", "leave_one_bearing_out"}
        if cls.SPLIT_MODE not in valid_split_modes:
            raise ValueError(
                f"SPLIT_MODE 必须是 {sorted(valid_split_modes)} 之一，"
                f"但收到: {cls.SPLIT_MODE}"
            )

        valid_sample_selection = {
            "balanced_across_files",
            "balanced_across_bearings_and_files",
        }
        if cls.SAMPLE_SELECTION not in valid_sample_selection:
            raise ValueError(
                f"SAMPLE_SELECTION 必须是 {sorted(valid_sample_selection)} 之一，"
                f"但收到: {cls.SAMPLE_SELECTION}"
            )

        if cls.NORMALIZATION not in {"instance_zscore", "none"}:
            raise ValueError(
                f"NORMALIZATION 必须是 'instance_zscore' 或 'none'，"
                f"但收到: {cls.NORMALIZATION}"
            )

        if cls.TRANSIENT_RATIO < 0 or cls.TRANSIENT_RATIO >= 0.5:
            raise ValueError(
                f"TRANSIENT_RATIO 必须在 [0, 0.5) 范围内，"
                f"但收到: {cls.TRANSIENT_RATIO}"
            )

        # --------------------------------------------------------
        # Bad file handling
        # --------------------------------------------------------
        if cls.MIN_VALID_FILES_PER_CLASS <= 0:
            raise ValueError("MIN_VALID_FILES_PER_CLASS 必须大于 0。")

        if cls.MIN_VALID_FILES_PER_CLASS > 20:
            raise ValueError(
                "MIN_VALID_FILES_PER_CLASS 不建议大于 20；"
                "PU 单工况每类通常约 20 个文件。"
            )

        # --------------------------------------------------------
        # Three-class bearing mapping / leave-one-bearing-out
        # --------------------------------------------------------
        if not isinstance(cls.CLASS_NAMES, dict) or len(cls.CLASS_NAMES) == 0:
            raise ValueError("CLASS_NAMES 必须是非空 dict。")

        expected_class_ids = list(range(cls.NUM_CLASSES))
        if sorted(int(k) for k in cls.CLASS_NAMES.keys()) != expected_class_ids:
            raise ValueError(
                "CLASS_NAMES 的键必须从 0 连续编号到 NUM_CLASSES-1，"
                f"当前键为: {sorted(cls.CLASS_NAMES.keys())}"
            )

        if not isinstance(cls.CLASS_TO_BEARINGS, dict):
            raise ValueError("CLASS_TO_BEARINGS 必须是 dict。")

        if sorted(int(k) for k in cls.CLASS_TO_BEARINGS.keys()) != expected_class_ids:
            raise ValueError(
                "CLASS_TO_BEARINGS 的类别编号必须与 CLASS_NAMES 一致。"
            )

        all_bearings = []
        for class_id in expected_class_ids:
            bearing_codes = cls.CLASS_TO_BEARINGS[class_id]
            if not isinstance(bearing_codes, (list, tuple)):
                raise ValueError(
                    f"CLASS_TO_BEARINGS[{class_id}] 必须是 list 或 tuple。"
                )
            if len(bearing_codes) != cls.LOBO_NUM_FOLDS:
                raise ValueError(
                    f"类别 {class_id} 必须有 {cls.LOBO_NUM_FOLDS} 个轴承，"
                    f"但收到: {bearing_codes}"
                )
            all_bearings.extend(str(code) for code in bearing_codes)

        if len(all_bearings) != len(set(all_bearings)):
            raise ValueError("CLASS_TO_BEARINGS 中存在重复轴承代码。")

        expected_bearing_to_class = {
            str(code): int(class_id)
            for class_id, bearing_codes in cls.CLASS_TO_BEARINGS.items()
            for code in bearing_codes
        }

        if cls.BEARING_TO_CLASS != expected_bearing_to_class:
            raise ValueError(
                "BEARING_TO_CLASS 与 CLASS_TO_BEARINGS 不一致。"
            )

        if cls.DATASET_CLASS_MAP != expected_bearing_to_class:
            raise ValueError(
                "DATASET_CLASS_MAP 应与 BEARING_TO_CLASS 保持一致。"
            )

        if set(cls.BEARING_TO_ID.keys()) != set(expected_bearing_to_class.keys()):
            raise ValueError("BEARING_TO_ID 必须覆盖全部且仅覆盖配置轴承。")
        if sorted(cls.BEARING_TO_ID.values()) != list(range(len(cls.BEARING_TO_ID))):
            raise ValueError("BEARING_TO_ID 的编号必须从 0 连续开始。")
        if cls.ID_TO_BEARING != {v: k for k, v in cls.BEARING_TO_ID.items()}:
            raise ValueError("ID_TO_BEARING 与 BEARING_TO_ID 不一致。")

        unique_class_ids = sorted(set(int(v) for v in cls.DATASET_CLASS_MAP.values()))
        if unique_class_ids != expected_class_ids:
            raise ValueError(
                "DATASET_CLASS_MAP 的唯一类别编号必须从 0 连续到 NUM_CLASSES-1，"
                f"当前编号为: {unique_class_ids}"
            )

        if len(cls.LOBO_FOLDS) != cls.LOBO_NUM_FOLDS:
            raise ValueError(
                f"LOBO_FOLDS 数量={len(cls.LOBO_FOLDS)} 与 "
                f"LOBO_NUM_FOLDS={cls.LOBO_NUM_FOLDS} 不一致。"
            )

        if cls.LOBO_FOLD_INDEX < 0 or cls.LOBO_FOLD_INDEX >= cls.LOBO_NUM_FOLDS:
            raise ValueError(
                f"LOBO_FOLD_INDEX 必须在 [0, {cls.LOBO_NUM_FOLDS - 1}]，"
                f"但收到: {cls.LOBO_FOLD_INDEX}"
            )

        fold_seen = {class_id: [] for class_id in expected_class_ids}
        for fold_index, fold in enumerate(cls.LOBO_FOLDS):
            if not isinstance(fold, dict):
                raise ValueError(f"LOBO_FOLDS[{fold_index}] 必须是 dict。")
            if sorted(int(k) for k in fold.keys()) != expected_class_ids:
                raise ValueError(
                    f"LOBO_FOLDS[{fold_index}] 必须为每个类别指定一个测试轴承。"
                )
            for class_id in expected_class_ids:
                bearing_code = str(fold[class_id])
                if bearing_code not in cls.CLASS_TO_BEARINGS[class_id]:
                    raise ValueError(
                        f"LOBO_FOLDS[{fold_index}][{class_id}]={bearing_code} "
                        f"不属于类别 {class_id}。"
                    )
                fold_seen[class_id].append(bearing_code)

        for class_id in expected_class_ids:
            if sorted(fold_seen[class_id]) != sorted(cls.CLASS_TO_BEARINGS[class_id]):
                raise ValueError(
                    f"类别 {class_id} 的五折测试轴承没有恰好覆盖全部轴承一次。"
                )

        if not isinstance(cls.LOBO_VAL_FOLDS, (list, tuple)) or len(cls.LOBO_VAL_FOLDS) != cls.LOBO_NUM_FOLDS:
            raise ValueError("LOBO_VAL_FOLDS 数量必须与 LOBO_NUM_FOLDS 一致。")

        for fold_index, val_fold in enumerate(cls.LOBO_VAL_FOLDS):
            if not isinstance(val_fold, dict) or sorted(int(k) for k in val_fold.keys()) != expected_class_ids:
                raise ValueError(f"LOBO_VAL_FOLDS[{fold_index}] 必须为每个类别指定验证轴承。")
            for class_id in expected_class_ids:
                val_code = str(val_fold[class_id])
                test_code = str(cls.LOBO_FOLDS[fold_index][class_id])
                if val_code not in cls.CLASS_TO_BEARINGS[class_id]:
                    raise ValueError(f"验证轴承 {val_code} 不属于类别 {class_id}。")
                if val_code == test_code:
                    raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 的验证与测试轴承相同。")
                train_codes = [
                    code for code in cls.CLASS_TO_BEARINGS[class_id]
                    if code not in {val_code, test_code}
                ]
                if len(train_codes) != 3:
                    raise ValueError(
                        f"第 {fold_index + 1} 折类别 {class_id} 应有 3 个训练轴承，实际为 {train_codes}。"
                    )

        if not isinstance(cls.STRICT_TEST_BEARING_ISOLATION, bool):
            raise ValueError("STRICT_TEST_BEARING_ISOLATION 必须是 bool。")

        # --------------------------------------------------------
        # Modality / model settings
        # --------------------------------------------------------
        valid_modalities = {"both", "modality_1_only", "modality_2_only"}
        if cls.ACTIVE_MODALITIES not in valid_modalities:
            raise ValueError(
                f"ACTIVE_MODALITIES 必须是 {sorted(valid_modalities)} 之一，"
                f"但收到: {cls.ACTIVE_MODALITIES}"
            )

        if cls.IN_CHANNELS_VIB <= 0:
            raise ValueError("IN_CHANNELS_VIB 必须大于 0。")

        if cls.IN_CHANNELS_CUR <= 0:
            raise ValueError("IN_CHANNELS_CUR 必须大于 0。")

        if cls.IN_CHANNELS_MODALITY_1 <= 0:
            raise ValueError("IN_CHANNELS_MODALITY_1 必须大于 0。")

        if cls.IN_CHANNELS_MODALITY_2 <= 0:
            raise ValueError("IN_CHANNELS_MODALITY_2 必须大于 0。")

        if cls.IN_CHANNELS_MODALITY_1 != cls.IN_CHANNELS_VIB:
            raise ValueError("IN_CHANNELS_MODALITY_1 应与 IN_CHANNELS_VIB 保持一致。")

        if cls.IN_CHANNELS_MODALITY_2 != cls.IN_CHANNELS_CUR:
            raise ValueError("IN_CHANNELS_MODALITY_2 应与 IN_CHANNELS_CUR 保持一致。")

        if cls.HIDDEN_DIM <= 0:
            raise ValueError("HIDDEN_DIM 必须大于 0。")

        if cls.ATTENTION_HEADS <= 0:
            raise ValueError("ATTENTION_HEADS 必须大于 0。")

        if cls.HIDDEN_DIM % cls.ATTENTION_HEADS != 0:
            raise ValueError(
                f"HIDDEN_DIM={cls.HIDDEN_DIM} 必须能被 "
                f"ATTENTION_HEADS={cls.ATTENTION_HEADS} 整除。"
            )

        if cls.ATTENTION_DROPOUT < 0 or cls.ATTENTION_DROPOUT >= 1:
            raise ValueError(
                f"ATTENTION_DROPOUT 必须在 [0, 1) 范围内，"
                f"但收到: {cls.ATTENTION_DROPOUT}"
            )

        if cls.FUSION_TYPE not in {"gated", "average"}:
            raise ValueError(
                f"FUSION_TYPE 必须是 'gated' 或 'average'，"
                f"但收到: {cls.FUSION_TYPE}"
            )

        if cls.MAMBA_D_STATE <= 0:
            raise ValueError("MAMBA_D_STATE 必须大于 0。")

        if cls.MAMBA_D_CONV <= 0:
            raise ValueError("MAMBA_D_CONV 必须大于 0。")

        if cls.MAMBA_EXPAND <= 0:
            raise ValueError("MAMBA_EXPAND 必须大于 0。")

        if cls.MOE_NUM_EXPERTS <= 0:
            raise ValueError("MOE_NUM_EXPERTS 必须大于 0。")

        if cls.MOE_TOP_K <= 0:
            raise ValueError("MOE_TOP_K 必须大于 0。")

        if cls.MOE_TOP_K > cls.MOE_NUM_EXPERTS:
            raise ValueError(
                f"MOE_TOP_K={cls.MOE_TOP_K} 不能大于 "
                f"MOE_NUM_EXPERTS={cls.MOE_NUM_EXPERTS}。"
            )

        if cls.MOE_BALANCE_ALPHA < 0:
            raise ValueError("MOE_BALANCE_ALPHA 必须大于等于 0。")

        if cls.CLASSIFIER_POOLING not in {"mean", "attention"}:
            raise ValueError(
                f"CLASSIFIER_POOLING 必须是 'mean' 或 'attention'，"
                f"但收到: {cls.CLASSIFIER_POOLING}"
            )

        if cls.CLASSIFIER_DROPOUT < 0 or cls.CLASSIFIER_DROPOUT >= 1:
            raise ValueError(
                f"CLASSIFIER_DROPOUT 必须在 [0, 1) 范围内，"
                f"但收到: {cls.CLASSIFIER_DROPOUT}"
            )

        # --------------------------------------------------------
        # Loss / SupCon settings
        # --------------------------------------------------------
        if cls.LABEL_SMOOTHING < 0 or cls.LABEL_SMOOTHING >= 1:
            raise ValueError(
                f"LABEL_SMOOTHING 必须在 [0, 1) 范围内，"
                f"但收到: {cls.LABEL_SMOOTHING}"
            )

        if cls.MOE_BALANCE_ALPHA < 0:
            raise ValueError("MOE_BALANCE_ALPHA 必须大于等于 0。")

        if cls.LAMBDA_SUPCON < 0:
            raise ValueError("LAMBDA_SUPCON 必须大于等于 0。")

        if cls.SUPCON_TEMPERATURE <= 0:
            raise ValueError("SUPCON_TEMPERATURE 必须大于 0。")

        if cls.SUPCON_BASE_TEMPERATURE <= 0:
            raise ValueError("SUPCON_BASE_TEMPERATURE 必须大于 0。")

        if cls.FEATURE_FOR_SUPCON not in {"pooled"}:
            raise ValueError(
                f"FEATURE_FOR_SUPCON 当前只支持 'pooled'，"
                f"但收到: {cls.FEATURE_FOR_SUPCON}"
            )

        # --------------------------------------------------------
        # Augmentation settings
        # --------------------------------------------------------
        if cls.TRAIN_NOISE_SNR_MIN > cls.TRAIN_NOISE_SNR_MAX:
            raise ValueError("TRAIN_NOISE_SNR_MIN 不能大于 TRAIN_NOISE_SNR_MAX。")

        if cls.DOMAIN_AUG_PROB < 0 or cls.DOMAIN_AUG_PROB > 1:
            raise ValueError(
                f"DOMAIN_AUG_PROB 必须在 [0, 1] 范围内，"
                f"但收到: {cls.DOMAIN_AUG_PROB}"
            )

        if cls.AUG_AMP_SCALE_MIN <= 0 or cls.AUG_AMP_SCALE_MAX <= 0:
            raise ValueError("AUG_AMP_SCALE_MIN/MAX 必须大于 0。")

        if cls.AUG_AMP_SCALE_MIN > cls.AUG_AMP_SCALE_MAX:
            raise ValueError("AUG_AMP_SCALE_MIN 不能大于 AUG_AMP_SCALE_MAX。")

        if cls.AUG_TIME_SHIFT_MAX < 0:
            raise ValueError("AUG_TIME_SHIFT_MAX 必须大于等于 0。")

        # --------------------------------------------------------
        # Optimizer / training settings
        # --------------------------------------------------------
        if cls.BATCH_SIZE <= 0:
            raise ValueError("BATCH_SIZE 必须大于 0。")

        if cls.LEARNING_RATE <= 0:
            raise ValueError("LEARNING_RATE 必须大于 0。")

        if cls.WEIGHT_DECAY < 0:
            raise ValueError("WEIGHT_DECAY 必须大于等于 0。")

        if cls.TOTAL_EPOCHS <= 0:
            raise ValueError("TOTAL_EPOCHS 必须大于 0。")

        if cls.PATIENCE <= 0:
            raise ValueError("PATIENCE 必须大于 0。")

        if cls.ETA_MIN < 0:
            raise ValueError("ETA_MIN 必须大于等于 0。")

        if cls.MAX_GRAD_NORM < 0:
            raise ValueError("MAX_GRAD_NORM 必须大于等于 0。")

        if cls.GRAD_ACCUMULATION_STEPS <= 0:
            raise ValueError("GRAD_ACCUMULATION_STEPS 必须大于 0。")
        if cls.WARMUP_EPOCHS < 0 or cls.WARMUP_EPOCHS >= cls.TOTAL_EPOCHS:
            raise ValueError("WARMUP_EPOCHS 必须位于 [0, TOTAL_EPOCHS) 内。")
        if cls.SUPCON_WARMUP_EPOCHS < 0:
            raise ValueError("SUPCON_WARMUP_EPOCHS 必须大于等于 0。")
        if cls.BATCH_SIZE != cls.NUM_CLASSES * 3 * cls.BATCH_SAMPLES_PER_BEARING:
            raise ValueError(
                "BATCH_SIZE 必须等于 NUM_CLASSES × 3 个训练轴承 × BATCH_SAMPLES_PER_BEARING。"
            )

        # --------------------------------------------------------
        # DataLoader settings
        # --------------------------------------------------------
        if cls.NUM_WORKERS_TRAIN < 0:
            raise ValueError("NUM_WORKERS_TRAIN 不能为负数。")

        if cls.NUM_WORKERS_EVAL < 0:
            raise ValueError("NUM_WORKERS_EVAL 不能为负数。")

        if cls.PREFETCH_FACTOR <= 0:
            raise ValueError("PREFETCH_FACTOR 必须大于 0。")

        return True