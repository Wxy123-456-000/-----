import torch
from code.utils.config import Config

class BJTUConfig(Config):
    """
    BJTU-RAO 转向架数据集配置（改进版，适配 PU 风格实验）
    - 单工况 Sample_1 内部划分
    - 支持跨工况泛化测试
    - 保留 Dead Zone、噪声增强和训练容量设置
    """
    # -----------------------------
    # 模态通道设置
    # -----------------------------
    IN_CHANNELS_VIB = 3               # 模态1: 电机三向振动
    IN_CHANNELS_CUR = 3               # 模态2: 三相电流
    IN_CHANNELS_MODALITY_1 = IN_CHANNELS_VIB
    IN_CHANNELS_MODALITY_2 = IN_CHANNELS_CUR

    MODALITY_1_NAME = "BJTU_Vibration"
    MODALITY_2_NAME = "BJTU_Current"

    # -----------------------------
    # 采样与序列长度
    # -----------------------------
    SAMPLE_RATE = 64000
    SEQUENCE_LENGTH = 1024

    # -----------------------------
    # 实验模式
    # -----------------------------
    EXPERIMENT_MODE = "single_condition"  # 可选：single_condition / cross_condition
    TARGET_CONDITION = "Sample_1"         # 单工况内部划分
    SOURCE_CONDITIONS = ["Sample_1"]      # 训练源工况
    TARGET_CONDITIONS = ["Sample_2"]      # 测试目标工况（跨工况泛化时使用）
    STRICT_TARGET_TEST_ONLY = True         # target 工况只测试

    # -----------------------------
    # 数据切割与 Dead Zone
    # -----------------------------
    TRANSIENT_RATIO = 0.05          # 首尾各 5% 瞬态剔除
    TRAIN_CAPACITY = 200            # Train阶段占位符

    # -----------------------------
    # 类别映射（电机子任务5分类）
    # -----------------------------
    DATASET_CLASS_MAP = {
        "M0_G0_LA0_RA0": 0,
        "M1_G0_LA0_RA0": 1,
        "M2_G0_LA0_RA0": 2,
        "M3_G0_LA0_RA0": 3,
        "M4_G0_LA0_RA0": 4
    }
    NUM_CLASSES = len(DATASET_CLASS_MAP)

    # -----------------------------
    # 数据增强设置
    # -----------------------------
    TRAIN_NOISE_AUGMENT = True
    TRAIN_NOISE_SNR_MIN = 0
    TRAIN_NOISE_SNR_MAX = 20

    # -----------------------------
    # 训练配置
    # -----------------------------
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    TOTAL_EPOCHS = 200
    PATIENCE = 15