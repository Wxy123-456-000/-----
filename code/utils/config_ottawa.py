import torch
import os
from code.utils.config import Config  

class OttawaConfig(Config):
    """
    渥太华 (Ottawa) 数据集专属配置
    🚀 核心重构：死区隔离方案 (Dead Zone Isolation)
    """
    IN_CHANNELS_VIB = 1              
    IN_CHANNELS_ACOUSTIC = 1         
    
    IN_CHANNELS_MODALITY_1 = IN_CHANNELS_VIB
    IN_CHANNELS_MODALITY_2 = IN_CHANNELS_ACOUSTIC
    
    MODALITY_1_NAME = "Ottawa_Vibration"
    MODALITY_2_NAME = "Ottawa_Acoustic"
    
    SAMPLE_RATE = 42000              
    SEQUENCE_LENGTH = 1024           
    
    # 🚀 宏观物理切割与容量参数
    # 物理比例：Train(45%) - Dead1(5%) - Val(15%) - Dead2(5%) - Test(30%)
    TRANSIENT_RATIO = 0.05           # 首尾各 5% 瞬态剔除
    TRAIN_CAPACITY = 120             # Train阶段为每个独立类别分配的虚拟采样占位符
    
    TARGET_FILES = ["H_1_0", "I_1_2", "O_6_2", "B_11_2", "C_16_2"]
    DATASET_CLASS_MAP = {"H_1_0": 0, "I_1_2": 1, "O_6_2": 2, "B_11_2": 3, "C_16_2": 4}
    
    TRAIN_NOISE_AUGMENT = True       
    TRAIN_NOISE_SNR_MIN = 0          
    TRAIN_NOISE_SNR_MAX = 20         
    
    FILTER_POWER_FREQ = False         
    NUM_CLASSES = len(DATASET_CLASS_MAP)