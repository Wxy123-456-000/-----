# 文件路径：code/model/train_bjtu.py

import os
import sys
import time
import random
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.optim as optim


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_dirs = [
        current_dir,
        os.path.abspath(os.path.join(current_dir, "..")),
        os.path.abspath(os.path.join(current_dir, "../..")),
        os.getcwd(),
    ]

    for path in candidate_dirs:
        if os.path.isdir(os.path.join(path, "code")):
            if path not in sys.path:
                sys.path.insert(0, path)
            return

    fallback = os.path.abspath(os.path.join(current_dir, "../../"))
    if fallback not in sys.path:
        sys.path.insert(0, fallback)


_add_project_root_to_sys_path()

from code.model.core_model import DualModalFaultDiagnosis
from code.model.loss import JointLoss
from code.utils.config_bjtu import BJTUConfig
from code.utils.dataloader_bjtu import get_dataloaders_bjtu


def set_seed(seed: int = 42) -> None:
    """
    固定随机种子，保证实验可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 注意：
    # deterministic=True 会降低速度，但有利于复现。
    # benchmark=False 避免 cudnn 自动选择非确定性最快算法。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BJTUTrainer:
    """
    BJTU-RAO 电机子任务训练器。

    设计目标：
    1. 对齐 PU 数据集训练逻辑；
    2. 支持 BJTU 单工况 / 跨工况实验；
    3. 兼容模型 forward 返回 logits 或 (logits, gate_probs)；
    4. 使用 validation loss 保存最佳模型，避免只看 accuracy 带来的偶然性；
    5. 保存 checkpoint 字典，方便 evaluate / visualize 统一加载。
    """

    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(self, config: Optional[BJTUConfig] = None):
        self.config = config if config is not None else BJTUConfig()

        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")
        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(
                f"ACTIVE_MODALITIES 必须是 {sorted(self.VALID_MODALITIES)}，"
                f"但收到: {self.active_modalities}"
            )

        device_name = getattr(self.config, "DEVICE", "cuda")
        self.device = torch.device(device_name if torch.cuda.is_available() else "cpu")

        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)

        # JointLoss 用于训练：CE + MoE balance loss
        alpha_balance = float(getattr(self.config, "MOE_BALANCE_ALPHA", 0.01))
        self.criterion = JointLoss(alpha_balance=alpha_balance).to(self.device)

        # 验证 / 测试只看分类交叉熵，避免 balance loss 影响模型选择解释
        self.ce_loss = torch.nn.CrossEntropyLoss().to(self.device)

        self.best_val_loss = float("inf")
        self.best_val_acc_at_loss = 0.0
        self.best_epoch = -1
        self.patience = int(getattr(self.config, "PATIENCE", 15))

        self.history = []

    def _prepare_batch(
        self,
        modality_1: Optional[torch.Tensor],
        modality_2: Optional[torch.Tensor],
        labels: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """
        根据 ACTIVE_MODALITIES 控制输入模态。
        """
        labels = labels.to(self.device, non_blocking=True)

        if self.active_modalities == "both":
            modality_1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            modality_2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None

        elif self.active_modalities == "modality_1_only":
            modality_1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            modality_2 = None

        elif self.active_modalities == "modality_2_only":
            modality_1 = None
            modality_2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None

        else:
            raise ValueError(f"未知 active_modalities={self.active_modalities}")

        return modality_1, modality_2, labels

    def _forward_model(
        self,
        modality_1: Optional[torch.Tensor],
        modality_2: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        兼容两种模型输出：
        1. logits
        2. (logits, gate_probs)
        """
        outputs = self.model(modality_1, modality_2)

        if isinstance(outputs, tuple):
            logits = outputs[0]
            gate_probs = outputs[1] if len(outputs) > 1 else None
        else:
            logits = outputs
            gate_probs = None

        return logits, gate_probs

    def _compute_train_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        gate_probs: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        训练损失：
        - 如果模型返回 gate_probs，则使用 JointLoss；
        - 如果没有 gate_probs，则退化为普通 CE。
        """
        if gate_probs is not None:
            loss_outputs = self.criterion(
                logits,
                labels,
                moe_gate_probs=gate_probs,
            )

            if isinstance(loss_outputs, tuple):
                loss = loss_outputs[0]
            else:
                loss = loss_outputs
        else:
            loss = self.ce_loss(logits, labels)

        return loss

    def train(
        self,
        train_loader,
        val_loader,
        save_path: str = "checkpoints/best_bjtu_motor.pth",
    ) -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        experiment_mode = getattr(self.config, "EXPERIMENT_MODE", "single_condition")
        source_conditions = getattr(self.config, "SOURCE_CONDITIONS", [])
        target_conditions = getattr(self.config, "TARGET_CONDITIONS", [])

        print("=" * 90)
        print("🚀 启动 BJTU-RAO 电机子任务训练")
        print("-" * 90)
        print(f"实验模式: {experiment_mode}")
        print(f"Source conditions: {source_conditions}")
        print(f"Target conditions: {target_conditions}")
        print(f"类别数: {self.config.NUM_CLASSES}")
        print(f"模态1: {getattr(self.config, 'MODALITY_1_NAME', 'modality_1')} | 通道数: {self.config.IN_CHANNELS_MODALITY_1}")
        print(f"模态2: {getattr(self.config, 'MODALITY_2_NAME', 'modality_2')} | 通道数: {self.config.IN_CHANNELS_MODALITY_2}")
        print(f"Active modalities: {self.active_modalities}")
        print(f"Device: {self.device}")
        print("=" * 90)

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(getattr(self.config, "LEARNING_RATE", 1e-3)),
            weight_decay=float(getattr(self.config, "WEIGHT_DECAY", 1e-5)),
        )

        total_epochs = int(getattr(self.config, "TOTAL_EPOCHS", 200))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=float(getattr(self.config, "ETA_MIN", 1e-6)),
        )

        grad_clip = float(getattr(self.config, "GRAD_CLIP_NORM", 1.0))
        patience_counter = 0

        for epoch in range(total_epochs):
            epoch_idx = epoch + 1
            train_start = time.time()

            train_loss, train_acc = self._train_one_epoch(
                train_loader=train_loader,
                optimizer=optimizer,
                grad_clip=grad_clip,
            )

            scheduler.step()
            train_time = time.time() - train_start

            val_start = time.time()
            val_loss, val_acc = self.validate(val_loader)
            val_time = time.time() - val_start

            current_lr = optimizer.param_groups[0]["lr"]

            saved_flag = ""
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc_at_loss = val_acc
                self.best_epoch = epoch_idx
                patience_counter = 0

                self._save_checkpoint(
                    save_path=save_path,
                    epoch=epoch_idx,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    val_loss=val_loss,
                    val_acc=val_acc,
                )

                saved_flag = " 💾 [Best Val Loss Saved]"
            else:
                patience_counter += 1
                saved_flag = f" ⏳ [Patience: {patience_counter}/{self.patience}]"

            self.history.append(
                {
                    "epoch": epoch_idx,
                    "lr": current_lr,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "best_val_loss": self.best_val_loss,
                    "best_val_acc_at_loss": self.best_val_acc_at_loss,
                }
            )

            print(
                f"Epoch {epoch_idx:03d}/{total_epochs:03d} | "
                f"LR: {current_lr:.6e} | "
                f"Train: loss={train_loss:.4f}, acc={train_acc:.2f}%, time={train_time:.1f}s || "
                f"Val: loss={val_loss:.4f}, acc={val_acc:.2f}%, time={val_time:.1f}s"
                f"{saved_flag}"
            )

            if patience_counter >= self.patience:
                print(
                    f"\n🛑 触发早停：验证集 loss 连续 {self.patience} 轮未下降。"
                )
                break

        print("\n" + "=" * 90)
        print("🎉 BJTU 训练完成")
        print(f"最佳 Epoch: {self.best_epoch}")
        print(f"Best Val Loss: {self.best_val_loss:.6f}")
        print(f"Val Acc at Best Loss: {self.best_val_acc_at_loss:.2f}%")
        print(f"最佳模型保存路径: {save_path}")
        print("=" * 90)

    def _train_one_epoch(
        self,
        train_loader,
        optimizer: optim.Optimizer,
        grad_clip: float = 1.0,
    ) -> Tuple[float, float]:
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            if len(batch) != 3:
                raise ValueError(
                    "train_loader 每个 batch 必须返回 "
                    "(modality_1, modality_2, labels)"
                )

            modality_1, modality_2, labels = batch
            modality_1, modality_2, labels = self._prepare_batch(
                modality_1,
                modality_2,
                labels,
            )

            optimizer.zero_grad(set_to_none=True)

            logits, gate_probs = self._forward_model(modality_1, modality_2)
            loss = self._compute_train_loss(logits, labels, gate_probs)

            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=grad_clip,
                )

            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size

            preds = torch.argmax(logits.detach(), dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

        if total == 0:
            raise RuntimeError("训练集为空，无法训练。")

        avg_loss = total_loss / total
        acc = 100.0 * correct / total

        return avg_loss, acc

    def validate(self, dataloader) -> Tuple[float, float]:
        """
        验证 / 测试共用逻辑。
        """
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                if len(batch) != 3:
                    raise ValueError(
                        "dataloader 每个 batch 必须返回 "
                        "(modality_1, modality_2, labels)"
                    )

                modality_1, modality_2, labels = batch
                modality_1, modality_2, labels = self._prepare_batch(
                    modality_1,
                    modality_2,
                    labels,
                )

                logits, _ = self._forward_model(modality_1, modality_2)
                loss = self.ce_loss(logits, labels)

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size

                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += batch_size

        if total == 0:
            raise RuntimeError("验证/测试集为空，无法评估。")

        avg_loss = total_loss / total
        acc = 100.0 * correct / total

        return avg_loss, acc

    def _save_checkpoint(
        self,
        save_path: str,
        epoch: int,
        optimizer: optim.Optimizer,
        scheduler,
        val_loss: float,
        val_acc: float,
    ) -> None:
        checkpoint: Dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "config": {
                "num_classes": int(self.config.NUM_CLASSES),
                "sequence_length": int(self.config.SEQUENCE_LENGTH),
                "in_channels_modality_1": int(self.config.IN_CHANNELS_MODALITY_1),
                "in_channels_modality_2": int(self.config.IN_CHANNELS_MODALITY_2),
                "active_modalities": self.active_modalities,
                "experiment_mode": getattr(self.config, "EXPERIMENT_MODE", "single_condition"),
                "source_conditions": getattr(self.config, "SOURCE_CONDITIONS", []),
                "target_conditions": getattr(self.config, "TARGET_CONDITIONS", []),
                "class_map": getattr(self.config, "DATASET_CLASS_MAP", {}),
            },
        }

        torch.save(checkpoint, save_path)

    def load_best_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"❌ 找不到 checkpoint 文件: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        print(f"✅ 已加载最佳 BJTU 模型: {checkpoint_path}")


def main() -> None:
    seed = 42
    set_seed(seed)

    config = BJTUConfig()

    data_dir = getattr(config, "DATA_DIR_BJTU", "data/raw/bjtu")
    checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_save_path = os.path.join(checkpoint_dir, "best_bjtu_motor.pth")

    train_loader, val_loader, test_loader = get_dataloaders_bjtu(
        root_dir=data_dir,
        batch_size=getattr(config, "BATCH_SIZE", None),
        seed=seed,
    )

    trainer = BJTUTrainer(config=config)

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_path=model_save_path,
    )

    print("\n" + "=" * 90)
    print("🕵️ 启动最终 Test Split 盲测评估")
    print("=" * 90)

    trainer.load_best_checkpoint(model_save_path)
    test_loss, test_acc = trainer.validate(test_loader)

    print(
        f"👉 BJTU 电机子任务最终测试结果: "
        f"Accuracy={test_acc:.2f}% | Loss={test_loss:.4f}"
    )
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()