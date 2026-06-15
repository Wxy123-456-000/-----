# 文件路径：code/model/train_ottawa.py

import torch
import torch.optim as optim
import time
import os
import sys
import random
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from code.model.core_model import DualModalFaultDiagnosis
from code.model.loss import JointLoss
from code.utils.config_ottawa import OttawaConfig
from code.utils.dataloader_ottawa import get_dataloaders_ottawa

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class OttawaTrainer:
    def __init__(self):
        self.config = OttawaConfig()
        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
        self.criterion = JointLoss(alpha_balance=0.01).to(self.device)
        
        # 🚀 核心修复：对齐主训练脚本，改用 Validation Loss 最小化作为保存和早停基准
        self.best_val_loss = float('inf')  
        self.best_val_acc_at_loss = 0.0
        self.patience = getattr(self.config, "PATIENCE", 15)

    def train(self, train_loader, val_loader, save_path='checkpoints/best_ottawa_model.pth'):
        print("=" * 85)
        print(f"🚀 启动 Ottawa 严谨时序隔离评估协议 | {self.config.NUM_CLASSES}分类")
        print(f"📍 物理映射 -> 模态1: {self.config.MODALITY_1_NAME} | 模态2: {self.config.MODALITY_2_NAME}")
        print("=" * 85)
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.config.LEARNING_RATE, weight_decay=self.config.WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.TOTAL_EPOCHS, eta_min=1e-6)
        
        patience_counter = 0  
        loss_history = [] 
        
        for epoch in range(self.config.TOTAL_EPOCHS):
            self.model.train()  
            total_loss, correct, total = 0.0, 0, 0
            train_start = time.time()
            
            # --- 训练阶段：采用泛化的模态命名，解耦特定物理信号 ---
            for modality_1, modality_2, labels in train_loader:
                modality_1 = modality_1.to(self.device)
                modality_2 = modality_2.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                logits, gate_probs = self.model(modality_1, modality_2)
                # 统一为联合损失计算，确保跨数据集平移时评估基准一致
                loss, loss_ce, loss_bal = self.criterion(logits, labels, moe_gate_probs=gate_probs)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0) 
                optimizer.step()  
                
                total_loss += loss.item() * labels.size(0)
                predicted = torch.argmax(logits.data, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
            train_loss = total_loss / total
            train_acc = 100. * correct / total
            loss_history.append(train_loss)
            scheduler.step()
            train_time = time.time() - train_start

            # --- 验证阶段 (高频反馈并控制早停) ---
            val_start = time.time()
            val_loss, val_acc = self._validate(val_loader)
            val_time = time.time() - val_start
            
            saved_flag = ""
            # 🚀 修复点：以最低的验证集 Loss 作为优胜准则，提升模型整体的泛化界限
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc_at_loss = val_acc
                torch.save(self.model.state_dict(), save_path) 
                patience_counter = 0  
                saved_flag = " 💾 [Best Val Loss Saved!]"
            else:
                patience_counter += 1
                saved_flag = f" ⏳ [Patience: {patience_counter}/{self.patience}]"
            
            print(f"Round {epoch+1:03d} | Train Time: {train_time:.1f}s | Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% || "
                  f"Val Time: {val_time:.1f}s | Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%{saved_flag}")
                  
            if patience_counter >= self.patience:
                print(f"\n🛑 触发早停机制 (Early Stopping)! 验证集 Loss 已连续 {self.patience} 轮未下降。")
                break
                  
        print(f"\n🎉 训练圆满结束！最佳验证模型已保存在: {save_path}")
        self._plot_loss_curve(loss_history)

    def _plot_loss_curve(self, loss_history, save_dir="code/results/ottawa"):
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(8, 6))
        plt.plot(loss_history, label='Ottawa Training Loss', color='#45B39D', linewidth=2)
        plt.yscale('log')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (log scale)')
        plt.title('Ottawa Dataset - Training Loss')
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plot_path = os.path.join(save_dir, "training_loss_curve.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()

    def _validate(self, dataloader):
        self.model.eval()  
        correct, total = 0, 0
        total_loss = 0.0
        
        with torch.no_grad():  
            for modality_1, modality_2, labels in dataloader:
                modality_1 = modality_1.to(self.device)
                modality_2 = modality_2.to(self.device)
                labels = labels.to(self.device)
                
                # 显式解包，接收第二个返回值 gate_probs
                logits, _ = self.model(modality_1, modality_2)
                loss = self.criterion.ce_loss(logits, labels)
                
                predicted = torch.argmax(logits.data, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                total_loss += loss.item() * labels.size(0)

        return total_loss / total, 100. * correct / total

if __name__ == "__main__":
    os.makedirs('checkpoints', exist_ok=True)
    set_seed(42)
    data_dir = "data/raw/ottawa" 
    
    train_loader, val_loader, test_loader = get_dataloaders_ottawa(root_dir=data_dir)
    trainer = OttawaTrainer()
    model_save_path = 'checkpoints/best_ottawa_model.pth'
    
    trainer.train(train_loader, val_loader, save_path=model_save_path)
    
    print("\n" + "=" * 85)
    print("🕵️‍♂️ 启动最终学术测试集 (Test Split) 盲测评估")
    trainer.model.load_state_dict(torch.load(model_save_path))
    test_loss, test_acc = trainer._validate(test_loader)
    print(f"👉 严格复现协议下，最终 {trainer.config.NUM_CLASSES}分类 测试集准确率: {test_acc:.2f}% (Loss: {test_loss:.4f})")
    print("=" * 85 + "\n")