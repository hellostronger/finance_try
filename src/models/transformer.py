"""
Transformer模型
基于论文配置的Transformer编码器架构
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Tuple
import math
import joblib
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.config import load_config


class PositionalEncoding(nn.Module):
    """
    位置编码模块
    使用正弦函数进行位置编码
    """

    def __init__(self, d_model: int, max_len: int = 500):
        super(PositionalEncoding, self).__init__()

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model)

        Returns:
            添加位置编码后的张量
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    """
    Transformer模型用于财报公告日股价预测

    配置（基于论文）:
    - 2个编码器层
    - 4个注意力头
    - 前馈维度256
    - Dropout 0.5
    """

    def __init__(
        self,
        input_dim: int = 21,
        d_model: int = 64,
        num_encoder_layers: int = 2,
        num_attention_heads: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.5,
        num_classes: int = 3,
        max_seq_len: int = 30
    ):
        super(TransformerModel, self).__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes

        # 输入嵌入层（将输入维度映射到d_model）
        self.input_projection = nn.Linear(input_dim, d_model)

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )

        # 全连接分类层
        self.fc = nn.Linear(d_model, num_classes)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量 (batch_size, seq_len, input_dim)

        Returns:
            输出张量 (batch_size, num_classes)
        """
        # 输入投影
        x = self.input_projection(x)

        # 添加位置编码
        x = self.pos_encoder(x)

        # Transformer编码
        x = self.transformer_encoder(x)

        # 全局平均池化
        x = x.mean(dim=1)  # (batch_size, d_model)

        # Dropout
        x = self.dropout(x)

        # 分类
        x = self.fc(x)

        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测概率
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


class TransformerTrainer:
    """
    Transformer训练器
    """

    def __init__(self, config_path: Optional[str] = None):
        self.logger = get_logger()
        self.config = load_config(config_path)

        # 训练配置
        training_config = self.config.get('model', {}).get('training', {})
        self.batch_size = training_config.get('batch_size', 8)
        self.learning_rate = training_config.get('learning_rate', 5e-5)
        self.epochs = training_config.get('epochs', 15)
        self.early_stopping_patience = training_config.get('early_stopping_patience', 5)

        # 类别权重
        class_weights = self.config.get('model', {}).get('class_weights', {})
        self.class_weights = torch.tensor([
            class_weights.get('up', 1.5),
            class_weights.get('down', 1.5),
            class_weights.get('neutral', 1.0)
        ])

        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"使用设备: {self.device}")

        # 模型
        self.model = None

    def create_model(self, input_dim: int = 21, max_seq_len: int = 30) -> TransformerModel:
        """
        创建Transformer模型

        Args:
            input_dim: 输入特征维度
            max_seq_len: 最大序列长度

        Returns:
            Transformer模型
        """
        transformer_config = self.config.get('model', {}).get('transformer', {})
        d_model = input_dim * 3  # 将输入维度扩大
        num_encoder_layers = transformer_config.get('num_encoder_layers', 2)
        num_attention_heads = transformer_config.get('num_attention_heads', 4)
        feedforward_dim = transformer_config.get('feedforward_dim', 256)
        dropout = transformer_config.get('dropout', 0.5)

        self.model = TransformerModel(
            input_dim=input_dim,
            d_model=d_model,
            num_encoder_layers=num_encoder_layers,
            num_attention_heads=num_attention_heads,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            max_seq_len=max_seq_len
        )

        self.model.to(self.device)
        self.logger.info(f"Transformer模型创建完成: d_model={d_model}, "
                        f"num_layers={num_encoder_layers}, num_heads={num_attention_heads}")

        return self.model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        训练模型
        """
        # 创建模型
        input_dim = X_train.shape[2]
        max_seq_len = X_train.shape[1]
        if self.model is None:
            self.create_model(input_dim, max_seq_len)

        # 准备数据
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)

        # 创建数据加载器
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )

        # 验证数据
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.LongTensor(y_val).to(self.device)
            val_dataset = torch.utils.data.TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=self.batch_size, shuffle=False
            )

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss(weight=self.class_weights.to(self.device))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # 训练历史
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        # 训练循环
        for epoch in range(self.epochs):
            # 训练模式
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()

                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()

            train_loss /= len(train_loader)
            train_acc = train_correct / train_total

            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)

            # 验证
            if X_val is not None:
                self.model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)

                        val_loss += loss.item()
                        _, predicted = torch.max(outputs.data, 1)
                        val_total += batch_y.size(0)
                        val_correct += (predicted == batch_y).sum().item()

                val_loss /= len(val_loader)
                val_acc = val_correct / val_total

                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)

                # 早停
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        self.logger.info(f"早停触发，epoch {epoch}")
                        if best_model_state:
                            self.model.load_state_dict(best_model_state)
                        break

                self.logger.info(f"Epoch {epoch+1}/{self.epochs} - "
                                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            else:
                self.logger.info(f"Epoch {epoch+1}/{self.epochs} - "
                                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测类别"""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            outputs = self.model(X_tensor)
            _, predicted = torch.max(outputs.data, 1)

        return predicted.cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            proba = self.model.predict_proba(X_tensor)

        return proba.cpu().numpy()

    def save(self, path: str) -> bool:
        """保存模型"""
        try:
            torch.save(self.model.state_dict(), path)
            self.logger.info(f"模型保存成功: {path}")
            return True
        except Exception as e:
            self.logger.error(f"模型保存失败: {e}")
            return False

    def load(self, path: str) -> bool:
        """加载模型"""
        try:
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            self.logger.info(f"模型加载成功: {path}")
            return True
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            return False


# 测试代码
if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.randn(100, 30, 21)
    y = np.random.randint(0, 3, 100)

    trainer = TransformerTrainer()
    trainer.create_model(21, 30)
    history = trainer.train(X[:80], y[:80], X[80:], y[80:])
    print("训练历史:", history)