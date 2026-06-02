"""
LSTM模型
基于论文配置的2层堆叠LSTM
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, Tuple
import joblib
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.config import load_config


class LSTMModel(nn.Module):
    """
    LSTM模型用于财报公告日股价预测

    配置（基于论文）:
    - 2层堆叠LSTM
    - 隐藏维度64
    - Dropout 0.5
    """

    def __init__(
        self,
        input_dim: int = 21,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        num_classes: int = 3,
        bidirectional: bool = False
    ):
        super(LSTMModel, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # 全连接层
        fc_input_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, num_classes)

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
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)

        # 使用最后一个时间步的输出
        if self.bidirectional:
            # 拼接双向的最后隐藏状态
            last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            last_hidden = h_n[-1]

        # Dropout
        out = self.dropout(last_hidden)

        # 全连接
        out = self.fc(out)

        return out

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测概率

        Args:
            x: 输入张量

        Returns:
            概率张量
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=-1)


class LSTMTrainer:
    """
    LSTM训练器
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

    def create_model(self, input_dim: int = 21) -> LSTMModel:
        """
        创建LSTM模型

        Args:
            input_dim: 输入特征维度

        Returns:
            LSTM模型
        """
        lstm_config = self.config.get('model', {}).get('lstm', {})
        hidden_dim = lstm_config.get('hidden_dim', 64)
        num_layers = lstm_config.get('num_layers', 2)
        dropout = lstm_config.get('dropout', 0.5)
        bidirectional = lstm_config.get('bidirectional', False)

        self.model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional
        )

        self.model.to(self.device)
        self.logger.info(f"LSTM模型创建完成: hidden_dim={hidden_dim}, num_layers={num_layers}")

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

        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_val: 验证特征（可选）
            y_val: 验证目标（可选）

        Returns:
            训练历史和指标
        """
        # 创建模型
        input_dim = X_train.shape[2]
        if self.model is None:
            self.create_model(input_dim)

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

        # 训练循环
        for epoch in range(self.epochs):
            # 训练模式
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()

                # 前向传播
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)

                # 反向传播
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
        """
        预测类别

        Args:
            X: 特征矩阵

        Returns:
            预测类别
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            outputs = self.model(X_tensor)
            _, predicted = torch.max(outputs.data, 1)

        return predicted.cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率

        Args:
            X: 特征矩阵

        Returns:
            概率数组
        """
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
    # 创建测试数据
    np.random.seed(42)
    X = np.random.randn(100, 30, 21)
    y = np.random.randint(0, 3, 100)

    trainer = LSTMTrainer()
    trainer.create_model(21)
    history = trainer.train(X[:80], y[:80], X[80:], y[80:])
    print("训练历史:", history)