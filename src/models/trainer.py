"""
模型训练器
整合基线模型、LSTM、Transformer的训练和评估
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import json

from .baseline import BaselineModel
from .lstm import LSTMTrainer
from .transformer import TransformerTrainer
from ..utils.logger import get_logger
from ..utils.config import load_config


class Trainer:
    """
    统一训练器 - 管理所有模型的训练、评估和消融实验
    """

    def __init__(self, config_path: Optional[str] = None):
        self.logger = get_logger()
        self.config = load_config(config_path)

        # 设备
        import torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"使用设备: {self.device}")

        # 模型实例
        self.baseline_model = None
        self.lstm_trainer = None
        self.transformer_trainer = None

        # 训练结果
        self.results = {}

    def prepare_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        准备训练和验证数据

        Args:
            X: 特征矩阵 (N, T, D)
            y: 目标数组 (N,)
            validation_split: 验证集比例

        Returns:
            (X_train, X_val, y_train, y_val)
        """
        n_samples = len(X)

        # 随机打乱
        indices = np.random.permutation(n_samples)
        X = X[indices]
        y = y[indices]

        # 分割
        val_size = int(n_samples * validation_split)

        X_train = X[:-val_size]
        X_val = X[-val_size:]
        y_train = y[:-val_size]
        y_val = y[-val_size:]

        self.logger.info(f"数据分割: 训练集 {len(X_train)}, 验证集 {len(X_val)}")

        return X_train, X_val, y_train, y_val

    def train_baseline(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        训练基线模型（逻辑回归）

        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_val: 验证特征
            y_val: 验证目标

        Returns:
            训练结果
        """
        self.logger.info("=== 开始训练基线模型 ===")

        self.baseline_model = BaselineModel()
        train_metrics = self.baseline_model.fit(X_train, y_train)

        results = {
            'model': 'baseline',
            'train_metrics': train_metrics
        }

        if X_val is not None and y_val is not None:
            val_metrics = self.baseline_model.evaluate(X_val, y_val)
            results['val_metrics'] = val_metrics
            self.logger.info(f"验证集指标: Accuracy={val_metrics['accuracy']:.4f}, "
                           f"Macro-F1={val_metrics['macro_f1']:.4f}")

        self.results['baseline'] = results
        return results

    def train_lstm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        训练LSTM模型

        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_val: 验证特征
            y_val: 验证目标

        Returns:
            训练结果
        """
        self.logger.info("=== 开始训练LSTM模型 ===")

        self.lstm_trainer = LSTMTrainer()
        history = self.lstm_trainer.train(X_train, y_train, X_val, y_val)

        results = {
            'model': 'lstm',
            'history': history
        }

        # 计算验证集指标
        if X_val is not None and y_val is not None:
            y_pred = self.lstm_trainer.predict(X_val)
            val_metrics = self._compute_metrics(y_val, y_pred)
            results['val_metrics'] = val_metrics
            self.logger.info(f"验证集指标: Accuracy={val_metrics['accuracy']:.4f}, "
                           f"Macro-F1={val_metrics['macro_f1']:.4f}")

        self.results['lstm'] = results
        return results

    def train_transformer(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        训练Transformer模型

        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_val: 验证特征
            y_val: 验证目标

        Returns:
            训练结果
        """
        self.logger.info("=== 开始训练Transformer模型 ===")

        self.transformer_trainer = TransformerTrainer()
        history = self.transformer_trainer.train(X_train, y_train, X_val, y_val)

        results = {
            'model': 'transformer',
            'history': history
        }

        # 计算验证集指标
        if X_val is not None and y_val is not None:
            y_pred = self.transformer_trainer.predict(X_val)
            val_metrics = self._compute_metrics(y_val, y_pred)
            results['val_metrics'] = val_metrics
            self.logger.info(f"验证集指标: Accuracy={val_metrics['accuracy']:.4f}, "
                           f"Macro-F1={val_metrics['macro_f1']:.4f}")

        self.results['transformer'] = results
        return results

    def train_all_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2
    ) -> Dict[str, Dict[str, Any]]:
        """
        训练所有模型并对比结果

        Args:
            X: 特征矩阵
            y: 目标数组
            validation_split: 验证集比例

        Returns:
            所有模型的训练结果
        """
        # 准备数据
        X_train, X_val, y_train, y_val = self.prepare_data(X, y, validation_split)

        # 训练所有模型
        self.train_baseline(X_train, y_train, X_val, y_val)
        self.train_lstm(X_train, y_train, X_val, y_val)
        self.train_transformer(X_train, y_train, X_val, y_val)

        # 对比结果
        self._compare_results()

        return self.results

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        计算评估指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签

        Returns:
            指标字典
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, average='macro'),
            'weighted_f1': f1_score(y_true, y_pred, average='weighted'),
            'precision': precision_score(y_true, y_pred, average='macro'),
            'recall': recall_score(y_true, y_pred, average='macro'),
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }

        # 计算自定义成本
        cm = metrics['confusion_matrix']
        cost = 0
        for i in range(3):
            for j in range(3):
                if i != j:
                    if (i == 0 and j == 1) or (i == 1 and j == 0):
                        cost += cm[i, j] * 3
                    else:
                        cost += cm[i, j] * 1
        metrics['custom_cost'] = cost

        return metrics

    def _compare_results(self) -> None:
        """
        对比所有模型的结果
        """
        self.logger.info("=== 模型对比 ===")

        comparison = []
        for model_name, result in self.results.items():
            if 'val_metrics' in result:
                metrics = result['val_metrics']
                comparison.append({
                    'model': model_name,
                    'accuracy': metrics['accuracy'],
                    'macro_f1': metrics['macro_f1'],
                    'custom_cost': metrics['custom_cost']
                })

        if comparison:
            df = pd.DataFrame(comparison)
            self.logger.info(df.to_string(index=False))

            # 找出最佳模型
            best_f1_model = df.loc[df['macro_f1'].idxmax(), 'model']
            best_cost_model = df.loc[df['custom_cost'].idxmin(), 'model']

            self.logger.info(f"最佳Macro-F1模型: {best_f1_model}")
            self.logger.info(f"最低成本模型: {best_cost_model}")

    def run_ablation_study(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2,
        use_sentiment: bool = True
    ) -> Dict[str, Any]:
        """
        运行消融实验（评估情绪特征的贡献）

        Args:
            X: 特征矩阵 (N, T, D)
            y: 目标数组
            validation_split: 验证集比例
            use_sentiment: 是否使用情绪特征

        Returns:
            消融实验结果
        """
        self.logger.info(f"=== 消融实验: use_sentiment={use_sentiment} ===")

        # 准备数据
        X_train, X_val, y_train, y_val = self.prepare_data(X, y, validation_split)

        # 如果不使用情绪特征，只取前18维特征（技术3 + 基本面15）
        if not use_sentiment:
            X_train = X_train[:, :, :18]
            X_val = X_val[:, :, :18]
            self.logger.info("使用18维特征（不含情绪）")

        # 训练模型
        ablation_results = {}

        # 基线模型
        baseline = BaselineModel()
        baseline.fit(X_train, y_train)
        baseline_metrics = baseline.evaluate(X_val, y_val)
        ablation_results['baseline'] = baseline_metrics

        # LSTM模型
        lstm_trainer = LSTMTrainer()
        lstm_trainer.train(X_train, y_train, X_val, y_val)
        y_pred_lstm = lstm_trainer.predict(X_val)
        lstm_metrics = self._compute_metrics(y_val, y_pred_lstm)
        ablation_results['lstm'] = lstm_metrics

        # Transformer模型
        transformer_trainer = TransformerTrainer()
        transformer_trainer.train(X_train, y_train, X_val, y_val)
        y_pred_transformer = transformer_trainer.predict(X_val)
        transformer_metrics = self._compute_metrics(y_val, y_pred_transformer)
        ablation_results['transformer'] = transformer_metrics

        return ablation_results

    def save_models(self, save_path: str = "models") -> bool:
        """
        保存所有训练好的模型

        Args:
            save_path: 保存目录

        Returns:
            是否成功
        """
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)

        success = True

        # 保存基线模型
        if self.baseline_model:
            if not self.baseline_model.save(save_dir / "baseline_model.joblib"):
                success = False

        # 保存LSTM模型
        if self.lstm_trainer:
            if not self.lstm_trainer.save(save_dir / "lstm_model.pt"):
                success = False

        # 保存Transformer模型
        if self.transformer_trainer:
            if not self.transformer_trainer.save(save_dir / "transformer_model.pt"):
                success = False

        # 保存训练结果
        with open(save_dir / "training_results.json", 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2, default=str)

        return success

    def load_models(self, load_path: str = "models") -> bool:
        """
        加载所有模型

        Args:
            load_path: 加载目录

        Returns:
            是否成功
        """
        load_dir = Path(load_path)

        success = True

        # 加载基线模型
        if (load_dir / "baseline_model.joblib").exists():
            self.baseline_model = BaselineModel()
            if not self.baseline_model.load(load_dir / "baseline_model.joblib"):
                success = False

        # 加载LSTM模型
        if (load_dir / "lstm_model.pt").exists():
            self.lstm_trainer = LSTMTrainer()
            self.lstm_trainer.create_model()
            if not self.lstm_trainer.load(load_dir / "lstm_model.pt"):
                success = False

        # 加载Transformer模型
        if (load_dir / "transformer_model.pt").exists():
            self.transformer_trainer = TransformerTrainer()
            self.transformer_trainer.create_model()
            if not self.transformer_trainer.load(load_dir / "transformer_model.pt"):
                success = False

        return success


# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    X = np.random.randn(100, 30, 21)
    y = np.random.randint(0, 3, 100)

    trainer = Trainer()
    results = trainer.train_all_models(X, y)
    print("训练结果:", results)