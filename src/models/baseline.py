"""
基线模型 - 逻辑回归
用于与其他深度学习模型对比
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import joblib
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.config import load_config


class BaselineModel:
    """
    逻辑回归基线模型
    将时间序列特征展平后进行分类
    """

    def __init__(self, config_path: Optional[str] = None):
        self.logger = get_logger()
        self.config = load_config(config_path)

        # 模型配置
        baseline_config = self.config.get('model', {}).get('baseline', {})
        self.solver = baseline_config.get('solver', 'lbfgs')
        self.max_iter = baseline_config.get('max_iter', 1000)

        # 模型实例
        self.model = None

    def _flatten_features(self, X: np.ndarray) -> np.ndarray:
        """
        将3D特征矩阵展平为2D

        Args:
            X: (N, T, D) 形状的特征矩阵

        Returns:
            (N, T*D) 形状的展平特征
        """
        N, T, D = X.shape
        return X.reshape(N, T * D)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_weight: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        训练模型

        Args:
            X: 特征矩阵 (N, T, D)
            y: 目标数组 (N,)
            class_weight: 类别权重

        Returns:
            训练结果字典
        """
        # 展平特征
        X_flat = self._flatten_features(X)

        self.logger.info(f"基线模型训练: X.shape={X_flat.shape}, y.shape={y.shape}")

        # 处理缺失值
        X_flat = np.nan_to_num(X_flat, nan=0.0)

        # 设置类别权重（处理不平衡）
        if class_weight is None:
            class_weight = self.config.get('model', {}).get('class_weights', None)
            if class_weight:
                class_weight = {0: class_weight.get('up', 1.5),
                               1: class_weight.get('down', 1.5),
                               2: class_weight.get('neutral', 1.0)}

        # 创建模型
        self.model = LogisticRegression(
            solver=self.solver,
            max_iter=self.max_iter,
            class_weight=class_weight if class_weight else 'balanced',
            multi_class='multinomial',
            random_state=42
        )

        # 训练
        self.model.fit(X_flat, y)

        # 计算训练集指标
        y_pred = self.model.predict(X_flat)
        metrics = self._compute_metrics(y, y_pred)

        self.logger.info(f"基线模型训练完成 - Accuracy: {metrics['accuracy']:.4f}, Macro-F1: {metrics['macro_f1']:.4f}")

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别

        Args:
            X: 特征矩阵 (N, T, D)

        Returns:
            预测类别数组
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用fit方法")

        X_flat = self._flatten_features(X)
        X_flat = np.nan_to_num(X_flat, nan=0.0)

        return self.model.predict(X_flat)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率

        Args:
            X: 特征矩阵 (N, T, D)

        Returns:
            概率数组 (N, num_classes)
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用fit方法")

        X_flat = self._flatten_features(X)
        X_flat = np.nan_to_num(X_flat, nan=0.0)

        return self.model.predict_proba(X_flat)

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

        # 计算各类别指标
        for i, name in enumerate(['up', 'down', 'neutral']):
            metrics[f'{name}_precision'] = precision_score(y_true, y_pred, labels=[i], average='micro')
            metrics[f'{name}_recall'] = recall_score(y_true, y_pred, labels=[i], average='micro')
            metrics[f'{name}_f1'] = f1_score(y_true, y_pred, labels=[i], average='micro')

        # 计算自定义成本（方向误判成本）
        cm = metrics['confusion_matrix']
        # UP↔DOWN误判成本为3，其他为1
        cost = 0
        for i in range(3):
            for j in range(3):
                if i != j:
                    if (i == 0 and j == 1) or (i == 1 and j == 0):  # UP↔DOWN
                        cost += cm[i, j] * 3
                    else:
                        cost += cm[i, j] * 1
        metrics['custom_cost'] = cost

        return metrics

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        评估模型

        Args:
            X: 特征矩阵
            y: 真实标签

        Returns:
            评估指标
        """
        y_pred = self.predict(X)
        return self._compute_metrics(y, y_pred)

    def save(self, path: str) -> bool:
        """保存模型"""
        try:
            joblib.dump(self.model, path)
            self.logger.info(f"模型保存成功: {path}")
            return True
        except Exception as e:
            self.logger.error(f"模型保存失败: {e}")
            return False

    def load(self, path: str) -> bool:
        """加载模型"""
        try:
            self.model = joblib.load(path)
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

    model = BaselineModel()
    metrics = model.fit(X, y)
    print("训练指标:", metrics)