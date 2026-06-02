"""
特征构建器模块
整合技术指标、基本面指标、情绪指标，构建完整特征矩阵
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import joblib
from tqdm import tqdm

from .technical import TechnicalIndicators
from .fundamental import FundamentalFeatures
from .sentiment import SentimentAnalyzer
from ..utils.logger import get_logger
from ..utils.config import load_config


class FeatureBuilder:
    """
    特征构建器
    整合所有特征源，构建完整的时间序列特征矩阵
    """

    # 特征维度定义
    TECH_DIM = 3      # 技术指标维度
    FUND_DIM = 15     # 基本面指标维度
    SENT_DIM = 3      # 情绪指标维度
    TOTAL_DIM = 21    # 总维度

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化特征构建器

        Args:
            config_path: 配置文件路径
        """
        self.logger = get_logger()
        self.config = load_config(config_path)

        # 初始化各特征处理器
        self.technical = TechnicalIndicators()
        self.fundamental = FundamentalFeatures()
        self.sentiment = SentimentAnalyzer(config_path)

        # 配置参数
        self.lookback_days = self.config.get('data', {}).get('lookback_days', 30)
        self.price_threshold = self.config.get('data', {}).get('price_threshold', 0.03)

        # 特征配置
        self.use_fundamental = self.config.get('features', {}).get('fundamental', {}).get('enabled', True)
        self.use_technical = self.config.get('features', {}).get('technical', {}).get('enabled', True)
        self.use_sentiment = self.config.get('features', {}).get('sentiment', {}).get('enabled', True)

    def build_sample_features(
        self,
        sample: Dict[str, Any],
        normalize: bool = True
    ) -> Tuple[np.ndarray, int]:
        """
        为单个样本构建特征矩阵和目标

        Args:
            sample: 样本字典（包含price, fundamental等）
            normalize: 是否标准化

        Returns:
            (特征矩阵 (30, 21), 目标类别)
        """
        # 初始化特征矩阵
        features = np.zeros((self.lookback_days, self.TOTAL_DIM))

        # 1. 技术指标 (3维)
        if self.use_technical:
            window_prices = sample.get('window_prices', pd.DataFrame())
            if not window_prices.empty:
                tech_features = self.technical.build_time_series_features(
                    window_prices, self.lookback_days
                )
                features[:, :self.TECH_DIM] = tech_features

        # 2. 基本面指标 (15维) - 在整个时间窗口保持一致
        if self.use_fundamental:
            fundamental_df = sample.get('fundamental', pd.DataFrame())
            ea_price = sample.get('ea_price', 0)

            fund_vector = self.fundamental.build_feature_vector(
                fundamental_df, ea_price, normalize
            )
            # 基本面特征在整个窗口保持一致
            features[:, self.TECH_DIM:self.TECH_DIM + self.FUND_DIM] = fund_vector

        # 3. 情绪指标 (3维) - 在整个时间窗口保持一致
        if self.use_sentiment:
            # 假设sample中有news_data
            news_data = sample.get('news_data', pd.DataFrame())
            if not news_data.empty:
                sent_vector = self.sentiment.build_sentiment_features(news_data)
            else:
                # 默认中性情绪
                sent_vector = np.array([0.0, 0.0, 1.0])

            features[:, self.TECH_DIM + self.FUND_DIM:] = sent_vector

        # 目标
        target = sample.get('target', 2)

        return features, target

    def build_all_samples(
        self,
        samples: List[Dict[str, Any]],
        show_progress: bool = True,
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        为所有样本构建特征矩阵和目标

        Args:
            samples: 样本列表
            show_progress: 是否显示进度
            normalize: 是否标准化

        Returns:
            (特征矩阵 (N, 30, 21), 目标数组 (N,))
        """
        if not samples:
            return np.zeros((0, self.lookback_days, self.TOTAL_DIM)), np.zeros(0)

        # 计算基本面统计信息（用于标准化）
        if normalize and self.use_fundamental:
            all_fund_data = [s.get('fundamental', pd.DataFrame()) for s in samples]
            all_features = []
            for fd in all_fund_data:
                ratios = self.fundamental.extract_ratios_from_data(fd)
                all_features.append(ratios)
            self.fundamental.compute_feature_stats(all_features)

        # 构建特征
        all_features = []
        all_targets = []

        iterator = tqdm(samples, desc="构建特征") if show_progress else samples

        for sample in iterator:
            features, target = self.build_sample_features(sample, normalize)
            all_features.append(features)
            all_targets.append(target)

        # 转换为数组
        X = np.array(all_features)
        y = np.array(all_targets)

        self.logger.info(f"构建特征完成: X.shape={X.shape}, y.shape={y.shape}")

        # 统计目标分布
        unique, counts = np.unique(y, return_counts=True)
        target_dist = {int(u): int(c) for u, c in zip(unique, counts)}
        self.logger.info(f"目标分布: 涨={target_dist.get(0, 0)}, "
                        f"跌={target_dist.get(1, 0)}, "
                        f"平={target_dist.get(2, 0)}")

        return X, y

    def build_features_without_sentiment(
        self,
        samples: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建不含情绪特征的样本（用于消融实验）

        Args:
            samples: 样本列表
            show_progress: 是否显示进度

        Returns:
            (特征矩阵 (N, 30, 18), 目标数组)
        """
        # 临时禁用情绪特征
        original_sentiment = self.use_sentiment
        self.use_sentiment = False

        # 重新定义总维度
        temp_total_dim = self.TECH_DIM + self.FUND_DIM

        # 构建（会缺少情绪维度）
        X, y = self.build_all_samples(samples, show_progress)

        # 只取前18维
        X = X[:, :, :temp_total_dim]

        # 恢复配置
        self.use_sentiment = original_sentiment

        return X, y

    def prepare_for_training(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        准备训练和验证数据

        Args:
            X: 特征矩阵
            y: 目标数组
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

        self.logger.info(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")

        return X_train, X_val, y_train, y_val

    def handle_missing_values(
        self,
        X: np.ndarray,
        method: str = 'forward_fill'
    ) -> np.ndarray:
        """
        处理缺失值

        Args:
            X: 特征矩阵
            method: 处理方法 ('forward_fill', 'mean', 'zero')

        Returns:
            处理后的特征矩阵
        """
        if method == 'zero':
            # 零填充
            X = np.nan_to_num(X, nan=0.0)

        elif method == 'mean':
            # 均值填充
            for i in range(X.shape[2]):  # 每个特征维度
                mean_val = np.nanmean(X[:, :, i])
                X[:, :, i] = np.where(np.isnan(X[:, :, i]), mean_val, X[:, :, i])

        elif method == 'forward_fill':
            # 前向填充
            for sample_idx in range(X.shape[0]):
                for feat_idx in range(X.shape[2]):
                    series = X[sample_idx, :, feat_idx]
                    # 前向填充
                    mask = np.isnan(series)
                    if mask.any():
                        # 找到第一个有效值
                        first_valid = None
                        for i in range(len(series)):
                            if not mask[i]:
                                first_valid = series[i]
                                break
                        if first_valid is not None:
                            series[mask] = first_valid
                        else:
                            series[:] = 0
                        X[sample_idx, :, feat_idx] = series

        return X

    def normalize_features(
        self,
        X: np.ndarray,
        method: str = 'zscore'
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        标准化特征

        Args:
            X: 特征矩阵 (N, T, D)
            method: 标准化方法 ('zscore', 'minmax')

        Returns:
            (标准化后的特征, 统计信息)
        """
        stats = {}

        for feat_idx in range(X.shape[2]):
            feat_values = X[:, :, feat_idx].flatten()

            if method == 'zscore':
                mean = np.mean(feat_values)
                std = np.std(feat_values)
                if std > 0:
                    X[:, :, feat_idx] = (X[:, :, feat_idx] - mean) / std
                stats[feat_idx] = {'mean': mean, 'std': std}

            elif method == 'minmax':
                min_val = np.min(feat_values)
                max_val = np.max(feat_values)
                if max_val > min_val:
                    X[:, :, feat_idx] = (X[:, :, feat_idx] - min_val) / (max_val - min_val)
                stats[feat_idx] = {'min': min_val, 'max': max_val}

        return X, stats

    def save_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        filename: str = "features.joblib"
    ) -> bool:
        """
        保存特征和目标

        Args:
            X: 特征矩阵
            y: 目标数组
            filename: 文件名

        Returns:
            是否成功
        """
        processed_path = self.config.get('data', {}).get('processed_data_path', 'data/processed')
        save_path = Path(processed_path) / filename

        try:
            joblib.dump({'X': X, 'y': y}, save_path)
            self.logger.info(f"特征保存成功: {save_path}")
            return True
        except Exception as e:
            self.logger.error(f"特征保存失败: {e}")
            return False

    def load_features(
        self,
        filename: str = "features.joblib"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载特征和目标

        Args:
            filename: 文件名

        Returns:
            (特征矩阵, 目标数组)
        """
        processed_path = self.config.get('data', {}).get('processed_data_path', 'data/processed')
        load_path = Path(processed_path) / filename

        if not load_path.exists():
            self.logger.warning(f"特征文件不存在: {load_path}")
            return None, None

        try:
            data = joblib.load(load_path)
            self.logger.info(f"特征加载成功: {load_path}")
            return data['X'], data['y']
        except Exception as e:
            self.logger.error(f"特征加载失败: {e}")
            return None, None


# 测试代码
if __name__ == "__main__":
    builder = FeatureBuilder()

    # 创建测试样本
    test_samples = [
        {
            'window_prices': pd.DataFrame({
                'close': np.random.randn(30) + 10
            }),
            'fundamental': pd.DataFrame({
                '净资产收益率': [15],
                '每股收益': [2]
            }),
            'target': 0
        }
    ]

    X, y = builder.build_all_samples(test_samples)
    print(f"特征形状: {X.shape}")
    print(f"目标形状: {y.shape}")