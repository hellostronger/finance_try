"""
技术指标计算模块
计算动量、波动率、成交量等技术指标
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple


class TechnicalIndicators:
    """
    技术指标计算器
    """

    def __init__(self):
        pass

    def calculate_momentum(
        self,
        prices: pd.Series,
        window: int = 5
    ) -> float:
        """
        计算动量（收益率）

        Args:
            prices: 价格序列
            window: 回溯窗口

        Returns:
            动量值（收益率）
        """
        if len(prices) < window + 1:
            return 0.0

        current_price = prices.iloc[-1]
        past_price = prices.iloc[-window-1]

        return (current_price - past_price) / past_price

    def calculate_return_series(
        self,
        prices: pd.Series
    ) -> pd.Series:
        """
        计算收益率序列

        Args:
            prices: 价格序列

        Returns:
            收益率序列
        """
        return prices.pct_change()

    def calculate_volatility(
        self,
        prices: pd.Series,
        window: int = 20
    ) -> float:
        """
        计算波动率（收益率标准差）

        Args:
            prices: 价格序列
            window: 计算窗口

        Returns:
            波动率
        """
        if len(prices) < window:
            return 0.0

        returns = prices.pct_change()
        volatility = returns.tail(window).std()

        return volatility

    def calculate_volume_change(
        self,
        volumes: pd.Series,
        window: int = 5
    ) -> float:
        """
        计算成交量变化率

        Args:
            volumes: 成交量序列
            window: 回溯窗口

        Returns:
            成交量变化率
        """
        if len(volumes) < window + 1:
            return 0.0

        current_vol = volumes.iloc[-1]
        avg_vol = volumes.tail(window).mean()

        if avg_vol == 0:
            return 0.0

        return (current_vol - avg_vol) / avg_vol

    def calculate_price_features(
        self,
        price_data: pd.DataFrame,
        lookback_days: int = 30
    ) -> np.ndarray:
        """
        计算价格相关的特征（3维）

        Args:
            price_data: 价格数据DataFrame，需包含close列
            lookback_days: 回溯天数

        Returns:
            3维特征向量 [调整收盘价, 5日动量, 10日动量]
        """
        if price_data.empty:
            return np.zeros(3)

        prices = price_data['close']

        # 1. 调整收盘价（标准化）
        adjusted_close = prices.iloc[-1] / prices.mean() if prices.mean() > 0 else 0

        # 2. 5日动量
        momentum_5d = self.calculate_momentum(prices, 5)

        # 3. 10日动量
        momentum_10d = self.calculate_momentum(prices, 10)

        return np.array([adjusted_close, momentum_5d, momentum_10d])

    def calculate_extended_features(
        self,
        price_data: pd.DataFrame,
        lookback_days: int = 30
    ) -> Dict[str, float]:
        """
        计算扩展技术特征

        Args:
            price_data: 价格数据DataFrame
            lookback_days: 回溯天数

        Returns:
            特征字典
        """
        if price_data.empty:
            return {}

        features = {}

        prices = price_data['close']
        volumes = price_data.get('volume', pd.Series())

        # 价格动量
        features['momentum_5d'] = self.calculate_momentum(prices, 5)
        features['momentum_10d'] = self.calculate_momentum(prices, 10)
        features['momentum_20d'] = self.calculate_momentum(prices, 20)

        # 波动率
        features['volatility_5d'] = self.calculate_volatility(prices, 5)
        features['volatility_10d'] = self.calculate_volatility(prices, 10)
        features['volatility_20d'] = self.calculate_volatility(prices, 20)

        # 成交量变化
        if not volumes.empty:
            features['volume_change_5d'] = self.calculate_volume_change(volumes, 5)
            features['volume_change_10d'] = self.calculate_volume_change(volumes, 10)

        # 价格位置（相对于区间高低点）
        if len(prices) > 0:
            price_high = prices.max()
            price_low = prices.min()
            price_range = price_high - price_low
            if price_range > 0:
                features['price_position'] = (prices.iloc[-1] - price_low) / price_range
            else:
                features['price_position'] = 0.5

        # RSI（简化版本）
        features['rsi_14'] = self.calculate_rsi(prices, 14)

        return features

    def calculate_rsi(
        self,
        prices: pd.Series,
        window: int = 14
    ) -> float:
        """
        计算RSI（相对强弱指数）

        Args:
            prices: 价格序列
            window: 计算窗口

        Returns:
            RSI值 (0-100)
        """
        if len(prices) < window + 1:
            return 50.0

        returns = prices.diff()
        gains = returns.where(returns > 0, 0)
        losses = (-returns).where(returns < 0, 0)

        avg_gain = gains.tail(window).mean()
        avg_loss = losses.tail(window).mean()

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def build_time_series_features(
        self,
        price_data: pd.DataFrame,
        lookback_days: int = 30
    ) -> np.ndarray:
        """
        构建时间序列特征矩阵

        Args:
            price_data: 价格数据
            lookback_days: 时间窗口天数

        Returns:
            (lookback_days, 3) 的特征矩阵
        """
        if len(price_data) < lookback_days:
            # 填充不足的数据
            padded = self._pad_price_data(price_data, lookback_days)
        else:
            padded = price_data.tail(lookback_days)

        features = np.zeros((lookback_days, 3))

        for i in range(lookback_days):
            # 使用累积数据计算滚动特征
            window_data = padded.iloc[:i+1] if i < len(padded) else padded

            prices = window_data['close']

            # 标准化收盘价
            if len(prices) > 0:
                features[i, 0] = prices.iloc[-1] / prices.mean() if prices.mean() > 0 else 0

            # 计算动量（需要足够数据）
            if len(prices) >= 6:
                features[i, 1] = self.calculate_momentum(prices, 5)

            if len(prices) >= 11:
                features[i, 2] = self.calculate_momentum(prices, 10)

        return features

    def _pad_price_data(
        self,
        price_data: pd.DataFrame,
        target_length: int
    ) -> pd.DataFrame:
        """
        填充价格数据到目标长度

        Args:
            price_data: 原始数据
            target_length: 目标长度

        Returns:
            填充后的数据
        """
        if len(price_data) >= target_length:
            return price_data

        # 使用前向填充
        padded = price_data.copy()

        # 如果数据太少，复制最后一行
        while len(padded) < target_length:
            last_row = padded.iloc[-1:].copy()
            padded = pd.concat([padded, last_row], ignore_index=True)

        return padded.tail(target_length)


# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    test_prices = pd.DataFrame({
        'close': [10, 11, 12, 11, 10, 11, 12, 13, 12, 11,
                  10, 11, 12, 13, 14, 13, 12, 11, 10, 11]
    })

    indicators = TechnicalIndicators()

    # 测试计算特征
    features = indicators.calculate_price_features(test_prices)
    print("基础特征:", features)

    # 测试扩展特征
    extended = indicators.calculate_extended_features(test_prices)
    print("扩展特征:", extended)