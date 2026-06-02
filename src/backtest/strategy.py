"""
回测策略模块
定义不同的交易策略
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod


class Strategy(ABC):
    """
    交易策略基类
    """

    @abstractmethod
    def generate_signals(
        self,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        confidence_threshold: float = 0.6
    ) -> np.ndarray:
        """
        根据模型预测生成交易信号

        Args:
            predictions: 预测类别数组 (0=涨, 1=跌, 2=平)
            probabilities: 预测概率数组 (可选)
            confidence_threshold: 置信度阈值

        Returns:
            交易信号数组 (1=买入, -1=卖出, 0=持有)
        """
        pass


class SimpleStrategy(Strategy):
    """
    简单策略：直接根据预测方向交易
    """

    def generate_signals(
        self,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        confidence_threshold: float = 0.6
    ) -> np.ndarray:
        """
        简单策略：预测涨则买入，预测跌则卖出，预测平则持有

        Args:
            predictions: 预测类别数组
            probabilities: 预测概率数组
            confidence_threshold: 置信度阈值（不使用）

        Returns:
            交易信号数组
        """
        signals = np.zeros(len(predictions))

        for i, pred in enumerate(predictions):
            if pred == 0:  # 涨 -> 买入
                signals[i] = 1
            elif pred == 1:  # 跌 -> 卖出
                signals[i] = -1
            else:  # 平 -> 持有
                signals[i] = 0

        return signals


class ConfidenceStrategy(Strategy):
    """
    置信度策略：只有在置信度足够高时才交易
    """

    def generate_signals(
        self,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        confidence_threshold: float = 0.6
    ) -> np.ndarray:
        """
        置信度策略：只有当预测概率超过阈值时才交易

        Args:
            predictions: 预测类别数组
            probabilities: 预测概率数组 (必须提供)
            confidence_threshold: 置信度阈值

        Returns:
            交易信号数组
        """
        signals = np.zeros(len(predictions))

        if probabilities is None:
            raise ValueError("置信度策略需要概率数组")

        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            max_prob = max(prob)

            if max_prob >= confidence_threshold:
                if pred == 0:  # 涨 -> 买入
                    signals[i] = 1
                elif pred == 1:  # 跌 -> 卖出
                    signals[i] = -1
                else:  # 平 -> 持有
                    signals[i] = 0
            else:
                # 置信度不够 -> 持有
                signals[i] = 0

        return signals


class ConservativeStrategy(Strategy):
    """
    保守策略：只在预测涨且概率高时买入，其他情况持有
    """

    def generate_signals(
        self,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        confidence_threshold: float = 0.7
    ) -> np.ndarray:
        """
        保守策略：类似于LSTM的保守预测风格

        Args:
            predictions: 预测类别数组
            probabilities: 预测概率数组
            confidence_threshold: 置信度阈值（更高）

        Returns:
            交易信号数组
        """
        signals = np.zeros(len(predictions))

        for i, pred in enumerate(predictions):
            if pred == 0:  # 涨 -> 买入
                if probabilities is not None:
                    if probabilities[i][0] >= confidence_threshold:
                        signals[i] = 1
                    else:
                        signals[i] = 0
                else:
                    signals[i] = 1
            elif pred == 1:  # 跌 -> 卖出（更保守）
                if probabilities is not None:
                    if probabilities[i][1] >= confidence_threshold + 0.1:  # 更高阈值
                        signals[i] = -1
                    else:
                        signals[i] = 0
                else:
                    signals[i] = 0  # 保守：不卖出
            else:
                signals[i] = 0

        return signals


class AggressiveStrategy(Strategy):
    """
    积极策略：类似Transformer的敏感预测风格
    """

    def generate_signals(
        self,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        confidence_threshold: float = 0.5
    ) -> np.ndarray:
        """
        积极策略：更容易产生交易信号

        Args:
            predictions: 预测类别数组
            probabilities: 预测概率数组
            confidence_threshold: 置信度阈值（更低）

        Returns:
            交易信号数组
        """
        signals = np.zeros(len(predictions))

        for i, pred in enumerate(predictions):
            if pred == 0:  # 涨 -> 买入
                signals[i] = 1
            elif pred == 1:  # 跌 -> 卖出
                signals[i] = -1
            else:  # 平 -> 如果概率足够，按最大概率方向
                if probabilities is not None:
                    max_idx = np.argmax(probabilities[i])
                    if max_idx != 2 and probabilities[i][max_idx] >= confidence_threshold:
                        if max_idx == 0:
                            signals[i] = 0.5  # 小仓位买入
                        elif max_idx == 1:
                            signals[i] = -0.5  # 小仓位卖出
                    else:
                        signals[i] = 0
                else:
                    signals[i] = 0

        return signals


# 策略工厂
def get_strategy(strategy_name: str) -> Strategy:
    """
    根据名称获取策略

    Args:
        strategy_name: 策略名称

    Returns:
        策略实例
    """
    strategies = {
        'simple': SimpleStrategy(),
        'confidence': ConfidenceStrategy(),
        'conservative': ConservativeStrategy(),
        'aggressive': AggressiveStrategy()
    }

    if strategy_name not in strategies:
        raise ValueError(f"未知策略: {strategy_name}")

    return strategies[strategy_name]