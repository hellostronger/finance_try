"""
回测引擎模块
执行历史数据回测
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import joblib

from .strategy import Strategy, get_strategy
from ..utils.logger import get_logger
from ..utils.config import load_config


class BacktestEngine:
    """
    回测引擎
    """

    def __init__(self, config_path: Optional[str] = None):
        self.logger = get_logger()
        self.config = load_config(config_path)

        # 回测配置
        backtest_config = self.config.get('backtest', {})
        self.commission_rate = backtest_config.get('commission_rate', 0.0003)
        self.slippage_rate = backtest_config.get('slippage_rate', 0.001)
        self.limit_up_threshold = backtest_config.get('limit_up_threshold', 0.10)
        self.limit_down_threshold = backtest_config.get('limit_down_threshold', 0.10)
        self.initial_capital = backtest_config.get('initial_capital', 100000)

    def run_backtest(
        self,
        samples: List[Dict[str, Any]],
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        strategy_name: str = 'simple',
        confidence_threshold: float = 0.6
    ) -> Dict[str, Any]:
        """
        执行回测

        Args:
            samples: 样本列表（包含价格等信息）
            predictions: 模型预测
            probabilities: 预测概率
            strategy_name: 策略名称
            confidence_threshold: 置信度阈值

        Returns:
            回测结果
        """
        self.logger.info(f"开始回测，策略: {strategy_name}")

        # 获取策略
        strategy = get_strategy(strategy_name)

        # 生成交易信号
        signals = strategy.generate_signals(predictions, probabilities, confidence_threshold)

        # 执行交易
        capital = self.initial_capital
        position = 0  # 持仓数量
        trades = []
        daily_returns = []

        for i, (sample, signal) in enumerate(zip(samples, signals)):
            stock_code = sample['stock_code']
            ea_price = sample['ea_price']
            pre_price = sample['pre_price']
            pct_change = sample['pct_change']
            announce_date = sample['announce_date']

            # 检查涨跌停限制
            if abs(pct_change) >= self.limit_up_threshold:
                # 涨跌停，无法交易
                daily_returns.append(0)
                continue

            # 执行交易
            if signal > 0 and position == 0:  # 买入
                # 计算可买入数量（假设每次投入10%资金）
                buy_amount = capital * 0.1
                # 添加滑点
                actual_price = ea_price * (1 + self.slippage_rate)
                # 添加佣金
                commission = buy_amount * self.commission_rate

                shares = int(buy_amount / actual_price)
                position = shares
                capital -= (shares * actual_price + commission)

                trades.append({
                    'date': announce_date,
                    'stock': stock_code,
                    'action': 'buy',
                    'price': actual_price,
                    'shares': shares,
                    'commission': commission
                })

            elif signal < 0 and position > 0:  # 卖出
                # 添加滑点
                actual_price = ea_price * (1 - self.slippage_rate)
                # 添加佣金
                commission = position * actual_price * self.commission_rate

                capital += position * actual_price - commission
                position = 0

                trades.append({
                    'date': announce_date,
                    'stock': stock_code,
                    'action': 'sell',
                    'price': actual_price,
                    'shares': position,
                    'commission': commission
                })

            # 计算日收益
            if position > 0:
                daily_return = pct_change * (position * pre_price) / self.initial_capital
            else:
                daily_return = 0

            daily_returns.append(daily_return)

        # 计算总收益
        final_capital = capital + position * samples[-1]['ea_price']
        total_return = (final_capital - self.initial_capital) / self.initial_capital

        results = {
            'initial_capital': self.initial_capital,
            'final_capital': final_capital,
            'total_return': total_return,
            'total_trades': len(trades),
            'daily_returns': daily_returns,
            'trades': trades
        }

        self.logger.info(f"回测完成: 总收益={total_return:.2%}, 交易次数={len(trades)}")

        return results

    def run_backtest_with_hold(
        self,
        samples: List[Dict[str, Any]],
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
        strategy_name: str = 'simple',
        confidence_threshold: float = 0.6,
        hold_days: int = 1
    ) -> Dict[str, Any]:
        """
        执行回测（持有一段时间后卖出）

        Args:
            samples: 样本列表
            predictions: 模型预测
            probabilities: 预测概率
            strategy_name: 策略名称
            confidence_threshold: 着信度阈值
            hold_days: 持有天数

        Returns:
            回测结果
        """
        # 使用简化版本，直接根据预测评估收益
        total_profit = 0
        total_trades = 0
        correct_predictions = 0

        for i, (sample, pred) in enumerate(zip(samples, predictions)):
            pct_change = sample['pct_change']
            target = sample['target']

            # 只考虑涨跌预测
            if pred == 0:  # 预测涨
                # 模拟买入后的收益
                if target == 0:  # 实际涨
                    correct_predictions += 1
                    profit = pct_change * self.initial_capital * 0.1
                    total_profit += profit
                elif target == 1:  # 实际跌（方向误判）
                    profit = pct_change * self.initial_capital * 0.1
                    total_profit += profit  # 亏损
                total_trades += 1

            elif pred == 1:  # 预测跌
                # 不买入或卖出，不产生收益（简化处理）
                pass

        accuracy = correct_predictions / total_trades if total_trades > 0 else 0
        total_return = total_profit / self.initial_capital

        return {
            'total_return': total_return,
            'total_trades': total_trades,
            'correct_predictions': correct_predictions,
            'direction_accuracy': accuracy
        }


# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    samples = [
        {'stock_code': '600519', 'ea_price': 1600, 'pre_price': 1580,
         'pct_change': 0.01, 'target': 0, 'announce_date': datetime.now()},
        {'stock_code': '600519', 'ea_price': 1550, 'pre_price': 1600,
         'pct_change': -0.03, 'target': 1, 'announce_date': datetime.now()},
    ]
    predictions = np.array([0, 1])

    engine = BacktestEngine()
    results = engine.run_backtest(samples, predictions)
    print("回测结果:", results)