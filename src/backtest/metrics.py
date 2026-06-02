"""
评估指标模块
计算各种回测和模型评估指标
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)


class MetricsCalculator:
    """
    评估指标计算器
    """

    @staticmethod
    def compute_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str] = ['涨', '跌', '平']
    ) -> Dict[str, Any]:
        """
        计算分类指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            class_names: 类别名称

        Returns:
            指标字典
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, average='macro'),
            'weighted_f1': f1_score(y_true, y_pred, average='weighted'),
            'macro_precision': precision_score(y_true, y_pred, average='macro'),
            'macro_recall': recall_score(y_true, y_pred, average='macro'),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(
                y_true, y_pred, target_names=class_names, output_dict=True
            )
        }

        # 计算各类别指标
        for i, name in enumerate(class_names):
            metrics[f'{name}_precision'] = precision_score(y_true, y_pred, labels=[i], average='micro')
            metrics[f'{name}_recall'] = recall_score(y_true, y_pred, labels=[i], average='micro')
            metrics[f'{name}_f1'] = f1_score(y_true, y_pred, labels=[i], average='micro')

        # 计算自定义成本指标（方向误判成本更高）
        cm = metrics['confusion_matrix']
        custom_cost = 0
        for i in range(3):
            for j in range(3):
                if i != j:
                    # UP↔DOWN误判成本为3，其他为1
                    if (i == 0 and j == 1) or (i == 1 and j == 0):
                        custom_cost += cm[i, j] * 3
                    else:
                        custom_cost += cm[i, j] * 1
        metrics['custom_cost'] = custom_cost

        # 方向预测准确率（只考虑涨跌）
        direction_true = y_true[y_true != 2]
        direction_pred = y_pred[y_true != 2]
        if len(direction_true) > 0:
            metrics['direction_accuracy'] = accuracy_score(direction_true, direction_pred)
        else:
            metrics['direction_accuracy'] = 0

        return metrics

    @staticmethod
    def compute_backtest_metrics(
        daily_returns: List[float],
        initial_capital: float = 100000
    ) -> Dict[str, Any]:
        """
        计算回测指标

        Args:
            daily_returns: 每日收益率列表
            initial_capital: 初始资金

        Returns:
            回测指标字典
        """
        if not daily_returns:
            return {}

        returns = np.array(daily_returns)

        # 累计收益
        cumulative_return = np.sum(returns)

        # 年化收益（假设每年约250个交易日）
        annual_return = cumulative_return * 250 / len(returns) if len(returns) > 0 else 0

        # 夏普比率（假设无风险利率为3%）
        risk_free_rate = 0.03 / 250  # 日化无风险利率
        excess_returns = returns - risk_free_rate
        if np.std(returns) > 0:
            sharpe_ratio = np.mean(excess_returns) / np.std(returns) * np.sqrt(250)
        else:
            sharpe_ratio = 0

        # 最大回撤
        cumulative = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = cumulative - running_max
        max_drawdown = np.min(drawdowns) if len(drawdowns) > 0 else 0

        # 波动率
        volatility = np.std(returns) * np.sqrt(250)

        # 胜率
        win_rate = len(returns[returns > 0]) / len(returns) if len(returns) > 0 else 0

        metrics = {
            'cumulative_return': cumulative_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'volatility': volatility,
            'win_rate': win_rate,
            'total_days': len(returns),
            'avg_daily_return': np.mean(returns),
            'std_daily_return': np.std(returns)
        }

        return metrics

    @staticmethod
    def compare_models(
        results: Dict[str, Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        对比不同模型的结果

        Args:
            results: 各模型的评估结果字典

        Returns:
            对比表格
        """
        comparison_data = []

        for model_name, metrics in results.items():
            row = {
                'model': model_name,
                'accuracy': metrics.get('accuracy', 0),
                'macro_f1': metrics.get('macro_f1', 0),
                'direction_accuracy': metrics.get('direction_accuracy', 0),
                'custom_cost': metrics.get('custom_cost', 0),
                'up_f1': metrics.get('涨_f1', metrics.get('up_f1', 0)),
                'down_f1': metrics.get('跌_f1', metrics.get('down_f1', 0))
            }
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)
        return df

    @staticmethod
    def print_summary(
        metrics: Dict[str, Any]
    ) -> str:
        """
        打印指标摘要

        Args:
            metrics: 指标字典

        Returns:
            摘要字符串
        """
        summary = f"""
        ========== 评估指标摘要 ==========

        准确率 (Accuracy): {metrics.get('accuracy', 0):.4f}
        Macro F1: {metrics.get('macro_f1', 0):.4f}
        方向准确率: {metrics.get('direction_accuracy', 0):.4f}
        自定义成本: {metrics.get('custom_cost', 0)}

        各类别指标:
          涨 - Precision: {metrics.get('涨_precision', 0):.4f}, Recall: {metrics.get('涨_recall', 0):.4f}, F1: {metrics.get('涨_f1', 0):.4f}
          跌 - Precision: {metrics.get('跌_precision', 0):.4f}, Recall: {metrics.get('跌_recall', 0):.4f}, F1: {metrics.get('跌_f1', 0):.4f}
          平 - Precision: {metrics.get('平_precision', 0):.4f}, Recall: {metrics.get('平_recall', 0):.4f}, F1: {metrics.get('平_f1', 0):.4f}

        混淆矩阵:
        {metrics.get('confusion_matrix', np.zeros((3,3)))}

        ================================
        """
        return summary


# 测试代码
if __name__ == "__main__":
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 1, 1, 0])

    metrics = MetricsCalculator.compute_classification_metrics(y_true, y_pred)
    print(MetricsCalculator.print_summary(metrics))