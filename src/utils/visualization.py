"""
可视化工具模块
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def plot_price_with_earnings(
    price_data: pd.DataFrame,
    earnings_dates: List[str],
    title: str = "股价与财报公告日",
    save_path: Optional[str] = None
) -> None:
    """
    绘制股价走势并标注财报公告日

    Args:
        price_data: 价格数据，需包含 date 和 close 列
        earnings_dates: 财报公告日期列表
        title: 图标题
        save_path: 保存路径（可选）
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    # 绘制价格走势
    ax.plot(price_data['date'], price_data['close'], 'b-', linewidth=1.5, label='收盘价')

    # 标注财报公告日
    for date in earnings_dates:
        if date in price_data['date'].values:
            idx = price_data[price_data['date'] == date].index[0]
            price = price_data.loc[idx, 'close']
            ax.axvline(x=date, color='r', linestyle='--', alpha=0.7)
            ax.scatter([date], [price], color='r', s=100, zorder=5)

    ax.set_xlabel('日期')
    ax.set_ylabel('价格')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表保存至: {save_path}")

    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str] = ['涨', '跌', '平'],
    title: str = '混淆矩阵',
    save_path: Optional[str] = None
) -> None:
    """
    绘制混淆矩阵

    Args:
        cm: 混淆矩阵数组
        classes: 类别名称
        title: 图标题
        save_path: 保存路径（可选）
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax)

    ax.set_xlabel('预测类别')
    ax.set_ylabel('实际类别')
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_training_history(
    history: Dict[str, List[float]],
    title: str = "训练历史",
    save_path: Optional[str] = None
) -> None:
    """
    绘制训练历史曲线

    Args:
        history: 包含 loss 和 accuracy 的字典
        title: 图标题
        save_path: 保存路径（可选）
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    axes[0].plot(history['train_loss'], label='训练损失')
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='验证损失')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('损失曲线')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 准确率曲线
    axes[1].plot(history['train_acc'], label='训练准确率')
    if 'val_acc' in history:
        axes[1].plot(history['val_acc'], label='验证准确率')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('准确率曲线')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_backtest_results(
    backtest_data: pd.DataFrame,
    title: str = "回测结果",
    save_path: Optional[str] = None
) -> None:
    """
    绘制回测结果

    Args:
        backtest_data: 回测数据，包含日期和累计收益
        title: 图标题
        save_path: 保存路径（可选）
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # 累计收益曲线
    axes[0].plot(backtest_data['date'], backtest_data['cumulative_return'],
                 'b-', linewidth=1.5)
    axes[0].fill_between(backtest_data['date'],
                         backtest_data['cumulative_return'],
                         where=backtest_data['cumulative_return'] > 0,
                         color='green', alpha=0.3)
    axes[0].fill_between(backtest_data['date'],
                         backtest_data['cumulative_return'],
                         where=backtest_data['cumulative_return'] < 0,
                         color='red', alpha=0.3)
    axes[0].set_xlabel('日期')
    axes[0].set_ylabel('累计收益')
    axes[0].set_title('累计收益曲线')
    axes[0].grid(True, alpha=0.3)

    # 基准对比（如果有）
    if 'benchmark_return' in backtest_data.columns:
        axes[0].plot(backtest_data['date'], backtest_data['benchmark_return'],
                     'r--', linewidth=1.5, label='基准')
        axes[0].legend()

    # 每日收益分布
    axes[1].hist(backtest_data['daily_return'], bins=50, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--')
    axes[1].set_xlabel('每日收益')
    axes[1].set_ylabel('频数')
    axes[1].set_title('每日收益分布')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_feature_importance(
    importance: Dict[str, float],
    title: str = "特征重要性",
    save_path: Optional[str] = None
) -> None:
    """
    绘制特征重要性图

    Args:
        importance: 特征名称和重要性值的字典
        title: 图标题
        save_path: 保存路径（可选）
    """
    # 排序
    sorted_importance = dict(sorted(importance.items(),
                                    key=lambda x: x[1], reverse=True))

    fig, ax = plt.subplots(figsize=(10, 6))

    features = list(sorted_importance.keys())
    values = list(sorted_importance.values())

    bars = ax.barh(features, values, color='steelblue')

    ax.set_xlabel('重要性')
    ax.set_ylabel('特征')
    ax.set_title(title)
    ax.grid(True, axis='x', alpha=0.3)

    # 添加数值标签
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_results(
    data: Any,
    plot_type: str = "price",
    **kwargs
) -> None:
    """
    通用绘图函数

    Args:
        data: 绘图数据
        plot_type: 图表类型 (price, confusion, training, backtest, importance)
        **kwargs: 其他参数
    """
    if plot_type == "price":
        plot_price_with_earnings(data, **kwargs)
    elif plot_type == "confusion":
        plot_confusion_matrix(data, **kwargs)
    elif plot_type == "training":
        plot_training_history(data, **kwargs)
    elif plot_type == "backtest":
        plot_backtest_results(data, **kwargs)
    elif plot_type == "importance":
        plot_feature_importance(data, **kwargs)
    else:
        print(f"未知的图表类型: {plot_type}")