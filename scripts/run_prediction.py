"""
预测演示脚本
展示如何使用模型进行预测
"""

import sys
from pathlib import Path
import numpy as np
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.price_data import PriceDataFetcher
from src.data.fundamental import FundamentalDataFetcher
from src.data.earnings_calendar import EarningsCalendar
from src.features.feature_builder import FeatureBuilder
from src.utils.logger import setup_logger


def main():
    """运行预测演示"""
    logger = setup_logger("prediction", log_file="logs/prediction.log")

    logger.info("=" * 50)
    logger.info("预测演示")
    logger.info("=" * 50)

    # 示例股票
    test_stock = "600519"  # 贵州茅台

    logger.info(f"演示股票: {test_stock}")

    # 获取数据
    price_fetcher = PriceDataFetcher()
    fundamental_fetcher = FundamentalDataFetcher()
    calendar = EarningsCalendar()

    # 获取最近价格
    logger.info("获取价格数据...")
    price_df = price_fetcher.get_stock_history(
        test_stock,
        start_date="20240101",
        end_date=datetime.now().strftime("%Y%m%d")
    )

    if price_df.empty:
        logger.warning("无法获取价格数据")
        return

    logger.info(f"获取到 {len(price_df)} 条价格数据")

    # 获取基本面数据
    logger.info("获取基本面数据...")
    fundamental_df = fundamental_fetcher.get_financial_indicator(test_stock)
    logger.info(f"获取到 {len(fundamental_df)} 条财务数据")

    # 获取财报日历
    logger.info("获取财报日历...")
    earnings_dates = calendar.get_stock_earnings_dates(test_stock)
    logger.info(f"获取到 {len(earnings_dates)} 个财报日期")

    if earnings_dates:
        logger.info("最近的财报日期:")
        for ed in earnings_dates[-3:]:
            logger.info(f"  {ed['date']}: {ed['type']}")

    # 构建特征（演示）
    logger.info("-" * 50)
    logger.info("特征构建演示:")

    builder = FeatureBuilder()

    # 模拟构建样本
    sample = {
        'window_prices': price_df.tail(30),
        'fundamental': fundamental_df,
        'target': 2  # 未知
    }

    features, _ = builder.build_sample_features(sample)
    logger.info(f"特征矩阵形状: {features.shape}")
    logger.info(f"特征维度说明: 技术指标(3) + 基本面(15) + 情绪(3) = 21")

    # 预测结果（需要训练好的模型）
    logger.info("-" * 50)
    logger.info("注意: 预测需要训练好的模型")
    logger.info("请先运行: python scripts/run_training.py")
    logger.info("然后在 src/models/ 中实现模型预测代码")

    logger.info("=" * 50)
    logger.info("预测演示完成")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()