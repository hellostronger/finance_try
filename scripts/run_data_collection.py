"""
数据收集脚本
运行完整的数据收集管道
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_pipeline import DataPipeline
from src.utils.logger import setup_logger


def main():
    """运行数据收集"""
    logger = setup_logger("data_collection", log_file="logs/data_collection.log")

    logger.info("=" * 50)
    logger.info("开始数据收集")
    logger.info("=" * 50)

    # 初始化数据管道
    pipeline = DataPipeline()

    # 运行完整管道
    data_dict, samples = pipeline.run_full_pipeline(save_results=True)

    # 输出统计信息
    logger.info("-" * 50)
    logger.info("数据收集完成统计:")
    logger.info(f"股票数量: {len(data_dict)}")
    logger.info(f"样本数量: {len(samples)}")

    if samples:
        # 统计目标分布
        targets = [s['target'] for s in samples]
        from collections import Counter
        target_counts = Counter(targets)
        logger.info(f"涨(0): {target_counts.get(0, 0)}")
        logger.info(f"跌(1): {target_counts.get(1, 0)}")
        logger.info(f"平(2): {target_counts.get(2, 0)}")

    logger.info("=" * 50)
    logger.info("数据收集完成")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()