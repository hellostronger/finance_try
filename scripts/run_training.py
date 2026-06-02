"""
模型训练脚本
训练LSTM、Transformer和基线模型
"""

import sys
from pathlib import Path
import numpy as np

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.features.feature_builder import FeatureBuilder
from src.utils.logger import setup_logger
from src.utils.config import load_config


def main():
    """运行模型训练"""
    logger = setup_logger("training", log_file="logs/training.log")

    logger.info("=" * 50)
    logger.info("开始模型训练")
    logger.info("=" * 50)

    # 加载样本
    pipeline_path = project_root / "data" / "processed"
    samples_file = pipeline_path / "samples.joblib"

    if not samples_file.exists():
        logger.error("样本文件不存在，请先运行数据收集脚本")
        logger.info("运行: python scripts/run_data_collection.py")
        return

    import joblib
    samples = joblib.load(samples_file)
    logger.info(f"加载样本: {len(samples)}")

    # 构建特征
    builder = FeatureBuilder()
    X, y = builder.build_all_samples(samples, show_progress=True)

    if X.shape[0] == 0:
        logger.error("没有有效的训练样本")
        return

    logger.info(f"特征形状: {X.shape}")
    logger.info(f"目标形状: {y.shape}")

    # 处理缺失值
    X = builder.handle_missing_values(X, method='forward_fill')

    # 标准化
    X, stats = builder.normalize_features(X, method='zscore')

    # 准备训练/验证数据
    X_train, X_val, y_train, y_val = builder.prepare_for_training(X, y, validation_split=0.2)

    # 保存特征
    builder.save_features(X_train, y_train, "features_train.joblib")
    builder.save_features(X_val, y_val, "features_val.joblib")

    logger.info("-" * 50)
    logger.info("特征准备完成，等待模型训练...")
    logger.info("提示: 模型训练代码将在后续实现")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()