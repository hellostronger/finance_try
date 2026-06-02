"""
配置加载工具模块
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from .logger import get_logger


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    加载配置文件

    Args:
        config_path: 配置文件路径，默认为 config/config.yaml

    Returns:
        配置字典
    """
    logger = get_logger()

    if config_path is None:
        # 默认配置文件路径
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "config.yaml"

    config_path = Path(config_path)

    if not config_path.exists():
        logger.warning(f"配置文件不存在: {config_path}")
        return get_default_config()

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"配置文件加载成功: {config_path}")
        return config
    except Exception as e:
        logger.error(f"配置文件加载失败: {e}")
        return get_default_config()


def get_default_config() -> Dict[str, Any]:
    """
    获取默认配置

    Returns:
        默认配置字典
    """
    return {
        "data": {
            "start_date": "2018-01-01",
            "end_date": "2024-12-31",
            "lookback_days": 30,
            "price_threshold": 0.03,
        },
        "features": {
            "fundamental": {"enabled": True},
            "technical": {"enabled": True},
            "sentiment": {"enabled": True, "use_llm": True},
        },
        "llm": {
            "api_url": "",
            "api_key": "",
            "model": "",
            "temperature": 0.1,
        },
        "model": {
            "lstm": {
                "hidden_dim": 64,
                "num_layers": 2,
                "dropout": 0.5,
            },
            "transformer": {
                "num_encoder_layers": 2,
                "num_attention_heads": 4,
                "feedforward_dim": 256,
            },
            "training": {
                "batch_size": 8,
                "learning_rate": 5e-5,
                "epochs": 15,
            },
        },
        "backtest": {
            "commission_rate": 0.0003,
            "slippage_rate": 0.001,
            "initial_capital": 100000,
        },
        "misc": {
            "random_seed": 42,
        }
    }


def save_config(config: Dict[str, Any], config_path: str) -> bool:
    """
    保存配置到文件

    Args:
        config: 配置字典
        config_path: 保存路径

    Returns:
        是否成功
    """
    logger = get_logger()

    try:
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

        logger.info(f"配置保存成功: {config_path}")
        return True
    except Exception as e:
        logger.error(f"配置保存失败: {e}")
        return False


def update_llm_config(api_url: str, api_key: str, model: str) -> Dict[str, Any]:
    """
    更新LLM配置

    Args:
        api_url: API地址
        api_key: API密钥
        model: 模型名称

    Returns:
        更新后的配置
    """
    config = load_config()
    config["llm"]["api_url"] = api_url
    config["llm"]["api_key"] = api_key
    config["llm"]["model"] = model

    project_root = Path(__file__).parent.parent.parent
    save_config(config, project_root / "config" / "config.yaml")

    return config