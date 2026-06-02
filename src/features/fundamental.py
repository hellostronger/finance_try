"""
基本面特征处理模块
处理和标准化基本面财务指标
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import joblib


class FundamentalFeatures:
    """
    基本面特征处理器
    """

    # 定义15个基本面特征
    FEATURE_NAMES = [
        'roe',               # 净资产收益率
        'roa',               # 总资产收益率
        'net_profit_margin', # 净利率
        'gross_profit_margin', # 毛利率
        'revenue_growth',    # 营收增长率
        'profit_growth',     # 净利润增长率
        'pe_ratio',          # 市盈率
        'pb_ratio',          # 市净率
        'ps_ratio',          # 市销率
        'current_ratio',     # 流动比率
        'quick_ratio',       # 速动比率
        'debt_ratio',        # 资产负债率
        'cash_flow_ratio',   # 经营现金流/净利润
        'eps',               # 每股收益
        'bps'                # 每股净资产
    ]

    def __init__(self, cache_path: str = "data/cache"):
        self.cache_path = Path(cache_path)
        self.cache_path.mkdir(parents=True, exist_ok=True)

        # 特征统计值（用于标准化）
        self.feature_stats = None

    def extract_ratios_from_data(
        self,
        financial_data: pd.DataFrame
    ) -> Dict[str, float]:
        """
        从财务数据中提取比率

        Args:
            financial_data: akshare返回的财务数据

        Returns:
            财务比率字典
        """
        ratios = {}

        if financial_data.empty:
            return self._get_default_ratios()

        # 获取最近一期的数据
        latest = financial_data.iloc[-1] if len(financial_data) > 0 else {}

        # 尝试匹配不同的列名格式
        column_mappings = {
            'roe': ['净资产收益率', 'ROE', 'roe'],
            'roa': ['总资产报酬率', 'ROA', 'roa', '总资产收益率'],
            'net_profit_margin': ['销售净利率', '净利率', '净利润率'],
            'gross_profit_margin': ['销售毛利率', '毛利率'],
            'revenue_growth': ['营业收入增长率', '营收增长率', '营收同比'],
            'profit_growth': ['净利润增长率', '净利润同比', '利润增长率'],
            'current_ratio': ['流动比率'],
            'quick_ratio': ['速动比率'],
            'debt_ratio': ['资产负债率', '负债率'],
            'eps': ['每股收益', 'EPS', '基本每股收益'],
            'bps': ['每股净资产', 'BPS', '净资产每股']
        }

        for feature_name, possible_cols in column_mappings.items():
            for col in possible_cols:
                if col in latest:
                    try:
                        value = float(latest[col])
                        if not np.isnan(value) and not np.isinf(value):
                            ratios[feature_name] = value
                        break
                    except:
                        continue

        # 填充缺失值
        for name in self.FEATURE_NAMES:
            if name not in ratios:
                ratios[name] = 0.0

        return ratios

    def calculate_pe_pb(
        self,
        stock_price: float,
        eps: float,
        bps: float
    ) -> Tuple[float, float]:
        """
        计算PE和PB

        Args:
            stock_price: 当前股价
            eps: 每股收益
            bps: 每股净资产

        Returns:
            (PE, PB)
        """
        pe = stock_price / eps if eps > 0 else 0
        pb = stock_price / bps if bps > 0 else 0

        return pe, pb

    def _get_default_ratios(self) -> Dict[str, float]:
        """
        获取默认的比率值

        Returns:
            默认比率字典
        """
        return {name: 0.0 for name in self.FEATURE_NAMES}

    def normalize_features(
        self,
        features: Dict[str, float],
        method: str = 'zscore'
    ) -> Dict[str, float]:
        """
        标准化特征

        Args:
            features: 原始特征
            method: 标准化方法 ('zscore', 'minmax', 'none')

        Returns:
            标准化后的特征
        """
        if method == 'none':
            return features

        # 如果没有统计信息，使用默认值
        if self.feature_stats is None:
            return features

        normalized = {}
        for name, value in features.items():
            if name in self.feature_stats:
                stats = self.feature_stats[name]
                if method == 'zscore':
                    mean = stats['mean']
                    std = stats['std']
                    if std > 0:
                        normalized[name] = (value - mean) / std
                    else:
                        normalized[name] = 0
                elif method == 'minmax':
                    min_val = stats['min']
                    max_val = stats['max']
                    if max_val > min_val:
                        normalized[name] = (value - min_val) / (max_val - min_val)
                    else:
                        normalized[name] = 0.5
            else:
                normalized[name] = value

        return normalized

    def compute_feature_stats(
        self,
        all_features: List[Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """
        计算特征的统计信息

        Args:
            all_features: 所有样本的特征列表

        Returns:
            统计信息字典
        """
        stats = {}

        for name in self.FEATURE_NAMES:
            values = [f.get(name, 0) for f in all_features]
            values = [v for v in values if not np.isnan(v) and not np.isinf(v)]

            if len(values) > 0:
                stats[name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
            else:
                stats[name] = {'mean': 0, 'std': 1, 'min': 0, 'max': 1}

        self.feature_stats = stats
        return stats

    def build_feature_vector(
        self,
        financial_data: pd.DataFrame,
        stock_price: float = 0,
        normalize: bool = True
    ) -> np.ndarray:
        """
        构建15维基本面特征向量

        Args:
            financial_data: 财务数据
            stock_price: 当前股价（用于计算PE/PB）
            normalize: 是否标准化

        Returns:
            15维特征向量
        """
        ratios = self.extract_ratios_from_data(financial_data)

        # 计算PE/PB（如果有股价）
        if stock_price > 0:
            eps = ratios.get('eps', 0)
            bps = ratios.get('bps', 0)
            pe, pb = self.calculate_pe_pb(stock_price, eps, bps)
            ratios['pe_ratio'] = pe
            ratios['pb_ratio'] = pb

        # 标准化
        if normalize and self.feature_stats:
            ratios = self.normalize_features(ratios)

        # 构建向量
        vector = np.array([ratios.get(name, 0) for name in self.FEATURE_NAMES])

        # 处理异常值
        vector = np.clip(vector, -10, 10)

        return vector

    def save_feature_stats(self, filename: str = "feature_stats.joblib") -> bool:
        """保存特征统计信息"""
        if self.feature_stats is None:
            return False

        try:
            joblib.dump(self.feature_stats, self.cache_path / filename)
            return True
        except:
            return False

    def load_feature_stats(self, filename: str = "feature_stats.joblib") -> bool:
        """加载特征统计信息"""
        try:
            self.feature_stats = joblib.load(self.cache_path / filename)
            return True
        except:
            return False


# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    test_data = pd.DataFrame({
        '净资产收益率': [15.5],
        '销售净利率': [12.3],
        '每股收益': [2.5],
        '每股净资产': [15.0]
    })

    features = FundamentalFeatures()

    ratios = features.extract_ratios_from_data(test_data)
    print("提取的比率:", ratios)

    vector = features.build_feature_vector(test_data, stock_price=50)
    print("特征向量:", vector)