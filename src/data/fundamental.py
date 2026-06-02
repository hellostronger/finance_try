"""
基本面数据获取模块 - 使用baostock
获取财务指标、成长能力、盈利能力等数据
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
import joblib
from tqdm import tqdm

try:
    import baostock as bs
except ImportError:
    raise ImportError("请安装baostock: pip install baostock")

from ..utils.logger import get_logger


class FundamentalDataFetcher:
    """
    A股基本面数据获取器 - 使用baostock
    """

    def __init__(self, cache_path: str = "data/cache"):
        self.logger = get_logger()
        self.cache_path = Path(cache_path)
        self.cache_path.mkdir(parents=True, exist_ok=True)
        self._logged_in = False

    def _login(self) -> bool:
        """登录baostock"""
        if self._logged_in:
            return True

        try:
            lg = bs.login()
            if lg.error_code != '0':
                self.logger.error(f"baostock登录失败: {lg.error_msg}")
                return False
            self._logged_in = True
            return True
        except Exception as e:
            self.logger.error(f"baostock登录异常: {e}")
            return False

    def _logout(self) -> None:
        """登出baostock"""
        if self._logged_in:
            bs.logout()
            self._logged_in = False

    def _format_code(self, stock_code: str) -> str:
        """格式化股票代码"""
        if not stock_code.startswith(('sh.', 'sz.')):
            if stock_code.startswith('6'):
                return f"sh.{stock_code}"
            else:
                return f"sz.{stock_code}"
        return stock_code

    def get_profit_data(
        self,
        stock_code: str,
        year: str = "2024",
        quarter: int = 4,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        获取盈利能力数据

        Args:
            stock_code: 股票代码
            year: 年份
            quarter: 季度 (1-4)
            use_cache: 是否使用缓存

        Returns:
            盈利能力数据DataFrame
        """
        stock_code = self._format_code(stock_code)

        cache_file = self.cache_path / f"profit_{stock_code}_{year}_q{quarter}.joblib"
        if use_cache and cache_file.exists():
            return joblib.load(cache_file)

        if not self._login():
            return pd.DataFrame()

        try:
            rs = bs.query_profit_data(
                code=stock_code,
                year=year,
                quarter=quarter
            )

            if rs.error_code != '0':
                return pd.DataFrame()

            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())

            if not data_list:
                return pd.DataFrame()

            df = pd.DataFrame(data_list, columns=rs.fields)

            if use_cache:
                joblib.dump(df, cache_file)

            return df

        except Exception as e:
            self.logger.error(f"获取盈利数据失败: {e}")
            return pd.DataFrame()

    def get_growth_data(
        self,
        stock_code: str,
        year: str = "2024",
        quarter: int = 4,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        获取成长能力数据

        Args:
            stock_code: 股票代码
            year: 年份
            quarter: 季度
            use_cache: 是否使用缓存

        Returns:
            成长能力数据DataFrame
        """
        stock_code = self._format_code(stock_code)

        cache_file = self.cache_path / f"growth_{stock_code}_{year}_q{quarter}.joblib"
        if use_cache and cache_file.exists():
            return joblib.load(cache_file)

        if not self._login():
            return pd.DataFrame()

        try:
            rs = bs.query_growth_data(
                code=stock_code,
                year=year,
                quarter=quarter
            )

            if rs.error_code != '0':
                return pd.DataFrame()

            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())

            if not data_list:
                return pd.DataFrame()

            df = pd.DataFrame(data_list, columns=rs.fields)

            if use_cache:
                joblib.dump(df, cache_file)

            return df

        except Exception as e:
            self.logger.error(f"获取成长数据失败: {e}")
            return pd.DataFrame()

    def get_balance_data(
        self,
        stock_code: str,
        year: str = "2024",
        quarter: int = 4,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        获取资产负债数据

        Args:
            stock_code: 股票代码
            year: 年份
            quarter: 季度
            use_cache: 是否使用缓存

        Returns:
            资产负债数据DataFrame
        """
        stock_code = self._format_code(stock_code)

        cache_file = self.cache_path / f"balance_{stock_code}_{year}_q{quarter}.joblib"
        if use_cache and cache_file.exists():
            return joblib.load(cache_file)

        if not self._login():
            return pd.DataFrame()

        try:
            rs = bs.query_balance_data(
                code=stock_code,
                year=year,
                quarter=quarter
            )

            if rs.error_code != '0':
                return pd.DataFrame()

            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())

            if not data_list:
                return pd.DataFrame()

            df = pd.DataFrame(data_list, columns=rs.fields)

            if use_cache:
                joblib.dump(df, cache_file)

            return df

        except Exception as e:
            self.logger.error(f"获取资产负债数据失败: {e}")
            return pd.DataFrame()

    def get_all_financial_data(
        self,
        stock_code: str,
        start_year: int = 2018,
        end_year: int = 2024,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        获取所有年份的财务数据

        Args:
            stock_code: 股票代码
            start_year: 开始年份
            end_year: 结束年份
            use_cache: 是否使用缓存

        Returns:
            合并的财务数据DataFrame
        """
        all_data = []

        for year in range(start_year, end_year + 1):
            for quarter in [1, 2, 3, 4]:
                # 盈利能力
                profit = self.get_profit_data(stock_code, str(year), quarter, use_cache)
                if not profit.empty:
                    profit['year'] = year
                    profit['quarter'] = quarter
                    all_data.append(profit)

        if not all_data:
            return pd.DataFrame()

        result = pd.concat(all_data, ignore_index=True)
        return result

    def calculate_financial_ratios(
        self,
        financial_data: pd.DataFrame
    ) -> Dict[str, float]:
        """
        计算财务比率

        Args:
            financial_data: 财务数据DataFrame

        Returns:
            财务比率字典
        """
        ratios = {}

        if financial_data.empty:
            return ratios

        # 获取最近一期的数据
        latest = financial_data.iloc[-1] if len(financial_data) > 0 else {}

        # baostock字段映射到我们的标准字段名
        field_mapping = {
            'roe': ['roe', 'ROE'],
            'roa': ['roa', 'totalAssetProfitRatio'],
            'net_profit_margin': ['netProfitMargin', 'salesNetProfit'],
            'gross_profit_margin': ['grossProfitMargin'],
            'revenue_growth': ['YOYNetProfit', 'YOYSales'],
            'profit_growth': ['YOYNetProfit', 'YOYProfit'],
            'current_ratio': ['currentRatio', 'currentRatioToCurrent'],
            'quick_ratio': ['quickRatio'],
            'debt_ratio': ['debtAssetRate', 'assetLiabilityRate'],
            'eps': ['eps'],
            'bps': ['bps']
        }

        for our_name, possible_fields in field_mapping.items():
            for field in possible_fields:
                if field in latest:
                    try:
                        value = float(latest[field])
                        if not pd.isna(value) and not pd.isinf(value):
                            ratios[our_name] = value
                        break
                    except:
                        continue

        # 填充缺失值
        default_ratios = {
            'roe': 0.0, 'roa': 0.0, 'net_profit_margin': 0.0, 'gross_profit_margin': 0.0,
            'revenue_growth': 0.0, 'profit_growth': 0.0,
            'pe_ratio': 0.0, 'pb_ratio': 0.0, 'ps_ratio': 0.0,
            'current_ratio': 0.0, 'quick_ratio': 0.0, 'debt_ratio': 0.0,
            'cash_flow_ratio': 0.0, 'eps': 0.0, 'bps': 0.0
        }

        for name, default in default_ratios.items():
            if name not in ratios:
                ratios[name] = default

        return ratios

    def get_stocks_financial_batch(
        self,
        stock_codes: List[str],
        year: int = 2024,
        quarter: int = 4,
        use_cache: bool = True,
        show_progress: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        批量获取多只股票的财务数据

        Args:
            stock_codes: 股票代码列表
            year: 年份
            quarter: 季度
            use_cache: 是否使用缓存
            show_progress: 是否显示进度

        Returns:
            股票代码到财务数据的字典
        """
        results = {}

        iterator = tqdm(stock_codes, desc="获取财务数据") if show_progress else stock_codes

        for code in iterator:
            formatted_code = self._format_code(code)
            df = self.get_all_financial_data(formatted_code, year-5, year, use_cache)
            if not df.empty:
                results[code] = df

        self.logger.info(f"成功获取 {len(results)}/{len(stock_codes)} 只股票财务数据")
        return results

    def __del__(self):
        """析构时登出"""
        self._logout()


# 测试代码
if __name__ == "__main__":
    fetcher = FundamentalDataFetcher()

    # 测试获取盈利数据
    df = fetcher.get_profit_data("sh.600519", "2024", 4)
    print(f"获取到 {len(df)} 条盈利数据")
    if not df.empty:
        print(df.head())

    # 测试计算财务比率
    ratios = fetcher.calculate_financial_ratios(df)
    print("财务比率:", ratios)