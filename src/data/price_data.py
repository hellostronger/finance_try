"""
价格数据获取模块 - 使用baostock
baostock是证券宝数据接口，免费无需注册
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from pathlib import Path
import joblib
from tqdm import tqdm

try:
    import baostock as bs
except ImportError:
    raise ImportError("请安装baostock: pip install baostock")

from ..utils.logger import get_logger


class PriceDataFetcher:
    """
    A股价格数据获取器 - 使用baostock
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
            self.logger.info("baostock登录成功")
            return True
        except Exception as e:
            self.logger.error(f"baostock登录异常: {e}")
            return False

    def _logout(self) -> None:
        """登出baostock"""
        if self._logged_in:
            bs.logout()
            self._logged_in = False

    def get_stock_history(
        self,
        stock_code: str,
        start_date: str = "2018-01-01",
        end_date: str = "2024-12-31",
        frequency: str = "d",
        adjust: str = "2",
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        获取单只股票的历史日线数据

        Args:
            stock_code: 股票代码（如 "sh.600519" 或 "600519"）
            start_date: 开始日期（格式：YYYY-MM-DD）
            end_date: 结束日期（格式：YYYY-MM-DD）
            frequency: 数据频率 d=日线, w=周线, m=月线
            adjust: 复权类型 "1"前复权, "2"后复权, "3"不复权
            use_cache: 是否使用缓存

        Returns:
            价格数据DataFrame
        """
        # 格式化股票代码（baostock格式需要sh./sz.前缀）
        if not stock_code.startswith(('sh.', 'sz.')):
            if stock_code.startswith('6'):
                stock_code = f"sh.{stock_code}"
            else:
                stock_code = f"sz.{stock_code}"

        # 检查缓存
        cache_file = self.cache_path / f"price_{stock_code}_{start_date}_{end_date}.joblib"
        if use_cache and cache_file.exists():
            self.logger.info(f"从缓存加载价格数据: {stock_code}")
            return joblib.load(cache_file)

        # 登录
        if not self._login():
            return pd.DataFrame()

        try:
            self.logger.info(f"获取股票价格数据: {stock_code}")

            # baostock获取历史K线数据
            rs = bs.query_history_k_data_plus(
                stock_code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg",
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                adjustflag=adjust
            )

            if rs.error_code != '0':
                self.logger.error(f"获取数据失败: {rs.error_msg}")
                return pd.DataFrame()

            # 解析数据
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())

            if not data_list:
                self.logger.warning(f"股票 {stock_code} 数据为空")
                return pd.DataFrame()

            # 创建DataFrame
            df = pd.DataFrame(data_list, columns=rs.fields)

            # 转换数据类型
            df['date'] = pd.to_datetime(df['date'])
            numeric_cols = ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount', 'turn', 'pctChg']
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')

            df = df.sort_values('date')

            # 重命名列以保持与原代码兼容
            column_mapping = {
                'preclose': 'pre_close',
                'turn': 'turnover_rate',
                'pctChg': 'pct_change'
            }
            df = df.rename(columns=column_mapping)

            # 缓存数据
            if use_cache:
                joblib.dump(df, cache_file)
                self.logger.info(f"价格数据已缓存: {stock_code}")

            return df

        except Exception as e:
            self.logger.error(f"获取股票 {stock_code} 价格数据失败: {e}")
            return pd.DataFrame()

    def get_stocks_batch(
        self,
        stock_codes: List[str],
        start_date: str = "2018-01-01",
        end_date: str = "2024-12-31",
        adjust: str = "2",
        use_cache: bool = True,
        show_progress: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        批量获取多只股票的历史数据

        Args:
            stock_codes: 股票代码列表
            start_date: 开始日期
            end_date: 结束日期
            adjust: 复权类型
            use_cache: 是否使用缓存
            show_progress: 是否显示进度条

        Returns:
            股票代码到价格数据的字典
        """
        results = {}

        iterator = tqdm(stock_codes, desc="获取价格数据") if show_progress else stock_codes

        for code in iterator:
            # 格式化代码
            formatted_code = code
            if not code.startswith(('sh.', 'sz.')):
                if code.startswith('6'):
                    formatted_code = f"sh.{code}"
                else:
                    formatted_code = f"sz.{code}"

            df = self.get_stock_history(
                formatted_code, start_date, end_date, "d", adjust, use_cache
            )
            if not df.empty:
                # 存储时使用原始代码（不带前缀）
                results[code] = df

        self.logger.info(f"成功获取 {len(results)}/{len(stock_codes)} 只股票数据")
        return results

    def get_all_stocks_list(self) -> List[Dict[str, str]]:
        """
        获取全部A股股票列表

        Returns:
            股票列表 [{'code': 'sh.600000', 'name': '浦发银行'}, ...]
        """
        if not self._login():
            return []

        try:
            rs = bs.query_all_stock(day=datetime.now().strftime("%Y-%m-%d"))

            if rs.error_code != '0':
                self.logger.error(f"获取股票列表失败: {rs.error_msg}")
                return []

            stocks = []
            while (rs.error_code == '0') & rs.next():
                row = rs.get_row_data()
                # 过滤只保留A股（sh和sz开头的）
                code = row[0]
                if code.startswith(('sh.6', 'sz.0', 'sz.3')):
                    stocks.append({
                        'code': code,
                        'name': row[1] if len(row) > 1 else '',
                        'type': row[2] if len(row) > 2 else ''
                    })

            self.logger.info(f"获取到 {len(stocks)} 只A股")
            return stocks

        except Exception as e:
            self.logger.error(f"获取股票列表异常: {e}")
            return []

    def get_index_data(
        self,
        index_code: str = "sh.000300",
        start_date: str = "2018-01-01",
        end_date: str = "2024-12-31"
    ) -> pd.DataFrame:
        """
        获取指数数据（用于基准对比）

        Args:
            index_code: 指数代码（如沪深300 "sh.000300"）
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            指数数据DataFrame
        """
        return self.get_stock_history(index_code, start_date, end_date)

    def clear_cache(self) -> None:
        """清除价格数据缓存"""
        cache_files = list(self.cache_path.glob("price_*.joblib"))
        for f in cache_files:
            f.unlink()
        self.logger.info(f"已清除 {len(cache_files)} 个缓存文件")

    def __del__(self):
        """析构时登出"""
        self._logout()


# 测试代码
if __name__ == "__main__":
    fetcher = PriceDataFetcher()

    # 测试获取单只股票数据
    df = fetcher.get_stock_history("sh.600519", "2024-01-01", "2024-12-01")
    print(f"获取到 {len(df)} 条数据")
    if not df.empty:
        print(df.head())