"""
财报日历数据获取模块 - 使用baostock
获取业绩预告、业绩快报、财报公告日期
"""

import pandas as pd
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


class EarningsCalendar:
    """
    A股财报日历获取器 - 使用baostock
    """

    # 报告类型映射
    REPORT_TYPES = {
        '年报': 'annual',
        '一季报': 'q1',
        '半年报': 'semiannual',
        '三季报': 'q3'
    }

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

    def get_performance_express(
        self,
        stock_code: str,
        start_date: str = "2018-01-01",
        end_date: str = "2024-12-31",
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        获取业绩快报数据

        Args:
            stock_code: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            use_cache: 是否使用缓存

        Returns:
            业绩快报DataFrame
        """
        stock_code = self._format_code(stock_code)

        cache_file = self.cache_path / f"performance_express_{stock_code}.joblib"
        if use_cache and cache_file.exists():
            return joblib.load(cache_file)

        if not self._login():
            return pd.DataFrame()

        try:
            # 使用日期范围参数
            rs = bs.query_performance_express_report(
                code=stock_code,
                start_date=start_date,
                end_date=end_date
            )

            if rs.error_code != '0':
                self.logger.warning(f"业绩快报查询失败: {rs.error_msg}")
                return pd.DataFrame()

            data_list = []
            while (rs.error_code == '0') & rs.next():
                row_data = rs.get_row_data()
                if row_data:
                    data_list.append(row_data)

            if not data_list:
                return pd.DataFrame()

            df = pd.DataFrame(data_list, columns=rs.fields)

            if use_cache:
                joblib.dump(df, cache_file)

            return df

        except Exception as e:
            self.logger.error(f"获取业绩快报失败: {e}")
            return pd.DataFrame()

    def get_stock_earnings_dates(
        self,
        stock_code: str,
        start_year: int = 2018,
        end_year: int = 2024
    ) -> List[Dict[str, Any]]:
        """
        获取单只股票的财报公告日期列表
        使用盈利能力数据中的pubDate作为财报公告日

        Args:
            stock_code: 股票代码
            start_year: 开始年份
            end_year: 结束年份

        Returns:
            财报日期列表
        """
        stock_code = self._format_code(stock_code)

        earnings_dates = []

        # 登录baostock
        if not self._login():
            return []

        try:
            # 查询每个季度的盈利数据，获取发布日期
            for year in range(start_year, end_year + 1):
                for quarter in [1, 2, 3, 4]:
                    rs = bs.query_profit_data(
                        code=stock_code,
                        year=str(year),
                        quarter=quarter
                    )

                    if rs.error_code == '0' and rs.next():
                        row = rs.get_row_data()
                        if row:
                            # 字段顺序: code, pubDate, statDate, ...
                            pub_date = row[1]  # 发布日期
                            stat_date = row[2]  # 报告期

                            if pub_date:
                                date = pd.to_datetime(pub_date)

                                # 根据报告期判断报告类型
                                report_type = 'annual'
                                if stat_date:
                                    stat = pd.to_datetime(stat_date)
                                    month = stat.month
                                    if month == 3:
                                        report_type = 'q1'
                                    elif month == 6:
                                        report_type = 'semiannual'
                                    elif month == 9:
                                        report_type = 'q3'
                                    elif month == 12:
                                        report_type = 'annual'

                                earnings_dates.append({
                                    'date': date,
                                    'type': report_type,
                                    'year': year,
                                    'quarter': quarter,
                                    'stat_date': stat_date
                                })

        except Exception as e:
            self.logger.error(f"获取财报日期失败: {e}")

        # 去重并排序
        unique_dates = []
        seen = set()
        for ed in earnings_dates:
            key = str(ed['date'])
            if key not in seen:
                seen.add(key)
                unique_dates.append(ed)

        return sorted(unique_dates, key=lambda x: x['date'])

    def _quarter_to_type(self, quarter: int) -> str:
        """季度转换为报告类型"""
        mapping = {1: 'q1', 2: 'semiannual', 3: 'q3', 4: 'annual'}
        return mapping.get(quarter, 'unknown')

    def get_all_stocks_earnings(
        self,
        stock_codes: List[str],
        start_year: int = 2018,
        end_year: int = 2024,
        show_progress: bool = True
    ) -> Dict[str, List[Dict]]:
        """
        批量获取多只股票的财报日期

        Args:
            stock_codes: 股票代码列表
            start_year: 开始年份
            end_year: 结束年份
            show_progress: 是否显示进度

        Returns:
            股票代码到财报日期列表的字典
        """
        results = {}

        iterator = tqdm(stock_codes, desc="获取财报日历") if show_progress else stock_codes

        for code in iterator:
            dates = self.get_stock_earnings_dates(code, start_year, end_year)
            if dates:
                results[code] = dates

        self.logger.info(f"成功获取 {len(results)} 只股票的财报日历")
        return results

    def __del__(self):
        """析构时登出"""
        self._logout()


# 测试代码
if __name__ == "__main__":
    calendar = EarningsCalendar()

    # 测试获取业绩预告
    dates = calendar.get_stock_earnings_dates("600519", 2020, 2024)
    print(f"获取到 {len(dates)} 个财报日期")
    if dates:
        for d in dates[:5]:
            print(d)