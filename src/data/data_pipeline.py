"""
数据管道模块 - 使用baostock
整合价格数据、基本面数据、财报日历的数据获取和处理
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
import joblib
from tqdm import tqdm

try:
    import baostock as bs
except ImportError:
    raise ImportError("请安装baostock: pip install baostock")

from .price_data import PriceDataFetcher
from .fundamental import FundamentalDataFetcher
from .earnings_calendar import EarningsCalendar
from ..utils.logger import get_logger
from ..utils.config import load_config


class DataPipeline:
    """
    数据管道 - 整合所有数据获取和预处理
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化数据管道

        Args:
            config_path: 配置文件路径
        """
        self.logger = get_logger()
        self.config = load_config(config_path)

        # 初始化各数据获取器
        self.price_fetcher = PriceDataFetcher(
            cache_path=self.config.get('data', {}).get('cache_path', 'data/cache')
        )
        self.fundamental_fetcher = FundamentalDataFetcher(
            cache_path=self.config.get('data', {}).get('cache_path', 'data/cache')
        )
        self.earnings_calendar = EarningsCalendar(
            cache_path=self.config.get('data', {}).get('cache_path', 'data/cache')
        )

        # 数据配置
        self.start_date = self.config.get('data', {}).get('start_date', '2018-01-01')
        self.end_date = self.config.get('data', {}).get('end_date', '2024-12-31')
        self.lookback_days = self.config.get('data', {}).get('lookback_days', 30)

    def get_hs300_stocks(self) -> List[Dict[str, str]]:
        """
        获取沪深300成分股列表
        使用baostock获取股票列表，然后筛选大市值股票模拟

        Returns:
            股票信息列表 [{'code': 'xxx', 'name': 'xxx'}, ...]
        """
        try:
            # 登录baostock
            lg = bs.login()
            if lg.error_code != '0':
                self.logger.error(f"baostock登录失败")
                return []

            # 获取全部股票
            rs = bs.query_all_stock(day=datetime.now().strftime("%Y-%m-%d"))

            if rs.error_code != '0':
                self.logger.warning("获取股票列表失败")
                return []

            stocks = []
            while (rs.error_code == '0') & rs.next():
                row = rs.get_row_data()
                code = row[0]
                # 只保留A股主板（排除指数、基金等）
                if code.startswith(('sh.6', 'sz.0', 'sz.3')):
                    stocks.append({
                        'code': code.replace('sh.', '').replace('sz.', ''),
                        'baostock_code': code,
                        'name': row[1] if len(row) > 1 else ''
                    })

            bs.logout()

            # 由于baostock不直接提供沪深300列表，我们选取一部分代表性股票
            # 这里选取50只常见的大市值股票作为测试样本
            sample_stocks = [
                {'code': '600519', 'name': '贵州茅台'},
                {'code': '601318', 'name': '中国平安'},
                {'code': '600036', 'name': '招商银行'},
                {'code': '601166', 'name': '兴业银行'},
                {'code': '601398', 'name': '工商银行'},
                {'code': '601288', 'name': '农业银行'},
                {'code': '600000', 'name': '浦发银行'},
                {'code': '600030', 'name': '中信证券'},
                {'code': '000858', 'name': '五粮液'},
                {'code': '000333', 'name': '美的集团'},
                {'code': '000651', 'name': '格力电器'},
                {'code': '600276', 'name': '恒瑞医药'},
                {'code': '000001', 'name': '平安银行'},
                {'code': '600887', 'name': '伊利股份'},
                {'code': '600900', 'name': '长江电力'},
            ]

            self.logger.info(f"选取 {len(sample_stocks)} 只代表性股票作为样本")
            return sample_stocks

        except Exception as e:
            self.logger.error(f"获取股票列表失败: {e}")
            return []

    def collect_all_data(
        self,
        stock_codes: Optional[List[str]] = None,
        show_progress: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        """
        收集所有必要的数据

        Args:
            stock_codes: 股票代码列表（可选，默认使用样本股票）
            show_progress: 是否显示进度

        Returns:
            数据字典 {stock_code: {price: df, fundamental: df, ...}}
        """
        # 获取股票列表
        if stock_codes is None:
            stocks_info = self.get_hs300_stocks()
            stock_codes = [s['code'] for s in stocks_info]

        self.logger.info(f"开始收集 {len(stock_codes)} 只股票的数据")

        # 批量获取价格数据
        price_data = self.price_fetcher.get_stocks_batch(
            stock_codes,
            start_date=self.start_date,
            end_date=self.end_date,
            show_progress=show_progress
        )

        # 批量获取基本面数据
        fundamental_data = {}
        for code in (tqdm(stock_codes, desc="获取基本面数据") if show_progress else stock_codes):
            df = self.fundamental_fetcher.get_all_financial_data(code)
            if not df.empty:
                fundamental_data[code] = df

        # 批量获取财报日历
        earnings_data = {}
        for code in (tqdm(stock_codes, desc="获取财报日历") if show_progress else stock_codes):
            dates = self.earnings_calendar.get_stock_earnings_dates(code)
            if dates:
                earnings_data[code] = dates

        # 整合数据
        results = {}
        for code in stock_codes:
            results[code] = {
                'price': price_data.get(code, pd.DataFrame()),
                'fundamental': fundamental_data.get(code, pd.DataFrame()),
                'earnings_dates': earnings_data.get(code, [])
            }

        self.logger.info(f"数据收集完成，成功收集 {len(results)} 只股票")

        return results

    def build_samples_for_stock(
        self,
        stock_code: str,
        price_df: pd.DataFrame,
        earnings_dates: List[Dict],
        fundamental_df: pd.DataFrame,
        lookback_days: int = 30
    ) -> List[Dict[str, Any]]:
        """
        为单只股票构建训练样本

        Args:
            stock_code: 股票代码
            price_df: 价格数据
            earnings_dates: 财报日期列表
            fundamental_df: 基本面数据
            lookback_days: 回溯天数

        Returns:
            样本列表
        """
        if price_df.empty or not earnings_dates:
            return []

        samples = []
        threshold = self.config.get('data', {}).get('price_threshold', 0.03)

        for earning in earnings_dates:
            try:
                announce_date = earning['date']

                # 找到公告日和前一交易日的价格
                price_df['date'] = pd.to_datetime(price_df['date'])

                # 公告日价格（或下一个交易日）
                ea_prices = price_df[price_df['date'] >= announce_date]
                if len(ea_prices) < 1:
                    continue
                ea_price = float(ea_prices.iloc[0]['close'])

                # 前一交易日价格
                pre_prices = price_df[price_df['date'] < announce_date]
                if len(pre_prices) < 1:
                    continue
                pre_price = float(pre_prices.iloc[-1]['close'])

                # 计算收益率
                pct_change = (ea_price - pre_price) / pre_price

                # 确定目标类别
                if pct_change > threshold:
                    target = 0  # 涨
                elif pct_change < -threshold:
                    target = 1  # 跌
                else:
                    target = 2  # 平

                # 获取回溯窗口的价格数据
                window_end = announce_date - timedelta(days=1)
                window_prices = price_df[
                    (price_df['date'] >= window_end - timedelta(days=lookback_days * 2)) &
                    (price_df['date'] <= window_end)
                ]

                if len(window_prices) < lookback_days // 2:
                    continue

                sample = {
                    'stock_code': stock_code,
                    'announce_date': announce_date,
                    'ea_price': ea_price,
                    'pre_price': pre_price,
                    'pct_change': pct_change,
                    'target': target,
                    'window_prices': window_prices.tail(lookback_days),
                    'fundamental': fundamental_df,
                    'earning_info': earning
                }

                samples.append(sample)

            except Exception as e:
                self.logger.error(f"构建样本失败 {stock_code}: {e}")
                continue

        return samples

    def build_all_samples(
        self,
        data_dict: Dict[str, Dict[str, Any]],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        构建所有股票的训练样本

        Args:
            data_dict: 数据字典
            show_progress: 是否显示进度

        Returns:
            所有样本列表
        """
        all_samples = []

        iterator = tqdm(data_dict.items(), desc="构建样本") if show_progress else data_dict.items()

        for stock_code, data in iterator:
            samples = self.build_samples_for_stock(
                stock_code,
                data['price'],
                data['earnings_dates'],
                data['fundamental'],
                self.lookback_days
            )
            all_samples.extend(samples)

        self.logger.info(f"构建了 {len(all_samples)} 个样本")

        # 统计目标分布
        if all_samples:
            targets = [s['target'] for s in all_samples]
            target_counts = pd.Series(targets).value_counts()
            self.logger.info(f"目标分布: 涨={target_counts.get(0, 0)}, "
                            f"跌={target_counts.get(1, 0)}, "
                            f"平={target_counts.get(2, 0)}")

        return all_samples

    def save_processed_data(
        self,
        data: Any,
        filename: str,
        processed_path: Optional[str] = None
    ) -> bool:
        """保存处理后的数据"""
        if processed_path is None:
            processed_path = self.config.get('data', {}).get('processed_data_path', 'data/processed')

        save_path = Path(processed_path) / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            joblib.dump(data, save_path)
            self.logger.info(f"数据保存成功: {save_path}")
            return True
        except Exception as e:
            self.logger.error(f"数据保存失败: {e}")
            return False

    def load_processed_data(
        self,
        filename: str,
        processed_path: Optional[str] = None
    ) -> Any:
        """加载处理后的数据"""
        if processed_path is None:
            processed_path = self.config.get('data', {}).get('processed_data_path', 'data/processed')

        load_path = Path(processed_path) / filename

        if not load_path.exists():
            self.logger.warning(f"数据文件不存在: {load_path}")
            return None

        try:
            data = joblib.load(load_path)
            self.logger.info(f"数据加载成功: {load_path}")
            return data
        except Exception as e:
            self.logger.error(f"数据加载失败: {e}")
            return None

    def run_full_pipeline(
        self,
        save_results: bool = True
    ) -> Tuple[Dict[str, Dict], List[Dict]]:
        """
        运行完整的数据管道

        Args:
            save_results: 是否保存结果

        Returns:
            (原始数据字典, 样本列表)
        """
        self.logger.info("=== 开始运行数据管道 ===")

        # 1. 收集数据
        data_dict = self.collect_all_data()

        # 2. 构建样本
        samples = self.build_all_samples(data_dict)

        # 3. 保存结果
        if save_results:
            self.save_processed_data(data_dict, "raw_data.joblib")
            self.save_processed_data(samples, "samples.joblib")

        self.logger.info("=== 数据管道运行完成 ===")

        return data_dict, samples


# 测试代码
if __name__ == "__main__":
    pipeline = DataPipeline()

    # 测试获取股票列表
    stocks = pipeline.get_hs300_stocks()
    print(f"获取到 {len(stocks)} 只股票")
    print(stocks[:5])