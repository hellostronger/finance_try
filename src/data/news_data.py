"""
新闻数据获取模块
从财经网站爬取股票相关新闻
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import json
import joblib
import re
from tqdm import tqdm

from ..utils.logger import get_logger


class NewsDataFetcher:
    """
    A股新闻数据获取器
    """

    def __init__(self, cache_path: str = "data/cache"):
        self.logger = get_logger()
        self.cache_path = Path(cache_path)
        self.cache_path.mkdir(parents=True, exist_ok=True)

        # 请求头
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        }

        # 新闻源配置
        self.news_sources = {
            'eastmoney': {
                'name': '东方财富',
                'search_url': 'https://so.eastmoney.com/news/s?keyword={keyword}',
                'detail_base': 'https://finance.eastmoney.com'
            },
            'sina': {
                'name': '新浪财经',
                'search_url': 'https://search.sina.com.cn/?q={keyword}&c=news',
                'detail_base': 'https://finance.sina.com.cn'
            }
        }

    def search_eastmoney_news(
        self,
        keyword: str,
        max_pages: int = 3
    ) -> List[Dict[str, Any]]:
        """
        从东方财富搜索新闻

        Args:
            keyword: 搜索关键词（股票名称或代码）
            max_pages: 最大搜索页数

        Returns:
            新闻列表
        """
        news_list = []

        try:
            # 东方财富新闻搜索API
            # 注意：实际URL可能需要调整
            search_url = f"https://so.eastmoney.com/news/s?keyword={keyword}&page=1"

            response = requests.get(search_url, headers=self.headers, timeout=10)
            if response.status_code != 200:
                self.logger.warning(f"东方财富搜索失败: {response.status_code}")
                return news_list

            soup = BeautifulSoup(response.text, 'lxml')

            # 解析新闻列表（具体结构需根据实际页面调整）
            # 这里提供通用模板
            news_items = soup.find_all('div', class_='newsitem')

            for item in news_items:
                try:
                    title_elem = item.find('a')
                    if title_elem:
                        news = {
                            'title': title_elem.text.strip(),
                            'url': title_elem.get('href', ''),
                            'source': 'eastmoney',
                            'keyword': keyword,
                            'crawl_time': datetime.now().isoformat()
                        }
                        news_list.append(news)
                except Exception as e:
                    continue

        except Exception as e:
            self.logger.error(f"东方财富新闻搜索异常: {e}")

        return news_list

    def search_sina_news(
        self,
        keyword: str
    ) -> List[Dict[str, Any]]:
        """
        从新浪财经搜索新闻

        Args:
            keyword: 搜索关键词

        Returns:
            新闻列表
        """
        news_list = []

        try:
            search_url = f"https://search.sina.com.cn/?q={keyword}&c=news"

            response = requests.get(search_url, headers=self.headers, timeout=10)
            if response.status_code != 200:
                return news_list

            soup = BeautifulSoup(response.text, 'lxml')

            # 解析新闻（需根据实际页面结构调整）
            news_items = soup.find_all('div', class_='box-result')

            for item in news_items:
                try:
                    title_elem = item.find('h2')
                    if title_elem and title_elem.find('a'):
                        news = {
                            'title': title_elem.find('a').text.strip(),
                            'url': title_elem.find('a').get('href', ''),
                            'source': 'sina',
                            'keyword': keyword,
                            'crawl_time': datetime.now().isoformat()
                        }
                        news_list.append(news)
                except:
                    continue

        except Exception as e:
            self.logger.error(f"新浪财经新闻搜索异常: {e}")

        return news_list

    def get_news_content(
        self,
        url: str
    ) -> str:
        """
        获取新闻正文内容

        Args:
            url: 新闻URL

        Returns:
            新闻正文
        """
        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            if response.status_code != 200:
                return ""

            soup = BeautifulSoup(response.text, 'lxml')

            # 尝试提取正文（不同网站结构不同）
            # 通用方法：找到p标签
            paragraphs = soup.find_all('p')
            content = ' '.join([p.text.strip() for p in paragraphs if p.text.strip()])

            # 清理内容
            content = re.sub(r'\s+', ' ', content)
            content = content[:2000]  # 限制长度

            return content

        except Exception as e:
            self.logger.error(f"获取新闻内容失败: {e}")
            return ""

    def get_stock_news(
        self,
        stock_code: str,
        stock_name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_cache: bool = True,
        max_news: int = 50
    ) -> pd.DataFrame:
        """
        获取单只股票的新闻数据

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            start_date: 开始日期
            end_date: 结束日期
            use_cache: 是否使用缓存
            max_news: 最大新闻数量

        Returns:
            新闻数据DataFrame
        """
        cache_file = self.cache_path / f"news_{stock_code}.joblib"

        if use_cache and cache_file.exists():
            self.logger.info(f"从缓存加载新闻数据: {stock_code}")
            cached = joblib.load(cache_file)
            if not cached.empty:
                return cached

        all_news = []

        # 搜索关键词
        keywords = [stock_code, stock_name]

        for keyword in keywords:
            # 东方财富搜索
            eastmoney_news = self.search_eastmoney_news(keyword)
            all_news.extend(eastmoney_news)

            # 新浪财经搜索
            sina_news = self.search_sina_news(keyword)
            all_news.extend(sina_news)

        # 去重
        seen_urls = set()
        unique_news = []
        for news in all_news:
            if news['url'] not in seen_urls:
                seen_urls.add(news['url'])
                unique_news.append(news)

        # 获取正文（可选）
        for news in tqdm(unique_news[:max_news], desc=f"获取新闻正文 {stock_code}"):
            if news['url']:
                content = self.get_news_content(news['url'])
                news['content'] = content

        # 创建DataFrame
        df = pd.DataFrame(unique_news)

        if not df.empty:
            # 缓存
            if use_cache:
                joblib.dump(df, cache_file)

        return df

    def get_stocks_news_batch(
        self,
        stock_info: List[Dict[str, str]],
        use_cache: bool = True,
        show_progress: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        批量获取多只股票的新闻

        Args:
            stock_info: [{'code': 'xxx', 'name': 'xxx'}, ...]
            use_cache: 是否使用缓存
            show_progress: 是否显示进度

        Returns:
            股票代码到新闻数据的字典
        """
        results = {}

        iterator = tqdm(stock_info, desc="获取新闻数据") if show_progress else stock_info

        for stock in iterator:
            code = stock['code']
            name = stock['name']

            df = self.get_stock_news(code, name, use_cache=use_cache)
            if not df.empty:
                results[code] = df

        self.logger.info(f"成功获取 {len(results)}/{len(stock_info)} 只股票新闻")
        return results

    def filter_news_by_date(
        self,
        news_df: pd.DataFrame,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        按日期过滤新闻

        Args:
            news_df: 新闻DataFrame
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            过滤后的新闻DataFrame
        """
        if news_df.empty:
            return news_df

        # 注意：新闻爬取的时间可能格式不一致
        # 这里需要根据实际情况处理
        return news_df

    def clear_cache(self) -> None:
        """清除新闻数据缓存"""
        cache_files = list(self.cache_path.glob("news_*.joblib"))
        for f in cache_files:
            f.unlink()
        self.logger.info(f"已清除 {len(cache_files)} 个新闻缓存文件")


# 测试代码
if __name__ == "__main__":
    fetcher = NewsDataFetcher()

    # 测试搜索新闻
    news = fetcher.search_eastmoney_news("贵州茅台")
    print(f"找到 {len(news)} 条新闻")

    if news:
        print("第一条新闻:", news[0])