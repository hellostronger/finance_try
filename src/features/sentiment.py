"""
LLM情绪分析模块
使用LLM API分析新闻情绪
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import requests
import json
import joblib
import hashlib
from datetime import datetime
from tqdm import tqdm

from ..utils.logger import get_logger
from ..utils.config import load_config


class SentimentAnalyzer:
    """
    LLM情绪分析器
    使用LLM API分析新闻文本的情绪
    """

    # 情绪类别映射
    SENTIMENT_LABELS = {
        'positive': 0,
        'negative': 1,
        'neutral': 2
    }

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化情绪分析器

        Args:
            config_path: 配置文件路径
        """
        self.logger = get_logger()
        self.config = load_config(config_path)

        # LLM配置
        llm_config = self.config.get('llm', {})
        self.api_url = llm_config.get('api_url', '')
        self.api_key = llm_config.get('api_key', '')
        self.model = llm_config.get('model', '')
        self.temperature = llm_config.get('temperature', 0.1)
        self.max_tokens = llm_config.get('max_tokens', 100)

        # 缓存配置
        self.cache_enabled = llm_config.get('cache_enabled', True)
        self.cache_file = Path(llm_config.get('cache_file', 'data/cache/sentiment_cache.json'))
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)

        # 加载缓存
        self.cache = {}
        if self.cache_enabled and self.cache_file.exists():
            self._load_cache()

    def _load_cache(self) -> None:
        """加载情绪分析缓存"""
        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                self.cache = json.load(f)
            self.logger.info(f"加载缓存: {len(self.cache)} 条记录")
        except Exception as e:
            self.logger.warning(f"加载缓存失败: {e}")
            self.cache = {}

    def _save_cache(self) -> None:
        """保存情绪分析缓存"""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, ensure_ascii=False)
            self.logger.info(f"保存缓存: {len(self.cache)} 条记录")
        except Exception as e:
            self.logger.error(f"保存缓存失败: {e}")

    def _get_cache_key(self, text: str) -> str:
        """生成缓存键"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def analyze_single_news(
        self,
        news_text: str,
        news_title: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        分析单条新闻的情绪

        Args:
            news_text: 新闻正文
            news_title: 新闻标题（可选）

        Returns:
            情绪分析结果 {'sentiment': 'positive', 'score': 0.8, 'reason': '...'}
        """
        # 检查缓存
        cache_key = self._get_cache_key(news_text)
        if self.cache_enabled and cache_key in self.cache:
            self.logger.debug("使用缓存结果")
            return self.cache[cache_key]

        # 检查API配置
        if not self.api_url or not self.api_key:
            self.logger.warning("LLM API未配置，返回默认中性情绪")
            return {'sentiment': 'neutral', 'score': 0.5, 'reason': 'API未配置'}

        # 构建输入文本
        input_text = news_title if news_title else ""
        if news_text:
            input_text += "\n" + news_text[:500]  # 限制长度

        # 构建Prompt
        prompt = f"""请分析以下财经新闻的情绪倾向。

新闻内容:
{input_text}

请从以下三个方面给出分析:
1. 情绪类别: positive(正面), negative(负面), neutral(中性)
2. 情绪强度: 0-1之间的数值，表示情绪的强弱
3. 判断理由: 简短解释为什么得出这个判断

请以JSON格式返回结果，格式如下:
{{"sentiment": "positive/negative/neutral", "score": 0.0-1.0, "reason": "简短理由"}}

只返回JSON，不要其他内容。"""

        try:
            # 调用LLM API
            headers = {
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.api_key}'
            }

            payload = {
                'model': self.model,
                'messages': [
                    {'role': 'user', 'content': prompt}
                ],
                'temperature': self.temperature,
                'max_tokens': self.max_tokens
            }

            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )

            if response.status_code != 200:
                self.logger.error(f"API调用失败: {response.status_code}")
                return {'sentiment': 'neutral', 'score': 0.5, 'reason': 'API错误'}

            # 解析响应
            result = response.json()
            content = result['choices'][0]['message']['content']

            # 解析JSON
            # 清理可能的多余字符
            content = content.strip()
            if content.startswith('{'):
                sentiment_result = json.loads(content)
            else:
                # 尝试提取JSON部分
                import re
                json_match = re.search(r'\{.*\}', content)
                if json_match:
                    sentiment_result = json.loads(json_match.group())
                else:
                    sentiment_result = {'sentiment': 'neutral', 'score': 0.5}

            # 验证结果
            sentiment = sentiment_result.get('sentiment', 'neutral')
            if sentiment not in self.SENTIMENT_LABELS:
                sentiment = 'neutral'

            score = float(sentiment_result.get('score', 0.5))
            score = max(0, min(1, score))

            result = {
                'sentiment': sentiment,
                'score': score,
                'reason': sentiment_result.get('reason', '')
            }

            # 缓存结果
            if self.cache_enabled:
                self.cache[cache_key] = result

            return result

        except Exception as e:
            self.logger.error(f"情绪分析异常: {e}")
            return {'sentiment': 'neutral', 'score': 0.5, 'reason': f'异常: {str(e)}'}

    def analyze_news_batch(
        self,
        news_list: List[Dict[str, str]],
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        批量分析新闻情绪

        Args:
            news_list: 新闻列表 [{'title': '...', 'content': '...'}, ...]
            show_progress: 是否显示进度

        Returns:
            情绪分析结果列表
        """
        results = []

        iterator = tqdm(news_list, desc="情绪分析") if show_progress else news_list

        for news in iterator:
            result = self.analyze_single_news(
                news.get('content', ''),
                news.get('title', None)
            )
            result['news_title'] = news.get('title', '')
            results.append(result)

        # 保存缓存
        if self.cache_enabled:
            self._save_cache()

        return results

    def aggregate_sentiment(
        self,
        sentiment_results: List[Dict[str, Any]]
    ) -> np.ndarray:
        """
        汇总情绪分析结果为特征向量（3维）

        Args:
            sentiment_results: 情绪分析结果列表

        Returns:
            3维情绪特征 [正面得分, 负面得分, 中性得分]
        """
        if not sentiment_results:
            return np.array([0.0, 0.0, 1.0])

        # 统计各类情绪
        positive_scores = []
        negative_scores = []
        neutral_scores = []

        for result in sentiment_results:
            sentiment = result.get('sentiment', 'neutral')
            score = result.get('score', 0.5)

            if sentiment == 'positive':
                positive_scores.append(score)
            elif sentiment == 'negative':
                negative_scores.append(score)
            else:
                neutral_scores.append(score)

        # 计算平均值
        avg_positive = np.mean(positive_scores) if positive_scores else 0
        avg_negative = np.mean(negative_scores) if negative_scores else 0
        avg_neutral = np.mean(neutral_scores) if neutral_scores else 0

        # 归一化
        total = avg_positive + avg_negative + avg_neutral
        if total > 0:
            avg_positive /= total
            avg_negative /= total
            avg_neutral /= total
        else:
            avg_neutral = 1.0

        return np.array([avg_positive, avg_negative, avg_neutral])

    def build_sentiment_features(
        self,
        news_data: pd.DataFrame,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        从新闻数据构建情绪特征向量

        Args:
            news_data: 新闻DataFrame
            show_progress: 是否显示进度

        Returns:
            3维情绪特征向量
        """
        if news_data.empty:
            return np.array([0.0, 0.0, 1.0])

        # 提取新闻列表
        news_list = []
        for _, row in news_data.iterrows():
            news_list.append({
                'title': row.get('title', ''),
                'content': row.get('content', '')
            })

        # 批量分析
        results = self.analyze_news_batch(news_list, show_progress)

        # 汇总
        return self.aggregate_sentiment(results)

    def get_sentiment_label(self, sentiment: str) -> int:
        """
        将情绪标签转换为数值

        Args:
            sentiment: 情绪字符串

        Returns:
            情绪数值
        """
        return self.SENTIMENT_LABELS.get(sentiment, 2)

    def test_api_connection(self) -> bool:
        """
        测试API连接是否正常

        Returns:
            是否正常
        """
        if not self.api_url or not self.api_key:
            self.logger.warning("API未配置")
            return False

        test_result = self.analyze_single_news("这是一条测试新闻")

        if test_result.get('reason') == 'API未配置':
            return False

        if test_result.get('reason') == 'API错误':
            return False

        return True

    def update_api_config(
        self,
        api_url: str,
        api_key: str,
        model: str
    ) -> None:
        """
        更新API配置

        Args:
            api_url: API地址
            api_key: API密钥
            model: 模型名称
        """
        self.api_url = api_url
        self.api_key = api_key
        self.model = model

        # 测试连接
        if self.test_api_connection():
            self.logger.info("API配置更新成功，连接正常")
        else:
            self.logger.warning("API配置更新失败，请检查参数")


# 测试代码
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()

    # 测试单条新闻分析
    test_news = "茅台股价今日大涨，市值突破历史新高"
    result = analyzer.analyze_single_news(test_news)
    print("情绪分析结果:", result)