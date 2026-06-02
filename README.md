# A股财报公告日股价预测系统

基于论文 "Predicting Stock Price Direction on Earnings Announcement Days using Multi-modal Deep Learning" 适配A股市场的股价预测系统。

## ⚠️ 重要风险警示

**本系统仅供学习和研究使用，不构成任何投资建议。**

1. 论文模型的预测准确率并不高（宏观F1仅0.4-0.5）
2. 回测表现不代表实盘收益
3. 金融市场存在不可预测的黑天鹅事件
4. 请勿将此系统作为解决财务问题的依赖
5. 实盘交易有滑点、手续费、流动性等额外风险

## 项目结构

```
finance_try/
├── config/                    # 配置文件
│   ├── config.yaml           # 主配置
│   └── stocks_pool.yaml      # 股票池配置
├── data/                      # 数据目录
│   ├── raw/                  # 原始数据
│   ├── processed/            # 处理后数据
│   └── cache/                # 缓存数据
├── src/
│   ├── data/                 # 数据获取模块
│   ├── features/             # 特征工程模块
│   ├── models/               # 模型模块
│   ├── backtest/             # 回测模块
│   └── utils/                # 工具模块
├── notebooks/                 # Jupyter notebooks
├── scripts/                   # 运行脚本
├── requirements.txt           # 依赖
└── README.md                  # 说明文档
```

## 安装

```bash
# 克隆项目
cd finance_try

# 安装依赖
pip install -r requirements.txt

# 或使用setup.py
pip install -e .
```

## 配置

### 1. 配置LLM API（用于情绪分析）

编辑 `config/config.yaml`，填写您的LLM API配置：

```yaml
llm:
  api_url: "https://api.xxx.com/v1/chat/completions"
  api_key: "your-api-key"
  model: "your-model-name"
```

支持OpenAI兼容格式的API，如：
- DeepSeek
- Claude
- GPT
- 其他兼容API

### 2. 其他配置

配置文件 `config/config.yaml` 中包含：
- 数据时间范围
- 股票池设置
- 特征配置
- 模型参数
- 回测参数

## 使用方法

### 数据收集

```bash
python scripts/run_data_collection.py
```

这将：
- 获取沪深300成分股列表
- 收集历史价格数据
- 收集财务数据
- 收集财报日历
- 构建训练样本

### 模型训练

```bash
python scripts/run_training.py
```

这将：
- 加载特征数据
- 训练LSTM、Transformer、逻辑回归模型
- 评估模型性能
- 保存模型

### 预测演示

```bash
python scripts/run_prediction.py
```

## 特征说明

### 技术指标 (3维)
- 调整收盘价
- 5日动量
- 10日动量

### 基本面指标 (15维)
- ROE, ROA
- 净利率, 毛利率
- 营收增长率, 净利润增长率
- PE, PB, PS
- 流动比率, 速动比率, 资产负债率
- 经营现金流/净利润
- EPS, BPS

### 情绪指标 (3维)
- 正面情绪得分
- 负面情绪得分
- 中性情绪得分

## 模型架构

### LSTM
- 2层堆叠LSTM
- 隐藏维度64
- Dropout 0.5

### Transformer
- 2个编码器层
- 4个注意力头
- 前馈维度256

### 基线模型
- 多项逻辑回归

## 目标定义

三分类：
- 涨 (0): 收益率 > 3%
- 跌 (1): 收益率 < -3%
- 平 (2): -3% <= 收益率 <= 3%

## 数据来源

- 价格数据: akshare (免费)
- 基本面数据: akshare
- 财报日历: akshare
- 新闻数据: 东方财富/新浪财经爬取

## 免费API Key说明

本项目需要的API配置：

1. **LLM API** - 用于新闻情绪分析（需自行配置）
2. **akshare数据** - 无需API Key，免费使用

## 许可证

仅供学习研究使用。

## 参考文献

论文: "Predicting Stock Price Direction on Earnings Announcement Days using Multi-modal Deep Learning"