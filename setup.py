"""
A股财报公告日股价预测系统安装配置
"""

from setuptools import setup, find_packages

setup(
    name="stock_earnings_predictor",
    version="0.1.0",
    description="A股财报公告日股价预测系统 - 基于多模态深度学习",
    author="finance_try",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "akshare>=1.12.0",
        "torch>=2.0.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "joblib>=1.1.0",
        "pyyaml>=6.0",
        "requests>=2.26.0",
        "beautifulsoup4>=4.10.0",
        "lxml>=4.6.0",
    ],
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)