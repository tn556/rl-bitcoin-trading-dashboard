import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import AverageTrueRange


FEATURE_COLS = [
    "Close_Norm",
    "RSI_Norm",
    "MACD_Norm",
    "SMA_Ratio",
    "ATR_Norm",
    "Sentiment",
]


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute technical indicators and normalized features for RL state representation.
    """
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]

    # Raw indicators
    data["RSI"] = RSIIndicator(close=close, window=14).rsi()
    macd_obj = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    data["MACD_Diff"] = macd_obj.macd_diff()
    data["SMA_50"] = SMAIndicator(close=close, window=50).sma_indicator()
    data["ATR"] = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()

    # Drop warm-up NaN rows
    data.dropna(inplace=True)
    data.reset_index(drop=True, inplace=True)

    # Scale-invariant normalized features for stable neural network training
    data["Close_Norm"] = data["Close"].pct_change().fillna(0.0).clip(-0.2, 0.2) * 5.0
    data["RSI_Norm"] = (data["RSI"] / 100.0) - 0.5  # Centered around 0 in [-0.5, 0.5]
    data["MACD_Norm"] = (data["MACD_Diff"] / data["Close"]).fillna(0.0) * 100.0
    data["SMA_Ratio"] = ((data["Close"] - data["SMA_50"]) / data["SMA_50"]).fillna(0.0)
    data["ATR_Norm"] = (data["ATR"] / data["Close"]).fillna(0.0) * 10.0

    if "Sentiment" not in data.columns:
        data["Sentiment"] = 0.0

    return data
