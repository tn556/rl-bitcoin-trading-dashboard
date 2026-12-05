import pandas as pd
import numpy as np
import yfinance as yf


def fetch_market_data(
    ticker: str = "BTC-USD",
    start_date: str = "2022-01-01",
    end_date: str = "2026-01-01",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download and clean OHLCV data from Yahoo Finance.
    Also creates a baseline sentiment proxy if external news data is not supplied.
    """
    df = yf.download(ticker, start=start_date, end=end_date, interval=interval, progress=False)

    # Flatten MultiIndex columns if yfinance returns them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    df.reset_index(inplace=True)

    # Standardize date column name
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df.rename(columns={date_col: "Date"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    # Add a normalized rolling momentum-based sentiment proxy [-1, 1]
    # Replace this column with real VADER news scores if available
    pct_change = df["Close"].pct_change().fillna(0.0)
    df["Sentiment"] = np.tanh(pct_change.rolling(window=5, min_periods=1).mean() * 25.0)

    return df


def load_local_csv(filepath: str) -> pd.DataFrame:
    """Load local CSV data (such as stocks.csv) and ensure required columns exist."""
    df = pd.read_csv(filepath)
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if "Date" not in df.columns:
        df["Date"] = pd.RangeIndex(start=0, stop=len(df)).astype(str)

    if "Sentiment" not in df.columns:
        pct_change = df["Close"].pct_change().fillna(0.0)
        df["Sentiment"] = np.tanh(pct_change.rolling(window=5, min_periods=1).mean() * 25.0)

    df.dropna(subset=required, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
