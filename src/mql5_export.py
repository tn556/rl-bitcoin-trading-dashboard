import os
import csv
from datetime import datetime, timezone
import numpy as np
from sb3_contrib import RecurrentPPO

from src.data_loader import fetch_market_data
from src.features import add_technical_indicators
from src.env import EnhancedTradingEnv


ACTION_MAP = {0: "SELL", 1: "HOLD", 2: "BUY"}


def export_latest_signal_for_mql5(
    ticker: str = "BTC-USD",
    model_path: str = "models/BTC_USD_agent.zip",
    output_csv: str = "mql5_signals/latest_signal.csv",
):
    """
    Run inference on the latest market candle and export a signal CSV
    readable by MetaTrader 5 FileOpen() in MQL5/Files.
    """
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    df = fetch_market_data(ticker=ticker, start_date="2025-01-01")
    feat_df = add_technical_indicators(df)

    env = EnhancedTradingEnv(feat_df)
    obs, _ = env.reset()

    model = RecurrentPPO.load(model_path)
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    last_action = 1

    # Roll forward through recent window to warm up LSTM state
    for step_idx in range(len(feat_df) - 1):
        action, lstm_states = model.predict(
            obs, state=lstm_states, episode_start=episode_starts, deterministic=True
        )
        last_action = int(action)
        obs, _, terminated, truncated, _ = env.step(last_action)
        episode_starts = np.array([terminated or truncated], dtype=bool)

    signal_str = ACTION_MAP[last_action]
    latest_close = float(feat_df.iloc[-1]["Close"])
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_utc", "symbol", "signal", "reference_price"])
        writer.writerow([timestamp_utc, ticker, signal_str, round(latest_close, 2)])

    print(f"Exported MQL5 signal [{signal_str}] at {latest_close} -> {output_csv}")


if __name__ == "__main__":
    export_latest_signal_for_mql5()
