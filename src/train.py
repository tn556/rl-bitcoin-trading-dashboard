import os
import json
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO

from src.data_loader import fetch_market_data
from src.features import add_technical_indicators
from src.env import EnhancedTradingEnv


def compute_metrics(history_df: pd.DataFrame, initial_balance: float) -> dict:
    """Calculate standard quantitative portfolio metrics."""
    equity = history_df["portfolio_value"].values
    returns = history_df["step_return"].values

    cum_return = ((equity[-1] - initial_balance) / initial_balance) * 100.0

    # Annualized Sharpe Ratio (assuming daily steps, 252 trading days)
    std_ret = np.std(returns)
    sharpe = (np.mean(returns) / std_ret) * np.sqrt(252) if std_ret > 1e-8 else 0.0

    # Max Drawdown
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    max_dd = np.min(drawdowns) * 100.0

    # Active step win rate
    active_returns = returns[returns != 0]
    win_rate = (np.sum(active_returns > 0) / len(active_returns) * 100.0) if len(active_returns) > 0 else 0.0

    return {
        "cumulative_return_pct": round(float(cum_return), 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "max_drawdown_pct": round(float(max_dd), 2),
        "win_rate_pct": round(float(win_rate), 2),
    }


def run_training_pipeline(
    ticker: str = "BTC-USD",
    use_recurrent: bool = True,
    total_timesteps: int = 30000,
    initial_balance: float = 10000.0,
):
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    print(f"1. Fetching and preparing data for {ticker}...")
    raw_df = fetch_market_data(ticker=ticker)
    feat_df = add_technical_indicators(raw_df)

    # Chronological 80/20 Train/Test split (no shuffling to prevent look-ahead bias)
    split_idx = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:split_idx].reset_index(drop=True)
    test_df = feat_df.iloc[split_idx:].reset_index(drop=True)

    train_env = EnhancedTradingEnv(train_df, initial_balance=initial_balance)

    print(f"2. Training {'RecurrentPPO (LSTM)' if use_recurrent else 'PPO (MLP)'} for {total_timesteps} steps...")
    if use_recurrent:
        model = RecurrentPPO("MlpLstmPolicy", train_env, verbose=0, learning_rate=3e-4, seed=42)
    else:
        model = PPO("MlpPolicy", train_env, verbose=0, learning_rate=3e-4, seed=42)

    model.learn(total_timesteps=total_timesteps)
    model_path = f"models/{ticker.replace('-', '_')}_agent"
    model.save(model_path)
    print(f"   Model saved to {model_path}.zip")

    print("3. Evaluating on out-of-sample test set...")
    test_env = EnhancedTradingEnv(test_df, initial_balance=initial_balance)
    obs, _ = test_env.reset()
    done = False

    # Track LSTM hidden states if using RecurrentPPO
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)

    while not done:
        if use_recurrent:
            action, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_starts, deterministic=True
            )
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, _, terminated, truncated, _ = test_env.step(int(action))
        done = terminated or truncated
        episode_starts = np.array([done], dtype=bool)

    history_df = pd.DataFrame(test_env.history)
    metrics = compute_metrics(history_df, initial_balance=initial_balance)

    # Compute Buy & Hold benchmark curve aligned with test dates
    first_price = float(test_df.loc[0, "Close"])
    hodl_curve = [
        round(initial_balance * (float(p) / first_price), 2)
        for p in history_df["price"].values
    ]

    export_payload = {
        "ticker": ticker,
        "model_type": "RecurrentPPO-LSTM" if use_recurrent else "PPO-MLP",
        "metrics": metrics,
        "dates": history_df["date"].tolist(),
        "drl_equity": history_df["portfolio_value"].tolist(),
        "hodl_equity": hodl_curve,
        "actions": history_df["action"].tolist(),
    }

    with open("docs/backtest_results.json", "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    print("4. Backtest complete! Metrics:", metrics)
    print("   Exported chart data to docs/backtest_results.json")
    return export_payload


if __name__ == "__main__":
    run_training_pipeline(ticker="BTC-USD", use_recurrent=True, total_timesteps=30000)
