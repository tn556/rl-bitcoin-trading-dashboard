import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from src.features import FEATURE_COLS


class EnhancedTradingEnv(gym.Env):
    """
    Custom Gymnasium Trading Environment combining technical + sentiment features
    with risk-adjusted Sortino-inspired rewards and realistic transaction friction.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000.0,
        transaction_fee_pct: float = 0.001,
        downside_penalty: float = 1.5,
    ):
        super().__init__()
        self.df = df.reset_index(drop=True).copy()
        self.initial_balance = float(initial_balance)
        self.transaction_fee_pct = float(transaction_fee_pct)
        self.downside_penalty = float(downside_penalty)

        # Actions: 0 = Sell / Go Flat, 1 = Hold, 2 = Buy (All-in)
        self.action_space = spaces.Discrete(3)

        # Observation: 6 market/sentiment features + 3 portfolio state features = 9 dims
        obs_dim = len(FEATURE_COLS) + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.entry_price = 0.0
        self.portfolio_value = self.initial_balance
        self.history = []

    def _get_observation(self) -> np.ndarray:
        row = self.df.iloc[self.current_step]
        current_price = float(row["Close"])

        market_features = [float(row[col]) for col in FEATURE_COLS]
        cash_ratio = self.balance / max(self.portfolio_value, 1e-8)
        position_value = self.shares_held * current_price
        position_ratio = position_value / max(self.portfolio_value, 1e-8)

        unrealized_pnl = 0.0
        if self.shares_held > 0 and self.entry_price > 0:
            unrealized_pnl = (current_price - self.entry_price) / self.entry_price

        obs = np.array(
            market_features + [cash_ratio, position_ratio, unrealized_pnl],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.entry_price = 0.0
        self.portfolio_value = self.initial_balance
        self.history = []
        return self._get_observation(), {}

    def step(self, action: int):
        current_price = float(self.df.loc[self.current_step, "Close"])
        date_str = str(self.df.loc[self.current_step, "Date"])
        prev_value = self.portfolio_value
        trade_executed = "HOLD"

        # Action 2: Buy
        if action == 2 and self.balance > 0:
            spendable = self.balance * (1.0 - self.transaction_fee_pct)
            self.shares_held = spendable / current_price
            self.entry_price = current_price
            self.balance = 0.0
            trade_executed = "BUY"

        # Action 0: Sell
        elif action == 0 and self.shares_held > 0:
            gross_proceeds = self.shares_held * current_price
            self.balance = gross_proceeds * (1.0 - self.transaction_fee_pct)
            self.shares_held = 0.0
            self.entry_price = 0.0
            trade_executed = "SELL"

        # Advance time step
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        next_price = float(self.df.loc[self.current_step, "Close"])

        self.portfolio_value = self.balance + (self.shares_held * next_price)
        step_return = (self.portfolio_value - prev_value) / max(prev_value, 1e-8)

        # Sortino-inspired risk-adjusted reward
        reward = step_return * 100.0
        if step_return < 0:
            reward *= self.downside_penalty

        self.history.append(
            {
                "date": date_str,
                "price": next_price,
                "action": trade_executed,
                "portfolio_value": round(self.portfolio_value, 2),
                "step_return": step_return,
            }
        )

        info = {
            "portfolio_value": self.portfolio_value,
            "action": trade_executed,
            "date": date_str,
        }
        return self._get_observation(), float(reward), terminated, False, info
