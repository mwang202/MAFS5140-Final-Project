import pandas as pd
import numpy as np


class Strategy:
    def __init__(self):
        self.price_history = []
        self.volume_history = []

        # 5-minute bars: 78 bars per trading day
        self.bars_per_day = 78

        # Rebalance once per day
        self.rebalance_freq = self.bars_per_day

        # Lookback windows
        self.short_window = 1 * self.bars_per_day      # 1 day momentum
        self.mid_window = 3 * self.bars_per_day        # 3 day momentum
        self.vol_window = 3 * self.bars_per_day        # 3 day volatility

        # Portfolio settings
        self.top_k = 8
        self.max_exposure = 0.95
        self.min_exposure = 0.35

        self.step_count = 0
        self.last_weights = None

    def step(self, current_market_data: pd.DataFrame) -> pd.Series:
        self.step_count += 1

        if "close" not in current_market_data.columns:
            raise ValueError("current_market_data must contain a 'close' column.")

        prices = current_market_data["close"].astype(float).replace([np.inf, -np.inf], np.nan)
        tickers = prices.index

        if "volume" in current_market_data.columns:
            volumes = current_market_data["volume"].astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            volumes = pd.Series(1.0, index=tickers)

        self.price_history.append(prices)
        self.volume_history.append(volumes)

        # Initial empty weights
        weights = pd.Series(0.0, index=tickers)

        # Not enough data: hold SPY/QQQ defensively if available
        if len(self.price_history) < self.bars_per_day:
            defensive = [t for t in ["SPY", "QQQ"] if t in tickers and pd.notna(prices[t])]
            if len(defensive) > 0:
                weights.loc[defensive] = 0.45 / len(defensive)
            self.last_weights = weights.clip(lower=0)
            return self._normalize(self.last_weights)

        # Hold previous weights between rebalance dates
        if self.last_weights is not None and self.step_count % self.rebalance_freq != 0:
            return self._normalize(self.last_weights.reindex(tickers).fillna(0.0))

        price_df = pd.DataFrame(self.price_history).dropna(axis=1, how="any")
        volume_df = pd.DataFrame(self.volume_history).reindex(columns=price_df.columns).fillna(0)

        if price_df.shape[0] < self.bars_per_day or price_df.shape[1] == 0:
            self.last_weights = weights
            return weights

        current_tickers = price_df.columns

        # Use adaptive lookbacks so the strategy works even with short test data
        short_lb = min(self.short_window, price_df.shape[0] - 1)
        mid_lb = min(self.mid_window, price_df.shape[0] - 1)
        vol_lb = min(self.vol_window, price_df.shape[0] - 1)

        # Momentum
        mom_short = price_df.iloc[-1] / price_df.iloc[-short_lb] - 1
        mom_mid = price_df.iloc[-1] / price_df.iloc[-mid_lb] - 1

        # Volatility
        returns = price_df.pct_change().tail(vol_lb)
        vol = returns.std().replace(0, np.nan)

        # Liquidity filter
        avg_volume = volume_df.tail(self.bars_per_day).mean()
        liquid_names = avg_volume.sort_values(ascending=False).head(150).index

        universe = [t for t in liquid_names if t in current_tickers]

        # Remove extremely bad or invalid names
        score_data = pd.DataFrame({
            "mom_short": mom_short,
            "mom_mid": mom_mid,
            "vol": vol,
            "volume": avg_volume
        }).loc[universe]

        score_data = score_data.replace([np.inf, -np.inf], np.nan).dropna()

        if score_data.empty:
            self.last_weights = weights
            return weights

        # Risk-adjusted momentum score
        score_data["score"] = (
            0.65 * score_data["mom_mid"] +
            0.35 * score_data["mom_short"]
        ) / score_data["vol"]

        # Avoid buying names with negative medium-term momentum
        score_data = score_data[score_data["mom_mid"] > 0]

        if score_data.empty:
            defensive = [t for t in ["SPY", "QQQ"] if t in tickers and pd.notna(prices[t])]
            if len(defensive) > 0:
                weights.loc[defensive] = self.min_exposure / len(defensive)
            self.last_weights = weights
            return self._normalize(self.last_weights)

        selected = score_data.sort_values("score", ascending=False).head(self.top_k)

        # Market regime filter using SPY if available
        exposure = self.max_exposure

        if "SPY" in price_df.columns and price_df.shape[0] > self.bars_per_day:
            spy_mom = price_df["SPY"].iloc[-1] / price_df["SPY"].iloc[-self.bars_per_day] - 1

            if spy_mom < -0.01:
                exposure = 0.45
            elif spy_mom < 0:
                exposure = 0.70
            else:
                exposure = self.max_exposure

        # Inverse volatility weighting
        inv_vol = 1 / selected["vol"]
        inv_vol = inv_vol.replace([np.inf, -np.inf], np.nan).dropna()

        if inv_vol.empty:
            self.last_weights = weights
            return weights

        raw_weights = inv_vol / inv_vol.sum()
        selected_weights = raw_weights * exposure

        weights.loc[selected_weights.index] = selected_weights

        # Final safety check
        weights = self._normalize(weights)
        self.last_weights = weights

        return weights

    def _normalize(self, weights: pd.Series) -> pd.Series:
        """
        Ensures:
        1. No short selling: weights >= 0
        2. No leverage: sum(weights) <= 1
        3. Remaining part is cash
        """
        weights = weights.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        weights = weights.clip(lower=0.0)

        total = weights.sum()

        if total > 1.0:
            weights = weights / total

        return weights