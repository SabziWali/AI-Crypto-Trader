"""
indicators.py

Pure pandas/numpy implementations of all technical indicators used by
the strategy engine: EMA, RSI, MACD, ATR, ADX, VWAP, SuperTrend, and
Support & Resistance detection. No external TA library dependency is
required, keeping the project lightweight and fully transparent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_val = 100 - (100 / (1 + rs))
    rsi_val = rsi_val.fillna(50.0)
    return rsi_val


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, and histogram."""
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def true_range(df: pd.DataFrame) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close_prev = (df["high"] - df["close"].shift(1)).abs()
    low_close_prev = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder's smoothing)."""
    tr = true_range(df)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = true_range(df)
    atr_smooth = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    plus_dm_smooth = pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()
    minus_dm_smooth = pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    plus_di = 100 * (plus_dm_smooth / atr_smooth.replace(0, np.nan))
    minus_di = 100 * (minus_dm_smooth / atr_smooth.replace(0, np.nan))

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return adx_val.fillna(0.0)


def vwap(df: pd.DataFrame) -> pd.Series:
    """
    Volume Weighted Average Price, computed cumulatively over the
    provided dataframe (typical for intraday/session VWAP on the
    candles retrieved).
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cum_vol = df["volume"].cumsum().replace(0, np.nan)
    cum_vol_price = (typical_price * df["volume"]).cumsum()
    return (cum_vol_price / cum_vol).bfill().fillna(df["close"])


def supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    """
    SuperTrend indicator.
    Returns (supertrend_line, direction) where direction is 1 for
    uptrend and -1 for downtrend.
    """
    hl2 = (df["high"] + df["low"]) / 2
    atr_val = atr(df, period)

    upper_band = hl2 + multiplier * atr_val
    lower_band = hl2 - multiplier * atr_val

    final_upper = upper_band.copy()
    final_lower = lower_band.copy()
    direction = pd.Series(1, index=df.index)
    st = pd.Series(np.nan, index=df.index)

    # ATR (and therefore the bands) is NaN for the first `period` rows.
    # Find the first index where both bands are valid and start the
    # recursive calculation there, leaving earlier rows as NaN.
    valid_mask = upper_band.notna() & lower_band.notna()
    if not valid_mask.any():
        return st, direction
    start_idx = int(np.argmax(valid_mask.values))

    for i in range(start_idx + 1, len(df)):
        prev_upper = final_upper.iloc[i - 1]
        prev_lower = final_lower.iloc[i - 1]
        prev_close = df["close"].iloc[i - 1]

        if pd.isna(prev_upper) or upper_band.iloc[i] < prev_upper or prev_close > prev_upper:
            final_upper.iloc[i] = upper_band.iloc[i]
        else:
            final_upper.iloc[i] = prev_upper

        if pd.isna(prev_lower) or lower_band.iloc[i] > prev_lower or prev_close < prev_lower:
            final_lower.iloc[i] = lower_band.iloc[i]
        else:
            final_lower.iloc[i] = prev_lower

    # Bootstrap the SuperTrend line/direction at the first valid index.
    st.iloc[start_idx] = final_upper.iloc[start_idx]
    direction.iloc[start_idx] = 1

    for i in range(start_idx + 1, len(df)):
        prev_st = st.iloc[i - 1]
        close = df["close"].iloc[i]

        if prev_st == final_upper.iloc[i - 1]:
            if close <= final_upper.iloc[i]:
                st.iloc[i] = final_upper.iloc[i]
                direction.iloc[i] = -1
            else:
                st.iloc[i] = final_lower.iloc[i]
                direction.iloc[i] = 1
        else:
            if close >= final_lower.iloc[i]:
                st.iloc[i] = final_lower.iloc[i]
                direction.iloc[i] = 1
            else:
                st.iloc[i] = final_upper.iloc[i]
                direction.iloc[i] = -1

    # Backfill leading NaN rows with the first computed value/direction so
    # downstream code never has to special-case missing SuperTrend data.
    st = st.bfill()
    direction = direction.where(~direction.isna(), 1).astype(int)
    return st, direction


def support_resistance(df: pd.DataFrame, lookback: int = 50) -> tuple[float, float]:
    """
    Simple fractal-based support/resistance detection over the last
    `lookback` candles. Returns (nearest_support, nearest_resistance)
    relative to the most recent close.
    """
    window = df.tail(lookback)
    highs = window["high"]
    lows = window["low"]
    close = df["close"].iloc[-1]

    swing_highs = []
    swing_lows = []
    values_high = highs.values
    values_low = lows.values

    for i in range(2, len(window) - 2):
        if (
            values_high[i] > values_high[i - 1]
            and values_high[i] > values_high[i - 2]
            and values_high[i] > values_high[i + 1]
            and values_high[i] > values_high[i + 2]
        ):
            swing_highs.append(values_high[i])
        if (
            values_low[i] < values_low[i - 1]
            and values_low[i] < values_low[i - 2]
            and values_low[i] < values_low[i + 1]
            and values_low[i] < values_low[i + 2]
        ):
            swing_lows.append(values_low[i])

    resistances = [h for h in swing_highs if h > close]
    supports = [l for l in swing_lows if l < close]

    resistance = min(resistances) if resistances else float(highs.max())
    support = max(supports) if supports else float(lows.min())

    return float(support), float(resistance)


def compute_all_indicators(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """
    Compute the full indicator suite on an OHLCV dataframe and return
    an augmented copy. `cfg` is the Settings object (or any object with
    the matching attribute names) controlling indicator periods.
    """
    out = df.copy()
    out["ema_fast"] = ema(out["close"], cfg.ema_fast)
    out["ema_slow"] = ema(out["close"], cfg.ema_slow)
    out["ema_trend"] = ema(out["close"], cfg.ema_trend)
    out["rsi"] = rsi(out["close"], cfg.rsi_period)

    macd_line, signal_line, hist = macd(out["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist

    out["atr"] = atr(out, cfg.atr_period)
    out["adx"] = adx(out, cfg.adx_period)
    out["vwap"] = vwap(out)

    st_line, st_dir = supertrend(out, cfg.supertrend_period, cfg.supertrend_multiplier)
    out["supertrend"] = st_line
    out["supertrend_direction"] = st_dir

    return out
