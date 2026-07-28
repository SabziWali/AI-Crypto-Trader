"""
strategy.py

Combines multi-timeframe indicator data into a weighted "AI confidence
score" (0-100) and produces directional trade signals (LONG / SHORT /
NEUTRAL) complete with stop-loss / take-profit targets derived from
ATR and support/resistance levels.

The scoring model is a transparent, rule-based weighted ensemble
(not a black-box ML model) so that every point of confidence can be
explained and audited. Weights are tunable constants below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from config import settings
from indicators import compute_all_indicators, support_resistance
from utils import logger

# Component weights for the confidence score. They sum to 100.
WEIGHTS = {
    "trend_alignment": 20,   # EMA fast/slow/trend alignment
    "supertrend": 15,        # SuperTrend direction agreement
    "macd": 15,              # MACD momentum confirmation
    "rsi": 15,               # RSI positioning (not extreme against direction)
    "adx": 15,               # Trend strength
    "vwap": 10,              # Price vs VWAP
    "multi_timeframe": 10,   # Agreement across higher timeframes
}


@dataclass
class Signal:
    symbol: str
    timeframe: str
    direction: str  # "LONG", "SHORT", "NEUTRAL"
    confidence: float
    price: float
    rsi: float
    macd: float
    macd_signal: float
    adx: float
    atr: float
    ema_fast: float
    ema_slow: float
    supertrend_direction: int
    support: float
    resistance: float
    stop_loss: float
    take_profit: float
    risk_reward: float


def _score_trend_alignment(row: pd.Series) -> tuple[float, str]:
    """Score based on EMA fast/slow/trend stacking. Returns (score_fraction, bias)."""
    close = row["close"]
    if row["ema_fast"] > row["ema_slow"] > row["ema_trend"] and close > row["ema_fast"]:
        return 1.0, "LONG"
    if row["ema_fast"] < row["ema_slow"] < row["ema_trend"] and close < row["ema_fast"]:
        return 1.0, "SHORT"
    if row["ema_fast"] > row["ema_slow"]:
        return 0.5, "LONG"
    if row["ema_fast"] < row["ema_slow"]:
        return 0.5, "SHORT"
    return 0.0, "NEUTRAL"


def _score_supertrend(row: pd.Series) -> tuple[float, str]:
    if row["supertrend_direction"] == 1:
        return 1.0, "LONG"
    if row["supertrend_direction"] == -1:
        return 1.0, "SHORT"
    return 0.0, "NEUTRAL"


def _score_macd(row: pd.Series) -> tuple[float, str]:
    macd_val = row["macd"]
    signal_val = row["macd_signal"]
    hist = row["macd_hist"]
    if macd_val > signal_val and hist > 0:
        strength = min(abs(hist) / max(abs(macd_val), 1e-9), 1.0)
        return max(0.6, strength), "LONG"
    if macd_val < signal_val and hist < 0:
        strength = min(abs(hist) / max(abs(macd_val), 1e-9), 1.0)
        return max(0.6, strength), "SHORT"
    return 0.2, "NEUTRAL"


def _score_rsi(row: pd.Series, cfg) -> tuple[float, str]:
    rsi_val = row["rsi"]
    if cfg.rsi_oversold < rsi_val < 50:
        return 0.7, "LONG"
    if 50 <= rsi_val < cfg.rsi_overbought:
        return 0.7, "SHORT" if rsi_val > 55 else "LONG"
    if rsi_val <= cfg.rsi_oversold:
        return 1.0, "LONG"  # oversold bounce potential
    if rsi_val >= cfg.rsi_overbought:
        return 1.0, "SHORT"  # overbought pullback potential
    return 0.3, "NEUTRAL"


def _score_adx(row: pd.Series, cfg) -> float:
    adx_val = row["adx"]
    if adx_val >= cfg.adx_trend_threshold:
        return min(adx_val / 50.0, 1.0)
    return adx_val / cfg.adx_trend_threshold * 0.5


def _score_vwap(row: pd.Series) -> tuple[float, str]:
    close = row["close"]
    vwap_val = row["vwap"]
    if vwap_val == 0 or pd.isna(vwap_val):
        return 0.0, "NEUTRAL"
    diff_pct = (close - vwap_val) / vwap_val * 100
    if diff_pct > 0.05:
        return min(abs(diff_pct) / 2.0, 1.0), "LONG"
    if diff_pct < -0.05:
        return min(abs(diff_pct) / 2.0, 1.0), "SHORT"
    return 0.2, "NEUTRAL"


def _majority_direction(votes: list[str]) -> str:
    longs = votes.count("LONG")
    shorts = votes.count("SHORT")
    if longs > shorts:
        return "LONG"
    if shorts > longs:
        return "SHORT"
    return "NEUTRAL"


def compute_confidence_score(
    primary_df: pd.DataFrame,
    higher_tf_dfs: Dict[str, pd.DataFrame],
    cfg=settings,
) -> tuple[float, str, pd.Series]:
    """
    Compute a 0-100 confidence score and overall direction bias using the
    latest row of the primary timeframe dataframe, cross-checked against
    higher timeframe trend direction for multi-timeframe confirmation.
    """
    row = primary_df.iloc[-1]

    trend_score, trend_bias = _score_trend_alignment(row)
    st_score, st_bias = _score_supertrend(row)
    macd_score, macd_bias = _score_macd(row)
    rsi_score, rsi_bias = _score_rsi(row, cfg)
    adx_score = _score_adx(row, cfg)
    vwap_score, vwap_bias = _score_vwap(row)

    # Multi-timeframe agreement: check higher timeframe EMA trend bias
    higher_biases = []
    for tf, df in higher_tf_dfs.items():
        if df is None or df.empty:
            continue
        htf_row = df.iloc[-1]
        if htf_row["ema_fast"] > htf_row["ema_slow"]:
            higher_biases.append("LONG")
        elif htf_row["ema_fast"] < htf_row["ema_slow"]:
            higher_biases.append("SHORT")
        else:
            higher_biases.append("NEUTRAL")

    overall_bias = _majority_direction(
        [trend_bias, st_bias, macd_bias, rsi_bias, vwap_bias] + higher_biases
    )

    if higher_biases:
        mtf_agreement = higher_biases.count(overall_bias) / len(higher_biases)
    else:
        mtf_agreement = 0.5

    score = (
        trend_score * WEIGHTS["trend_alignment"]
        + st_score * WEIGHTS["supertrend"]
        + macd_score * WEIGHTS["macd"]
        + rsi_score * WEIGHTS["rsi"]
        + adx_score * WEIGHTS["adx"]
        + vwap_score * WEIGHTS["vwap"]
        + mtf_agreement * WEIGHTS["multi_timeframe"]
    )

    # Penalize if individual component biases strongly disagree with overall bias
    disagreement_penalty = 0
    for bias in [trend_bias, st_bias, macd_bias, rsi_bias, vwap_bias]:
        if bias != "NEUTRAL" and bias != overall_bias:
            disagreement_penalty += 3
    score = max(0.0, score - disagreement_penalty)
    score = min(100.0, round(score, 2))

    if overall_bias == "NEUTRAL":
        score = min(score, 40.0)

    return score, overall_bias, row


def generate_signal(
    symbol: str,
    ohlcv_by_timeframe: Dict[str, pd.DataFrame],
    cfg=settings,
) -> Optional[Signal]:
    """
    Given raw OHLCV dataframes keyed by timeframe (must include the
    primary timeframe), compute indicators for each timeframe and
    produce a final Signal object, or None if there isn't enough data.
    """
    primary_tf = cfg.primary_timeframe
    if primary_tf not in ohlcv_by_timeframe:
        logger.warning("Primary timeframe %s missing for %s", primary_tf, symbol)
        return None

    indicator_dfs: Dict[str, pd.DataFrame] = {}
    for tf, df in ohlcv_by_timeframe.items():
        if df is None or len(df) < max(cfg.ema_trend, cfg.macd_slow, cfg.adx_period) + 5:
            continue
        try:
            indicator_dfs[tf] = compute_all_indicators(df, cfg)
        except Exception as exc:
            logger.error("Indicator computation failed for %s [%s]: %s", symbol, tf, exc)

    if primary_tf not in indicator_dfs:
        return None

    primary_df = indicator_dfs[primary_tf]
    higher_tf_dfs = {tf: d for tf, d in indicator_dfs.items() if tf != primary_tf}

    confidence, direction, row = compute_confidence_score(primary_df, higher_tf_dfs, cfg)

    support, resistance = support_resistance(primary_df, cfg.sr_lookback)

    price = float(row["close"])
    atr_val = float(row["atr"]) if not pd.isna(row["atr"]) else price * 0.01

    if direction == "LONG":
        stop_loss = min(price - atr_val * cfg.stop_loss_atr_multiplier, support)
        take_profit = max(price + atr_val * cfg.take_profit_atr_multiplier, resistance)
        stop_loss = price - atr_val * cfg.stop_loss_atr_multiplier if stop_loss <= 0 else stop_loss
    elif direction == "SHORT":
        stop_loss = max(price + atr_val * cfg.stop_loss_atr_multiplier, resistance)
        take_profit = min(price - atr_val * cfg.take_profit_atr_multiplier, support)
        take_profit = price - atr_val * cfg.take_profit_atr_multiplier if take_profit <= 0 else take_profit
    else:
        stop_loss = price - atr_val * cfg.stop_loss_atr_multiplier
        take_profit = price + atr_val * cfg.take_profit_atr_multiplier

    risk = abs(price - stop_loss)
    reward = abs(take_profit - price)
    risk_reward = round(reward / risk, 2) if risk > 0 else 0.0

    return Signal(
        symbol=symbol,
        timeframe=primary_tf,
        direction=direction,
        confidence=confidence,
        price=price,
        rsi=float(row["rsi"]),
        macd=float(row["macd"]),
        macd_signal=float(row["macd_signal"]),
        adx=float(row["adx"]),
        atr=atr_val,
        ema_fast=float(row["ema_fast"]),
        ema_slow=float(row["ema_slow"]),
        supertrend_direction=int(row["supertrend_direction"]),
        support=support,
        resistance=resistance,
        stop_loss=round(stop_loss, 8),
        take_profit=round(take_profit, 8),
        risk_reward=risk_reward,
    )


def rank_signals(signals: list[Signal], cfg=settings) -> list[Signal]:
    """Filter neutral/low-confidence/low-RR signals and return top-N by confidence."""
    filtered = [
        s
        for s in signals
        if s.direction != "NEUTRAL"
        and s.confidence >= cfg.min_confidence_score
        and s.risk_reward >= cfg.min_risk_reward_ratio
    ]
    filtered.sort(key=lambda s: s.confidence, reverse=True)
    return filtered[: cfg.top_n_signals]
