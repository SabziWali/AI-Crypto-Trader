"""
backtest.py

A vectorized-ish, bar-by-bar backtesting engine that replays historical
OHLCV data through the same strategy/indicator logic used live, so
backtest results are representative of the actual live strategy. Only
a single symbol/timeframe is tested at a time (multi-timeframe context
is approximated using resampled higher-timeframe data derived from the
same primary series).

Run directly: `python backtest.py`
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pandas as pd

from config import settings
from indicators import compute_all_indicators, support_resistance
from scanner import Scanner
from strategy import compute_confidence_score
from utils import logger


@dataclass
class BacktestTrade:
    side: str
    entry_index: int
    entry_price: float
    exit_index: int = -1
    exit_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    status: str = "open"


@dataclass
class BacktestResult:
    symbol: str
    timeframe: str
    trades: list = field(default_factory=list)
    final_balance: float = 0.0
    starting_balance: float = 0.0

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def win_trades(self) -> int:
        return sum(1 for t in self.trades if t.pnl > 0)

    @property
    def loss_trades(self) -> int:
        return sum(1 for t in self.trades if t.pnl <= 0)

    @property
    def win_rate(self) -> float:
        return (self.win_trades / self.total_trades * 100) if self.total_trades else 0.0

    @property
    def total_return_pct(self) -> float:
        if self.starting_balance == 0:
            return 0.0
        return (self.final_balance - self.starting_balance) / self.starting_balance * 100

    @property
    def max_drawdown_pct(self) -> float:
        equity_curve = [self.starting_balance]
        bal = self.starting_balance
        for t in self.trades:
            bal += t.pnl
            equity_curve.append(bal)
        peak = equity_curve[0]
        max_dd = 0.0
        for val in equity_curve:
            peak = max(peak, val)
            dd = (peak - val) / peak * 100 if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    @property
    def profit_factor(self) -> float:
        gross_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        return (gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

    def summary(self) -> str:
        return (
            f"\n{'=' * 55}\n"
            f"BACKTEST RESULTS — {self.symbol} [{self.timeframe}]\n"
            f"{'=' * 55}\n"
            f"Starting Balance:  {self.starting_balance:,.2f} USDT\n"
            f"Final Balance:     {self.final_balance:,.2f} USDT\n"
            f"Total Return:      {self.total_return_pct:+.2f}%\n"
            f"Total Trades:      {self.total_trades}\n"
            f"Wins / Losses:     {self.win_trades} / {self.loss_trades}\n"
            f"Win Rate:          {self.win_rate:.2f}%\n"
            f"Profit Factor:     {self.profit_factor:.2f}\n"
            f"Max Drawdown:      {self.max_drawdown_pct:.2f}%\n"
            f"{'=' * 55}\n"
        )


def _resample_higher_tf(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    ohlc = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    return df.resample(rule).agg(ohlc).dropna()


class Backtester:
    def __init__(self, cfg=settings):
        self.cfg = cfg

    def run(self, df: pd.DataFrame, symbol: str, timeframe: str) -> BacktestResult:
        cfg = self.cfg
        min_bars = max(cfg.ema_trend, cfg.macd_slow, cfg.adx_period) + 10
        if len(df) < min_bars:
            raise ValueError(f"Not enough data for backtest: need at least {min_bars} bars, got {len(df)}")

        indicator_df = compute_all_indicators(df, cfg)
        higher_df = _resample_higher_tf(df, "4h")
        higher_indicator_df = compute_all_indicators(higher_df, cfg) if len(higher_df) > min_bars else None

        balance = cfg.backtest_initial_balance
        result = BacktestResult(symbol=symbol, timeframe=timeframe, starting_balance=balance)

        open_trade: BacktestTrade | None = None
        fee_pct = cfg.backtest_fee_pct / 100.0

        for i in range(min_bars, len(indicator_df)):
            window = indicator_df.iloc[: i + 1]
            row = window.iloc[-1]
            price = float(row["close"])

            higher_tf_dict = {}
            if higher_indicator_df is not None:
                ts = window.index[-1]
                higher_window = higher_indicator_df[higher_indicator_df.index <= ts]
                if len(higher_window) > 5:
                    higher_tf_dict["4h"] = higher_window

            # Check exits first if a position is open
            if open_trade is not None:
                hit_sl = (
                    price <= open_trade.stop_loss if open_trade.side == "LONG" else price >= open_trade.stop_loss
                )
                hit_tp = (
                    price >= open_trade.take_profit if open_trade.side == "LONG" else price <= open_trade.take_profit
                )
                if hit_sl or hit_tp:
                    exit_price = open_trade.stop_loss if hit_sl else open_trade.take_profit
                    direction = 1 if open_trade.side == "LONG" else -1
                    gross_pnl = (exit_price - open_trade.entry_price) * direction
                    fee = (open_trade.entry_price + exit_price) * fee_pct
                    pnl = gross_pnl - fee
                    open_trade.exit_index = i
                    open_trade.exit_price = exit_price
                    open_trade.pnl = pnl
                    open_trade.pnl_pct = pnl / open_trade.entry_price * 100
                    open_trade.status = "closed_win" if pnl > 0 else "closed_loss"
                    balance += pnl
                    result.trades.append(open_trade)
                    open_trade = None
                continue  # one position at a time in this simplified engine

            try:
                confidence, direction, _ = compute_confidence_score(window, higher_tf_dict, cfg)
            except Exception as exc:
                logger.debug("Backtest scoring error at bar %s: %s", i, exc)
                continue

            if direction == "NEUTRAL" or confidence < cfg.min_confidence_score:
                continue

            support, resistance = support_resistance(window, cfg.sr_lookback)
            atr_val = float(row["atr"]) if not pd.isna(row["atr"]) else price * 0.01

            if direction == "LONG":
                stop_loss = price - atr_val * cfg.stop_loss_atr_multiplier
                take_profit = price + atr_val * cfg.take_profit_atr_multiplier
            else:
                stop_loss = price + atr_val * cfg.stop_loss_atr_multiplier
                take_profit = price - atr_val * cfg.take_profit_atr_multiplier

            risk = abs(price - stop_loss)
            reward = abs(take_profit - price)
            if risk <= 0 or reward / risk < cfg.min_risk_reward_ratio:
                continue

            open_trade = BacktestTrade(
                side=direction,
                entry_index=i,
                entry_price=price,
                stop_loss=stop_loss,
                take_profit=take_profit,
            )

        result.final_balance = balance
        return result


async def _fetch_backtest_data() -> pd.DataFrame:
    scanner = Scanner(settings)
    await scanner.connect()
    try:
        df = await scanner.fetch_ohlcv_df(
            settings.backtest_symbol, settings.backtest_timeframe, settings.backtest_limit
        )
    finally:
        await scanner.close()
    if df is None:
        raise RuntimeError("Failed to fetch backtest data from exchange.")
    return df


def run_backtest_cli() -> None:
    logger.info(
        "Starting backtest for %s [%s] with %s bars...",
        settings.backtest_symbol,
        settings.backtest_timeframe,
        settings.backtest_limit,
    )
    df = asyncio.run(_fetch_backtest_data())
    backtester = Backtester(settings)
    result = backtester.run(df, settings.backtest_symbol, settings.backtest_timeframe)
    print(result.summary())


if __name__ == "__main__":
    run_backtest_cli()
