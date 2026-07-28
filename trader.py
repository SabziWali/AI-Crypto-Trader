"""
trader.py

Trade execution engine supporting two modes:
  - Paper Trading (default, safe): simulates fills, tracks a virtual
    balance and open positions purely in the local SQLite database.
  - Live Trading (disabled by default): places real orders on Binance
    Futures via ccxt. Requires LIVE_TRADING=true AND valid API keys
    in the environment. Even then, every trade still passes through
    the RiskManager validation pipeline before submission.

Both modes share the same position-monitoring logic (checking open
positions against current price for stop-loss / take-profit hits).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional

import ccxt.async_support as ccxt_async

from config import settings
from database import TradeRecord, append_trade_csv, db
from risk import risk_manager
from scanner import Scanner
from strategy import Signal
from telegram import telegram_notifier
from utils import logger, retry_async


@dataclass
class OpenPosition:
    trade_id: int
    symbol: str
    side: str
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    leverage: int


class PaperAccount:
    """Tracks a simulated trading account balance in memory + DB snapshots."""

    def __init__(self, starting_balance: float):
        self.balance = starting_balance
        self.starting_balance = starting_balance

    def apply_pnl(self, pnl: float) -> None:
        self.balance += pnl

    @property
    def equity(self) -> float:
        return self.balance


class Trader:
    def __init__(self, scanner: Scanner, cfg=settings):
        self.cfg = cfg
        self.scanner = scanner
        self.mode = "live" if cfg.is_live_trading_allowed() else "paper"
        self.paper_account = PaperAccount(cfg.paper_trading_balance)
        self._open_positions: dict[str, OpenPosition] = {}

        if cfg.live_trading and not cfg.is_live_trading_allowed():
            logger.warning(
                "LIVE_TRADING=true was set but API credentials are missing/invalid. "
                "Falling back to PAPER TRADING mode for safety."
            )

        logger.info("Trader initialized in %s mode.", self.mode.upper())

    # ------------------------------------------------------------------ #
    # Account state
    # ------------------------------------------------------------------ #
    @retry_async(exceptions=(ccxt_async.NetworkError, ccxt_async.ExchangeNotAvailable))
    async def get_live_balance(self) -> float:
        balance = await self.scanner.exchange.fetch_balance()
        usdt = balance.get("total", {}).get(self.cfg.quote_asset, 0.0)
        return float(usdt or 0.0)

    async def get_account_balance(self) -> float:
        if self.mode == "live":
            try:
                return await self.get_live_balance()
            except Exception as exc:
                logger.error("Failed to fetch live balance, falling back to last known paper balance: %s", exc)
                return self.paper_account.balance
        return self.paper_account.balance

    # ------------------------------------------------------------------ #
    # Trade entry
    # ------------------------------------------------------------------ #
    async def evaluate_and_open(self, signal: Signal) -> Optional[OpenPosition]:
        if signal.symbol in self._open_positions:
            logger.debug("Already have an open position on %s, skipping.", signal.symbol)
            return None

        account_balance = await self.get_account_balance()

        valid, reason = risk_manager.validate_trade(
            account_balance, signal.price, signal.stop_loss, signal.take_profit
        )
        if not valid:
            logger.info("Trade rejected for %s: %s", signal.symbol, reason)
            return None

        sizing = risk_manager.calculate_position_size(
            account_balance, signal.price, signal.stop_loss, self.cfg.default_leverage
        )
        if not sizing.allowed:
            logger.info("Position sizing rejected for %s: %s", signal.symbol, sizing.reason)
            return None

        side = "buy" if signal.direction == "LONG" else "sell"

        if self.mode == "live":
            position = await self._open_live_position(signal, sizing.quantity, side)
        else:
            position = await self._open_paper_position(signal, sizing.quantity, side)

        return position

    async def _open_paper_position(self, signal: Signal, quantity: float, side: str) -> OpenPosition:
        trade = TradeRecord(
            symbol=signal.symbol,
            side=signal.direction,
            entry_price=signal.price,
            quantity=quantity,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            leverage=self.cfg.default_leverage,
            mode="paper",
            status="open",
            confidence=signal.confidence,
        )
        trade_id = db.insert_trade(trade)
        append_trade_csv(trade)

        position = OpenPosition(
            trade_id=trade_id,
            symbol=signal.symbol,
            side=signal.direction,
            entry_price=signal.price,
            quantity=quantity,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            leverage=self.cfg.default_leverage,
        )
        self._open_positions[signal.symbol] = position
        logger.info(
            "[PAPER] Opened %s %s qty=%s @ %s (SL=%s TP=%s)",
            signal.direction, signal.symbol, quantity, signal.price, signal.stop_loss, signal.take_profit,
        )
        await telegram_notifier.send_trade_opened(
            signal.symbol, signal.direction, signal.price, quantity, "paper"
        )
        return position

    @retry_async(exceptions=(ccxt_async.NetworkError, ccxt_async.ExchangeNotAvailable))
    async def _place_live_order(self, symbol: str, side: str, quantity: float) -> dict:
        return await self.scanner.exchange.create_order(
            symbol=symbol, type="market", side=side, amount=quantity
        )

    async def _open_live_position(self, signal: Signal, quantity: float, side: str) -> Optional[OpenPosition]:
        try:
            await self.scanner.exchange.set_leverage(self.cfg.default_leverage, signal.symbol)
        except Exception as exc:
            logger.warning("Could not set leverage for %s: %s", signal.symbol, exc)

        try:
            order = await self._place_live_order(signal.symbol, side, quantity)
        except Exception as exc:
            logger.error("LIVE order failed for %s: %s", signal.symbol, exc)
            await telegram_notifier.send_error(f"Live order for {signal.symbol}", str(exc))
            return None

        filled_price = float(order.get("average") or order.get("price") or signal.price)

        trade = TradeRecord(
            symbol=signal.symbol,
            side=signal.direction,
            entry_price=filled_price,
            quantity=quantity,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            leverage=self.cfg.default_leverage,
            mode="live",
            status="open",
            confidence=signal.confidence,
        )
        trade_id = db.insert_trade(trade)
        append_trade_csv(trade)

        position = OpenPosition(
            trade_id=trade_id,
            symbol=signal.symbol,
            side=signal.direction,
            entry_price=filled_price,
            quantity=quantity,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            leverage=self.cfg.default_leverage,
        )
        self._open_positions[signal.symbol] = position
        logger.info(
            "[LIVE] Opened %s %s qty=%s @ %s (SL=%s TP=%s)",
            signal.direction, signal.symbol, quantity, filled_price, signal.stop_loss, signal.take_profit,
        )
        await telegram_notifier.send_trade_opened(signal.symbol, signal.direction, filled_price, quantity, "live")
        return position

    # ------------------------------------------------------------------ #
    # Position monitoring / exit
    # ------------------------------------------------------------------ #
    def _calc_pnl(self, position: OpenPosition, exit_price: float) -> tuple[float, float]:
        if position.side == "LONG":
            pnl = (exit_price - position.entry_price) * position.quantity
        else:
            pnl = (position.entry_price - exit_price) * position.quantity
        pnl_pct = (pnl / (position.entry_price * position.quantity)) * 100 if position.quantity else 0.0
        return round(pnl, 4), round(pnl_pct, 4)

    async def _close_position(self, position: OpenPosition, exit_price: float, status: str) -> None:
        pnl, pnl_pct = self._calc_pnl(position, exit_price)

        if self.mode == "live":
            close_side = "sell" if position.side == "LONG" else "buy"
            try:
                await self._place_live_order(position.symbol, close_side, position.quantity)
            except Exception as exc:
                logger.error("Failed to close LIVE position %s: %s", position.symbol, exc)
                await telegram_notifier.send_error(f"Closing {position.symbol}", str(exc))
                return
        else:
            self.paper_account.apply_pnl(pnl)

        db.close_trade(position.trade_id, exit_price, pnl, pnl_pct, status)
        self._open_positions.pop(position.symbol, None)

        logger.info(
            "[%s] Closed %s %s @ %s | PnL=%.2f (%.2f%%) | status=%s",
            self.mode.upper(), position.side, position.symbol, exit_price, pnl, pnl_pct, status,
        )
        await telegram_notifier.send_trade_closed(
            position.symbol, position.side, exit_price, pnl, pnl_pct, self.mode
        )

    async def monitor_positions(self) -> None:
        """Check every open position's current price against SL/TP and close if triggered."""
        if not self._open_positions:
            return

        symbols = list(self._open_positions.keys())
        tickers = await asyncio.gather(
            *[self.scanner.fetch_ticker(sym) for sym in symbols], return_exceptions=True
        )

        for symbol, ticker in zip(symbols, tickers):
            if isinstance(ticker, Exception) or ticker is None:
                continue
            position = self._open_positions.get(symbol)
            if not position:
                continue

            last_price = float(ticker.get("last") or ticker.get("close") or 0.0)
            if last_price <= 0:
                continue

            if position.side == "LONG":
                if last_price <= position.stop_loss:
                    await self._close_position(position, last_price, "closed_loss")
                elif last_price >= position.take_profit:
                    await self._close_position(position, last_price, "closed_win")
            else:  # SHORT
                if last_price >= position.stop_loss:
                    await self._close_position(position, last_price, "closed_loss")
                elif last_price <= position.take_profit:
                    await self._close_position(position, last_price, "closed_win")

    async def record_equity_snapshot(self) -> None:
        balance = await self.get_account_balance()
        equity = balance  # simplified: unrealized PnL of open positions not marked-to-market here
        db.record_equity_snapshot(balance, equity, len(self._open_positions))

    def load_open_positions_from_db(self) -> None:
        rows = db.get_open_trades()
        for row in rows:
            self._open_positions[row["symbol"]] = OpenPosition(
                trade_id=row["id"],
                symbol=row["symbol"],
                side=row["side"],
                entry_price=row["entry_price"],
                quantity=row["quantity"],
                stop_loss=row["stop_loss"],
                take_profit=row["take_profit"],
                leverage=row["leverage"],
            )
        if rows:
            logger.info("Restored %s open position(s) from database.", len(rows))
