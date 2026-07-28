"""
main.py

Entry point for the AI Crypto Scanner + Auto Trader.

Orchestrates the full pipeline on a repeating async loop:
  1. Scan all Binance USDT-perpetual futures markets (multi-timeframe OHLCV).
  2. Run the strategy engine to score every symbol (0-100 AI confidence).
  3. Rank and select the Top-N signals.
  4. Persist signals to SQLite + CSV.
  5. Send Telegram notifications for the top signals.
  6. Evaluate signals for trade entry (paper by default; live only if
     explicitly enabled and credentials are valid), subject to full
     risk-management validation.
  7. Monitor existing open positions for stop-loss / take-profit exits.
  8. Sleep until the next scan interval, with robust error handling so
     a single failure never crashes the whole process.
"""

from __future__ import annotations

import asyncio
import signal
import sys

from config import settings
from database import SignalRecord, append_signal_csv, db
from scanner import Scanner
from strategy import generate_signal, rank_signals
from telegram import telegram_notifier
from trader import Trader
from utils import logger


class Application:
    def __init__(self):
        self.cfg = settings
        self.scanner: Scanner | None = None
        self.trader: Trader | None = None
        self._shutdown_event = asyncio.Event()

    async def startup(self) -> None:
        logger.info("=" * 60)
        logger.info("AI Crypto Scanner + Auto Trader — starting up")
        logger.info("=" * 60)

        self.scanner = Scanner(self.cfg)
        await self.scanner.connect()

        self.trader = Trader(self.scanner, self.cfg)
        self.trader.load_open_positions_from_db()

        mode = self.trader.mode
        if mode == "live":
            logger.warning(
                "!!! LIVE TRADING IS ACTIVE !!! Real orders will be placed on Binance Futures."
            )
        else:
            logger.info("Running in PAPER TRADING mode. No real orders will be placed.")

        await telegram_notifier.send_startup_message(mode)

    async def shutdown(self) -> None:
        logger.info("Shutting down gracefully...")
        if self.scanner:
            await self.scanner.close()
        db.close()
        logger.info("Shutdown complete.")

    async def run_scan_cycle(self) -> None:
        try:
            logger.info("--- Starting scan cycle ---")
            market_data = await self.scanner.scan_all_symbols()

            signals = []
            for symbol, tf_data in market_data.items():
                try:
                    signal = generate_signal(symbol, tf_data, self.cfg)
                    if signal:
                        signals.append(signal)
                except Exception as exc:
                    logger.error("Signal generation failed for %s: %s", symbol, exc)

            top_signals = rank_signals(signals, self.cfg)
            logger.info(
                "Scan complete: %s symbols analyzed, %s qualifying signals, top %s selected.",
                len(market_data), len(signals), len(top_signals),
            )

            for signal in top_signals:
                record = SignalRecord(
                    symbol=signal.symbol,
                    timeframe=signal.timeframe,
                    direction=signal.direction,
                    confidence=signal.confidence,
                    price=signal.price,
                    rsi=signal.rsi,
                    macd=signal.macd,
                    macd_signal=signal.macd_signal,
                    adx=signal.adx,
                    atr=signal.atr,
                    ema_fast=signal.ema_fast,
                    ema_slow=signal.ema_slow,
                    supertrend_direction=signal.supertrend_direction,
                    support=signal.support,
                    resistance=signal.resistance,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    risk_reward=signal.risk_reward,
                )
                db.insert_signal(record)
                append_signal_csv(record)

            await telegram_notifier.send_top_signals(top_signals)

            for signal in top_signals:
                try:
                    await self.trader.evaluate_and_open(signal)
                except Exception as exc:
                    logger.error("Trade evaluation failed for %s: %s", signal.symbol, exc)

            await self.trader.monitor_positions()
            await self.trader.record_equity_snapshot()

        except Exception as exc:
            logger.exception("Unhandled error during scan cycle: %s", exc)
            await telegram_notifier.send_error("scan cycle", str(exc))

    async def position_monitor_loop(self, interval_seconds: int = 30) -> None:
        """Runs more frequently than the full scan to react quickly to SL/TP hits."""
        while not self._shutdown_event.is_set():
            try:
                await self.trader.monitor_positions()
            except Exception as exc:
                logger.error("Error monitoring positions: %s", exc)
            try:
                await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval_seconds)
            except asyncio.TimeoutError:
                pass

    async def main_loop(self) -> None:
        await self.startup()

        monitor_task = asyncio.create_task(self.position_monitor_loop())

        try:
            while not self._shutdown_event.is_set():
                await self.run_scan_cycle()
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(), timeout=self.cfg.scan_interval_seconds
                    )
                except asyncio.TimeoutError:
                    pass
        finally:
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass
            await self.shutdown()

    def request_shutdown(self) -> None:
        logger.info("Shutdown requested.")
        self._shutdown_event.set()


async def run() -> None:
    app = Application()

    loop = asyncio.get_running_loop()
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, app.request_shutdown)

    await app.main_loop()


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("Interrupted by user. Exiting.")
