"""
telegram.py

Sends formatted trade signal and trade execution notifications to a
Telegram chat via the Bot HTTP API, using aiohttp for async, non-blocking
delivery. Includes retry-on-failure handling so a Telegram outage never
crashes the scanner/trader loop.
"""

from __future__ import annotations

from typing import Optional

import aiohttp

from config import settings
from strategy import Signal
from utils import format_pct, format_price, logger, retry_async


class TelegramNotifier:
    def __init__(self, cfg=settings):
        self.cfg = cfg
        self.base_url = f"https://api.telegram.org/bot{cfg.telegram_bot_token}"
        self._enabled = bool(cfg.telegram_enabled and cfg.telegram_bot_token and cfg.telegram_chat_id)
        if not self._enabled:
            logger.warning("Telegram notifications disabled (missing token/chat_id or TELEGRAM_ENABLED=false).")

    @retry_async(max_retries=3, backoff_seconds=1.5, exceptions=(aiohttp.ClientError,))
    async def _send_raw(self, text: str, parse_mode: str = "HTML") -> bool:
        if not self._enabled:
            return False

        url = f"{self.base_url}/sendMessage"
        payload = {
            "chat_id": self.cfg.telegram_chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    logger.error("Telegram API error %s: %s", resp.status, body)
                    return False
                return True

    async def send_message(self, text: str) -> bool:
        if not self._enabled:
            logger.debug("Telegram disabled; skipping message: %s", text[:80])
            return False
        try:
            return await self._send_raw(text)
        except Exception as exc:
            logger.error("Failed to send Telegram message after retries: %s", exc)
            return False

    async def send_signal(self, signal: Signal) -> bool:
        direction_emoji = "🟢" if signal.direction == "LONG" else "🔴" if signal.direction == "SHORT" else "⚪"
        text = (
            f"{direction_emoji} <b>{signal.direction} SIGNAL</b> — <b>{signal.symbol}</b>\n"
            f"Confidence: <b>{signal.confidence:.1f}/100</b>\n"
            f"Timeframe: {signal.timeframe}\n"
            f"Price: {format_price(signal.price)}\n"
            f"RSI: {signal.rsi:.1f} | ADX: {signal.adx:.1f}\n"
            f"MACD: {signal.macd:.4f} / Signal: {signal.macd_signal:.4f}\n"
            f"SuperTrend: {'UP' if signal.supertrend_direction == 1 else 'DOWN'}\n"
            f"Support: {format_price(signal.support)} | Resistance: {format_price(signal.resistance)}\n"
            f"🎯 Take Profit: {format_price(signal.take_profit)}\n"
            f"🛑 Stop Loss: {format_price(signal.stop_loss)}\n"
            f"Risk/Reward: {signal.risk_reward:.2f}"
        )
        return await self.send_message(text)

    async def send_top_signals(self, signals: list[Signal]) -> bool:
        if not signals:
            return await self.send_message("📊 Scan complete — no qualifying signals found this cycle.")

        lines = ["📊 <b>TOP SIGNALS</b>\n"]
        for i, s in enumerate(signals, 1):
            emoji = "🟢" if s.direction == "LONG" else "🔴"
            lines.append(
                f"{i}. {emoji} <b>{s.symbol}</b> {s.direction} — "
                f"Conf: {s.confidence:.1f} | RR: {s.risk_reward:.2f} | "
                f"Price: {format_price(s.price)}"
            )
        return await self.send_message("\n".join(lines))

    async def send_trade_opened(
        self, symbol: str, side: str, entry_price: float, quantity: float, mode: str
    ) -> bool:
        text = (
            f"✅ <b>TRADE OPENED</b> ({mode.upper()})\n"
            f"Symbol: {symbol}\n"
            f"Side: {side}\n"
            f"Entry: {format_price(entry_price)}\n"
            f"Quantity: {quantity}"
        )
        return await self.send_message(text)

    async def send_trade_closed(
        self, symbol: str, side: str, exit_price: float, pnl: float, pnl_pct: float, mode: str
    ) -> bool:
        emoji = "✅" if pnl >= 0 else "❌"
        text = (
            f"{emoji} <b>TRADE CLOSED</b> ({mode.upper()})\n"
            f"Symbol: {symbol}\n"
            f"Side: {side}\n"
            f"Exit: {format_price(exit_price)}\n"
            f"PnL: {pnl:+.2f} USDT ({format_pct(pnl_pct)})"
        )
        return await self.send_message(text)

    async def send_error(self, context: str, error: str) -> bool:
        text = f"⚠️ <b>ERROR</b> in {context}:\n{error}"
        return await self.send_message(text)

    async def send_startup_message(self, mode: str) -> bool:
        text = (
            f"🚀 <b>AI Crypto Trader Started</b>\n"
            f"Mode: <b>{mode.upper()}</b>\n"
            f"Scanning {self.cfg.quote_asset} perpetuals every {self.cfg.scan_interval_seconds}s"
        )
        return await self.send_message(text)


telegram_notifier = TelegramNotifier()
