"""
scanner.py

Async scanner that connects to Binance Futures (via ccxt.async_support),
discovers all active USDT-margined perpetual swap markets, and fetches
multi-timeframe OHLCV data concurrently (bounded by a semaphore to
respect exchange rate limits). Includes automatic retry with
exponential backoff on network / rate-limit errors.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

import ccxt.async_support as ccxt_async
import pandas as pd

from config import settings
from utils import RateLimiter, logger, retry_async


class Scanner:
    def __init__(self, cfg=settings):
        self.cfg = cfg
        self.exchange: Optional[ccxt_async.Exchange] = None
        self._rate_limiter = RateLimiter(cfg.concurrent_requests)
        self._markets_cache: Dict[str, dict] = {}

    async def connect(self) -> None:
        exchange_config = {
            "enableRateLimit": True,
            "timeout": self.cfg.request_timeout_ms,
            "options": {"defaultType": self.cfg.market_type},
        }
        if self.cfg.binance_api_key and self.cfg.binance_api_secret:
            exchange_config["apiKey"] = self.cfg.binance_api_key
            exchange_config["secret"] = self.cfg.binance_api_secret

        self.exchange = ccxt_async.binance(exchange_config)
        if self.cfg.use_testnet:
            self.exchange.set_sandbox_mode(True)
            logger.info("Connected to Binance Futures TESTNET.")
        else:
            logger.info("Connected to Binance Futures MAINNET (data/read-only unless live trading enabled).")

        await self._load_markets()

    @retry_async(exceptions=(ccxt_async.NetworkError, ccxt_async.ExchangeNotAvailable, ccxt_async.RequestTimeout))
    async def _load_markets(self) -> None:
        markets = await self.exchange.load_markets()
        self._markets_cache = markets
        logger.info("Loaded %s markets from Binance Futures.", len(markets))

    def get_usdt_perpetual_symbols(self) -> List[str]:
        """Return all active USDT-margined perpetual swap symbols, excluding configured exclusions."""
        symbols = []
        for symbol, market in self._markets_cache.items():
            if not market.get("active", True):
                continue
            if market.get("quote") != self.cfg.quote_asset:
                continue
            is_swap = market.get("swap", False) or market.get("type") == "swap"
            is_linear = market.get("linear", True)
            if not (is_swap and is_linear):
                continue
            base = market.get("base", "")
            if symbol in self.cfg.excluded_symbols or base in self.cfg.excluded_symbols:
                continue
            symbols.append(symbol)
        symbols.sort()
        return symbols

    @retry_async(exceptions=(ccxt_async.NetworkError, ccxt_async.ExchangeNotAvailable, ccxt_async.RequestTimeout, ccxt_async.DDoSProtection))
    async def _fetch_ohlcv_raw(self, symbol: str, timeframe: str, limit: int) -> list:
        return await self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    async def fetch_ohlcv_df(self, symbol: str, timeframe: str, limit: Optional[int] = None) -> Optional[pd.DataFrame]:
        limit = limit or self.cfg.ohlcv_limit
        async with self._rate_limiter:
            try:
                raw = await self._fetch_ohlcv_raw(symbol, timeframe, limit)
            except Exception as exc:
                logger.error("Failed to fetch OHLCV for %s [%s]: %s", symbol, timeframe, exc)
                return None

        if not raw or len(raw) < 10:
            return None

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp")
        return df

    async def fetch_multi_timeframe(self, symbol: str) -> Dict[str, pd.DataFrame]:
        """Fetch OHLCV for every configured timeframe concurrently for a single symbol."""
        results: Dict[str, pd.DataFrame] = {}
        tasks = {
            tf: asyncio.create_task(self.fetch_ohlcv_df(symbol, tf)) for tf in self.cfg.timeframes
        }
        for tf, task in tasks.items():
            df = await task
            if df is not None:
                results[tf] = df
        return results

    async def fetch_ticker(self, symbol: str) -> Optional[dict]:
        async with self._rate_limiter:
            try:
                return await self.exchange.fetch_ticker(symbol)
            except Exception as exc:
                logger.error("Failed to fetch ticker for %s: %s", symbol, exc)
                return None

    async def scan_all_symbols(self) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Fetch multi-timeframe OHLCV for all USDT perpetual symbols,
        processing in batches to control concurrency and memory use.
        Returns a mapping of symbol -> {timeframe: dataframe}.
        """
        symbols = self.get_usdt_perpetual_symbols()
        logger.info("Scanning %s USDT perpetual symbols...", len(symbols))

        all_data: Dict[str, Dict[str, pd.DataFrame]] = {}
        batch_size = self.cfg.max_symbols_per_batch

        for i in range(0, len(symbols), batch_size):
            batch = symbols[i : i + batch_size]
            tasks = [self.fetch_multi_timeframe(sym) for sym in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for sym, res in zip(batch, results):
                if isinstance(res, Exception):
                    logger.error("Error scanning %s: %s", sym, res)
                    continue
                if res:
                    all_data[sym] = res
            logger.info("Processed batch %s-%s of %s symbols", i + 1, min(i + batch_size, len(symbols)), len(symbols))

        return all_data

    async def close(self) -> None:
        if self.exchange:
            await self.exchange.close()
            logger.info("Exchange connection closed.")


async def create_connected_scanner(cfg=settings) -> Scanner:
    scanner = Scanner(cfg)
    await scanner.connect()
    return scanner
