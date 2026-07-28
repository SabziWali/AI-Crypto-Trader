"""
config.py

Central configuration module for the AI Crypto Scanner + Auto Trader.
Loads all settings from environment variables (.env file) with sane
defaults, and exposes a single `settings` object used throughout the
project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

# Load environment variables from a .env file if present.
load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _get_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _get_list(name: str, default: List[str]) -> List[str]:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return [item.strip() for item in val.split(",") if item.strip()]


@dataclass
class Settings:
    # --- Exchange / API credentials -----------------------------------
    binance_api_key: str = field(default_factory=lambda: os.getenv("BINANCE_API_KEY", ""))
    binance_api_secret: str = field(default_factory=lambda: os.getenv("BINANCE_API_SECRET", ""))
    use_testnet: bool = field(default_factory=lambda: _get_bool("USE_TESTNET", True))

    # --- Telegram --------------------------------------------------------
    telegram_bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    telegram_chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))
    telegram_enabled: bool = field(default_factory=lambda: _get_bool("TELEGRAM_ENABLED", True))

    # --- Trading mode ------------------------------------------------------
    # Live trading is disabled by default for safety. Must be explicitly
    # enabled via LIVE_TRADING=true in the environment AND confirmed by
    # the presence of valid API keys.
    live_trading: bool = field(default_factory=lambda: _get_bool("LIVE_TRADING", False))
    paper_trading_balance: float = field(default_factory=lambda: _get_float("PAPER_BALANCE", 10000.0))

    # --- Market scanning ----------------------------------------------------
    quote_asset: str = field(default_factory=lambda: os.getenv("QUOTE_ASSET", "USDT"))
    market_type: str = field(default_factory=lambda: os.getenv("MARKET_TYPE", "future"))
    scan_interval_seconds: int = field(default_factory=lambda: _get_int("SCAN_INTERVAL_SECONDS", 300))
    timeframes: List[str] = field(default_factory=lambda: _get_list("TIMEFRAMES", ["15m", "1h", "4h"]))
    primary_timeframe: str = field(default_factory=lambda: os.getenv("PRIMARY_TIMEFRAME", "15m"))
    ohlcv_limit: int = field(default_factory=lambda: _get_int("OHLCV_LIMIT", 300))
    top_n_signals: int = field(default_factory=lambda: _get_int("TOP_N_SIGNALS", 10))
    min_confidence_score: float = field(default_factory=lambda: _get_float("MIN_CONFIDENCE_SCORE", 60.0))
    max_symbols_per_batch: int = field(default_factory=lambda: _get_int("MAX_SYMBOLS_PER_BATCH", 10))
    excluded_symbols: List[str] = field(default_factory=lambda: _get_list("EXCLUDED_SYMBOLS", []))

    # --- Indicators ----------------------------------------------------------
    ema_fast: int = field(default_factory=lambda: _get_int("EMA_FAST", 9))
    ema_slow: int = field(default_factory=lambda: _get_int("EMA_SLOW", 21))
    ema_trend: int = field(default_factory=lambda: _get_int("EMA_TREND", 200))
    rsi_period: int = field(default_factory=lambda: _get_int("RSI_PERIOD", 14))
    rsi_overbought: float = field(default_factory=lambda: _get_float("RSI_OVERBOUGHT", 70.0))
    rsi_oversold: float = field(default_factory=lambda: _get_float("RSI_OVERSOLD", 30.0))
    macd_fast: int = field(default_factory=lambda: _get_int("MACD_FAST", 12))
    macd_slow: int = field(default_factory=lambda: _get_int("MACD_SLOW", 26))
    macd_signal: int = field(default_factory=lambda: _get_int("MACD_SIGNAL", 9))
    atr_period: int = field(default_factory=lambda: _get_int("ATR_PERIOD", 14))
    adx_period: int = field(default_factory=lambda: _get_int("ADX_PERIOD", 14))
    adx_trend_threshold: float = field(default_factory=lambda: _get_float("ADX_TREND_THRESHOLD", 20.0))
    supertrend_period: int = field(default_factory=lambda: _get_int("SUPERTREND_PERIOD", 10))
    supertrend_multiplier: float = field(default_factory=lambda: _get_float("SUPERTREND_MULTIPLIER", 3.0))
    sr_lookback: int = field(default_factory=lambda: _get_int("SR_LOOKBACK", 50))

    # --- Risk management -------------------------------------------------------
    risk_per_trade_pct: float = field(default_factory=lambda: _get_float("RISK_PER_TRADE_PCT", 1.0))
    max_open_positions: int = field(default_factory=lambda: _get_int("MAX_OPEN_POSITIONS", 5))
    max_daily_loss_pct: float = field(default_factory=lambda: _get_float("MAX_DAILY_LOSS_PCT", 5.0))
    default_leverage: int = field(default_factory=lambda: _get_int("DEFAULT_LEVERAGE", 5))
    stop_loss_atr_multiplier: float = field(default_factory=lambda: _get_float("STOP_LOSS_ATR_MULTIPLIER", 1.5))
    take_profit_atr_multiplier: float = field(default_factory=lambda: _get_float("TAKE_PROFIT_ATR_MULTIPLIER", 3.0))
    min_risk_reward_ratio: float = field(default_factory=lambda: _get_float("MIN_RISK_REWARD_RATIO", 1.5))
    max_position_pct_of_equity: float = field(default_factory=lambda: _get_float("MAX_POSITION_PCT_OF_EQUITY", 20.0))

    # --- Database / logging -----------------------------------------------------
    database_path: str = field(default_factory=lambda: os.getenv("DATABASE_PATH", "data/trader.db"))
    csv_log_path: str = field(default_factory=lambda: os.getenv("CSV_LOG_PATH", "data/signals_log.csv"))
    trades_csv_path: str = field(default_factory=lambda: os.getenv("TRADES_CSV_PATH", "data/trades_log.csv"))
    log_file_path: str = field(default_factory=lambda: os.getenv("LOG_FILE_PATH", "logs/trader.log"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- Networking / resilience --------------------------------------------------
    request_timeout_ms: int = field(default_factory=lambda: _get_int("REQUEST_TIMEOUT_MS", 15000))
    max_retries: int = field(default_factory=lambda: _get_int("MAX_RETRIES", 5))
    retry_backoff_seconds: float = field(default_factory=lambda: _get_float("RETRY_BACKOFF_SECONDS", 2.0))
    concurrent_requests: int = field(default_factory=lambda: _get_int("CONCURRENT_REQUESTS", 8))

    # --- Backtesting ----------------------------------------------------------------
    backtest_symbol: str = field(default_factory=lambda: os.getenv("BACKTEST_SYMBOL", "BTC/USDT"))
    backtest_timeframe: str = field(default_factory=lambda: os.getenv("BACKTEST_TIMEFRAME", "15m"))
    backtest_limit: int = field(default_factory=lambda: _get_int("BACKTEST_LIMIT", 1000))
    backtest_initial_balance: float = field(default_factory=lambda: _get_float("BACKTEST_INITIAL_BALANCE", 10000.0))
    backtest_fee_pct: float = field(default_factory=lambda: _get_float("BACKTEST_FEE_PCT", 0.04))

    def is_live_trading_allowed(self) -> bool:
        """Live trading requires the explicit flag AND valid API credentials."""
        return bool(
            self.live_trading
            and self.binance_api_key.strip()
            and self.binance_api_secret.strip()
        )


settings = Settings()
