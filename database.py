"""
database.py

SQLite persistence layer for signals, trades, positions, and equity
snapshots. Also provides CSV export/logging helpers. Uses a single
long-lived connection guarded by a lock so it is safe to call from the
async scanner loop (all DB calls are quick and executed via
run_in_executor from callers where needed).
"""

from __future__ import annotations

import csv
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from config import settings
from utils import logger


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SignalRecord:
    symbol: str
    timeframe: str
    direction: str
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
    created_at: str = None  # type: ignore

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = _utcnow_iso()


@dataclass
class TradeRecord:
    symbol: str
    side: str
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    leverage: int
    mode: str  # "paper" or "live"
    status: str  # "open", "closed_win", "closed_loss", "closed_manual"
    confidence: float
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    opened_at: str = None  # type: ignore
    closed_at: Optional[str] = None

    def __post_init__(self):
        if self.opened_at is None:
            self.opened_at = _utcnow_iso()


class Database:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or settings.database_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @contextmanager
    def _cursor(self):
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def _init_schema(self) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    price REAL NOT NULL,
                    rsi REAL,
                    macd REAL,
                    macd_signal REAL,
                    adx REAL,
                    atr REAL,
                    ema_fast REAL,
                    ema_slow REAL,
                    supertrend_direction INTEGER,
                    support REAL,
                    resistance REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    risk_reward REAL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    leverage INTEGER,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL,
                    exit_price REAL,
                    pnl REAL,
                    pnl_pct REAL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    balance REAL NOT NULL,
                    equity REAL NOT NULL,
                    open_positions INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_signals_symbol ON signals(symbol)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status)")
        logger.info("Database schema initialized at %s", self.db_path)

    # ------------------------------------------------------------------ #
    # Signals
    # ------------------------------------------------------------------ #
    def insert_signal(self, signal: SignalRecord) -> int:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO signals (
                    symbol, timeframe, direction, confidence, price, rsi, macd,
                    macd_signal, adx, atr, ema_fast, ema_slow, supertrend_direction,
                    support, resistance, stop_loss, take_profit, risk_reward, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.symbol,
                    signal.timeframe,
                    signal.direction,
                    signal.confidence,
                    signal.price,
                    signal.rsi,
                    signal.macd,
                    signal.macd_signal,
                    signal.adx,
                    signal.atr,
                    signal.ema_fast,
                    signal.ema_slow,
                    signal.supertrend_direction,
                    signal.support,
                    signal.resistance,
                    signal.stop_loss,
                    signal.take_profit,
                    signal.risk_reward,
                    signal.created_at,
                ),
            )
            return cur.lastrowid

    def get_recent_signals(self, limit: int = 50) -> list[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM signals ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            return cur.fetchall()

    # ------------------------------------------------------------------ #
    # Trades
    # ------------------------------------------------------------------ #
    def insert_trade(self, trade: TradeRecord) -> int:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO trades (
                    symbol, side, entry_price, quantity, stop_loss, take_profit,
                    leverage, mode, status, confidence, exit_price, pnl, pnl_pct,
                    opened_at, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.symbol,
                    trade.side,
                    trade.entry_price,
                    trade.quantity,
                    trade.stop_loss,
                    trade.take_profit,
                    trade.leverage,
                    trade.mode,
                    trade.status,
                    trade.confidence,
                    trade.exit_price,
                    trade.pnl,
                    trade.pnl_pct,
                    trade.opened_at,
                    trade.closed_at,
                ),
            )
            return cur.lastrowid

    def close_trade(
        self, trade_id: int, exit_price: float, pnl: float, pnl_pct: float, status: str
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                UPDATE trades
                SET exit_price = ?, pnl = ?, pnl_pct = ?, status = ?, closed_at = ?
                WHERE id = ?
                """,
                (exit_price, pnl, pnl_pct, status, _utcnow_iso(), trade_id),
            )

    def get_open_trades(self) -> list[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute("SELECT * FROM trades WHERE status = 'open'")
            return cur.fetchall()

    def get_open_trade_count(self) -> int:
        with self._cursor() as cur:
            cur.execute("SELECT COUNT(*) as cnt FROM trades WHERE status = 'open'")
            row = cur.fetchone()
            return int(row["cnt"]) if row else 0

    def get_trade_history(self, limit: int = 100) -> list[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM trades WHERE status != 'open' ORDER BY closed_at DESC LIMIT ?",
                (limit,),
            )
            return cur.fetchall()

    def get_daily_pnl(self) -> float:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._cursor() as cur:
            cur.execute(
                "SELECT COALESCE(SUM(pnl), 0) as total FROM trades WHERE closed_at LIKE ?",
                (f"{today}%",),
            )
            row = cur.fetchone()
            return float(row["total"]) if row else 0.0

    # ------------------------------------------------------------------ #
    # Equity snapshots
    # ------------------------------------------------------------------ #
    def record_equity_snapshot(self, balance: float, equity: float, open_positions: int) -> None:
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO equity_snapshots (balance, equity, open_positions, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (balance, equity, open_positions, _utcnow_iso()),
            )

    def get_equity_history(self, limit: int = 200) -> list[sqlite3.Row]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM equity_snapshots ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            return cur.fetchall()

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------- #
# CSV logging helpers (kept separate from SQLite for easy spreadsheet use)
# ---------------------------------------------------------------------- #
def append_signal_csv(signal: SignalRecord, path: str | None = None) -> None:
    path = path or settings.csv_log_path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(signal).keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(asdict(signal))


def append_trade_csv(trade: TradeRecord, path: str | None = None) -> None:
    path = path or settings.trades_csv_path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(trade).keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(asdict(trade))


db = Database()
