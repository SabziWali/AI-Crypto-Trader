"""
utils.py

Shared utilities: professional logging setup, an async-aware retry
decorator with exponential backoff for rate limit / network resilience,
and small helper functions used across the project.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import time
from logging.handlers import RotatingFileHandler
from typing import Any, Callable, TypeVar

from config import settings

T = TypeVar("T")


def setup_logger(name: str = "ai_crypto_trader") -> logging.Logger:
    """Create (or return existing) a professional, rotating-file + console logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        # Already configured (avoid duplicate handlers on repeated imports).
        return logger

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)

    log_dir = os.path.dirname(settings.log_file_path) or "."
    os.makedirs(log_dir, exist_ok=True)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    console_handler.setLevel(level)

    file_handler = RotatingFileHandler(
        settings.log_file_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(level)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


logger = setup_logger()


def retry_async(
    max_retries: int | None = None,
    backoff_seconds: float | None = None,
    exceptions: tuple = (Exception,),
):
    """
    Decorator implementing exponential backoff retries for async functions.
    Handles transient network errors and exchange rate limit errors.
    """

    def decorator(func: Callable[..., Any]):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            retries = max_retries if max_retries is not None else settings.max_retries
            backoff = backoff_seconds if backoff_seconds is not None else settings.retry_backoff_seconds
            attempt = 0
            last_exc: Exception | None = None
            while attempt <= retries:
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203
                    last_exc = exc
                    attempt += 1
                    if attempt > retries:
                        logger.error(
                            "Function %s failed after %s attempts: %s",
                            func.__name__,
                            attempt,
                            exc,
                        )
                        raise
                    sleep_for = backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "Retry %s/%s for %s after error: %s (sleeping %.1fs)",
                        attempt,
                        retries,
                        func.__name__,
                        exc,
                        sleep_for,
                    )
                    await asyncio.sleep(sleep_for)
            if last_exc:
                raise last_exc

        return wrapper

    return decorator


def retry_sync(
    max_retries: int | None = None,
    backoff_seconds: float | None = None,
    exceptions: tuple = (Exception,),
):
    """Synchronous equivalent of retry_async."""

    def decorator(func: Callable[..., Any]):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            retries = max_retries if max_retries is not None else settings.max_retries
            backoff = backoff_seconds if backoff_seconds is not None else settings.retry_backoff_seconds
            attempt = 0
            last_exc: Exception | None = None
            while attempt <= retries:
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203
                    last_exc = exc
                    attempt += 1
                    if attempt > retries:
                        logger.error(
                            "Function %s failed after %s attempts: %s",
                            func.__name__,
                            attempt,
                            exc,
                        )
                        raise
                    sleep_for = backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "Retry %s/%s for %s after error: %s (sleeping %.1fs)",
                        attempt,
                        retries,
                        func.__name__,
                        exc,
                        sleep_for,
                    )
                    time.sleep(sleep_for)
            if last_exc:
                raise last_exc

        return wrapper

    return decorator


def format_price(price: float) -> str:
    """Format a price with an appropriate number of decimals."""
    if price >= 1000:
        return f"{price:,.2f}"
    if price >= 1:
        return f"{price:,.4f}"
    return f"{price:.8f}"


def format_pct(value: float) -> str:
    return f"{value:+.2f}%"


def chunk_list(items: list, size: int) -> list:
    """Split a list into chunks of the given size."""
    return [items[i : i + size] for i in range(0, len(items), size)]


def now_ms() -> int:
    return int(time.time() * 1000)


class RateLimiter:
    """A simple async semaphore-based rate limiter for concurrent requests."""

    def __init__(self, max_concurrent: int):
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def __aenter__(self):
        await self._semaphore.acquire()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self._semaphore.release()
