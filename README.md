# AI Crypto Scanner + Auto Trader

A production-ready, async Python system that scans **all Binance USDT-M
Futures perpetual pairs**, scores each one with a transparent, rule-based
**AI confidence score (0–100)**, sends the **Top 10 signals** to Telegram,
and can optionally execute trades automatically (paper trading by
default; live trading is opt-in and gated behind explicit configuration).

## Features

- **Exchange:** Binance Futures via [CCXT](https://github.com/ccxt/ccxt) (async)
- **Universe:** all active USDT-margined perpetual swaps
- **Indicators:** EMA (fast/slow/trend), RSI, MACD, ATR, ADX, VWAP, SuperTrend
- **Structure:** fractal-based Support & Resistance detection
- **Multi-timeframe analysis:** primary timeframe + higher-timeframe trend confirmation
- **AI Confidence Score:** weighted, fully explainable 0–100 ensemble score
- **Top 10 signal ranking**, filtered by minimum confidence & risk/reward
- **Telegram notifications** for scans, trade entries/exits, and errors
- **SQLite database** for signals, trades, and equity snapshots
- **CSV logging** of every signal and trade for spreadsheet analysis
- **Risk management:** per-trade risk %, position sizing, max concurrent
  positions, daily loss circuit breaker, max position size vs. equity
- **Paper Trading Mode** (default, safe, fully simulated)
- **Live Trading Mode** (disabled by default — see safety notes below)
- **Backtesting engine** using the exact same strategy/indicator code
- **Professional logging** (rotating file + console)
- **Async scanning** with bounded concurrency
- **Automatic retries** with exponential backoff for rate limits/network errors

## Project Structure

```
AI-Crypto-Trader/
├── config.py        # Environment-driven settings
├── scanner.py        # Async CCXT market scanner
├── indicators.py      # EMA/RSI/MACD/ATR/ADX/VWAP/SuperTrend/S&R
├── strategy.py        # AI confidence scoring + signal generation
├── risk.py           # Position sizing & risk management
├── trader.py          # Paper/live trade execution engine
├── telegram.py        # Telegram notifications
├── database.py        # SQLite persistence + CSV logging
├── backtest.py        # Historical backtesting engine
├── utils.py           # Logging, retries, helpers
├── main.py            # Application entry point
├── requirements.txt
├── .env.example
├── logs/
└── data/
```

## Installation

```bash
git clone <this-repo>
cd AI-Crypto-Trader
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and fill in your Binance API key/secret (optional for
scanning — required only for live trading) and your Telegram bot
token/chat ID (optional — required only for notifications).

### Getting a Telegram bot token & chat ID

1. Message [@BotFather](https://t.me/BotFather) on Telegram, run `/newbot`, and copy the token.
2. Message your new bot, then visit
   `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your `chat_id`.

## Running

### Live scanning + paper trading (default, safe)

```bash
python main.py
```

By default `LIVE_TRADING=false`, so the bot scans real market data and
simulates trades against a virtual balance (`PAPER_BALANCE` in `.env`).
No real orders are ever placed in this mode.

### Enabling live trading (use at your own risk)

Live trading is **disabled by default** and requires **both**:

1. `LIVE_TRADING=true` in `.env`
2. Valid `BINANCE_API_KEY` / `BINANCE_API_SECRET`

If either condition is not met, the bot automatically and safely falls
back to paper trading. Even with live trading enabled, every trade must
still pass the full risk-management validation pipeline (risk/reward
minimum, max open positions, daily loss limit, position sizing) before
an order is submitted. **Start on `USE_TESTNET=true` and validate
behavior extensively before ever pointing this at a real-money account.**

### Backtesting

```bash
python backtest.py
```

Configure `BACKTEST_SYMBOL`, `BACKTEST_TIMEFRAME`, `BACKTEST_LIMIT`, and
`BACKTEST_INITIAL_BALANCE` in `.env`. The backtester replays historical
OHLCV bar-by-bar through the identical strategy/indicator code used
live, and prints a full performance summary (win rate, profit factor,
max drawdown, total return).

## How the AI Confidence Score works

The score is a **transparent, weighted rule-based ensemble** (not an
opaque black box) so every point can be explained:

| Component            | Weight | What it measures                                  |
|-----------------------|--------|----------------------------------------------------|
| Trend alignment (EMA)  | 20     | EMA fast/slow/200 stacking + price position          |
| SuperTrend             | 15     | Current SuperTrend direction                          |
| MACD                   | 15     | Momentum confirmation via MACD/signal/histogram        |
| RSI                    | 15     | Oversold/overbought positioning                        |
| ADX                    | 15     | Trend strength (filters out choppy/ranging markets)      |
| VWAP                   | 10     | Price position relative to volume-weighted average        |
| Multi-timeframe        | 10     | Agreement of higher timeframe trend direction               |

A disagreement penalty is subtracted when individual components point
against the overall majority direction, and signals with an overall
`NEUTRAL` bias are capped at 40/100. Only signals scoring at or above
`MIN_CONFIDENCE_SCORE` **and** meeting `MIN_RISK_REWARD_RATIO` are
eligible for the Top-N ranking and trade execution.

## Risk Management

- **Position sizing:** quantity is calculated so a stop-loss hit loses
  exactly `RISK_PER_TRADE_PCT` of account equity.
- **Max position cap:** position notional is capped at
  `MAX_POSITION_PCT_OF_EQUITY` of equity (leverage-adjusted).
- **Max open positions:** `MAX_OPEN_POSITIONS` concurrent trades.
- **Daily loss circuit breaker:** trading halts for the day once
  realized losses reach `MAX_DAILY_LOSS_PCT` of balance.
- **Minimum risk/reward:** trades below `MIN_RISK_REWARD_RATIO` are rejected.

## Safety Notes

- Live trading is opt-in and off by default.
- Always test on `USE_TESTNET=true` first.
- Past performance in backtests or paper trading does not guarantee
  future results. Cryptocurrency futures trading with leverage carries
  substantial risk of loss. Use this software at your own risk.

## License

Provided as-is for educational and research purposes.
