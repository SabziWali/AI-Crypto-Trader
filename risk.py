"""
risk.py

Risk management: position sizing based on account equity and per-trade
risk percentage, maximum concurrent position limits, daily loss circuit
breaker, and leverage sanity checks.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import settings
from database import db
from utils import logger


@dataclass
class PositionSizeResult:
    quantity: float
    notional: float
    margin_required: float
    leverage: int
    risk_amount: float
    allowed: bool
    reason: str = ""


class RiskManager:
    def __init__(self, cfg=settings):
        self.cfg = cfg

    def check_daily_loss_limit(self, account_balance: float) -> bool:
        """Returns True if trading should continue (daily loss limit not breached)."""
        daily_pnl = db.get_daily_pnl()
        max_loss = -abs(account_balance * self.cfg.max_daily_loss_pct / 100.0)
        if daily_pnl <= max_loss:
            logger.warning(
                "Daily loss limit breached: PnL=%.2f, limit=%.2f. Trading halted for today.",
                daily_pnl,
                max_loss,
            )
            return False
        return True

    def check_max_open_positions(self) -> bool:
        open_count = db.get_open_trade_count()
        if open_count >= self.cfg.max_open_positions:
            logger.info(
                "Max open positions reached (%s/%s). Skipping new entries.",
                open_count,
                self.cfg.max_open_positions,
            )
            return False
        return True

    def calculate_position_size(
        self,
        account_balance: float,
        entry_price: float,
        stop_loss: float,
        leverage: int | None = None,
    ) -> PositionSizeResult:
        """
        Calculate position size such that if price hits the stop-loss,
        the loss equals `risk_per_trade_pct` of account balance.
        """
        leverage = leverage or self.cfg.default_leverage

        if entry_price <= 0 or stop_loss <= 0:
            return PositionSizeResult(0, 0, 0, leverage, 0, False, "Invalid price inputs")

        risk_amount = account_balance * (self.cfg.risk_per_trade_pct / 100.0)
        price_risk_per_unit = abs(entry_price - stop_loss)

        if price_risk_per_unit <= 0:
            return PositionSizeResult(0, 0, 0, leverage, risk_amount, False, "Zero price risk")

        quantity = risk_amount / price_risk_per_unit
        notional = quantity * entry_price
        margin_required = notional / leverage

        max_notional = account_balance * (self.cfg.max_position_pct_of_equity / 100.0) * leverage
        if notional > max_notional:
            scale = max_notional / notional
            quantity *= scale
            notional *= scale
            margin_required = notional / leverage
            logger.info(
                "Position size scaled down to respect max position %.1f%% of equity.",
                self.cfg.max_position_pct_of_equity,
            )

        if margin_required > account_balance:
            return PositionSizeResult(
                0, 0, 0, leverage, risk_amount, False, "Insufficient margin available"
            )

        if quantity <= 0:
            return PositionSizeResult(0, 0, 0, leverage, risk_amount, False, "Computed quantity is zero")

        return PositionSizeResult(
            quantity=round(quantity, 6),
            notional=round(notional, 2),
            margin_required=round(margin_required, 2),
            leverage=leverage,
            risk_amount=round(risk_amount, 2),
            allowed=True,
        )

    def validate_trade(
        self,
        account_balance: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
    ) -> tuple[bool, str]:
        """Full pre-trade validation pipeline."""
        if not self.check_daily_loss_limit(account_balance):
            return False, "Daily loss limit reached"

        if not self.check_max_open_positions():
            return False, "Max open positions reached"

        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        if risk <= 0:
            return False, "Invalid stop-loss distance"

        rr = reward / risk
        if rr < self.cfg.min_risk_reward_ratio:
            return False, f"Risk/Reward {rr:.2f} below minimum {self.cfg.min_risk_reward_ratio}"

        return True, "OK"


risk_manager = RiskManager()
