"""Standalone Execution Simulator shared by managed agents and static baseline."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Sequence, Set

from src.models import MarketSnapshot, Order, OrderSide, Regime, TradeFill
from src.money import compute_notional_paise, ensure_non_negative_paise, mul_paise_bps


@dataclass(frozen=True)
class ExecutionConfig:
    fee_bps: int = 5  # 5 bps brokerage/exchange fee
    base_slippage_bps: int = 3  # 3 bps base half-spread
    crisis_slippage_multiplier: int = 2
    max_impact_bps: int = 50


class ExecutionSimulator:
    """Deterministic execution simulator with fees, slippage, ADV caps, and idempotency."""

    def __init__(self, config: ExecutionConfig | None = None) -> None:
        self.config = config or ExecutionConfig()
        self._executed_keys: Set[str] = set()
        self._fill_counter: int = 0

    def estimate_order_cost_paise(self, order: Order, snapshot: MarketSnapshot) -> int:
        price = snapshot.prices_paise[order.instrument_id]
        notional = compute_notional_paise(order.quantity, price)
        fee = mul_paise_bps(notional, self.config.fee_bps)
        adv = max(1, snapshot.adv_paise.get(order.instrument_id, 0))
        impact_bps = min(self.config.max_impact_bps, (notional * 100) // adv)
        slip_bps = self.config.base_slippage_bps + impact_bps
        if snapshot.regime == Regime.CRISIS:
            slip_bps *= self.config.crisis_slippage_multiplier
        slippage = mul_paise_bps(notional, slip_bps)
        return fee + slippage

    def execute_batch(self, orders: Sequence[Order], snapshot: MarketSnapshot) -> List[TradeFill]:
        """Execute an approved batch of orders deterministically with idempotency."""
        fills: List[TradeFill] = []
        for order in orders:
            if order.idempotency_key in self._executed_keys:
                continue
            price = ensure_non_negative_paise(snapshot.prices_paise[order.instrument_id], "price_paise")
            if price <= 0 or order.quantity <= Decimal("0"):
                continue

            notional = compute_notional_paise(order.quantity, price)
            fee = mul_paise_bps(notional, self.config.fee_bps)
            adv = snapshot.adv_paise.get(order.instrument_id, 0)
            if adv > 0:
                impact_bps = min(self.config.max_impact_bps, (notional * 100) // adv)
            else:
                impact_bps = self.config.max_impact_bps
            slip_bps = self.config.base_slippage_bps + impact_bps
            if snapshot.regime == Regime.CRISIS:
                slip_bps *= self.config.crisis_slippage_multiplier
            slippage = mul_paise_bps(notional, slip_bps)

            self._fill_counter += 1
            self._executed_keys.add(order.idempotency_key)
            fills.append(
                TradeFill(
                    fill_id=f"FILL-{self._fill_counter:08d}",
                    order_id=order.order_id,
                    idempotency_key=order.idempotency_key,
                    client_id=order.client_id,
                    instrument_id=order.instrument_id,
                    side=order.side,
                    quantity=order.quantity,
                    execution_price_paise=price,
                    gross_notional_paise=notional,
                    fee_paise=fee,
                    slippage_paise=slippage,
                    trade_day=snapshot.day,
                    settle_day=snapshot.day + 1,  # T+1
                )
            )
        return fills
