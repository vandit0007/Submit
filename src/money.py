"""Strict monetary arithmetic in integer paise and Decimal.

Never accepts Python ``float`` for ledger or monetary calculations.
1 INR = 100 paise.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Union

PAISE_PER_INR = 100
MoneyInput = Union[int, str, Decimal]


def ensure_int_paise(value: int, name: str = "amount_paise") -> int:
    """Validate that a value is an exact integer (never bool or float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int paise, got {type(value).__name__}")
    return value


def ensure_non_negative_paise(value: int, name: str = "amount_paise") -> int:
    """Validate integer paise >= 0."""
    val = ensure_int_paise(value, name=name)
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def ensure_decimal_qty(value: Union[Decimal, int, str], name: str = "quantity") -> Decimal:
    """Convert int/str/Decimal quantity to Decimal; reject float and bool."""
    if isinstance(value, (float, bool)):
        raise TypeError(f"{name} must not be {type(value).__name__}; use Decimal, int, or str")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{name} must be finite, got {value}")
        return value
    if isinstance(value, (int, str)):
        d = Decimal(str(value))
        if not d.is_finite():
            raise ValueError(f"{name} must be finite, got {value}")
        return d
    raise TypeError(f"{name} must be Decimal, int, or str, got {type(value).__name__}")


def paise_from_inr(inr: MoneyInput) -> int:
    """Convert INR (int, str, or Decimal) to integer paise using ROUND_HALF_UP."""
    if isinstance(inr, (float, bool)):
        raise TypeError(f"INR input must not be {type(inr).__name__}; use Decimal, int, or str")
    d = Decimal(str(inr)) if not isinstance(inr, Decimal) else inr
    if not d.is_finite():
        raise ValueError(f"INR input must be finite, got {inr}")
    paise = (d * PAISE_PER_INR).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(paise)


def inr_from_paise(paise: int) -> Decimal:
    """Convert integer paise to Decimal INR."""
    ensure_int_paise(paise)
    return Decimal(paise) / Decimal(PAISE_PER_INR)


def mul_paise_bps(amount_paise: int, bps: int) -> int:
    """Multiply integer paise by basis points (1 bps = 1/10000), rounded half-up."""
    ensure_int_paise(amount_paise, "amount_paise")
    ensure_int_paise(bps, "bps")
    product = (Decimal(amount_paise) * Decimal(bps)) / Decimal(10_000)
    return int(product.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def compute_notional_paise(quantity: Union[Decimal, int, str], price_paise: int) -> int:
    """Compute exact notional in integer paise = round_half_up(quantity * price_paise)."""
    qty = ensure_decimal_qty(quantity, "quantity")
    ensure_non_negative_paise(price_paise, "price_paise")
    notional = (qty * Decimal(price_paise)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(notional)
