"""Core domain models for the Autonomous Portfolio Management System."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Dict, FrozenSet, Tuple


class RiskProfile(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    AGGRESSIVE = "AGGRESSIVE"


class AssetClass(str, Enum):
    LARGE_CAP_EQUITY = "LARGE_CAP_EQUITY"
    MID_SMALL_CAP_EQUITY = "MID_SMALL_CAP_EQUITY"
    GSEC = "GSEC"
    CORP_BOND_AAA = "CORP_BOND_AAA"
    CORP_BOND_AA = "CORP_BOND_AA"
    CORP_BOND_A = "CORP_BOND_A"
    CORP_BOND_HY = "CORP_BOND_HY"
    LIQUID_FUND = "LIQUID_FUND"
    GOLD_ETF = "GOLD_ETF"
    CASH = "CASH"


class CreditRating(str, Enum):
    SOVEREIGN = "SOVEREIGN"
    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B = "B"
    D = "D"
    NR = "NR"

    @property
    def rank(self) -> int:
        """Higher rank = better credit quality. NR is lowest."""
        order = {
            CreditRating.SOVEREIGN: 9,
            CreditRating.AAA: 8,
            CreditRating.AA: 7,
            CreditRating.A: 6,
            CreditRating.BBB: 5,
            CreditRating.BB: 4,
            CreditRating.B: 3,
            CreditRating.D: 1,
            CreditRating.NR: 0,
        }
        return order[self]


class Regime(str, Enum):
    CALM = "CALM"
    CRISIS = "CRISIS"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Instrument:
    instrument_id: str
    name: str
    asset_class: AssetClass
    risk_class: int  # 1 (lowest) to 6 (highest)
    sector: str
    issuer: str
    rating: CreditRating
    base_adv_paise: int
    is_esg_compliant: bool
    is_liquid: bool
    initial_price_paise: int

    def __post_init__(self) -> None:
        if not 1 <= self.risk_class <= 6:
            raise ValueError(f"risk_class must be in 1..6, got {self.risk_class}")
        if self.initial_price_paise <= 0:
            raise ValueError("initial_price_paise must be > 0")
        if self.base_adv_paise < 0:
            raise ValueError("base_adv_paise must be >= 0")


@dataclass
class Client:
    client_id: str
    name: str
    risk_profile: RiskProfile
    age: int
    horizon_years: int
    liquidity_needs_paise: int
    kyc_valid_until_day: int
    kyc_active: bool
    restricted_instruments: FrozenSet[str] = field(default_factory=frozenset)
    esg_exclusions: FrozenSet[str] = field(default_factory=frozenset)
    initial_cash_paise: int = 0
    risk_tolerance_max_class: int = 3

    def is_kyc_valid(self, day: int) -> bool:
        return self.kyc_active and day <= self.kyc_valid_until_day


@dataclass(frozen=True)
class Order:
    order_id: str
    idempotency_key: str
    client_id: str
    instrument_id: str
    side: OrderSide
    quantity: Decimal
    day: int
    reason: str = ""
    is_remediation: bool = False


@dataclass(frozen=True)
class TradeFill:
    fill_id: str
    order_id: str
    idempotency_key: str
    client_id: str
    instrument_id: str
    side: OrderSide
    quantity: Decimal
    execution_price_paise: int
    gross_notional_paise: int
    fee_paise: int
    slippage_paise: int
    trade_day: int
    settle_day: int  # T+1 -> trade_day + 1


@dataclass(frozen=True)
class MarketSnapshot:
    day: int
    regime: Regime
    prices_paise: Dict[str, int]
    adv_paise: Dict[str, int]
    ratings: Dict[str, CreditRating]
    yield_curve_bps: Dict[str, int]  # tenors: 3M, 1Y, 3Y, 5Y, 10Y
    credit_spreads_bps: Dict[CreditRating, int]
    defaulted_issuers: FrozenSet[str]
    events: Tuple[str, ...] = ()
