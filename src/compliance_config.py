"""Data-driven compliance configuration for rules R1–R11."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Tuple

from src.models import AssetClass, CreditRating, RiskProfile


class MacroAssetBucket(str):
    EQUITY = "EQUITY"
    FIXED_INCOME = "FIXED_INCOME"
    GOLD = "GOLD"
    CASH_LIQUID = "CASH_LIQUID"


ASSET_TO_BUCKET: Dict[AssetClass, str] = {
    AssetClass.LARGE_CAP_EQUITY: MacroAssetBucket.EQUITY,
    AssetClass.MID_SMALL_CAP_EQUITY: MacroAssetBucket.EQUITY,
    AssetClass.GSEC: MacroAssetBucket.FIXED_INCOME,
    AssetClass.CORP_BOND_AAA: MacroAssetBucket.FIXED_INCOME,
    AssetClass.CORP_BOND_AA: MacroAssetBucket.FIXED_INCOME,
    AssetClass.CORP_BOND_A: MacroAssetBucket.FIXED_INCOME,
    AssetClass.CORP_BOND_HY: MacroAssetBucket.FIXED_INCOME,
    AssetClass.GOLD_ETF: MacroAssetBucket.GOLD,
    AssetClass.LIQUID_FUND: MacroAssetBucket.CASH_LIQUID,
    AssetClass.CASH: MacroAssetBucket.CASH_LIQUID,
}


@dataclass(frozen=True)
class BandLimits:
    """Soft and hard allocation bands in basis points (10000 bps = 100%)."""

    soft_min_bps: int
    soft_max_bps: int
    hard_min_bps: int
    hard_max_bps: int


@dataclass(frozen=True)
class ComplianceConfig:
    """Configurable thresholds for all 11 compliance rules (R1–R11)."""

    # R2: Single-issuer concentration cap (bps of NAV)
    single_issuer_cap_bps: int = 2000  # 20%
    sovereign_issuer_cap_bps: int = 7500  # 75% for GovtOfIndia
    sovereign_issuers: FrozenSet[str] = frozenset({"GovtOfIndia"})

    # R3: Sector concentration cap (bps of NAV)
    sector_cap_bps: int = 3000  # 30%
    sovereign_sector_cap_bps: int = 7500  # 75% for Sovereign
    exempt_sectors_from_cap: FrozenSet[str] = frozenset({"MoneyMarket"})

    # R4: Asset-class bands per profile (soft & hard) + passive breach grace period
    grace_period_days: int = 5
    profile_bands: Dict[RiskProfile, Dict[str, BandLimits]] = field(
        default_factory=lambda: {
            RiskProfile.CONSERVATIVE: {
                MacroAssetBucket.EQUITY: BandLimits(500, 2500, 0, 3000),
                MacroAssetBucket.FIXED_INCOME: BandLimits(4500, 7500, 3500, 8500),
                MacroAssetBucket.GOLD: BandLimits(0, 1000, 0, 1500),
                MacroAssetBucket.CASH_LIQUID: BandLimits(1000, 3500, 500, 10000),
            },
            RiskProfile.MODERATE: {
                MacroAssetBucket.EQUITY: BandLimits(3000, 5500, 2000, 6500),
                MacroAssetBucket.FIXED_INCOME: BandLimits(2500, 5500, 1500, 6500),
                MacroAssetBucket.GOLD: BandLimits(0, 1500, 0, 2000),
                MacroAssetBucket.CASH_LIQUID: BandLimits(500, 2500, 200, 10000),
            },
            RiskProfile.AGGRESSIVE: {
                MacroAssetBucket.EQUITY: BandLimits(5500, 8500, 4000, 9200),
                MacroAssetBucket.FIXED_INCOME: BandLimits(500, 3000, 0, 4000),
                MacroAssetBucket.GOLD: BandLimits(0, 1500, 0, 2000),
                MacroAssetBucket.CASH_LIQUID: BandLimits(200, 2000, 200, 10000),
            },
        }
    )

    # R5: Minimum cash buffer (bps of NAV)
    min_cash_buffer_bps: int = 200  # 2%

    # R7: Minimum credit rating per risk profile (for rated fixed income)
    min_rating_by_profile: Dict[RiskProfile, CreditRating] = field(
        default_factory=lambda: {
            RiskProfile.CONSERVATIVE: CreditRating.AA,
            RiskProfile.MODERATE: CreditRating.A,
            RiskProfile.AGGRESSIVE: CreditRating.BBB,
        }
    )

    # R8: Liquidity limits
    max_order_adv_bps: int = 1000  # Order notional <= 10% of daily ADV
    illiquid_bucket_cap_bps: int = 1500  # Illiquid holdings <= 15% of NAV

    # R9: Monthly (21-day rolling) turnover cap (bps of NAV)
    monthly_turnover_cap_bps: int = 5000  # 50%
    turnover_window_days: int = 21

    # R11: Drawdown circuit breaker per profile (bps from peak NAV)
    drawdown_limit_bps_by_profile: Dict[RiskProfile, int] = field(
        default_factory=lambda: {
            RiskProfile.CONSERVATIVE: 1000,  # 10%
            RiskProfile.MODERATE: 1500,  # 15%
            RiskProfile.AGGRESSIVE: 2000,  # 20%
        }
    )
    high_risk_class_threshold: int = 4  # Risk classes >= 4 blocked during drawdown circuit breaker
