"""Seeded market simulator with Cholesky returns, regime switching, yield curve, credit migrations & default."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from src.models import AssetClass, CreditRating, Instrument, MarketSnapshot, Regime
from src.money import paise_from_inr


def build_default_universe() -> List[Instrument]:
    """Create the multi-asset instrument universe across risk classes 1-6."""
    return [
        Instrument(
            instrument_id="LIQ_FUND",
            name="Apex Overnight Liquid Fund",
            asset_class=AssetClass.LIQUID_FUND,
            risk_class=1,
            sector="MoneyMarket",
            issuer="ApexAMC",
            rating=CreditRating.AAA,
            base_adv_paise=paise_from_inr("500000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("1000.00"),
        ),
        Instrument(
            instrument_id="GSEC_5Y",
            name="India 5Y Sovereign G-Sec",
            asset_class=AssetClass.GSEC,
            risk_class=1,
            sector="Sovereign",
            issuer="GovtOfIndia",
            rating=CreditRating.SOVEREIGN,
            base_adv_paise=paise_from_inr("1000000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("100.00"),
        ),
        Instrument(
            instrument_id="GSEC_10Y",
            name="India 10Y Sovereign G-Sec",
            asset_class=AssetClass.GSEC,
            risk_class=2,
            sector="Sovereign",
            issuer="GovtOfIndia",
            rating=CreditRating.SOVEREIGN,
            base_adv_paise=paise_from_inr("800000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("100.00"),
        ),
        Instrument(
            instrument_id="BOND_AAA_FIN",
            name="Prime Housing AAA Bond 2029",
            asset_class=AssetClass.CORP_BOND_AAA,
            risk_class=2,
            sector="Financials",
            issuer="PrimeHousing",
            rating=CreditRating.AAA,
            base_adv_paise=paise_from_inr("150000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("1000.00"),
        ),
        Instrument(
            instrument_id="BOND_AA_AUTO",
            name="Bharat Motors AA Bond 2028",
            asset_class=AssetClass.CORP_BOND_AA,
            risk_class=3,
            sector="Industrials",
            issuer="BharatMotors",
            rating=CreditRating.AA,
            base_adv_paise=paise_from_inr("80000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("1000.00"),
        ),
        Instrument(
            instrument_id="BOND_A_INFRA",
            name="Deccan Infra A Bond 2028",
            asset_class=AssetClass.CORP_BOND_A,
            risk_class=4,
            sector="Infrastructure",
            issuer="DeccanInfra",
            rating=CreditRating.A,
            base_adv_paise=paise_from_inr("40000000"),
            is_esg_compliant=True,
            is_liquid=False,
            initial_price_paise=paise_from_inr("1000.00"),
        ),
        Instrument(
            instrument_id="BOND_BB_REALTY",
            name="Metro Realty BB High-Yield Bond",
            asset_class=AssetClass.CORP_BOND_HY,
            risk_class=5,
            sector="RealEstate",
            issuer="MetroRealty",
            rating=CreditRating.BB,
            base_adv_paise=paise_from_inr("15000000"),
            is_esg_compliant=True,
            is_liquid=False,
            initial_price_paise=paise_from_inr("1000.00"),
        ),
        Instrument(
            instrument_id="BOND_B_COAL",
            name="Eastern Coal & Power B Bond",
            asset_class=AssetClass.CORP_BOND_HY,
            risk_class=6,
            sector="FossilFuel",
            issuer="EasternCoal",
            rating=CreditRating.B,
            base_adv_paise=paise_from_inr("10000000"),
            is_esg_compliant=False,
            is_liquid=False,
            initial_price_paise=paise_from_inr("1000.00"),
        ),
        Instrument(
            instrument_id="GOLD_ETF",
            name="Sovereign Gold ETF",
            asset_class=AssetClass.GOLD_ETF,
            risk_class=3,
            sector="Commodities",
            issuer="GoldTrust",
            rating=CreditRating.NR,
            base_adv_paise=paise_from_inr("200000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("65.00"),
        ),
        Instrument(
            instrument_id="EQ_LARGE_TECH",
            name="Indus Tech Large Cap",
            asset_class=AssetClass.LARGE_CAP_EQUITY,
            risk_class=4,
            sector="Technology",
            issuer="IndusTech",
            rating=CreditRating.NR,
            base_adv_paise=paise_from_inr("400000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("1500.00"),
        ),
        Instrument(
            instrument_id="EQ_LARGE_FIN",
            name="National Bank Large Cap",
            asset_class=AssetClass.LARGE_CAP_EQUITY,
            risk_class=4,
            sector="Financials",
            issuer="NationalBank",
            rating=CreditRating.NR,
            base_adv_paise=paise_from_inr("450000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("900.00"),
        ),
        Instrument(
            instrument_id="EQ_LARGE_TOB",
            name="Imperial Tobacco & Consumer",
            asset_class=AssetClass.LARGE_CAP_EQUITY,
            risk_class=4,
            sector="Tobacco",
            issuer="ImperialConsumer",
            rating=CreditRating.NR,
            base_adv_paise=paise_from_inr("300000000"),
            is_esg_compliant=False,
            is_liquid=True,
            initial_price_paise=paise_from_inr("450.00"),
        ),
        Instrument(
            instrument_id="EQ_MID_HEALTH",
            name="Surya Pharma Mid Cap",
            asset_class=AssetClass.MID_SMALL_CAP_EQUITY,
            risk_class=5,
            sector="Healthcare",
            issuer="SuryaPharma",
            rating=CreditRating.NR,
            base_adv_paise=paise_from_inr("60000000"),
            is_esg_compliant=True,
            is_liquid=True,
            initial_price_paise=paise_from_inr("600.00"),
        ),
        Instrument(
            instrument_id="EQ_SMALL_GAMING",
            name="Vega Digital Gaming Small Cap",
            asset_class=AssetClass.MID_SMALL_CAP_EQUITY,
            risk_class=6,
            sector="Gambling",
            issuer="VegaGaming",
            rating=CreditRating.NR,
            base_adv_paise=paise_from_inr("12000000"),
            is_esg_compliant=False,
            is_liquid=False,
            initial_price_paise=paise_from_inr("250.00"),
        ),
    ]


@dataclass
class ScenarioShock:
    """Optional day-level shock injected by ScenarioInjector (Phase 3)."""

    force_regime: Optional[Regime] = None
    rate_shock_bps: int = 0
    liquidity_multiplier: float = 1.0
    downgrades: Optional[Dict[str, CreditRating]] = None
    default_issuers: Optional[Set[str]] = None
    return_overrides: Optional[Dict[str, float]] = None


class MarketSimulator:
    """Deterministic multi-asset market simulator."""

    _ANNUAL_PARAMS: Dict[AssetClass, Tuple[float, float]] = {
        AssetClass.LIQUID_FUND: (0.062, 0.005),
        AssetClass.GSEC: (0.070, 0.045),
        AssetClass.CORP_BOND_AAA: (0.076, 0.050),
        AssetClass.CORP_BOND_AA: (0.083, 0.060),
        AssetClass.CORP_BOND_A: (0.092, 0.075),
        AssetClass.CORP_BOND_HY: (0.115, 0.130),
        AssetClass.GOLD_ETF: (0.080, 0.140),
        AssetClass.LARGE_CAP_EQUITY: (0.125, 0.175),
        AssetClass.MID_SMALL_CAP_EQUITY: (0.155, 0.250),
    }

    _BASE_YIELD_CURVE_BPS: Dict[str, int] = {
        "3M": 640,
        "1Y": 670,
        "3Y": 695,
        "5Y": 710,
        "10Y": 725,
    }

    _BASE_SPREADS_BPS: Dict[CreditRating, int] = {
        CreditRating.SOVEREIGN: 0,
        CreditRating.AAA: 45,
        CreditRating.AA: 95,
        CreditRating.A: 185,
        CreditRating.BBB: 290,
        CreditRating.BB: 480,
        CreditRating.B: 750,
        CreditRating.D: 2500,
        CreditRating.NR: 0,
    }

    def __init__(self, seed: int = 42, instruments: Optional[List[Instrument]] = None) -> None:
        self.seed = seed
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.instruments: List[Instrument] = instruments or build_default_universe()
        self._inst_by_id: Dict[str, Instrument] = {i.instrument_id: i for i in self.instruments}
        self._n = len(self.instruments)

        self.day: int = 0
        self.regime: Regime = Regime.CALM
        self.prices_paise: Dict[str, int] = {i.instrument_id: i.initial_price_paise for i in self.instruments}
        self.ratings: Dict[str, CreditRating] = {i.instrument_id: i.rating for i in self.instruments}
        self.defaulted_issuers: Set[str] = set()
        self.yield_curve_bps: Dict[str, int] = dict(self._BASE_YIELD_CURVE_BPS)
        self.credit_spreads_bps: Dict[CreditRating, int] = dict(self._BASE_SPREADS_BPS)

        self._chol_calm = self._build_cholesky(crisis=False)
        self._chol_crisis = self._build_cholesky(crisis=True)

        # Schedule one deterministic credit default event if not already triggered
        self._scheduled_default_day = int(self.rng.integers(180, 420))

    def _build_cholesky(self, crisis: bool) -> np.ndarray:
        corr = np.eye(self._n, dtype=float)
        eq_classes = {AssetClass.LARGE_CAP_EQUITY, AssetClass.MID_SMALL_CAP_EQUITY}
        bond_classes = {
            AssetClass.GSEC,
            AssetClass.CORP_BOND_AAA,
            AssetClass.CORP_BOND_AA,
            AssetClass.CORP_BOND_A,
            AssetClass.CORP_BOND_HY,
        }
        for i in range(self._n):
            for j in range(i + 1, self._n):
                ci = self.instruments[i].asset_class
                cj = self.instruments[j].asset_class
                if ci in eq_classes and cj in eq_classes:
                    rho = 0.85 if crisis else 0.65
                elif ci in bond_classes and cj in bond_classes:
                    rho = 0.70 if crisis else 0.55
                elif (ci in eq_classes and cj == AssetClass.GOLD_ETF) or (
                    cj in eq_classes and ci == AssetClass.GOLD_ETF
                ):
                    rho = -0.20 if crisis else -0.05
                elif (ci in eq_classes and cj in bond_classes) or (
                    cj in eq_classes and ci in bond_classes
                ):
                    rho = -0.25 if crisis else 0.10
                else:
                    rho = 0.05
                corr[i, j] = rho
                corr[j, i] = rho

        # Ensure positive definiteness
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-6)
        psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(psd))
        psd = psd / np.outer(d, d)
        return np.linalg.cholesky(psd)

    def current_snapshot(self, events: Tuple[str, ...] = (), liquidity_multiplier: float = 1.0) -> MarketSnapshot:
        adv_map: Dict[str, int] = {}
        regime_mult = 0.45 if self.regime == Regime.CRISIS else 1.0
        eff_mult = max(0.05, regime_mult * liquidity_multiplier)
        for inst in self.instruments:
            if inst.issuer in self.defaulted_issuers:
                adv_map[inst.instrument_id] = 0
            else:
                adv_map[inst.instrument_id] = int(
                    (Decimal(inst.base_adv_paise) * Decimal(str(eff_mult))).quantize(
                        Decimal("1"), rounding=ROUND_HALF_UP
                    )
                )
        return MarketSnapshot(
            day=self.day,
            regime=self.regime,
            prices_paise=dict(self.prices_paise),
            adv_paise=adv_map,
            ratings=dict(self.ratings),
            yield_curve_bps=dict(self.yield_curve_bps),
            credit_spreads_bps=dict(self.credit_spreads_bps),
            defaulted_issuers=frozenset(self.defaulted_issuers),
            events=events,
        )

    def step(self, shock: Optional[ScenarioShock] = None) -> MarketSnapshot:
        """Advance market by 1 trading day and return the new MarketSnapshot."""
        self.day += 1
        events: List[str] = []

        # 1. Markov regime switching
        if shock and shock.force_regime is not None:
            self.regime = shock.force_regime
            events.append(f"REGIME_FORCED:{self.regime.value}")
        else:
            p_switch = 0.02 if self.regime == Regime.CALM else 0.12
            if float(self.rng.random()) < p_switch:
                self.regime = Regime.CRISIS if self.regime == Regime.CALM else Regime.CALM
                events.append(f"REGIME_SWITCH:{self.regime.value}")

        # 2. Yield curve dynamics + optional rate shock
        rate_delta_bps = int(round(float(self.rng.normal(0.0, 4.0))))
        if shock and shock.rate_shock_bps != 0:
            rate_delta_bps += shock.rate_shock_bps
            events.append(f"RATE_SHOCK:{shock.rate_shock_bps}bps")
        for tenor in self.yield_curve_bps:
            self.yield_curve_bps[tenor] = max(250, self.yield_curve_bps[tenor] + rate_delta_bps)

        # 3. Correlated asset returns via Cholesky
        z = self.rng.standard_normal(self._n)
        chol = self._chol_crisis if self.regime == Regime.CRISIS else self._chol_calm
        corr_z = chol @ z

        vol_mult = 2.1 if self.regime == Regime.CRISIS else 1.0
        drift_adj = -0.18 if self.regime == Regime.CRISIS else 0.0

        for idx, inst in enumerate(self.instruments):
            if inst.issuer in self.defaulted_issuers:
                continue

            mu_ann, vol_ann = self._ANNUAL_PARAMS[inst.asset_class]
            dt = 1.0 / 252.0
            eff_mu = mu_ann + (drift_adj if inst.risk_class >= 4 else 0.0)
            eff_vol = vol_ann * vol_mult
            ret = (eff_mu - 0.5 * eff_vol * eff_vol) * dt + eff_vol * np.sqrt(dt) * float(corr_z[idx])

            # Bond duration sensitivity to yield curve move
            if inst.asset_class in {
                AssetClass.GSEC,
                AssetClass.CORP_BOND_AAA,
                AssetClass.CORP_BOND_AA,
                AssetClass.CORP_BOND_A,
                AssetClass.CORP_BOND_HY,
            }:
                duration = 5.0 if inst.instrument_id == "GSEC_5Y" else (8.0 if inst.instrument_id == "GSEC_10Y" else 4.0)
                ret -= duration * (rate_delta_bps / 10_000.0)

            if shock and shock.return_overrides and inst.instrument_id in shock.return_overrides:
                ret = shock.return_overrides[inst.instrument_id]

            ret = max(-0.50, min(0.50, ret))
            old_price = self.prices_paise[inst.instrument_id]
            factor = Decimal(str(1.0 + ret))
            new_price = int((Decimal(old_price) * factor).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            self.prices_paise[inst.instrument_id] = max(1, new_price)

        # 4. Credit rating migrations & default event
        downgrade_map = {
            CreditRating.AAA: CreditRating.AA,
            CreditRating.AA: CreditRating.A,
            CreditRating.A: CreditRating.BBB,
            CreditRating.BBB: CreditRating.BB,
            CreditRating.BB: CreditRating.B,
        }
        for inst in self.instruments:
            cur_rating = self.ratings[inst.instrument_id]
            if cur_rating in downgrade_map and inst.issuer not in self.defaulted_issuers:
                mig_prob = 0.002 if self.regime == Regime.CALM else 0.010
                if float(self.rng.random()) < mig_prob:
                    new_r = downgrade_map[cur_rating]
                    self.ratings[inst.instrument_id] = new_r
                    events.append(f"DOWNGRADE:{inst.instrument_id}:{cur_rating.value}->{new_r.value}")

        if shock and shock.downgrades:
            for inst_id, new_r in shock.downgrades.items():
                if inst_id in self.ratings:
                    self.ratings[inst_id] = new_r
                    events.append(f"SHOCK_DOWNGRADE:{inst_id}->{new_r.value}")

        # Scheduled or injected default
        defaults_today: Set[str] = set()
        if self.day == self._scheduled_default_day:
            defaults_today.add("EasternCoal")
        if shock and shock.default_issuers:
            defaults_today.update(shock.default_issuers)

        for issuer in sorted(defaults_today):
            if issuer not in self.defaulted_issuers:
                self.defaulted_issuers.add(issuer)
                for inst in self.instruments:
                    if inst.issuer == issuer:
                        self.ratings[inst.instrument_id] = CreditRating.D
                        # Haircut to recovery value (25% of pre-default price)
                        self.prices_paise[inst.instrument_id] = max(
                            1, self.prices_paise[inst.instrument_id] // 4
                        )
                events.append(f"DEFAULT:{issuer}")

        liq_mult = shock.liquidity_multiplier if shock else 1.0
        return self.current_snapshot(events=tuple(events), liquidity_multiplier=liq_mult)
