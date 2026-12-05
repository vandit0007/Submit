"""Multi-agent portfolio management classes: Signal, Construction, Rebalancer, RiskMonitor."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from src.compliance_config import ASSET_TO_BUCKET, ComplianceConfig, MacroAssetBucket
from src.compliance_gate import _compute_metrics, detect_band_breaches
from src.ledger import AccountState
from src.models import (
    Client,
    CreditRating,
    Instrument,
    MarketSnapshot,
    Order,
    OrderSide,
    Regime,
)
from src.money import compute_notional_paise, mul_paise_bps


@dataclass(frozen=True)
class MarketSignals:
    day: int
    regime: Regime
    expected_returns: Dict[str, float]
    volatilities: Dict[str, float]
    cov_matrix: Optional[np.ndarray]
    instrument_order: Tuple[str, ...]


@dataclass(frozen=True)
class ClientRiskMetrics:
    day: int
    nav_paise: int
    peak_nav_paise: int
    drawdown_bps: int
    annualized_vol: float
    var_95_bps: int
    hhi_concentration: float


class SignalAgent:
    """Computes rolling return, volatility, and covariance estimates from market history."""

    def __init__(self, lookback: int = 60) -> None:
        self.lookback = lookback
        self._price_history: Dict[str, List[float]] = {}

    def update(self, snapshot: MarketSnapshot) -> MarketSignals:
        inst_ids = tuple(sorted(snapshot.prices_paise.keys()))
        for iid in inst_ids:
            hist = self._price_history.setdefault(iid, [])
            hist.append(float(snapshot.prices_paise[iid]))
            if len(hist) > self.lookback + 1:
                del hist[0]

        exp_ret: Dict[str, float] = {}
        vols: Dict[str, float] = {}
        ret_matrix: List[np.ndarray] = []

        for iid in inst_ids:
            hist = self._price_history[iid]
            if len(hist) >= 5:
                arr = np.asarray(hist, dtype=float)
                rets = np.diff(arr) / np.maximum(arr[:-1], 1.0)
                mu = float(np.mean(rets) * 252.0)
                vol = float(np.std(rets, ddof=1) * np.sqrt(252.0))
                ret_matrix.append(rets)
            else:
                mu = 0.06 if snapshot.regime == Regime.CALM else 0.02
                vol = 0.12 if snapshot.regime == Regime.CALM else 0.22
            exp_ret[iid] = mu
            vols[iid] = max(vol, 0.01)

        cov = None
        if ret_matrix and all(len(r) == len(ret_matrix[0]) for r in ret_matrix) and len(ret_matrix[0]) >= 5:
            mat = np.vstack(ret_matrix)
            cov = np.cov(mat) * 252.0 + np.eye(len(inst_ids)) * 1e-5

        return MarketSignals(
            day=snapshot.day,
            regime=snapshot.regime,
            expected_returns=exp_ret,
            volatilities=vols,
            cov_matrix=cov,
            instrument_order=inst_ids,
        )


class PortfolioConstructionAgent:
    """Builds compliance-aware target weights via capped mean-variance / risk-parity (scipy)."""

    def __init__(self, config: ComplianceConfig) -> None:
        self.config = config

    def target_weights(
        self,
        client: Client,
        instruments: Dict[str, Instrument],
        snapshot: MarketSnapshot,
        signals: MarketSignals,
        drawdown_active: bool = False,
    ) -> Dict[str, float]:
        min_rating = self.config.min_rating_by_profile[client.risk_profile]
        bands = self.config.profile_bands[client.risk_profile]

        eligible: List[Instrument] = []
        for iid in signals.instrument_order:
            inst = instruments[iid]
            if inst.issuer in snapshot.defaulted_issuers:
                continue
            if inst.risk_class > client.risk_tolerance_max_class:
                continue
            if drawdown_active and inst.risk_class >= self.config.high_risk_class_threshold:
                continue
            if iid in client.restricted_instruments:
                continue
            if inst.sector in client.esg_exclusions or (client.esg_exclusions and not inst.is_esg_compliant):
                continue
            rating = snapshot.ratings.get(iid, CreditRating.NR)
            if rating != CreditRating.NR and rating.rank < min_rating.rank:
                continue
            eligible.append(inst)

        if not eligible:
            return {}

        target_cash_w = max(
            self.config.min_cash_buffer_bps / 10_000.0 + 0.01,
            bands[MacroAssetBucket.CASH_LIQUID].soft_min_bps / 10_000.0,
        )
        eq_mid = 0.5 * (bands[MacroAssetBucket.EQUITY].soft_min_bps + bands[MacroAssetBucket.EQUITY].soft_max_bps) / 10_000.0
        fi_mid = 0.5 * (bands[MacroAssetBucket.FIXED_INCOME].soft_min_bps + bands[MacroAssetBucket.FIXED_INCOME].soft_max_bps) / 10_000.0
        gold_mid = 0.5 * (bands[MacroAssetBucket.GOLD].soft_min_bps + bands[MacroAssetBucket.GOLD].soft_max_bps) / 10_000.0

        if drawdown_active:
            eq_mid = max(bands[MacroAssetBucket.EQUITY].hard_min_bps / 10_000.0, eq_mid * 0.5)
            fi_mid = min(bands[MacroAssetBucket.FIXED_INCOME].soft_max_bps / 10_000.0, fi_mid + 0.10)

        bucket_targets = {
            MacroAssetBucket.EQUITY: eq_mid,
            MacroAssetBucket.FIXED_INCOME: fi_mid,
            MacroAssetBucket.GOLD: gold_mid,
            MacroAssetBucket.CASH_LIQUID: max(0.0, bands[MacroAssetBucket.CASH_LIQUID].soft_min_bps / 10_000.0 - target_cash_w),
        }

        weights: Dict[str, float] = {}
        total_invested = 0.0
        for bucket, b_target in bucket_targets.items():
            b_insts = [i for i in eligible if ASSET_TO_BUCKET[i.asset_class] == bucket]
            if not b_insts or b_target <= 0.005:
                continue
            n = len(b_insts)
            vols = np.array([signals.volatilities.get(i.instrument_id, 0.10) for i in b_insts], dtype=float)
            mus = np.array([signals.expected_returns.get(i.instrument_id, 0.06) for i in b_insts], dtype=float)

            bounds = []
            for i in b_insts:
                issuer_cap = (
                    self.config.sovereign_issuer_cap_bps
                    if i.issuer in self.config.sovereign_issuers
                    else self.config.single_issuer_cap_bps
                ) / 10_000.0 * 0.85
                if not i.is_liquid:
                    issuer_cap = min(issuer_cap, self.config.illiquid_bucket_cap_bps / 10_000.0 * 0.75)
                bounds.append((0.0, min(b_target, issuer_cap)))

            max_sum = sum(b[1] for b in bounds)
            eff_target = min(b_target, max_sum * 0.98)
            if eff_target <= 0.0:
                continue

            x0 = np.full(n, eff_target / n, dtype=float)

            def obj(w: np.ndarray) -> float:
                return float(0.5 * np.sum((w * vols) ** 2) - 0.15 * np.dot(w, mus))

            cons = ({"type": "eq", "fun": lambda w, t=eff_target: float(np.sum(w) - t)},)
            res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 80})
            w_opt = res.x if res.success else x0
            for inst, w_val in zip(b_insts, w_opt):
                if w_val > 0.002:
                    weights[inst.instrument_id] = float(w_val)
                    total_invested += float(w_val)

        max_investable = 1.0 - (self.config.min_cash_buffer_bps / 10_000.0 + 0.015)
        if total_invested > max_investable and total_invested > 0:
            scale = max_investable / total_invested
            weights = {k: v * scale for k, v in weights.items()}

        return weights


class RebalancerAgent:
    """Proposes cost-aware rebalance orders and forced remediation trades."""

    def __init__(
        self,
        config: ComplianceConfig,
        drift_threshold_bps: int = 350,
        min_trade_paise: int = 50_000,
    ) -> None:
        self.config = config
        self.drift_threshold_bps = drift_threshold_bps
        self.min_trade_paise = min_trade_paise
        self._order_seq = 0

    def _next_order_id(self, day: int, client_id: str) -> str:
        self._order_seq += 1
        return f"ORD-{day:03d}-{client_id}-{self._order_seq:06d}"

    def _cap_qty_to_adv(self, inst_id: str, desired_qty: Decimal, price_paise: int, snapshot: MarketSnapshot) -> Decimal:
        adv = snapshot.adv_paise.get(inst_id, 0)
        if adv <= 0:
            return desired_qty
        max_notional = mul_paise_bps(adv, self.config.max_order_adv_bps)
        max_qty = (Decimal(max_notional) / Decimal(price_paise)).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        return min(desired_qty, max_qty) if max_qty > Decimal("0") else desired_qty

    def build_remediation_orders(
        self,
        client: Client,
        account: AccountState,
        instruments: Dict[str, Instrument],
        snapshot: MarketSnapshot,
        drawdown_active: bool,
        peak_nav_paise: int = 0,
    ) -> List[Order]:
        """Generate remediation orders for unsuitable holdings, R2/R3 concentration, R5 cash, and R4 hard bands."""
        orders: List[Order] = []
        min_rating = self.config.min_rating_by_profile[client.risk_profile]
        nav = account.nav_paise(snapshot.prices_paise)
        if nav <= 0:
            return orders

        sold_instruments: set[str] = set()
        fi_sold_paise = 0

        # 1. Unsuitable / downgraded / restricted / ESG / R11 holdings -> forced sell
        for iid in sorted(account.all_positions().keys()):
            avail_qty = account.available_qty(iid)
            if avail_qty <= Decimal("0"):
                continue
            inst = instruments[iid]
            rating = snapshot.ratings.get(iid, CreditRating.NR)
            unsuitable = (
                inst.risk_class > client.risk_tolerance_max_class
                or iid in client.restricted_instruments
                or inst.sector in client.esg_exclusions
                or (bool(client.esg_exclusions) and not inst.is_esg_compliant)
                or (rating != CreditRating.NR and rating.rank < min_rating.rank)
                or (drawdown_active and inst.risk_class >= self.config.high_risk_class_threshold)
            )
            if unsuitable:
                price = snapshot.prices_paise[iid]
                sell_qty = self._cap_qty_to_adv(iid, avail_qty, price, snapshot)
                if sell_qty > Decimal("0"):
                    oid = self._next_order_id(snapshot.day, client.client_id)
                    orders.append(
                        Order(
                            order_id=oid,
                            idempotency_key=f"rem:{snapshot.day}:{client.client_id}:{iid}:{oid}",
                            client_id=client.client_id,
                            instrument_id=iid,
                            side=OrderSide.SELL,
                            quantity=sell_qty,
                            day=snapshot.day,
                            reason="Forced remediation sell",
                            is_remediation=True,
                        )
                    )
                    sold_instruments.add(iid)
                    if ASSET_TO_BUCKET[inst.asset_class] == MacroAssetBucket.FIXED_INCOME:
                        fi_sold_paise += compute_notional_paise(sell_qty, price)

        # If we sold an unsuitable fixed-income bond and KYC is valid, replace with GSEC_5Y to prevent R4 FI hard-min breach
        if fi_sold_paise > 0 and client.is_kyc_valid(snapshot.day) and "GSEC_5Y" not in client.restricted_instruments:
            gsec_price = snapshot.prices_paise["GSEC_5Y"]
            buy_budget = min(fi_sold_paise, max(0, account.available_cash_paise - mul_paise_bps(nav, self.config.min_cash_buffer_bps)))
            if buy_budget >= self.min_trade_paise:
                buy_qty = self._cap_qty_to_adv(
                    "GSEC_5Y",
                    (Decimal(buy_budget) / Decimal(gsec_price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN),
                    gsec_price,
                    snapshot,
                )
                if buy_qty > Decimal("0"):
                    oid = self._next_order_id(snapshot.day, client.client_id)
                    orders.append(
                        Order(
                            oid, f"rem-rep:{snapshot.day}:{client.client_id}:GSEC_5Y:{oid}",
                            client.client_id, "GSEC_5Y", OrderSide.BUY, buy_qty, snapshot.day,
                            "Remediation replacement G-Sec", is_remediation=True,
                        )
                    )

        if orders:
            return orders

        # 2. Check R2 (single issuer) & R3 (sector) & R5 (cash buffer) & R4 (hard bands)
        metrics = _compute_metrics(
            client, account.total_cash_paise, account.all_positions(), instruments, snapshot, self.config, peak_nav_paise
        )

        # R2 single-issuer overweight trim
        if metrics.rule_breaches.get("R2", 0) > 0:
            for iid in sorted(metrics.positions_paise.keys(), key=lambda k: metrics.positions_paise[k], reverse=True):
                inst = instruments[iid]
                cap_bps = self.config.sovereign_issuer_cap_bps if inst.issuer in self.config.sovereign_issuers else self.config.single_issuer_cap_bps
                actual_cap_p = mul_paise_bps(nav, cap_bps)
                cap_p = mul_paise_bps(nav, cap_bps - 50)
                if metrics.issuer_paise.get(inst.issuer, 0) > actual_cap_p:
                    avail_qty = account.available_qty(iid)
                    if avail_qty > Decimal("0"):
                        excess_p = metrics.issuer_paise[inst.issuer] - cap_p
                        price = snapshot.prices_paise[iid]
                        qty = min(avail_qty, (Decimal(excess_p) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN) + Decimal("0.01"))
                        qty = min(avail_qty, self._cap_qty_to_adv(iid, qty, price, snapshot))
                        if qty > Decimal("0"):
                            oid = self._next_order_id(snapshot.day, client.client_id)
                            orders.append(Order(oid, f"rem-r2:{snapshot.day}:{client.client_id}:{iid}:{oid}", client.client_id, iid, OrderSide.SELL, qty, snapshot.day, "R2 issuer trim", is_remediation=True))
                            break

        # R5 min cash shortfall trim
        if metrics.rule_breaches.get("R5", 0) > 0:
            needed = metrics.rule_breaches["R5"] + mul_paise_bps(nav, 50)
            for iid in sorted(metrics.positions_paise.keys(), key=lambda k: metrics.positions_paise[k], reverse=True):
                avail_qty = account.available_qty(iid)
                if avail_qty > Decimal("0"):
                    price = snapshot.prices_paise[iid]
                    qty = min(avail_qty, (Decimal(needed) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN) + Decimal("0.01"))
                    qty = min(avail_qty, self._cap_qty_to_adv(iid, qty, price, snapshot))
                    if qty > Decimal("0"):
                        oid = self._next_order_id(snapshot.day, client.client_id)
                        orders.append(Order(oid, f"rem-r5:{snapshot.day}:{client.client_id}:{iid}:{oid}", client.client_id, iid, OrderSide.SELL, qty, snapshot.day, "R5 cash buffer restore", is_remediation=True))
                        return orders

        # R4 hard-band remediation (when KYC valid)
        _, hard_b = detect_band_breaches(client, metrics, self.config)
        if hard_b and client.is_kyc_valid(snapshot.day):
            bands = self.config.profile_bands[client.risk_profile]
            avail_cash = max(0, account.available_cash_paise - mul_paise_bps(nav, self.config.min_cash_buffer_bps + 20))
            for bkt, lim in bands.items():
                val = metrics.bucket_paise.get(bkt, 0)
                hard_min = mul_paise_bps(nav, lim.hard_min_bps)
                hard_max = mul_paise_bps(nav, lim.hard_max_bps)
                if val < hard_min and bkt != MacroAssetBucket.CASH_LIQUID and avail_cash > self.min_trade_paise:
                    # Buy safest eligible instrument in this bucket
                    candidates = [
                        i for i in instruments.values()
                        if ASSET_TO_BUCKET[i.asset_class] == bkt
                        and i.issuer not in snapshot.defaulted_issuers
                        and i.risk_class <= client.risk_tolerance_max_class
                        and i.instrument_id not in client.restricted_instruments
                        and i.sector not in client.esg_exclusions
                        and not (client.esg_exclusions and not i.is_esg_compliant)
                        and i.is_liquid
                        and not (drawdown_active and i.risk_class >= self.config.high_risk_class_threshold)
                        and (snapshot.ratings.get(i.instrument_id, CreditRating.NR) == CreditRating.NR or snapshot.ratings[i.instrument_id].rank >= min_rating.rank)
                    ]
                    if candidates:
                        def _headroom(inst_obj: Instrument) -> int:
                            cap_b = self.config.sovereign_issuer_cap_bps if inst_obj.issuer in self.config.sovereign_issuers else self.config.single_issuer_cap_bps
                            iss_hr = mul_paise_bps(nav, cap_b - 50) - metrics.issuer_paise.get(inst_obj.issuer, 0)
                            if inst_obj.sector in self.config.exempt_sectors_from_cap:
                                return iss_hr
                            sec_cap = self.config.sovereign_sector_cap_bps if inst_obj.sector == "Sovereign" else self.config.sector_cap_bps
                            sec_hr = mul_paise_bps(nav, sec_cap - 50) - metrics.sector_paise.get(inst_obj.sector, 0)
                            return min(iss_hr, sec_hr)

                        candidates = [c for c in candidates if _headroom(c) >= self.min_trade_paise]
                        if candidates:
                            candidates.sort(key=lambda i: (-_headroom(i), i.risk_class))
                            pick = candidates[0]
                            price = snapshot.prices_paise[pick.instrument_id]
                            target_buy = min(avail_cash, _headroom(pick), (hard_min - val) + mul_paise_bps(nav, 200))
                        else:
                            pick = None
                    else:
                        pick = None
                    if pick is not None:
                        qty = self._cap_qty_to_adv(
                            pick.instrument_id,
                            (Decimal(int(target_buy * 0.98)) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN),
                            price,
                            snapshot,
                        )
                        if qty > Decimal("0"):
                            oid = self._next_order_id(snapshot.day, client.client_id)
                            orders.append(Order(oid, f"rem-r4b:{snapshot.day}:{client.client_id}:{pick.instrument_id}:{oid}", client.client_id, pick.instrument_id, OrderSide.BUY, qty, snapshot.day, f"R4 {bkt} hard-min remediation", is_remediation=True))
                            avail_cash -= compute_notional_paise(qty, price)
                elif val > hard_max and bkt != MacroAssetBucket.CASH_LIQUID:
                    b_holdings = [iid for iid in metrics.positions_paise if ASSET_TO_BUCKET[instruments[iid].asset_class] == bkt]
                    if b_holdings:
                        iid = max(b_holdings, key=lambda k: metrics.positions_paise[k])
                        avail_qty = account.available_qty(iid)
                        if avail_qty > Decimal("0"):
                            price = snapshot.prices_paise[iid]
                            excess = (val - hard_max) + mul_paise_bps(nav, 100)
                            qty = min(avail_qty, (Decimal(excess) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN))
                            qty = min(avail_qty, self._cap_qty_to_adv(iid, qty, price, snapshot))
                            if qty > Decimal("0"):
                                oid = self._next_order_id(snapshot.day, client.client_id)
                                orders.append(Order(oid, f"rem-r4s:{snapshot.day}:{client.client_id}:{iid}:{oid}", client.client_id, iid, OrderSide.SELL, qty, snapshot.day, f"R4 {bkt} hard-max remediation", is_remediation=True))

        return orders

    def propose_orders(
        self,
        client: Client,
        account: AccountState,
        target_weights: Dict[str, float],
        instruments: Dict[str, Instrument],
        snapshot: MarketSnapshot,
        drawdown_active: bool = False,
        rolling_turnover_paise: int = 0,
        peak_nav_paise: int = 0,
    ) -> List[Order]:
        rem_orders = self.build_remediation_orders(
            client, account, instruments, snapshot, drawdown_active, peak_nav_paise=peak_nav_paise
        )
        if rem_orders:
            return rem_orders

        if not client.is_kyc_valid(snapshot.day):
            return []

        nav = account.nav_paise(snapshot.prices_paise)
        if nav <= 0:
            return []

        positions = account.all_positions()
        cur_weights: Dict[str, float] = {}
        for iid, qty in positions.items():
            val = compute_notional_paise(qty, snapshot.prices_paise[iid])
            cur_weights[iid] = val / float(nav)

        all_keys = set(cur_weights) | set(target_weights)
        max_drift_bps = max((abs(cur_weights.get(k, 0.0) - target_weights.get(k, 0.0)) * 10_000.0 for k in all_keys), default=0.0)
        if snapshot.day > 2 and max_drift_bps < self.drift_threshold_bps:
            return []

        sells: List[Order] = []
        buys: List[Order] = []
        turnover_budget = max(0, mul_paise_bps(nav, self.config.monthly_turnover_cap_bps) - rolling_turnover_paise)
        used_turnover = 0

        for iid in sorted(all_keys):
            diff_w = target_weights.get(iid, 0.0) - cur_weights.get(iid, 0.0)
            if diff_w >= 0:
                continue
            avail_qty = account.available_qty(iid)
            if avail_qty <= Decimal("0"):
                continue
            price = snapshot.prices_paise[iid]
            desired_paise = int(abs(diff_w) * nav)
            if desired_paise < self.min_trade_paise:
                continue
            adv_cap = mul_paise_bps(snapshot.adv_paise.get(iid, 0), self.config.max_order_adv_bps)
            capped_paise = min(desired_paise, adv_cap, max(0, turnover_budget - used_turnover))
            if capped_paise < self.min_trade_paise:
                continue
            qty = min(avail_qty, (Decimal(capped_paise) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN))
            if qty <= Decimal("0"):
                continue
            notional = compute_notional_paise(qty, price)
            used_turnover += notional
            oid = self._next_order_id(snapshot.day, client.client_id)
            sells.append(
                Order(oid, f"reb:{snapshot.day}:{client.client_id}:{iid}:{oid}", client.client_id, iid, OrderSide.SELL, qty, snapshot.day, "Rebalance trim")
            )

        min_cash = mul_paise_bps(nav, self.config.min_cash_buffer_bps + 50)
        avail_cash = max(0, account.available_cash_paise - min_cash)
        for iid in sorted(target_weights.keys()):
            diff_w = target_weights[iid] - cur_weights.get(iid, 0.0)
            if diff_w <= 0:
                continue
            price = snapshot.prices_paise[iid]
            desired_paise = int(diff_w * nav)
            if desired_paise < self.min_trade_paise:
                continue
            adv_cap = mul_paise_bps(snapshot.adv_paise.get(iid, 0), self.config.max_order_adv_bps)
            cash_cap = int(avail_cash * 0.98)
            capped_paise = min(desired_paise, adv_cap, cash_cap, max(0, turnover_budget - used_turnover))
            if capped_paise < self.min_trade_paise:
                continue
            qty = (Decimal(capped_paise) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
            if qty <= Decimal("0"):
                continue
            notional = compute_notional_paise(qty, price)
            avail_cash -= notional
            used_turnover += notional
            oid = self._next_order_id(snapshot.day, client.client_id)
            buys.append(
                Order(oid, f"reb:{snapshot.day}:{client.client_id}:{iid}:{oid}", client.client_id, iid, OrderSide.BUY, qty, snapshot.day, "Rebalance buy")
            )

        return sells + buys


class RiskMonitorAgent:
    """Tracks volatility, VaR(95%), drawdown, and issuer concentration per account."""

    def __init__(self) -> None:
        self._nav_history: Dict[str, List[int]] = {}
        self._peak_nav: Dict[str, int] = {}

    def peak_nav(self, client_id: str) -> int:
        return self._peak_nav.get(client_id, 0)

    def update(self, client_id: str, account: AccountState, snapshot: MarketSnapshot) -> ClientRiskMetrics:
        nav = account.nav_paise(snapshot.prices_paise)
        hist = self._nav_history.setdefault(client_id, [])
        hist.append(nav)
        peak = max(self._peak_nav.get(client_id, 0), nav)
        self._peak_nav[client_id] = peak

        dd_bps = ((peak - nav) * 10_000) // peak if peak > 0 else 0
        if len(hist) >= 10:
            arr = np.asarray(hist[-60:], dtype=float)
            rets = np.diff(arr) / np.maximum(arr[:-1], 1.0)
            ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0))
            var_95 = int(round(max(0.0, -float(np.percentile(rets, 5))) * 10_000.0))
        else:
            ann_vol = 0.0
            var_95 = 0

        hhi = 0.0
        if nav > 0:
            for iid, qty in account.all_positions().items():
                w = compute_notional_paise(qty, snapshot.prices_paise[iid]) / float(nav)
                hhi += w * w

        return ClientRiskMetrics(
            day=snapshot.day,
            nav_paise=nav,
            peak_nav_paise=peak,
            drawdown_bps=dd_bps,
            annualized_vol=ann_vol,
            var_95_bps=var_95,
            hhi_concentration=hhi,
        )
