"""Deterministic, pure, fail-closed Compliance Gate (R1–R11).

- No LLM calls, no I/O, no randomness.
- Evaluates the POST-TRADE state including ALL orders in the same batch.
- Fail closed: any exception, invalid input, unknown instrument, or NaN => REJECT.
- Breach-reducing orders are always allowed (including under R9 turnover / R10 KYC freeze).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

from src.compliance_config import ASSET_TO_BUCKET, ComplianceConfig, MacroAssetBucket
from src.ledger import AccountState
from src.models import Client, CreditRating, Instrument, MarketSnapshot, Order, OrderSide
from src.money import compute_notional_paise, ensure_non_negative_paise, mul_paise_bps


@dataclass(frozen=True)
class GateDecision:
    approved: bool
    status: str  # "APPROVED" | "REJECTED"
    rule_ids: Tuple[str, ...]
    reasons: Tuple[str, ...]
    is_remediation: bool
    post_trade_nav_paise: int
    soft_band_breaches: Tuple[str, ...] = ()
    hard_band_breaches: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PortfolioSnapshotMetrics:
    nav_paise: int
    cash_paise: int
    positions_paise: Dict[str, int]
    issuer_paise: Dict[str, int]
    sector_paise: Dict[str, int]
    bucket_paise: Dict[str, int]
    illiquid_paise: int
    rule_breaches: Dict[str, int]  # rule_id -> excess severity in paise (or count)


def _compute_metrics(
    client: Client,
    cash_paise: int,
    positions: Dict[str, Decimal],
    instruments: Dict[str, Instrument],
    snapshot: MarketSnapshot,
    config: ComplianceConfig,
    peak_nav_paise: int,
) -> PortfolioSnapshotMetrics:
    pos_paise: Dict[str, int] = {}
    issuer_paise: Dict[str, int] = {}
    sector_paise: Dict[str, int] = {}
    bucket_paise: Dict[str, int] = {
        MacroAssetBucket.EQUITY: 0,
        MacroAssetBucket.FIXED_INCOME: 0,
        MacroAssetBucket.GOLD: 0,
        MacroAssetBucket.CASH_LIQUID: cash_paise,
    }
    illiquid_paise = 0

    total_holdings_paise = 0
    for inst_id, qty in positions.items():
        if qty == Decimal("0"):
            continue
        if qty < Decimal("0"):
            raise ValueError(f"Negative position for {inst_id}: {qty}")
        inst = instruments[inst_id]
        price = snapshot.prices_paise[inst_id]
        val = compute_notional_paise(qty, price)
        pos_paise[inst_id] = val
        total_holdings_paise += val

        issuer_paise[inst.issuer] = issuer_paise.get(inst.issuer, 0) + val
        sector_paise[inst.sector] = sector_paise.get(inst.sector, 0) + val
        bkt = ASSET_TO_BUCKET[inst.asset_class]
        bucket_paise[bkt] = bucket_paise.get(bkt, 0) + val
        if not inst.is_liquid:
            illiquid_paise += val

    nav_paise = cash_paise + total_holdings_paise
    breaches: Dict[str, int] = {}

    if nav_paise <= 0:
        breaches["R5"] = 1
        return PortfolioSnapshotMetrics(
            nav_paise=nav_paise,
            cash_paise=cash_paise,
            positions_paise=pos_paise,
            issuer_paise=issuer_paise,
            sector_paise=sector_paise,
            bucket_paise=bucket_paise,
            illiquid_paise=illiquid_paise,
            rule_breaches=breaches,
        )

    # R1: Suitability
    r1_excess = 0
    for inst_id, val in pos_paise.items():
        if instruments[inst_id].risk_class > client.risk_tolerance_max_class:
            r1_excess += val
    if r1_excess > 0:
        breaches["R1"] = r1_excess

    # R2: Single-issuer cap
    r2_excess = 0
    for issuer, val in issuer_paise.items():
        cap_bps = (
            config.sovereign_issuer_cap_bps
            if issuer in config.sovereign_issuers
            else config.single_issuer_cap_bps
        )
        limit_paise = mul_paise_bps(nav_paise, cap_bps)
        if val > limit_paise:
            r2_excess += val - limit_paise
    if r2_excess > 0:
        breaches["R2"] = r2_excess

    # R3: Sector cap
    r3_excess = 0
    for sector, val in sector_paise.items():
        if sector in config.exempt_sectors_from_cap:
            continue
        cap_bps = (
            config.sovereign_sector_cap_bps
            if sector == "Sovereign"
            else config.sector_cap_bps
        )
        limit_paise = mul_paise_bps(nav_paise, cap_bps)
        if val > limit_paise:
            r3_excess += val - limit_paise
    if r3_excess > 0:
        breaches["R3"] = r3_excess

    # R4: Hard asset-class bands
    r4_excess = 0
    bands = config.profile_bands[client.risk_profile]
    for bkt, lim in bands.items():
        val = bucket_paise.get(bkt, 0)
        hard_min = mul_paise_bps(nav_paise, lim.hard_min_bps)
        hard_max = mul_paise_bps(nav_paise, lim.hard_max_bps)
        if val < hard_min:
            r4_excess += hard_min - val
        elif val > hard_max:
            r4_excess += val - hard_max
    if r4_excess > 0:
        breaches["R4"] = r4_excess

    # R5: Min cash buffer
    min_cash = mul_paise_bps(nav_paise, config.min_cash_buffer_bps)
    if cash_paise < min_cash:
        breaches["R5"] = min_cash - cash_paise

    # R6: Restricted & ESG exclusions
    r6_excess = 0
    for inst_id, val in pos_paise.items():
        inst = instruments[inst_id]
        if inst_id in client.restricted_instruments:
            r6_excess += val
        elif inst.sector in client.esg_exclusions or (client.esg_exclusions and not inst.is_esg_compliant):
            r6_excess += val
    if r6_excess > 0:
        breaches["R6"] = r6_excess

    # R7: Min credit rating per profile (for rated instruments)
    r7_excess = 0
    min_rating = config.min_rating_by_profile[client.risk_profile]
    for inst_id, val in pos_paise.items():
        rating = snapshot.ratings.get(inst_id, CreditRating.NR)
        if rating != CreditRating.NR and rating.rank < min_rating.rank:
            r7_excess += val
    if r7_excess > 0:
        breaches["R7"] = r7_excess

    # R8: Illiquid bucket cap
    illiquid_cap = mul_paise_bps(nav_paise, config.illiquid_bucket_cap_bps)
    if illiquid_paise > illiquid_cap:
        breaches["R8"] = illiquid_paise - illiquid_cap

    # R11: Drawdown circuit breaker (excess high-risk holdings during drawdown)
    if peak_nav_paise > 0:
        dd_limit = mul_paise_bps(peak_nav_paise, config.drawdown_limit_bps_by_profile[client.risk_profile])
        if peak_nav_paise - nav_paise >= dd_limit:
            hr_val = sum(
                val
                for inst_id, val in pos_paise.items()
                if instruments[inst_id].risk_class >= config.high_risk_class_threshold
            )
            if hr_val > 0:
                breaches["R11"] = hr_val

    return PortfolioSnapshotMetrics(
        nav_paise=nav_paise,
        cash_paise=cash_paise,
        positions_paise=pos_paise,
        issuer_paise=issuer_paise,
        sector_paise=sector_paise,
        bucket_paise=bucket_paise,
        illiquid_paise=illiquid_paise,
        rule_breaches=breaches,
    )


def detect_band_breaches(
    client: Client,
    metrics: PortfolioSnapshotMetrics,
    config: ComplianceConfig,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return (soft_band_breaches, hard_band_breaches) for R4."""
    soft: List[str] = []
    hard: List[str] = []
    if metrics.nav_paise <= 0:
        return ((), ("ALL:ZERO_NAV",))
    bands = config.profile_bands[client.risk_profile]
    for bkt, lim in bands.items():
        val = metrics.bucket_paise.get(bkt, 0)
        hard_min = mul_paise_bps(metrics.nav_paise, lim.hard_min_bps)
        hard_max = mul_paise_bps(metrics.nav_paise, lim.hard_max_bps)
        soft_min = mul_paise_bps(metrics.nav_paise, lim.soft_min_bps)
        soft_max = mul_paise_bps(metrics.nav_paise, lim.soft_max_bps)
        if val < hard_min or val > hard_max:
            hard.append(f"{bkt}:HARD")
        elif val < soft_min or val > soft_max:
            soft.append(f"{bkt}:SOFT")
    return (tuple(soft), tuple(hard))


def evaluate_batch(
    client: Client,
    account: AccountState,
    orders: Sequence[Order],
    instruments: Dict[str, Instrument],
    snapshot: MarketSnapshot,
    config: ComplianceConfig,
    rolling_turnover_paise: int = 0,
    peak_nav_paise: int = 0,
    estimated_cost_paise_by_order: Optional[Dict[str, int]] = None,
) -> GateDecision:
    """Pure, deterministic, fail-closed post-trade compliance gate for a batch of orders."""
    try:
        if client is None or account is None or snapshot is None or config is None:
            return GateDecision(False, "REJECTED", ("FAIL_CLOSED",), ("Missing required gate input",), False, 0)
        if client.client_id != account.client_id:
            return GateDecision(False, "REJECTED", ("FAIL_CLOSED",), ("Client/account ID mismatch",), False, 0)
        if not orders:
            return GateDecision(False, "REJECTED", ("FAIL_CLOSED",), ("Empty order batch",), False, 0)

        ensure_non_negative_paise(rolling_turnover_paise, "rolling_turnover_paise")
        ensure_non_negative_paise(peak_nav_paise, "peak_nav_paise")

        # Validate every order & build pre-trade state
        pre_cash = account.total_cash_paise
        pre_avail_cash = account.available_cash_paise
        pre_positions = account.all_positions()

        for o in orders:
            if o.client_id != client.client_id:
                return GateDecision(False, "REJECTED", ("FAIL_CLOSED",), ("Order client_id mismatch",), False, 0)
            if o.instrument_id not in instruments or o.instrument_id not in snapshot.prices_paise:
                return GateDecision(
                    False, "REJECTED", ("FAIL_CLOSED",), (f"Unknown instrument {o.instrument_id}",), False, 0
                )
            if not isinstance(o.quantity, Decimal) or not o.quantity.is_finite() or o.quantity <= Decimal("0"):
                return GateDecision(
                    False, "REJECTED", ("FAIL_CLOSED",), (f"Invalid order quantity {o.quantity}",), False, 0
                )
            if snapshot.prices_paise[o.instrument_id] <= 0:
                return GateDecision(
                    False, "REJECTED", ("FAIL_CLOSED",), (f"Invalid price for {o.instrument_id}",), False, 0
                )

        pre_metrics = _compute_metrics(
            client, pre_cash, pre_positions, instruments, snapshot, config, peak_nav_paise
        )

        # Simulate post-trade state across ALL orders in the batch
        post_avail_cash = pre_avail_cash
        post_cash = pre_cash
        post_positions = dict(pre_positions)
        avail_positions = {k: account.available_qty(k) for k in set(pre_positions) | {o.instrument_id for o in orders}}

        batch_notional_paise = 0
        per_inst_order_notional: Dict[str, int] = {}
        has_buy = False

        for o in orders:
            price = snapshot.prices_paise[o.instrument_id]
            notional = compute_notional_paise(o.quantity, price)
            cost = estimated_cost_paise_by_order.get(o.order_id, 0) if estimated_cost_paise_by_order else 0
            ensure_non_negative_paise(cost, "estimated_cost_paise")
            batch_notional_paise += notional
            per_inst_order_notional[o.instrument_id] = per_inst_order_notional.get(o.instrument_id, 0) + notional

            if o.side == OrderSide.BUY:
                has_buy = True
                total_debit = notional + cost
                post_avail_cash -= total_debit
                post_cash -= total_debit
                post_positions[o.instrument_id] = post_positions.get(o.instrument_id, Decimal("0")) + o.quantity
            else:
                avail_positions[o.instrument_id] = avail_positions.get(o.instrument_id, Decimal("0")) - o.quantity
                if avail_positions[o.instrument_id] < Decimal("0"):
                    return GateDecision(
                        False,
                        "REJECTED",
                        ("R5",),
                        (f"R5: Short selling or selling unsettled {o.instrument_id} is forbidden",),
                        False,
                        pre_metrics.nav_paise,
                    )
                net_proceeds = notional - cost
                if net_proceeds < 0:
                    return GateDecision(
                        False, "REJECTED", ("R5",), ("R5: Negative net sell proceeds",), False, pre_metrics.nav_paise
                    )
                post_cash += net_proceeds
                post_positions[o.instrument_id] = post_positions.get(o.instrument_id, Decimal("0")) - o.quantity
                if post_positions[o.instrument_id] == Decimal("0"):
                    del post_positions[o.instrument_id]

        # R5: No leverage / no negative available cash
        if post_avail_cash < 0 or post_cash < 0:
            return GateDecision(
                False,
                "REJECTED",
                ("R5",),
                (f"R5: Insufficient cash (no leverage): post_avail_cash={post_avail_cash}",),
                False,
                pre_metrics.nav_paise,
            )

        post_metrics = _compute_metrics(
            client, post_cash, post_positions, instruments, snapshot, config, peak_nav_paise
        )

        # Check if batch strictly reduces any pre-existing breach
        reduces_existing_breach = any(
            post_metrics.rule_breaches.get(r, 0) < pre_val
            for r, pre_val in pre_metrics.rule_breaches.items()
        )
        is_remediation_batch = reduces_existing_breach or all(o.is_remediation for o in orders)

        triggered_rules: List[str] = []
        reasons: List[str] = []

        # R10: KYC validity (freezes new buys; breach-reducing sells still allowed)
        if not client.is_kyc_valid(snapshot.day):
            if has_buy or not reduces_existing_breach:
                triggered_rules.append("R10")
                reasons.append(f"R10: KYC expired or inactive on day {snapshot.day}; only remediation sells allowed")

        # R8: Per-order ADV liquidity limit (allow remediation sells only if non-defaulted? Defaulted has ADV=0; block buys > ADV)
        for inst_id, ord_notional in per_inst_order_notional.items():
            adv = snapshot.adv_paise.get(inst_id, 0)
            max_ord = mul_paise_bps(adv, config.max_order_adv_bps)
            if ord_notional > max_ord:
                # Remediation sells of defaulted/frozen assets may exceed ADV=0 only if explicitly remediation;
                # otherwise enforce ADV cap strictly.
                if not (reduces_existing_breach and not has_buy and adv == 0):
                    triggered_rules.append("R8")
                    reasons.append(
                        f"R8: Order notional {ord_notional} exceeds {config.max_order_adv_bps}bps ADV limit {max_ord} for {inst_id}"
                    )

        # R9: Monthly turnover cap (waived for pure breach-reducing remediation)
        if not reduces_existing_breach:
            turnover_cap = mul_paise_bps(pre_metrics.nav_paise, config.monthly_turnover_cap_bps)
            if rolling_turnover_paise + batch_notional_paise > turnover_cap:
                triggered_rules.append("R9")
                reasons.append(
                    f"R9: Rolling turnover {rolling_turnover_paise + batch_notional_paise} exceeds monthly cap {turnover_cap}"
                )

        # Compare pre vs post portfolio-level rules: R1, R2, R3, R4, R5, R6, R7, R8(illiquid), R11
        for rule_id in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R11"):
            pre_v = pre_metrics.rule_breaches.get(rule_id, 0)
            post_v = post_metrics.rule_breaches.get(rule_id, 0)
            if post_v > 0:
                if pre_v == 0:
                    triggered_rules.append(rule_id)
                    reasons.append(f"{rule_id}: Post-trade state creates new breach (excess={post_v} paise)")
                elif post_v > pre_v:
                    triggered_rules.append(rule_id)
                    reasons.append(f"{rule_id}: Post-trade state worsens existing breach ({pre_v} -> {post_v})")
                elif not reduces_existing_breach and rule_id == "R11" and has_buy:
                    # During drawdown circuit breaker, block new high-risk buys even if unchanged
                    triggered_rules.append("R11")
                    reasons.append("R11: Drawdown circuit breaker active; high-risk buys blocked")

        # Also block BUY of high-risk instruments during R11 drawdown even if pre_v was 0 (e.g. buying first risky asset)
        if peak_nav_paise > 0 and has_buy:
            dd_limit = mul_paise_bps(peak_nav_paise, config.drawdown_limit_bps_by_profile[client.risk_profile])
            if peak_nav_paise - pre_metrics.nav_paise >= dd_limit:
                for o in orders:
                    if o.side == OrderSide.BUY and instruments[o.instrument_id].risk_class >= config.high_risk_class_threshold:
                        if "R11" not in triggered_rules:
                            triggered_rules.append("R11")
                            reasons.append(
                                f"R11: Drawdown circuit breaker active; cannot buy risk_class {instruments[o.instrument_id].risk_class} {o.instrument_id}"
                            )

        # Deduplicate rule IDs preserving order
        uniq_rules = tuple(dict.fromkeys(triggered_rules))
        soft_b, hard_b = detect_band_breaches(client, post_metrics, config)

        if uniq_rules:
            return GateDecision(
                approved=False,
                status="REJECTED",
                rule_ids=uniq_rules,
                reasons=tuple(reasons),
                is_remediation=is_remediation_batch,
                post_trade_nav_paise=post_metrics.nav_paise,
                soft_band_breaches=soft_b,
                hard_band_breaches=hard_b,
            )

        return GateDecision(
            approved=True,
            status="APPROVED",
            rule_ids=(),
            reasons=("Approved",),
            is_remediation=is_remediation_batch,
            post_trade_nav_paise=post_metrics.nav_paise,
            soft_band_breaches=soft_b,
            hard_band_breaches=hard_b,
        )
    except Exception as exc:
        # Fail closed on any unexpected error
        return GateDecision(
            approved=False,
            status="REJECTED",
            rule_ids=("FAIL_CLOSED",),
            reasons=(f"Gate error (fail-closed): {type(exc).__name__}: {exc}",),
            is_remediation=False,
            post_trade_nav_paise=0,
        )
