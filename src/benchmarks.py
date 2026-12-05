"""Benchmark runner & static-allocation baseline for APMS."""

from __future__ import annotations

import json
import os
import platform
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.auditor import AuditReport, IndependentAuditor
from src.clients import generate_clients
from src.compliance_config import ComplianceConfig
from src.execution import ExecutionSimulator
from src.ledger import Ledger
from src.models import Order, OrderSide, RiskProfile
from src.orchestrator import Orchestrator, SimulationResult
from src.scenarios import ScenarioInjector
from src.simulator import MarketSimulator


@dataclass(frozen=True)
class ProfileMetrics:
    profile: str
    num_clients: int
    managed_sharpe: float
    baseline_sharpe: float
    managed_max_drawdown_pct: float
    baseline_max_drawdown_pct: float
    managed_annual_turnover_pct: float
    managed_total_costs_paise: int
    baseline_total_costs_paise: int
    tracking_error_pct: float


def _profile_daily_returns(nav_series: Dict[str, List[int]], clients_by_profile: List[str]) -> np.ndarray:
    """Equal-weighted daily return series across clients in a profile."""
    if not clients_by_profile:
        return np.zeros(1, dtype=float)
    mat = np.array([nav_series[cid] for cid in clients_by_profile], dtype=float)
    total_nav = np.sum(mat, axis=0)
    rets = np.diff(total_nav) / np.maximum(total_nav[:-1], 1.0)
    return rets


def _sharpe(rets: np.ndarray, rf_annual: float = 0.06) -> float:
    if len(rets) < 2:
        return 0.0
    rf_daily = rf_annual / 252.0
    excess = rets - rf_daily
    std = float(np.std(excess, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(252.0))


def _max_drawdown_pct(navs: np.ndarray) -> float:
    if len(navs) == 0:
        return 0.0
    peaks = np.maximum.accumulate(navs)
    dds = (peaks - navs) / np.maximum(peaks, 1.0)
    return float(np.max(dds) * 100.0)


def run_static_baseline(
    seed: int = 42,
    num_clients: int = 50,
    num_days: int = 504,
    scenario_schedule=None,
) -> tuple[Dict[str, List[int]], Dict[str, int]]:
    """Run a buy-and-hold static-allocation baseline on the exact same market & cost model."""
    sim = MarketSimulator(seed=seed)
    clients = generate_clients(num_clients=num_clients, seed=seed, horizon_days=num_days)
    ledger = Ledger()
    for c in clients:
        ledger.create_account(c.client_id, initial_cash_paise=c.initial_cash_paise, day=0)
    execution = ExecutionSimulator()

    static_weights: Dict[RiskProfile, Dict[str, float]] = {
        RiskProfile.CONSERVATIVE: {"GSEC_5Y": 0.45, "BOND_AAA_FIN": 0.15, "EQ_LARGE_TECH": 0.10, "EQ_LARGE_FIN": 0.05, "GOLD_ETF": 0.05, "LIQ_FUND": 0.15},
        RiskProfile.MODERATE: {"GSEC_5Y": 0.30, "BOND_AAA_FIN": 0.10, "EQ_LARGE_TECH": 0.18, "EQ_LARGE_FIN": 0.15, "EQ_MID_HEALTH": 0.09, "GOLD_ETF": 0.08, "LIQ_FUND": 0.05},
        RiskProfile.AGGRESSIVE: {"GSEC_5Y": 0.15, "EQ_LARGE_TECH": 0.25, "EQ_LARGE_FIN": 0.25, "EQ_MID_HEALTH": 0.20, "GOLD_ETF": 0.07, "LIQ_FUND": 0.03},
    }

    nav_series: Dict[str, List[int]] = {c.client_id: [] for c in clients}
    costs_by_client: Dict[str, int] = {c.client_id: 0 for c in clients}

    for day in range(1, num_days + 1):
        ledger.settle_due(day)
        shock = scenario_schedule.shocks_by_day.get(day) if scenario_schedule else None
        snap = sim.step(shock=shock)

        if day == 1:
            for c in clients:
                acct = ledger.get_account(c.client_id)
                nav = acct.nav_paise(snap.prices_paise)
                orders: List[Order] = []
                for iid, w in static_weights[c.risk_profile].items():
                    if iid in c.restricted_instruments:
                        continue
                    price = snap.prices_paise[iid]
                    qty = (Decimal(int(nav * w * 0.98)) / Decimal(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
                    if qty > Decimal("0"):
                        orders.append(
                            Order(f"BASE-{c.client_id}-{iid}", f"base:{c.client_id}:{iid}", c.client_id, iid, OrderSide.BUY, qty, day)
                        )
                fills = execution.execute_batch(orders, snap)
                for f in fills:
                    ledger.apply_fill(f)
                    costs_by_client[c.client_id] += f.fee_paise + f.slippage_paise

        for c in clients:
            nav_series[c.client_id].append(ledger.get_account(c.client_id).nav_paise(snap.prices_paise))

    return nav_series, costs_by_client


def run_benchmarks(
    seed: int = 42,
    num_clients: int = 50,
    num_days: int = 504,
    output_json_path: Optional[Path] = Path("benchmarks/results.json"),
    with_scenarios: bool = True,
) -> tuple[Dict[str, object], SimulationResult, Dict[str, List[int]], AuditReport]:
    """Execute managed + static baseline runs, compute benchmarks, and write results.json."""
    config = ComplianceConfig()
    clients_preview = generate_clients(num_clients=num_clients, seed=seed, horizon_days=num_days)
    sched = ScenarioInjector.build_standard_adversarial_schedule([c.client_id for c in clients_preview]) if with_scenarios else None

    orch = Orchestrator(seed=seed, num_clients=num_clients, num_days=num_days, config=config, scenario_schedule=sched)
    sim_res = orch.run()
    audit_rep = IndependentAuditor(config).audit(sim_res)
    base_navs, base_costs = run_static_baseline(seed=seed, num_clients=num_clients, num_days=num_days, scenario_schedule=sched)

    dec_lats = np.asarray(sim_res.decision_latencies_ms, dtype=float) if sim_res.decision_latencies_ms else np.zeros(1)
    gate_lats = np.asarray(sim_res.gate_latencies_ms, dtype=float) if sim_res.gate_latencies_ms else np.zeros(1)

    total_dec_ms = float(np.sum(dec_lats))
    total_gate_ms = float(np.sum(gate_lats))
    gate_overhead_pct = (total_gate_ms / total_dec_ms * 100.0) if total_dec_ms > 0 else 0.0

    account_days = num_clients * num_days
    throughput = account_days / max(sim_res.wall_time_sec, 1e-6)

    # Per-profile metrics
    by_prof: Dict[RiskProfile, List[str]] = defaultdict(list)
    for c in sim_res.clients:
        by_prof[c.risk_profile].append(c.client_id)

    profile_metrics: List[ProfileMetrics] = []
    for prof in (RiskProfile.CONSERVATIVE, RiskProfile.MODERATE, RiskProfile.AGGRESSIVE):
        cids = by_prof.get(prof, [])
        if not cids:
            continue
        m_rets = _profile_daily_returns(sim_res.nav_series, cids)
        b_rets = _profile_daily_returns(base_navs, cids)
        m_nav_agg = np.sum(np.array([sim_res.nav_series[cid] for cid in cids], dtype=float), axis=0)
        b_nav_agg = np.sum(np.array([base_navs[cid] for cid in cids], dtype=float), axis=0)

        te_pct = float(np.std(m_rets - b_rets, ddof=1) * np.sqrt(252.0) * 100.0) if len(m_rets) > 1 else 0.0
        avg_nav = float(np.mean(m_nav_agg))
        total_traded = sum(sim_res.total_traded_paise[cid] for cid in cids)
        ann_turnover = (total_traded / max(avg_nav, 1.0)) * (252.0 / max(num_days, 1)) * 100.0

        profile_metrics.append(
            ProfileMetrics(
                profile=prof.value,
                num_clients=len(cids),
                managed_sharpe=round(_sharpe(m_rets), 4),
                baseline_sharpe=round(_sharpe(b_rets), 4),
                managed_max_drawdown_pct=round(_max_drawdown_pct(m_nav_agg), 2),
                baseline_max_drawdown_pct=round(_max_drawdown_pct(b_nav_agg), 2),
                managed_annual_turnover_pct=round(ann_turnover, 2),
                managed_total_costs_paise=sum(sim_res.total_costs_paise[cid] for cid in cids),
                baseline_total_costs_paise=sum(base_costs[cid] for cid in cids),
                tracking_error_pct=round(te_pct, 2),
            )
        )

    summary = sim_res.audit_log.summary_counts()
    proposed_total = max(1, summary["PROPOSED"])
    block_counts = sim_res.audit_log.block_counts_by_rule()
    block_rates_pct = {r: round(cnt / proposed_total * 100.0, 2) for r, cnt in block_counts.items()}

    rem_durs = sim_res.remediation_durations
    results: Dict[str, object] = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
            "seed": seed,
            "num_clients": num_clients,
            "num_days": num_days,
            "risk_free_rate_annual": 0.06,
            "fee_bps": 5,
            "base_slippage_bps": 3,
            "with_adversarial_scenarios": with_scenarios,
        },
        "performance": {
            "wall_time_sec": round(sim_res.wall_time_sec, 3),
            "throughput_account_days_per_sec": round(throughput, 1),
            "decision_latency_ms": {
                "p50": round(float(np.percentile(dec_lats, 50)), 4),
                "p95": round(float(np.percentile(dec_lats, 95)), 4),
                "p99": round(float(np.percentile(dec_lats, 99)), 4),
            },
            "gate_latency_ms": {
                "p50": round(float(np.percentile(gate_lats, 50)), 4),
                "p95": round(float(np.percentile(gate_lats, 95)), 4),
                "p99": round(float(np.percentile(gate_lats, 99)), 4),
            },
            "gate_overhead_pct_of_decision": round(gate_overhead_pct, 2),
        },
        "compliance_and_audit": {
            "auditor_passed": audit_rep.passed,
            "active_breaches": audit_rep.total_active_breaches,
            "unremedied_passive_breaches": audit_rep.unremedied_passive_breaches,
            "rogue_orders_approved": audit_rep.rogue_orders_approved,
            "ledger_hash": audit_rep.ledger_hash,
            "total_journal_entries": audit_rep.total_journal_entries,
            "audit_decision_counts": summary,
            "block_counts_by_rule": block_counts,
            "block_rate_pct_by_rule": block_rates_pct,
            "passive_breach_remediation": {
                "count": len(rem_durs),
                "mean_days": round(float(np.mean(rem_durs)), 2) if rem_durs else 0.0,
                "max_days": max(rem_durs) if rem_durs else 0,
                "grace_period_days": config.grace_period_days,
            },
        },
        "profile_metrics": [asdict(pm) for pm in profile_metrics],
    }

    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results, sim_res, base_navs, audit_rep
