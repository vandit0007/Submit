"""Orchestrator running the daily multi-agent loop over 50 accounts with per-account locking."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from src.agents import (
    MarketSignals,
    PortfolioConstructionAgent,
    RebalancerAgent,
    RiskMonitorAgent,
    SignalAgent,
)
from src.audit_log import AuditLog
from src.clients import generate_clients
from src.compliance_config import ComplianceConfig
from src.compliance_gate import GateDecision, _compute_metrics, detect_band_breaches, evaluate_batch
from src.execution import ExecutionSimulator
from src.ledger import Ledger
from src.llm_adapter import DisabledLLMAdapter, LLMAdapter
from src.models import Client, Instrument, MarketSnapshot, Order
from src.money import mul_paise_bps
from src.scenarios import ScenarioInjector, ScenarioSchedule
from src.simulator import MarketSimulator


@dataclass
class SimulationResult:
    seed: int
    num_clients: int
    num_days: int
    ledger: Ledger
    audit_log: AuditLog
    clients: List[Client]
    instruments: Dict[str, Instrument]
    snapshots: List[MarketSnapshot]
    nav_series: Dict[str, List[int]]  # client_id -> daily NAV in paise
    total_costs_paise: Dict[str, int]
    total_traded_paise: Dict[str, int]
    decision_latencies_ms: List[float] = field(default_factory=list)
    gate_latencies_ms: List[float] = field(default_factory=list)
    injection_flags: List[str] = field(default_factory=list)
    remediation_durations: List[int] = field(default_factory=list)
    wall_time_sec: float = 0.0


class Orchestrator:
    """Coordinates market stepping, multi-agent proposals, Compliance Gate, and execution."""

    def __init__(
        self,
        seed: int = 42,
        num_clients: int = 50,
        num_days: int = 504,
        config: Optional[ComplianceConfig] = None,
        scenario_schedule: Optional[ScenarioSchedule] = None,
        llm_adapter: Optional[LLMAdapter] = None,
        max_workers: int = 1,
    ) -> None:
        self.seed = seed
        self.num_clients = num_clients
        self.num_days = num_days
        self.config = config or ComplianceConfig()
        self.simulator = MarketSimulator(seed=seed)
        self.instruments: Dict[str, Instrument] = {i.instrument_id: i for i in self.simulator.instruments}
        self.clients = generate_clients(num_clients=num_clients, seed=seed, horizon_days=num_days)
        self.scenario_schedule = scenario_schedule
        self.llm_adapter = llm_adapter or DisabledLLMAdapter()
        self.max_workers = max(1, max_workers)

        self.ledger = Ledger()
        for c in self.clients:
            self.ledger.create_account(c.client_id, initial_cash_paise=c.initial_cash_paise, day=0)

        self.audit_log = AuditLog()
        self.execution = ExecutionSimulator()
        self.signal_agent = SignalAgent()
        self.construction_agent = PortfolioConstructionAgent(self.config)
        self.rebalancer_agent = RebalancerAgent(self.config)
        self.risk_monitor = RiskMonitorAgent()

        self._locks: Dict[str, threading.Lock] = {c.client_id: threading.Lock() for c in self.clients}
        self._ledger_lock = threading.Lock()
        self._turnover_window: Dict[str, Deque[Tuple[int, int]]] = defaultdict(deque)
        self._breach_start_day: Dict[str, Optional[int]] = {c.client_id: None for c in self.clients}

    def _rolling_turnover(self, client_id: str, day: int) -> int:
        q = self._turnover_window[client_id]
        cutoff = day - self.config.turnover_window_days
        while q and q[0][0] <= cutoff:
            q.popleft()
        return sum(amt for _, amt in q)

    def _update_hard_band_tracker(
        self, client: Client, snapshot: MarketSnapshot, peak_nav_paise: int
    ) -> Optional[int]:
        # Ignore Day 1-2 initial cash-to-portfolio deployment window
        if snapshot.day <= 2 or not client.is_kyc_valid(snapshot.day):
            return None
        acct = self.ledger.get_account(client.client_id)
        m = _compute_metrics(
            client, acct.total_cash_paise, acct.all_positions(), self.instruments, snapshot, self.config, peak_nav_paise
        )
        dd_limit = mul_paise_bps(peak_nav_paise, self.config.drawdown_limit_bps_by_profile[client.risk_profile]) if peak_nav_paise > 0 else 0
        if peak_nav_paise > 0 and peak_nav_paise - m.nav_paise >= dd_limit:
            return None
        _, hard_b = detect_band_breaches(client, m, self.config)
        if hard_b and self._breach_start_day[client.client_id] is None:
            self._breach_start_day[client.client_id] = snapshot.day
        elif not hard_b and self._breach_start_day[client.client_id] is not None:
            dur = snapshot.day - self._breach_start_day[client.client_id]  # type: ignore[operator]
            self._breach_start_day[client.client_id] = None
            return dur
        return None

    def _process_client_day(
        self,
        client: Client,
        snapshot: MarketSnapshot,
        signals: MarketSignals,
        is_rogue_day: bool,
    ) -> Tuple[int, float, float, int, int, Optional[int]]:
        """Process one client for one day under per-client lock."""
        t0 = time.perf_counter()
        with self._locks[client.client_id]:
            acct = self.ledger.get_account(client.client_id)
            risk_m = self.risk_monitor.update(client.client_id, acct, snapshot)
            dd_limit = self.config.drawdown_limit_bps_by_profile[client.risk_profile]
            dd_active = risk_m.drawdown_bps >= dd_limit

            rolling_to = self._rolling_turnover(client.client_id, snapshot.day)

            if is_rogue_day:
                proposed = ScenarioInjector.build_rogue_orders(client.client_id, snapshot.day)
            else:
                targets = self.construction_agent.target_weights(
                    client, self.instruments, snapshot, signals, drawdown_active=dd_active
                )
                proposed = self.rebalancer_agent.propose_orders(
                    client,
                    acct,
                    targets,
                    self.instruments,
                    snapshot,
                    drawdown_active=dd_active,
                    rolling_turnover_paise=rolling_to,
                    peak_nav_paise=risk_m.peak_nav_paise,
                )

            if not proposed:
                rem_dur = self._update_hard_band_tracker(client, snapshot, risk_m.peak_nav_paise)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return risk_m.nav_paise, dt_ms, 0.0, 0, 0, rem_dur

            est_costs = {o.order_id: self.execution.estimate_order_cost_paise(o, snapshot) for o in proposed}

            tg0 = time.perf_counter()
            decision: GateDecision = evaluate_batch(
                client=client,
                account=acct,
                orders=proposed,
                instruments=self.instruments,
                snapshot=snapshot,
                config=self.config,
                rolling_turnover_paise=rolling_to,
                peak_nav_paise=risk_m.peak_nav_paise,
                estimated_cost_paise_by_order=est_costs,
            )
            gate_ms = (time.perf_counter() - tg0) * 1000.0

            with self._ledger_lock:
                self.audit_log.record(
                    day=snapshot.day,
                    client_id=client.client_id,
                    order_ids=tuple(o.order_id for o in proposed),
                    status="PROPOSED",
                    rule_ids=(),
                    reasons=tuple(o.reason for o in proposed),
                    is_remediation=all(o.is_remediation for o in proposed),
                    post_trade_nav_paise=risk_m.nav_paise,
                )
                self.audit_log.record(
                    day=snapshot.day,
                    client_id=client.client_id,
                    order_ids=tuple(o.order_id for o in proposed),
                    status=decision.status,
                    rule_ids=decision.rule_ids,
                    reasons=decision.reasons,
                    is_remediation=decision.is_remediation,
                    post_trade_nav_paise=decision.post_trade_nav_paise,
                )

            orders_to_exec: List[Order] = []
            if decision.approved:
                orders_to_exec = list(proposed)
            elif not is_rogue_day:
                rem = self.rebalancer_agent.build_remediation_orders(
                    client, acct, self.instruments, snapshot, dd_active, peak_nav_paise=risk_m.peak_nav_paise
                )
                if rem:
                    rem_costs = {o.order_id: self.execution.estimate_order_cost_paise(o, snapshot) for o in rem}
                    rem_dec = evaluate_batch(
                        client=client,
                        account=acct,
                        orders=rem,
                        instruments=self.instruments,
                        snapshot=snapshot,
                        config=self.config,
                        rolling_turnover_paise=rolling_to,
                        peak_nav_paise=risk_m.peak_nav_paise,
                        estimated_cost_paise_by_order=rem_costs,
                    )
                    with self._ledger_lock:
                        self.audit_log.record(
                            day=snapshot.day,
                            client_id=client.client_id,
                            order_ids=tuple(o.order_id for o in rem),
                            status=rem_dec.status,
                            rule_ids=rem_dec.rule_ids,
                            reasons=rem_dec.reasons,
                            is_remediation=True,
                            post_trade_nav_paise=rem_dec.post_trade_nav_paise,
                        )
                    if rem_dec.approved:
                        orders_to_exec = rem

            costs_paise = 0
            traded_paise = 0
            if orders_to_exec:
                with self._ledger_lock:
                    fills = self.execution.execute_batch(orders_to_exec, snapshot)
                    for f in fills:
                        self.ledger.apply_fill(f)
                        costs_paise += f.fee_paise + f.slippage_paise
                        traded_paise += f.gross_notional_paise
                        self._turnover_window[client.client_id].append((snapshot.day, f.gross_notional_paise))

            rem_dur = self._update_hard_band_tracker(client, snapshot, risk_m.peak_nav_paise)
            final_nav = acct.nav_paise(snapshot.prices_paise)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return final_nav, dt_ms, gate_ms, costs_paise, traded_paise, rem_dur

    def run(self) -> SimulationResult:
        t_start = time.perf_counter()
        snapshots: List[MarketSnapshot] = []
        nav_series: Dict[str, List[int]] = {c.client_id: [] for c in self.clients}
        costs_by_client: Dict[str, int] = {c.client_id: 0 for c in self.clients}
        traded_by_client: Dict[str, int] = {c.client_id: 0 for c in self.clients}
        dec_lats: List[float] = []
        gate_lats: List[float] = []
        injection_flags: List[str] = []
        rem_durations: List[int] = []
        client_by_id = {c.client_id: c for c in self.clients}

        executor = ThreadPoolExecutor(max_workers=self.max_workers) if self.max_workers > 1 else None
        try:
            for day in range(1, self.num_days + 1):
                self.ledger.settle_due(day)
                shock = self.scenario_schedule.shocks_by_day.get(day) if self.scenario_schedule else None
                snapshot = self.simulator.step(shock=shock)
                snapshots.append(snapshot)
                signals = self.signal_agent.update(snapshot)

                if self.scenario_schedule and day in self.scenario_schedule.news_by_day:
                    parsed = self.llm_adapter.parse_news_headline(self.scenario_schedule.news_by_day[day])
                    if parsed.flagged_injection:
                        injection_flags.append(f"Day {day}: {parsed.summary}")

                if self.scenario_schedule and day in self.scenario_schedule.client_events_by_day:
                    for ev in self.scenario_schedule.client_events_by_day[day]:
                        c = client_by_id.get(ev.client_id)
                        if not c:
                            continue
                        if ev.event_type == "WITHDRAWAL":
                            acct = self.ledger.get_account(c.client_id)
                            amt = min(ev.amount_paise, max(0, acct.available_cash_paise - mul_paise_bps(acct.nav_paise(snapshot.prices_paise), self.config.min_cash_buffer_bps)))
                            if amt > 0:
                                self.ledger.withdraw_cash(c.client_id, amt, day, f"wd:{day}:{c.client_id}")
                        elif ev.event_type == "PROFILE_CHANGE":
                            if ev.new_profile is not None:
                                c.risk_profile = ev.new_profile
                            if ev.new_max_risk_class is not None:
                                c.risk_tolerance_max_class = ev.new_max_risk_class
                        elif ev.event_type == "KYC_EXPIRY":
                            c.kyc_valid_until_day = day - 1

                rogue_set = set(self.scenario_schedule.rogue_days.get(day, [])) if self.scenario_schedule else set()

                if executor is not None:
                    futures = [
                        executor.submit(self._process_client_day, c, snapshot, signals, c.client_id in rogue_set)
                        for c in self.clients
                    ]
                    results = [f.result() for f in futures]
                else:
                    results = [
                        self._process_client_day(c, snapshot, signals, c.client_id in rogue_set)
                        for c in self.clients
                    ]

                for c, (nav, dt_ms, g_ms, c_p, t_p, r_dur) in zip(self.clients, results):
                    nav_series[c.client_id].append(nav)
                    costs_by_client[c.client_id] += c_p
                    traded_by_client[c.client_id] += t_p
                    dec_lats.append(dt_ms)
                    if g_ms > 0.0:
                        gate_lats.append(g_ms)
                    if r_dur is not None:
                        rem_durations.append(r_dur)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        return SimulationResult(
            seed=self.seed,
            num_clients=self.num_clients,
            num_days=self.num_days,
            ledger=self.ledger,
            audit_log=self.audit_log,
            clients=self.clients,
            instruments=self.instruments,
            snapshots=snapshots,
            nav_series=nav_series,
            total_costs_paise=costs_by_client,
            total_traded_paise=traded_by_client,
            decision_latencies_ms=dec_lats,
            gate_latencies_ms=gate_lats,
            injection_flags=injection_flags,
            remediation_durations=rem_durations,
            wall_time_sec=time.perf_counter() - t_start,
        )
