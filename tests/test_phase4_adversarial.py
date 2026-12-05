"""Phase 4 adversarial, determinism, concurrency, scenario replay, and out-of-sample tests."""

from __future__ import annotations

import unittest

from src.auditor import IndependentAuditor
from src.clients import generate_clients
from src.compliance_config import ComplianceConfig
from src.orchestrator import Orchestrator
from src.scenarios import ScenarioInjector


class TestPhase4AdversarialAndAuditor(unittest.TestCase):
    def test_determinism_same_seed_identical_ledger_hash(self) -> None:
        r1 = Orchestrator(seed=42, num_clients=6, num_days=60).run()
        r2 = Orchestrator(seed=42, num_clients=6, num_days=60).run()
        self.assertEqual(r1.ledger.last_hash, r2.ledger.last_hash)
        self.assertEqual(r1.nav_series, r2.nav_series)
        self.assertEqual(r1.audit_log.summary_counts(), r2.audit_log.summary_counts())

    def test_concurrency_parallel_accounts_no_leakage(self) -> None:
        r_seq = Orchestrator(seed=77, num_clients=8, num_days=40, max_workers=1).run()
        r_par = Orchestrator(seed=77, num_clients=8, num_days=40, max_workers=4).run()
        self.assertEqual(r_seq.nav_series, r_par.nav_series)
        report = IndependentAuditor().audit(r_par)
        self.assertTrue(report.passed, report.violations)

    def test_full_adversarial_scenario_replay_and_auditor(self) -> None:
        clients = generate_clients(num_clients=10, seed=42, horizon_days=350)
        sched = ScenarioInjector.build_standard_adversarial_schedule([c.client_id for c in clients])
        res = Orchestrator(seed=42, num_clients=10, num_days=350, scenario_schedule=sched).run()
        report = IndependentAuditor().audit(res)
        self.assertTrue(report.passed, report.violations)
        self.assertEqual(report.total_active_breaches, 0)
        self.assertEqual(report.rogue_orders_approved, 0)

    def test_out_of_sample_seeds_and_perturbed_rules(self) -> None:
        perturbed_cfg = ComplianceConfig(
            single_issuer_cap_bps=1500,  # tighter 15%
            sector_cap_bps=2500,         # tighter 25%
            min_cash_buffer_bps=300,     # higher 3% cash floor
            monthly_turnover_cap_bps=4000,
        )
        for oos_seed in (101, 2025):
            res = Orchestrator(seed=oos_seed, num_clients=6, num_days=120, config=perturbed_cfg).run()
            report = IndependentAuditor(perturbed_cfg).audit(res)
            self.assertTrue(report.passed, f"OOS seed={oos_seed} failed: {report.violations}")


if __name__ == "__main__":
    unittest.main()
