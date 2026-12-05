"""End-to-end CLI entry point for APMS (`make run`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.benchmarks import run_benchmarks
from src.report import generate_html_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Autonomous Portfolio Management System end-to-end.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clients", type=int, default=50)
    parser.add_argument("--days", type=int, default=504)
    parser.add_argument("--no-scenarios", action="store_true")
    args = parser.parse_args(argv)

    results, sim_res, base_navs, audit_rep = run_benchmarks(
        seed=args.seed,
        num_clients=args.clients,
        num_days=args.days,
        output_json_path=Path("benchmarks/results.json"),
        with_scenarios=not args.no_scenarios,
    )
    report_path = generate_html_report(
        benchmarks=results,
        sim_res=sim_res,
        base_navs=base_navs,
        audit_rep=audit_rep,
        output_path=Path("reports/report.html"),
    )

    perf = results["performance"]  # type: ignore[index]
    comp = results["compliance_and_audit"]  # type: ignore[index]
    env = results["environment"]  # type: ignore[index]

    print("=== APMS End-to-End Run Summary ===")
    print(f"Environment : Python {env['python_version']} | CPUs={env['cpu_count']} | Seed={env['seed']} | Clients={env['num_clients']} | Days={env['num_days']}")  # type: ignore[index]
    print(f"Auditor     : PASSED={audit_rep.passed} | Active Breaches={audit_rep.total_active_breaches} | Unremedied Passive={audit_rep.unremedied_passive_breaches} | Rogue Approved={audit_rep.rogue_orders_approved}")
    print(f"Performance : Wall={perf['wall_time_sec']}s | Throughput={perf['throughput_account_days_per_sec']} acct-days/s | Gate Overhead={perf['gate_overhead_pct_of_decision']}%")  # type: ignore[index]
    print(f"Latency (ms): p50={perf['decision_latency_ms']['p50']} | p95={perf['decision_latency_ms']['p95']} | p99={perf['decision_latency_ms']['p99']}")  # type: ignore[index]
    print(f"Rule Blocks : {comp['block_counts_by_rule']}")  # type: ignore[index]
    print(f"Ledger Hash : {audit_rep.ledger_hash}")
    print(f"Artifacts   : benchmarks/results.json, {report_path}")

    return 0 if audit_rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
