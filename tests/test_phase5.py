"""Phase 5 tests: benchmark runner, static baseline, and self-contained HTML report."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.benchmarks import run_benchmarks
from src.report import generate_html_report


class TestPhase5BenchmarksAndReport(unittest.TestCase):
    def test_benchmarks_and_html_report_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_p = Path(tmp) / "results.json"
            html_p = Path(tmp) / "report.html"

            results, sim_res, base_navs, audit_rep = run_benchmarks(
                seed=42,
                num_clients=6,
                num_days=45,
                output_json_path=json_p,
                with_scenarios=False,
            )
            self.assertTrue(audit_rep.passed, audit_rep.violations)
            self.assertTrue(json_p.exists())
            parsed = json.loads(json_p.read_text(encoding="utf-8"))
            for key in ("environment", "performance", "compliance_and_audit", "profile_metrics"):
                self.assertIn(key, parsed)
            self.assertEqual(parsed["compliance_and_audit"]["active_breaches"], 0)

            out_html = generate_html_report(results, sim_res, base_navs, audit_rep, output_path=html_p)
            content = out_html.read_text(encoding="utf-8")
            self.assertIn("<svg", content)
            self.assertIn("Post-Run Independent Auditor Breach Table", content)
            self.assertNotIn("http://", content)
            self.assertNotIn("https://", content)


if __name__ == "__main__":
    unittest.main()
