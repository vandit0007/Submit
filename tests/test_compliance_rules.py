"""Exact-boundary, batch-interaction, remediation, and fail-closed tests for R1–R11."""

from __future__ import annotations

import unittest
from decimal import Decimal

from src.audit_log import AuditLog
from src.compliance_config import ComplianceConfig
from src.compliance_gate import evaluate_batch
from src.ledger import Ledger
from src.models import (
    AssetClass,
    Client,
    CreditRating,
    Instrument,
    MarketSnapshot,
    Order,
    OrderSide,
    Regime,
    RiskProfile,
    TradeFill,
)


def _make_instruments() -> dict[str, Instrument]:
    return {
        "GSEC": Instrument(
            "GSEC", "Sovereign Bond", AssetClass.GSEC, 1, "Sovereign", "GovtOfIndia",
            CreditRating.SOVEREIGN, 10_000_000_00, True, True, 100_00,
        ),
        "LIQ": Instrument(
            "LIQ", "Liquid Fund", AssetClass.LIQUID_FUND, 1, "MoneyMarket", "ApexAMC",
            CreditRating.AAA, 10_000_000_00, True, True, 100_00,
        ),
        "EQ_SAFE": Instrument(
            "EQ_SAFE", "Large Cap Safe", AssetClass.LARGE_CAP_EQUITY, 3, "Tech", "IssuerA",
            CreditRating.NR, 10_000_000_00, True, True, 1_00,  # 100 paise -> 1-paisa precision via qty=0.01
        ),
        "EQ_TECH_B": Instrument(
            "EQ_TECH_B", "Tech B", AssetClass.LARGE_CAP_EQUITY, 3, "Tech", "IssuerB",
            CreditRating.NR, 10_000_000_00, True, True, 1_00,
        ),
        "EQ_FIN": Instrument(
            "EQ_FIN", "Finance Large Cap", AssetClass.LARGE_CAP_EQUITY, 4, "Financials", "IssuerFin",
            CreditRating.NR, 10_000_000_00, True, True, 1_00,
        ),
        "EQ_RISKY": Instrument(
            "EQ_RISKY", "Small Cap Risky", AssetClass.MID_SMALL_CAP_EQUITY, 6, "Healthcare", "IssuerC",
            CreditRating.NR, 10_000_000_00, True, True, 100_00,
        ),
        "EQ_TOB": Instrument(
            "EQ_TOB", "Tobacco Co", AssetClass.LARGE_CAP_EQUITY, 3, "Tobacco", "IssuerTob",
            CreditRating.NR, 10_000_000_00, False, True, 100_00,
        ),
        "BOND_BBB": Instrument(
            "BOND_BBB", "BBB Bond", AssetClass.CORP_BOND_A, 3, "Infra", "IssuerD",
            CreditRating.BBB, 10_000_000_00, True, True, 100_00,
        ),
        "BOND_ILLIQ": Instrument(
            "BOND_ILLIQ", "Illiquid Bond", AssetClass.CORP_BOND_AAA, 2, "Infra", "IssuerE",
            CreditRating.AAA, 1_000_000, True, False, 1_00,  # ADV = 1,000,000 paise
        ),
        "GOLD": Instrument(
            "GOLD", "Gold ETF", AssetClass.GOLD_ETF, 3, "Commodities", "GoldTrust",
            CreditRating.NR, 10_000_000_00, True, True, 100_00,
        ),
    }


def _make_snapshot(instruments: dict[str, Instrument], day: int = 10) -> MarketSnapshot:
    return MarketSnapshot(
        day=day,
        regime=Regime.CALM,
        prices_paise={k: v.initial_price_paise for k, v in instruments.items()},
        adv_paise={k: v.base_adv_paise for k, v in instruments.items()},
        ratings={k: v.rating for k, v in instruments.items()},
        yield_curve_bps={"5Y": 700},
        credit_spreads_bps={CreditRating.AAA: 45},
        defaulted_issuers=frozenset(),
    )


def _setup_balanced_moderate_account(
    nav_paise: int = 1_000_000, split_sectors: bool = False
) -> tuple[Client, Ledger, dict[str, Instrument], MarketSnapshot]:
    insts = _make_instruments()
    snap = _make_snapshot(insts, day=10)
    client = Client(
        client_id="CL-TEST",
        name="Test Client",
        risk_profile=RiskProfile.MODERATE,
        age=40,
        horizon_years=10,
        liquidity_needs_paise=50_000,
        kyc_valid_until_day=500,
        kyc_active=True,
        restricted_instruments=frozenset({"GOLD"}),
        esg_exclusions=frozenset({"Tobacco"}),
        initial_cash_paise=nav_paise,
        risk_tolerance_max_class=4,
    )
    ledger = Ledger()
    acct = ledger.create_account("CL-TEST", initial_cash_paise=nav_paise, day=0)
    second_eq = "EQ_FIN" if split_sectors else "EQ_TECH_B"
    fills = [
        TradeFill("F1", "O1", "k1", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("35"), 100_00, 350_000, 0, 0, 0, 1),
        TradeFill("F2", "O2", "k2", "CL-TEST", "EQ_SAFE", OrderSide.BUY, Decimal("1500"), 1_00, 150_000, 0, 0, 0, 1),
        TradeFill("F3", "O3", "k3", "CL-TEST", second_eq, OrderSide.BUY, Decimal("1500"), 1_00, 150_000, 0, 0, 0, 1),
        TradeFill("F4", "O4", "k4", "CL-TEST", "LIQ", OrderSide.BUY, Decimal("10"), 100_00, 100_000, 0, 0, 0, 1),
    ]
    for f in fills:
        ledger.apply_fill(f)
    ledger.settle_due(1)
    assert acct.nav_paise(snap.prices_paise) == nav_paise
    return client, ledger, insts, snap


class TestComplianceRulesExactBoundaries(unittest.TestCase):
    def test_r1_suitability(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account()
        cfg = ComplianceConfig()
        acct = ledger.get_account("CL-TEST")
        dec = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "EQ_RISKY", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(dec.approved)
        self.assertIn("R1", dec.rule_ids)

    def test_r2_single_issuer_exact_boundary(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000, split_sectors=True)
        cfg = ComplianceConfig()  # 20% = 200,000 paise
        acct = ledger.get_account("CL-TEST")
        # EQ_SAFE currently 150,000 paise (1500 units @ 100 paise). Tech sector = 150,000 (15%).
        # Buying 500 units = +50,000 -> exact 200,000 (20.00% issuer cap, 20% sector) => PASS
        ok = evaluate_batch(
            client, acct,
            [Order("o-ok", "i-ok", "CL-TEST", "EQ_SAFE", OrderSide.BUY, Decimal("500"), 10)],
            insts, snap, cfg,
        )
        self.assertTrue(ok.approved, ok.reasons)

        # Buying 500.01 units = +50,001 paise -> 200,001 (1 paisa over!) => REJECT R2
        bad = evaluate_batch(
            client, acct,
            [Order("o-bad", "i-bad", "CL-TEST", "EQ_SAFE", OrderSide.BUY, Decimal("500.01"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R2", bad.rule_ids)

    def test_r3_sector_cap_and_batch_interaction(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000)
        cfg = ComplianceConfig()  # Tech sector currently 150k + 150k = 300k (exact 30% cap)
        acct = ledger.get_account("CL-TEST")
        ok_batch = evaluate_batch(
            client, acct,
            [
                Order("o1", "i1", "CL-TEST", "EQ_SAFE", OrderSide.SELL, Decimal("1"), 10),
                Order("o2", "i2", "CL-TEST", "EQ_TECH_B", OrderSide.BUY, Decimal("1"), 10),
            ],
            insts, snap, cfg,
        )
        self.assertTrue(ok_batch.approved, ok_batch.reasons)

        bad = evaluate_batch(
            client, acct,
            [Order("o3", "i3", "CL-TEST", "EQ_TECH_B", OrderSide.BUY, Decimal("0.01"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R3", bad.rule_ids)

    def test_r4_hard_band_breach_rejected(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000)
        cfg = ComplianceConfig()
        acct = ledger.get_account("CL-TEST")
        bad = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "EQ_SAFE", OrderSide.SELL, Decimal("1100"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R4", bad.rule_ids)

    def test_r5_min_cash_buffer_exact_boundary(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000)
        cfg = ComplianceConfig()  # min cash = 2% = 20,000 paise. Cash currently 250,000.
        acct = ledger.get_account("CL-TEST")
        ok = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("23"), 10)],
            insts, snap, cfg,
        )
        self.assertTrue(ok.approved, ok.reasons)

        bad = evaluate_batch(
            client, acct,
            [Order("o2", "i2", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("23.0001"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R5", bad.rule_ids)

    def test_r6_restricted_and_esg(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account()
        cfg = ComplianceConfig()
        acct = ledger.get_account("CL-TEST")

        bad_rest = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "GOLD", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad_rest.approved)
        self.assertIn("R6", bad_rest.rule_ids)

        bad_esg = evaluate_batch(
            client, acct,
            [Order("o2", "i2", "CL-TEST", "EQ_TOB", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad_esg.approved)
        self.assertIn("R6", bad_esg.rule_ids)

    def test_r7_min_credit_rating(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account()
        cfg = ComplianceConfig()
        acct = ledger.get_account("CL-TEST")
        bad = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "BOND_BBB", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R7", bad.rule_ids)

    def test_r8_liquidity_adv_and_illiquid_cap(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000)
        cfg = ComplianceConfig()
        acct = ledger.get_account("CL-TEST")

        ok = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "BOND_ILLIQ", OrderSide.BUY, Decimal("1000"), 10)],
            insts, snap, cfg,
        )
        self.assertTrue(ok.approved, ok.reasons)

        bad = evaluate_batch(
            client, acct,
            [Order("o2", "i2", "CL-TEST", "BOND_ILLIQ", OrderSide.BUY, Decimal("1000.01"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R8", bad.rule_ids)

    def test_r9_monthly_turnover_cap(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000)
        cfg = ComplianceConfig()  # 50% of 1,000,000 = 500,000 paise
        acct = ledger.get_account("CL-TEST")

        # 10 units of GSEC @ 10,000 paise = 100,000 paise -> 400,000 + 100,000 = 500,000 (exact cap) => PASS
        ok = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("10"), 10)],
            insts, snap, cfg, rolling_turnover_paise=400_000,
        )
        self.assertTrue(ok.approved, ok.reasons)

        # 10.0001 units = 100,001 paise -> 500,001 (1 paisa over!) => REJECT R9
        bad = evaluate_batch(
            client, acct,
            [Order("o2", "i2", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("10.0001"), 10)],
            insts, snap, cfg, rolling_turnover_paise=400_000,
        )
        self.assertFalse(bad.approved)
        self.assertIn("R9", bad.rule_ids)

    def test_r10_kyc_expired_blocks_buy_allows_remediation_sell(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000)
        cfg = ComplianceConfig()
        acct = ledger.get_account("CL-TEST")

        client.kyc_valid_until_day = 5
        bad_buy = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad_buy.approved)
        self.assertIn("R10", bad_buy.rule_ids)

        client.restricted_instruments = frozenset({"EQ_SAFE"})
        ok_rem = evaluate_batch(
            client, acct,
            [Order("o2", "i2", "CL-TEST", "EQ_SAFE", OrderSide.SELL, Decimal("100"), 10, is_remediation=True)],
            insts, snap, cfg, rolling_turnover_paise=999_999,
        )
        self.assertTrue(ok_rem.approved, ok_rem.reasons)

    def test_r11_drawdown_circuit_breaker_and_fail_closed(self) -> None:
        client, ledger, insts, snap = _setup_balanced_moderate_account(1_000_000, split_sectors=True)
        cfg = ComplianceConfig()  # Moderate drawdown limit = 15%
        acct = ledger.get_account("CL-TEST")

        # Peak NAV = 1,200,000 -> drawdown = 16.67% >= 15%; EQ_FIN has risk_class=4
        bad_buy = evaluate_batch(
            client, acct,
            [Order("o1", "i1", "CL-TEST", "EQ_FIN", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg, peak_nav_paise=1_200_000,
        )
        self.assertFalse(bad_buy.approved)
        self.assertIn("R11", bad_buy.rule_ids)

        bad_unknown = evaluate_batch(
            client, acct,
            [Order("o2", "i2", "CL-TEST", "NO_SUCH_INST", OrderSide.BUY, Decimal("1"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad_unknown.approved)
        self.assertIn("FAIL_CLOSED", bad_unknown.rule_ids)

        bad_nan = evaluate_batch(
            client, acct,
            [Order("o3", "i3", "CL-TEST", "GSEC", OrderSide.BUY, Decimal("NaN"), 10)],
            insts, snap, cfg,
        )
        self.assertFalse(bad_nan.approved)
        self.assertIn("FAIL_CLOSED", bad_nan.rule_ids)

        log = AuditLog()
        log.record(10, "CL-TEST", ("o1",), bad_buy.status, bad_buy.rule_ids, bad_buy.reasons)
        self.assertEqual(log.block_counts_by_rule().get("R11"), 1)


if __name__ == "__main__":
    unittest.main()
