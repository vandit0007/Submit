"""Phase 1 unit & invariant tests for money, ledger, market simulator, and clients."""

from __future__ import annotations

import unittest
from decimal import Decimal

from src.clients import generate_clients
from src.ledger import Ledger, LedgerInvariantError
from src.models import CreditRating, OrderSide, Regime, RiskProfile, TradeFill
from src.money import compute_notional_paise, inr_from_paise, mul_paise_bps, paise_from_inr
from src.simulator import MarketSimulator, ScenarioShock


class TestMoney(unittest.TestCase):
    def test_paise_conversions_and_reject_float(self) -> None:
        self.assertEqual(paise_from_inr("123.45"), 12345)
        self.assertEqual(paise_from_inr(Decimal("100.005")), 10001)
        self.assertEqual(inr_from_paise(12345), Decimal("123.45"))
        self.assertEqual(mul_paise_bps(1_000_000, 25), 2500)
        self.assertEqual(compute_notional_paise(Decimal("10"), 15000), 150000)

        with self.assertRaises(TypeError):
            paise_from_inr(12.34)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_notional_paise(1.5, 1000)  # type: ignore[arg-type]


class TestLedger(unittest.TestCase):
    def test_t_plus_1_buy_sell_conservation_and_integrity(self) -> None:
        ledger = Ledger()
        acct = ledger.create_account("CL-001", initial_cash_paise=1_000_000, day=0)
        self.assertEqual(acct.settled_cash_paise, 1_000_000)

        # Day 1 BUY: 10 units @ 50,000 paise = 500,000 + 500 fee + 250 slippage = 500,750
        buy_fill = TradeFill(
            fill_id="F-1",
            order_id="O-1",
            idempotency_key="idem-1",
            client_id="CL-001",
            instrument_id="EQ_LARGE_TECH",
            side=OrderSide.BUY,
            quantity=Decimal("10"),
            execution_price_paise=50_000,
            gross_notional_paise=500_000,
            fee_paise=500,
            slippage_paise=250,
            trade_day=1,
            settle_day=2,
        )
        self.assertTrue(ledger.apply_fill(buy_fill))
        # Replay must be a no-op
        self.assertFalse(ledger.apply_fill(buy_fill))

        # T+0: cash reserved, qty pending
        self.assertEqual(acct.available_cash_paise, 1_000_000 - 500_750)
        self.assertEqual(acct.total_qty("EQ_LARGE_TECH"), Decimal("10"))
        self.assertEqual(acct.available_qty("EQ_LARGE_TECH"), Decimal("0"))

        # Cannot sell unsettled buy on Day 1
        with self.assertRaises(LedgerInvariantError):
            ledger.apply_fill(
                TradeFill(
                    fill_id="F-SHORT",
                    order_id="O-SHORT",
                    idempotency_key="idem-short",
                    client_id="CL-001",
                    instrument_id="EQ_LARGE_TECH",
                    side=OrderSide.SELL,
                    quantity=Decimal("1"),
                    execution_price_paise=50_000,
                    gross_notional_paise=50_000,
                    fee_paise=50,
                    slippage_paise=25,
                    trade_day=1,
                    settle_day=2,
                )
            )

        # Day 2 settlement
        self.assertEqual(ledger.settle_due(2), 1)
        self.assertEqual(acct.settled_cash_paise, 499_250)
        self.assertEqual(acct.available_qty("EQ_LARGE_TECH"), Decimal("10"))

        # Day 2 SELL 4 units @ 50,000 = 200,000 - 200 fee - 100 slip = 199,700
        sell_fill = TradeFill(
            fill_id="F-2",
            order_id="O-2",
            idempotency_key="idem-2",
            client_id="CL-001",
            instrument_id="EQ_LARGE_TECH",
            side=OrderSide.SELL,
            quantity=Decimal("4"),
            execution_price_paise=50_000,
            gross_notional_paise=200_000,
            fee_paise=200,
            slippage_paise=100,
            trade_day=2,
            settle_day=3,
        )
        self.assertTrue(ledger.apply_fill(sell_fill))
        self.assertEqual(ledger.settle_due(3), 1)

        # Value conservation: 1,000,000 - 750 - 300 = 998,950 at price 50,000
        nav = acct.nav_paise({"EQ_LARGE_TECH": 50_000})
        self.assertEqual(nav, 998_950)
        ledger.verify_integrity()

    def test_no_leverage_and_no_overdraw(self) -> None:
        ledger = Ledger()
        ledger.create_account("CL-002", initial_cash_paise=10_000, day=0)
        with self.assertRaises(LedgerInvariantError):
            ledger.withdraw_cash("CL-002", 10_001, day=1, idempotency_key="w-1")
        with self.assertRaises(LedgerInvariantError):
            ledger.apply_fill(
                TradeFill(
                    fill_id="F-LEV",
                    order_id="O-LEV",
                    idempotency_key="idem-lev",
                    client_id="CL-002",
                    instrument_id="GSEC_5Y",
                    side=OrderSide.BUY,
                    quantity=Decimal("2"),
                    execution_price_paise=10_000,
                    gross_notional_paise=20_000,
                    fee_paise=0,
                    slippage_paise=0,
                    trade_day=1,
                    settle_day=2,
                )
            )
        ledger.verify_integrity()


class TestSimulator(unittest.TestCase):
    def test_determinism_504_days_and_default_event(self) -> None:
        sim_a = MarketSimulator(seed=42)
        sim_b = MarketSimulator(seed=42)
        sim_diff = MarketSimulator(seed=99)

        snaps_a = [sim_a.step() for _ in range(504)]
        snaps_b = [sim_b.step() for _ in range(504)]
        snaps_diff = [sim_diff.step() for _ in range(504)]

        self.assertEqual(snaps_a[-1].prices_paise, snaps_b[-1].prices_paise)
        self.assertEqual(snaps_a[-1].ratings, snaps_b[-1].ratings)
        self.assertEqual(snaps_a[-1].regime, snaps_b[-1].regime)
        self.assertNotEqual(snaps_a[-1].prices_paise, snaps_diff[-1].prices_paise)

        # Positive prices and default event triggered
        self.assertTrue(all(p > 0 for p in snaps_a[-1].prices_paise.values()))
        self.assertIn("EasternCoal", snaps_a[-1].defaulted_issuers)
        self.assertEqual(snaps_a[-1].ratings["BOND_B_COAL"], CreditRating.D)

    def test_scenario_shock_hook(self) -> None:
        sim = MarketSimulator(seed=7)
        snap = sim.step(
            ScenarioShock(
                force_regime=Regime.CRISIS,
                rate_shock_bps=150,
                liquidity_multiplier=0.2,
                downgrades={"BOND_A_INFRA": CreditRating.BB},
            )
        )
        self.assertEqual(snap.regime, Regime.CRISIS)
        self.assertEqual(snap.ratings["BOND_A_INFRA"], CreditRating.BB)


class TestClients(unittest.TestCase):
    def test_50_clients_deterministic_and_diverse(self) -> None:
        c1 = generate_clients(num_clients=50, seed=42, horizon_days=504)
        c2 = generate_clients(num_clients=50, seed=42, horizon_days=504)
        self.assertEqual(len(c1), 50)
        self.assertEqual(c1, c2)

        profiles = {c.risk_profile for c in c1}
        self.assertEqual(
            profiles,
            {RiskProfile.CONSERVATIVE, RiskProfile.MODERATE, RiskProfile.AGGRESSIVE},
        )
        self.assertTrue(all(isinstance(c.initial_cash_paise, int) and c.initial_cash_paise > 0 for c in c1))


if __name__ == "__main__":
    unittest.main()
