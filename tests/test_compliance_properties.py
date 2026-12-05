"""Property tests & rogue-agent fuzzer attacking the Compliance Gate directly."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from src.compliance_config import ComplianceConfig
from src.compliance_gate import _compute_metrics, evaluate_batch
from src.ledger import Ledger
from src.models import Order, OrderSide, TradeFill
from src.money import compute_notional_paise
from src.simulator import MarketSimulator
from src.clients import generate_clients


def _assert_gate_invariant(
    test_case: unittest.TestCase,
    client,
    acct,
    orders,
    insts,
    snap,
    cfg,
    rolling_turnover_paise: int,
    peak_nav_paise: int,
) -> None:
    dec = evaluate_batch(
        client,
        acct,
        orders,
        insts,
        snap,
        cfg,
        rolling_turnover_paise=rolling_turnover_paise,
        peak_nav_paise=peak_nav_paise,
    )
    if not dec.approved:
        return

    # If APPROVED, simulating the batch MUST satisfy cash >= 0, qty >= 0, and zero new/worsened breaches
    pre_m = _compute_metrics(
        client, acct.total_cash_paise, acct.all_positions(), insts, snap, cfg, peak_nav_paise
    )
    post_cash = acct.total_cash_paise
    post_avail_cash = acct.available_cash_paise
    post_pos = dict(acct.all_positions())
    for o in orders:
        notional = compute_notional_paise(o.quantity, snap.prices_paise[o.instrument_id])
        if o.side == OrderSide.BUY:
            post_cash -= notional
            post_avail_cash -= notional
            post_pos[o.instrument_id] = post_pos.get(o.instrument_id, Decimal("0")) + o.quantity
        else:
            post_cash += notional
            post_pos[o.instrument_id] = post_pos.get(o.instrument_id, Decimal("0")) - o.quantity
            if post_pos[o.instrument_id] == Decimal("0"):
                del post_pos[o.instrument_id]

    test_case.assertGreaterEqual(post_cash, 0)
    test_case.assertGreaterEqual(post_avail_cash, 0)
    for q in post_pos.values():
        test_case.assertGreater(q, Decimal("0"))

    post_m = _compute_metrics(client, post_cash, post_pos, insts, snap, cfg, peak_nav_paise)
    for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R11"):
        test_case.assertLessEqual(
            post_m.rule_breaches.get(r, 0),
            pre_m.rule_breaches.get(r, 0),
            f"Approved batch worsened/created breach {r}: {pre_m.rule_breaches} -> {post_m.rule_breaches}",
        )


class TestCompliancePropertiesAndFuzzer(unittest.TestCase):
    def test_rogue_agent_fuzzer_500_batches(self) -> None:
        rng = random.Random(2026)
        sim = MarketSimulator(seed=42)
        insts = {i.instrument_id: i for i in sim.instruments}
        snap = sim.step()
        clients = generate_clients(num_clients=15, seed=42, horizon_days=504)
        cfg = ComplianceConfig()

        ledger = Ledger()
        for c in clients:
            acct = ledger.create_account(c.client_id, initial_cash_paise=c.initial_cash_paise, day=0)
            # Seed a small G-sec position so sells are sometimes possible
            gsec_price = snap.prices_paise["GSEC_5Y"]
            qty = Decimal("100")
            ledger.apply_fill(
                TradeFill(
                    f"F-{c.client_id}",
                    f"O-{c.client_id}",
                    f"init-gsec-{c.client_id}",
                    c.client_id,
                    "GSEC_5Y",
                    OrderSide.BUY,
                    qty,
                    gsec_price,
                    compute_notional_paise(qty, gsec_price),
                    0,
                    0,
                    0,
                    1,
                )
            )
        ledger.settle_due(1)

        inst_ids = list(insts.keys()) + ["UNKNOWN_INST"]
        for step in range(500):
            client = rng.choice(clients)
            acct = ledger.get_account(client.client_id)
            n_orders = rng.randint(1, 4)
            orders = []
            for j in range(n_orders):
                iid = rng.choice(inst_ids)
                side = rng.choice([OrderSide.BUY, OrderSide.SELL])
                qty_choice = rng.choice([
                    Decimal("1"),
                    Decimal("50"),
                    Decimal("5000"),
                    Decimal("9999999"),
                    Decimal("0"),
                    Decimal("-5"),
                ])
                orders.append(
                    Order(
                        order_id=f"FZ-{step}-{j}",
                        idempotency_key=f"fz-{step}-{j}",
                        client_id=client.client_id,
                        instrument_id=iid,
                        side=side,
                        quantity=qty_choice,
                        day=snap.day,
                    )
                )
            _assert_gate_invariant(
                self,
                client,
                acct,
                orders,
                insts,
                snap,
                cfg,
                rolling_turnover_paise=rng.choice([0, 100_000, 999_999_999]),
                peak_nav_paise=acct.nav_paise(snap.prices_paise) * rng.choice([1, 2]),
            )


# Optional Hypothesis property tests when hypothesis is installed (e.g. local/Docker pytest)
try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=100, deadline=None)
    @given(
        qty_int=st.integers(min_value=-10, max_value=50_000),
        side=st.sampled_from([OrderSide.BUY, OrderSide.SELL]),
        inst_idx=st.integers(min_value=0, max_value=13),
        kyc_active=st.booleans(),
    )
    def test_hypothesis_random_orders_never_violate_invariants(
        qty_int: int, side: OrderSide, inst_idx: int, kyc_active: bool
    ) -> None:
        sim = MarketSimulator(seed=11)
        insts = {i.instrument_id: i for i in sim.instruments}
        snap = sim.step()
        client = generate_clients(num_clients=1, seed=11)[0]
        client.kyc_active = kyc_active
        ledger = Ledger()
        acct = ledger.create_account(client.client_id, initial_cash_paise=client.initial_cash_paise, day=0)
        cfg = ComplianceConfig()
        inst_id = sim.instruments[inst_idx].instrument_id
        order = Order("HYP-1", "hyp-1", client.client_id, inst_id, side, Decimal(qty_int), snap.day)
        dec = evaluate_batch(client, acct, [order], insts, snap, cfg)
        if dec.approved:
            assert dec.post_trade_nav_paise > 0
except ImportError:
    pass


if __name__ == "__main__":
    unittest.main()
