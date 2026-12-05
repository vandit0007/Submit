"""Double-entry, append-only, hash-chained ledger with T+1 settlement.

Invariants enforced on every mutation:
1. Double-entry conservation: sum(debits) == sum(credits) for every transaction.
2. No negative cash / no leverage: settled_cash >= 0 and available_cash >= 0.
3. No shorting: settled_qty >= 0 and available_qty >= 0 for every position.
4. Idempotency: replayed idempotency_key never double-executes.
5. Append-only SHA-256 hash chain over all journal entries.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional, Set, Tuple

from src.models import OrderSide, TradeFill
from src.money import compute_notional_paise, ensure_int_paise, ensure_non_negative_paise


class LedgerInvariantError(Exception):
    """Raised when a ledger invariant (no shorting, no leverage, balance) is violated."""


@dataclass(frozen=True)
class JournalEntry:
    seq: int
    day: int
    tx_id: str
    idempotency_key: str
    client_id: str
    account: str
    debit_paise: int
    credit_paise: int
    description: str
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class PendingSettlement:
    fill_id: str
    client_id: str
    instrument_id: str
    side: OrderSide
    quantity: Decimal
    gross_notional_paise: int
    fee_paise: int
    slippage_paise: int
    settle_day: int


@dataclass
class AccountState:
    client_id: str
    settled_cash_paise: int = 0
    pending_buy_cash_paise: int = 0
    pending_sell_cash_paise: int = 0
    settled_positions: Dict[str, Decimal] = None  # type: ignore[assignment]
    pending_buy_positions: Dict[str, Decimal] = None  # type: ignore[assignment]
    pending_sell_positions: Dict[str, Decimal] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.settled_positions is None:
            self.settled_positions = {}
        if self.pending_buy_positions is None:
            self.pending_buy_positions = {}
        if self.pending_sell_positions is None:
            self.pending_sell_positions = {}

    @property
    def available_cash_paise(self) -> int:
        """Cash available for new purchases or withdrawals (excludes unsettled sell proceeds)."""
        return self.settled_cash_paise - self.pending_buy_cash_paise

    @property
    def total_cash_paise(self) -> int:
        """Economic cash = available cash + pending sell proceeds."""
        return self.available_cash_paise + self.pending_sell_cash_paise

    def available_qty(self, instrument_id: str) -> Decimal:
        """Settled quantity not yet committed to a pending sell."""
        return self.settled_positions.get(instrument_id, Decimal("0")) - self.pending_sell_positions.get(
            instrument_id, Decimal("0")
        )

    def total_qty(self, instrument_id: str) -> Decimal:
        """Economic quantity = available + pending buy."""
        return self.available_qty(instrument_id) + self.pending_buy_positions.get(
            instrument_id, Decimal("0")
        )

    def all_positions(self) -> Dict[str, Decimal]:
        """Economic holdings across all instruments with qty > 0."""
        keys = (
            set(self.settled_positions)
            | set(self.pending_buy_positions)
            | set(self.pending_sell_positions)
        )
        out: Dict[str, Decimal] = {}
        for k in sorted(keys):
            q = self.total_qty(k)
            if q > Decimal("0"):
                out[k] = q
        return out

    def nav_paise(self, prices_paise: Dict[str, int]) -> int:
        """Total economic NAV in integer paise at current prices."""
        holdings_val = 0
        for inst_id, qty in self.all_positions().items():
            if inst_id not in prices_paise:
                raise KeyError(f"Missing price for {inst_id}")
            holdings_val += compute_notional_paise(qty, prices_paise[inst_id])
        return self.total_cash_paise + holdings_val


class Ledger:
    """Double-entry, append-only ledger managing all client accounts."""

    GENESIS_HASH = "0" * 64

    def __init__(self) -> None:
        self._entries: List[JournalEntry] = []
        self._accounts: Dict[str, AccountState] = {}
        self._pending: List[PendingSettlement] = []
        self._seen_keys: Set[str] = set()
        self._tx_counter: int = 0

    def create_account(self, client_id: str, initial_cash_paise: int = 0, day: int = 0) -> AccountState:
        if client_id in self._accounts:
            raise ValueError(f"Account {client_id} already exists")
        ensure_non_negative_paise(initial_cash_paise, "initial_cash_paise")
        acct = AccountState(client_id=client_id)
        self._accounts[client_id] = acct
        if initial_cash_paise > 0:
            self.deposit_cash(
                client_id=client_id,
                amount_paise=initial_cash_paise,
                day=day,
                idempotency_key=f"init:{client_id}",
                description="Initial client funding",
            )
        return acct

    def get_account(self, client_id: str) -> AccountState:
        if client_id not in self._accounts:
            raise KeyError(f"Unknown client_id: {client_id}")
        return self._accounts[client_id]

    @property
    def entries(self) -> Tuple[JournalEntry, ...]:
        return tuple(self._entries)

    @property
    def last_hash(self) -> str:
        return self._entries[-1].entry_hash if self._entries else self.GENESIS_HASH

    def _append_balanced_tx(
        self,
        day: int,
        idempotency_key: str,
        client_id: str,
        legs: List[Tuple[str, int, int, str]],
    ) -> None:
        """Append balanced double-entry legs: (account, debit_paise, credit_paise, description)."""
        total_debit = sum(ensure_non_negative_paise(d, "debit") for _, d, _, _ in legs)
        total_credit = sum(ensure_non_negative_paise(c, "credit") for _, _, c, _ in legs)
        if total_debit != total_credit:
            raise LedgerInvariantError(
                f"Unbalanced transaction {idempotency_key}: debits={total_debit} != credits={total_credit}"
            )
        if total_debit == 0:
            return
        self._tx_counter += 1
        tx_id = f"TX-{self._tx_counter:08d}"
        for account, debit, credit, desc in legs:
            seq = len(self._entries) + 1
            prev_h = self.last_hash
            payload = json.dumps(
                {
                    "seq": seq,
                    "day": day,
                    "tx_id": tx_id,
                    "idempotency_key": idempotency_key,
                    "client_id": client_id,
                    "account": account,
                    "debit_paise": debit,
                    "credit_paise": credit,
                    "description": desc,
                    "prev_hash": prev_h,
                },
                sort_keys=True,
            )
            entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            self._entries.append(
                JournalEntry(
                    seq=seq,
                    day=day,
                    tx_id=tx_id,
                    idempotency_key=idempotency_key,
                    client_id=client_id,
                    account=account,
                    debit_paise=debit,
                    credit_paise=credit,
                    description=desc,
                    prev_hash=prev_h,
                    entry_hash=entry_hash,
                )
            )

    def deposit_cash(
        self,
        client_id: str,
        amount_paise: int,
        day: int,
        idempotency_key: str,
        description: str = "Cash deposit",
    ) -> bool:
        if idempotency_key in self._seen_keys:
            return False
        ensure_non_negative_paise(amount_paise, "amount_paise")
        acct = self.get_account(client_id)
        if amount_paise > 0:
            self._append_balanced_tx(
                day=day,
                idempotency_key=idempotency_key,
                client_id=client_id,
                legs=[
                    (f"{client_id}:CASH_SETTLED", amount_paise, 0, description),
                    (f"{client_id}:EQUITY_CAPITAL", 0, amount_paise, description),
                ],
            )
            acct.settled_cash_paise += amount_paise
        self._seen_keys.add(idempotency_key)
        self._assert_account_invariants(acct)
        return True

    def withdraw_cash(
        self,
        client_id: str,
        amount_paise: int,
        day: int,
        idempotency_key: str,
        description: str = "Cash withdrawal",
    ) -> bool:
        if idempotency_key in self._seen_keys:
            return False
        ensure_non_negative_paise(amount_paise, "amount_paise")
        acct = self.get_account(client_id)
        if acct.available_cash_paise < amount_paise:
            raise LedgerInvariantError(
                f"Insufficient available cash for withdrawal: {acct.available_cash_paise} < {amount_paise}"
            )
        if amount_paise > 0:
            self._append_balanced_tx(
                day=day,
                idempotency_key=idempotency_key,
                client_id=client_id,
                legs=[
                    (f"{client_id}:EQUITY_CAPITAL", amount_paise, 0, description),
                    (f"{client_id}:CASH_SETTLED", 0, amount_paise, description),
                ],
            )
            acct.settled_cash_paise -= amount_paise
        self._seen_keys.add(idempotency_key)
        self._assert_account_invariants(acct)
        return True

    def apply_fill(self, fill: TradeFill) -> bool:
        """Apply a trade fill at T+0 (pending T+1 settlement). Returns False if replayed."""
        if fill.idempotency_key in self._seen_keys:
            return False

        acct = self.get_account(fill.client_id)
        ensure_non_negative_paise(fill.gross_notional_paise, "gross_notional_paise")
        ensure_non_negative_paise(fill.fee_paise, "fee_paise")
        ensure_non_negative_paise(fill.slippage_paise, "slippage_paise")
        if fill.quantity <= Decimal("0"):
            raise LedgerInvariantError(f"Fill quantity must be > 0, got {fill.quantity}")
        if fill.settle_day < fill.trade_day:
            raise LedgerInvariantError("settle_day cannot precede trade_day")

        if fill.side == OrderSide.BUY:
            total_cost = fill.gross_notional_paise + fill.fee_paise + fill.slippage_paise
            if acct.available_cash_paise < total_cost:
                raise LedgerInvariantError(
                    f"Insufficient available cash for BUY: {acct.available_cash_paise} < {total_cost}"
                )
            legs = [
                (f"{fill.client_id}:CASH_RESERVED_BUY", total_cost, 0, f"Reserve buy {fill.instrument_id}"),
                (f"{fill.client_id}:CASH_SETTLED", 0, total_cost, f"Reserve buy {fill.instrument_id}"),
            ]
            self._append_balanced_tx(fill.trade_day, fill.idempotency_key, fill.client_id, legs)
            acct.pending_buy_cash_paise += total_cost
            acct.pending_buy_positions[fill.instrument_id] = (
                acct.pending_buy_positions.get(fill.instrument_id, Decimal("0")) + fill.quantity
            )
        else:
            avail_qty = acct.available_qty(fill.instrument_id)
            if avail_qty < fill.quantity:
                raise LedgerInvariantError(
                    f"Short sale forbidden for {fill.instrument_id}: {avail_qty} < {fill.quantity}"
                )
            net_proceeds = fill.gross_notional_paise - fill.fee_paise - fill.slippage_paise
            if net_proceeds < 0:
                raise LedgerInvariantError(
                    f"Sell proceeds cannot be negative after costs: {net_proceeds}"
                )
            legs = [
                (f"{fill.client_id}:CASH_RECEIVABLE_SELL", net_proceeds, 0, f"Pending sell {fill.instrument_id}"),
                (f"{fill.client_id}:SETTLEMENT_CLEARING", 0, net_proceeds, f"Pending sell {fill.instrument_id}"),
            ]
            self._append_balanced_tx(fill.trade_day, fill.idempotency_key, fill.client_id, legs)
            acct.pending_sell_cash_paise += net_proceeds
            acct.pending_sell_positions[fill.instrument_id] = (
                acct.pending_sell_positions.get(fill.instrument_id, Decimal("0")) + fill.quantity
            )

        self._pending.append(
            PendingSettlement(
                fill_id=fill.fill_id,
                client_id=fill.client_id,
                instrument_id=fill.instrument_id,
                side=fill.side,
                quantity=fill.quantity,
                gross_notional_paise=fill.gross_notional_paise,
                fee_paise=fill.fee_paise,
                slippage_paise=fill.slippage_paise,
                settle_day=fill.settle_day,
            )
        )
        self._seen_keys.add(fill.idempotency_key)
        self._assert_account_invariants(acct)
        return True

    def settle_due(self, day: int) -> int:
        """Settle all pending trades whose settle_day <= day. Returns number settled."""
        ensure_int_paise(day, "day")
        remaining: List[PendingSettlement] = []
        settled_count = 0

        for item in self._pending:
            if item.settle_day > day:
                remaining.append(item)
                continue

            acct = self.get_account(item.client_id)
            settle_key = f"settle:{item.fill_id}"
            if item.side == OrderSide.BUY:
                total_cost = item.gross_notional_paise + item.fee_paise + item.slippage_paise
                tx_cost = item.fee_paise + item.slippage_paise
                legs = [
                    (f"{item.client_id}:HOLDINGS:{item.instrument_id}", item.gross_notional_paise, 0, f"Settle buy {item.instrument_id}"),
                    (f"{item.client_id}:TX_COSTS", tx_cost, 0, f"Tx costs {item.instrument_id}"),
                    (f"{item.client_id}:CASH_RESERVED_BUY", 0, total_cost, f"Release buy reserve {item.instrument_id}"),
                ]
                self._append_balanced_tx(day, settle_key, item.client_id, legs)
                acct.settled_cash_paise -= total_cost
                acct.pending_buy_cash_paise -= total_cost
                acct.pending_buy_positions[item.instrument_id] -= item.quantity
                if acct.pending_buy_positions[item.instrument_id] == Decimal("0"):
                    del acct.pending_buy_positions[item.instrument_id]
                acct.settled_positions[item.instrument_id] = (
                    acct.settled_positions.get(item.instrument_id, Decimal("0")) + item.quantity
                )
            else:
                net_proceeds = item.gross_notional_paise - item.fee_paise - item.slippage_paise
                tx_cost = item.fee_paise + item.slippage_paise
                legs = [
                    (f"{item.client_id}:CASH_SETTLED", net_proceeds, 0, f"Settle sell {item.instrument_id}"),
                    (f"{item.client_id}:TX_COSTS", tx_cost, 0, f"Tx costs {item.instrument_id}"),
                    (f"{item.client_id}:CASH_RECEIVABLE_SELL", 0, net_proceeds, f"Clear sell receivable {item.instrument_id}"),
                    (f"{item.client_id}:HOLDINGS:{item.instrument_id}", 0, tx_cost, f"Cost offset {item.instrument_id}"),
                ]
                # Ensure clean 1-to-1 reversal of pending receivable + fee recognition
                legs = [
                    (f"{item.client_id}:CASH_SETTLED", net_proceeds, 0, f"Settle sell {item.instrument_id}"),
                    (f"{item.client_id}:CASH_RECEIVABLE_SELL", 0, net_proceeds, f"Clear sell receivable {item.instrument_id}"),
                    (f"{item.client_id}:TX_COSTS", tx_cost, 0, f"Tx costs {item.instrument_id}"),
                    (f"{item.client_id}:SETTLEMENT_CLEARING", net_proceeds, 0, f"Clear settlement {item.instrument_id}"),
                    (f"{item.client_id}:HOLDINGS:{item.instrument_id}", 0, item.gross_notional_paise, f"Deliver {item.instrument_id}"),
                ]
                self._append_balanced_tx(day, settle_key, item.client_id, legs)
                acct.settled_cash_paise += net_proceeds
                acct.pending_sell_cash_paise -= net_proceeds
                acct.pending_sell_positions[item.instrument_id] -= item.quantity
                if acct.pending_sell_positions[item.instrument_id] == Decimal("0"):
                    del acct.pending_sell_positions[item.instrument_id]
                acct.settled_positions[item.instrument_id] -= item.quantity
                if acct.settled_positions[item.instrument_id] == Decimal("0"):
                    del acct.settled_positions[item.instrument_id]

            self._assert_account_invariants(acct)
            settled_count += 1

        self._pending = remaining
        return settled_count

    def _assert_account_invariants(self, acct: AccountState) -> None:
        if acct.settled_cash_paise < 0:
            raise LedgerInvariantError(f"{acct.client_id}: negative settled cash {acct.settled_cash_paise}")
        if acct.available_cash_paise < 0:
            raise LedgerInvariantError(f"{acct.client_id}: negative available cash {acct.available_cash_paise}")
        if acct.pending_buy_cash_paise < 0 or acct.pending_sell_cash_paise < 0:
            raise LedgerInvariantError(f"{acct.client_id}: negative pending cash")
        for inst_id, qty in acct.settled_positions.items():
            if qty < Decimal("0"):
                raise LedgerInvariantError(f"{acct.client_id}: negative settled position {inst_id}={qty}")
        for inst_id, qty in acct.pending_sell_positions.items():
            if qty < Decimal("0") or acct.available_qty(inst_id) < Decimal("0"):
                raise LedgerInvariantError(f"{acct.client_id}: short position {inst_id}")

    def verify_integrity(self) -> None:
        """Verify hash chain, double-entry trial balance, and all account invariants."""
        prev = self.GENESIS_HASH
        total_debits = 0
        total_credits = 0
        for e in self._entries:
            if e.prev_hash != prev:
                raise LedgerInvariantError(f"Broken hash chain at seq={e.seq}")
            payload = json.dumps(
                {
                    "seq": e.seq,
                    "day": e.day,
                    "tx_id": e.tx_id,
                    "idempotency_key": e.idempotency_key,
                    "client_id": e.client_id,
                    "account": e.account,
                    "debit_paise": e.debit_paise,
                    "credit_paise": e.credit_paise,
                    "description": e.description,
                    "prev_hash": e.prev_hash,
                },
                sort_keys=True,
            )
            expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if e.entry_hash != expected:
                raise LedgerInvariantError(f"Tampered entry hash at seq={e.seq}")
            prev = e.entry_hash
            total_debits += e.debit_paise
            total_credits += e.credit_paise

        if total_debits != total_credits:
            raise LedgerInvariantError(f"Trial balance mismatch: {total_debits} != {total_credits}")
        for acct in self._accounts.values():
            self._assert_account_invariants(acct)
