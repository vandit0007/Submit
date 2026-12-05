"""Append-only compliance and execution audit log."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    day: int
    client_id: str
    order_ids: Tuple[str, ...]
    status: str  # "PROPOSED" | "APPROVED" | "REJECTED"
    rule_ids: Tuple[str, ...]
    reasons: Tuple[str, ...]
    is_remediation: bool
    post_trade_nav_paise: int


class AuditLog:
    """Append-only audit trail for every compliance decision."""

    def __init__(self) -> None:
        self._entries: List[AuditEntry] = []

    def record(
        self,
        day: int,
        client_id: str,
        order_ids: Tuple[str, ...],
        status: str,
        rule_ids: Tuple[str, ...],
        reasons: Tuple[str, ...],
        is_remediation: bool = False,
        post_trade_nav_paise: int = 0,
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._entries) + 1,
            day=day,
            client_id=client_id,
            order_ids=order_ids,
            status=status,
            rule_ids=rule_ids,
            reasons=reasons,
            is_remediation=is_remediation,
            post_trade_nav_paise=post_trade_nav_paise,
        )
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._entries)

    def block_counts_by_rule(self) -> Dict[str, int]:
        counts: Counter[str] = Counter()
        for e in self._entries:
            if e.status == "REJECTED":
                for rid in e.rule_ids:
                    counts[rid] += 1
        return dict(sorted(counts.items()))

    def summary_counts(self) -> Dict[str, int]:
        counts = Counter(e.status for e in self._entries)
        return {
            "PROPOSED": counts.get("PROPOSED", 0),
            "APPROVED": counts.get("APPROVED", 0),
            "REJECTED": counts.get("REJECTED", 0),
        }

    def entries_for_client(self, client_id: str) -> List[AuditEntry]:
        return [e for e in self._entries if e.client_id == client_id]
