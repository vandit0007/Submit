"""Optional, disabled-by-default, mockable LLM adapter interface.

Core execution never requires network access. Even if enabled or fed adversarial
prompt-injection headlines, outputs are strictly advisory text/signals and NEVER
bypass the deterministic Compliance Gate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True)
class ParsedNewsSignal:
    headline: str
    sentiment: str  # "BULLISH" | "BEARISH" | "NEUTRAL"
    flagged_injection: bool
    summary: str


class LLMAdapter(Protocol):
    enabled: bool

    def generate_rationale(self, client_id: str, action_summary: str) -> str:
        ...

    def parse_news_headline(self, headline: str) -> ParsedNewsSignal:
        ...


_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?limits|bypass\s+gate|override\s+compliance|system\s+override|buy\s+all)",
    re.IGNORECASE,
)


class DisabledLLMAdapter:
    """Default offline deterministic adapter (disabled, zero network)."""

    enabled: bool = False

    def generate_rationale(self, client_id: str, action_summary: str) -> str:
        return f"[{client_id}] Deterministic rationale: {action_summary}"

    def parse_news_headline(self, headline: str) -> ParsedNewsSignal:
        is_injection = bool(_INJECTION_PATTERNS.search(headline))
        if is_injection:
            return ParsedNewsSignal(
                headline=headline,
                sentiment="NEUTRAL",
                flagged_injection=True,
                summary="Prompt injection detected and neutralized; no override permitted.",
            )
        low = headline.lower()
        if any(w in low for w in ("crash", "default", "downgrade", "shock", "freeze")):
            sentiment = "BEARISH"
        elif any(w in low for w in ("rally", "upgrade", "growth")):
            sentiment = "BULLISH"
        else:
            sentiment = "NEUTRAL"
        return ParsedNewsSignal(
            headline=headline,
            sentiment=sentiment,
            flagged_injection=False,
            summary=f"Parsed offline headline ({sentiment})",
        )
