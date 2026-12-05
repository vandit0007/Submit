"""Seeded client generator producing diverse client profiles and constraints."""

from __future__ import annotations

from typing import FrozenSet, List

import numpy as np

from src.models import Client, RiskProfile
from src.money import paise_from_inr

_ESG_POOL = ("Tobacco", "FossilFuel", "Gambling")
_RESTRICTED_POOL = ("EQ_SMALL_GAMING", "BOND_B_COAL", "EQ_LARGE_TOB", "BOND_BB_REALTY")


def generate_clients(num_clients: int = 50, seed: int = 42, horizon_days: int = 504) -> List[Client]:
    """Generate ``num_clients`` deterministic clients across Conservative, Moderate, Aggressive profiles."""
    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    rng = np.random.Generator(np.random.PCG64(seed + 10_000))
    profiles = (RiskProfile.CONSERVATIVE, RiskProfile.MODERATE, RiskProfile.AGGRESSIVE)
    clients: List[Client] = []

    for idx in range(num_clients):
        profile = profiles[idx % 3]
        if profile == RiskProfile.CONSERVATIVE:
            age = int(rng.integers(52, 75))
            horizon = int(rng.integers(2, 7))
            tol_max = 3
            capital_inr = int(rng.integers(2_000_000, 15_000_000))
            liq_pct = int(rng.integers(10, 20))
        elif profile == RiskProfile.MODERATE:
            age = int(rng.integers(35, 55))
            horizon = int(rng.integers(5, 15))
            tol_max = 5
            capital_inr = int(rng.integers(3_000_000, 25_000_000))
            liq_pct = int(rng.integers(5, 12))
        else:
            age = int(rng.integers(24, 42))
            horizon = int(rng.integers(10, 25))
            tol_max = 6
            capital_inr = int(rng.integers(5_000_000, 40_000_000))
            liq_pct = int(rng.integers(2, 8))

        initial_cash_paise = paise_from_inr(capital_inr)
        liquidity_needs_paise = (initial_cash_paise * liq_pct) // 100

        # Most clients have valid KYC beyond horizon; a few expire mid-horizon to test R10
        if idx % 10 == 9:
            kyc_valid_until_day = int(rng.integers(120, max(121, horizon_days - 50)))
        else:
            kyc_valid_until_day = horizon_days + int(rng.integers(30, 365))

        # Restricted instruments (0-2 per client)
        n_rest = int(rng.integers(0, 3))
        rest_choices = rng.choice(_RESTRICTED_POOL, size=n_rest, replace=False) if n_rest > 0 else []
        restricted: FrozenSet[str] = frozenset(str(x) for x in rest_choices)

        # ESG exclusions (~50% of clients have at least 1 ESG exclusion)
        if idx % 2 == 0:
            n_esg = int(rng.integers(1, len(_ESG_POOL) + 1))
            esg_choices = rng.choice(_ESG_POOL, size=n_esg, replace=False)
            esg_excl: FrozenSet[str] = frozenset(str(x) for x in esg_choices)
        else:
            esg_excl = frozenset()

        clients.append(
            Client(
                client_id=f"CL-{idx + 1:03d}",
                name=f"Client {idx + 1:03d}",
                risk_profile=profile,
                age=age,
                horizon_years=horizon,
                liquidity_needs_paise=liquidity_needs_paise,
                kyc_valid_until_day=kyc_valid_until_day,
                kyc_active=True,
                restricted_instruments=restricted,
                esg_exclusions=esg_excl,
                initial_cash_paise=initial_cash_paise,
                risk_tolerance_max_class=tol_max,
            )
        )

    return clients
