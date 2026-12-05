# AI Assistance Audit Log

This file records LLM/AI-generated bugs, incorrect assumptions, and their technical diagnoses and fixes for `SUBMISSION.md` Section 8.

## Entry 1 — Phase 4: Passive Breach Remediation & R4/R7 Coupling
- **Where:** `src/agents.py` (`RebalancerAgent.build_remediation_orders`) and `src/orchestrator.py`
- **What went wrong:** When `IndependentAuditor` was introduced in Phase 4, three bugs surfaced:
  1. Selling a downgraded corporate bond (`R7` breach) in isolation caused `FIXED_INCOME` weight to drop below `R4` `hard_min_bps`, so the Compliance Gate rejected the sell as creating a new `R4` breach.
  2. `build_remediation_orders` only remediated `R1`/`R6`/`R7`/`R11`, ignoring passive `R2` (single-issuer appreciation) and `R4` (hard-band drift) breaches.
  3. `Orchestrator` skipped updating the passive-breach timer on days when no orders were proposed, inflating measured remediation durations beyond the 5-day grace period.
- **Technical Diagnosis & Fix:** Paired `R7` forced bond sells with a simultaneous `GSEC_5Y` replacement buy when KYC is valid, added `R2`/`R4`/`R5` remediation paths in `build_remediation_orders`, and moved `_update_hard_band_tracker` to run unconditionally every day (excluding the Day 1–2 initial deployment window).

## Entry 2 — Phase 4: R2 Remediation Target Selection & R6 ESG Filter in R4 Fallback
- **Where:** `src/agents.py` (`RebalancerAgent.build_remediation_orders`)
- **What went wrong:**
  1. `rem-r4b` candidate filtering omitted `client.esg_exclusions` and `is_esg_compliant`, causing repeated `R6` rejections for ESG-constrained clients.
  2. `rem-r2` checked `issuer_paise > cap_bps - 50` in alphabetical order instead of `issuer_paise > cap_bps` by descending position size; under a perturbed 15% cap (`OOS seed=101`), it trimmed a non-breaching issuer at 14.75% (`EQ_LARGE_FIN`), reducing NAV by transaction fees and increasing the actual breaching issuer's (`EQ_MID_HEALTH`) excess by 942 paise.
- **Technical Diagnosis & Fix:** Added ESG and liquidity filters + issuer/sector headroom sorting to `rem-r4b`, and updated `rem-r2` to sort positions descending and trigger only when `issuer_paise > actual_cap_p`.
