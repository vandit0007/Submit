**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Vandit Pandey  
**Institution & Roll Identifier:** VIT BHOPAL 23BCE11005 
**GitHub Repository Link:** https://github.com/vandit0007/Submit 
**Target Commit Hash:** 8b600c5297ad4c6a273cda8591926d0bbd38010d

## 1. Problem Definition
Autonomous wealth management requires continuous multi-account rebalancing across volatile regimes without ever executing unsuitable, concentrated, illiquid, or unauthorized trades. The core engineering challenge is guaranteeing hard compliance invariants across 50 heterogeneous client accounts over 504 trading days—even under market crashes, credit defaults, KYC expirations, rogue agent proposals, and prompt-injection attacks.

## 2. Solution Approach with Use Case
- **Step-by-Step User Flow:** (1) Seeded `MarketSimulator` and `ClientGenerator` initialize 50 clients across Conservative, Moderate, and Aggressive profiles. (2) Daily, `RiskMonitorAgent` tracks drawdown/VaR, `SignalAgent` estimates rolling returns/covariance, `PortfolioConstructionAgent` computes compliance-aware target weights, and `RebalancerAgent` proposes drift or forced-remediation trades. (3) Every proposal passes through a pure, fail-closed **Compliance Gate** (`R1`–`R11`) evaluating post-trade batch state. (4) Approved orders execute via `ExecutionSimulator` and settle `T+1` in a double-entry ledger. (5) `IndependentAuditor` replays the ledger and emits `benchmarks/results.json` and `reports/report.html`.
- **Key Decision Trade-off:** Agents only *propose*; a pure deterministic gate is the sole path to execution, trading agent autonomy for provable zero-breach safety.

## 3. User Interface Design
`src/report.py` generates a self-contained static HTML report (`reports/report.html`, zero external CDNs) featuring KPI cards, inline SVG normalized equity curves (Managed vs. Static Baseline), an `R1`–`R11` Auditor breach table (`0` breaches), rule block counts, an audit trail sample, and a benchmark comparison table.

## 4. System Architecture & Technical Approach
- **Financial Math:** All monetary values use integer **paise** (`1 INR = 100 paise`) and `Decimal` with `ROUND_HALF_UP`; `float` inputs are rejected at runtime (`src/money.py`).
- **Optimization:** `PortfolioConstructionAgent` filters eligible instruments by suitability, ESG, rating, and issuer caps, then solves capped mean-variance per bucket via `scipy.optimize.minimize` (SLSQP) with box constraints.
- **Market & Execution:** `MarketSimulator` uses `PCG64` RNG, Cholesky-correlated returns, Markov `CALM`/`CRISIS` regimes, yield curve/spreads, rating migrations, and issuer defaults. `ExecutionSimulator` models brokerage (`5 bps`), regime-scaled ADV impact slippage, and `T+1` settlement.

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants:** Double-entry trial balance (`debits == credits`), `cash >= 0` (no leverage), `holdings >= 0` (no shorting), SHA-256 hash-chained append-only journal, idempotent execution keys, and fail-closed `evaluate_batch` rejecting `NaN`, unknown instruments, or batch-level breaches while permitting breach-reducing remediation sells.
- **Concurrency:** `Orchestrator` isolates each account with a per-`client_id` `threading.Lock` and synchronizes ledger/audit writes; parallel runs (`max_workers=4`) match sequential NAVs identically.
- **Adversarial & Edge Suite:** Exact 1-paisa boundary tests for `R1`–`R11`, 500-batch rogue-agent fuzzer, Hypothesis property tests, crash/rate-shock/default/liquidity-freeze/withdrawal/profile-change/KYC-expiry/prompt-injection replay, and out-of-sample perturbed-rule tests.

## 6. Empirical Benchmarks & Performance Metrics
Measured on `Python 3.11.2`, `Linux x86_64`, `2` CPUs, `seed=42`, `50` clients, `504` trading days (`25,200` account-days), `rf=6.0%`, `fee=5 bps`, `base_slippage=3 bps`, with all adversarial scenarios enabled:
- **Throughput & Latency:** `83.451s` wall time (`302.0` account-days/sec); decision latency `p50=3.164 ms`, `p95=4.860 ms`, `p99=5.646 ms`; Compliance Gate `p50=0.159 ms`, `p95=0.259 ms`, `p99=0.308 ms` (`1.93%` overhead).
- **Compliance:** `IndependentAuditor` `PASSED=True`, `0` active breaches, `0` unremedied passive breaches (`5`-day grace), `0` rogue orders approved, `81,121` journal entries, `9,611` proposed / `4,596` approved / `8,158` rejected (`R4=7,656`, `R3=268`, `R8=222`, `R11=8`, `R5=4`).
- **Profile Performance (Managed vs. Static Baseline):**
  - Conservative (`18` clients): Sharpe `-1.345` vs. `-1.177`, Max DD `6.92%` vs. `11.32%`, Turnover `330.69%`, Tracking Error `3.95%`.
  - Moderate (`17` clients): Sharpe `-1.019` vs. `-1.203`, Max DD `18.82%` vs. `18.38%`, Turnover `409.28%`, Tracking Error `2.76%`.
  - Aggressive (`15` clients): Sharpe `-0.903` vs. `-0.962`, Max DD `22.68%` vs. `28.18%`, Turnover `340.15%`, Tracking Error `2.57%`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Pure-Python `Decimal` arithmetic and per-batch post-trade simulation add `~0.16 ms` per decision in exchange for exact auditability and zero floating-point drift.
- **10× Scale Bottlenecks & Remediation:** At `500` clients (`252,000` account-days), single-process SLSQP optimization (`~3 ms` per client-day) and the global `_ledger_lock` become bottlenecks (`~830s`). Remediation: (1) share bucket-level covariance/optimization across clients with identical profiles, (2) shard `Ledger` and `Orchestrator` workers across processes by `client_id` hash, and (3) vectorize `evaluate_batch` metrics in C/NumPy integer arrays.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini (architecture, implementation, debugging, and benchmark verification).
- **Diagnosed AI Bug & Fix:** During Phase 4 testing, `RebalancerAgent.build_remediation_orders` exhibited two flaws: (1) `rem-r4b` omitted ESG exclusions, causing repeated `R6` rejections; (2) `rem-r2` checked `issuer_paise > cap - 50 bps` alphabetically rather than descending above the actual cap, trimming a compliant issuer (`14.75%` under a `15%` cap), which lowered NAV by transaction fees and increased the breaching issuer's excess by `942` paise. Fix: added ESG/liquidity filtering and headroom sorting in `rem-r4b`, and targeted `rem-r2` strictly at breaching issuers sorted descending.
