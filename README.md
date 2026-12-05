# Autonomous Portfolio Management System (APMS)

Deterministic, compliance-first multi-agent portfolio management system managing 50 simulated client accounts over a 504-trading-day (2-year) horizon with zero compliance breaches and zero unsuitable trades.

## Architecture

```mermaid
flowchart LR
    M["MarketSimulator (Cholesky + Regimes + Credit)"] --> S["SignalAgent"]
    S --> P["PortfolioConstructionAgent (scipy SLSQP)"]
    P --> R["RebalancerAgent (Drift + Remediation)"]
    SC["ScenarioInjector / Rogue / News"] --> R
    R -->|"PROPOSED"| G["Deterministic Compliance Gate (R1-R11, Fail-Closed)"]
    G -->|"APPROVED"| E["ExecutionSimulator (Fees, Slippage, T+1)"]
    G -->|"REJECTED"| A["AuditLog"]
    G --> A
    E --> L["Double-Entry Hash-Chained Ledger (Integer Paise)"]
    L --> AU["IndependentAuditor (Post-Run Replay)"]
```

## Quick Start

### 1. Run End-to-End (50 Clients × 504 Days + Benchmarks + HTML Report)
```bash
make run
```
Outputs:
- `benchmarks/results.json` — Latency (`p50`/`p95`/`p99`), throughput, gate overhead, per-profile Sharpe/drawdown/turnover/costs/tracking error vs. static baseline, rule block counts.
- `reports/report.html` — Self-contained static HTML report (SVG equity curves, breach table = 0, audit sample, benchmark table).

### 2. Run Full Test Suite
```bash
make test
```

### 3. Reproducible Lockfile & Offline Docker
```bash
make lock
make docker-build
make docker-run
```
