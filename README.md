# Yubi Deterministic Bond Pricing & Primary Book-Building Engine

A deterministic, high-throughput Rust fixed-income pricing and primary-market book-building optimization engine packaged as a reproducible multi-stage Docker runtime.

**Submission branch:** [improve](https://github.com/Woundrite/Yubi_Bond-Pricing-Engine/tree/improve) · **Target commit SHA:** recorded in [SUBMISSION.md](SUBMISSION.md)

## Architectural Execution Flow

```
MarketSnapshotSpec (Calendars + Bootstrapped Curves)
        │
        ▼
BondTermSheet ──▶ Schedule & Day-Count Engine ──▶ Deterministic PricingEngine
(Fixed, Zero,       (ACT/ACT ICMA/ISDA,             (Decimal Cash Flows +
 Step-Up, FRN,       ACT/365F, ACT/360, 30/360,      libm Transcendentals +
 Amortizing,         EOM, Front/Back Stubs,          Kahan Sum + Safeguarded
 Call/Put YTW)       Ex-Dividend Windows)            Newton-Brent Solver)
                                                            │
        ┌───────────────────────────────────────────────────┘
        ├──────────────────▶ DemandAnalysisService (standalone scenarios + finite differences)
        ▼
Candidate Offering Grid ──▶ Modular DemandModel Trait ──▶ BookBuildingService
(Yield / Clean Price /       (Isoelastic, Logistic         (Feasibility Filter +
 Spread-over-Fair Ladder)     Spread, Empirical Bids,       Clearing Optimizer &
                              LM/OLS Calibration)           Sensitivity Analysis)
        │                                                           │
        └──────────────────▶ Integrated QA & Benchmarks ◀───────────┘
```

The core financial engine (`src/lib.rs`) is strictly decoupled from the CLI (`src/main.rs`), exposing typed `serde` request/response DTOs reusable by future HTTP or gRPC adapters without modifying pricing or elasticity math.

## One-Command End-to-End Execution

Run the full sample pricing, standalone demand analysis, book-building calibration/optimization, invariant QA suite, and latency/throughput benchmarks with one command. The container build runs `cargo test --locked --release` before producing the runtime image and saves artifacts under `output/`:

```bash
make run
```

The `Makefile` builds the pinned image and runs it with the host `output/` directory mounted. This completes the end-to-end sample run in the measured environment in under three minutes. The outputs are `pricing_results.json`, `pricing_summary.csv`, `bookbuild_result.json`, `bookbuild_grid.csv`, `demand_analysis.json`, `demand_scenarios.csv`, `qa_report.json`, `benchmark_report.json`, and `run_summary.json`.

```bash
The equivalent direct Docker sequence is `docker build -t yubi-bond-engine .` followed by `docker run --rm -v "$(pwd)/output:/app/output" yubi-bond-engine`.
```

## Targeted CLI Usage (Custom / Out-of-Sample Evaluation)

Mount an evaluation directory containing custom JSON inputs:

```bash
# Price an unseen bond portfolio
docker run --rm -v "$(pwd)/data:/eval:ro" yubi-bond-engine \
  price --market /eval/sample_market.json --input /eval/sample_portfolio.json

# Optimize primary-market clearing price & elasticity
docker run --rm -v "$(pwd)/data:/eval:ro" yubi-bond-engine \
  bookbuild --market /eval/sample_market.json --input /eval/sample_issuance.json

# Standalone demand sensitivity, yield scenarios, and finite-difference checks
docker run --rm -v "$(pwd)/data:/eval:ro" yubi-bond-engine \
  demand --market /eval/sample_market.json --input /eval/sample_demand.json

# Run only the automated invariant suite or benchmarks
docker run --rm yubi-bond-engine qa --data-dir /app/data
docker run --rm yubi-bond-engine bench --batch-size 1000
```

## Standalone Demand Analytics

`demand` accepts a normal `PricingRequest`, any explicit `DemandModelConfig`, a finite-difference step (default `0.25` bp), and ordered nonzero yield shocks (default `[-10, -5, 5, 10]` bps). It fixes the resolved settlement date and reprices each yield shock against the same market. With clean price `P`, demand `Q`, and yield in basis points `y_bps`, the local metrics are:

\[
\varepsilon_P=\frac{P}{Q}\frac{dQ}{dP},\qquad
s_y=\frac{1}{Q}\frac{dQ}{dy_{bps}}.
\]

Each scenario also reports midpoint arc elasticity:

\[
\varepsilon_{arc}=\frac{(Q_1-Q_0)/((Q_1+Q_0)/2)}{(P_1-P_0)/((P_1+P_0)/2)}.
\]

The central finite-difference check reprices at `y0 ± h`, reports `(Q_up-Q_down)/(P_up-P_down)`, converts that slope to price elasticity, and computes yield semi-elasticity as `(Q_up-Q_down)/(2h)/Q0`. Absolute errors compare these discrete values with the analytical base metrics. Undefined zero-denominator metrics are JSON `null`, not fabricated zeros.

**Units:** JSON `ytm` and `fair_value_ytm` are decimal yields (`0.07 = 7%`); CSV `ytm_pct` is percent. Prices are percentage points of par. Demand and demand changes use the model's notional units. `demand_change_pct` and `clean_price_change_pct` are fractional ratios (`0.01 = 1%`), while `yield_semi_elasticity_per_bp` is fractional demand change per +1 bp. `marginal_dq_dp` is notional per +1.00 clean-price point.

An unsmoothed empirical order book is a step function: away from bid discontinuities its analytical local derivatives are zero, but scenario and finite-difference demand can still move discretely. No derivative is implied at a discontinuity.

## Full-Precision Internals and Prepared Reuse

`PreparedBond` resolves the schedule, future flow points, accrued interest, and curve fair value once per bond/settlement, then shares that immutable state across related quotes. Demand shocks, book-building grids, and calibration observations reuse it without a global mutable cache or invalidation risk. Rayon workers share the same prepared value by reference. Curve-priced cohorts precompute discount factors for base and risk-shifted curves; repeated curve lookups use an 8,192-slot worker-local direct-mapped cache, avoiding locks and unbounded growth.

Internal valuations and demand estimates retain unrounded `f64` prices and quantities for analytical derivatives, scenarios, finite differences, coverage, proceeds, and objectives. Existing public `Decimal` outputs keep their rounding at the serialization boundary. `demand_change_notional` remains the exact difference of the displayed rounded quantities.

Full valuation batches group requests by economic term-sheet contents and settlement date, resolve each cohort once, and retain each request's ID and output position. Option-date cash flows are prepared once per bond. In the latest Windows x86_64 release run (12 Rayon threads), a 1,000-request mixed batch measured `111,986 valuations/s` sequentially and `210,979/s` in parallel (**1.88×**); independent preparation measured `13,131/s` and `63,646/s` on the same batch. A 10Y fixed valuation measured `p50=19.3µs`; preparation was `16.8µs`, prepared evaluation with all metrics and cash flows `4.0µs`, and full JSON serialization `17.0µs`. For a 150-point grid, independent preparation plus pricing measured `p50=1,061.1µs`; prepared pricing measured `174.4µs` (**6.08×**).

CLI JSON is written through a buffered writer to avoid holding a second full-size serialized string in memory.

The one-million compact quote workload remains separate: it uses one prepared 10Y fixed bond, varies YTM quotes, and omits risk and detailed cash-flow output. It measured `1.492M quotes/s` sequentially and `5.836M quotes/s` in parallel (**3.91×**).

## High-Throughput Price-Only API

Callers that need only prices can use `PricingEngine::price_only` and `price_only_batch`, or the same-bond cohort APIs. These return clean, dirty, and accrued prices without calculating unused risk or allocating detailed discounted-cash-flow output. `price_only_quotes_for_bond` resolves a schedule once and prices a quote slice in parallel; sequential counterparts are available for single-thread execution. The complete `BondValuation` path remains available through `price`, `price_batch`, and `price_quotes_for_bond`; `price_batch` shares preparation across matching terms and settlement dates.

```rust
let prices = engine.price_only_quotes_for_bond(
    &bond,
    settlement_date,
    &quotes,
    &market,
)?;
```

The release benchmark report includes a one-million-quote compact workload with separate sequential and Rayon throughput. This measures repeated quotes for one bond; it is intentionally distinct from the heterogeneous full-valuation batch metric.

Local example:

```bash
cargo run --locked --release -- demand --market data/sample_market.json \
  --input data/sample_demand.json --output output/demand_analysis.json \
  --csv output/demand_scenarios.csv
```

## Local Cargo Commands

```bash
cargo test --locked --release
cargo run --locked --release -- run-all --data-dir data --output-dir output
```

## Repository Layout

- `Cargo.toml` / `Cargo.lock`: Pinned Rust dependencies (`rust:1.87.0` toolchain).
- `Dockerfile`: Multi-stage reproducible build + minimal Debian Bookworm runtime.
- `Makefile`: One-command build and end-to-end sample run (`make run`).
- `src/`: Modular core pricing, curve bootstrapping, elasticity, calibration, book-building, QA, benchmark, and CLI modules.
- `tests/`: Automated unit, edge-case, and financial invariant verification suites.
- `data/`: Sample market snapshot, multi-convention portfolio, and primary book-building scenario.
- `SUBMISSION.md`: Technical report (<= 800 words) conforming to the challenge specification.
