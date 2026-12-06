**Submission Header:** Problem 1 - High-Precision Bond Pricing Engine

**Candidate Name:** Nikhil Bendale

**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10985

**Submission Branch:** improve

**GitHub Repository Link:** [Yubi_Bond-Pricing-Engine](https://github.com/Woundrite/Yubi_Bond-Pricing-Engine/tree/improve)

**Target Commit Hash:** 8f9af56fea53e7da937bff0fde7bdea5fbd7a6dc
## 1. Problem Definition

Build a deterministic, high-throughput engine for market curves, complex term sheets, day counts, cash flows, investor demand elasticity, and primary-market clearing-price optimization.

## 2. Solution Approach with Use Case

For a primary bond issue, the user supplies market data, term sheets, an offering grid, and demand assumptions or investor bids:

1. Build holiday calendars and bootstrap zero curves from deposits and par bonds.
2. Generate coupon schedules (stubs, EOM, ex-dividend) and resolve deterministic cash flows.
3. Price the grid; calculate analytic, scenario, and finite-difference demand with `DemandModel`.
4. Enforce coverage/yield feasibility and select the optimal clearing price under `MinYieldWithCoverage`, `MaxProceedsWithCoverage`, or `MultiObjectiveUtility`.
5. Run automated QA invariants and benchmarks.

**Decision Trade-Off:** The core library is separate from the CLI; typed DTOs allow future HTTP/gRPC adapters.

## 3. User Interface Design

`make run` builds the Docker image, tests it, then runs sample pricing, book-build, demand, QA, and benchmarks; subcommands accept external JSON.

## 4. System Architecture & Technical Approach

- **Hybrid Arithmetic:** Cash flows, amortization, accrued interest, and final prices use `rust_decimal::Decimal`; discounting, root-finding, and elasticity use `f64`, pure-Rust `libm`, and Kahan summation. `PreparedBond` shares schedules, curve factors, fair values, and option-date cash flows across matching terms; internal values remain unrounded until public serialization.
- **Schedule & Day-Count Engine:** Anchor-relative month stepping avoids leap-year EOM drift. Supports `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` (Rule 251 regular/short/long stubs), `30/360_US`, `30E/360`, and `30E/360_ISDA`.
- **Pricing & Solver:** Safeguarded Newton with Brent fallback solves YTM, YTC, YTP, YTW, and Z-spread to `< 1e-12`; warm starts/local brackets reduce scans. Curves support `LogLinearDiscount`, `LinearZeroRate`, and `NaturalCubicSplineZero`.
- **Demand & Calibration:** Pluggable models cover `IsoelasticPrice`, duration-linked `LogisticSpread`, and `EmpiricalOrderBook`, calibrated via log-log OLS or damped Levenberg-Marquardt. `DemandAnalysisService` reports $\varepsilon_P=(P/Q)(dQ/dP)$, per-bp yield semi-elasticity, midpoint arc elasticity, scenario changes, and central finite-difference errors. Undefined zero-denominator metrics remain null; unsmoothed empirical books retain step-function semantics.

## 5. Invariants, Concurrency & Edge Conditions

`rayon` parallelizes preparation and valuation batches over immutable `&MarketSnapshot`, using adaptive chunk sizes and order-preserving collection. Requests with matching economic terms share preparation while retaining their IDs. Nine automated QA invariants run in `run-all`:

1. `clean + accrued == dirty` (`max_err=0`)
2. `price ↔ yield` round-trip parity (`< 2e-5`)
3. Coupon-date par-bond identity (`clean=100`, `accrued=0`)
4. Par-curve bootstrap repricing (`1.42e-14`)
5. Strict price-yield monotonicity
6. Law of Demand monotonicity (`Q >= 0`, $\varepsilon_P \le 0$)
7. Analytical vs. central finite-difference elasticity (`8.59e-5` rel. error)
8. Clearing feasibility enforcement
9. Single-thread vs. 12-thread bit-exact JSON equality

Twenty-two integration tests cover leap-year/day-count edges, stubs, FRN caps/floors, callable YTW, extreme yields, elasticity parity, determinism, and invalid inputs. A unit test checks prepared-quote parity.

## 6. Empirical Benchmarks & Performance Metrics

Measured with `cargo run --locked --release -- bench --batch-size 1000` on Windows x86_64, 12 Rayon threads, release profile. Batch figures are medians of three alternating runs and include full in-memory outputs; JSON timing is separate. The mixed batch has 750 repeated 10Y fixed bonds and 250 amortizing callable bonds, with varying clean-price quotes. Compact 1M quotes reuse one prepared 10Y bond and vary YTM, excluding risk and cash-flow detail:

- **1M compact quotes:** `670.33ms` sequential (`1.492M/s`) vs. `171.35ms` parallel (`5.836M/s`, **`3.91x`**).
- **1,000 mixed full valuations:** cohort reuse `8.93ms`/`4.74ms` (`111,986`/`210,979` per second, **`1.88x`**); independent-preparation control `76.16ms`/`15.71ms` (`13,131`/`63,646` per second, **`4.85x`**).
- **Full 10Y fixed valuation:** `p50=19.3µs`; preparation `16.8µs`, prepared valuation `4.0µs`, JSON serialization `17.0µs`.
- **150-point full-valuation grid:** independent preparation plus pricing `p50=1,061.1µs`; prepared pricing `174.4µs` (**`6.08x`**).

## 7. Trade-Off Analysis & Scalability Limits

- **Compile Time vs. LTO:** Whole-crate thin LTO exceeded three minutes; `opt-level=3` measured 50.5s build plus run with sub-35µs pricing.
- **Decimal vs. Float:** Decimal cash flows prevent penny drift at minor conversion cost.
- **Prepared Reuse:** Immutable per-run preparation shares schedules and discount factors; worker-local caches avoid locks and unbounded growth.
- **10x scale:** Full valuation output is the measured bottleneck: serialization is 17.0µs versus 4.0µs for prepared valuation, while detailed cash-flow results stay resident in the batch vector. At 10x data, bound memory with ordered chunks and stream JSON/CSV; benchmark chunk sizes across term-sheet diversity before resizing worker caches.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Antigravity (Gemini); OpenCode (Kimi K3.1 Pro); Codex.
- **Diagnosed Flaw & Fix:** AI-generated spline bootstrap polishing changed `zeros[idx]` inside the Brent callback before calculating its convergence delta. The delta collapsed after one sweep, leaving a `7.75e-7` residual at 2Y. A regression test exposed it; saving `old_z` before solving brings the residual below `1e-9`.
