**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Nikhil Bendale
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10985
**GitHub Repository Link:** [github.com/Woundrite/Yubi_Bond-Pricing-Engine](https://github.com/Woundrite/Yubi_Bond-Pricing-Engine/)
**Target Commit Hash:** be912cad697ac912686227bf64542f726fead242

## 1. Problem Definition

Build a deterministic, high-throughput engine for market curves, complex term sheets, day counts, cash flows, investor demand elasticity, and primary-market clearing-price optimization.

## 2. Solution Approach with Use Case

Targeting **primary-market bond book-building and clearing-price optimization**, the user provides a market snapshot, bond term sheets, an offering grid, and demand assumptions or investor bids:

1. Build holiday calendars and bootstrap zero curves from deposits and par bonds.
2. Generate coupon schedules (stubs, EOM, ex-dividend) and resolve deterministic cash flows.
3. Price bonds and offering grids; evaluate demand analytically and through yield-shock scenarios and central finite differences via the modular `DemandModel` trait.
4. Enforce coverage/yield feasibility and select the optimal clearing price under `MinYieldWithCoverage`, `MaxProceedsWithCoverage`, or `MultiObjectiveUtility`.
5. Run automated QA invariants and benchmarks.

**Decision Trade-Off:** `yubi_engine` (`src/lib.rs`) separates financial logic from the Dockerized batch CLI; typed DTOs permit future HTTP/gRPC adapters without changing pricing or elasticity math.

## 3. User Interface Design

The Docker entrypoint (`yubi-engine`) defaults to `run-all`, emitting pricing, book-building, standalone demand, QA, and benchmark JSON plus pricing, grid, and demand-scenario CSVs. Subcommands (`price`, `demand`, `bookbuild`, `calibrate`, `qa`, `bench`) process mounted external JSON files.

## 4. System Architecture & Technical Approach

- **Hybrid Deterministic Arithmetic:** Cash flows, amortization, accrued interest, and final prices use base-10 `rust_decimal::Decimal`. Discounting, root-finding, and elasticity use IEEE-754 `f64` with pure-Rust `libm` transcendentals (`exp`, `log`, `pow`) and ordered Kahan summation, ensuring bit-exact parity across Windows and Linux containers. `PreparedBond` shares resolved schedules and fair values across related quotes; internal `f64` quantities remain unrounded until public `Decimal` serialization.
- **Schedule & Day-Count Engine:** Anchor-relative month stepping avoids leap-year EOM drift. Supports `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` (Rule 251 regular/short/long stubs), `30/360_US`, `30E/360`, and `30E/360_ISDA`.
- **Pricing & Solver:** Safeguarded Newton-Raphson with Brent fallback converges to `< 1e-12` for YTM, YTC, YTP, YTW, and Z-spread. Curves support `LogLinearDiscount`, `LinearZeroRate`, and `NaturalCubicSplineZero`.
- **Demand & Calibration:** Pluggable models cover `IsoelasticPrice`, duration-linked `LogisticSpread`, and `EmpiricalOrderBook`, calibrated via log-log OLS or damped Levenberg-Marquardt. `DemandAnalysisService` reports $\varepsilon_P=(P/Q)(dQ/dP)$, per-bp yield semi-elasticity, midpoint arc elasticity, scenario changes, and central finite-difference errors. Undefined zero-denominator metrics remain null; unsmoothed empirical books retain step-function semantics.

## 5. Invariants, Concurrency & Edge Conditions

`rayon` parallelizes batch pricing and grid sweeps over immutable `&MarketSnapshot` using order-preserving collection. Nine automated QA invariants run in `run-all`:

1. `clean + accrued == dirty` (`max_err=0`)
2. `price ↔ yield` round-trip parity (`< 2e-5`)
3. Coupon-date par-bond identity (`clean=100`, `accrued=0`)
4. Par-curve bootstrap repricing (`1.42e-14`)
5. Strict price-yield monotonicity
6. Law of Demand monotonicity (`Q >= 0`, $\varepsilon_P \le 0$)
7. Analytical vs. central finite-difference elasticity (`8.59e-5` rel. error)
8. Clearing feasibility enforcement
9. Single-thread vs. 12-thread bit-exact JSON equality

Nineteen integration tests cover leap-year/day-count edges, short-stub reference periods, FRN caps/floors, callable YTW, extreme yields, analytical/finite-difference parity, arc formulas, zero-demand nulls, standalone/book-building parity, determinism, and rejection of invalid shocks or empirical limits. A unit test proves prepared and independently resolved quotes remain bit-for-bit identical.

## 6. Empirical Benchmarks & Performance Metrics

Measured inside Docker (`rust:1.87.0` release, `debian:bookworm-slim`, `linux/x86_64`, 12 threads, 8-tenor bootstrapped G-Sec curve, 6-bond mixed portfolio, 151-point grid):

- **8-Tenor Par Bootstrap:** `p50=21.68µs`, `p95=28.63µs`, `p99=37.26µs` (`43,765/s`)
- **10Y Fixed Bond (YTM+Z-Spread+Risk):** `p50=31.25µs`, `p95=47.02µs`, `p99=62.01µs` (`29,308/s`)
- **Complex Amortizing Step-Up Callable:** `p50=33.72µs`, `p95=42.17µs`, `p99=51.13µs` (`28,130/s`)
- **150-Point Book-Building + Calibration:** `p50=3.26ms`, `p95=4.28ms`, `p99=4.53ms` (`306.4/s`; $R^2=0.99967$)
- **1,000-Bond Batch:** `34.47ms` seq (`29,014/s`) vs. `7.04ms` par (`141,958/s`, **`4.89x` speedup**)
- **Cold Docker Build + Run:** `50.53s` total (`49.23s` build + `1.30s` run).

## 7. Trade-Off Analysis & Scalability Limits

- **Compile Time vs. LTO:** Whole-crate `lto="thin"` + `codegen-units=1` exceeded the 3-minute build limit; `opt-level=3` cuts build+run to `50.5s` while keeping sub-35µs pricing.
- **Decimal vs. Float:** Decimal cash flows prevent penny drift at minor conversion cost.
- **Prepared Reuse:** Immutable per-run prepared bonds avoid global invalidation; Windows `p50` grid latency fell from `993.4µs` to `336.7µs` (**2.95×**).

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Antigravity (Gemini); OpenCode (Kimi K3.1 Pro).
- **Diagnosed Flaw & Fix:** In `NaturalCubicSplineZero` bootstrap polishing, the initial code mutated `zeros[idx]` inside the `solve_brent_simple` closure before measuring `(zeros[idx] - solved_z).abs()`. Because the closure already overwrote `zeros[idx]` on its last probe, `diff` collapsed near zero and terminated after one sweep, leaving a `7.75e-7` residual at `T=2Y`. Caught by `cubic_spline_bootstrap_reprices_instruments_cleanly`, fixed by saving `old_z = zeros[idx]` before solving, and verified `< 1e-9`.
- **Demand Audit & Fix:** Added standalone scenario/finite-difference analysis, full-precision internal estimates, prepared schedule reuse, and bit-equivalence tests. Empirical bids require exactly one finite yield or positive clean-price limit; model contexts reject nonfinite inputs.
