use std::hint::black_box;
use std::time::Instant;

use chrono::NaiveDate;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::bond::{
    AmortizationSpec, BondTermSheet, CouponSpec, EmbeddedOptionSpec, OptionEvent, PrincipalPayment,
    RateStep,
};
use crate::bookbuilding::{
    BookBuildingRequest, BookBuildingService, CandidateGridSpec, DemandSourceSpec,
    IssuanceObjective,
};
use crate::calendar::BusinessDayConvention;
use crate::curve::{
    BootstrapInstrument, CurveSource, CurveSpec, InterpolationMethod, MarketSnapshot,
    MarketSnapshotSpec, YieldCurve,
};
use crate::daycount::{DayCountConvention, Frequency};
use crate::elasticity::{DemandModelConfig, InvestorSegmentConfig};
use crate::error::EngineError;
use crate::pricing::{PricingEngine, PricingInput, PricingRequest};
use crate::schedule::{ScheduleConfig, StubRule};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyBenchmark {
    pub workload: String,
    pub iterations: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub mean_us: f64,
    pub throughput_ops_per_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParallelScalingBenchmark {
    pub batch_size: usize,
    pub threads: usize,
    pub sequential_ms: f64,
    pub parallel_ms: f64,
    pub sequential_bonds_per_sec: f64,
    pub parallel_bonds_per_sec: f64,
    pub speedup_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub environment: BenchmarkEnvironment,
    pub latency_benchmarks: Vec<LatencyBenchmark>,
    pub batch_scaling: ParallelScalingBenchmark,
    pub price_only_million_scaling: ParallelScalingBenchmark,
}

const PRICE_ONLY_MILLION_BATCH_SIZE: usize = 1_000_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkEnvironment {
    pub os: String,
    pub arch: String,
    pub rayon_threads: usize,
    pub opt_profile: String,
}

/// Executes warmed latency and throughput benchmarks across pricing, curve bootstrapping,
/// batch scaling, and 150-point primary book-building optimization.
pub fn run_benchmarks(batch_size: usize) -> Result<BenchmarkReport, EngineError> {
    let pricer = PricingEngine::new();
    let book_service = BookBuildingService::new();

    let instruments = vec![
        BootstrapInstrument::Deposit {
            tenor_years: 0.25,
            simple_rate: 0.064,
        },
        BootstrapInstrument::Deposit {
            tenor_years: 0.50,
            simple_rate: 0.0655,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 1.0,
            par_coupon_rate: 0.067,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 2.0,
            par_coupon_rate: 0.0685,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 3.0,
            par_coupon_rate: 0.070,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 5.0,
            par_coupon_rate: 0.0715,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 7.0,
            par_coupon_rate: 0.0725,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 10.0,
            par_coupon_rate: 0.0735,
            frequency: Frequency::SemiAnnual,
        },
    ];
    let curve_spec = CurveSpec {
        curve_id: "BENCH_GSEC".to_string(),
        day_count: DayCountConvention::Act365Fixed,
        interpolation: InterpolationMethod::LogLinearDiscount,
        source: CurveSource::BootstrapFromQuotes { instruments },
    };
    let market_spec = MarketSnapshotSpec {
        valuation_date: NaiveDate::from_ymd_opt(2026, 3, 16).expect("valid date"),
        calendars: Vec::new(),
        curves: vec![curve_spec.clone()],
    };
    let market = MarketSnapshot::from_spec(&market_spec)?;

    let fixed_bond = sample_fixed_bond("BENCH_FIXED_10Y", "BENCH_GSEC");
    let fixed_req = PricingRequest {
        bond: fixed_bond.clone(),
        quote: PricingInput::CleanPricePct(Decimal::new(10025, 2)),
        settlement_date: None,
    };

    let complex_bond = sample_complex_bond("BENCH_COMPLEX_AMORT_CALL", "BENCH_GSEC");
    let complex_req = PricingRequest {
        bond: complex_bond,
        quote: PricingInput::CleanPricePct(Decimal::new(10110, 2)),
        settlement_date: None,
    };

    let book_req = BookBuildingRequest {
        bond: fixed_bond,
        settlement_date: None,
        grid: CandidateGridSpec::SpreadOverFairBpsRange {
            min_bps: -10.0,
            max_bps: 64.5,
            step_bps: 0.5,
        },
        demand_source: DemandSourceSpec::ExplicitModel {
            model: DemandModelConfig::LogisticSpread {
                use_concession_over_fair_value: true,
                segments: vec![
                    InvestorSegmentConfig {
                        name: "Institutional".to_string(),
                        max_capacity_notional: Decimal::from(900),
                        midpoint_bps: 15.0,
                        steepness_per_bp: 0.16,
                    },
                    InvestorSegmentConfig {
                        name: "Treasury".to_string(),
                        max_capacity_notional: Decimal::from(500),
                        midpoint_bps: 22.0,
                        steepness_per_bp: 0.14,
                    },
                    InvestorSegmentConfig {
                        name: "Wealth".to_string(),
                        max_capacity_notional: Decimal::from(350),
                        midpoint_bps: 28.0,
                        steepness_per_bp: 0.11,
                    },
                ],
            },
        },
        objective: IssuanceObjective::MinYieldWithCoverage {
            target_issue_size: Decimal::from(1000),
            min_coverage_ratio: 1.25,
            max_yield: Some(0.085),
        },
    };

    let b_curve = measure_latency("8-Tenor Par-Curve Bootstrap", 100, 400, || {
        YieldCurve::from_spec(black_box(&curve_spec))
    })?;
    let b_fixed = measure_latency(
        "Single 10Y Fixed Bond (YTM + Z-Spread + Risk)",
        200,
        1500,
        || pricer.price(black_box(&fixed_req), black_box(&market)),
    )?;
    let b_complex = measure_latency(
        "Complex Amortizing Step-Up Callable Bond (YTM/YTC/YTW + EffDur)",
        100,
        800,
        || pricer.price(black_box(&complex_req), black_box(&market)),
    )?;
    let grid_base_req = PricingRequest {
        bond: book_req.bond.clone(),
        quote: PricingInput::YieldToMaturity(0.07),
        settlement_date: book_req.settlement_date,
    };
    let grid_prepared =
        pricer.prepare_bond(&grid_base_req.bond, grid_base_req.settlement_date, &market)?;
    let fair_ytm = grid_prepared.fair_value_ytm.expect("benchmark curve");
    let grid_quotes: Vec<PricingInput> = (0..150)
        .map(|i| PricingInput::YieldToMaturity(fair_ytm + (-10.0 + i as f64 * 0.5) * 1e-4))
        .collect();
    let grid_requests: Vec<PricingRequest> = grid_quotes
        .iter()
        .map(|quote| PricingRequest {
            bond: grid_base_req.bond.clone(),
            quote: quote.clone(),
            settlement_date: grid_base_req.settlement_date,
        })
        .collect();
    let b_grid_independent = measure_latency(
        "150-Point Grid with Independent Schedule Resolution",
        10,
        60,
        || pricer.price_batch(black_box(&grid_requests), black_box(&market)),
    )?;
    let b_grid_prepared = measure_latency(
        "150-Point Grid with Prepared Schedule Reuse",
        10,
        60,
        || {
            let prepared = pricer.prepare_bond(
                &grid_base_req.bond,
                grid_base_req.settlement_date,
                black_box(&market),
            )?;
            pricer.price_prepared_batch(&prepared, black_box(&grid_quotes), black_box(&market))
        },
    )?;
    let b_book = measure_latency(
        "150-Point Primary Book-Building & Clearing Optimization",
        10,
        60,
        || book_service.optimize(black_box(&book_req), black_box(&market)),
    )?;

    // Batch portfolio scaling (sequential vs rayon parallel).
    let mut batch = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        if i % 4 == 0 {
            let mut r = complex_req.clone();
            r.bond.id = format!("BOND_{i:04}");
            batch.push(r);
        } else {
            let mut r = fixed_req.clone();
            r.bond.id = format!("BOND_{i:04}");
            let px = Decimal::new(9850 + ((i % 400) as i64), 2);
            r.quote = PricingInput::CleanPricePct(px);
            batch.push(r);
        }
    }

    // Warm up rayon pool and allocator.
    let _ = pricer.price_batch(&batch[..batch_size.min(64)], &market)?;

    let t_seq0 = Instant::now();
    let seq_res = pricer.price_batch_sequential(black_box(&batch), black_box(&market))?;
    black_box(&seq_res);
    let seq_secs = t_seq0.elapsed().as_secs_f64().max(1e-9);

    let t_par0 = Instant::now();
    let par_res = pricer.price_batch(black_box(&batch), black_box(&market))?;
    black_box(&par_res);
    let par_secs = t_par0.elapsed().as_secs_f64().max(1e-9);

    let batch_scaling = ParallelScalingBenchmark {
        batch_size,
        threads: rayon::current_num_threads(),
        sequential_ms: seq_secs * 1000.0,
        parallel_ms: par_secs * 1000.0,
        sequential_bonds_per_sec: (batch_size as f64) / seq_secs,
        parallel_bonds_per_sec: (batch_size as f64) / par_secs,
        speedup_factor: seq_secs / par_secs,
    };

    // The compact workload holds term-sheet preparation constant and measures one million
    // quote evaluations without building the large per-bond cash-flow/risk objects.
    let first_fast_quote = PricingInput::YieldToMaturity(0.07);
    let fast_prepared = pricer.prepare_bond_for_price_only(
        &book_req.bond,
        book_req.settlement_date,
        &first_fast_quote,
        &market,
    )?;
    let fast_quotes: Vec<PricingInput> = (0..PRICE_ONLY_MILLION_BATCH_SIZE)
        .map(|i| PricingInput::YieldToMaturity(0.045 + (i % 1_000) as f64 * 0.00001))
        .collect();
    let _ = pricer.price_only_prepared_batch_sequential(&fast_prepared, &fast_quotes[..64])?;
    let _ = pricer.price_only_prepared_batch(&fast_prepared, &fast_quotes[..64])?;

    let t_fast_seq = Instant::now();
    let fast_seq_result =
        pricer.price_only_prepared_batch_sequential(&fast_prepared, &fast_quotes)?;
    black_box(&fast_seq_result);
    let fast_seq_secs = t_fast_seq.elapsed().as_secs_f64().max(1e-9);
    drop(fast_seq_result);

    let t_fast_par = Instant::now();
    let fast_par_result = pricer.price_only_prepared_batch(&fast_prepared, &fast_quotes)?;
    black_box(&fast_par_result);
    let fast_par_secs = t_fast_par.elapsed().as_secs_f64().max(1e-9);
    drop(fast_par_result);

    let price_only_million_scaling = ParallelScalingBenchmark {
        batch_size: PRICE_ONLY_MILLION_BATCH_SIZE,
        threads: rayon::current_num_threads(),
        sequential_ms: fast_seq_secs * 1000.0,
        parallel_ms: fast_par_secs * 1000.0,
        sequential_bonds_per_sec: PRICE_ONLY_MILLION_BATCH_SIZE as f64 / fast_seq_secs,
        parallel_bonds_per_sec: PRICE_ONLY_MILLION_BATCH_SIZE as f64 / fast_par_secs,
        speedup_factor: fast_seq_secs / fast_par_secs,
    };

    Ok(BenchmarkReport {
        environment: BenchmarkEnvironment {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            rayon_threads: rayon::current_num_threads(),
            opt_profile: if cfg!(debug_assertions) {
                "debug".to_string()
            } else {
                "release".to_string()
            },
        },
        latency_benchmarks: vec![
            b_curve,
            b_fixed,
            b_complex,
            b_grid_independent,
            b_grid_prepared,
            b_book,
        ],
        batch_scaling,
        price_only_million_scaling,
    })
}

fn measure_latency<T, F>(
    workload: &str,
    warmup: usize,
    iterations: usize,
    mut op: F,
) -> Result<LatencyBenchmark, EngineError>
where
    F: FnMut() -> Result<T, EngineError>,
{
    for _ in 0..warmup {
        black_box(op()?);
    }

    let mut samples_us = Vec::with_capacity(iterations);
    let total_start = Instant::now();
    for _ in 0..iterations {
        let t0 = Instant::now();
        let out = op()?;
        black_box(out);
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let total_secs = total_start.elapsed().as_secs_f64().max(1e-9);
    samples_us.sort_by(f64::total_cmp);

    let mean_us = samples_us.iter().sum::<f64>() / (iterations as f64);
    Ok(LatencyBenchmark {
        workload: workload.to_string(),
        iterations,
        p50_us: percentile(&samples_us, 0.50),
        p95_us: percentile(&samples_us, 0.95),
        p99_us: percentile(&samples_us, 0.99),
        p999_us: percentile(&samples_us, 0.999),
        mean_us,
        throughput_ops_per_sec: (iterations as f64) / total_secs,
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn sample_fixed_bond(id: &str, curve_id: &str) -> BondTermSheet {
    BondTermSheet {
        id: id.to_string(),
        currency: "INR".to_string(),
        face_value: Decimal::from(100_000),
        issue_date: NaiveDate::from_ymd_opt(2026, 3, 16).expect("valid date"),
        dated_date: NaiveDate::from_ymd_opt(2026, 3, 16).expect("valid date"),
        maturity_date: NaiveDate::from_ymd_opt(2036, 3, 16).expect("valid date"),
        schedule: ScheduleConfig {
            frequency: Frequency::SemiAnnual,
            stub_rule: StubRule::ShortFront,
            accrual_convention: BusinessDayConvention::Unadjusted,
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            calendar_id: "IN_FBIL".to_string(),
            end_of_month: false,
            first_coupon_date: None,
            penultimate_coupon_date: None,
        },
        day_count: DayCountConvention::ActActIcma,
        settlement_days: 1,
        ex_dividend_days: 0,
        benchmark_curve_id: Some(curve_id.to_string()),
        coupon_spec: CouponSpec::Fixed {
            annual_rate: Decimal::new(765, 4),
        },
        amortization: AmortizationSpec::Bullet,
        embedded_options: EmbeddedOptionSpec::default(),
        price_rounding_scale: 6,
    }
}

fn sample_complex_bond(id: &str, curve_id: &str) -> BondTermSheet {
    BondTermSheet {
        id: id.to_string(),
        currency: "INR".to_string(),
        face_value: Decimal::from(100_000),
        issue_date: NaiveDate::from_ymd_opt(2025, 10, 1).expect("valid date"),
        dated_date: NaiveDate::from_ymd_opt(2025, 10, 1).expect("valid date"),
        maturity_date: NaiveDate::from_ymd_opt(2032, 4, 1).expect("valid date"),
        schedule: ScheduleConfig {
            frequency: Frequency::SemiAnnual,
            stub_rule: StubRule::ShortFront,
            accrual_convention: BusinessDayConvention::Unadjusted,
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            calendar_id: "IN_FBIL".to_string(),
            end_of_month: false,
            first_coupon_date: None,
            penultimate_coupon_date: None,
        },
        day_count: DayCountConvention::ActActIcma,
        settlement_days: 1,
        ex_dividend_days: 5,
        benchmark_curve_id: Some(curve_id.to_string()),
        coupon_spec: CouponSpec::StepUp {
            initial_rate: Decimal::new(740, 4),
            steps: vec![RateStep {
                effective_date: NaiveDate::from_ymd_opt(2029, 4, 1).expect("valid date"),
                annual_rate: Decimal::new(790, 4),
            }],
        },
        amortization: AmortizationSpec::Scheduled {
            principal_payments: vec![
                PrincipalPayment {
                    payment_date: NaiveDate::from_ymd_opt(2030, 4, 1).expect("valid date"),
                    amount: Decimal::from(25_000),
                },
                PrincipalPayment {
                    payment_date: NaiveDate::from_ymd_opt(2031, 4, 1).expect("valid date"),
                    amount: Decimal::from(25_000),
                },
                PrincipalPayment {
                    payment_date: NaiveDate::from_ymd_opt(2032, 4, 1).expect("valid date"),
                    amount: Decimal::from(50_000),
                },
            ],
        },
        embedded_options: EmbeddedOptionSpec {
            call_schedule: vec![
                OptionEvent {
                    exercise_date: NaiveDate::from_ymd_opt(2029, 4, 1).expect("valid date"),
                    strike_price_pct: Decimal::from(100),
                },
                OptionEvent {
                    exercise_date: NaiveDate::from_ymd_opt(2031, 4, 1).expect("valid date"),
                    strike_price_pct: Decimal::from(100),
                },
            ],
            put_schedule: Vec::new(),
        },
        price_rounding_scale: 6,
    }
}
