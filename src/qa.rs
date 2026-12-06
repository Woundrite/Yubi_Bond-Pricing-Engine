use chrono::NaiveDate;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::bond::{AmortizationSpec, BondTermSheet, CouponSpec, EmbeddedOptionSpec};
use crate::bookbuilding::{BookBuildingRequest, BookBuildingResult, BookBuildingService};
use crate::calendar::BusinessDayConvention;
use crate::curve::{
    BootstrapInstrument, CurveSource, CurveSpec, InterpolationMethod, MarketSnapshot,
    MarketSnapshotSpec,
};
use crate::daycount::{DayCountConvention, Frequency};
use crate::elasticity::DemandModelConfig;
use crate::error::EngineError;
use crate::pricing::{BondValuation, PricingEngine, PricingInput, PricingRequest};
use crate::schedule::{ScheduleConfig, StubRule};

/// Result for one automated invariant check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvariantCheckResult {
    pub name: String,
    pub passed: bool,
    pub max_observed_error: f64,
    pub threshold: f64,
    pub details: String,
}

/// Aggregated report returned by the QA invariant runner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QaReport {
    pub all_passed: bool,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub checks: Vec<InvariantCheckResult>,
}

/// Runs all core mathematical, financial, elasticity, and determinism invariants.
pub fn run_qa_suite(
    market: &MarketSnapshot,
    portfolio: &[PricingRequest],
    valuations: &[BondValuation],
    book_req: &BookBuildingRequest,
    book_res: &BookBuildingResult,
) -> Result<QaReport, EngineError> {
    let pricer = PricingEngine::new();
    let mut checks = Vec::new();

    // 1. Clean + Accrued == Dirty across all portfolio valuations and grid points.
    let mut max_cad_err = 0.0_f64;
    for v in valuations {
        let diff = (v.dirty_price_pct - (v.clean_price_pct + v.accrued_interest_pct))
            .abs()
            .to_f64()
            .unwrap_or(1.0);
        max_cad_err = max_cad_err.max(diff);
    }
    for pt in &book_res.grid_points {
        let diff = (pt.dirty_price_pct - (pt.clean_price_pct + pt.accrued_interest_pct))
            .abs()
            .to_f64()
            .unwrap_or(1.0);
        max_cad_err = max_cad_err.max(diff);
    }
    checks.push(InvariantCheckResult {
        name: "clean_plus_accrued_equals_dirty".to_string(),
        passed: max_cad_err <= 1e-6,
        max_observed_error: max_cad_err,
        threshold: 1e-6,
        details: format!(
            "Checked {} portfolio valuations + {} book grid points",
            valuations.len(),
            book_res.grid_points.len()
        ),
    });

    // 2. Price <-> Yield round-trip parity.
    let mut max_rt_err = 0.0_f64;
    for (req, val) in portfolio.iter().zip(valuations.iter()) {
        let repriced = pricer.price(
            &PricingRequest {
                bond: req.bond.clone(),
                quote: PricingInput::YieldToMaturity(val.ytm),
                settlement_date: Some(val.settlement_date),
            },
            market,
        )?;
        let p_err = (repriced.dirty_price_pct - val.dirty_price_pct)
            .abs()
            .to_f64()
            .unwrap_or(1.0);
        let y_err = (repriced.ytm - val.ytm).abs();
        max_rt_err = max_rt_err.max(p_err).max(y_err);
    }
    checks.push(InvariantCheckResult {
        name: "price_yield_roundtrip_parity".to_string(),
        passed: max_rt_err <= 2e-5,
        max_observed_error: max_rt_err,
        threshold: 2e-5,
        details: format!(
            "Verified round-trip re-pricing across {} bonds",
            portfolio.len()
        ),
    });

    // 3. Par bond identity on coupon date: coupon == ytm => clean == 100.000000 and accrued == 0.
    let par_err = verify_par_bond_identity(&pricer)?;
    checks.push(InvariantCheckResult {
        name: "par_bond_coupon_date_identity".to_string(),
        passed: par_err <= 1e-6,
        max_observed_error: par_err,
        threshold: 1e-6,
        details: "7.50% semi-annual bullet settling on coupon date priced at 7.50% YTM".to_string(),
    });

    // 4. Curve bootstrap exact par repricing.
    let boot_err = verify_curve_bootstrap_repricing()?;
    checks.push(InvariantCheckResult {
        name: "curve_bootstrap_par_repricing".to_string(),
        passed: boot_err <= 1e-10,
        max_observed_error: boot_err,
        threshold: 1e-10,
        details: "8-tenor Deposit + ParBond bootstrap exact par repricing".to_string(),
    });

    // 5. Price-yield strict monotonicity along book-building ladder.
    let mut mono_py_violations = 0_usize;
    for w in book_res.grid_points.windows(2) {
        if w[1].clean_price_pct > w[0].clean_price_pct && w[1].ytm >= w[0].ytm {
            mono_py_violations += 1;
        }
    }
    checks.push(InvariantCheckResult {
        name: "price_yield_strict_monotonicity".to_string(),
        passed: mono_py_violations == 0,
        max_observed_error: mono_py_violations as f64,
        threshold: 0.0,
        details: format!(
            "Checked {} adjacent grid steps for dP > 0 => dy < 0",
            book_res.grid_points.len().saturating_sub(1)
        ),
    });

    // 6. Law of Demand monotonicity and non-positive price elasticity.
    let mut demand_violations = 0_usize;
    let mut max_positive_eps = 0.0_f64;
    for pt in &book_res.grid_points {
        if pt.expected_demand_notional < Decimal::ZERO {
            demand_violations += 1;
        }
        if pt.price_elasticity > 1e-12 {
            demand_violations += 1;
            max_positive_eps = max_positive_eps.max(pt.price_elasticity);
        }
    }
    for w in book_res.grid_points.windows(2) {
        if w[1].clean_price_pct > w[0].clean_price_pct
            && w[1].expected_demand_notional > w[0].expected_demand_notional
        {
            demand_violations += 1;
        }
    }
    checks.push(InvariantCheckResult {
        name: "law_of_demand_monotonicity".to_string(),
        passed: demand_violations == 0,
        max_observed_error: (demand_violations as f64).max(max_positive_eps),
        threshold: 0.0,
        details: "Verified Q(P) >= 0, Q non-increasing in price, and eps_P <= 0 across grid"
            .to_string(),
    });

    // 7. Analytical vs finite-difference elasticity parity across interior grid points.
    let elas_err = verify_analytical_vs_fd_elasticity(book_req, book_res, market, &pricer)?;
    checks.push(InvariantCheckResult {
        name: "analytical_vs_fd_elasticity_parity".to_string(),
        passed: elas_err <= 1e-2,
        max_observed_error: elas_err,
        threshold: 1e-2,
        details: "Compared analytical eps_P with central finite difference on repriced bond"
            .to_string(),
    });

    // 8. Clearing recommendation obeys minimum coverage & max yield bounds.
    let min_cov = book_req.objective.min_coverage_ratio();
    let cov_ok = book_res.optimal_clearing.coverage_ratio + 1e-9 >= min_cov;
    let max_y_ok = book_req
        .objective
        .max_yield()
        .is_none_or(|my| book_res.optimal_clearing.clearing_ytm <= my + 1e-12);
    checks.push(InvariantCheckResult {
        name: "clearing_feasibility_enforcement".to_string(),
        passed: cov_ok && max_y_ok,
        max_observed_error: if cov_ok && max_y_ok {
            0.0
        } else {
            (min_cov - book_res.optimal_clearing.coverage_ratio).max(0.0)
        },
        threshold: 0.0,
        details: format!(
            "Clearing coverage={:.3}x (min={:.3}x), YTM={:.4}%",
            book_res.optimal_clearing.coverage_ratio,
            min_cov,
            book_res.optimal_clearing.clearing_ytm * 100.0
        ),
    });

    // 9. Bit-for-bit sequential vs parallel determinism.
    let seq_vals = pricer.price_batch_sequential(portfolio, market)?;
    let par_vals = pricer.price_batch(portfolio, market)?;
    let seq_json =
        serde_json::to_string(&seq_vals).map_err(|e| EngineError::IoOrFormat(e.to_string()))?;
    let par_json =
        serde_json::to_string(&par_vals).map_err(|e| EngineError::IoOrFormat(e.to_string()))?;
    let book_service = BookBuildingService::new();
    let book_res_2 = book_service.optimize(book_req, market)?;
    let b1 = serde_json::to_string(book_res).map_err(|e| EngineError::IoOrFormat(e.to_string()))?;
    let b2 =
        serde_json::to_string(&book_res_2).map_err(|e| EngineError::IoOrFormat(e.to_string()))?;
    let det_ok = seq_json == par_json && b1 == b2;
    checks.push(InvariantCheckResult {
        name: "parallel_bit_exact_determinism".to_string(),
        passed: det_ok,
        max_observed_error: if det_ok { 0.0 } else { 1.0 },
        threshold: 0.0,
        details: "Sequential == Rayon parallel batch JSON & repeated book-build JSON".to_string(),
    });

    let passed_checks = checks.iter().filter(|c| c.passed).count();
    let total_checks = checks.len();
    Ok(QaReport {
        all_passed: passed_checks == total_checks,
        total_checks,
        passed_checks,
        checks,
    })
}

fn verify_par_bond_identity(pricer: &PricingEngine) -> Result<f64, EngineError> {
    let market_spec = MarketSnapshotSpec {
        valuation_date: NaiveDate::from_ymd_opt(2026, 1, 15).expect("valid date"),
        calendars: Vec::new(),
        curves: Vec::new(),
    };
    let market = MarketSnapshot::from_spec(&market_spec)?;
    let bond = BondTermSheet {
        id: "QA_PAR_CHECK".to_string(),
        currency: "INR".to_string(),
        face_value: Decimal::from(100),
        issue_date: NaiveDate::from_ymd_opt(2025, 1, 15).expect("valid date"),
        dated_date: NaiveDate::from_ymd_opt(2025, 1, 15).expect("valid date"),
        maturity_date: NaiveDate::from_ymd_opt(2030, 1, 15).expect("valid date"),
        schedule: ScheduleConfig {
            frequency: Frequency::SemiAnnual,
            stub_rule: StubRule::ShortFront,
            accrual_convention: BusinessDayConvention::Unadjusted,
            payment_convention: BusinessDayConvention::Unadjusted,
            calendar_id: "NONE".to_string(),
            end_of_month: false,
            first_coupon_date: None,
            penultimate_coupon_date: None,
        },
        day_count: DayCountConvention::ActActIcma,
        settlement_days: 0,
        ex_dividend_days: 0,
        benchmark_curve_id: None,
        coupon_spec: CouponSpec::Fixed {
            annual_rate: Decimal::new(75, 3),
        },
        amortization: AmortizationSpec::Bullet,
        embedded_options: EmbeddedOptionSpec::default(),
        price_rounding_scale: 6,
    };
    let val = pricer.price(
        &PricingRequest {
            bond,
            quote: PricingInput::YieldToMaturity(0.075),
            settlement_date: Some(NaiveDate::from_ymd_opt(2026, 1, 15).expect("valid date")),
        },
        &market,
    )?;
    let clean_err = (val.clean_price_pct - Decimal::from(100))
        .abs()
        .to_f64()
        .unwrap_or(1.0);
    let acc_err = val.accrued_interest_pct.abs().to_f64().unwrap_or(1.0);
    Ok(clean_err.max(acc_err))
}

fn verify_curve_bootstrap_repricing() -> Result<f64, EngineError> {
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
            par_coupon_rate: 0.0670,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 2.0,
            par_coupon_rate: 0.0685,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 3.0,
            par_coupon_rate: 0.0700,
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
    let spec = CurveSpec {
        curve_id: "QA_BOOT".to_string(),
        day_count: DayCountConvention::Act365Fixed,
        interpolation: InterpolationMethod::LogLinearDiscount,
        source: CurveSource::BootstrapFromQuotes {
            instruments: instruments.clone(),
        },
    };
    let curve = crate::curve::YieldCurve::from_spec(&spec)?;
    let mut max_err = 0.0_f64;
    for inst in &instruments {
        if let BootstrapInstrument::ParBond {
            tenor_years,
            par_coupon_rate,
            frequency,
        } = inst
        {
            let f = frequency.periods_per_year() as f64;
            let dt = 1.0 / f;
            let cpn = 100.0 * par_coupon_rate / f;
            let mut pv = 100.0 * curve.discount_factor(*tenor_years)?;
            let mut t = *tenor_years;
            while t > 1e-9 {
                pv += cpn * curve.discount_factor(t)?;
                t -= dt;
            }
            max_err = max_err.max((pv - 100.0).abs());
        }
    }
    Ok(max_err)
}

fn verify_analytical_vs_fd_elasticity(
    book_req: &BookBuildingRequest,
    book_res: &BookBuildingResult,
    market: &MarketSnapshot,
    pricer: &PricingEngine,
) -> Result<f64, EngineError> {
    let model = match &book_res.calibration_report {
        Some(rep) => rep.fitted_model.build_model()?,
        None => match &book_req.demand_source {
            crate::bookbuilding::DemandSourceSpec::ExplicitModel { model } => {
                model.build_model()?
            }
            _ => return Ok(0.0),
        },
    };

    // Skip finite difference comparison only when empirical smoothing is zero (step function).
    if let DemandModelConfig::EmpiricalOrderBook {
        smoothing_bandwidth_bps,
        ..
    } = match &book_req.demand_source {
        crate::bookbuilding::DemandSourceSpec::ExplicitModel { model } => model,
        _ => return check_fd_points(book_req, book_res, market, pricer, model.as_ref()),
    } {
        if *smoothing_bandwidth_bps <= 0.0 {
            return Ok(0.0);
        }
    }

    check_fd_points(book_req, book_res, market, pricer, model.as_ref())
}

fn check_fd_points(
    book_req: &BookBuildingRequest,
    book_res: &BookBuildingResult,
    market: &MarketSnapshot,
    pricer: &PricingEngine,
    model: &dyn crate::elasticity::DemandModel,
) -> Result<f64, EngineError> {
    let n = book_res.grid_points.len();
    if n < 3 {
        return Ok(0.0);
    }
    let test_indices = [n / 4, n / 2, (3 * n) / 4];
    let mut max_rel_err = 0.0_f64;

    for &idx in &test_indices {
        let pt = &book_res.grid_points[idx];
        let q_center = pt.expected_demand_notional.to_f64().unwrap_or(0.0);
        if q_center <= 1e-3 || pt.price_elasticity.abs() < 1e-6 {
            continue;
        }
        let dy = 0.25 * 1e-4; // 0.25 bps central step
        let v_up = pricer.price(
            &PricingRequest {
                bond: book_req.bond.clone(),
                quote: PricingInput::YieldToMaturity(pt.ytm + dy),
                settlement_date: Some(book_res.settlement_date),
            },
            market,
        )?;
        let v_dn = pricer.price(
            &PricingRequest {
                bond: book_req.bond.clone(),
                quote: PricingInput::YieldToMaturity(pt.ytm - dy),
                settlement_date: Some(book_res.settlement_date),
            },
            market,
        )?;

        let d_up = model
            .evaluate(&crate::elasticity::DemandEvaluationContext::from_valuation(
                &v_up,
            ))?
            .expected_demand_notional
            .to_f64()
            .unwrap_or(0.0);
        let d_dn = model
            .evaluate(&crate::elasticity::DemandEvaluationContext::from_valuation(
                &v_dn,
            ))?
            .expected_demand_notional
            .to_f64()
            .unwrap_or(0.0);

        let p_up = v_up.clean_price_pct.to_f64().unwrap_or(100.0);
        let p_dn = v_dn.clean_price_pct.to_f64().unwrap_or(100.0);
        let p_c = pt.clean_price_pct.to_f64().unwrap_or(100.0);

        if (p_up - p_dn).abs() > 1e-9 {
            let fd_eps = ((d_up - d_dn) / (p_up - p_dn)) * (p_c / q_center);
            let rel_err = (fd_eps - pt.price_elasticity).abs() / pt.price_elasticity.abs();
            max_rel_err = max_rel_err.max(rel_err);
        }
    }
    Ok(max_rel_err)
}
