use chrono::NaiveDate;
use rayon::prelude::*;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::bond::{
    AmortizationSpec, BondTermSheet, CouponSpec, EmbeddedOptionSpec, OptionEvent, ResolvedCashFlow,
    ResolvedSchedule,
};
use crate::curve::MarketSnapshot;
use crate::daycount::{year_fraction, DayCountContext, DayCountConvention, Frequency};
use crate::error::EngineError;
use crate::schedule::ScheduleConfig;

/// Quote/pricing mode supplied to `PricingEngine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "input_type", content = "value", rename_all = "snake_case")]
pub enum PricingInput {
    CleanPricePct(Decimal),
    DirtyPricePct(Decimal),
    YieldToMaturity(f64),
    CurvePlusZSpreadBps(f64),
    CurvePlusBenchmarkSpreadBps(f64),
}

/// Request DTO for pricing a bond (reusable by CLI, batch runner, and future HTTP/gRPC endpoints).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PricingRequest {
    pub bond: BondTermSheet,
    pub quote: PricingInput,
    #[serde(default)]
    pub settlement_date: Option<NaiveDate>,
}

/// Complete deterministic bond valuation and risk sensitivity output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondValuation {
    pub bond_id: String,
    pub currency: String,
    pub face_value: Decimal,
    pub settlement_date: NaiveDate,
    pub clean_price_pct: Decimal,
    pub dirty_price_pct: Decimal,
    pub accrued_interest_pct: Decimal,
    pub clean_price_per_unit: Decimal,
    pub dirty_price_per_unit: Decimal,
    pub accrued_interest_per_unit: Decimal,
    pub ytm: f64,
    pub ytc: Option<f64>,
    pub ytp: Option<f64>,
    pub ytw: f64,
    pub z_spread_bps: Option<f64>,
    pub benchmark_spread_bps: Option<f64>,
    pub fair_value_clean_price_pct: Option<Decimal>,
    pub fair_value_ytm: Option<f64>,
    pub macaulay_duration: f64,
    pub modified_duration: f64,
    pub effective_duration: Option<f64>,
    pub convexity: f64,
    pub effective_convexity: Option<f64>,
    pub dv01_per_100: f64,
    pub cash_flows: Vec<DiscountedCashFlow>,
}

/// Individual future cash flow enriched with discount factor and present value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscountedCashFlow {
    pub period_index: usize,
    pub payment_date: NaiveDate,
    pub coupon_pct: Decimal,
    pub principal_pct: Decimal,
    pub total_pct: Decimal,
    pub period_exponent: f64,
    pub time_years: f64,
    pub discount_factor: f64,
    pub present_value_pct: f64,
}

/// A bond resolved once and reused across related quotes without global mutable cache state.
#[derive(Debug)]
pub(crate) struct PreparedBond<'a> {
    bond: &'a BondTermSheet,
    settlement_date: NaiveDate,
    flows: FlowSeries,
    curve_discount_factors: Option<Vec<f64>>,
    curve_discount_factors_up_10bp: Option<Vec<f64>>,
    curve_discount_factors_down_10bp: Option<Vec<f64>>,
    call_option_flows: Vec<PreparedOptionFlows>,
    put_option_flows: Vec<PreparedOptionFlows>,
    accrued_pct: Decimal,
    pub(crate) fair_value_clean_price_pct: Option<Decimal>,
    precise_fair_value_clean_price_pct: Option<f64>,
    pub(crate) fair_value_ytm: Option<f64>,
    fair_dirty_f64: Option<f64>,
    fair_dpdz_at_zero: Option<f64>,
}

#[derive(Debug)]
struct PreparedOptionFlows {
    exercise_date: NaiveDate,
    flows: FlowSeries,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BondCohortKey<'a> {
    settlement_date: NaiveDate,
    currency: &'a str,
    face_value: &'a Decimal,
    issue_date: NaiveDate,
    dated_date: NaiveDate,
    maturity_date: NaiveDate,
    schedule: &'a ScheduleConfig,
    day_count: DayCountConvention,
    settlement_days: i32,
    ex_dividend_days: u32,
    benchmark_curve_id: &'a Option<String>,
    coupon_spec: &'a CouponSpec,
    amortization: &'a AmortizationSpec,
    embedded_options: &'a EmbeddedOptionSpec,
    price_rounding_scale: u32,
}

impl<'a> BondCohortKey<'a> {
    fn new(bond: &'a BondTermSheet, settlement_date: NaiveDate) -> Self {
        Self {
            settlement_date,
            currency: &bond.currency,
            face_value: &bond.face_value,
            issue_date: bond.issue_date,
            dated_date: bond.dated_date,
            maturity_date: bond.maturity_date,
            schedule: &bond.schedule,
            day_count: bond.day_count,
            settlement_days: bond.settlement_days,
            ex_dividend_days: bond.ex_dividend_days,
            benchmark_curve_id: &bond.benchmark_curve_id,
            coupon_spec: &bond.coupon_spec,
            amortization: &bond.amortization,
            embedded_options: &bond.embedded_options,
            price_rounding_scale: bond.price_rounding_scale,
        }
    }
}

/// Compact result for batch pricing when callers do not need risk measures or cash-flow detail.
#[derive(Debug, Clone, PartialEq)]
pub struct PriceOnlyResult {
    pub clean_price_pct: Decimal,
    pub dirty_price_pct: Decimal,
    pub accrued_interest_pct: Decimal,
}

/// Rounded public output alongside the continuous values needed by internal analytics.
#[derive(Debug, Clone)]
pub(crate) struct PreciseValuation {
    pub(crate) valuation: BondValuation,
    pub(crate) clean_price_pct: f64,
    pub(crate) dirty_price_pct: f64,
    pub(crate) fair_value_clean_price_pct: Option<f64>,
}

/// Stateless, thread-safe, deterministic fixed-income pricing engine.
#[derive(Debug, Clone, Default)]
pub struct PricingEngine {
    pub yield_tolerance: f64,
    pub max_solver_iterations: usize,
}

impl PricingEngine {
    pub fn new() -> Self {
        Self {
            yield_tolerance: 1e-12,
            max_solver_iterations: 100,
        }
    }

    /// Evaluates a single bond against `market`.
    pub fn price(
        &self,
        request: &PricingRequest,
        market: &MarketSnapshot,
    ) -> Result<BondValuation, EngineError> {
        Ok(self.price_precise(request, market)?.valuation)
    }

    /// Prices a quote without solving unused yields, calculating risk, or allocating cash-flow output.
    pub fn price_only(
        &self,
        request: &PricingRequest,
        market: &MarketSnapshot,
    ) -> Result<PriceOnlyResult, EngineError> {
        let prepared = self.prepare_bond_for_price_only(
            &request.bond,
            request.settlement_date,
            &request.quote,
            market,
        )?;
        self.price_only_prepared(&prepared, &request.quote)
    }

    /// Prices one bond against many quotes while resolving its schedule and curve factors once.
    pub fn price_quotes_for_bond(
        &self,
        bond: &BondTermSheet,
        settlement_date: Option<NaiveDate>,
        quotes: &[PricingInput],
        market: &MarketSnapshot,
    ) -> Result<Vec<BondValuation>, EngineError> {
        if quotes.is_empty() {
            return Ok(Vec::new());
        }
        let prepared = self.prepare_bond(bond, settlement_date, market)?;
        self.price_prepared_batch(&prepared, quotes, market)
            .map(|values| values.into_iter().map(|value| value.valuation).collect())
    }

    /// Compact parallel batch path for many quotes on one bond. Preparation is shared.
    pub fn price_only_quotes_for_bond(
        &self,
        bond: &BondTermSheet,
        settlement_date: Option<NaiveDate>,
        quotes: &[PricingInput],
        market: &MarketSnapshot,
    ) -> Result<Vec<PriceOnlyResult>, EngineError> {
        if quotes.is_empty() {
            return Ok(Vec::new());
        }
        let compute_fair_value = quotes
            .iter()
            .any(|quote| matches!(quote, PricingInput::CurvePlusBenchmarkSpreadBps(_)));
        let compute_curve_factors = quotes.iter().any(|quote| {
            matches!(
                quote,
                PricingInput::CurvePlusZSpreadBps(_) | PricingInput::CurvePlusBenchmarkSpreadBps(_)
            )
        });
        let prepared = self.prepare_bond_internal(
            bond,
            settlement_date,
            market,
            compute_fair_value,
            false,
            compute_curve_factors,
        )?;
        quotes
            .par_iter()
            .with_min_len(512)
            .map(|quote| self.price_only_prepared(&prepared, quote))
            .collect()
    }

    /// Single-thread compact cohort path; resolves the bond only once.
    pub fn price_only_quotes_for_bond_sequential(
        &self,
        bond: &BondTermSheet,
        settlement_date: Option<NaiveDate>,
        quotes: &[PricingInput],
        market: &MarketSnapshot,
    ) -> Result<Vec<PriceOnlyResult>, EngineError> {
        if quotes.is_empty() {
            return Ok(Vec::new());
        }
        let compute_fair_value = quotes
            .iter()
            .any(|quote| matches!(quote, PricingInput::CurvePlusBenchmarkSpreadBps(_)));
        let compute_curve_factors = quotes.iter().any(|quote| {
            matches!(
                quote,
                PricingInput::CurvePlusZSpreadBps(_) | PricingInput::CurvePlusBenchmarkSpreadBps(_)
            )
        });
        let prepared = self.prepare_bond_internal(
            bond,
            settlement_date,
            market,
            compute_fair_value,
            false,
            compute_curve_factors,
        )?;
        quotes
            .iter()
            .map(|quote| self.price_only_prepared(&prepared, quote))
            .collect()
    }

    /// Parallel batch pricing for independent requests; result order matches request order.
    pub fn price_only_batch(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
    ) -> Result<Vec<PriceOnlyResult>, EngineError> {
        requests
            .par_iter()
            .with_min_len(batch_min_len(requests.len()))
            .map(|request| self.price_only(request, market))
            .collect()
    }

    /// Single-thread counterpart to `price_only_batch`.
    pub fn price_only_batch_sequential(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
    ) -> Result<Vec<PriceOnlyResult>, EngineError> {
        requests
            .iter()
            .map(|request| self.price_only(request, market))
            .collect()
    }

    /// Parallel compact batch path for a bond whose preparation has already been reused.
    pub(crate) fn price_only_prepared_batch(
        &self,
        prepared: &PreparedBond<'_>,
        quotes: &[PricingInput],
    ) -> Result<Vec<PriceOnlyResult>, EngineError> {
        quotes
            .par_iter()
            .with_min_len(512)
            .map(|quote| self.price_only_prepared(prepared, quote))
            .collect()
    }

    /// Single-thread compact batch path for a bond whose preparation has already been reused.
    pub(crate) fn price_only_prepared_batch_sequential(
        &self,
        prepared: &PreparedBond<'_>,
        quotes: &[PricingInput],
    ) -> Result<Vec<PriceOnlyResult>, EngineError> {
        quotes
            .iter()
            .map(|quote| self.price_only_prepared(prepared, quote))
            .collect()
    }

    pub(crate) fn price_precise(
        &self,
        request: &PricingRequest,
        market: &MarketSnapshot,
    ) -> Result<PreciseValuation, EngineError> {
        let prepared = self.prepare_bond(&request.bond, request.settlement_date, market)?;
        self.price_prepared(&prepared, &request.quote, market)
    }

    /// Resolves schedule-dependent state once for repeated full valuations.
    pub(crate) fn prepare_bond<'a>(
        &self,
        bond: &'a BondTermSheet,
        settlement_date: Option<NaiveDate>,
        market: &MarketSnapshot,
    ) -> Result<PreparedBond<'a>, EngineError> {
        self.prepare_bond_internal(bond, settlement_date, market, true, true, true)
    }

    /// Resolves a bond for price-only quotes, skipping unused fair-value and risk preparation.
    pub(crate) fn prepare_bond_for_price_only<'a>(
        &self,
        bond: &'a BondTermSheet,
        settlement_date: Option<NaiveDate>,
        quote: &PricingInput,
        market: &MarketSnapshot,
    ) -> Result<PreparedBond<'a>, EngineError> {
        let needs_fair_yield = matches!(quote, PricingInput::CurvePlusBenchmarkSpreadBps(_));
        let needs_curve_factors = matches!(
            quote,
            PricingInput::CurvePlusZSpreadBps(_) | PricingInput::CurvePlusBenchmarkSpreadBps(_)
        );
        self.prepare_bond_internal(
            bond,
            settlement_date,
            market,
            needs_fair_yield,
            false,
            needs_curve_factors,
        )
    }

    fn prepare_bond_internal<'a>(
        &self,
        bond: &'a BondTermSheet,
        settlement_date: Option<NaiveDate>,
        market: &MarketSnapshot,
        compute_fair_value: bool,
        compute_risk_curves: bool,
        compute_curve_factors: bool,
    ) -> Result<PreparedBond<'a>, EngineError> {
        let settlement_date = match settlement_date {
            Some(d) => d,
            None => bond.default_settlement_date(market)?,
        };
        if settlement_date >= bond.maturity_date {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond.id.clone(),
                reason: format!(
                    "settlement_date ({settlement_date}) must precede maturity_date ({})",
                    bond.maturity_date
                ),
            });
        }

        let resolved = bond.resolve_schedule(market, settlement_date)?;
        let future_flows = build_future_flow_points(bond, &resolved, market)?;
        if future_flows.is_empty() {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond.id.clone(),
                reason: "no future cash flows remain after settlement_date".to_string(),
            });
        }

        let accrued_dec = resolved.accrued_interest_pct;
        let accrued_f64 = accrued_dec.to_f64().unwrap_or(0.0);
        let scale = bond.price_rounding_scale;
        let compound_freq = effective_compounding_freq(bond.schedule.frequency);

        let curve_opt = if compute_fair_value || compute_risk_curves || compute_curve_factors {
            match &bond.benchmark_curve_id {
                Some(cid) => Some(market.curve(cid)?),
                None => None,
            }
        } else {
            None
        };

        let curve_discount_factors = if compute_curve_factors {
            curve_opt
                .map(|curve| {
                    future_flows
                        .curve_times
                        .iter()
                        .map(|&t| curve.discount_factor_cached(t))
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?
        } else {
            None
        };
        let (curve_discount_factors_up_10bp, curve_discount_factors_down_10bp) =
            if compute_risk_curves {
                if let Some(curve) = curve_opt {
                    let up = curve.shifted_bps(10.0);
                    let down = curve.shifted_bps(-10.0);
                    (
                        Some(
                            future_flows
                                .curve_times
                                .iter()
                                .map(|&t| up.discount_factor_cached(t))
                                .collect::<Result<Vec<_>, _>>()?,
                        ),
                        Some(
                            future_flows
                                .curve_times
                                .iter()
                                .map(|&t| down.discount_factor_cached(t))
                                .collect::<Result<Vec<_>, _>>()?,
                        ),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        let call_option_flows = if compute_risk_curves {
            prepare_option_flows(
                bond,
                &resolved,
                market,
                &future_flows,
                &bond.embedded_options.call_schedule,
            )?
        } else {
            Vec::new()
        };
        let put_option_flows = if compute_risk_curves {
            prepare_option_flows(
                bond,
                &resolved,
                market,
                &future_flows,
                &bond.embedded_options.put_schedule,
            )?
        } else {
            Vec::new()
        };

        // Compute fair-value curve valuation (z-spread = 0) once for all cached quotes.
        let (
            fair_ytm_opt,
            fair_clean_opt,
            precise_fair_clean_opt,
            fair_dirty_f64,
            fair_dpdz_at_zero,
        ) = if compute_fair_value {
            if let (Some(curve), Some(discount_factors)) = (curve_opt, &curve_discount_factors) {
                let (fair_dirty, fair_dpdz) =
                    price_and_dz_from_curve(&future_flows, discount_factors, 0.0);
                let last_time = *future_flows.curve_times.last().unwrap_or(&1.0);
                let continuous_rate = curve.zero_rate(last_time)?;
                let guess = compound_freq * (libm::exp(continuous_rate / compound_freq) - 1.0);
                let fair_ytm = self.solve_yield_with_guess(
                    &future_flows,
                    compound_freq,
                    fair_dirty,
                    guess,
                    &bond.id,
                    None,
                )?;
                let fair_dirty_dec = decimal_from_f64_rounded(fair_dirty, scale, &bond.id)?;
                let fair_clean_dec = (fair_dirty_dec - accrued_dec).round_dp(scale);
                (
                    Some(fair_ytm),
                    Some(fair_clean_dec),
                    Some(fair_dirty - accrued_f64),
                    Some(fair_dirty),
                    Some(fair_dpdz),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        Ok(PreparedBond {
            bond,
            settlement_date,
            flows: future_flows,
            curve_discount_factors,
            curve_discount_factors_up_10bp,
            curve_discount_factors_down_10bp,
            call_option_flows,
            put_option_flows,
            accrued_pct: accrued_dec,
            fair_value_clean_price_pct: fair_clean_opt,
            precise_fair_value_clean_price_pct: precise_fair_clean_opt,
            fair_value_ytm: fair_ytm_opt,
            fair_dirty_f64,
            fair_dpdz_at_zero,
        })
    }

    fn price_only_prepared(
        &self,
        prepared: &PreparedBond<'_>,
        quote: &PricingInput,
    ) -> Result<PriceOnlyResult, EngineError> {
        let bond = prepared.bond;
        let scale = bond.price_rounding_scale;
        let accrued = prepared.accrued_pct;
        let freq = effective_compounding_freq(bond.schedule.frequency);
        let curve_dfs = prepared.curve_discount_factors.as_deref();

        let (clean, dirty) = match quote {
            PricingInput::CleanPricePct(clean) => {
                let dirty = (*clean + accrued).round_dp(scale);
                (clean.round_dp(scale), dirty)
            }
            PricingInput::DirtyPricePct(dirty) => {
                let clean = (*dirty - accrued).round_dp(scale);
                (clean, dirty.round_dp(scale))
            }
            PricingInput::YieldToMaturity(yield_val) => {
                let dirty_f = yield_price_only(&prepared.flows, freq, *yield_val)?;
                let dirty = decimal_from_f64_rounded(dirty_f, scale, &bond.id)?;
                ((dirty - accrued).round_dp(scale), dirty)
            }
            PricingInput::CurvePlusZSpreadBps(z_bps) => {
                let dfs = curve_dfs.ok_or_else(|| {
                    EngineError::MissingCurve(
                        "bond.benchmark_curve_id required for CurvePlusZSpreadBps".to_string(),
                    )
                })?;
                let dirty_f = price_from_curve_with_z(&prepared.flows, dfs, *z_bps);
                let dirty = decimal_from_f64_rounded(dirty_f, scale, &bond.id)?;
                ((dirty - accrued).round_dp(scale), dirty)
            }
            PricingInput::CurvePlusBenchmarkSpreadBps(spread_bps) => {
                let fair_yield = prepared.fair_value_ytm.ok_or_else(|| {
                    EngineError::MissingCurve(
                        "bond.benchmark_curve_id required for CurvePlusBenchmarkSpreadBps"
                            .to_string(),
                    )
                })?;
                let yield_val = fair_yield + spread_bps * 1e-4;
                let dirty_f = yield_price_only(&prepared.flows, freq, yield_val)?;
                let dirty = decimal_from_f64_rounded(dirty_f, scale, &bond.id)?;
                ((dirty - accrued).round_dp(scale), dirty)
            }
        };

        let accrued_out = accrued.round_dp(scale);
        let dirty_out = match quote {
            PricingInput::DirtyPricePct(_) => dirty,
            _ => (clean + accrued_out).round_dp(scale),
        };
        Ok(PriceOnlyResult {
            clean_price_pct: clean,
            dirty_price_pct: dirty_out,
            accrued_interest_pct: accrued_out,
        })
    }

    pub(crate) fn price_prepared(
        &self,
        prepared: &PreparedBond<'_>,
        quote: &PricingInput,
        market: &MarketSnapshot,
    ) -> Result<PreciseValuation, EngineError> {
        self.price_prepared_for_id(prepared, quote, market, &prepared.bond.id)
    }

    fn price_prepared_for_id(
        &self,
        prepared: &PreparedBond<'_>,
        quote: &PricingInput,
        _market: &MarketSnapshot,
        request_bond_id: &str,
    ) -> Result<PreciseValuation, EngineError> {
        let bond = prepared.bond;
        let settlement_date = prepared.settlement_date;
        let future_flows = &prepared.flows;
        let accrued_dec = prepared.accrued_pct;
        let accrued_f64 = accrued_dec.to_f64().unwrap_or(0.0);
        let scale = bond.price_rounding_scale;
        let compound_freq = effective_compounding_freq(bond.schedule.frequency);
        let curve_discount_factors = prepared.curve_discount_factors.as_deref();
        let fair_ytm_opt = prepared.fair_value_ytm;
        let fair_clean_opt = prepared.fair_value_clean_price_pct;
        let mut quoted_yield_eval = None;

        // Resolve `(dirty_price_f64, clean_price_dec, dirty_price_dec, ytm, z_spread_bps)`.
        let (dirty_f64, clean_dec, dirty_dec, ytm, z_spread_bps) = match quote {
            PricingInput::CleanPricePct(clean_in) => {
                let dirty_d = (*clean_in + accrued_dec).round_dp(scale);
                let dirty_f = dirty_d.to_f64().unwrap_or(0.0);
                let y = self.solve_yield_with_guess(
                    future_flows,
                    compound_freq,
                    dirty_f,
                    fair_ytm_opt.unwrap_or(0.06),
                    request_bond_id,
                    None,
                )?;
                let z = match curve_discount_factors {
                    Some(dfs) => Some(self.solve_prepared_z_spread(
                        prepared,
                        future_flows,
                        dfs,
                        dirty_f,
                        request_bond_id,
                    )?),
                    None => None,
                };
                (dirty_f, clean_in.round_dp(scale), dirty_d, y, z)
            }
            PricingInput::DirtyPricePct(dirty_in) => {
                let clean_d = (*dirty_in - accrued_dec).round_dp(scale);
                let dirty_f = dirty_in.to_f64().unwrap_or(0.0);
                let y = self.solve_yield_with_guess(
                    future_flows,
                    compound_freq,
                    dirty_f,
                    fair_ytm_opt.unwrap_or(0.06),
                    request_bond_id,
                    None,
                )?;
                let z = match curve_discount_factors {
                    Some(dfs) => Some(self.solve_prepared_z_spread(
                        prepared,
                        future_flows,
                        dfs,
                        dirty_f,
                        request_bond_id,
                    )?),
                    None => None,
                };
                (dirty_f, clean_d, dirty_in.round_dp(scale), y, z)
            }
            PricingInput::YieldToMaturity(y) => {
                let eval = yield_price_and_derivatives(future_flows, compound_freq, *y)?;
                let dirty_f = eval.price;
                quoted_yield_eval = Some(eval);
                let dirty_d = decimal_from_f64_rounded(dirty_f, scale, request_bond_id)?;
                let clean_d = (dirty_d - accrued_dec).round_dp(scale);
                let z = match curve_discount_factors {
                    Some(dfs) => Some(self.solve_prepared_z_spread(
                        prepared,
                        future_flows,
                        dfs,
                        dirty_f,
                        request_bond_id,
                    )?),
                    None => None,
                };
                (dirty_f, clean_d, dirty_d, *y, z)
            }
            PricingInput::CurvePlusZSpreadBps(z_bps) => {
                let dfs = curve_discount_factors.ok_or_else(|| {
                    EngineError::MissingCurve(
                        "bond.benchmark_curve_id required for CurvePlusZSpreadBps".to_string(),
                    )
                })?;
                let dirty_f = price_from_curve_with_z(future_flows, dfs, *z_bps);
                let dirty_d = decimal_from_f64_rounded(dirty_f, scale, request_bond_id)?;
                let clean_d = (dirty_d - accrued_dec).round_dp(scale);
                let y = self.solve_yield_with_guess(
                    future_flows,
                    compound_freq,
                    dirty_f,
                    fair_ytm_opt.unwrap_or(0.06) + z_bps * 1e-4,
                    request_bond_id,
                    None,
                )?;
                (dirty_f, clean_d, dirty_d, y, Some(*z_bps))
            }
            PricingInput::CurvePlusBenchmarkSpreadBps(spread_bps) => {
                let fair_y = fair_ytm_opt.ok_or_else(|| {
                    EngineError::MissingCurve(
                        "bond.benchmark_curve_id required for CurvePlusBenchmarkSpreadBps"
                            .to_string(),
                    )
                })?;
                let dfs = curve_discount_factors.expect("fair_ytm_opt implies curve factors");
                let y = fair_y + (*spread_bps * 1e-4);
                let eval = yield_price_and_derivatives(future_flows, compound_freq, y)?;
                let dirty_f = eval.price;
                quoted_yield_eval = Some(eval);
                let dirty_d = decimal_from_f64_rounded(dirty_f, scale, request_bond_id)?;
                let clean_d = (dirty_d - accrued_dec).round_dp(scale);
                let z = self.solve_prepared_z_spread(
                    prepared,
                    future_flows,
                    dfs,
                    dirty_f,
                    request_bond_id,
                )?;
                (dirty_f, clean_d, dirty_d, y, Some(z))
            }
        };

        // Ensure strict dirty == clean + accrued consistency at output scale, adjusting dirty if quoted by yield.
        let clean_out = clean_dec;
        let accrued_out = accrued_dec.round_dp(scale);
        let dirty_out = match quote {
            PricingInput::DirtyPricePct(_) => dirty_dec,
            _ => (clean_out + accrued_out).round_dp(scale),
        };

        // Compute Macaulay duration, Modified duration, Convexity, and DV01 at `ytm`.
        let eval = match quoted_yield_eval {
            Some(eval) => eval,
            None => yield_price_and_derivatives(future_flows, compound_freq, ytm)?,
        };
        let (dp_dy, d2p_dy2) = (eval.dp_dy, eval.d2p_dy2);
        let macaulay_duration = if dirty_f64.abs() > 1e-12 {
            eval.macaulay_numerator / dirty_f64
        } else {
            0.0
        };
        let dcf_list = eval.cash_flows;
        let modified_duration = if dirty_f64.abs() > 1e-12 {
            -dp_dy / dirty_f64
        } else {
            0.0
        };
        let convexity = if dirty_f64.abs() > 1e-12 {
            d2p_dy2 / dirty_f64
        } else {
            0.0
        };
        let dv01_per_100 = -dp_dy * 1e-4;

        // Effective duration & effective convexity via +/- 10 bps parallel curve shift when curve attached.
        let (effective_duration, effective_convexity) =
            if let (Some(up_dfs), Some(down_dfs), Some(z_bps)) = (
                prepared.curve_discount_factors_up_10bp.as_deref(),
                prepared.curve_discount_factors_down_10bp.as_deref(),
                z_spread_bps,
            ) {
                let shift = 10.0;
                let dy = shift * 1e-4;
                let (p_up, p_dn) =
                    price_shifted_curves_with_z(future_flows, up_dfs, down_dfs, z_bps);
                let eff_dur = (p_dn - p_up) / (2.0 * dirty_f64 * dy);
                let eff_conv = (p_dn + p_up - 2.0 * dirty_f64) / (dirty_f64 * dy * dy);
                (Some(eff_dur), Some(eff_conv))
            } else {
                (None, None)
            };

        // Embedded option yields (YTC, YTP, YTW).
        let ytc = self.solve_option_extreme_yield(
            &prepared.call_option_flows,
            dirty_f64,
            compound_freq,
            ytm,
            request_bond_id,
            true,
        )?;
        let ytp = self.solve_option_extreme_yield(
            &prepared.put_option_flows,
            dirty_f64,
            compound_freq,
            ytm,
            request_bond_id,
            false,
        )?;
        let mut ytw = ytm;
        if let Some(c) = ytc {
            ytw = ytw.min(c);
        }
        if let Some(p) = ytp {
            // Put protection raises worst-case investor yield floor only if not simultaneously called lower.
            if ytc.is_none() {
                ytw = ytw.max(p);
            }
        }

        let benchmark_spread_bps = fair_ytm_opt.map(|fy| (ytm - fy) * 10_000.0);

        let ratio = bond.face_value / Decimal::from(100);
        let clean_price_per_unit = (clean_out * ratio).round_dp(scale);
        let dirty_price_per_unit = (dirty_out * ratio).round_dp(scale);
        let accrued_interest_per_unit = (accrued_out * ratio).round_dp(scale);

        let valuation = BondValuation {
            bond_id: request_bond_id.to_string(),
            currency: bond.currency.clone(),
            face_value: bond.face_value,
            settlement_date,
            clean_price_pct: clean_out,
            dirty_price_pct: dirty_out,
            accrued_interest_pct: accrued_out,
            clean_price_per_unit,
            dirty_price_per_unit,
            accrued_interest_per_unit,
            ytm,
            ytc,
            ytp,
            ytw,
            z_spread_bps,
            benchmark_spread_bps,
            fair_value_clean_price_pct: fair_clean_opt,
            fair_value_ytm: fair_ytm_opt,
            macaulay_duration,
            modified_duration,
            effective_duration,
            convexity,
            effective_convexity,
            dv01_per_100,
            cash_flows: dcf_list,
        };
        Ok(PreciseValuation {
            clean_price_pct: dirty_f64 - accrued_f64,
            dirty_price_pct: dirty_f64,
            fair_value_clean_price_pct: prepared.precise_fair_value_clean_price_pct,
            valuation,
        })
    }

    pub(crate) fn price_prepared_batch(
        &self,
        prepared: &PreparedBond<'_>,
        quotes: &[PricingInput],
        market: &MarketSnapshot,
    ) -> Result<Vec<PreciseValuation>, EngineError> {
        quotes
            .par_iter()
            .with_min_len(batch_min_len(quotes.len()))
            .map(|quote| self.price_prepared(prepared, quote, market))
            .collect()
    }

    /// Deterministically prices a slice of requests in parallel, preserving exact input order.
    pub fn price_batch(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
    ) -> Result<Vec<BondValuation>, EngineError> {
        self.price_batch_grouped(requests, market, true)
    }

    /// Sequential counterpart to `price_batch` for determinism verification and 1-thread baseline benchmarks.
    pub fn price_batch_sequential(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
    ) -> Result<Vec<BondValuation>, EngineError> {
        self.price_batch_grouped(requests, market, false)
    }

    fn price_batch_grouped(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
        parallel: bool,
    ) -> Result<Vec<BondValuation>, EngineError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        let mut cohort_lookup: HashMap<BondCohortKey<'_>, usize> = HashMap::new();
        let mut representatives: Vec<(usize, NaiveDate)> = Vec::new();
        let mut cohort_for_request = Vec::with_capacity(requests.len());

        for (index, request) in requests.iter().enumerate() {
            let settlement_date = match request.settlement_date {
                Some(date) => date,
                None => request.bond.default_settlement_date(market)?,
            };
            let key = BondCohortKey::new(&request.bond, settlement_date);
            let cohort_index = match cohort_lookup.get(&key) {
                Some(&existing) => existing,
                None => {
                    let next = representatives.len();
                    cohort_lookup.insert(key, next);
                    representatives.push((index, settlement_date));
                    next
                }
            };
            cohort_for_request.push(cohort_index);
        }

        let prepare_one = |&(request_index, settlement_date): &(usize, NaiveDate)| {
            self.prepare_bond(&requests[request_index].bond, Some(settlement_date), market)
        };
        let prepared_results: Vec<Result<PreparedBond<'_>, EngineError>> =
            if parallel && representatives.len() >= 16 {
                representatives
                    .par_iter()
                    .with_min_len(batch_min_len(representatives.len()))
                    .map(prepare_one)
                    .collect()
            } else {
                representatives.iter().map(prepare_one).collect()
            };
        let prepared: Vec<PreparedBond<'_>> =
            prepared_results.into_iter().collect::<Result<_, _>>()?;

        let price_one = |(request, &cohort_index): (&PricingRequest, &usize)| {
            self.price_prepared_for_id(
                &prepared[cohort_index],
                &request.quote,
                market,
                &request.bond.id,
            )
            .map(|result| result.valuation)
        };
        let results: Vec<Result<BondValuation, EngineError>> = if parallel && requests.len() >= 32 {
            requests
                .par_iter()
                .zip(cohort_for_request.par_iter())
                .with_min_len(batch_min_len(requests.len()))
                .map(price_one)
                .collect()
        } else {
            requests
                .iter()
                .zip(cohort_for_request.iter())
                .map(price_one)
                .collect()
        };

        results.into_iter().collect()
    }

    fn solve_yield_with_guess(
        &self,
        flows: &FlowSeries,
        freq: f64,
        target_dirty: f64,
        initial_guess: f64,
        bond_id: &str,
        option_date: Option<NaiveDate>,
    ) -> Result<f64, EngineError> {
        let lo = -freq + 1e-4;
        let hi = 32.0;
        let eval = |y: f64| -> Result<(f64, f64), EngineError> {
            let (price, dp_dy) = yield_price_and_first_derivative(flows, freq, y)?;
            Ok((price - target_dirty, dp_dy))
        };
        safeguarded_newton_brent(
            lo,
            hi,
            initial_guess,
            0.01,
            self.yield_tolerance,
            self.max_solver_iterations,
            eval,
            "YTM",
        )
        .map_err(|error| match error {
            EngineError::SolverConvergenceFailed { reason, .. } => {
                let context = match option_date {
                    Some(date) => format!("YTM({bond_id}@{date})"),
                    None => format!("YTM({bond_id})"),
                };
                EngineError::SolverConvergenceFailed { context, reason }
            }
            other => other,
        })
    }

    fn solve_prepared_z_spread(
        &self,
        prepared: &PreparedBond<'_>,
        flows: &FlowSeries,
        curve_discount_factors: &[f64],
        target_dirty: f64,
        bond_id: &str,
    ) -> Result<f64, EngineError> {
        let (fair_dirty, fair_dpdz) = match (prepared.fair_dirty_f64, prepared.fair_dpdz_at_zero) {
            (Some(price), Some(derivative)) => (price, derivative),
            _ => price_and_dz_from_curve(flows, curve_discount_factors, 0.0),
        };
        let initial_guess = if fair_dpdz.is_finite() && fair_dpdz.abs() > 1e-15 {
            ((target_dirty - fair_dirty) / fair_dpdz).clamp(-5000.0, 25_000.0)
        } else {
            50.0
        };
        self.solve_z_spread(
            flows,
            curve_discount_factors,
            target_dirty,
            initial_guess,
            bond_id,
        )
    }

    fn solve_z_spread(
        &self,
        flows: &FlowSeries,
        curve_discount_factors: &[f64],
        target_dirty: f64,
        initial_guess: f64,
        bond_id: &str,
    ) -> Result<f64, EngineError> {
        let eval = |z_bps: f64| -> Result<(f64, f64), EngineError> {
            let (p, dp_dz) = price_and_dz_from_curve(flows, curve_discount_factors, z_bps);
            Ok((p - target_dirty, dp_dz))
        };
        safeguarded_newton_brent(
            -5000.0,
            25_000.0,
            initial_guess,
            50.0,
            1e-9,
            self.max_solver_iterations,
            eval,
            "ZSpread",
        )
        .map_err(|error| match error {
            EngineError::SolverConvergenceFailed { reason, .. } => {
                EngineError::SolverConvergenceFailed {
                    context: format!("ZSpread({bond_id})"),
                    reason,
                }
            }
            other => other,
        })
    }

    fn solve_option_extreme_yield(
        &self,
        events: &[PreparedOptionFlows],
        dirty_f64: f64,
        compound_freq: f64,
        initial_guess: f64,
        bond_id: &str,
        is_call: bool,
    ) -> Result<Option<f64>, EngineError> {
        let mut extreme: Option<f64> = None;
        for ev in events {
            if ev.flows.is_empty() {
                continue;
            }
            let y_ev = self.solve_yield_with_guess(
                &ev.flows,
                compound_freq,
                dirty_f64,
                initial_guess,
                bond_id,
                Some(ev.exercise_date),
            )?;
            extreme = Some(match extreme {
                None => y_ev,
                Some(prev) => {
                    if is_call {
                        prev.min(y_ev)
                    } else {
                        prev.max(y_ev)
                    }
                }
            });
        }
        Ok(extreme)
    }
}

#[derive(Debug, Clone)]
struct FutureFlowPoint {
    flow: ResolvedCashFlow,
    total_f64: f64,
    period_exponent: f64,
    curve_time_years: f64,
}

/// Hot-loop numeric inputs are contiguous; descriptive cash flows stay outside the solver stride.
#[derive(Debug, Clone)]
struct FlowSeries {
    points: Vec<FutureFlowPoint>,
    amounts: Vec<f64>,
    exponents: Vec<f64>,
    curve_times: Vec<f64>,
}

impl From<Vec<FutureFlowPoint>> for FlowSeries {
    fn from(points: Vec<FutureFlowPoint>) -> Self {
        let mut amounts = Vec::with_capacity(points.len());
        let mut exponents = Vec::with_capacity(points.len());
        let mut curve_times = Vec::with_capacity(points.len());
        for point in &points {
            amounts.push(point.total_f64);
            exponents.push(point.period_exponent);
            curve_times.push(point.curve_time_years);
        }
        Self {
            points,
            amounts,
            exponents,
            curve_times,
        }
    }
}

impl FlowSeries {
    fn len(&self) -> usize {
        self.points.len()
    }

    fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

#[inline]
fn batch_min_len(batch_len: usize) -> usize {
    match batch_len {
        0..=63 => 1,
        64..=511 => 4,
        _ => 8,
    }
}

fn effective_compounding_freq(freq: Frequency) -> f64 {
    match freq {
        Frequency::Zero | Frequency::Annual => 1.0,
        Frequency::SemiAnnual => 2.0,
        Frequency::Quarterly => 4.0,
        Frequency::Monthly => 12.0,
    }
}

fn build_future_flow_points(
    bond: &BondTermSheet,
    resolved: &ResolvedSchedule,
    market: &MarketSnapshot,
) -> Result<FlowSeries, EngineError> {
    let curve_dc = match &bond.benchmark_curve_id {
        Some(cid) => market.curve(cid)?.day_count,
        None => bond.day_count,
    };
    let targets: Vec<(usize, NaiveDate)> = resolved
        .cash_flows
        .iter()
        .filter(|flow| {
            flow.payment_date > resolved.settlement_date && flow.total_pct != Decimal::ZERO
        })
        .map(|flow| (flow.period_index, flow.accrual_end))
        .collect();
    let exponents = discount_exponents(bond, resolved, &targets)?;
    let mut exponents = exponents.into_iter();
    let mut out = Vec::with_capacity(targets.len());

    for flow in &resolved.cash_flows {
        if flow.payment_date <= resolved.settlement_date || flow.total_pct == Decimal::ZERO {
            continue;
        }
        let curve_time_years = year_fraction(
            curve_dc,
            resolved.settlement_date,
            flow.payment_date,
            DayCountContext::default(),
        )?;

        out.push(FutureFlowPoint {
            flow: flow.clone(),
            total_f64: flow.total_pct.to_f64().unwrap_or(0.0),
            period_exponent: exponents.next().expect("one exponent per future flow"),
            curve_time_years,
        });
    }

    Ok(out.into())
}

/// Computes yield-compounding exponents from the bond day count, never from whole-period
/// approximations. Targets identify a schedule period and an optional custom exercise date.
fn discount_exponents(
    bond: &BondTermSheet,
    resolved: &ResolvedSchedule,
    targets: &[(usize, NaiveDate)],
) -> Result<Vec<f64>, EngineError> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let f = effective_compounding_freq(bond.schedule.frequency);
    if bond.schedule.frequency == Frequency::Zero {
        return targets
            .iter()
            .map(|&(_, date)| {
                year_fraction_signed(
                    bond.day_count,
                    resolved.settlement_date,
                    date,
                    DayCountContext::default(),
                )
                .map(|value| f * value)
            })
            .collect();
    }

    let first_target_idx = targets.iter().map(|target| target.0).min().unwrap();
    let active_idx = resolved.active_period_index.unwrap_or(first_target_idx);
    let max_idx = targets.iter().map(|target| target.0).max().unwrap();
    if active_idx >= resolved.periods.len() || max_idx >= resolved.periods.len() {
        return Err(EngineError::InvalidTermSheet {
            bond_id: bond.id.clone(),
            reason: "discount-exponent target is outside the resolved schedule".to_string(),
        });
    }
    if first_target_idx < active_idx {
        return Err(EngineError::InvalidTermSheet {
            bond_id: bond.id.clone(),
            reason: "discount-exponent target precedes the active period".to_string(),
        });
    }

    let context = |period: &crate::schedule::CouponPeriod| DayCountContext {
        ref_start: Some(period.ref_start),
        ref_end: Some(period.ref_end),
        frequency: Some(bond.schedule.frequency),
        eom: bond.schedule.end_of_month,
        termination_date: Some(bond.maturity_date),
    };
    let first = &resolved.periods[active_idx];
    let first_ctx = context(first);
    let first_accrual_start = first.ref_start.max(bond.issue_date);
    let first_full = year_fraction_signed(
        bond.day_count,
        first_accrual_start,
        first.accrual_end,
        first_ctx,
    )?;
    let first_elapsed = year_fraction_signed(
        bond.day_count,
        first_accrual_start,
        resolved.settlement_date,
        first_ctx,
    )?;

    // Cache each coupon-date exponent once; custom exercise dates use the same recursion.
    let mut coupon_exponents = vec![0.0_f64; max_idx + 1];
    coupon_exponents[active_idx] = f * (first_full - first_elapsed);
    for idx in (active_idx + 1)..=max_idx {
        let previous = &resolved.periods[idx - 1];
        let current = &resolved.periods[idx];
        coupon_exponents[idx] = coupon_exponents[idx - 1]
            + f * year_fraction_signed(
                bond.day_count,
                previous.accrual_end,
                current.accrual_end,
                context(current),
            )?;
    }

    targets
        .iter()
        .map(|&(idx, date)| {
            let period = &resolved.periods[idx];
            if date == period.accrual_end {
                return Ok(coupon_exponents[idx]);
            }
            if idx == active_idx {
                let full =
                    year_fraction_signed(bond.day_count, first_accrual_start, date, first_ctx)?;
                return Ok(f * (full - first_elapsed));
            }
            let previous = &resolved.periods[idx - 1];
            Ok(coupon_exponents[idx - 1]
                + f * year_fraction_signed(
                    bond.day_count,
                    previous.accrual_end,
                    date,
                    context(period),
                )?)
        })
        .collect()
}

fn year_fraction_signed(
    convention: crate::daycount::DayCountConvention,
    start: NaiveDate,
    end: NaiveDate,
    ctx: DayCountContext,
) -> Result<f64, EngineError> {
    if end >= start {
        year_fraction(convention, start, end, ctx)
    } else {
        year_fraction(convention, end, start, ctx).map(|value| -value)
    }
}

fn prepare_option_flows(
    bond: &BondTermSheet,
    resolved: &ResolvedSchedule,
    market: &MarketSnapshot,
    future_flows: &FlowSeries,
    events: &[OptionEvent],
) -> Result<Vec<PreparedOptionFlows>, EngineError> {
    let mut prepared = Vec::with_capacity(events.len());
    for event in events {
        if event.exercise_date <= resolved.settlement_date {
            continue;
        }
        let flows = truncate_flows_for_option(bond, resolved, market, future_flows, event)?;
        if !flows.is_empty() {
            prepared.push(PreparedOptionFlows {
                exercise_date: event.exercise_date,
                flows,
            });
        }
    }
    Ok(prepared)
}

fn truncate_flows_for_option(
    bond: &BondTermSheet,
    resolved: &ResolvedSchedule,
    market: &MarketSnapshot,
    future: &FlowSeries,
    ev: &OptionEvent,
) -> Result<FlowSeries, EngineError> {
    let mut out = Vec::with_capacity(future.points.len());

    for fp in &future.points {
        if fp.flow.payment_date <= ev.exercise_date {
            if fp.flow.payment_date == ev.exercise_date {
                let mut f_mod = fp.clone();
                let redemption =
                    (fp.flow.remaining_notional_pct * ev.strike_price_pct) / Decimal::from(100);
                let new_total = fp.flow.coupon_pct + redemption;
                f_mod.flow.principal_pct = redemption;
                f_mod.flow.total_pct = new_total;
                f_mod.total_f64 = new_total.to_f64().unwrap_or(0.0);
                out.push(f_mod);
                return Ok(out.into());
            }
            out.push(fp.clone());
        } else {
            // Exercise occurs mid-period: pay stub accrued up to exercise_date plus strike redemption.
            let period = &resolved.periods[fp.flow.period_index];
            let stub_dcf = if ev.exercise_date > period.accrual_start
                && bond.schedule.frequency != Frequency::Zero
            {
                period.subperiod_fraction_decimal(
                    bond.day_count,
                    bond.schedule.frequency,
                    bond.schedule.end_of_month,
                    bond.maturity_date,
                    period.accrual_start,
                    ev.exercise_date,
                )?
            } else {
                Decimal::ZERO
            };
            let stub_coupon =
                fp.flow.remaining_notional_pct * fp.flow.annual_coupon_rate * stub_dcf;
            let redemption =
                (fp.flow.remaining_notional_pct * ev.strike_price_pct) / Decimal::from(100);
            let total_dec = (stub_coupon + redemption).round_dp(10);

            let curve_dc = match &bond.benchmark_curve_id {
                Some(cid) => market.curve(cid)?.day_count,
                None => bond.day_count,
            };
            let time_yrs = year_fraction(
                curve_dc,
                resolved.settlement_date,
                ev.exercise_date,
                DayCountContext::default(),
            )?;
            let frac_exp =
                discount_exponents(bond, resolved, &[(fp.flow.period_index, ev.exercise_date)])?[0];

            out.push(FutureFlowPoint {
                flow: ResolvedCashFlow {
                    period_index: fp.flow.period_index,
                    accrual_start: fp.flow.accrual_start,
                    accrual_end: ev.exercise_date,
                    payment_date: ev.exercise_date,
                    ex_dividend_date: None,
                    year_fraction: fp.flow.year_fraction,
                    annual_coupon_rate: fp.flow.annual_coupon_rate,
                    remaining_notional_pct: fp.flow.remaining_notional_pct,
                    coupon_pct: stub_coupon.round_dp(10),
                    principal_pct: redemption.round_dp(10),
                    total_pct: total_dec,
                    is_stub: true,
                },
                total_f64: total_dec.to_f64().unwrap_or(0.0),
                period_exponent: frac_exp,
                curve_time_years: time_yrs,
            });
            return Ok(out.into());
        }
    }
    Ok(out.into())
}

struct YieldEval {
    price: f64,
    dp_dy: f64,
    d2p_dy2: f64,
    macaulay_numerator: f64,
    cash_flows: Vec<DiscountedCashFlow>,
}

/// Solver kernel: preserve the full evaluator's price and first-derivative arithmetic while
/// avoiding the unused second derivative and per-iteration cash-flow allocation.
fn yield_price_and_first_derivative(
    flows: &FlowSeries,
    freq: f64,
    yield_val: f64,
) -> Result<(f64, f64), EngineError> {
    let base = 1.0 + yield_val / freq;
    if !base.is_finite() || base <= 0.0 {
        return Err(EngineError::SolverConvergenceFailed {
            context: "yield_price".to_string(),
            reason: format!("compounding base 1 + y/f must be > 0, got {base}"),
        });
    }

    let inv_base = 1.0 / base;
    let mut price = 0.0_f64;
    let mut price_c = 0.0_f64;
    let mut derivative = 0.0_f64;
    let mut derivative_c = 0.0_f64;
    let mut prior_exponent = 0.0_f64;
    let mut prior_df = 0.0_f64;
    for idx in 0..flows.len() {
        let exponent = flows.exponents[idx];
        let df = if idx > 0 && exponent - prior_exponent == 1.0 {
            prior_df / base
        } else {
            libm::pow(base, -exponent)
        };
        let pv = flows.amounts[idx] * df;
        kahan_add(&mut price, &mut price_c, pv);
        let dp_term = -pv * (exponent / freq) * inv_base;
        kahan_add(&mut derivative, &mut derivative_c, dp_term);
        prior_exponent = exponent;
        prior_df = df;
    }
    Ok((price, derivative))
}

/// Compact pricing kernel. For regular coupon intervals, derives each discount factor from
/// the prior one; irregular stub intervals retain the general libm power calculation.
fn yield_price_only(flows: &FlowSeries, freq: f64, yield_val: f64) -> Result<f64, EngineError> {
    let base = 1.0 + yield_val / freq;
    if !base.is_finite() || base <= 0.0 {
        return Err(EngineError::SolverConvergenceFailed {
            context: "yield_price".to_string(),
            reason: format!("compounding base 1 + y/f must be > 0, got {base}"),
        });
    }

    let mut price = 0.0_f64;
    let mut price_c = 0.0_f64;
    let mut prior_exponent = 0.0_f64;
    let mut prior_df = 0.0_f64;
    for idx in 0..flows.len() {
        let exponent = flows.exponents[idx];
        let df = if idx > 0 && exponent - prior_exponent == 1.0 {
            prior_df / base
        } else {
            libm::pow(base, -exponent)
        };
        kahan_add(&mut price, &mut price_c, flows.amounts[idx] * df);
        prior_exponent = exponent;
        prior_df = df;
    }
    if !price.is_finite() {
        return Err(EngineError::SolverConvergenceFailed {
            context: "yield_price".to_string(),
            reason: format!("non-finite price at yield {yield_val}"),
        });
    }
    Ok(price)
}

/// Evaluates `P(y)`, `dP/dy`, `d2P/dy2`, and `(df, pv)` pairs via ordered Kahan summation.
fn yield_price_and_derivatives(
    flows: &FlowSeries,
    freq: f64,
    yield_val: f64,
) -> Result<YieldEval, EngineError> {
    let base = 1.0 + yield_val / freq;
    if !base.is_finite() || base <= 0.0 {
        return Err(EngineError::SolverConvergenceFailed {
            context: "yield_price".to_string(),
            reason: format!("compounding base 1 + y/f must be > 0, got {base}"),
        });
    }

    let mut p_sum = 0.0_f64;
    let mut p_c = 0.0_f64;
    let mut dp_sum = 0.0_f64;
    let mut dp_c = 0.0_f64;
    let mut d2p_sum = 0.0_f64;
    let mut d2p_c = 0.0_f64;
    let mut macaulay_numerator = 0.0_f64;
    let mut macaulay_c = 0.0_f64;
    let mut dcf_out = Vec::with_capacity(flows.len());

    let inv_base = 1.0 / base;
    let inv_base2 = inv_base * inv_base;
    let mut prior_exponent = 0.0_f64;
    let mut prior_df = 0.0_f64;

    for idx in 0..flows.len() {
        let p_exp = flows.exponents[idx];
        let df = if idx > 0 && p_exp - prior_exponent == 1.0 {
            prior_df / base
        } else {
            libm::pow(base, -p_exp)
        };
        let pv = flows.amounts[idx] * df;

        kahan_add(&mut p_sum, &mut p_c, pv);

        let dp_term = -pv * (p_exp / freq) * inv_base;
        kahan_add(&mut dp_sum, &mut dp_c, dp_term);

        let d2p_term = pv * (p_exp * (p_exp + 1.0) / (freq * freq)) * inv_base2;
        kahan_add(&mut d2p_sum, &mut d2p_c, d2p_term);

        let time_years = p_exp / freq;
        kahan_add(&mut macaulay_numerator, &mut macaulay_c, time_years * pv);
        let point = &flows.points[idx];
        dcf_out.push(DiscountedCashFlow {
            period_index: point.flow.period_index,
            payment_date: point.flow.payment_date,
            coupon_pct: point.flow.coupon_pct,
            principal_pct: point.flow.principal_pct,
            total_pct: point.flow.total_pct,
            period_exponent: p_exp,
            time_years: point.curve_time_years,
            discount_factor: df,
            present_value_pct: pv,
        });
        prior_exponent = p_exp;
        prior_df = df;
    }

    Ok(YieldEval {
        price: p_sum,
        dp_dy: dp_sum,
        d2p_dy2: d2p_sum,
        macaulay_numerator,
        cash_flows: dcf_out,
    })
}

fn price_from_curve_with_z(
    flows: &FlowSeries,
    curve_discount_factors: &[f64],
    z_spread_bps: f64,
) -> f64 {
    let z = z_spread_bps * 1e-4;
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for idx in 0..flows.len() {
        let t = flows.curve_times[idx];
        let df = curve_discount_factors[idx] * libm::exp(-z * t);
        kahan_add(&mut sum, &mut c, flows.amounts[idx] * df);
    }
    sum
}

fn price_shifted_curves_with_z(
    flows: &FlowSeries,
    up_discount_factors: &[f64],
    down_discount_factors: &[f64],
    z_spread_bps: f64,
) -> (f64, f64) {
    let z = z_spread_bps * 1e-4;
    let mut up_sum = 0.0_f64;
    let mut up_c = 0.0_f64;
    let mut down_sum = 0.0_f64;
    let mut down_c = 0.0_f64;
    for idx in 0..flows.len() {
        let z_factor = libm::exp(-z * flows.curve_times[idx]);
        let amount = flows.amounts[idx];
        let up_df = up_discount_factors[idx] * z_factor;
        let down_df = down_discount_factors[idx] * z_factor;
        kahan_add(&mut up_sum, &mut up_c, amount * up_df);
        kahan_add(&mut down_sum, &mut down_c, amount * down_df);
    }
    (up_sum, down_sum)
}

fn price_and_dz_from_curve(
    flows: &FlowSeries,
    curve_discount_factors: &[f64],
    z_spread_bps: f64,
) -> (f64, f64) {
    let z = z_spread_bps * 1e-4;
    let mut p_sum = 0.0_f64;
    let mut p_c = 0.0_f64;
    let mut dp_sum = 0.0_f64;
    let mut dp_c = 0.0_f64;
    for idx in 0..flows.len() {
        let t = flows.curve_times[idx];
        let df = curve_discount_factors[idx] * libm::exp(-z * t);
        let pv = flows.amounts[idx] * df;
        kahan_add(&mut p_sum, &mut p_c, pv);
        kahan_add(&mut dp_sum, &mut dp_c, -t * 1e-4 * pv);
    }
    (p_sum, dp_sum)
}

#[inline]
pub(crate) fn kahan_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let y = val - *comp;
    let t = *sum + y;
    *comp = (t - *sum) - y;
    *sum = t;
}

/// Safeguarded Newton-Raphson solver with automatic Brent bracketing fallback.
fn safeguarded_newton_brent<F>(
    search_lo: f64,
    search_hi: f64,
    initial_guess: f64,
    initial_half_width: f64,
    tol: f64,
    max_iter: usize,
    mut eval: F,
    context: &str,
) -> Result<f64, EngineError>
where
    F: FnMut(f64) -> Result<(f64, f64), EngineError>,
{
    let lower_bound = search_lo.min(search_hi);
    let upper_bound = search_lo.max(search_hi);
    let mut x = if initial_guess.is_finite()
        && initial_guess > lower_bound
        && initial_guess < upper_bound
    {
        initial_guess
    } else {
        0.5 * (lower_bound + upper_bound)
    };
    let (mut fx, mut dfx) = eval(x)?;
    if fx.abs() <= tol {
        return Ok(x);
    }

    // Grow a local bracket from the warm start. Most market quotes are near fair value,
    // so this avoids evaluating extreme-yield / extreme-spread endpoints on every solve.
    let mut a = x;
    let mut b = x;
    let mut fa = fx;
    let mut fb = fx;
    let mut half_width = initial_half_width.max(tol * 2.0);
    let mut bracketed = false;
    for _ in 0..64 {
        let next_a = (x - half_width).max(lower_bound);
        let next_b = (x + half_width).min(upper_bound);
        if next_a < a {
            a = next_a;
            fa = eval(a)?.0;
            if fa.abs() <= tol {
                return Ok(a);
            }
        }
        if next_b > b {
            b = next_b;
            fb = eval(b)?.0;
            if fb.abs() <= tol {
                return Ok(b);
            }
        }
        if fa * fb <= 0.0 {
            bracketed = true;
            break;
        }
        if a <= lower_bound && b >= upper_bound {
            break;
        }
        half_width = (half_width * 2.0).min(upper_bound - lower_bound);
    }
    if !bracketed {
        return Err(EngineError::SolverConvergenceFailed {
            context: context.to_string(),
            reason: format!(
                "root not bracketed in expanded interval [{a}, {b}] (f(a)={fa}, f(b)={fb})"
            ),
        });
    }

    if fa < 0.0 {
        // Keep the positive residual at `a` and negative residual at `b`.
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }

    let mut prev_step = (b - a).abs();

    for _ in 0..max_iter {
        if fx.abs() <= tol || (b - a).abs() <= tol {
            return Ok(x);
        }

        // Update bracket unconditionally from latest evaluation.
        if fa * fx < 0.0 {
            b = x;
            fb = fx;
        } else {
            a = x;
            fa = fx;
        }
        let _ = fb;

        let newton_candidate = if dfx.abs() > 1e-15 {
            x - fx / dfx
        } else {
            f64::NAN
        };
        let min_ab = a.min(b);
        let max_ab = a.max(b);
        let step_ok = newton_candidate.is_finite()
            && newton_candidate > min_ab
            && newton_candidate < max_ab
            && (newton_candidate - x).abs() <= 0.75 * prev_step;

        let next_x = if step_ok {
            newton_candidate
        } else {
            0.5 * (a + b)
        };
        prev_step = (next_x - x).abs().max((b - a).abs() * 0.5);
        x = next_x;
        (fx, dfx) = eval(x)?;
    }

    Err(EngineError::SolverConvergenceFailed {
        context: context.to_string(),
        reason: format!("did not converge within {max_iter} iterations (residual={fx})"),
    })
}

fn decimal_from_f64_rounded(val: f64, scale: u32, bond_id: &str) -> Result<Decimal, EngineError> {
    if !val.is_finite() {
        return Err(EngineError::SolverConvergenceFailed {
            context: format!("DecimalConversion({bond_id})"),
            reason: format!("non-finite numeric price: {val}"),
        });
    }
    Decimal::from_f64_retain(val)
        .map(|d| d.round_dp(scale))
        .ok_or_else(|| EngineError::SolverConvergenceFailed {
            context: format!("DecimalConversion({bond_id})"),
            reason: format!("value {val} outside Decimal bounds"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::MarketSnapshotSpec;

    #[test]
    fn prepared_quotes_match_independently_resolved_pricing() {
        let market_spec: MarketSnapshotSpec =
            serde_json::from_str(include_str!("../data/sample_market.json")).unwrap();
        let market = MarketSnapshot::from_spec(&market_spec).unwrap();
        let requests: Vec<PricingRequest> =
            serde_json::from_str(include_str!("../data/sample_portfolio.json")).unwrap();
        let engine = PricingEngine::new();
        for request in &requests {
            let quotes = vec![
                request.quote.clone(),
                PricingInput::YieldToMaturity(0.07),
                PricingInput::CleanPricePct(Decimal::from(100)),
            ];
            let prepared = engine
                .prepare_bond(&request.bond, request.settlement_date, &market)
                .unwrap();
            let reused = engine
                .price_prepared_batch(&prepared, &quotes, &market)
                .unwrap();

            for (quote, cached) in quotes.iter().zip(&reused) {
                let independent = engine
                    .price_precise(
                        &PricingRequest {
                            bond: request.bond.clone(),
                            quote: quote.clone(),
                            settlement_date: request.settlement_date,
                        },
                        &market,
                    )
                    .unwrap();
                assert_eq!(
                    cached.valuation, independent.valuation,
                    "{}",
                    request.bond.id
                );
                assert_eq!(
                    cached.clean_price_pct.to_bits(),
                    independent.clean_price_pct.to_bits(),
                    "{}",
                    request.bond.id
                );
                assert_eq!(
                    cached.dirty_price_pct.to_bits(),
                    independent.dirty_price_pct.to_bits(),
                    "{}",
                    request.bond.id
                );
                assert_eq!(
                    cached.fair_value_clean_price_pct.map(f64::to_bits),
                    independent.fair_value_clean_price_pct.map(f64::to_bits),
                    "{}",
                    request.bond.id
                );
            }
        }
    }
}
