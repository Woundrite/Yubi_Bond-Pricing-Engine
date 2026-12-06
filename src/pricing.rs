use chrono::NaiveDate;
use rayon::prelude::*;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::bond::{BondTermSheet, OptionEvent, ResolvedCashFlow, ResolvedSchedule};
use crate::curve::MarketSnapshot;
use crate::daycount::{year_fraction, DayCountContext, Frequency};
use crate::error::EngineError;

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
    schedule: ResolvedSchedule,
    flows: FlowSeries,
    curve_discount_factors: Option<Vec<f64>>,
    curve_discount_factors_up_10bp: Option<Vec<f64>>,
    curve_discount_factors_down_10bp: Option<Vec<f64>>,
    accrued_pct: Decimal,
    pub(crate) fair_value_clean_price_pct: Option<Decimal>,
    precise_fair_value_clean_price_pct: Option<f64>,
    pub(crate) fair_value_ytm: Option<f64>,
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
            .with_min_len(32)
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

        // Compute fair-value curve valuation (z-spread = 0) once for all cached quotes.
        let (fair_ytm_opt, fair_clean_opt, precise_fair_clean_opt) = if compute_fair_value {
            if let (Some(curve), Some(discount_factors)) = (curve_opt, &curve_discount_factors) {
                let fair_dirty = price_from_curve_with_z(&future_flows, discount_factors, 0.0);
                let fair_ytm = if compute_risk_curves {
                    self.solve_yield(&future_flows, compound_freq, fair_dirty, &bond.id)?
                } else {
                    let last_time = *future_flows.curve_times.last().unwrap_or(&1.0);
                    let continuous_rate = curve.zero_rate(last_time)?;
                    let guess = compound_freq * (libm::exp(continuous_rate / compound_freq) - 1.0);
                    self.solve_yield_with_guess(
                        &future_flows,
                        compound_freq,
                        fair_dirty,
                        guess,
                        &bond.id,
                    )?
                };
                let fair_dirty_dec = decimal_from_f64_rounded(fair_dirty, scale, &bond.id)?;
                let fair_clean_dec = (fair_dirty_dec - accrued_dec).round_dp(scale);
                (
                    Some(fair_ytm),
                    Some(fair_clean_dec),
                    Some(fair_dirty - accrued_f64),
                )
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

        Ok(PreparedBond {
            bond,
            settlement_date,
            schedule: resolved,
            flows: future_flows,
            curve_discount_factors,
            curve_discount_factors_up_10bp,
            curve_discount_factors_down_10bp,
            accrued_pct: accrued_dec,
            fair_value_clean_price_pct: fair_clean_opt,
            precise_fair_value_clean_price_pct: precise_fair_clean_opt,
            fair_value_ytm: fair_ytm_opt,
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
        let bond = prepared.bond;
        let settlement_date = prepared.settlement_date;
        let resolved = &prepared.schedule;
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
                let y = self.solve_yield(future_flows, compound_freq, dirty_f, &bond.id)?;
                let z = match curve_discount_factors {
                    Some(dfs) => Some(self.solve_z_spread(future_flows, dfs, dirty_f, &bond.id)?),
                    None => None,
                };
                (dirty_f, clean_in.round_dp(scale), dirty_d, y, z)
            }
            PricingInput::DirtyPricePct(dirty_in) => {
                let clean_d = (*dirty_in - accrued_dec).round_dp(scale);
                let dirty_f = dirty_in.to_f64().unwrap_or(0.0);
                let y = self.solve_yield(future_flows, compound_freq, dirty_f, &bond.id)?;
                let z = match curve_discount_factors {
                    Some(dfs) => Some(self.solve_z_spread(future_flows, dfs, dirty_f, &bond.id)?),
                    None => None,
                };
                (dirty_f, clean_d, dirty_in.round_dp(scale), y, z)
            }
            PricingInput::YieldToMaturity(y) => {
                let eval = yield_price_and_derivatives(future_flows, compound_freq, *y)?;
                let dirty_f = eval.price;
                quoted_yield_eval = Some(eval);
                let dirty_d = decimal_from_f64_rounded(dirty_f, scale, &bond.id)?;
                let clean_d = (dirty_d - accrued_dec).round_dp(scale);
                let z = match curve_discount_factors {
                    Some(dfs) => Some(self.solve_z_spread(future_flows, dfs, dirty_f, &bond.id)?),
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
                let dirty_d = decimal_from_f64_rounded(dirty_f, scale, &bond.id)?;
                let clean_d = (dirty_d - accrued_dec).round_dp(scale);
                let y = self.solve_yield(future_flows, compound_freq, dirty_f, &bond.id)?;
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
                let dirty_d = decimal_from_f64_rounded(dirty_f, scale, &bond.id)?;
                let clean_d = (dirty_d - accrued_dec).round_dp(scale);
                let z = self.solve_z_spread(future_flows, dfs, dirty_f, &bond.id)?;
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
        let (pv_check, dp_dy, d2p_dy2, dcf_list) =
            (eval.price, eval.dp_dy, eval.d2p_dy2, eval.cash_flows);
        let _ = (pv_check, accrued_f64);
        let macaulay_duration =
            compute_macaulay_duration_from_pvs(future_flows, &dcf_list, compound_freq, dirty_f64);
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
                let p_up = price_from_curve_with_z(future_flows, up_dfs, z_bps);
                let p_dn = price_from_curve_with_z(future_flows, down_dfs, z_bps);
                let eff_dur = (p_dn - p_up) / (2.0 * dirty_f64 * dy);
                let eff_conv = (p_dn + p_up - 2.0 * dirty_f64) / (dirty_f64 * dy * dy);
                (Some(eff_dur), Some(eff_conv))
            } else {
                (None, None)
            };

        // Embedded option yields (YTC, YTP, YTW).
        let ytc = self.solve_option_extreme_yield(
            bond,
            resolved,
            market,
            &bond.embedded_options.call_schedule,
            dirty_f64,
            compound_freq,
            true,
        )?;
        let ytp = self.solve_option_extreme_yield(
            bond,
            resolved,
            market,
            &bond.embedded_options.put_schedule,
            dirty_f64,
            compound_freq,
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

        let discounted_flows = future_flows
            .points
            .iter()
            .zip(dcf_list.iter())
            .map(|(fp, &(df, pv))| DiscountedCashFlow {
                period_index: fp.flow.period_index,
                payment_date: fp.flow.payment_date,
                coupon_pct: fp.flow.coupon_pct,
                principal_pct: fp.flow.principal_pct,
                total_pct: fp.flow.total_pct,
                period_exponent: fp.period_exponent,
                time_years: fp.curve_time_years,
                discount_factor: df,
                present_value_pct: pv,
            })
            .collect();

        let valuation = BondValuation {
            bond_id: bond.id.clone(),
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
            cash_flows: discounted_flows,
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
            .with_min_len(8)
            .map(|quote| self.price_prepared(prepared, quote, market))
            .collect()
    }

    /// Deterministically prices a slice of requests in parallel, preserving exact input order.
    pub fn price_batch(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
    ) -> Result<Vec<BondValuation>, EngineError> {
        requests
            .par_iter()
            .with_min_len(32)
            .map(|req| self.price(req, market))
            .collect()
    }

    /// Sequential counterpart to `price_batch` for determinism verification and 1-thread baseline benchmarks.
    pub fn price_batch_sequential(
        &self,
        requests: &[PricingRequest],
        market: &MarketSnapshot,
    ) -> Result<Vec<BondValuation>, EngineError> {
        requests.iter().map(|req| self.price(req, market)).collect()
    }

    fn solve_yield(
        &self,
        flows: &FlowSeries,
        freq: f64,
        target_dirty: f64,
        bond_id: &str,
    ) -> Result<f64, EngineError> {
        self.solve_yield_with_guess(flows, freq, target_dirty, 0.06, bond_id)
    }

    fn solve_yield_with_guess(
        &self,
        flows: &FlowSeries,
        freq: f64,
        target_dirty: f64,
        initial_guess: f64,
        bond_id: &str,
    ) -> Result<f64, EngineError> {
        let mut lo = (-0.50 * freq).max(-0.90);
        let mut hi = 2.0;
        let eval = |y: f64| -> Result<(f64, f64), EngineError> {
            let (price, dp_dy) = yield_price_and_first_derivative(flows, freq, y)?;
            Ok((price - target_dirty, dp_dy))
        };
        // Expand bracket deterministically only if needed for extreme prices.
        while eval(lo)?.0 < 0.0 && lo > -freq + 1e-4 {
            lo = 0.5 * (lo + (-freq + 1e-4));
        }
        while eval(hi)?.0 > 0.0 && hi < 20.0 {
            hi *= 2.0;
        }
        safeguarded_newton_brent(
            lo,
            hi,
            initial_guess,
            self.yield_tolerance,
            self.max_solver_iterations,
            eval,
            &format!("YTM({bond_id})"),
        )
    }

    fn solve_z_spread(
        &self,
        flows: &FlowSeries,
        curve_discount_factors: &[f64],
        target_dirty: f64,
        bond_id: &str,
    ) -> Result<f64, EngineError> {
        let eval = |z_bps: f64| -> Result<(f64, f64), EngineError> {
            let (p, dp_dz) = price_and_dz_from_curve(flows, curve_discount_factors, z_bps);
            Ok((p - target_dirty, dp_dz))
        };
        safeguarded_newton_brent(
            -5000.0,
            25_000.0,
            50.0,
            1e-9,
            self.max_solver_iterations,
            eval,
            &format!("ZSpread({bond_id})"),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_option_extreme_yield(
        &self,
        bond: &BondTermSheet,
        resolved: &ResolvedSchedule,
        market: &MarketSnapshot,
        events: &[OptionEvent],
        dirty_f64: f64,
        compound_freq: f64,
        is_call: bool,
    ) -> Result<Option<f64>, EngineError> {
        let mut extreme: Option<f64> = None;
        for ev in events {
            if ev.exercise_date <= resolved.settlement_date {
                continue;
            }
            let truncated = truncate_flows_for_option(bond, resolved, market, ev)?;
            if truncated.is_empty() {
                continue;
            }
            let y_ev = self.solve_yield(
                &truncated,
                compound_freq,
                dirty_f64,
                &format!("{}@{}", bond.id, ev.exercise_date),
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

fn truncate_flows_for_option(
    bond: &BondTermSheet,
    resolved: &ResolvedSchedule,
    market: &MarketSnapshot,
    ev: &OptionEvent,
) -> Result<FlowSeries, EngineError> {
    let future = build_future_flow_points(bond, resolved, market)?;
    let mut out = Vec::new();

    for fp in future.points {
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
            out.push(fp);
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
    cash_flows: Vec<(f64, f64)>,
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
    for idx in 0..flows.len() {
        let exponent = flows.exponents[idx];
        let df = libm::pow(base, -exponent);
        let pv = flows.amounts[idx] * df;
        kahan_add(&mut price, &mut price_c, pv);
        let dp_term = -pv * (exponent / freq) * inv_base;
        kahan_add(&mut derivative, &mut derivative_c, dp_term);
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
    let mut dcf_out = Vec::with_capacity(flows.len());

    let inv_base = 1.0 / base;
    let inv_base2 = inv_base * inv_base;

    for idx in 0..flows.len() {
        let p_exp = flows.exponents[idx];
        let df = libm::pow(base, -p_exp);
        let pv = flows.amounts[idx] * df;

        kahan_add(&mut p_sum, &mut p_c, pv);

        let dp_term = -pv * (p_exp / freq) * inv_base;
        kahan_add(&mut dp_sum, &mut dp_c, dp_term);

        let d2p_term = pv * (p_exp * (p_exp + 1.0) / (freq * freq)) * inv_base2;
        kahan_add(&mut d2p_sum, &mut d2p_c, d2p_term);

        dcf_out.push((df, pv));
    }

    Ok(YieldEval {
        price: p_sum,
        dp_dy: dp_sum,
        d2p_dy2: d2p_sum,
        cash_flows: dcf_out,
    })
}

fn compute_macaulay_duration_from_pvs(
    flows: &FlowSeries,
    cash_flows: &[(f64, f64)],
    freq: f64,
    dirty_price: f64,
) -> f64 {
    if dirty_price.abs() <= 1e-12 {
        return 0.0;
    }
    let mut num = 0.0_f64;
    let mut c = 0.0_f64;
    for idx in 0..flows.len() {
        let exponent = flows.exponents[idx];
        let pv = cash_flows[idx].1;
        let t_years = exponent / freq;
        kahan_add(&mut num, &mut c, t_years * pv);
    }
    num / dirty_price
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
    lo: f64,
    hi: f64,
    initial_guess: f64,
    tol: f64,
    max_iter: usize,
    mut eval: F,
    context: &str,
) -> Result<f64, EngineError>
where
    F: FnMut(f64) -> Result<(f64, f64), EngineError>,
{
    let mut a = lo;
    let mut b = hi;
    let (mut fa, _) = eval(a)?;
    let (mut fb, _) = eval(b)?;

    if fa.abs() <= tol {
        return Ok(a);
    }
    if fb.abs() <= tol {
        return Ok(b);
    }
    if fa * fb > 0.0 {
        return Err(EngineError::SolverConvergenceFailed {
            context: context.to_string(),
            reason: format!("root not bracketed in [{lo}, {hi}] (f(lo)={fa}, f(hi)={fb})"),
        });
    }

    if fa < 0.0 {
        // Ensure f(a) > 0 and f(b) < 0 when monotonic decreasing, or simply maintain fa * fb <= 0.
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }

    let mut x = if initial_guess > a.min(b) && initial_guess < a.max(b) {
        initial_guess
    } else {
        0.5 * (a + b)
    };
    let (mut fx, mut dfx) = eval(x)?;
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
