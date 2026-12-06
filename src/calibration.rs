use std::collections::BTreeMap;

use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::bond::BondTermSheet;
use crate::curve::MarketSnapshot;
use crate::elasticity::{stable_sigmoid, DemandModelConfig, InvestorBid, InvestorSegmentConfig};
use crate::error::EngineError;
use crate::pricing::{PricingEngine, PricingInput};

/// Supported target parametric model family when calibrating from bids or observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationTarget {
    IsoelasticPrice,
    #[default]
    LogisticSpread,
}

/// One observed `(yield/price, demand)` point used for direct calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandObservation {
    pub clean_price_pct: f64,
    pub ytm: f64,
    pub observed_demand_notional: Decimal,
    #[serde(default)]
    pub segment: Option<String>,
}

/// Deterministic synthetic primary-book generator configuration (zero hidden randomness).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntheticBookSpec {
    pub seed: u64,
    pub num_investors: usize,
    pub use_concession_over_fair_value: bool,
    pub segments: Vec<InvestorSegmentConfig>,
    #[serde(default = "default_bid_dispersion_bps")]
    pub threshold_jitter_bps: f64,
}

fn default_bid_dispersion_bps() -> f64 {
    3.0
}

/// Calibration diagnostics returned alongside the fitted `DemandModelConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedDemandReport {
    pub target_family: CalibrationTarget,
    pub num_observations: usize,
    pub r_squared: f64,
    pub rmse_notional: f64,
    pub mae_notional: f64,
    pub max_abs_error_notional: f64,
    pub fitted_model: DemandModelConfig,
}

/// Deterministic SplitMix64 PRNG so synthetic demand generation is bit-reproducible across platforms.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`.
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1_u64 << 53) as f64)
    }
}

/// Generates a reproducible synthetic investor order book from explicit segment priors.
/// For each investor drawn from segment `s`, their limit yield threshold is sampled from
/// the segment's exact logistic cumulative distribution `x_mid + ln(u / (1 - u)) / k_s`,
/// so the expected aggregate book recovers `LogisticSpreadModel` analytically!
pub fn generate_synthetic_order_book(
    spec: &SyntheticBookSpec,
    fair_value_ytm: Option<f64>,
) -> Result<Vec<InvestorBid>, EngineError> {
    if spec.segments.is_empty() || spec.num_investors == 0 {
        return Err(EngineError::CalibrationFailed(
            "synthetic book requires >= 1 segment and num_investors > 0".to_string(),
        ));
    }
    if spec.use_concession_over_fair_value && fair_value_ytm.is_none() {
        return Err(EngineError::CalibrationFailed(
            "use_concession_over_fair_value=true requires a benchmark fair_value_ytm".to_string(),
        ));
    }

    let total_cap: f64 = spec
        .segments
        .iter()
        .map(|s| s.max_capacity_notional.to_f64().unwrap_or(0.0))
        .sum();
    if total_cap <= 0.0 {
        return Err(EngineError::CalibrationFailed(
            "total segment capacity must be > 0".to_string(),
        ));
    }

    let mut rng = SplitMix64::new(spec.seed);
    let mut bids = Vec::with_capacity(spec.num_investors);

    // Allocate investors proportionally to segment capacity, guaranteeing >= 1 per segment if possible.
    let mut counts: Vec<usize> = spec
        .segments
        .iter()
        .map(|s| {
            let share = s.max_capacity_notional.to_f64().unwrap_or(0.0) / total_cap;
            ((share * spec.num_investors as f64).round() as usize).max(1)
        })
        .collect();
    let sum_counts: usize = counts.iter().sum();
    if sum_counts != spec.num_investors {
        if let Some(first) = counts.first_mut() {
            if sum_counts > spec.num_investors {
                *first = first.saturating_sub(sum_counts - spec.num_investors).max(1);
            } else {
                *first += spec.num_investors - sum_counts;
            }
        }
    }

    let base_y_bps = fair_value_ytm.unwrap_or(0.0) * 10_000.0;
    let mut id_counter = 1_usize;

    for (seg, &n_seg) in spec.segments.iter().zip(counts.iter()) {
        let seg_cap = seg.max_capacity_notional.to_f64().unwrap_or(0.0);
        let per_inv_qty = seg_cap / (n_seg as f64);

        for idx in 0..n_seg {
            // Stratified quantile + small deterministic jitter reduces Monte-Carlo noise cleanly.
            let stratum = (idx as f64 + 0.1 + 0.8 * rng.next_unit()) / (n_seg as f64);
            let p = stratum.clamp(1e-4, 1.0 - 1e-4);
            let logit = libm::log(p / (1.0 - p));
            let jitter = (rng.next_unit() - 0.5) * 2.0 * spec.threshold_jitter_bps;
            let x_bps = seg.midpoint_bps + logit / seg.steepness_per_bp + jitter;
            let limit_y = if spec.use_concession_over_fair_value {
                (base_y_bps + x_bps) * 1e-4
            } else {
                x_bps * 1e-4
            };
            let qty_dec = Decimal::from_f64_retain(per_inv_qty)
                .map(|d| d.round_dp(4))
                .unwrap_or(Decimal::ZERO);

            bids.push(InvestorBid {
                investor_id: format!("INV-{id_counter:04}"),
                segment: seg.name.clone(),
                limit_yield: Some(limit_y),
                limit_clean_price_pct: None,
                quantity_notional: qty_dec,
            });
            id_counter += 1;
        }
    }

    Ok(bids)
}

/// Converts discrete investor bids into exact cumulative demand observations along the yield grid.
pub fn bids_to_observations(
    bids: &[InvestorBid],
    bond: &BondTermSheet,
    market: &MarketSnapshot,
    pricer: &PricingEngine,
    settlement_date: Option<chrono::NaiveDate>,
) -> Result<Vec<DemandObservation>, EngineError> {
    if bids.is_empty() {
        return Err(EngineError::CalibrationFailed(
            "cannot build observations from empty bid list".to_string(),
        ));
    }

    // Resolve the schedule once for all price-limit bids and observation-grid yields.
    let prepared = pricer.prepare_bond(bond, settlement_date, market)?;

    // Resolve each bid's exact threshold yield.
    let mut resolved_bids: Vec<(f64, String, f64)> = Vec::with_capacity(bids.len());
    for bid in bids {
        let y = if let Some(ly) = bid.limit_yield {
            ly
        } else if let Some(lp) = bid.limit_clean_price_pct {
            pricer
                .price_prepared(&prepared, &PricingInput::CleanPricePct(lp), market)?
                .valuation
                .ytm
        } else {
            return Err(EngineError::CalibrationFailed(format!(
                "bid '{}' lacks both limit_yield and limit_clean_price_pct",
                bid.investor_id
            )));
        };
        resolved_bids.push((
            y,
            bid.segment.clone(),
            bid.quantity_notional.to_f64().unwrap_or(0.0),
        ));
    }

    // Build sorted unique evaluation yields spanning the empirical order book.
    let mut yields: Vec<f64> = resolved_bids.iter().map(|b| b.0).collect();
    yields.sort_by(f64::total_cmp);
    let min_y = yields[0] - 0.0005;
    let max_y = yields[yields.len() - 1] + 0.0005;
    let num_grid = 40_usize.min(yields.len().max(12));
    let mut eval_yields = Vec::with_capacity(num_grid);
    for i in 0..num_grid {
        let frac = (i as f64) / ((num_grid - 1).max(1) as f64);
        eval_yields.push(min_y + frac * (max_y - min_y));
    }

    let quotes: Vec<PricingInput> = eval_yields
        .into_iter()
        .map(PricingInput::YieldToMaturity)
        .collect();
    let vals = pricer.price_prepared_batch(&prepared, &quotes, market)?;

    let mut obs = Vec::with_capacity(vals.len());
    for val in vals {
        let q: f64 = resolved_bids
            .iter()
            .filter(|(by, _, _)| *by <= val.valuation.ytm + 1e-12)
            .map(|(_, _, qty)| *qty)
            .sum();
        obs.push(DemandObservation {
            clean_price_pct: val.clean_price_pct,
            ytm: val.valuation.ytm,
            observed_demand_notional: Decimal::from_f64_retain(q)
                .map(|d| d.round_dp(4))
                .unwrap_or(Decimal::ZERO),
            segment: None,
        });
    }

    Ok(obs)
}

/// Options controlling bid-to-demand-model calibration.
#[derive(Debug, Clone, Copy, Default)]
pub struct CalibrationParams {
    pub settlement_date: Option<chrono::NaiveDate>,
    pub target: CalibrationTarget,
    pub use_concession_over_fair_value: bool,
    pub fair_value_ytm: Option<f64>,
}

/// Calibrates an explicit `DemandModelConfig` from supplied bids, fitting either
/// `IsoelasticPrice` (log-log OLS) or `LogisticSpread` (segment-wise/aggregate Levenberg-Marquardt).
pub fn calibrate_from_bids(
    bids: &[InvestorBid],
    bond: &BondTermSheet,
    market: &MarketSnapshot,
    pricer: &PricingEngine,
    params: &CalibrationParams,
) -> Result<CalibratedDemandReport, EngineError> {
    let agg_obs = bids_to_observations(bids, bond, market, pricer, params.settlement_date)?;
    if params.target == CalibrationTarget::IsoelasticPrice {
        return calibrate_from_observations(
            &agg_obs,
            CalibrationTarget::IsoelasticPrice,
            false,
            params.fair_value_ytm,
        );
    }

    // Group bids by segment and fit per-segment logistic parameters deterministically!
    let mut seg_map: BTreeMap<String, Vec<InvestorBid>> = BTreeMap::new();
    for b in bids {
        seg_map
            .entry(b.segment.clone())
            .or_default()
            .push(b.clone());
    }

    let mut fitted_segments = Vec::with_capacity(seg_map.len());
    for (seg_name, seg_bids) in &seg_map {
        let seg_obs = bids_to_observations(seg_bids, bond, market, pricer, params.settlement_date)?;
        let seg_cfg = fit_single_logistic_segment(
            seg_name,
            &seg_obs,
            params.use_concession_over_fair_value,
            params.fair_value_ytm,
        )?;
        fitted_segments.push(seg_cfg);
    }

    let model_cfg = DemandModelConfig::LogisticSpread {
        use_concession_over_fair_value: params.use_concession_over_fair_value,
        segments: fitted_segments,
    };
    score_calibrated_model(&agg_obs, params.target, model_cfg, params.fair_value_ytm)
}

/// Calibrates a parametric demand model directly from `(clean_price_pct, ytm, observed_demand)` points.
pub fn calibrate_from_observations(
    observations: &[DemandObservation],
    target: CalibrationTarget,
    use_concession_over_fair_value: bool,
    fair_value_ytm: Option<f64>,
) -> Result<CalibratedDemandReport, EngineError> {
    if observations.len() < 3 {
        return Err(EngineError::CalibrationFailed(
            "at least 3 observations are required for calibration".to_string(),
        ));
    }

    let model_cfg = match target {
        CalibrationTarget::IsoelasticPrice => fit_isoelastic_ols(observations)?,
        CalibrationTarget::LogisticSpread => {
            let seg = fit_single_logistic_segment(
                "CalibratedAggregate",
                observations,
                use_concession_over_fair_value,
                fair_value_ytm,
            )?;
            DemandModelConfig::LogisticSpread {
                use_concession_over_fair_value,
                segments: vec![seg],
            }
        }
    };

    score_calibrated_model(observations, target, model_cfg, fair_value_ytm)
}

fn fit_isoelastic_ols(
    observations: &[DemandObservation],
) -> Result<DemandModelConfig, EngineError> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for o in observations {
        let q = o.observed_demand_notional.to_f64().unwrap_or(0.0);
        if q > 1e-6 && o.clean_price_pct > 0.0 {
            xs.push(libm::log(o.clean_price_pct));
            ys.push(libm::log(q));
        }
    }
    if xs.len() < 2 {
        return Err(EngineError::CalibrationFailed(
            "isoelastic log-log OLS requires >= 2 positive-demand observations".to_string(),
        ));
    }

    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        sxx += (x - mx) * (x - mx);
        sxy += (x - mx) * (y - my);
    }
    if sxx <= 1e-15 {
        return Err(EngineError::CalibrationFailed(
            "zero price variance in isoelastic calibration data".to_string(),
        ));
    }

    let slope = (sxy / sxx).min(-1e-3);
    let ref_price = libm::exp(mx);
    let ref_demand = libm::exp(my);
    let ref_demand_dec = Decimal::from_f64_retain(ref_demand)
        .map(|d| d.round_dp(4))
        .ok_or_else(|| EngineError::CalibrationFailed("demand overflow".to_string()))?;

    Ok(DemandModelConfig::IsoelasticPrice {
        reference_price_pct: ref_price,
        reference_demand_notional: ref_demand_dec,
        price_elasticity: slope,
        max_demand_cap_notional: None,
    })
}

/// Fits `(Q_max, midpoint_bps, steepness_per_bp)` via deterministic Levenberg-Marquardt nonlinear least squares.
fn fit_single_logistic_segment(
    name: &str,
    observations: &[DemandObservation],
    use_concession_over_fair_value: bool,
    fair_value_ytm: Option<f64>,
) -> Result<InvestorSegmentConfig, EngineError> {
    if use_concession_over_fair_value && fair_value_ytm.is_none() {
        return Err(EngineError::CalibrationFailed(
            "use_concession_over_fair_value=true requires fair_value_ytm".to_string(),
        ));
    }
    let fair_y = fair_value_ytm.unwrap_or(0.0);

    let mut xs = Vec::with_capacity(observations.len());
    let mut ys = Vec::with_capacity(observations.len());
    for o in observations {
        let x = if use_concession_over_fair_value {
            (o.ytm - fair_y) * 10_000.0
        } else {
            o.ytm * 10_000.0
        };
        xs.push(x);
        ys.push(o.observed_demand_notional.to_f64().unwrap_or(0.0));
    }

    let max_y = ys.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let min_x = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span_x = (max_x - min_x).max(10.0);

    // Estimate initial midpoint near 50% of observed max demand.
    let mut mid_init = 0.5 * (min_x + max_x);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if y >= 0.5 * max_y {
            mid_init = x;
            break;
        }
    }

    let mut params = [max_y * 1.05, mid_init, (4.0 / span_x).clamp(0.01, 1.0)];
    let mut lambda = 1e-3_f64;

    let loss = |p: &[f64; 3]| -> f64 {
        let mut s = 0.0;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let pred = p[0] * stable_sigmoid(p[2] * (x - p[1]));
            let r = pred - y;
            s += r * r;
        }
        0.5 * s
    };

    let mut current_loss = loss(&params);
    for _ in 0..80 {
        // Compute Gauss-Newton normal matrix J^T J and gradient J^T r.
        let mut jtj = [[0.0_f64; 3]; 3];
        let mut jtr = [0.0_f64; 3];

        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - params[1];
            let sig = stable_sigmoid(params[2] * dx);
            let pred = params[0] * sig;
            let res = pred - y;
            let d_sig = sig * (1.0 - sig);

            let jac = [sig, -params[0] * params[2] * d_sig, params[0] * dx * d_sig];
            for i in 0..3 {
                jtr[i] += jac[i] * res;
                for j in 0..3 {
                    jtj[i][j] += jac[i] * jac[j];
                }
            }
        }

        // Damped normal equations: (J^T J + lambda * diag(max(diag, 1e-6))) * delta = -J^T r.
        let mut mat = jtj;
        for (i, row) in mat.iter_mut().enumerate() {
            let diag = row[i].abs().max(1e-6);
            row[i] += lambda * diag;
        }
        let rhs = [-jtr[0], -jtr[1], -jtr[2]];
        if let Some(delta) = solve_3x3(mat, rhs) {
            let cand = [
                (params[0] + delta[0]).clamp(max_y * 0.5, max_y * 3.0),
                (params[1] + delta[1]).clamp(min_x - span_x, max_x + span_x),
                (params[2] + delta[2]).clamp(0.002, 5.0),
            ];
            let cand_loss = loss(&cand);
            if cand_loss < current_loss {
                let rel_impr = (current_loss - cand_loss) / (current_loss + 1e-12);
                params = cand;
                current_loss = cand_loss;
                lambda = (lambda * 0.3).max(1e-9);
                if rel_impr < 1e-10 {
                    break;
                }
            } else {
                lambda = (lambda * 5.0).min(1e6);
            }
        } else {
            lambda = (lambda * 10.0).min(1e6);
        }
    }

    let cap_dec = Decimal::from_f64_retain(params[0])
        .map(|d| d.round_dp(4))
        .ok_or_else(|| EngineError::CalibrationFailed("capacity overflow".to_string()))?;

    Ok(InvestorSegmentConfig {
        name: name.to_string(),
        max_capacity_notional: cap_dec,
        midpoint_bps: params[1],
        steepness_per_bp: params[2],
    })
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut max_val = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > max_val {
                max_val = r_vals[col].abs();
                piv = row;
            }
        }
        if max_val < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);

        let pivot_row = a[col];
        let pivot_b = b[col];
        for (row_a, row_b) in a.iter_mut().zip(b.iter_mut()).skip(col + 1) {
            let factor = row_a[col] / pivot_row[col];
            for (dst, &src) in row_a[col..].iter_mut().zip(pivot_row[col..].iter()) {
                *dst -= factor * src;
            }
            *row_b -= factor * pivot_b;
        }
    }

    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for (a_ij, &x_j) in a[i][(i + 1)..].iter().zip(x[(i + 1)..].iter()) {
            sum -= a_ij * x_j;
        }
        x[i] = sum / a[i][i];
    }
    Some(x)
}

fn score_calibrated_model(
    observations: &[DemandObservation],
    target: CalibrationTarget,
    model_cfg: DemandModelConfig,
    fair_value_ytm: Option<f64>,
) -> Result<CalibratedDemandReport, EngineError> {
    let model = model_cfg.build_model()?;
    let mut sse = 0.0_f64;
    let mut sae = 0.0_f64;
    let mut max_err = 0.0_f64;
    let actuals: Vec<f64> = observations
        .iter()
        .map(|o| o.observed_demand_notional.to_f64().unwrap_or(0.0))
        .collect();
    let mean_y = actuals.iter().sum::<f64>() / (actuals.len() as f64);
    let mut sst = 0.0_f64;

    for (o, &actual) in observations.iter().zip(actuals.iter()) {
        let ctx = crate::elasticity::DemandEvaluationContext {
            clean_price_pct: o.clean_price_pct,
            dirty_price_pct: o.clean_price_pct,
            ytm: o.ytm,
            modified_duration: 1.0,
            z_spread_bps: None,
            benchmark_spread_bps: None,
            fair_value_ytm,
            fair_value_clean_price_pct: None,
        };
        let pred = model
            .evaluate(&ctx)?
            .expected_demand_notional
            .to_f64()
            .unwrap_or(0.0);
        let err = (pred - actual).abs();
        sse += err * err;
        sae += err;
        if err > max_err {
            max_err = err;
        }
        sst += (actual - mean_y) * (actual - mean_y);
    }

    let n = observations.len() as f64;
    let r_squared = if sst > 1e-12 { 1.0 - sse / sst } else { 1.0 };

    Ok(CalibratedDemandReport {
        target_family: target,
        num_observations: observations.len(),
        r_squared,
        rmse_notional: libm::sqrt(sse / n),
        mae_notional: sae / n,
        max_abs_error_notional: max_err,
        fitted_model: model_cfg,
    })
}
