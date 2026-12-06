use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::EngineError;
use crate::pricing::{BondValuation, PreciseValuation};

/// Pricing and sensitivity inputs passed from the deterministic bond pricer into a `DemandModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandEvaluationContext {
    pub clean_price_pct: f64,
    pub dirty_price_pct: f64,
    pub ytm: f64,
    pub modified_duration: f64,
    pub z_spread_bps: Option<f64>,
    pub benchmark_spread_bps: Option<f64>,
    pub fair_value_ytm: Option<f64>,
    pub fair_value_clean_price_pct: Option<f64>,
}

impl DemandEvaluationContext {
    pub fn from_valuation(val: &BondValuation) -> Self {
        Self {
            clean_price_pct: val.clean_price_pct.to_f64().unwrap_or(0.0),
            dirty_price_pct: val.dirty_price_pct.to_f64().unwrap_or(0.0),
            ytm: val.ytm,
            modified_duration: val.modified_duration,
            z_spread_bps: val.z_spread_bps,
            benchmark_spread_bps: val.benchmark_spread_bps,
            fair_value_ytm: val.fair_value_ytm,
            fair_value_clean_price_pct: val.fair_value_clean_price_pct.and_then(|d| d.to_f64()),
        }
    }

    pub(crate) fn from_precise(val: &PreciseValuation) -> Self {
        Self {
            clean_price_pct: val.clean_price_pct,
            dirty_price_pct: val.dirty_price_pct,
            ytm: val.valuation.ytm,
            modified_duration: val.valuation.modified_duration,
            z_spread_bps: val.valuation.z_spread_bps,
            benchmark_spread_bps: val.valuation.benchmark_spread_bps,
            fair_value_ytm: val.valuation.fair_value_ytm,
            fair_value_clean_price_pct: val.fair_value_clean_price_pct,
        }
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        for (name, value) in [
            ("clean_price_pct", self.clean_price_pct),
            ("dirty_price_pct", self.dirty_price_pct),
            ("ytm", self.ytm),
            ("modified_duration", self.modified_duration),
        ] {
            if !value.is_finite() {
                return Err(EngineError::InvalidDemandModel(format!(
                    "{name} must be finite"
                )));
            }
        }
        for (name, value) in [
            ("z_spread_bps", self.z_spread_bps),
            ("benchmark_spread_bps", self.benchmark_spread_bps),
            ("fair_value_ytm", self.fair_value_ytm),
            (
                "fair_value_clean_price_pct",
                self.fair_value_clean_price_pct,
            ),
        ] {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(EngineError::InvalidDemandModel(format!(
                    "{name} must be finite when supplied"
                )));
            }
        }
        Ok(())
    }
}

/// Demand volume broken down by investor segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentDemand {
    pub segment: String,
    pub demand_notional: Decimal,
}

/// Output of evaluating a `DemandModel` at one candidate offering point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandEstimate {
    pub expected_demand_notional: Decimal,
    pub segment_breakdown: Vec<SegmentDemand>,
    /// Point price elasticity of demand: `(P / Q) * (dQ / dP) <= 0`.
    pub price_elasticity: f64,
    /// Relative change in demand per +1 bps increase in yield: `(1 / Q) * (dQ / dy) * 1e-4 >= 0`.
    pub yield_semi_elasticity_per_bp: f64,
    /// Marginal slope `dQ / dP` (change in notional demand per +1.00 clean price point).
    pub marginal_dq_dp: f64,
}

/// Investor segment parameters for bounded logistic primary-market demand modeling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvestorSegmentConfig {
    pub name: String,
    pub max_capacity_notional: Decimal,
    /// Indifference point in bps: either concession over fair-value yield (`use_concession_over_fair_value = true`)
    /// or absolute offering YTM in bps (e.g., `745.0` for 7.45%).
    pub midpoint_bps: f64,
    /// Logistic steepness `k_s > 0` in reciprocal bps (`1 / bps`).
    pub steepness_per_bp: f64,
}

/// Individual investor limit order in an empirical primary-market book.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InvestorBid {
    pub investor_id: String,
    pub segment: String,
    /// Minimum required offering yield (e.g. `0.0745` for 7.45%), or max clean price if `limit_clean_price_pct` is set.
    #[serde(default)]
    pub limit_yield: Option<f64>,
    #[serde(default)]
    pub limit_clean_price_pct: Option<Decimal>,
    pub quantity_notional: Decimal,
}

/// Explicit, inspectable demand-model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model_type", rename_all = "snake_case")]
pub enum DemandModelConfig {
    IsoelasticPrice {
        reference_price_pct: f64,
        reference_demand_notional: Decimal,
        /// Negative constant price elasticity (`epsilon_p < 0`).
        price_elasticity: f64,
        #[serde(default)]
        max_demand_cap_notional: Option<Decimal>,
    },
    LogisticSpread {
        #[serde(default = "default_use_concession")]
        use_concession_over_fair_value: bool,
        segments: Vec<InvestorSegmentConfig>,
    },
    EmpiricalOrderBook {
        bids: Vec<InvestorBid>,
        /// Optional logistic kernel bandwidth (bps) for smooth local elasticity; `0.0` uses exact step aggregation.
        #[serde(default = "default_smoothing_bps")]
        smoothing_bandwidth_bps: f64,
    },
}

fn default_use_concession() -> bool {
    true
}

fn default_smoothing_bps() -> f64 {
    2.5
}

/// Rounded public demand output paired with its unrounded aggregate quantity for internal analytics.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct PreciseDemandEstimate {
    pub(crate) estimate: DemandEstimate,
    pub(crate) expected_demand_notional: f64,
}

/// Modular trait decoupling demand assumptions and calibration from pricing and optimization.
pub trait DemandModel: Send + Sync {
    fn model_name(&self) -> &'static str;
    fn assumptions_json(&self) -> serde_json::Value;
    fn validate(&self) -> Result<(), EngineError>;
    fn evaluate(&self, ctx: &DemandEvaluationContext) -> Result<DemandEstimate, EngineError>;

    /// Preserves unrounded demand for internal finite differences and clearing calculations.
    #[doc(hidden)]
    fn evaluate_precise(
        &self,
        ctx: &DemandEvaluationContext,
    ) -> Result<PreciseDemandEstimate, EngineError> {
        let estimate = self.evaluate(ctx)?;
        let expected_demand_notional =
            estimate.expected_demand_notional.to_f64().ok_or_else(|| {
                EngineError::InvalidDemandModel(
                    "expected demand cannot be represented as f64".to_string(),
                )
            })?;
        Ok(PreciseDemandEstimate {
            estimate,
            expected_demand_notional,
        })
    }
}

impl DemandModelConfig {
    /// Instantiates a validated boxed `DemandModel` trait object.
    pub fn build_model(&self) -> Result<Box<dyn DemandModel>, EngineError> {
        let model: Box<dyn DemandModel> = match self {
            Self::IsoelasticPrice {
                reference_price_pct,
                reference_demand_notional,
                price_elasticity,
                max_demand_cap_notional,
            } => Box::new(IsoelasticPriceModel {
                reference_price_pct: *reference_price_pct,
                reference_demand_notional: *reference_demand_notional,
                price_elasticity: *price_elasticity,
                max_demand_cap_notional: *max_demand_cap_notional,
            }),
            Self::LogisticSpread {
                use_concession_over_fair_value,
                segments,
            } => Box::new(LogisticSpreadModel {
                use_concession_over_fair_value: *use_concession_over_fair_value,
                segments: segments.clone(),
            }),
            Self::EmpiricalOrderBook {
                bids,
                smoothing_bandwidth_bps,
            } => Box::new(EmpiricalOrderBookModel {
                bids: bids.clone(),
                smoothing_bandwidth_bps: *smoothing_bandwidth_bps,
            }),
        };
        model.validate()?;
        Ok(model)
    }
}

/// Constant-elasticity demand curve: `Q(P) = Q0 * (P / P0)^epsilon_p` with `epsilon_p < 0`.
#[derive(Debug, Clone)]
pub struct IsoelasticPriceModel {
    pub reference_price_pct: f64,
    pub reference_demand_notional: Decimal,
    pub price_elasticity: f64,
    pub max_demand_cap_notional: Option<Decimal>,
}

impl DemandModel for IsoelasticPriceModel {
    fn model_name(&self) -> &'static str {
        "isoelastic_price"
    }

    fn assumptions_json(&self) -> serde_json::Value {
        json!({
            "model": self.model_name(),
            "reference_price_pct": self.reference_price_pct,
            "reference_demand_notional": self.reference_demand_notional,
            "price_elasticity": self.price_elasticity,
            "max_demand_cap_notional": self.max_demand_cap_notional,
            "law_of_demand": "Q(P) = Q0 * (P / P0)^epsilon_p"
        })
    }

    fn validate(&self) -> Result<(), EngineError> {
        if !self.reference_price_pct.is_finite() || self.reference_price_pct <= 0.0 {
            return Err(EngineError::InvalidDemandModel(
                "reference_price_pct must be > 0".to_string(),
            ));
        }
        if self.reference_demand_notional <= Decimal::ZERO {
            return Err(EngineError::InvalidDemandModel(
                "reference_demand_notional must be > 0".to_string(),
            ));
        }
        if !self.price_elasticity.is_finite() || self.price_elasticity >= 0.0 {
            return Err(EngineError::InvalidDemandModel(format!(
                "price_elasticity must be strictly negative (< 0), got {}",
                self.price_elasticity
            )));
        }
        if let Some(cap) = self.max_demand_cap_notional {
            if cap <= Decimal::ZERO {
                return Err(EngineError::InvalidDemandModel(
                    "max_demand_cap_notional must be > 0".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn evaluate(&self, ctx: &DemandEvaluationContext) -> Result<DemandEstimate, EngineError> {
        self.evaluate_precise(ctx).map(|result| result.estimate)
    }

    fn evaluate_precise(
        &self,
        ctx: &DemandEvaluationContext,
    ) -> Result<PreciseDemandEstimate, EngineError> {
        ctx.validate()?;
        if !ctx.clean_price_pct.is_finite() || ctx.clean_price_pct <= 0.0 {
            return Err(EngineError::InvalidDemandModel(format!(
                "clean_price_pct must be positive finite, got {}",
                ctx.clean_price_pct
            )));
        }
        let q0 = self.reference_demand_notional.to_f64().unwrap_or(0.0);
        let uncapped = q0
            * libm::pow(
                ctx.clean_price_pct / self.reference_price_pct,
                self.price_elasticity,
            );

        let cap_f64 = self
            .max_demand_cap_notional
            .and_then(|c| c.to_f64())
            .unwrap_or(f64::INFINITY);
        let is_capped = uncapped >= cap_f64;
        let q = uncapped.min(cap_f64);

        let (dq_dp, eps_p, yield_semi) = if is_capped || q <= 1e-12 {
            (0.0, 0.0, 0.0)
        } else {
            let dq_dp = self.price_elasticity * q / ctx.clean_price_pct;
            // dP_clean / dy = dP_dirty / dy = -modified_duration * dirty_price_pct
            let dp_dy_bps = -ctx.modified_duration * ctx.dirty_price_pct * 1e-4;
            let dq_dy_bps = dq_dp * dp_dy_bps;
            (dq_dp, self.price_elasticity, dq_dy_bps / q)
        };

        let q_dec = decimal_demand(q)?;
        Ok(PreciseDemandEstimate {
            estimate: DemandEstimate {
                expected_demand_notional: q_dec,
                segment_breakdown: vec![SegmentDemand {
                    segment: "AggregateBook".to_string(),
                    demand_notional: q_dec,
                }],
                price_elasticity: eps_p,
                yield_semi_elasticity_per_bp: yield_semi,
                marginal_dq_dp: dq_dp,
            },
            expected_demand_notional: q,
        })
    }
}

/// Multi-segment capacity-constrained logistic demand curve over offering yield / new-issue concession.
#[derive(Debug, Clone)]
pub struct LogisticSpreadModel {
    pub use_concession_over_fair_value: bool,
    pub segments: Vec<InvestorSegmentConfig>,
}

impl DemandModel for LogisticSpreadModel {
    fn model_name(&self) -> &'static str {
        "logistic_spread"
    }

    fn assumptions_json(&self) -> serde_json::Value {
        json!({
            "model": self.model_name(),
            "use_concession_over_fair_value": self.use_concession_over_fair_value,
            "segments": self.segments,
            "law_of_demand": "Q(y) = sum_s Qmax_s / (1 + exp(-k_s * (x_bps - midpoint_s)))"
        })
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.segments.is_empty() {
            return Err(EngineError::InvalidDemandModel(
                "logistic_spread requires at least one investor segment".to_string(),
            ));
        }
        for seg in &self.segments {
            if seg.max_capacity_notional <= Decimal::ZERO {
                return Err(EngineError::InvalidDemandModel(format!(
                    "segment '{}' max_capacity_notional must be > 0",
                    seg.name
                )));
            }
            if !seg.midpoint_bps.is_finite() {
                return Err(EngineError::InvalidDemandModel(format!(
                    "segment '{}' midpoint_bps must be finite",
                    seg.name
                )));
            }
            if !seg.steepness_per_bp.is_finite() || seg.steepness_per_bp <= 0.0 {
                return Err(EngineError::InvalidDemandModel(format!(
                    "segment '{}' steepness_per_bp must be > 0",
                    seg.name
                )));
            }
        }
        Ok(())
    }

    fn evaluate(&self, ctx: &DemandEvaluationContext) -> Result<DemandEstimate, EngineError> {
        self.evaluate_precise(ctx).map(|result| result.estimate)
    }

    fn evaluate_precise(
        &self,
        ctx: &DemandEvaluationContext,
    ) -> Result<PreciseDemandEstimate, EngineError> {
        ctx.validate()?;
        let x_bps = if self.use_concession_over_fair_value {
            let fair_y = ctx.fair_value_ytm.ok_or_else(|| {
                EngineError::InvalidDemandModel(
                    "use_concession_over_fair_value=true requires a benchmark curve on the bond to compute fair_value_ytm".to_string(),
                )
            })?;
            (ctx.ytm - fair_y) * 10_000.0
        } else {
            ctx.ytm * 10_000.0
        };

        let mut total_q = 0.0_f64;
        let mut total_dq_dx = 0.0_f64;
        let mut breakdown = Vec::with_capacity(self.segments.len());

        for seg in &self.segments {
            let cap = seg.max_capacity_notional.to_f64().unwrap_or(0.0);
            let u = seg.steepness_per_bp * (x_bps - seg.midpoint_bps);
            let s = stable_sigmoid(u);
            let q_s = cap * s;
            let dq_dx_s = cap * seg.steepness_per_bp * s * (1.0 - s);
            total_q += q_s;
            total_dq_dx += dq_dx_s;
            breakdown.push(SegmentDemand {
                segment: seg.name.clone(),
                demand_notional: decimal_demand(q_s)?,
            });
        }

        let (dq_dp, eps_p, yield_semi) = if total_q > 1e-12 {
            // dP_clean / dx_bps = dP_dirty / dx_bps = -modified_duration * dirty_price_pct * 1e-4
            let dp_dx_bps = -ctx.modified_duration * ctx.dirty_price_pct * 1e-4;
            let dq_dp = if dp_dx_bps.abs() > 1e-15 {
                total_dq_dx / dp_dx_bps
            } else {
                0.0
            };
            let eps_p = dq_dp * ctx.clean_price_pct / total_q;
            let yield_semi = total_dq_dx / total_q;
            (dq_dp, eps_p, yield_semi)
        } else {
            (0.0, 0.0, 0.0)
        };

        Ok(PreciseDemandEstimate {
            estimate: DemandEstimate {
                expected_demand_notional: decimal_demand(total_q)?,
                segment_breakdown: breakdown,
                price_elasticity: eps_p,
                yield_semi_elasticity_per_bp: yield_semi,
                marginal_dq_dp: dq_dp,
            },
            expected_demand_notional: total_q,
        })
    }
}

/// Empirical demand curve constructed directly from investor limit orders.
#[derive(Debug, Clone)]
pub struct EmpiricalOrderBookModel {
    pub bids: Vec<InvestorBid>,
    pub smoothing_bandwidth_bps: f64,
}

impl DemandModel for EmpiricalOrderBookModel {
    fn model_name(&self) -> &'static str {
        "empirical_order_book"
    }

    fn assumptions_json(&self) -> serde_json::Value {
        json!({
            "model": self.model_name(),
            "num_bids": self.bids.len(),
            "smoothing_bandwidth_bps": self.smoothing_bandwidth_bps,
            "interpretation": "Investor bids activate when offering yield >= limit_yield (or clean_price <= limit_clean_price_pct)"
        })
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.bids.is_empty() {
            return Err(EngineError::InvalidDemandModel(
                "empirical_order_book requires at least one bid".to_string(),
            ));
        }
        if !self.smoothing_bandwidth_bps.is_finite() || self.smoothing_bandwidth_bps < 0.0 {
            return Err(EngineError::InvalidDemandModel(
                "smoothing_bandwidth_bps must be non-negative".to_string(),
            ));
        }
        for bid in &self.bids {
            if bid.quantity_notional <= Decimal::ZERO {
                return Err(EngineError::InvalidDemandModel(format!(
                    "bid '{}' quantity_notional must be > 0",
                    bid.investor_id
                )));
            }
            match (bid.limit_yield, bid.limit_clean_price_pct) {
                (Some(limit_yield), None) => {
                    if !limit_yield.is_finite() {
                        return Err(EngineError::InvalidDemandModel(format!(
                            "bid '{}' limit_yield must be finite",
                            bid.investor_id
                        )));
                    }
                }
                (None, Some(limit_price)) => {
                    if limit_price <= Decimal::ZERO {
                        return Err(EngineError::InvalidDemandModel(format!(
                            "bid '{}' limit_clean_price_pct must be > 0",
                            bid.investor_id
                        )));
                    }
                }
                _ => {
                    return Err(EngineError::InvalidDemandModel(format!(
                        "bid '{}' must specify exactly one of limit_yield or limit_clean_price_pct",
                        bid.investor_id
                    )));
                }
            }
        }
        Ok(())
    }

    fn evaluate(&self, ctx: &DemandEvaluationContext) -> Result<DemandEstimate, EngineError> {
        self.evaluate_precise(ctx).map(|result| result.estimate)
    }

    fn evaluate_precise(
        &self,
        ctx: &DemandEvaluationContext,
    ) -> Result<PreciseDemandEstimate, EngineError> {
        ctx.validate()?;
        let mut by_segment: std::collections::BTreeMap<String, f64> =
            std::collections::BTreeMap::new();
        let mut total_q = 0.0_f64;
        let mut total_dq_dy_bps = 0.0_f64;
        let mut total_dq_dp_direct = 0.0_f64;

        let y_bps = ctx.ytm * 10_000.0;
        let h_bps = self.smoothing_bandwidth_bps;
        let dp_dy_bps = -ctx.modified_duration * ctx.dirty_price_pct * 1e-4;

        for bid in &self.bids {
            let qty = bid.quantity_notional.to_f64().unwrap_or(0.0);
            let (weight, d_weight_dy_bps, d_weight_dp) = if let Some(lim_y) = bid.limit_yield {
                let lim_bps = lim_y * 10_000.0;
                if h_bps == 0.0 {
                    let active = if y_bps >= lim_bps { 1.0 } else { 0.0 };
                    (active, 0.0, 0.0)
                } else {
                    let s = stable_sigmoid((y_bps - lim_bps) / h_bps);
                    let ds_dy = s * (1.0 - s) / h_bps;
                    (s, ds_dy, 0.0)
                }
            } else {
                let lim_p = bid
                    .limit_clean_price_pct
                    .expect("validated limit exists")
                    .to_f64()
                    .unwrap_or(0.0);
                if h_bps == 0.0 {
                    let active = if ctx.clean_price_pct <= lim_p {
                        1.0
                    } else {
                        0.0
                    };
                    (active, 0.0, 0.0)
                } else {
                    // Convert bps bandwidth into price bandwidth using local DV01 slope.
                    let h_p = (h_bps * dp_dy_bps.abs()).max(1e-4);
                    let s = stable_sigmoid((lim_p - ctx.clean_price_pct) / h_p);
                    let ds_dp = -s * (1.0 - s) / h_p;
                    (s, 0.0, ds_dp)
                }
            };

            let q_contrib = qty * weight;
            total_q += q_contrib;
            total_dq_dy_bps += qty * d_weight_dy_bps;
            total_dq_dp_direct += qty * d_weight_dp;
            *by_segment.entry(bid.segment.clone()).or_insert(0.0) += q_contrib;
        }

        let dq_dp_from_y = if dp_dy_bps.abs() > 1e-15 {
            total_dq_dy_bps / dp_dy_bps
        } else {
            0.0
        };
        let dq_dp = dq_dp_from_y + total_dq_dp_direct;
        let dq_dy_bps = total_dq_dy_bps + total_dq_dp_direct * dp_dy_bps;

        let (eps_p, yield_semi) = if total_q > 1e-12 {
            (dq_dp * ctx.clean_price_pct / total_q, dq_dy_bps / total_q)
        } else {
            (0.0, 0.0)
        };

        let mut breakdown = Vec::with_capacity(by_segment.len());
        for (seg, val) in by_segment {
            breakdown.push(SegmentDemand {
                segment: seg,
                demand_notional: decimal_demand(val)?,
            });
        }

        Ok(PreciseDemandEstimate {
            estimate: DemandEstimate {
                expected_demand_notional: decimal_demand(total_q)?,
                segment_breakdown: breakdown,
                price_elasticity: eps_p,
                yield_semi_elasticity_per_bp: yield_semi,
                marginal_dq_dp: dq_dp,
            },
            expected_demand_notional: total_q,
        })
    }
}

#[inline]
pub(crate) fn stable_sigmoid(u: f64) -> f64 {
    if u >= 0.0 {
        let z = libm::exp(-u);
        1.0 / (1.0 + z)
    } else {
        let z = libm::exp(u);
        z / (1.0 + z)
    }
}

fn decimal_demand(val: f64) -> Result<Decimal, EngineError> {
    Decimal::from_f64_retain(val.max(0.0))
        .map(|d| d.round_dp(4))
        .ok_or_else(|| {
            EngineError::InvalidDemandModel(format!("demand {val} outside Decimal bounds"))
        })
}
