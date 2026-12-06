use chrono::NaiveDate;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::curve::MarketSnapshot;
use crate::elasticity::{
    DemandEstimate, DemandEvaluationContext, DemandModel, DemandModelConfig, SegmentDemand,
};
use crate::error::EngineError;
use crate::pricing::{
    BondValuation, PreciseValuation, PricingEngine, PricingInput, PricingRequest,
};

/// Request for demand analytics that do not require an issuance target or clearing objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandAnalysisRequest {
    pub pricing: PricingRequest,
    pub model: DemandModelConfig,
    #[serde(default = "default_finite_difference_step_bps")]
    pub finite_difference_step_bps: f64,
    #[serde(default = "default_scenario_yield_shocks_bps")]
    pub scenario_yield_shocks_bps: Vec<f64>,
}

fn default_finite_difference_step_bps() -> f64 {
    0.25
}

fn default_scenario_yield_shocks_bps() -> Vec<f64> {
    vec![-10.0, -5.0, 5.0, 10.0]
}

/// Bond valuation and model-implied demand sensitivities at one market/quote point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandAnalysisPoint {
    pub clean_price_pct: Decimal,
    pub dirty_price_pct: Decimal,
    pub accrued_interest_pct: Decimal,
    pub ytm: f64,
    pub fair_value_ytm: Option<f64>,
    pub expected_demand_notional: Decimal,
    pub segment_breakdown: Vec<SegmentDemand>,
    pub price_elasticity: f64,
    pub yield_semi_elasticity_per_bp: f64,
    pub marginal_dq_dp: f64,
}

impl DemandAnalysisPoint {
    fn from_evaluation(
        valuation: &BondValuation,
        estimate: &DemandEstimate,
    ) -> Result<Self, EngineError> {
        for (name, value) in [
            ("price_elasticity", estimate.price_elasticity),
            (
                "yield_semi_elasticity_per_bp",
                estimate.yield_semi_elasticity_per_bp,
            ),
            ("marginal_dq_dp", estimate.marginal_dq_dp),
        ] {
            if !value.is_finite() {
                return Err(EngineError::InvalidDemandModel(format!(
                    "model produced non-finite {name}"
                )));
            }
        }

        Ok(Self {
            clean_price_pct: valuation.clean_price_pct,
            dirty_price_pct: valuation.dirty_price_pct,
            accrued_interest_pct: valuation.accrued_interest_pct,
            ytm: valuation.ytm,
            fair_value_ytm: valuation.fair_value_ytm,
            expected_demand_notional: estimate.expected_demand_notional,
            segment_breakdown: estimate.segment_breakdown.clone(),
            price_elasticity: estimate.price_elasticity,
            yield_semi_elasticity_per_bp: estimate.yield_semi_elasticity_per_bp,
            marginal_dq_dp: estimate.marginal_dq_dp,
        })
    }
}

/// One explicitly shocked yield scenario, compared with the base point using midpoint arc elasticity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandScenario {
    pub yield_shock_bps: f64,
    pub point: DemandAnalysisPoint,
    pub demand_change_notional: Decimal,
    pub demand_change_pct: Option<f64>,
    pub clean_price_change_pct: Option<f64>,
    pub arc_price_elasticity: Option<f64>,
}

/// Central finite-difference diagnostics around the base yield.
///
/// Unsmoothed empirical books are step functions, so these discrete differences can be non-zero
/// even where the reported local analytical derivative is zero. No derivative is implied at a bid
/// discontinuity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandFiniteDifferenceCheck {
    pub step_bps: f64,
    pub lower: DemandAnalysisPoint,
    pub upper: DemandAnalysisPoint,
    pub marginal_dq_dp: Option<f64>,
    pub price_elasticity: Option<f64>,
    pub yield_semi_elasticity_per_bp: Option<f64>,
    pub marginal_dq_dp_abs_error: Option<f64>,
    pub price_elasticity_abs_error: Option<f64>,
    pub yield_semi_elasticity_per_bp_abs_error: Option<f64>,
}

/// Standalone model assumptions, base analytics, scenario curve, and numerical cross-check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DemandAnalysisResult {
    pub bond_id: String,
    pub settlement_date: NaiveDate,
    pub demand_model_name: String,
    pub explicit_assumptions: serde_json::Value,
    pub base: DemandAnalysisPoint,
    pub scenarios: Vec<DemandScenario>,
    pub finite_difference_check: DemandFiniteDifferenceCheck,
}

/// Orchestrates existing deterministic pricing and demand models without book-building.
#[derive(Debug, Clone)]
pub struct DemandAnalysisService {
    pub pricer: PricingEngine,
}

#[derive(Debug, Clone)]
struct EvaluatedPoint {
    point: DemandAnalysisPoint,
    clean_price_pct: f64,
    expected_demand_notional: f64,
}

impl Default for DemandAnalysisService {
    fn default() -> Self {
        Self::new()
    }
}

impl DemandAnalysisService {
    pub fn new() -> Self {
        Self {
            pricer: PricingEngine::new(),
        }
    }

    pub fn analyze(
        &self,
        request: &DemandAnalysisRequest,
        market: &MarketSnapshot,
    ) -> Result<DemandAnalysisResult, EngineError> {
        let h_bps = request.finite_difference_step_bps;
        if !h_bps.is_finite() || h_bps <= 0.0 {
            return Err(EngineError::InvalidDemandModel(
                "finite_difference_step_bps must be finite and > 0".to_string(),
            ));
        }
        for &shock in &request.scenario_yield_shocks_bps {
            if !shock.is_finite() || shock == 0.0 {
                return Err(EngineError::InvalidDemandModel(
                    "scenario_yield_shocks_bps entries must be finite and non-zero".to_string(),
                ));
            }
        }

        let model = request.model.build_model()?;
        let prepared = self.pricer.prepare_bond(
            &request.pricing.bond,
            request.pricing.settlement_date,
            market,
        )?;
        let base_valuation =
            self.pricer
                .price_prepared(&prepared, &request.pricing.quote, market)?;
        let settlement_date = base_valuation.valuation.settlement_date;
        let base_ytm = base_valuation.valuation.ytm;
        let base = evaluate_point(&base_valuation, model.as_ref())?;

        let lower_valuation = self.pricer.price_prepared(
            &prepared,
            &PricingInput::YieldToMaturity(base_ytm - h_bps * 1e-4),
            market,
        )?;
        let upper_valuation = self.pricer.price_prepared(
            &prepared,
            &PricingInput::YieldToMaturity(base_ytm + h_bps * 1e-4),
            market,
        )?;
        let lower = evaluate_point(&lower_valuation, model.as_ref())?;
        let upper = evaluate_point(&upper_valuation, model.as_ref())?;
        let finite_difference_check = finite_difference_check(&base, &lower, &upper, h_bps)?;

        let mut scenarios = Vec::with_capacity(request.scenario_yield_shocks_bps.len());
        for &shock_bps in &request.scenario_yield_shocks_bps {
            let valuation = self.pricer.price_prepared(
                &prepared,
                &PricingInput::YieldToMaturity(base_ytm + shock_bps * 1e-4),
                market,
            )?;
            let point = evaluate_point(&valuation, model.as_ref())?;
            scenarios.push(build_scenario(&base, point, shock_bps)?);
        }

        Ok(DemandAnalysisResult {
            bond_id: request.pricing.bond.id.clone(),
            settlement_date,
            demand_model_name: model.model_name().to_string(),
            explicit_assumptions: model.assumptions_json(),
            base: base.point,
            scenarios,
            finite_difference_check,
        })
    }
}

fn evaluate_point(
    valuation: &PreciseValuation,
    model: &dyn DemandModel,
) -> Result<EvaluatedPoint, EngineError> {
    let estimate = model.evaluate_precise(&DemandEvaluationContext::from_precise(valuation))?;
    if !estimate.expected_demand_notional.is_finite() {
        return Err(EngineError::InvalidDemandModel(
            "model produced non-finite expected_demand_notional".to_string(),
        ));
    }
    let point = DemandAnalysisPoint::from_evaluation(&valuation.valuation, &estimate.estimate)?;
    Ok(EvaluatedPoint {
        point,
        clean_price_pct: valuation.clean_price_pct,
        expected_demand_notional: estimate.expected_demand_notional,
    })
}

fn build_scenario(
    base: &EvaluatedPoint,
    evaluated: EvaluatedPoint,
    yield_shock_bps: f64,
) -> Result<DemandScenario, EngineError> {
    let demand_change_notional =
        evaluated.point.expected_demand_notional - base.point.expected_demand_notional;
    let demand_change_pct = percentage_change(
        evaluated.expected_demand_notional,
        base.expected_demand_notional,
    );
    let clean_price_change_pct = percentage_change(evaluated.clean_price_pct, base.clean_price_pct);

    let q0 = base.expected_demand_notional;
    let q1 = evaluated.expected_demand_notional;
    let p0 = base.clean_price_pct;
    let p1 = evaluated.clean_price_pct;
    let price_difference = p1 - p0;
    let demand_midpoint = (q1 + q0) / 2.0;
    let price_midpoint = (p1 + p0) / 2.0;
    let arc_price_elasticity =
        if price_difference == 0.0 || demand_midpoint == 0.0 || price_midpoint == 0.0 {
            None
        } else {
            Some(((q1 - q0) / demand_midpoint) / (price_difference / price_midpoint))
        };

    Ok(DemandScenario {
        yield_shock_bps,
        point: evaluated.point,
        demand_change_notional,
        demand_change_pct,
        clean_price_change_pct,
        arc_price_elasticity,
    })
}

fn finite_difference_check(
    base: &EvaluatedPoint,
    lower: &EvaluatedPoint,
    upper: &EvaluatedPoint,
    step_bps: f64,
) -> Result<DemandFiniteDifferenceCheck, EngineError> {
    let q0 = base.expected_demand_notional;
    let q_lower = lower.expected_demand_notional;
    let q_upper = upper.expected_demand_notional;
    let p0 = base.clean_price_pct;
    let p_lower = lower.clean_price_pct;
    let p_upper = upper.clean_price_pct;

    let price_difference = p_upper - p_lower;
    let marginal_dq_dp = if price_difference == 0.0 {
        None
    } else {
        Some((q_upper - q_lower) / price_difference)
    };
    let price_elasticity = if q0 == 0.0 {
        None
    } else {
        marginal_dq_dp.map(|slope| slope * p0 / q0)
    };
    let yield_semi_elasticity_per_bp = if q0 == 0.0 {
        None
    } else {
        Some(((q_upper - q_lower) / (2.0 * step_bps)) / q0)
    };

    Ok(DemandFiniteDifferenceCheck {
        step_bps,
        lower: lower.point.clone(),
        upper: upper.point.clone(),
        marginal_dq_dp,
        price_elasticity,
        yield_semi_elasticity_per_bp,
        marginal_dq_dp_abs_error: marginal_dq_dp
            .map(|value| (value - base.point.marginal_dq_dp).abs()),
        price_elasticity_abs_error: price_elasticity
            .map(|value| (value - base.point.price_elasticity).abs()),
        yield_semi_elasticity_per_bp_abs_error: yield_semi_elasticity_per_bp
            .map(|value| (value - base.point.yield_semi_elasticity_per_bp).abs()),
    })
}

fn percentage_change(new: f64, base: f64) -> Option<f64> {
    (base != 0.0).then_some((new - base) / base)
}
