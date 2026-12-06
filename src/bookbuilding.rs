use chrono::NaiveDate;
use rayon::prelude::*;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::bond::BondTermSheet;
use crate::calibration::{
    calibrate_from_bids, generate_synthetic_order_book, CalibratedDemandReport, CalibrationParams,
    CalibrationTarget, SyntheticBookSpec,
};
use crate::curve::MarketSnapshot;
use crate::elasticity::{
    DemandEvaluationContext, DemandModel, DemandModelConfig, InvestorBid, SegmentDemand,
};
use crate::error::EngineError;
use crate::pricing::{PreciseValuation, PricingEngine, PricingInput};

/// Grid specification generating candidate offering prices, yields, or benchmark spreads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "grid_type", rename_all = "snake_case")]
pub enum CandidateGridSpec {
    YieldRange {
        min_yield: f64,
        max_yield: f64,
        step_bps: f64,
    },
    CleanPriceRange {
        min_price_pct: Decimal,
        max_price_pct: Decimal,
        step_pct: Decimal,
    },
    SpreadOverFairBpsRange {
        min_bps: f64,
        max_bps: f64,
        step_bps: f64,
    },
    ExplicitQuotes {
        quotes: Vec<PricingInput>,
    },
}

/// How investor demand is supplied or calibrated for a primary-market book-building run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source_type", rename_all = "snake_case")]
pub enum DemandSourceSpec {
    ExplicitModel {
        model: DemandModelConfig,
    },
    CalibrateFromBids {
        bids: Vec<InvestorBid>,
        #[serde(default)]
        target: CalibrationTarget,
        #[serde(default = "default_true")]
        use_concession_over_fair_value: bool,
    },
    CalibrateFromSyntheticBook {
        synthetic: SyntheticBookSpec,
        #[serde(default)]
        target: CalibrationTarget,
    },
}

fn default_true() -> bool {
    true
}

/// Configurable primary-issuance clearing objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "objective_type", rename_all = "snake_case")]
pub enum IssuanceObjective {
    /// Standard uniform-price primary auction: lowest clearing yield (highest price) achieving `min_coverage_ratio`.
    MinYieldWithCoverage {
        target_issue_size: Decimal,
        min_coverage_ratio: f64,
        #[serde(default)]
        max_yield: Option<f64>,
    },
    /// Maximizes expected filled issuance proceeds `min(demand, target_issue_size) * dirty_price / 100`.
    MaxProceedsWithCoverage {
        target_issue_size: Decimal,
        min_coverage_ratio: f64,
        #[serde(default)]
        max_yield: Option<f64>,
    },
    /// Weighted utility balancing lower funding cost, comfortable oversubscription buffer, and lower demand fragility `|eps_P|`.
    MultiObjectiveUtility {
        target_issue_size: Decimal,
        min_coverage_ratio: f64,
        target_coverage_ratio: f64,
        #[serde(default)]
        max_yield: Option<f64>,
        weight_cost_bps: f64,
        weight_coverage_gap: f64,
        weight_elasticity_stability: f64,
    },
}

impl IssuanceObjective {
    pub fn target_issue_size(&self) -> Decimal {
        match self {
            Self::MinYieldWithCoverage {
                target_issue_size, ..
            }
            | Self::MaxProceedsWithCoverage {
                target_issue_size, ..
            }
            | Self::MultiObjectiveUtility {
                target_issue_size, ..
            } => *target_issue_size,
        }
    }

    pub fn min_coverage_ratio(&self) -> f64 {
        match self {
            Self::MinYieldWithCoverage {
                min_coverage_ratio, ..
            }
            | Self::MaxProceedsWithCoverage {
                min_coverage_ratio, ..
            }
            | Self::MultiObjectiveUtility {
                min_coverage_ratio, ..
            } => *min_coverage_ratio,
        }
    }

    pub fn max_yield(&self) -> Option<f64> {
        match self {
            Self::MinYieldWithCoverage { max_yield, .. }
            | Self::MaxProceedsWithCoverage { max_yield, .. }
            | Self::MultiObjectiveUtility { max_yield, .. } => *max_yield,
        }
    }
}

/// Complete request DTO for primary-market bond book-building optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookBuildingRequest {
    pub bond: BondTermSheet,
    #[serde(default)]
    pub settlement_date: Option<NaiveDate>,
    pub grid: CandidateGridSpec,
    pub demand_source: DemandSourceSpec,
    pub objective: IssuanceObjective,
}

/// Evaluated row for one candidate offering price/yield.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidatePointResult {
    pub grid_index: usize,
    pub clean_price_pct: Decimal,
    pub dirty_price_pct: Decimal,
    pub accrued_interest_pct: Decimal,
    pub ytm: f64,
    pub ytw: f64,
    pub z_spread_bps: Option<f64>,
    pub benchmark_spread_bps: Option<f64>,
    pub modified_duration: f64,
    pub dv01_per_100: f64,
    pub expected_demand_notional: Decimal,
    pub coverage_ratio: f64,
    pub price_elasticity: f64,
    pub yield_semi_elasticity_per_bp: f64,
    pub marginal_dq_dp: f64,
    pub segment_breakdown: Vec<SegmentDemand>,
    pub expected_proceeds: Decimal,
    pub feasible: bool,
    pub infeasibility_reason: Option<String>,
    /// Higher score is better under the active objective.
    pub objective_score: f64,
}

/// Optimal clearing point summary plus local sensitivity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClearingRecommendation {
    pub clearing_grid_index: usize,
    pub clearing_clean_price_pct: Decimal,
    pub clearing_dirty_price_pct: Decimal,
    pub clearing_ytm: f64,
    pub clearing_z_spread_bps: Option<f64>,
    pub concession_over_fair_bps: Option<f64>,
    pub expected_demand_notional: Decimal,
    pub target_issue_size: Decimal,
    pub coverage_ratio: f64,
    /// Allocation percentage filled for oversubscribed uniform clearing (`min(1.0, target / demand)`).
    pub pro_rata_allocation_ratio: f64,
    pub expected_proceeds: Decimal,
    pub price_elasticity_at_clearing: f64,
    pub yield_semi_elasticity_per_bp: f64,
    pub lower_neighbor: Option<NeighborSensitivity>,
    pub upper_neighbor: Option<NeighborSensitivity>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeighborSensitivity {
    pub clean_price_pct: Decimal,
    pub ytm: f64,
    pub delta_yield_bps: f64,
    pub expected_demand_notional: Decimal,
    pub coverage_ratio: f64,
    pub price_elasticity: f64,
}

/// Full book-building & elasticity optimization output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookBuildingResult {
    pub bond_id: String,
    pub settlement_date: NaiveDate,
    pub fair_value_clean_price_pct: Option<Decimal>,
    pub fair_value_ytm: Option<f64>,
    pub demand_model_name: String,
    pub explicit_assumptions: serde_json::Value,
    pub calibration_report: Option<CalibratedDemandReport>,
    pub optimal_clearing: ClearingRecommendation,
    pub grid_points: Vec<CandidatePointResult>,
}

/// Decoupled orchestrator linking `PricingEngine`, `DemandModel`, calibration, and clearing optimization.
#[derive(Debug, Clone, Default)]
pub struct BookBuildingService {
    pub pricer: PricingEngine,
}

impl BookBuildingService {
    pub fn new() -> Self {
        Self {
            pricer: PricingEngine::new(),
        }
    }

    pub fn optimize(
        &self,
        request: &BookBuildingRequest,
        market: &MarketSnapshot,
    ) -> Result<BookBuildingResult, EngineError> {
        let target_size = request.objective.target_issue_size();
        let min_cov = request.objective.min_coverage_ratio();
        if target_size <= Decimal::ZERO {
            return Err(EngineError::InfeasibleBook(
                "target_issue_size must be > 0".to_string(),
            ));
        }
        if !min_cov.is_finite() || min_cov <= 0.0 {
            return Err(EngineError::InfeasibleBook(
                "min_coverage_ratio must be > 0".to_string(),
            ));
        }

        request.bond.validate()?;
        let settlement_date = match request.settlement_date {
            Some(d) => d,
            None => request.bond.default_settlement_date(market)?,
        };

        // One immutable prepared bond supplies fair value and every subsequent grid quote.
        let prepared = self
            .pricer
            .prepare_bond(&request.bond, Some(settlement_date), market)?;
        let fair_clean = prepared.fair_value_clean_price_pct;
        let fair_ytm = prepared.fair_value_ytm;

        // Resolve or calibrate DemandModel.
        let (model_cfg, calibration_report) = match &request.demand_source {
            DemandSourceSpec::ExplicitModel { model } => (model.clone(), None),
            DemandSourceSpec::CalibrateFromBids {
                bids,
                target,
                use_concession_over_fair_value,
            } => {
                let report = calibrate_from_bids(
                    bids,
                    &request.bond,
                    market,
                    &self.pricer,
                    &CalibrationParams {
                        settlement_date: Some(settlement_date),
                        target: *target,
                        use_concession_over_fair_value: *use_concession_over_fair_value,
                        fair_value_ytm: fair_ytm,
                    },
                )?;
                let cfg = report.fitted_model.clone();
                (cfg, Some(report))
            }
            DemandSourceSpec::CalibrateFromSyntheticBook { synthetic, target } => {
                let bids = generate_synthetic_order_book(synthetic, fair_ytm)?;
                let report = calibrate_from_bids(
                    &bids,
                    &request.bond,
                    market,
                    &self.pricer,
                    &CalibrationParams {
                        settlement_date: Some(settlement_date),
                        target: *target,
                        use_concession_over_fair_value: synthetic.use_concession_over_fair_value,
                        fair_value_ytm: fair_ytm,
                    },
                )?;
                let cfg = report.fitted_model.clone();
                (cfg, Some(report))
            }
        };

        let model = model_cfg.build_model()?;
        let quotes = expand_grid(&request.grid, fair_ytm)?;
        if quotes.is_empty() {
            return Err(EngineError::InfeasibleBook(
                "candidate offering grid produced zero points".to_string(),
            ));
        }

        // Price the entire grid in parallel without resolving the same schedule per quote.
        let valuations = self
            .pricer
            .price_prepared_batch(&prepared, &quotes, market)?;

        // Evaluate demand & objective score in parallel, preserving exact order.
        let mut grid_points =
            evaluate_grid_with_demand(&valuations, model.as_ref(), &request.objective, fair_ytm)?;

        // Sort grid points deterministically by ascending clean price (descending YTM) for clear book-ladder inspection.
        grid_points.sort_by(|a, b| a.clean_price_pct.cmp(&b.clean_price_pct));
        for (i, pt) in grid_points.iter_mut().enumerate() {
            pt.grid_index = i;
        }

        // Select optimal feasible candidate point.
        let best_idx = grid_points
            .iter()
            .enumerate()
            .filter(|(_, pt)| pt.feasible)
            .max_by(|(_, a), (_, b)| {
                a.objective_score
                    .total_cmp(&b.objective_score)
                    .then_with(|| a.clean_price_pct.cmp(&b.clean_price_pct))
            })
            .map(|(idx, _)| idx)
            .ok_or_else(|| {
                let max_cov = grid_points
                    .iter()
                    .map(|g| g.coverage_ratio)
                    .fold(0.0_f64, f64::max);
                EngineError::InfeasibleBook(format!(
                    "no candidate price/yield meets min_coverage_ratio={min_cov:.2} and max_yield={:?} (peak grid coverage={max_cov:.3}x)",
                    request.objective.max_yield()
                ))
            })?;

        let best = &grid_points[best_idx];
        let allocation = if best.coverage_ratio > 0.0 {
            (1.0 / best.coverage_ratio).min(1.0)
        } else {
            0.0
        };

        let lower_neighbor = best_idx.checked_sub(1).map(|i| {
            let n = &grid_points[i];
            NeighborSensitivity {
                clean_price_pct: n.clean_price_pct,
                ytm: n.ytm,
                delta_yield_bps: (n.ytm - best.ytm) * 10_000.0,
                expected_demand_notional: n.expected_demand_notional,
                coverage_ratio: n.coverage_ratio,
                price_elasticity: n.price_elasticity,
            }
        });
        let upper_neighbor = grid_points.get(best_idx + 1).map(|n| NeighborSensitivity {
            clean_price_pct: n.clean_price_pct,
            ytm: n.ytm,
            delta_yield_bps: (n.ytm - best.ytm) * 10_000.0,
            expected_demand_notional: n.expected_demand_notional,
            coverage_ratio: n.coverage_ratio,
            price_elasticity: n.price_elasticity,
        });

        let optimal_clearing = ClearingRecommendation {
            clearing_grid_index: best.grid_index,
            clearing_clean_price_pct: best.clean_price_pct,
            clearing_dirty_price_pct: best.dirty_price_pct,
            clearing_ytm: best.ytm,
            clearing_z_spread_bps: best.z_spread_bps,
            concession_over_fair_bps: fair_ytm.map(|fy| (best.ytm - fy) * 10_000.0),
            expected_demand_notional: best.expected_demand_notional,
            target_issue_size: target_size,
            coverage_ratio: best.coverage_ratio,
            pro_rata_allocation_ratio: allocation,
            expected_proceeds: best.expected_proceeds,
            price_elasticity_at_clearing: best.price_elasticity,
            yield_semi_elasticity_per_bp: best.yield_semi_elasticity_per_bp,
            lower_neighbor,
            upper_neighbor,
        };

        Ok(BookBuildingResult {
            bond_id: request.bond.id.clone(),
            settlement_date,
            fair_value_clean_price_pct: fair_clean,
            fair_value_ytm: fair_ytm,
            demand_model_name: model.model_name().to_string(),
            explicit_assumptions: model.assumptions_json(),
            calibration_report,
            optimal_clearing,
            grid_points,
        })
    }
}

fn evaluate_grid_with_demand(
    valuations: &[PreciseValuation],
    model: &dyn DemandModel,
    objective: &IssuanceObjective,
    fair_ytm: Option<f64>,
) -> Result<Vec<CandidatePointResult>, EngineError> {
    let target_f64 = objective.target_issue_size().to_f64().unwrap_or(1.0);
    let min_cov = objective.min_coverage_ratio();
    let max_y = objective.max_yield();

    valuations
        .par_iter()
        .enumerate()
        .map(|(idx, precise)| {
            let val = &precise.valuation;
            let ctx = DemandEvaluationContext::from_precise(precise);
            let dem = model.evaluate_precise(&ctx)?;
            let demand_f64 = dem.expected_demand_notional;
            let coverage_ratio = demand_f64 / target_f64;

            // Round proceeds once at the public boundary, after full-precision demand and pricing.
            let expected_proceeds_f64 =
                demand_f64.min(target_f64) * precise.dirty_price_pct / 100.0;
            let expected_proceeds = Decimal::from_f64_retain(expected_proceeds_f64)
                .map(|value| value.round_dp(4))
                .ok_or_else(|| {
                    EngineError::InfeasibleBook(
                        "expected proceeds cannot be represented as Decimal".to_string(),
                    )
                })?;
            let estimate = dem.estimate;

            let mut infeasible_reasons = Vec::new();
            if coverage_ratio + 1e-9 < min_cov {
                infeasible_reasons
                    .push(format!("coverage {coverage_ratio:.3}x < min {min_cov:.3}x"));
            }
            if let Some(cap_y) = max_y {
                if val.ytm > cap_y + 1e-12 {
                    infeasible_reasons.push(format!(
                        "ytm {:.4}% > max {:.4}%",
                        val.ytm * 100.0,
                        cap_y * 100.0
                    ));
                }
            }
            let feasible = infeasible_reasons.is_empty();
            let infeasibility_reason = if feasible {
                None
            } else {
                Some(infeasible_reasons.join("; "))
            };

            let objective_score = match objective {
                IssuanceObjective::MinYieldWithCoverage { .. } => -val.ytm * 10_000.0,
                IssuanceObjective::MaxProceedsWithCoverage { .. } => expected_proceeds_f64,
                IssuanceObjective::MultiObjectiveUtility {
                    target_coverage_ratio,
                    weight_cost_bps,
                    weight_coverage_gap,
                    weight_elasticity_stability,
                    ..
                } => {
                    let ref_y = fair_ytm.unwrap_or(val.ytm);
                    let cost_bps = (val.ytm - ref_y) * 10_000.0;
                    let cov_gap = (target_coverage_ratio - coverage_ratio).max(0.0);
                    let excess_cov_bonus = (coverage_ratio - min_cov).clamp(0.0, 0.5);
                    -weight_cost_bps * cost_bps
                        - weight_coverage_gap * cov_gap
                        - weight_elasticity_stability * estimate.price_elasticity.abs()
                        + 0.25 * weight_coverage_gap * excess_cov_bonus
                }
            };

            Ok(CandidatePointResult {
                grid_index: idx,
                clean_price_pct: val.clean_price_pct,
                dirty_price_pct: val.dirty_price_pct,
                accrued_interest_pct: val.accrued_interest_pct,
                ytm: val.ytm,
                ytw: val.ytw,
                z_spread_bps: val.z_spread_bps,
                benchmark_spread_bps: val.benchmark_spread_bps,
                modified_duration: val.modified_duration,
                dv01_per_100: val.dv01_per_100,
                expected_demand_notional: estimate.expected_demand_notional,
                coverage_ratio,
                price_elasticity: estimate.price_elasticity,
                yield_semi_elasticity_per_bp: estimate.yield_semi_elasticity_per_bp,
                marginal_dq_dp: estimate.marginal_dq_dp,
                segment_breakdown: estimate.segment_breakdown,
                expected_proceeds,
                feasible,
                infeasibility_reason,
                objective_score,
            })
        })
        .collect()
}

fn expand_grid(
    spec: &CandidateGridSpec,
    fair_ytm: Option<f64>,
) -> Result<Vec<PricingInput>, EngineError> {
    match spec {
        CandidateGridSpec::YieldRange {
            min_yield,
            max_yield,
            step_bps,
        } => {
            if *step_bps <= 0.0 || *max_yield < *min_yield {
                return Err(EngineError::InfeasibleBook(
                    "invalid YieldRange grid parameters".to_string(),
                ));
            }
            let step = *step_bps * 1e-4;
            let count = (((*max_yield - *min_yield) / step).floor() as usize) + 1;
            if count > 50_000 {
                return Err(EngineError::InfeasibleBook(
                    "grid exceeds 50,000 points limit".to_string(),
                ));
            }
            Ok((0..count)
                .map(|i| {
                    PricingInput::YieldToMaturity((*min_yield + (i as f64) * step).min(*max_yield))
                })
                .collect())
        }
        CandidateGridSpec::CleanPriceRange {
            min_price_pct,
            max_price_pct,
            step_pct,
        } => {
            if *step_pct <= Decimal::ZERO || *max_price_pct < *min_price_pct {
                return Err(EngineError::InfeasibleBook(
                    "invalid CleanPriceRange grid parameters".to_string(),
                ));
            }
            let mut out = Vec::new();
            let mut p = *min_price_pct;
            while p <= *max_price_pct {
                out.push(PricingInput::CleanPricePct(p));
                p += *step_pct;
                if out.len() > 50_000 {
                    return Err(EngineError::InfeasibleBook(
                        "grid exceeds 50,000 points limit".to_string(),
                    ));
                }
            }
            Ok(out)
        }
        CandidateGridSpec::SpreadOverFairBpsRange {
            min_bps,
            max_bps,
            step_bps,
        } => {
            let fy = fair_ytm.ok_or_else(|| {
                EngineError::MissingCurve(
                    "SpreadOverFairBpsRange requires bond.benchmark_curve_id".to_string(),
                )
            })?;
            if *step_bps <= 0.0 || *max_bps < *min_bps {
                return Err(EngineError::InfeasibleBook(
                    "invalid SpreadOverFairBpsRange parameters".to_string(),
                ));
            }
            let count = (((*max_bps - *min_bps) / *step_bps).floor() as usize) + 1;
            if count > 50_000 {
                return Err(EngineError::InfeasibleBook(
                    "grid exceeds 50,000 points limit".to_string(),
                ));
            }
            Ok((0..count)
                .map(|i| {
                    let sp = (*min_bps + (i as f64) * *step_bps).min(*max_bps);
                    PricingInput::YieldToMaturity(fy + sp * 1e-4)
                })
                .collect())
        }
        CandidateGridSpec::ExplicitQuotes { quotes } => Ok(quotes.clone()),
    }
}
