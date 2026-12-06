use chrono::NaiveDate;
use rust_decimal::Decimal;
use yubi_engine::{
    AmortizationSpec, BondTermSheet, BookBuildingRequest, BookBuildingService, BootstrapInstrument,
    BusinessDayConvention, CandidateGridSpec, CouponSpec, CurveSource, CurveSpec,
    DayCountConvention, DemandAnalysisRequest, DemandAnalysisService, DemandEvaluationContext,
    DemandModelConfig, DemandSourceSpec, EmbeddedOptionSpec, EngineError, Frequency,
    InterpolationMethod, InvestorBid, InvestorSegmentConfig, IssuanceObjective, MarketSnapshot,
    MarketSnapshotSpec, PricingInput, PricingRequest, ScheduleConfig, StubRule,
};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).expect("valid date")
}

fn sample_market() -> MarketSnapshot {
    let spec = MarketSnapshotSpec {
        valuation_date: d(2026, 3, 16),
        calendars: Vec::new(),
        curves: vec![CurveSpec {
            curve_id: "INR_GSEC".to_string(),
            day_count: DayCountConvention::Act365Fixed,
            interpolation: InterpolationMethod::LogLinearDiscount,
            source: CurveSource::BootstrapFromQuotes {
                instruments: vec![
                    BootstrapInstrument::Deposit {
                        tenor_years: 0.5,
                        simple_rate: 0.0655,
                    },
                    BootstrapInstrument::ParBond {
                        tenor_years: 2.0,
                        par_coupon_rate: 0.0685,
                        frequency: Frequency::SemiAnnual,
                    },
                    BootstrapInstrument::ParBond {
                        tenor_years: 5.0,
                        par_coupon_rate: 0.0715,
                        frequency: Frequency::SemiAnnual,
                    },
                ],
            },
        }],
    };
    MarketSnapshot::from_spec(&spec).unwrap()
}

fn sample_bond() -> BondTermSheet {
    BondTermSheet {
        id: "PRIMARY_5Y".to_string(),
        currency: "INR".to_string(),
        face_value: Decimal::from(100_000),
        issue_date: d(2026, 3, 16),
        dated_date: d(2026, 3, 16),
        maturity_date: d(2031, 3, 16),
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
        benchmark_curve_id: Some("INR_GSEC".to_string()),
        coupon_spec: CouponSpec::Fixed {
            annual_rate: Decimal::new(775, 4),
        },
        amortization: AmortizationSpec::Bullet,
        embedded_options: EmbeddedOptionSpec::default(),
        price_rounding_scale: 6,
    }
}

fn pricing_request() -> PricingRequest {
    PricingRequest {
        bond: sample_bond(),
        quote: PricingInput::CurvePlusBenchmarkSpreadBps(20.0),
        settlement_date: None,
    }
}

fn request_with_model(model: DemandModelConfig) -> DemandAnalysisRequest {
    DemandAnalysisRequest {
        pricing: pricing_request(),
        model,
        finite_difference_step_bps: 0.25,
        scenario_yield_shocks_bps: vec![-10.0, -5.0, 5.0, 10.0],
    }
}

fn isoelastic_model() -> DemandModelConfig {
    DemandModelConfig::IsoelasticPrice {
        reference_price_pct: 100.0,
        reference_demand_notional: Decimal::from(1200),
        price_elasticity: -1.8,
        max_demand_cap_notional: None,
    }
}

fn logistic_model() -> DemandModelConfig {
    DemandModelConfig::LogisticSpread {
        use_concession_over_fair_value: true,
        segments: vec![
            InvestorSegmentConfig {
                name: "Pension".to_string(),
                max_capacity_notional: Decimal::from(900),
                midpoint_bps: 16.0,
                steepness_per_bp: 0.16,
            },
            InvestorSegmentConfig {
                name: "Wealth".to_string(),
                max_capacity_notional: Decimal::from(350),
                midpoint_bps: 34.0,
                steepness_per_bp: 0.10,
            },
        ],
    }
}

#[test]
fn isoelastic_analytics_match_finite_differences_and_arc_formula() {
    let market = sample_market();
    let service = DemandAnalysisService::new();
    let request = request_with_model(isoelastic_model());
    let result = service.analyze(&request, &market).unwrap();

    assert_eq!(result.demand_model_name, "isoelastic_price");
    assert_eq!(result.scenarios.len(), 4);
    assert!((result.base.price_elasticity - (-1.8)).abs() < 1e-12);
    assert!(result.base.expected_demand_notional > Decimal::ZERO);
    assert_eq!(result.base.segment_breakdown.len(), 1);

    let fd = &result.finite_difference_check;
    // Internal analytics use unrounded prices and demand; Decimal rounding happens only on output.
    assert!(
        fd.price_elasticity_abs_error.unwrap() / result.base.price_elasticity.abs() < 1e-7,
        "analytical={}, finite_difference={:?}",
        result.base.price_elasticity,
        fd.price_elasticity
    );
    assert!(
        fd.yield_semi_elasticity_per_bp_abs_error.unwrap()
            / result.base.yield_semi_elasticity_per_bp.abs()
            < 1e-7,
        "analytical={}, finite_difference={:?}",
        result.base.yield_semi_elasticity_per_bp,
        fd.yield_semi_elasticity_per_bp
    );
    assert!(
        fd.marginal_dq_dp_abs_error.unwrap() / result.base.marginal_dq_dp.abs() < 1e-7,
        "analytical={}, finite_difference={:?}",
        result.base.marginal_dq_dp,
        fd.marginal_dq_dp
    );
    assert_eq!(fd.step_bps, 0.25);
    assert!(fd.lower.ytm < result.base.ytm);
    assert!(fd.upper.ytm > result.base.ytm);

    let expected_shocks = [-10.0, -5.0, 5.0, 10.0];
    for (scenario, expected_shock) in result.scenarios.iter().zip(expected_shocks) {
        assert_eq!(scenario.yield_shock_bps, expected_shock);
        assert!((scenario.arc_price_elasticity.unwrap() - (-1.8)).abs() < 1e-5);
        assert!(scenario.arc_price_elasticity.unwrap() < 0.0);
        assert_eq!(
            scenario.demand_change_notional,
            scenario.point.expected_demand_notional - result.base.expected_demand_notional
        );
        assert!(scenario.demand_change_pct.is_some());
        assert!(scenario.clean_price_change_pct.is_some());

        if expected_shock < 0.0 {
            assert!(scenario.point.clean_price_pct > result.base.clean_price_pct);
            assert!(scenario.demand_change_notional < Decimal::ZERO);
        } else {
            assert!(scenario.point.clean_price_pct < result.base.clean_price_pct);
            assert!(scenario.demand_change_notional > Decimal::ZERO);
        }
    }

    let repeated = service.analyze(&request, &market).unwrap();
    assert_eq!(
        serde_json::to_string(&result).unwrap(),
        serde_json::to_string(&repeated).unwrap()
    );
}

#[test]
fn standalone_point_exactly_matches_bookbuilding_for_same_valuation_and_model() {
    let market = sample_market();
    let model = logistic_model();
    let standalone = DemandAnalysisService::new()
        .analyze(&request_with_model(model.clone()), &market)
        .unwrap();

    let book_request = BookBuildingRequest {
        bond: sample_bond(),
        settlement_date: None,
        grid: CandidateGridSpec::ExplicitQuotes {
            quotes: vec![PricingInput::CurvePlusBenchmarkSpreadBps(20.0)],
        },
        demand_source: DemandSourceSpec::ExplicitModel { model },
        objective: IssuanceObjective::MinYieldWithCoverage {
            target_issue_size: Decimal::from(1),
            min_coverage_ratio: 0.01,
            max_yield: None,
        },
    };
    let book = BookBuildingService::new()
        .optimize(&book_request, &market)
        .unwrap();
    let point = &book.grid_points[0];

    assert_eq!(standalone.settlement_date, book.settlement_date);
    assert_eq!(standalone.base.clean_price_pct, point.clean_price_pct);
    assert_eq!(standalone.base.dirty_price_pct, point.dirty_price_pct);
    assert_eq!(
        standalone.base.accrued_interest_pct,
        point.accrued_interest_pct
    );
    assert_eq!(standalone.base.ytm, point.ytm);
    assert_eq!(
        standalone.base.expected_demand_notional,
        point.expected_demand_notional
    );
    assert_eq!(standalone.base.segment_breakdown, point.segment_breakdown);
    assert_eq!(standalone.base.price_elasticity, point.price_elasticity);
    assert_eq!(
        standalone.base.yield_semi_elasticity_per_bp,
        point.yield_semi_elasticity_per_bp
    );
    assert_eq!(standalone.base.marginal_dq_dp, point.marginal_dq_dp);
    assert_eq!(standalone.explicit_assumptions, book.explicit_assumptions);
}

#[test]
fn zero_base_demand_returns_null_relative_metrics_without_losing_discrete_outputs() {
    let market = sample_market();
    let model = DemandModelConfig::EmpiricalOrderBook {
        bids: vec![InvestorBid {
            investor_id: "far_away_bid".to_string(),
            segment: "Inst".to_string(),
            limit_yield: Some(0.20),
            limit_clean_price_pct: None,
            quantity_notional: Decimal::from(100),
        }],
        smoothing_bandwidth_bps: 0.0,
    };
    let mut request = request_with_model(model);
    request.pricing.quote = PricingInput::YieldToMaturity(0.074);
    request.scenario_yield_shocks_bps = vec![-1.0, 1.0];

    let result = DemandAnalysisService::new()
        .analyze(&request, &market)
        .unwrap();
    assert_eq!(result.base.expected_demand_notional, Decimal::ZERO);
    assert_eq!(result.base.price_elasticity, 0.0);
    assert_eq!(result.finite_difference_check.marginal_dq_dp, Some(0.0));
    assert_eq!(result.finite_difference_check.price_elasticity, None);
    assert_eq!(
        result.finite_difference_check.yield_semi_elasticity_per_bp,
        None
    );

    for scenario in &result.scenarios {
        assert_eq!(scenario.point.expected_demand_notional, Decimal::ZERO);
        assert_eq!(scenario.demand_change_notional, Decimal::ZERO);
        assert_eq!(scenario.demand_change_pct, None);
        assert_eq!(scenario.arc_price_elasticity, None);
        assert!(scenario.clean_price_change_pct.is_some());
    }
}

#[test]
fn invalid_steps_shocks_bid_limits_and_nonfinite_contexts_are_rejected() {
    let market = sample_market();
    let service = DemandAnalysisService::new();

    for invalid_step in [0.0, -0.25, f64::NAN, f64::INFINITY] {
        let mut request = request_with_model(isoelastic_model());
        request.finite_difference_step_bps = invalid_step;
        assert!(matches!(
            service.analyze(&request, &market),
            Err(EngineError::InvalidDemandModel(_))
        ));
    }
    for invalid_shock in [0.0, -0.0, f64::NAN, f64::INFINITY] {
        let mut request = request_with_model(isoelastic_model());
        request.scenario_yield_shocks_bps = vec![invalid_shock];
        assert!(matches!(
            service.analyze(&request, &market),
            Err(EngineError::InvalidDemandModel(_))
        ));
    }

    let valid_bid = InvestorBid {
        investor_id: "bid".to_string(),
        segment: "Inst".to_string(),
        limit_yield: Some(0.075),
        limit_clean_price_pct: None,
        quantity_notional: Decimal::from(100),
    };
    let invalid_bids = [
        InvestorBid {
            limit_yield: Some(0.075),
            limit_clean_price_pct: Some(Decimal::from(100)),
            ..valid_bid.clone()
        },
        InvestorBid {
            limit_yield: None,
            limit_clean_price_pct: None,
            ..valid_bid.clone()
        },
        InvestorBid {
            limit_yield: Some(f64::NAN),
            ..valid_bid.clone()
        },
        InvestorBid {
            limit_yield: None,
            limit_clean_price_pct: Some(Decimal::ZERO),
            ..valid_bid
        },
    ];
    for bid in invalid_bids {
        let model = DemandModelConfig::EmpiricalOrderBook {
            bids: vec![bid],
            smoothing_bandwidth_bps: 0.0,
        };
        assert!(matches!(
            model.build_model(),
            Err(EngineError::InvalidDemandModel(_))
        ));
    }

    let model = isoelastic_model().build_model().unwrap();
    let mut context = DemandEvaluationContext {
        clean_price_pct: 100.0,
        dirty_price_pct: 100.0,
        ytm: 0.074,
        modified_duration: 4.0,
        z_spread_bps: None,
        benchmark_spread_bps: None,
        fair_value_ytm: None,
        fair_value_clean_price_pct: None,
    };
    context.ytm = f64::NAN;
    assert!(matches!(
        model.evaluate(&context),
        Err(EngineError::InvalidDemandModel(_))
    ));
}

#[test]
fn explicit_empty_scenarios_are_allowed_and_sample_input_is_deterministic() {
    let market = sample_market();
    let service = DemandAnalysisService::new();
    let mut request = request_with_model(isoelastic_model());
    request.scenario_yield_shocks_bps.clear();
    let result = service.analyze(&request, &market).unwrap();
    assert!(result.scenarios.is_empty());

    let sample: DemandAnalysisRequest =
        serde_json::from_str(include_str!("../data/sample_demand.json")).unwrap();
    assert_eq!(sample.finite_difference_step_bps, 0.25);
    assert_eq!(
        sample.scenario_yield_shocks_bps,
        vec![-10.0, -5.0, 5.0, 10.0]
    );
}
