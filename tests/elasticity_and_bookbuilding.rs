use chrono::NaiveDate;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use yubi_engine::{
    calibrate_from_bids, generate_synthetic_order_book, AmortizationSpec, BondTermSheet,
    BookBuildingRequest, BookBuildingService, BootstrapInstrument, BusinessDayConvention,
    CalibrationParams, CalibrationTarget, CandidateGridSpec, CouponSpec, CurveSource, CurveSpec,
    DayCountConvention, DemandEvaluationContext, DemandModelConfig, DemandSourceSpec,
    EmbeddedOptionSpec, EngineError, Frequency, InterpolationMethod, InvestorBid,
    InvestorSegmentConfig, IssuanceObjective, MarketSnapshot, MarketSnapshotSpec, PricingEngine,
    PricingInput, PricingRequest, ScheduleConfig, StubRule, SyntheticBookSpec,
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

#[test]
fn isoelastic_and_logistic_elasticities_match_finite_differences() {
    let market = sample_market();
    let pricer = PricingEngine::new();
    let bond = sample_bond();

    let iso_cfg = DemandModelConfig::IsoelasticPrice {
        reference_price_pct: 100.0,
        reference_demand_notional: Decimal::from(1000),
        price_elasticity: -12.5,
        max_demand_cap_notional: None,
    };
    let iso = iso_cfg.build_model().unwrap();

    let val = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::YieldToMaturity(0.074),
                settlement_date: None,
            },
            &market,
        )
        .unwrap();
    let est = iso
        .evaluate(&DemandEvaluationContext::from_valuation(&val))
        .unwrap();
    assert!((est.price_elasticity - (-12.5)).abs() < 1e-12);

    // Duration-linked logistic spread model tested against actual bond pricer finite difference.
    let log_cfg = DemandModelConfig::LogisticSpread {
        use_concession_over_fair_value: true,
        segments: vec![
            InvestorSegmentConfig {
                name: "Inst".to_string(),
                max_capacity_notional: Decimal::from(900),
                midpoint_bps: 15.0,
                steepness_per_bp: 0.14,
            },
            InvestorSegmentConfig {
                name: "Wealth".to_string(),
                max_capacity_notional: Decimal::from(400),
                midpoint_bps: 28.0,
                steepness_per_bp: 0.11,
            },
        ],
    };
    let log_model = log_cfg.build_model().unwrap();
    let est_log = log_model
        .evaluate(&DemandEvaluationContext::from_valuation(&val))
        .unwrap();

    let dy = 0.25 * 1e-4;
    let v_up = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::YieldToMaturity(val.ytm + dy),
                settlement_date: None,
            },
            &market,
        )
        .unwrap();
    let v_dn = pricer
        .price(
            &PricingRequest {
                bond,
                quote: PricingInput::YieldToMaturity(val.ytm - dy),
                settlement_date: None,
            },
            &market,
        )
        .unwrap();
    let q_up = log_model
        .evaluate(&DemandEvaluationContext::from_valuation(&v_up))
        .unwrap()
        .expected_demand_notional
        .to_f64()
        .unwrap();
    let q_dn = log_model
        .evaluate(&DemandEvaluationContext::from_valuation(&v_dn))
        .unwrap()
        .expected_demand_notional
        .to_f64()
        .unwrap();
    let p_up = v_up.clean_price_pct.to_f64().unwrap();
    let p_dn = v_dn.clean_price_pct.to_f64().unwrap();
    let p_c = val.clean_price_pct.to_f64().unwrap();
    let q_c = est_log.expected_demand_notional.to_f64().unwrap();
    let fd_eps = ((q_up - q_dn) / (p_up - p_dn)) * (p_c / q_c);
    assert!(
        (fd_eps - est_log.price_elasticity).abs() / est_log.price_elasticity.abs() < 2e-3,
        "fd={fd_eps}, analytic={}",
        est_log.price_elasticity
    );
}

#[test]
fn calibration_recovers_synthetic_order_book_with_high_r2() {
    let market = sample_market();
    let pricer = PricingEngine::new();
    let bond = sample_bond();
    let fv = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::CurvePlusZSpreadBps(0.0),
                settlement_date: None,
            },
            &market,
        )
        .unwrap();

    let syn = SyntheticBookSpec {
        seed: 4242,
        num_investors: 160,
        use_concession_over_fair_value: true,
        threshold_jitter_bps: 1.5,
        segments: vec![
            InvestorSegmentConfig {
                name: "Pension".to_string(),
                max_capacity_notional: Decimal::from(800),
                midpoint_bps: 18.0,
                steepness_per_bp: 0.15,
            },
            InvestorSegmentConfig {
                name: "Treasury".to_string(),
                max_capacity_notional: Decimal::from(500),
                midpoint_bps: 28.0,
                steepness_per_bp: 0.12,
            },
        ],
    };
    let bids = generate_synthetic_order_book(&syn, Some(fv.ytm)).unwrap();
    let report = calibrate_from_bids(
        &bids,
        &bond,
        &market,
        &pricer,
        &CalibrationParams {
            settlement_date: None,
            target: CalibrationTarget::LogisticSpread,
            use_concession_over_fair_value: true,
            fair_value_ytm: Some(fv.ytm),
        },
    )
    .unwrap();

    assert!(report.r_squared > 0.98, "r_squared={}", report.r_squared);
}

#[test]
fn empirical_bid_direction_and_infeasible_book_rejected() {
    let market = sample_market();
    let service = BookBuildingService::new();
    let bond = sample_bond();

    let bids = vec![
        InvestorBid {
            investor_id: "A".to_string(),
            segment: "Inst".to_string(),
            limit_yield: Some(0.0730),
            limit_clean_price_pct: None,
            quantity_notional: Decimal::from(600),
        },
        InvestorBid {
            investor_id: "B".to_string(),
            segment: "Inst".to_string(),
            limit_yield: Some(0.0750),
            limit_clean_price_pct: None,
            quantity_notional: Decimal::from(700),
        },
    ];

    let req = BookBuildingRequest {
        bond: bond.clone(),
        settlement_date: None,
        grid: CandidateGridSpec::YieldRange {
            min_yield: 0.0710,
            max_yield: 0.0770,
            step_bps: 5.0,
        },
        demand_source: DemandSourceSpec::ExplicitModel {
            model: DemandModelConfig::EmpiricalOrderBook {
                bids: bids.clone(),
                smoothing_bandwidth_bps: 0.0,
            },
        },
        objective: IssuanceObjective::MinYieldWithCoverage {
            target_issue_size: Decimal::from(1000),
            min_coverage_ratio: 1.25,
            max_yield: Some(0.080),
        },
    };
    let res = service.optimize(&req, &market).unwrap();
    // At 7.30%, only A (600) participates => 0.6x < 1.25x. At 7.50%, A+B = 1300 => 1.3x clears!
    assert!((res.optimal_clearing.clearing_ytm - 0.0750).abs() < 1e-6);
    assert_eq!(
        res.optimal_clearing.expected_demand_notional,
        Decimal::from(1300)
    );

    // Request unreachable 2.0x coverage -> explicit InfeasibleBook error.
    let mut bad_req = req;
    bad_req.objective = IssuanceObjective::MinYieldWithCoverage {
        target_issue_size: Decimal::from(1000),
        min_coverage_ratio: 2.0,
        max_yield: None,
    };
    let err = service.optimize(&bad_req, &market).unwrap_err();
    assert!(matches!(err, EngineError::InfeasibleBook(_)));
}
