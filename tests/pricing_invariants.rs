use chrono::NaiveDate;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use yubi_engine::{
    AmortizationSpec, BondTermSheet, BootstrapInstrument, BusinessDayConvention, CouponSpec,
    CurveSource, CurveSpec, DayCountConvention, EmbeddedOptionSpec, Frequency, HistoricalFixing,
    InterpolationMethod, MarketSnapshot, MarketSnapshotSpec, OptionEvent, PricingEngine,
    PricingInput, PricingRequest, PrincipalPayment, RateStep, ScheduleConfig, StubRule,
};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).expect("valid date")
}

fn sample_market() -> MarketSnapshot {
    let spec = MarketSnapshotSpec {
        valuation_date: d(2026, 3, 16),
        calendars: Vec::new(),
        curves: vec![CurveSpec {
            curve_id: "GSEC".to_string(),
            day_count: DayCountConvention::Act365Fixed,
            interpolation: InterpolationMethod::LogLinearDiscount,
            source: CurveSource::BootstrapFromQuotes {
                instruments: vec![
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
                        tenor_years: 5.0,
                        par_coupon_rate: 0.0715,
                        frequency: Frequency::SemiAnnual,
                    },
                    BootstrapInstrument::ParBond {
                        tenor_years: 10.0,
                        par_coupon_rate: 0.0735,
                        frequency: Frequency::SemiAnnual,
                    },
                ],
            },
        }],
    };
    MarketSnapshot::from_spec(&spec).unwrap()
}

fn bullet_bond(id: &str) -> BondTermSheet {
    BondTermSheet {
        id: id.to_string(),
        currency: "INR".to_string(),
        face_value: Decimal::from(100),
        issue_date: d(2026, 1, 15),
        dated_date: d(2026, 1, 15),
        maturity_date: d(2031, 1, 15),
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
        benchmark_curve_id: Some("GSEC".to_string()),
        coupon_spec: CouponSpec::Fixed {
            annual_rate: Decimal::new(75, 3),
        },
        amortization: AmortizationSpec::Bullet,
        embedded_options: EmbeddedOptionSpec::default(),
        price_rounding_scale: 6,
    }
}

#[test]
fn act360_discount_exponents_accumulate_day_count_year_fractions() {
    let market = sample_market();
    let mut bond = bullet_bond("ACT360_EXPONENTS");
    bond.day_count = DayCountConvention::Act360;
    let valuation = PricingEngine::new()
        .price(
            &PricingRequest {
                bond,
                quote: PricingInput::YieldToMaturity(0.07),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();

    let first = 2.0 * 120.0 / 360.0;
    assert!((valuation.cash_flows[0].period_exponent - first).abs() < 1e-14);
    let second = first + 2.0 * 184.0 / 360.0;
    assert!((valuation.cash_flows[1].period_exponent - second).abs() < 1e-14);
}

#[test]
fn short_stub_discount_exponent_uses_notional_regular_period() {
    let market = sample_market();
    let mut bond = bullet_bond("SHORT_STUB_REGULAR_REFERENCE");
    bond.issue_date = d(2025, 2, 26);
    bond.dated_date = d(2025, 2, 26);
    bond.maturity_date = d(2027, 6, 30);
    bond.schedule.first_coupon_date = Some(d(2025, 6, 30));

    let resolved = bond.resolve_schedule(&market, d(2025, 4, 18)).unwrap();
    assert_eq!(resolved.active_period_index, Some(0));
    assert!(resolved.cash_flows[0].is_stub);
    assert_eq!(resolved.periods[0].ref_start, d(2024, 12, 30));
    assert!((resolved.active_period_full_fraction - 0.5).abs() < 1e-14);

    // The 73 remaining days belong to the 182-day notional reference period,
    // not the 124-day short accrual beginning on the issue date.
    let remaining =
        resolved.active_period_remaining_fraction / resolved.active_period_full_fraction;
    assert!((remaining - 73.0 / 182.0).abs() < 1e-12);
}

#[test]
fn par_bond_identity_and_roundtrip_ytm_zspread() {
    let market = sample_market();
    let pricer = PricingEngine::new();
    let bond = bullet_bond("PAR_CHECK");

    // Settle on exact coupon date 2026-07-15 with YTM == coupon (7.50%).
    let val = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::YieldToMaturity(0.075),
                settlement_date: Some(d(2026, 7, 15)),
            },
            &market,
        )
        .unwrap();
    assert_eq!(val.clean_price_pct, Decimal::new(100_000_000, 6));
    assert_eq!(val.accrued_interest_pct, Decimal::ZERO);
    assert_eq!(val.dirty_price_pct, val.clean_price_pct);

    // Mid-period Clean -> YTM -> Clean and ZSpread -> Clean -> ZSpread round-trip.
    let v_clean = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::CleanPricePct(Decimal::new(9875, 2)),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    let v_from_y = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::YieldToMaturity(v_clean.ytm),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    assert!((v_from_y.clean_price_pct - v_clean.clean_price_pct).abs() <= Decimal::new(2, 6));

    let v_from_z = pricer
        .price(
            &PricingRequest {
                bond,
                quote: PricingInput::CurvePlusZSpreadBps(v_clean.z_spread_bps.unwrap()),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    assert!((v_from_z.clean_price_pct - v_clean.clean_price_pct).abs() <= Decimal::new(2, 6));
}

#[test]
fn dv01_matches_central_finite_difference() {
    let market = sample_market();
    let pricer = PricingEngine::new();
    let bond = bullet_bond("DV01_TEST");

    let base = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::YieldToMaturity(0.075),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    let up = pricer
        .price(
            &PricingRequest {
                bond: bond.clone(),
                quote: PricingInput::YieldToMaturity(0.0751),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    let dn = pricer
        .price(
            &PricingRequest {
                bond,
                quote: PricingInput::YieldToMaturity(0.0749),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();

    let fd_dv01 = (dn.dirty_price_pct - up.dirty_price_pct).to_f64().unwrap() / 2.0;
    assert!((fd_dv01 - base.dv01_per_100).abs() < 1e-4);
}

#[test]
fn ex_dividend_produces_negative_accrued_and_skips_coupon() {
    let market = sample_market();
    let pricer = PricingEngine::new();
    let mut bond = bullet_bond("EXDIV");
    bond.ex_dividend_days = 5;

    // Next coupon is 2026-07-15; settling 2026-07-12 is inside ex-dividend window.
    let sched = bond.resolve_schedule(&market, d(2026, 7, 12)).unwrap();
    assert_eq!(sched.cash_flows[0].coupon_pct, Decimal::ZERO);

    let val = pricer
        .price(
            &PricingRequest {
                bond,
                quote: PricingInput::YieldToMaturity(0.075),
                settlement_date: Some(d(2026, 7, 12)),
            },
            &market,
        )
        .unwrap();
    assert!(val.accrued_interest_pct < Decimal::ZERO);
    // 2026-07-15 coupon was excluded so first positive future cash flow to buyer is 2027-01-15.
    assert_eq!(val.cash_flows[0].payment_date, d(2027, 1, 15));
}

#[test]
fn complex_amortizing_stepup_callable_and_frn_and_adversarial_yields() {
    let market = sample_market();
    let pricer = PricingEngine::new();

    // Complex step-up amortizing callable bond priced well above par -> YTW < YTM!
    let mut complex = bullet_bond("AMORT_CALL");
    complex.face_value = Decimal::from(1000);
    complex.coupon_spec = CouponSpec::StepUp {
        initial_rate: Decimal::new(78, 3),
        steps: vec![RateStep {
            effective_date: d(2028, 7, 15),
            annual_rate: Decimal::new(86, 3),
        }],
    };
    complex.amortization = AmortizationSpec::Scheduled {
        principal_payments: vec![
            PrincipalPayment {
                payment_date: d(2029, 7, 15),
                amount: Decimal::from(400),
            },
            PrincipalPayment {
                payment_date: d(2031, 1, 15),
                amount: Decimal::from(600),
            },
        ],
    };
    complex.embedded_options = EmbeddedOptionSpec {
        call_schedule: vec![OptionEvent {
            exercise_date: d(2028, 7, 15),
            strike_price_pct: Decimal::from(100),
        }],
        put_schedule: Vec::new(),
    };
    let c_val = pricer
        .price(
            &PricingRequest {
                bond: complex.clone(),
                quote: PricingInput::CleanPricePct(Decimal::new(10450, 2)),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    assert!(c_val.ytc.unwrap() < c_val.ytm);
    assert!((c_val.ytw - c_val.ytc.unwrap()).abs() < 1e-12);

    // Floating rate note with historical fixing + floor/cap.
    let mut frn = bullet_bond("FRN_CAP_FLOOR");
    frn.day_count = DayCountConvention::Act360;
    frn.coupon_spec = CouponSpec::Floating {
        benchmark_curve_id: "GSEC".to_string(),
        spread_bps: Decimal::from(120),
        floor_rate: Some(Decimal::new(65, 3)),
        cap_rate: Some(Decimal::new(90, 3)),
        fixing_lag_days: 2,
        historical_fixings: vec![HistoricalFixing {
            fixing_date: d(2026, 1, 13),
            rate: Decimal::new(64, 3),
        }],
    };
    let frn_val = pricer
        .price(
            &PricingRequest {
                bond: frn,
                quote: PricingInput::CurvePlusZSpreadBps(10.0),
                settlement_date: Some(d(2026, 3, 17)),
            },
            &market,
        )
        .unwrap();
    assert!(frn_val.dirty_price_pct > Decimal::ZERO);

    // Adversarial negative & high yields still converge cleanly.
    for extreme_y in [-0.015, 0.0001, 0.45] {
        let ex = pricer
            .price(
                &PricingRequest {
                    bond: bullet_bond("EXTREME"),
                    quote: PricingInput::YieldToMaturity(extreme_y),
                    settlement_date: Some(d(2026, 3, 17)),
                },
                &market,
            )
            .unwrap();
        let back = pricer
            .price(
                &PricingRequest {
                    bond: bullet_bond("EXTREME"),
                    quote: PricingInput::DirtyPricePct(ex.dirty_price_pct),
                    settlement_date: Some(d(2026, 3, 17)),
                },
                &market,
            )
            .unwrap();
        assert!((back.ytm - extreme_y).abs() < 1e-6);
    }

    // Parallel bit-for-bit determinism.
    let batch: Vec<PricingRequest> = (0..120)
        .map(|i| PricingRequest {
            bond: bullet_bond(&format!("B{i}")),
            quote: PricingInput::CleanPricePct(Decimal::new(9600 + i * 5, 2)),
            settlement_date: Some(d(2026, 3, 17)),
        })
        .collect();
    let seq = pricer.price_batch_sequential(&batch, &market).unwrap();
    let par = pricer.price_batch(&batch, &market).unwrap();
    assert_eq!(seq, par);
}

#[test]
fn cubic_spline_bootstrap_reprices_instruments_cleanly() {
    let instruments = vec![
        BootstrapInstrument::Deposit {
            tenor_years: 0.5,
            simple_rate: 0.065,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 1.0,
            par_coupon_rate: 0.067,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 2.0,
            par_coupon_rate: 0.069,
            frequency: Frequency::SemiAnnual,
        },
        BootstrapInstrument::ParBond {
            tenor_years: 5.0,
            par_coupon_rate: 0.072,
            frequency: Frequency::SemiAnnual,
        },
    ];
    let spec = CurveSpec {
        curve_id: "SPLINE".to_string(),
        day_count: DayCountConvention::Act365Fixed,
        interpolation: InterpolationMethod::NaturalCubicSplineZero,
        source: CurveSource::BootstrapFromQuotes {
            instruments: instruments.clone(),
        },
    };
    let curve = yubi_engine::YieldCurve::from_spec(&spec).unwrap();
    for inst in &instruments {
        if let BootstrapInstrument::ParBond {
            tenor_years,
            par_coupon_rate,
            frequency,
        } = inst
        {
            let f = frequency.periods_per_year() as f64;
            let dt = 1.0 / f;
            let mut pv = 100.0 * curve.discount_factor(*tenor_years).unwrap();
            let mut t = *tenor_years;
            while t > 1e-9 {
                pv += (100.0 * par_coupon_rate / f) * curve.discount_factor(t).unwrap();
                t -= dt;
            }
            assert!((pv - 100.0).abs() < 1e-9, "pv={pv} at T={tenor_years}");
        }
    }
}
