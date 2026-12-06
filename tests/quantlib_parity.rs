use std::collections::BTreeMap;
use std::str::FromStr;

use chrono::NaiveDate;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::Deserialize;
use yubi_engine::{
    AmortizationSpec, BondTermSheet, BusinessDayConvention, CouponSpec, DayCountConvention,
    EmbeddedOptionSpec, Frequency, MarketSnapshot, MarketSnapshotSpec, PricingEngine, PricingInput,
    PricingRequest, ScheduleConfig, StubRule,
};

#[derive(Debug, Deserialize)]
struct GoldenCase {
    case_id: usize,
    frequency: u32,
    day_count: String,
    issue_date: String,
    maturity_date: String,
    settlement_date: String,
    first_coupon_date: String,
    stub_rule: String,
    stub_type: String,
    settlement_in_first_stub: bool,
    end_of_month: bool,
    annual_coupon_rate: String,
    #[serde(rename = "yield")]
    ytm: f64,
    ql_clean: f64,
    ql_accrued: f64,
    ql_moddur: f64,
    ql_convexity: f64,
}

#[derive(Debug, Default, Clone, Copy)]
struct Maxima {
    clean: f64,
    accrued: f64,
    modified_duration: f64,
    convexity: f64,
}

fn date(value: &str) -> NaiveDate {
    NaiveDate::parse_from_str(value, "%Y-%m-%d").expect("golden ISO date")
}

#[test]
fn quantlib_1_44_parity_on_500_seeded_bonds() {
    // csv::Reader handles both LF and CRLF records, so the committed golden file is portable.
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(include_str!("golden/quantlib_golden.csv").as_bytes());
    let market = MarketSnapshot::from_spec(&MarketSnapshotSpec {
        valuation_date: date("2026-01-01"),
        calendars: Vec::new(),
        curves: Vec::new(),
    })
    .unwrap();
    let pricer = PricingEngine::new();
    let mut count = 0_usize;
    let mut short_stub_settlements = 0_usize;
    let mut long_stub_settlements = 0_usize;
    let mut maxima: BTreeMap<String, Maxima> = BTreeMap::new();
    let mut failures = Vec::new();

    for record in reader.deserialize::<GoldenCase>() {
        let case = record.expect("valid golden CSV record");
        count += 1;
        if case.settlement_in_first_stub && case.stub_type == "short" {
            short_stub_settlements += 1;
        }
        if case.settlement_in_first_stub && case.stub_type == "long" {
            long_stub_settlements += 1;
        }
        let frequency = match case.frequency {
            1 => Frequency::Annual,
            2 => Frequency::SemiAnnual,
            4 => Frequency::Quarterly,
            12 => Frequency::Monthly,
            other => panic!("unsupported frequency {other}"),
        };
        let day_count = match case.day_count.as_str() {
            "ACT/ACT_ICMA" => DayCountConvention::ActActIcma,
            "ACT/360" => DayCountConvention::Act360,
            "ACT/365F" => DayCountConvention::Act365Fixed,
            "ACT/ACT_ISDA" => DayCountConvention::ActActIsda,
            "30E/360" => DayCountConvention::ThirtyE360,
            "30/360_US" => DayCountConvention::Thirty360Us,
            other => panic!("unsupported day count {other}"),
        };
        let bond = BondTermSheet {
            id: format!("QL_GOLDEN_{:04}", case.case_id),
            currency: "USD".to_string(),
            face_value: Decimal::from(100),
            issue_date: date(&case.issue_date),
            dated_date: date(&case.issue_date),
            maturity_date: date(&case.maturity_date),
            schedule: ScheduleConfig {
                frequency,
                stub_rule: if case.stub_rule == "long_front" {
                    StubRule::LongFront
                } else {
                    StubRule::ShortFront
                },
                accrual_convention: BusinessDayConvention::Unadjusted,
                payment_convention: BusinessDayConvention::Unadjusted,
                calendar_id: "NONE".to_string(),
                end_of_month: case.end_of_month,
                first_coupon_date: Some(date(&case.first_coupon_date)),
                penultimate_coupon_date: None,
            },
            day_count,
            settlement_days: 0,
            ex_dividend_days: 0,
            benchmark_curve_id: None,
            coupon_spec: CouponSpec::Fixed {
                annual_rate: Decimal::from_str(&case.annual_coupon_rate).unwrap(),
            },
            amortization: AmortizationSpec::Bullet,
            embedded_options: EmbeddedOptionSpec::default(),
            price_rounding_scale: 12,
        };
        let valuation = pricer
            .price(
                &PricingRequest {
                    bond,
                    quote: PricingInput::YieldToMaturity(case.ytm),
                    settlement_date: Some(date(&case.settlement_date)),
                },
                &market,
            )
            .unwrap_or_else(|error| panic!("case {} failed pricing: {error}", case.case_id));

        let clean_error = (valuation.clean_price_pct.to_f64().unwrap() - case.ql_clean).abs();
        let accrued_error =
            (valuation.accrued_interest_pct.to_f64().unwrap() - case.ql_accrued).abs();
        let duration_error = (valuation.modified_duration - case.ql_moddur).abs();
        let convexity_error = (valuation.convexity - case.ql_convexity).abs();
        let entry = maxima.entry(case.day_count.clone()).or_default();
        entry.clean = entry.clean.max(clean_error);
        entry.accrued = entry.accrued.max(accrued_error);
        entry.modified_duration = entry.modified_duration.max(duration_error);
        entry.convexity = entry.convexity.max(convexity_error);

        if clean_error >= 1e-6
            || accrued_error >= 1e-6
            || duration_error >= 1e-6
            || convexity_error >= 1e-4
        {
            failures.push(format!(
                "case={} dc={} freq={} stub={} clean={clean_error:.6e} accrued={accrued_error:.6e} moddur={duration_error:.6e} convexity={convexity_error:.6e}",
                case.case_id, case.day_count, case.frequency, case.stub_type
            ));
        }
    }

    assert_eq!(count, 500);
    assert!(short_stub_settlements >= 40);
    assert!(long_stub_settlements >= 20);
    println!("QuantLib 1.44 parity maxima over {count} bonds:");
    for (day_count, values) in &maxima {
        println!(
            "{day_count}: clean={:.6e}, accrued={:.6e}, moddur={:.6e}, convexity={:.6e}",
            values.clean, values.accrued, values.modified_duration, values.convexity
        );
    }
    assert!(
        failures.is_empty(),
        "{} cases exceeded tolerances; first failures:\n{}",
        failures.len(),
        failures
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
