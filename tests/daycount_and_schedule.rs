use chrono::NaiveDate;
use yubi_engine::calendar::{
    add_months_with_eom, BusinessDayConvention, CalendarRegistry, HolidayCalendar, WeekendRule,
};
use yubi_engine::daycount::{year_fraction, DayCountContext, DayCountConvention, Frequency};
use yubi_engine::schedule::{generate_schedule, ScheduleConfig, StubRule};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).expect("valid test date")
}

#[test]
fn daycount_act360_act365_and_isda_leap_split() {
    let f360 = year_fraction(
        DayCountConvention::Act360,
        d(2024, 1, 1),
        d(2024, 7, 1),
        DayCountContext::default(),
    )
    .unwrap();
    assert!((f360 - 182.0 / 360.0).abs() < 1e-12);

    let f365 = year_fraction(
        DayCountConvention::Act365Fixed,
        d(2024, 1, 1),
        d(2024, 7, 1),
        DayCountContext::default(),
    )
    .unwrap();
    assert!((f365 - 182.0 / 365.0).abs() < 1e-12);

    // Spanning leap year 2024 into non-leap 2025: 184/366 + 181/365.
    let isda = year_fraction(
        DayCountConvention::ActActIsda,
        d(2024, 7, 1),
        d(2025, 7, 1),
        DayCountContext::default(),
    )
    .unwrap();
    let expected = 184.0 / 366.0 + 181.0 / 365.0;
    assert!((isda - expected).abs() < 1e-12);
}

#[test]
fn daycount_icma_regular_short_stub_and_long_stub() {
    // Regular semi-annual period always yields exact 0.5 regardless of 181/182/184 days.
    let reg = year_fraction(
        DayCountConvention::ActActIcma,
        d(2026, 1, 15),
        d(2026, 7, 15),
        DayCountContext {
            ref_start: Some(d(2026, 1, 15)),
            ref_end: Some(d(2026, 7, 15)),
            frequency: Some(Frequency::SemiAnnual),
            eom: false,
            termination_date: None,
        },
    )
    .unwrap();
    assert!((reg - 0.5).abs() < 1e-14);

    // Long front stub (9 months: 2025-01-15 to 2025-10-15) with notional boundary 2025-04-15.
    let long_stub = year_fraction(
        DayCountConvention::ActActIcma,
        d(2025, 1, 15),
        d(2025, 10, 15),
        DayCountContext {
            ref_start: Some(d(2025, 4, 15)),
            ref_end: Some(d(2025, 10, 15)),
            frequency: Some(Frequency::SemiAnnual),
            eom: false,
            termination_date: None,
        },
    )
    .unwrap();
    let prior_days = (d(2025, 4, 15) - d(2024, 10, 15)).num_days() as f64;
    let overlap_prior = (d(2025, 4, 15) - d(2025, 1, 15)).num_days() as f64;
    let expected = overlap_prior / (2.0 * prior_days) + 0.5;
    assert!((long_stub - expected).abs() < 1e-12);
}

#[test]
fn daycount_thirty_360_us_vs_euro_feb_eom() {
    // Feb 28 (non-leap) to Mar 31 under US 30/360 adjusts d1=30 and d2=30 -> 30/360 = 1/12? Wait:
    // Feb 28 2025 is last day of Feb -> d1=30; d2=31 with d1=30 -> d2=30 => (30*1 + 0)/360 = 30/360.
    let us = year_fraction(
        DayCountConvention::Thirty360Us,
        d(2025, 2, 28),
        d(2025, 3, 31),
        DayCountContext::default(),
    )
    .unwrap();
    assert!((us - 30.0 / 360.0).abs() < 1e-12);

    // Eurobond 30E/360 leaves d1=28, sets d2=30 -> 32/360.
    let euro = year_fraction(
        DayCountConvention::ThirtyE360,
        d(2025, 2, 28),
        d(2025, 3, 31),
        DayCountContext::default(),
    )
    .unwrap();
    assert!((euro - 32.0 / 360.0).abs() < 1e-12);
}

#[test]
fn schedule_eom_preserves_month_end_across_leap_feb_without_drift() {
    assert_eq!(add_months_with_eom(d(2028, 2, 29), 6, true), d(2028, 8, 31));
    assert_eq!(
        add_months_with_eom(d(2028, 8, 31), -6, true),
        d(2028, 2, 29)
    );

    let cal = CalendarRegistry::with_defaults();
    let cfg = ScheduleConfig {
        frequency: Frequency::SemiAnnual,
        stub_rule: StubRule::ShortFront,
        accrual_convention: BusinessDayConvention::Unadjusted,
        payment_convention: BusinessDayConvention::ModifiedFollowing,
        calendar_id: "WEEKENDS_ONLY".to_string(),
        end_of_month: true,
        first_coupon_date: None,
        penultimate_coupon_date: None,
    };
    let sched =
        generate_schedule("EOM_TEST", d(2027, 2, 28), d(2029, 2, 28), 0, &cfg, &cal).unwrap();
    assert_eq!(sched.len(), 4);
    assert_eq!(sched[1].unadjusted_end, d(2028, 2, 29));
    assert_eq!(sched[2].unadjusted_end, d(2028, 8, 31));
    assert_eq!(sched[3].unadjusted_end, d(2029, 2, 28));
    assert!(sched.iter().all(|p| !p.is_stub));
}

#[test]
fn modified_following_rolls_back_at_month_end_and_ex_div_shifts_business_days() {
    let mut reg = CalendarRegistry::with_defaults();
    reg.insert(HolidayCalendar::new(
        "TEST_CAL",
        WeekendRule::SatSun,
        vec![d(2026, 5, 1)],
    ));
    let cal = reg.get("TEST_CAL").unwrap();
    // 2026-05-31 is Sunday; Following -> June 1; ModifiedFollowing must roll back to Friday May 29!
    assert_eq!(
        cal.adjust(d(2026, 5, 31), BusinessDayConvention::ModifiedFollowing),
        d(2026, 5, 29)
    );
    // Shifting backward 2 business days from 2026-05-04 (Mon), skipping Sun, Sat, and May 1 holiday -> Apr 29.
    assert_eq!(cal.shift_business_days(d(2026, 5, 4), -2), d(2026, 4, 29));
}
