use chrono::{Datelike, NaiveDate};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::calendar::{add_months_with_eom, days_in_month, is_leap_year};
use crate::error::EngineError;

/// Coupon payment frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Frequency {
    Annual,
    #[default]
    SemiAnnual,
    Quarterly,
    Monthly,
    Zero,
}

impl Frequency {
    /// Number of coupon periods per year (`0` for `Zero`).
    #[inline]
    pub fn periods_per_year(self) -> u32 {
        match self {
            Self::Annual => 1,
            Self::SemiAnnual => 2,
            Self::Quarterly => 4,
            Self::Monthly => 12,
            Self::Zero => 0,
        }
    }

    /// Number of months per regular period (`None` for `Zero`).
    #[inline]
    pub fn months_per_period(self) -> Option<i32> {
        match self {
            Self::Annual => Some(12),
            Self::SemiAnnual => Some(6),
            Self::Quarterly => Some(3),
            Self::Monthly => Some(1),
            Self::Zero => None,
        }
    }
}

/// Supported market day-count conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DayCountConvention {
    #[serde(rename = "ACT/360")]
    Act360,
    #[serde(rename = "ACT/365F")]
    Act365Fixed,
    #[serde(rename = "ACT/ACT_ISDA")]
    ActActIsda,
    #[serde(rename = "ACT/ACT_ICMA")]
    #[default]
    ActActIcma,
    #[serde(rename = "30/360_US")]
    Thirty360Us,
    #[serde(rename = "30E/360")]
    ThirtyE360,
    #[serde(rename = "30E/360_ISDA")]
    ThirtyE360Isda,
}

/// Context needed for schedule-sensitive conventions (`ACT/ACT_ICMA` and `30E/360_ISDA`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DayCountContext {
    pub ref_start: Option<NaiveDate>,
    pub ref_end: Option<NaiveDate>,
    pub frequency: Option<Frequency>,
    pub eom: bool,
    pub termination_date: Option<NaiveDate>,
}

/// Exact rational representation `num / den` for preserving decimal accuracy before conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RationalTerm {
    num: i128,
    den: i128,
}

/// Computes the day-count year fraction as `f64`.
pub fn year_fraction(
    convention: DayCountConvention,
    start: NaiveDate,
    end: NaiveDate,
    ctx: DayCountContext,
) -> Result<f64, EngineError> {
    if end < start {
        return Err(EngineError::InvalidDateRange {
            start: start.to_string(),
            end: end.to_string(),
        });
    }
    if start == end {
        return Ok(0.0);
    }

    let terms = year_fraction_terms(convention, start, end, ctx)?;
    let mut sum = 0.0_f64;
    for term in terms {
        sum += (term.num as f64) / (term.den as f64);
    }
    Ok(sum)
}

/// Computes the day-count year fraction in base-10 `Decimal` for exact accrued & coupon cash flows.
pub fn year_fraction_decimal(
    convention: DayCountConvention,
    start: NaiveDate,
    end: NaiveDate,
    ctx: DayCountContext,
) -> Result<Decimal, EngineError> {
    if end < start {
        return Err(EngineError::InvalidDateRange {
            start: start.to_string(),
            end: end.to_string(),
        });
    }
    if start == end {
        return Ok(Decimal::ZERO);
    }

    let terms = year_fraction_terms(convention, start, end, ctx)?;
    let mut acc = Decimal::ZERO;
    for term in terms {
        let num = Decimal::from(term.num);
        let den = Decimal::from(term.den);
        acc += num / den;
    }
    Ok(acc)
}

fn year_fraction_terms(
    convention: DayCountConvention,
    start: NaiveDate,
    end: NaiveDate,
    ctx: DayCountContext,
) -> Result<Vec<RationalTerm>, EngineError> {
    match convention {
        DayCountConvention::Act360 => Ok(vec![RationalTerm {
            num: (end - start).num_days() as i128,
            den: 360,
        }]),
        DayCountConvention::Act365Fixed => Ok(vec![RationalTerm {
            num: (end - start).num_days() as i128,
            den: 365,
        }]),
        DayCountConvention::ActActIsda => Ok(act_act_isda_terms(start, end)),
        DayCountConvention::ActActIcma => act_act_icma_terms(start, end, ctx),
        DayCountConvention::Thirty360Us => Ok(vec![RationalTerm {
            num: thirty_360_us_days(start, end) as i128,
            den: 360,
        }]),
        DayCountConvention::ThirtyE360 => Ok(vec![RationalTerm {
            num: thirty_e_360_days(start, end) as i128,
            den: 360,
        }]),
        DayCountConvention::ThirtyE360Isda => Ok(vec![RationalTerm {
            num: thirty_e_360_isda_days(start, end, ctx.termination_date) as i128,
            den: 360,
        }]),
    }
}

fn act_act_isda_terms(start: NaiveDate, end: NaiveDate) -> Vec<RationalTerm> {
    let y1 = start.year();
    let y2 = end.year();
    if y1 == y2 {
        let den = if is_leap_year(y1) { 366 } else { 365 };
        return vec![RationalTerm {
            num: (end - start).num_days() as i128,
            den,
        }];
    }

    let mut terms = Vec::with_capacity((y2 - y1 + 1) as usize);
    let jan1_next = NaiveDate::from_ymd_opt(y1 + 1, 1, 1).expect("valid Jan 1");
    terms.push(RationalTerm {
        num: (jan1_next - start).num_days() as i128,
        den: if is_leap_year(y1) { 366 } else { 365 },
    });

    if y2 - y1 > 1 {
        terms.push(RationalTerm {
            num: (y2 - y1 - 1) as i128,
            den: 1,
        });
    }

    let jan1_end = NaiveDate::from_ymd_opt(y2, 1, 1).expect("valid Jan 1");
    let tail_days = (end - jan1_end).num_days();
    if tail_days > 0 {
        terms.push(RationalTerm {
            num: tail_days as i128,
            den: if is_leap_year(y2) { 366 } else { 365 },
        });
    }
    terms
}

/// ICMA Rule 251: splits regular, short stub, and long stub intervals across notional periods.
fn act_act_icma_terms(
    start: NaiveDate,
    end: NaiveDate,
    ctx: DayCountContext,
) -> Result<Vec<RationalTerm>, EngineError> {
    let freq = ctx.frequency.unwrap_or(Frequency::Annual);
    if freq == Frequency::Zero {
        // Fallback to ISDA split when zero-coupon has no coupon frequency.
        return Ok(act_act_isda_terms(start, end));
    }

    let f = freq.periods_per_year() as i128;
    let step_months = freq
        .months_per_period()
        .expect("non-zero frequency has period months");

    let ref_start = ctx.ref_start.unwrap_or(start);
    let ref_end = ctx.ref_end.unwrap_or(end);
    if ref_end <= ref_start {
        return Err(EngineError::InvalidDayCountContext {
            convention: "ACT/ACT_ICMA".to_string(),
            reason: format!("reference end ({ref_end}) must exceed reference start ({ref_start})"),
        });
    }

    // Fast path for regular or single-period short stub inside [ref_start, ref_end].
    if start >= ref_start && end <= ref_end {
        let num = (end - start).num_days() as i128;
        let ref_days = (ref_end - ref_start).num_days() as i128;
        return Ok(vec![RationalTerm {
            num,
            den: f * ref_days,
        }]);
    }

    // Long stub or multi-period span: generate notional regular intervals anchored at `ref_end`
    // (or `ref_start` for back stubs) and sum overlap across each notional period.
    let mut terms = Vec::new();
    if start < ref_start {
        // Walk backward from ref_end to cover `start`.
        let mut cursor_end = ref_end;
        let mut k = 1_i32;
        while cursor_end > start {
            let cursor_start = add_months_with_eom(ref_end, -k * step_months, ctx.eom);
            let seg_start = start.max(cursor_start);
            let seg_end = end.min(cursor_end);
            if seg_end > seg_start {
                let ref_days = (cursor_end - cursor_start).num_days() as i128;
                terms.push(RationalTerm {
                    num: (seg_end - seg_start).num_days() as i128,
                    den: f * ref_days,
                });
            }
            cursor_end = cursor_start;
            k += 1;
        }
    } else {
        // Walk forward from ref_start to cover `end`.
        let mut cursor_start = ref_start;
        let mut k = 1_i32;
        while cursor_start < end {
            let cursor_end = add_months_with_eom(ref_start, k * step_months, ctx.eom);
            let seg_start = start.max(cursor_start);
            let seg_end = end.min(cursor_end);
            if seg_end > seg_start {
                let ref_days = (cursor_end - cursor_start).num_days() as i128;
                terms.push(RationalTerm {
                    num: (seg_end - seg_start).num_days() as i128,
                    den: f * ref_days,
                });
            }
            cursor_start = cursor_end;
            k += 1;
        }
    }

    Ok(terms)
}

fn thirty_360_us_days(start: NaiveDate, end: NaiveDate) -> i64 {
    let (y1, m1, mut d1) = (
        start.year() as i64,
        start.month() as i64,
        start.day() as i64,
    );
    let (y2, m2, mut d2) = (end.year() as i64, end.month() as i64, end.day() as i64);

    let start_is_last_feb = m1 == 2 && d1 == days_in_month(start.year(), 2) as i64;
    let end_is_last_feb = m2 == 2 && d2 == days_in_month(end.year(), 2) as i64;

    if start_is_last_feb && end_is_last_feb {
        d2 = 30;
    }
    if start_is_last_feb {
        d1 = 30;
    }
    if d2 == 31 && (d1 == 30 || d1 == 31) {
        d2 = 30;
    }
    if d1 == 31 {
        d1 = 30;
    }

    360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
}

fn thirty_e_360_days(start: NaiveDate, end: NaiveDate) -> i64 {
    let (y1, m1, mut d1) = (
        start.year() as i64,
        start.month() as i64,
        start.day() as i64,
    );
    let (y2, m2, mut d2) = (end.year() as i64, end.month() as i64, end.day() as i64);

    if d1 == 31 {
        d1 = 30;
    }
    if d2 == 31 {
        d2 = 30;
    }

    360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
}

fn thirty_e_360_isda_days(
    start: NaiveDate,
    end: NaiveDate,
    termination_date: Option<NaiveDate>,
) -> i64 {
    let (y1, m1, mut d1) = (
        start.year() as i64,
        start.month() as i64,
        start.day() as i64,
    );
    let (y2, m2, mut d2) = (end.year() as i64, end.month() as i64, end.day() as i64);

    if d1 == 31 || (m1 == 2 && d1 == days_in_month(start.year(), 2) as i64) {
        d1 = 30;
    }
    let end_is_maturity = termination_date.is_some_and(|t| t == end);
    if d2 == 31 || (!end_is_maturity && m2 == 2 && d2 == days_in_month(end.year(), 2) as i64) {
        d2 = 30;
    }

    360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
}
