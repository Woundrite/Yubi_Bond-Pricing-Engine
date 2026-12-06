use chrono::NaiveDate;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::calendar::{add_months_with_eom, BusinessDayConvention, CalendarRegistry};
use crate::daycount::{
    year_fraction, year_fraction_decimal, DayCountContext, DayCountConvention, Frequency,
};
use crate::error::EngineError;

/// Stub placement strategy when maturity - dated_date is not an exact multiple of coupon period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StubRule {
    #[default]
    ShortFront,
    LongFront,
    ShortBack,
    LongBack,
}

/// Schedule construction rules for a bond term sheet.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScheduleConfig {
    pub frequency: Frequency,
    #[serde(default)]
    pub stub_rule: StubRule,
    #[serde(default)]
    pub accrual_convention: BusinessDayConvention,
    #[serde(default = "default_payment_convention")]
    pub payment_convention: BusinessDayConvention,
    #[serde(default = "default_calendar_id")]
    pub calendar_id: String,
    #[serde(default)]
    pub end_of_month: bool,
    #[serde(default)]
    pub first_coupon_date: Option<NaiveDate>,
    #[serde(default)]
    pub penultimate_coupon_date: Option<NaiveDate>,
}

fn default_payment_convention() -> BusinessDayConvention {
    BusinessDayConvention::ModifiedFollowing
}

fn default_calendar_id() -> String {
    "WEEKENDS_ONLY".to_string()
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            frequency: Frequency::SemiAnnual,
            stub_rule: StubRule::ShortFront,
            accrual_convention: BusinessDayConvention::Unadjusted,
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            calendar_id: "WEEKENDS_ONLY".to_string(),
            end_of_month: false,
            first_coupon_date: None,
            penultimate_coupon_date: None,
        }
    }
}

/// One generated accrual and payment period in a bond schedule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CouponPeriod {
    pub period_index: usize,
    pub unadjusted_start: NaiveDate,
    pub unadjusted_end: NaiveDate,
    pub accrual_start: NaiveDate,
    pub accrual_end: NaiveDate,
    pub payment_date: NaiveDate,
    pub ref_start: NaiveDate,
    pub ref_end: NaiveDate,
    pub ex_dividend_date: Option<NaiveDate>,
    pub is_stub: bool,
}

impl CouponPeriod {
    /// Returns the day-count year fraction for the full accrual period `[accrual_start, accrual_end]`.
    pub fn accrual_fraction(
        &self,
        day_count: DayCountConvention,
        frequency: Frequency,
        eom: bool,
        termination_date: NaiveDate,
    ) -> Result<f64, EngineError> {
        year_fraction(
            day_count,
            self.accrual_start,
            self.accrual_end,
            DayCountContext {
                ref_start: Some(self.ref_start),
                ref_end: Some(self.ref_end),
                frequency: Some(frequency),
                eom,
                termination_date: Some(termination_date),
            },
        )
    }

    /// Returns the base-10 Decimal year fraction for `[sub_start, sub_end]` inside this period.
    pub fn subperiod_fraction_decimal(
        &self,
        day_count: DayCountConvention,
        frequency: Frequency,
        eom: bool,
        termination_date: NaiveDate,
        sub_start: NaiveDate,
        sub_end: NaiveDate,
    ) -> Result<Decimal, EngineError> {
        year_fraction_decimal(
            day_count,
            sub_start,
            sub_end,
            DayCountContext {
                ref_start: Some(self.ref_start),
                ref_end: Some(self.ref_end),
                frequency: Some(frequency),
                eom,
                termination_date: Some(termination_date),
            },
        )
    }
}

/// Generates a deterministic, validated schedule of coupon periods.
pub fn generate_schedule(
    bond_id: &str,
    dated_date: NaiveDate,
    maturity_date: NaiveDate,
    ex_dividend_days: u32,
    cfg: &ScheduleConfig,
    calendars: &CalendarRegistry,
) -> Result<Vec<CouponPeriod>, EngineError> {
    if maturity_date <= dated_date {
        return Err(EngineError::InvalidTermSheet {
            bond_id: bond_id.to_string(),
            reason: format!(
                "maturity_date ({maturity_date}) must be after dated_date ({dated_date})"
            ),
        });
    }

    let cal = calendars.get(&cfg.calendar_id)?;

    if cfg.frequency == Frequency::Zero {
        let acc_start = cal.adjust(dated_date, cfg.accrual_convention);
        let acc_end = cal.adjust(maturity_date, cfg.accrual_convention);
        let pay_date = cal.adjust(maturity_date, cfg.payment_convention);
        return Ok(vec![CouponPeriod {
            period_index: 0,
            unadjusted_start: dated_date,
            unadjusted_end: maturity_date,
            accrual_start: acc_start,
            accrual_end: acc_end,
            payment_date: pay_date,
            ref_start: dated_date,
            ref_end: maturity_date,
            ex_dividend_date: None,
            is_stub: false,
        }]);
    }

    let step_months = cfg
        .frequency
        .months_per_period()
        .expect("periodic frequency has months");

    let (unadj_dates, front_ref, back_ref) =
        build_unadjusted_dates(bond_id, dated_date, maturity_date, step_months, cfg)?;

    let mut periods = Vec::with_capacity(unadj_dates.len().saturating_sub(1));
    let last_idx = unadj_dates.len() - 2;

    for idx in 0..=last_idx {
        let u_start = unadj_dates[idx];
        let u_end = unadj_dates[idx + 1];

        let acc_start = cal.adjust(u_start, cfg.accrual_convention);
        let acc_end = cal.adjust(u_end, cfg.accrual_convention);
        if acc_end <= acc_start {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond_id.to_string(),
                reason: format!(
                    "adjusted accrual period {idx} collapsed: {acc_start} >= {acc_end}"
                ),
            });
        }
        let pay_date = cal.adjust(u_end, cfg.payment_convention);

        // Determine notional ICMA reference period [ref_start, ref_end] and stub flag.
        let (ref_start, ref_end, is_stub) = if idx == 0 {
            if let Some((r_s, r_e)) = front_ref {
                (r_s, r_e, u_start != r_s || u_end != r_e)
            } else {
                (u_start, u_end, false)
            }
        } else if idx == last_idx {
            if let Some((r_s, r_e)) = back_ref {
                (r_s, r_e, u_start != r_s || u_end != r_e)
            } else {
                (u_start, u_end, false)
            }
        } else {
            (u_start, u_end, false)
        };

        let ex_dividend_date = if ex_dividend_days > 0 {
            Some(cal.shift_business_days(pay_date, -(ex_dividend_days as i32)))
        } else {
            None
        };

        periods.push(CouponPeriod {
            period_index: idx,
            unadjusted_start: u_start,
            unadjusted_end: u_end,
            accrual_start: acc_start,
            accrual_end: acc_end,
            payment_date: pay_date,
            ref_start,
            ref_end,
            ex_dividend_date,
            is_stub,
        });
    }

    Ok(periods)
}

type UnadjSchedule = (
    Vec<NaiveDate>,
    Option<(NaiveDate, NaiveDate)>,
    Option<(NaiveDate, NaiveDate)>,
);

fn build_unadjusted_dates(
    bond_id: &str,
    dated_date: NaiveDate,
    maturity_date: NaiveDate,
    step_months: i32,
    cfg: &ScheduleConfig,
) -> Result<UnadjSchedule, EngineError> {
    if let Some(first_cpn) = cfg.first_coupon_date {
        if first_cpn <= dated_date || first_cpn > maturity_date {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond_id.to_string(),
                reason: format!(
                    "first_coupon_date ({first_cpn}) must be in ({dated_date}, {maturity_date}]"
                ),
            });
        }
    }
    if let Some(penultimate) = cfg.penultimate_coupon_date {
        if penultimate < dated_date || penultimate >= maturity_date {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond_id.to_string(),
                reason: format!(
                    "penultimate_coupon_date ({penultimate}) must be in [{dated_date}, {maturity_date})"
                ),
            });
        }
    }

    if cfg.first_coupon_date.is_some() || cfg.penultimate_coupon_date.is_some() {
        let inner_start = cfg.first_coupon_date.unwrap_or(dated_date);
        let inner_end = cfg.penultimate_coupon_date.unwrap_or(maturity_date);
        if inner_end < inner_start {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond_id.to_string(),
                reason: "penultimate_coupon_date precedes first_coupon_date".to_string(),
            });
        }
        let mut dates = Vec::new();
        if cfg.first_coupon_date.is_some() {
            dates.push(dated_date);
        }
        let middle =
            generate_regular_backward(inner_start, inner_end, step_months, cfg.end_of_month);
        if middle.first().copied() != Some(inner_start) {
            return Err(EngineError::InvalidTermSheet {
                bond_id: bond_id.to_string(),
                reason: format!(
                    "explicit stub boundaries ({inner_start} -> {inner_end}) do not align to regular {step_months}-month intervals"
                ),
            });
        }
        dates.extend(middle);
        if cfg.penultimate_coupon_date.is_some() {
            dates.push(maturity_date);
        }
        let front_ref = cfg.first_coupon_date.map(|fc| {
            let ref_s = add_months_with_eom(fc, -step_months, cfg.end_of_month);
            (ref_s, fc)
        });
        let back_ref = cfg.penultimate_coupon_date.map(|pc| {
            let ref_e = add_months_with_eom(pc, step_months, cfg.end_of_month);
            (pc, ref_e)
        });
        return Ok((dates, front_ref, back_ref));
    }

    match cfg.stub_rule {
        StubRule::ShortFront | StubRule::LongFront => {
            let mut rev = vec![maturity_date];
            let mut k = 1_i32;
            loop {
                let d = add_months_with_eom(maturity_date, -k * step_months, cfg.end_of_month);
                if d <= dated_date {
                    break;
                }
                rev.push(d);
                k += 1;
            }
            rev.reverse();
            let first_regular = rev[0];
            let notional_prior =
                add_months_with_eom(maturity_date, -k * step_months, cfg.end_of_month);

            if notional_prior == dated_date {
                let mut dates = Vec::with_capacity(rev.len() + 1);
                dates.push(dated_date);
                dates.extend(rev);
                return Ok((dates, None, None));
            }

            if cfg.stub_rule == StubRule::LongFront && rev.len() >= 2 {
                // Merge stub with the first regular period so dates[1] is rev[1].
                let second_regular = rev[1];
                let mut dates = Vec::with_capacity(rev.len());
                dates.push(dated_date);
                dates.extend_from_slice(&rev[1..]);
                return Ok((dates, Some((first_regular, second_regular)), None));
            }

            let mut dates = Vec::with_capacity(rev.len() + 1);
            dates.push(dated_date);
            dates.extend(rev);
            Ok((dates, Some((notional_prior, first_regular)), None))
        }
        StubRule::ShortBack | StubRule::LongBack => {
            let mut dates = vec![dated_date];
            let mut k = 1_i32;
            loop {
                let d = add_months_with_eom(dated_date, k * step_months, cfg.end_of_month);
                if d >= maturity_date {
                    break;
                }
                dates.push(d);
                k += 1;
            }
            let last_regular = *dates.last().expect("dates non-empty");
            let notional_next = add_months_with_eom(dated_date, k * step_months, cfg.end_of_month);

            if notional_next == maturity_date {
                dates.push(maturity_date);
                return Ok((dates, None, None));
            }

            if cfg.stub_rule == StubRule::LongBack && dates.len() >= 2 {
                let penultimate_regular = dates[dates.len() - 2];
                dates.pop();
                dates.push(maturity_date);
                return Ok((dates, None, Some((penultimate_regular, last_regular))));
            }

            dates.push(maturity_date);
            Ok((dates, None, Some((last_regular, notional_next))))
        }
    }
}

fn generate_regular_backward(
    start: NaiveDate,
    end: NaiveDate,
    step_months: i32,
    eom: bool,
) -> Vec<NaiveDate> {
    let mut rev = vec![end];
    let mut k = 1_i32;
    loop {
        let d = add_months_with_eom(end, -k * step_months, eom);
        if d < start {
            break;
        }
        rev.push(d);
        if d == start {
            break;
        }
        k += 1;
    }
    rev.reverse();
    rev
}
