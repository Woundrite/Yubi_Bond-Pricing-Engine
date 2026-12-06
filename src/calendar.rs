use std::collections::BTreeMap;

use chrono::{Datelike, Days, NaiveDate, Weekday};
use serde::{Deserialize, Serialize};

use crate::error::EngineError;

/// Weekend convention for a financial calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WeekendRule {
    #[default]
    SatSun,
    FriSat,
    SunOnly,
    None,
}

/// Business-day adjustment rule applied to accrual or payment dates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BusinessDayConvention {
    Unadjusted,
    Following,
    #[default]
    ModifiedFollowing,
    Preceding,
    ModifiedPreceding,
}

/// Input specification for defining a calendar in a market snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HolidayCalendarSpec {
    pub id: String,
    #[serde(default)]
    pub weekend_rule: WeekendRule,
    #[serde(default)]
    pub holidays: Vec<NaiveDate>,
}

/// Deterministic holiday calendar backed by a sorted, deduplicated holiday vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HolidayCalendar {
    pub id: String,
    pub weekend_rule: WeekendRule,
    holidays: Vec<NaiveDate>,
}

impl HolidayCalendar {
    /// Builds a calendar from a weekend rule and holiday dates.
    pub fn new(
        id: impl Into<String>,
        weekend_rule: WeekendRule,
        mut holidays: Vec<NaiveDate>,
    ) -> Self {
        holidays.sort_unstable();
        holidays.dedup();
        Self {
            id: id.into(),
            weekend_rule,
            holidays,
        }
    }

    /// Creates a calendar with no holidays and the specified weekend rule.
    pub fn weekends_only(id: impl Into<String>, weekend_rule: WeekendRule) -> Self {
        Self::new(id, weekend_rule, Vec::new())
    }

    /// Returns true when the given date falls on a configured weekend.
    pub fn is_weekend(&self, date: NaiveDate) -> bool {
        let wd = date.weekday();
        match self.weekend_rule {
            WeekendRule::SatSun => matches!(wd, Weekday::Sat | Weekday::Sun),
            WeekendRule::FriSat => matches!(wd, Weekday::Fri | Weekday::Sat),
            WeekendRule::SunOnly => wd == Weekday::Sun,
            WeekendRule::None => false,
        }
    }

    /// Returns true when the given date is a valid business day.
    pub fn is_business_day(&self, date: NaiveDate) -> bool {
        !self.is_weekend(date) && self.holidays.binary_search(&date).is_err()
    }

    /// Adjusts `date` according to `convention`.
    pub fn adjust(&self, date: NaiveDate, convention: BusinessDayConvention) -> NaiveDate {
        match convention {
            BusinessDayConvention::Unadjusted => date,
            BusinessDayConvention::Following => self.advance_until_business_day(date, true),
            BusinessDayConvention::Preceding => self.advance_until_business_day(date, false),
            BusinessDayConvention::ModifiedFollowing => {
                let shifted = self.advance_until_business_day(date, true);
                if shifted.month() != date.month() {
                    self.advance_until_business_day(date, false)
                } else {
                    shifted
                }
            }
            BusinessDayConvention::ModifiedPreceding => {
                let shifted = self.advance_until_business_day(date, false);
                if shifted.month() != date.month() {
                    self.advance_until_business_day(date, true)
                } else {
                    shifted
                }
            }
        }
    }

    /// Shifts `date` forward (`offset > 0`) or backward (`offset < 0`) by `offset` business days.
    pub fn shift_business_days(&self, mut date: NaiveDate, offset: i32) -> NaiveDate {
        if offset == 0 {
            return date;
        }
        let step_forward = offset > 0;
        let mut remaining = offset.abs();
        while remaining > 0 {
            date = step_day(date, step_forward);
            if self.is_business_day(date) {
                remaining -= 1;
            }
        }
        date
    }

    fn advance_until_business_day(&self, mut date: NaiveDate, forward: bool) -> NaiveDate {
        // Bound prevents infinite loops on pathological all-holiday configs.
        for _ in 0..3660 {
            if self.is_business_day(date) {
                return date;
            }
            date = step_day(date, forward);
        }
        date
    }
}

/// Deterministic registry of calendars keyed by identifier.
#[derive(Debug, Clone, Default)]
pub struct CalendarRegistry {
    calendars: BTreeMap<String, HolidayCalendar>,
}

impl CalendarRegistry {
    /// Initializes standard baseline calendars (`NONE`, `WEEKENDS_ONLY`, `IN_FBIL`, `US`, `TARGET`)
    /// with no hardcoded holiday dates; holidays are supplied explicitly via market data.
    pub fn with_defaults() -> Self {
        let mut reg = Self::default();
        reg.insert(HolidayCalendar::weekends_only("NONE", WeekendRule::None));
        reg.insert(HolidayCalendar::weekends_only(
            "WEEKENDS_ONLY",
            WeekendRule::SatSun,
        ));
        reg.insert(HolidayCalendar::weekends_only(
            "IN_FBIL",
            WeekendRule::SatSun,
        ));
        reg.insert(HolidayCalendar::weekends_only("US", WeekendRule::SatSun));
        reg.insert(HolidayCalendar::weekends_only(
            "TARGET",
            WeekendRule::SatSun,
        ));
        reg
    }

    pub fn insert(&mut self, calendar: HolidayCalendar) {
        self.calendars.insert(calendar.id.clone(), calendar);
    }

    pub fn register_spec(&mut self, spec: &HolidayCalendarSpec) {
        self.insert(HolidayCalendar::new(
            spec.id.clone(),
            spec.weekend_rule,
            spec.holidays.clone(),
        ));
    }

    pub fn get(&self, id: &str) -> Result<&HolidayCalendar, EngineError> {
        self.calendars
            .get(id)
            .ok_or_else(|| EngineError::UnknownCalendar(id.to_string()))
    }
}

/// Returns whether `year` is a Gregorian leap year.
#[inline]
pub fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Number of days in `(year, month)` (`1 <= month <= 12`).
#[inline]
pub fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => unreachable!("month out of 1..=12 range: {month}"),
    }
}

/// Returns true if `date` is the last calendar day of its month.
#[inline]
pub fn is_end_of_month(date: NaiveDate) -> bool {
    date.day() == days_in_month(date.year(), date.month())
}

/// Adds `months` (positive or negative) to `anchor`, preserving End-of-Month if `eom && is_end_of_month(anchor)`.
pub fn add_months_with_eom(anchor: NaiveDate, months: i32, eom: bool) -> NaiveDate {
    let total_months = anchor.year() * 12 + (anchor.month() as i32 - 1) + months;
    let target_year = total_months.div_euclid(12);
    let target_month = (total_months.rem_euclid(12) + 1) as u32;
    let max_day = days_in_month(target_year, target_month);
    let target_day = if eom && is_end_of_month(anchor) {
        max_day
    } else {
        anchor.day().min(max_day)
    };
    NaiveDate::from_ymd_opt(target_year, target_month, target_day)
        .expect("target date clamped to valid days_in_month")
}

#[inline]
fn step_day(date: NaiveDate, forward: bool) -> NaiveDate {
    if forward {
        date.checked_add_days(Days::new(1))
            .expect("date overflow stepping forward")
    } else {
        date.checked_sub_days(Days::new(1))
            .expect("date underflow stepping backward")
    }
}
