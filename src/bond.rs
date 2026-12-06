use chrono::NaiveDate;
use rust_decimal::prelude::ToPrimitive;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::curve::MarketSnapshot;
use crate::daycount::{year_fraction, DayCountContext, DayCountConvention, Frequency};
use crate::error::EngineError;
use crate::schedule::{generate_schedule, CouponPeriod, ScheduleConfig};

/// Rate step effective from `effective_date` onward.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RateStep {
    pub effective_date: NaiveDate,
    pub annual_rate: Decimal,
}

/// Known historical index fixing for a floating-rate note.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HistoricalFixing {
    pub fixing_date: NaiveDate,
    pub rate: Decimal,
}

/// Coupon payment rule for a bond term sheet.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "coupon_type", rename_all = "snake_case")]
pub enum CouponSpec {
    Fixed {
        annual_rate: Decimal,
    },
    ZeroCoupon,
    StepUp {
        initial_rate: Decimal,
        steps: Vec<RateStep>,
    },
    Floating {
        benchmark_curve_id: String,
        #[serde(default)]
        spread_bps: Decimal,
        #[serde(default)]
        floor_rate: Option<Decimal>,
        #[serde(default)]
        cap_rate: Option<Decimal>,
        #[serde(default = "default_fixing_lag")]
        fixing_lag_days: i32,
        #[serde(default)]
        historical_fixings: Vec<HistoricalFixing>,
    },
}

fn default_fixing_lag() -> i32 {
    2
}

/// Scheduled principal redemption rule.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(tag = "amortization_type", rename_all = "snake_case")]
pub enum AmortizationSpec {
    #[default]
    Bullet,
    Scheduled {
        principal_payments: Vec<PrincipalPayment>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrincipalPayment {
    pub payment_date: NaiveDate,
    pub amount: Decimal,
}

/// Deterministic call or put schedule entry (strike quoted as % of remaining notional, e.g. 100.0).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OptionEvent {
    pub exercise_date: NaiveDate,
    pub strike_price_pct: Decimal,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct EmbeddedOptionSpec {
    #[serde(default)]
    pub call_schedule: Vec<OptionEvent>,
    #[serde(default)]
    pub put_schedule: Vec<OptionEvent>,
}

/// Complete fixed-income instrument term sheet.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BondTermSheet {
    pub id: String,
    #[serde(default = "default_currency")]
    pub currency: String,
    #[serde(default = "default_face_value")]
    pub face_value: Decimal,
    pub issue_date: NaiveDate,
    pub dated_date: NaiveDate,
    pub maturity_date: NaiveDate,
    pub schedule: ScheduleConfig,
    pub day_count: DayCountConvention,
    #[serde(default = "default_settlement_days")]
    pub settlement_days: i32,
    #[serde(default)]
    pub ex_dividend_days: u32,
    #[serde(default)]
    pub benchmark_curve_id: Option<String>,
    pub coupon_spec: CouponSpec,
    #[serde(default)]
    pub amortization: AmortizationSpec,
    #[serde(default)]
    pub embedded_options: EmbeddedOptionSpec,
    #[serde(default = "default_price_scale")]
    pub price_rounding_scale: u32,
}

fn default_currency() -> String {
    "INR".to_string()
}

fn default_face_value() -> Decimal {
    Decimal::from(100)
}

fn default_settlement_days() -> i32 {
    1
}

fn default_price_scale() -> u32 {
    6
}

/// One resolved deterministic cash flow (in percentage of initial face value and full face currency).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedCashFlow {
    pub period_index: usize,
    pub accrual_start: NaiveDate,
    pub accrual_end: NaiveDate,
    pub payment_date: NaiveDate,
    pub ex_dividend_date: Option<NaiveDate>,
    pub year_fraction: f64,
    pub annual_coupon_rate: Decimal,
    pub remaining_notional_pct: Decimal,
    pub coupon_pct: Decimal,
    pub principal_pct: Decimal,
    pub total_pct: Decimal,
    pub is_stub: bool,
}

/// Resolved bond schedule along with exact accrued interest at `settlement_date`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSchedule {
    pub settlement_date: NaiveDate,
    pub periods: Vec<CouponPeriod>,
    pub cash_flows: Vec<ResolvedCashFlow>,
    pub accrued_interest_pct: Decimal,
    pub active_period_index: Option<usize>,
    pub active_period_remaining_fraction: f64,
    pub active_period_full_fraction: f64,
}

impl BondTermSheet {
    /// Validates static term-sheet invariants prior to schedule generation or pricing.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.face_value <= Decimal::ZERO {
            return Err(EngineError::InvalidTermSheet {
                bond_id: self.id.clone(),
                reason: "face_value must be strictly positive".to_string(),
            });
        }
        if self.dated_date < self.issue_date {
            return Err(EngineError::InvalidTermSheet {
                bond_id: self.id.clone(),
                reason: format!(
                    "dated_date ({}) cannot precede issue_date ({})",
                    self.dated_date, self.issue_date
                ),
            });
        }
        if self.maturity_date <= self.dated_date {
            return Err(EngineError::InvalidTermSheet {
                bond_id: self.id.clone(),
                reason: format!(
                    "maturity_date ({}) must exceed dated_date ({})",
                    self.maturity_date, self.dated_date
                ),
            });
        }
        if let CouponSpec::ZeroCoupon = self.coupon_spec {
            if self.schedule.frequency != Frequency::Zero {
                return Err(EngineError::InvalidTermSheet {
                    bond_id: self.id.clone(),
                    reason: "ZeroCoupon bond must specify schedule.frequency = zero".to_string(),
                });
            }
        }
        if let CouponSpec::StepUp { steps, .. } = &self.coupon_spec {
            for win in steps.windows(2) {
                if win[1].effective_date <= win[0].effective_date {
                    return Err(EngineError::InvalidTermSheet {
                        bond_id: self.id.clone(),
                        reason: "step-up effective_date entries must be strictly ascending"
                            .to_string(),
                    });
                }
            }
        }
        if let AmortizationSpec::Scheduled { principal_payments } = &self.amortization {
            let mut sum = Decimal::ZERO;
            for p in principal_payments {
                if p.amount <= Decimal::ZERO {
                    return Err(EngineError::InvalidTermSheet {
                        bond_id: self.id.clone(),
                        reason: "amortization principal amounts must be positive".to_string(),
                    });
                }
                if p.payment_date <= self.dated_date || p.payment_date > self.maturity_date {
                    return Err(EngineError::InvalidTermSheet {
                        bond_id: self.id.clone(),
                        reason: format!(
                            "amortization date {} outside (dated_date, maturity_date]",
                            p.payment_date
                        ),
                    });
                }
                sum += p.amount;
            }
            if sum != self.face_value {
                return Err(EngineError::InvalidTermSheet {
                    bond_id: self.id.clone(),
                    reason: format!(
                        "scheduled principal repayments ({sum}) must sum exactly to face_value ({})",
                        self.face_value
                    ),
                });
            }
        }
        for opt in self
            .embedded_options
            .call_schedule
            .iter()
            .chain(self.embedded_options.put_schedule.iter())
        {
            if opt.exercise_date <= self.dated_date || opt.exercise_date >= self.maturity_date {
                return Err(EngineError::InvalidTermSheet {
                    bond_id: self.id.clone(),
                    reason: format!(
                        "option exercise_date ({}) must lie strictly inside (dated_date, maturity_date)",
                        opt.exercise_date
                    ),
                });
            }
            if opt.strike_price_pct <= Decimal::ZERO {
                return Err(EngineError::InvalidTermSheet {
                    bond_id: self.id.clone(),
                    reason: "option strike_price_pct must be positive".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Resolves effective settlement date from `market.valuation_date` and `settlement_days`.
    pub fn default_settlement_date(
        &self,
        market: &MarketSnapshot,
    ) -> Result<NaiveDate, EngineError> {
        let cal = market.calendars.get(&self.schedule.calendar_id)?;
        Ok(cal.shift_business_days(market.valuation_date, self.settlement_days))
    }

    /// Generates all cash flows and computes exact accrued interest as of `settlement_date`.
    pub fn resolve_schedule(
        &self,
        market: &MarketSnapshot,
        settlement_date: NaiveDate,
    ) -> Result<ResolvedSchedule, EngineError> {
        self.validate()?;
        let periods = generate_schedule(
            &self.id,
            self.dated_date,
            self.maturity_date,
            self.ex_dividend_days,
            &self.schedule,
            &market.calendars,
        )?;
        let cal = market.calendars.get(&self.schedule.calendar_id)?;

        let hundred = Decimal::from(100);
        let mut remaining_pct = hundred;
        let mut cash_flows = Vec::with_capacity(periods.len());

        let mut accrued_interest_pct = Decimal::ZERO;
        let mut active_period_index = None;
        let mut active_period_remaining_fraction = 1.0_f64;
        let mut active_period_full_fraction = 1.0_f64;

        let last_idx = periods.len() - 1;
        for (idx, period) in periods.iter().enumerate() {
            let dcf_dec = period.subperiod_fraction_decimal(
                self.day_count,
                self.schedule.frequency,
                self.schedule.end_of_month,
                self.maturity_date,
                period.accrual_start,
                period.accrual_end,
            )?;
            let dcf_f64 = period.accrual_fraction(
                self.day_count,
                self.schedule.frequency,
                self.schedule.end_of_month,
                self.maturity_date,
            )?;

            let annual_rate = self.resolve_period_coupon_rate(period, market, cal)?;
            let coupon_pct = if self.schedule.frequency == Frequency::Zero {
                Decimal::ZERO
            } else {
                (remaining_pct * annual_rate * dcf_dec).round_dp(10)
            };

            let principal_pct = match &self.amortization {
                AmortizationSpec::Bullet => {
                    if idx == last_idx {
                        remaining_pct
                    } else {
                        Decimal::ZERO
                    }
                }
                AmortizationSpec::Scheduled { principal_payments } => {
                    let mut paid = Decimal::ZERO;
                    for p in principal_payments {
                        let matches_period = if idx == last_idx {
                            p.payment_date > period.unadjusted_start
                        } else {
                            p.payment_date > period.unadjusted_start
                                && p.payment_date <= period.unadjusted_end
                        };
                        if matches_period {
                            paid += (p.amount * hundred) / self.face_value;
                        }
                    }
                    if idx == last_idx && paid != remaining_pct {
                        remaining_pct
                    } else {
                        paid.min(remaining_pct)
                    }
                }
            };

            // Determine if settlement falls inside this accrual period (or before payment if ex-div).
            let in_accrual =
                settlement_date >= period.accrual_start && settlement_date < period.accrual_end;
            let in_ex_div = period
                .ex_dividend_date
                .is_some_and(|ex| settlement_date >= ex && settlement_date < period.payment_date);

            if in_accrual || in_ex_div {
                active_period_index = Some(idx);
                // Full-period reference must be the notional regular period (ref_start..ref_end),
                // not the possibly shortened stub period, so remaining/full is the true
                // fraction of a regular coupon period still to run (ICMA convention).
                active_period_full_fraction = year_fraction(
                    self.day_count,
                    period.ref_start,
                    period.ref_end,
                    DayCountContext {
                        ref_start: Some(period.ref_start),
                        ref_end: Some(period.ref_end),
                        frequency: Some(self.schedule.frequency),
                        eom: self.schedule.end_of_month,
                        termination_date: Some(self.maturity_date),
                    },
                )?;

                if self.schedule.frequency != Frequency::Zero {
                    if in_ex_div {
                        // Ex-dividend: buyer forfeits upcoming coupon; accrued is negative.
                        let rem_start = settlement_date.min(period.accrual_end);
                        let rem_dec = period.subperiod_fraction_decimal(
                            self.day_count,
                            self.schedule.frequency,
                            self.schedule.end_of_month,
                            self.maturity_date,
                            rem_start,
                            period.accrual_end,
                        )?;
                        accrued_interest_pct =
                            -(remaining_pct * annual_rate * rem_dec).round_dp(10);
                        active_period_remaining_fraction = year_fraction(
                            self.day_count,
                            rem_start,
                            period.accrual_end,
                            DayCountContext {
                                ref_start: Some(period.ref_start),
                                ref_end: Some(period.ref_end),
                                frequency: Some(self.schedule.frequency),
                                eom: self.schedule.end_of_month,
                                termination_date: Some(self.maturity_date),
                            },
                        )?;
                    } else {
                        let acc_dec = period.subperiod_fraction_decimal(
                            self.day_count,
                            self.schedule.frequency,
                            self.schedule.end_of_month,
                            self.maturity_date,
                            period.accrual_start,
                            settlement_date,
                        )?;
                        accrued_interest_pct = (remaining_pct * annual_rate * acc_dec).round_dp(10);
                        active_period_remaining_fraction = year_fraction(
                            self.day_count,
                            settlement_date,
                            period.accrual_end,
                            DayCountContext {
                                ref_start: Some(period.ref_start),
                                ref_end: Some(period.ref_end),
                                frequency: Some(self.schedule.frequency),
                                eom: self.schedule.end_of_month,
                                termination_date: Some(self.maturity_date),
                            },
                        )?;
                    }
                } else {
                    active_period_remaining_fraction = year_fraction(
                        self.day_count,
                        settlement_date,
                        period.accrual_end,
                        DayCountContext {
                            ref_start: Some(period.ref_start),
                            ref_end: Some(period.ref_end),
                            frequency: Some(self.schedule.frequency),
                            eom: self.schedule.end_of_month,
                            termination_date: Some(self.maturity_date),
                        },
                    )?;
                }
            }

            // Exclude coupon cash flow if settlement falls inside its ex-dividend window.
            let buyer_coupon_pct = if in_ex_div { Decimal::ZERO } else { coupon_pct };
            let total_pct = buyer_coupon_pct + principal_pct;

            cash_flows.push(ResolvedCashFlow {
                period_index: idx,
                accrual_start: period.accrual_start,
                accrual_end: period.accrual_end,
                payment_date: period.payment_date,
                ex_dividend_date: period.ex_dividend_date,
                year_fraction: dcf_f64,
                annual_coupon_rate: annual_rate,
                remaining_notional_pct: remaining_pct,
                coupon_pct: buyer_coupon_pct,
                principal_pct,
                total_pct,
                is_stub: period.is_stub,
            });

            remaining_pct -= principal_pct;
        }

        Ok(ResolvedSchedule {
            settlement_date,
            periods,
            cash_flows,
            accrued_interest_pct,
            active_period_index,
            active_period_remaining_fraction,
            active_period_full_fraction,
        })
    }

    fn resolve_period_coupon_rate(
        &self,
        period: &CouponPeriod,
        market: &MarketSnapshot,
        cal: &crate::calendar::HolidayCalendar,
    ) -> Result<Decimal, EngineError> {
        match &self.coupon_spec {
            CouponSpec::Fixed { annual_rate } => Ok(*annual_rate),
            CouponSpec::ZeroCoupon => Ok(Decimal::ZERO),
            CouponSpec::StepUp {
                initial_rate,
                steps,
            } => {
                let mut active = *initial_rate;
                for step in steps {
                    if step.effective_date <= period.accrual_start {
                        active = step.annual_rate;
                    } else {
                        break;
                    }
                }
                Ok(active)
            }
            CouponSpec::Floating {
                benchmark_curve_id,
                spread_bps,
                floor_rate,
                cap_rate,
                fixing_lag_days,
                historical_fixings,
            } => {
                let fixing_date = cal.shift_business_days(period.accrual_start, -*fixing_lag_days);
                let index_rate = if let Some(h) = historical_fixings
                    .iter()
                    .find(|f| f.fixing_date == fixing_date)
                {
                    h.rate
                } else if fixing_date <= market.valuation_date {
                    // Use latest available historical fixing <= fixing_date, or spot overnight/forward fallback.
                    if let Some(latest) = historical_fixings
                        .iter()
                        .filter(|f| f.fixing_date <= fixing_date)
                        .max_by_key(|f| f.fixing_date)
                    {
                        latest.rate
                    } else {
                        project_forward_rate(market, benchmark_curve_id, period)?
                    }
                } else {
                    project_forward_rate(market, benchmark_curve_id, period)?
                };

                let spread = *spread_bps / Decimal::from(10_000);
                let mut total = index_rate + spread;
                if let Some(floor) = floor_rate {
                    if total < *floor {
                        total = *floor;
                    }
                }
                if let Some(cap) = cap_rate {
                    if total > *cap {
                        total = *cap;
                    }
                }
                Ok(total)
            }
        }
    }
}

fn project_forward_rate(
    market: &MarketSnapshot,
    curve_id: &str,
    period: &CouponPeriod,
) -> Result<Decimal, EngineError> {
    let curve = market.curve(curve_id)?;
    let t1 = if period.accrual_start <= market.valuation_date {
        0.0
    } else {
        year_fraction(
            curve.day_count,
            market.valuation_date,
            period.accrual_start,
            DayCountContext::default(),
        )?
    };
    let t2 = year_fraction(
        curve.day_count,
        market.valuation_date,
        period.accrual_end,
        DayCountContext::default(),
    )?
    .max(t1 + 1e-6);

    let fwd = curve.simple_forward_rate(t1, t2)?;
    Decimal::from_f64_retain(fwd.to_f64().unwrap_or(fwd))
        .map(|d| d.round_dp(10))
        .ok_or_else(|| EngineError::InvalidCurve {
            curve_id: curve_id.to_string(),
            reason: format!("projected forward rate {fwd} outside Decimal bounds"),
        })
}
