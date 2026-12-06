use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

use crate::calendar::{CalendarRegistry, HolidayCalendarSpec};
use crate::daycount::{year_fraction, DayCountContext, DayCountConvention, Frequency};
use crate::error::EngineError;

/// Interpolation scheme across curve tenor knots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InterpolationMethod {
    #[default]
    LogLinearDiscount,
    LinearZeroRate,
    NaturalCubicSplineZero,
}

/// Compounding basis for input zero rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Compounding {
    #[default]
    Continuous,
    Annual,
    SemiAnnual,
    Quarterly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TenorRate {
    pub tenor_years: f64,
    pub rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TenorDiscount {
    pub tenor_years: f64,
    pub discount_factor: f64,
}

/// Market instruments supported for sequential zero-curve bootstrapping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "instrument_type", rename_all = "snake_case")]
pub enum BootstrapInstrument {
    Deposit {
        tenor_years: f64,
        simple_rate: f64,
    },
    ZeroCouponBond {
        tenor_years: f64,
        clean_price_per_100: f64,
    },
    ParBond {
        tenor_years: f64,
        par_coupon_rate: f64,
        frequency: Frequency,
    },
}

impl BootstrapInstrument {
    fn tenor_years(&self) -> f64 {
        match self {
            Self::Deposit { tenor_years, .. }
            | Self::ZeroCouponBond { tenor_years, .. }
            | Self::ParBond { tenor_years, .. } => *tenor_years,
        }
    }
}

/// Definition source for a yield curve in a market snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source_type", rename_all = "snake_case")]
pub enum CurveSource {
    ZeroRates {
        #[serde(default)]
        compounding: Compounding,
        points: Vec<TenorRate>,
    },
    DiscountFactors {
        points: Vec<TenorDiscount>,
    },
    BootstrapFromQuotes {
        instruments: Vec<BootstrapInstrument>,
    },
}

/// Serializable curve specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurveSpec {
    pub curve_id: String,
    #[serde(default = "default_curve_day_count")]
    pub day_count: DayCountConvention,
    #[serde(default)]
    pub interpolation: InterpolationMethod,
    pub source: CurveSource,
}

fn default_curve_day_count() -> DayCountConvention {
    DayCountConvention::Act365Fixed
}

/// Market data snapshot passed into the pricing engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketSnapshotSpec {
    pub valuation_date: NaiveDate,
    #[serde(default)]
    pub calendars: Vec<HolidayCalendarSpec>,
    #[serde(default)]
    pub curves: Vec<CurveSpec>,
}

/// Compiled, immutable market data environment ready for concurrent deterministic evaluation.
#[derive(Debug, Clone)]
pub struct MarketSnapshot {
    pub valuation_date: NaiveDate,
    pub calendars: CalendarRegistry,
    pub curves: BTreeMap<String, YieldCurve>,
}

impl MarketSnapshot {
    /// Validates and builds all calendars and yield curves (including bootstrapping par quotes).
    pub fn from_spec(spec: &MarketSnapshotSpec) -> Result<Self, EngineError> {
        let mut calendars = CalendarRegistry::with_defaults();
        for cal_spec in &spec.calendars {
            calendars.register_spec(cal_spec);
        }

        let mut curves = BTreeMap::new();
        for curve_spec in &spec.curves {
            let curve = YieldCurve::from_spec(curve_spec)?;
            curves.insert(curve.curve_id.clone(), curve);
        }

        Ok(Self {
            valuation_date: spec.valuation_date,
            calendars,
            curves,
        })
    }

    pub fn curve(&self, curve_id: &str) -> Result<&YieldCurve, EngineError> {
        self.curves
            .get(curve_id)
            .ok_or_else(|| EngineError::MissingCurve(curve_id.to_string()))
    }

    /// Computes year fraction between two dates using the specified curve's day-count basis.
    pub fn curve_year_fraction(
        &self,
        curve_id: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<f64, EngineError> {
        let curve = self.curve(curve_id)?;
        year_fraction(curve.day_count, start, end, DayCountContext::default())
    }
}

/// Precomputed natural cubic spline coefficients `(a, b, c, d)` per segment `[t_i, t_{i+1}]`.
#[derive(Debug, Clone, PartialEq)]
struct CubicSpline {
    x: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl CubicSpline {
    fn fit(x: Vec<f64>, y: Vec<f64>) -> Self {
        let n = x.len();
        if n <= 2 {
            let b = if n == 2 {
                vec![(y[1] - y[0]) / (x[1] - x[0])]
            } else {
                vec![0.0]
            };
            return Self {
                x,
                a: y,
                b,
                c: vec![0.0; n.saturating_sub(1).max(1)],
                d: vec![0.0; n.saturating_sub(1).max(1)],
            };
        }

        let m = n - 1;
        let mut h = vec![0.0; m];
        for i in 0..m {
            h[i] = x[i + 1] - x[i];
        }

        let mut alpha = vec![0.0; n];
        for i in 1..m {
            alpha[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
        }

        let mut l = vec![1.0; n];
        let mut mu = vec![0.0; n];
        let mut z = vec![0.0; n];
        for i in 1..m {
            l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }

        let mut c = vec![0.0; n];
        let mut b = vec![0.0; m];
        let mut d = vec![0.0; m];
        for j in (0..m).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }
        c.truncate(m);

        Self { x, a: y, b, c, d }
    }

    fn eval(&self, q: f64) -> f64 {
        let m = self.b.len();
        if self.x.len() == 1 || q <= self.x[0] {
            return self.a[0];
        }
        if q >= self.x[self.x.len() - 1] {
            return self.a[self.x.len() - 1];
        }
        let idx = match self.x.binary_search_by(|v| v.total_cmp(&q)) {
            Ok(i) => return self.a[i],
            Err(i) => (i - 1).min(m - 1),
        };
        let dx = q - self.x[idx];
        self.a[idx] + dx * (self.b[idx] + dx * (self.c[idx] + dx * self.d[idx]))
    }
}

static NEXT_CURVE_CACHE_ID: AtomicU64 = AtomicU64::new(1);
const DISCOUNT_FACTOR_CACHE_SIZE: usize = 8192;
thread_local! {
    // Fixed-size direct-mapped cache avoids HashMap growth and periodic full-cache clears.
    // Each Rayon worker owns its own table, so lookups need no cross-thread synchronization.
    static DISCOUNT_FACTOR_CACHE: RefCell<Vec<Option<((u64, u64), f64)>>> =
        RefCell::new(vec![None; DISCOUNT_FACTOR_CACHE_SIZE]);
}

/// Deterministic zero/discount yield curve using `libm` transcendentals.
#[derive(Debug, Clone)]
pub struct YieldCurve {
    pub curve_id: String,
    pub day_count: DayCountConvention,
    pub interpolation: InterpolationMethod,
    cache_id: u64,
    tenors: Vec<f64>,
    zero_rates: Vec<f64>,
    log_discounts: Vec<f64>,
    spline: Option<CubicSpline>,
}

impl YieldCurve {
    /// Builds a validated `YieldCurve` from explicit zero rates, discount factors, or bootstrapped instruments.
    pub fn from_spec(spec: &CurveSpec) -> Result<Self, EngineError> {
        match &spec.source {
            CurveSource::ZeroRates {
                compounding,
                points,
            } => {
                if points.is_empty() {
                    return Err(EngineError::InvalidCurve {
                        curve_id: spec.curve_id.clone(),
                        reason: "zero-rate curve requires at least one tenor point".to_string(),
                    });
                }
                let mut tenors = Vec::with_capacity(points.len());
                let mut zeros = Vec::with_capacity(points.len());
                for pt in points {
                    if !pt.tenor_years.is_finite() || pt.tenor_years <= 0.0 {
                        return Err(EngineError::InvalidCurve {
                            curve_id: spec.curve_id.clone(),
                            reason: format!(
                                "tenor_years must be positive finite, got {}",
                                pt.tenor_years
                            ),
                        });
                    }
                    if !pt.rate.is_finite() {
                        return Err(EngineError::InvalidCurve {
                            curve_id: spec.curve_id.clone(),
                            reason: "rate must be finite".to_string(),
                        });
                    }
                    tenors.push(pt.tenor_years);
                    zeros.push(to_continuous_rate(pt.rate, *compounding, &spec.curve_id)?);
                }
                Self::from_knots(
                    &spec.curve_id,
                    spec.day_count,
                    spec.interpolation,
                    tenors,
                    zeros,
                )
            }
            CurveSource::DiscountFactors { points } => {
                if points.is_empty() {
                    return Err(EngineError::InvalidCurve {
                        curve_id: spec.curve_id.clone(),
                        reason: "discount-factor curve requires at least one point".to_string(),
                    });
                }
                let mut tenors = Vec::with_capacity(points.len());
                let mut zeros = Vec::with_capacity(points.len());
                for pt in points {
                    if !pt.tenor_years.is_finite() || pt.tenor_years <= 0.0 {
                        return Err(EngineError::InvalidCurve {
                            curve_id: spec.curve_id.clone(),
                            reason: format!(
                                "tenor_years must be positive finite, got {}",
                                pt.tenor_years
                            ),
                        });
                    }
                    if !pt.discount_factor.is_finite() || pt.discount_factor <= 0.0 {
                        return Err(EngineError::InvalidCurve {
                            curve_id: spec.curve_id.clone(),
                            reason: format!(
                                "discount_factor must be > 0, got {}",
                                pt.discount_factor
                            ),
                        });
                    }
                    tenors.push(pt.tenor_years);
                    zeros.push(-libm::log(pt.discount_factor) / pt.tenor_years);
                }
                Self::from_knots(
                    &spec.curve_id,
                    spec.day_count,
                    spec.interpolation,
                    tenors,
                    zeros,
                )
            }
            CurveSource::BootstrapFromQuotes { instruments } => bootstrap_curve(
                &spec.curve_id,
                spec.day_count,
                spec.interpolation,
                instruments,
            ),
        }
    }

    pub fn from_knots(
        curve_id: &str,
        day_count: DayCountConvention,
        interpolation: InterpolationMethod,
        tenors: Vec<f64>,
        zero_rates: Vec<f64>,
    ) -> Result<Self, EngineError> {
        if tenors.is_empty() || tenors.len() != zero_rates.len() {
            return Err(EngineError::InvalidCurve {
                curve_id: curve_id.to_string(),
                reason: "tenors and zero_rates must be non-empty and equal length".to_string(),
            });
        }
        for i in 0..tenors.len() {
            if !tenors[i].is_finite() || tenors[i] <= 0.0 || !zero_rates[i].is_finite() {
                return Err(EngineError::InvalidCurve {
                    curve_id: curve_id.to_string(),
                    reason: format!("invalid knot at index {i}"),
                });
            }
            if i > 0 && tenors[i] <= tenors[i - 1] {
                return Err(EngineError::InvalidCurve {
                    curve_id: curve_id.to_string(),
                    reason: format!(
                        "tenors must be strictly increasing ({} <= {})",
                        tenors[i],
                        tenors[i - 1]
                    ),
                });
            }
        }

        let log_discounts: Vec<f64> = tenors
            .iter()
            .zip(zero_rates.iter())
            .map(|(t, r)| -t * r)
            .collect();

        let spline = match interpolation {
            InterpolationMethod::NaturalCubicSplineZero => {
                Some(CubicSpline::fit(tenors.clone(), zero_rates.clone()))
            }
            _ => None,
        };

        Ok(Self {
            curve_id: curve_id.to_string(),
            day_count,
            interpolation,
            cache_id: NEXT_CURVE_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            tenors,
            zero_rates,
            log_discounts,
            spline,
        })
    }

    pub fn knots(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.tenors
            .iter()
            .copied()
            .zip(self.zero_rates.iter().copied())
    }

    /// Returns continuously compounded zero rate at `t >= 0`.
    pub fn zero_rate(&self, t: f64) -> Result<f64, EngineError> {
        if !t.is_finite() || t < 0.0 {
            return Err(EngineError::InvalidCurve {
                curve_id: self.curve_id.clone(),
                reason: format!("tenor t must be non-negative finite, got {t}"),
            });
        }
        if t == 0.0 {
            return Ok(self.zero_rates[0]);
        }
        if self.tenors.len() == 1 || t <= self.tenors[0] {
            return Ok(self.zero_rates[0]);
        }
        let last = self.tenors.len() - 1;
        if t >= self.tenors[last] {
            return Ok(self.zero_rates[last]);
        }

        match self.interpolation {
            InterpolationMethod::LogLinearDiscount => {
                let idx = upper_bracket(&self.tenors, t);
                let (t0, t1) = (self.tenors[idx], self.tenors[idx + 1]);
                let (ld0, ld1) = (self.log_discounts[idx], self.log_discounts[idx + 1]);
                let alpha = (t - t0) / (t1 - t0);
                let ld = ld0 + alpha * (ld1 - ld0);
                Ok(-ld / t)
            }
            InterpolationMethod::LinearZeroRate => {
                let idx = upper_bracket(&self.tenors, t);
                let (t0, t1) = (self.tenors[idx], self.tenors[idx + 1]);
                let (r0, r1) = (self.zero_rates[idx], self.zero_rates[idx + 1]);
                let alpha = (t - t0) / (t1 - t0);
                Ok(r0 + alpha * (r1 - r0))
            }
            InterpolationMethod::NaturalCubicSplineZero => {
                Ok(self.spline.as_ref().expect("cubic spline built").eval(t))
            }
        }
    }

    /// Returns discount factor `DF(t) = exp(-r(t) * t)` using `libm::exp`.
    pub fn discount_factor(&self, t: f64) -> Result<f64, EngineError> {
        if !t.is_finite() || t < 0.0 {
            return Err(EngineError::InvalidCurve {
                curve_id: self.curve_id.clone(),
                reason: format!("tenor t must be non-negative finite, got {t}"),
            });
        }
        if t == 0.0 {
            return Ok(1.0);
        }
        if self.interpolation == InterpolationMethod::LogLinearDiscount
            && t >= self.tenors[0]
            && t <= self.tenors[self.tenors.len() - 1]
        {
            let idx = upper_bracket(&self.tenors, t);
            let (t0, t1) = (self.tenors[idx], self.tenors[idx + 1]);
            let (ld0, ld1) = (self.log_discounts[idx], self.log_discounts[idx + 1]);
            let alpha = (t - t0) / (t1 - t0);
            return Ok(libm::exp(ld0 + alpha * (ld1 - ld0)));
        }
        let r = self.zero_rate(t)?;
        Ok(libm::exp(-r * t))
    }

    /// Worker-local memoization for repeated payment dates across bonds in one process.
    pub(crate) fn discount_factor_cached(&self, t: f64) -> Result<f64, EngineError> {
        if !t.is_finite() || t < 0.0 {
            return self.discount_factor(t);
        }
        let key = (self.cache_id, t.to_bits());
        DISCOUNT_FACTOR_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            let mixed = key.0.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ key.1;
            let mixed = mixed ^ (mixed >> 30);
            let mixed = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let mixed = mixed ^ (mixed >> 27);
            let index = mixed as usize & (DISCOUNT_FACTOR_CACHE_SIZE - 1);
            if let Some((cached_key, value)) = cache[index] {
                if cached_key == key {
                    return Ok(value);
                }
            }
            let value = self.discount_factor(t)?;
            cache[index] = Some((key, value));
            Ok(value)
        })
    }

    /// Returns simple-compounded forward rate over `[t1, t2]`: `(DF(t1)/DF(t2) - 1) / (t2 - t1)`.
    pub fn simple_forward_rate(&self, t1: f64, t2: f64) -> Result<f64, EngineError> {
        if t2 <= t1 {
            return Err(EngineError::InvalidCurve {
                curve_id: self.curve_id.clone(),
                reason: format!("forward interval invalid: t1={t1}, t2={t2}"),
            });
        }
        let df1 = self.discount_factor(t1)?;
        let df2 = self.discount_factor(t2)?;
        Ok((df1 / df2 - 1.0) / (t2 - t1))
    }

    /// Returns a parallel-shifted copy of the curve (`delta_bps` in basis points).
    pub fn shifted_bps(&self, delta_bps: f64) -> Self {
        let shift = delta_bps * 1e-4;
        let shifted_zeros: Vec<f64> = self.zero_rates.iter().map(|r| r + shift).collect();
        Self::from_knots(
            &self.curve_id,
            self.day_count,
            self.interpolation,
            self.tenors.clone(),
            shifted_zeros,
        )
        .expect("parallel shift of valid curve preserves validity")
    }
}

fn to_continuous_rate(
    rate: f64,
    compounding: Compounding,
    curve_id: &str,
) -> Result<f64, EngineError> {
    let m = match compounding {
        Compounding::Continuous => return Ok(rate),
        Compounding::Annual => 1.0,
        Compounding::SemiAnnual => 2.0,
        Compounding::Quarterly => 4.0,
    };
    let base = 1.0 + rate / m;
    if base <= 0.0 {
        return Err(EngineError::InvalidCurve {
            curve_id: curve_id.to_string(),
            reason: format!("rate {rate} produces non-positive compounding base"),
        });
    }
    Ok(m * libm::log(base))
}

#[inline]
fn upper_bracket(tenors: &[f64], t: f64) -> usize {
    match tenors.binary_search_by(|v| v.total_cmp(&t)) {
        Ok(i) => i.min(tenors.len() - 2),
        Err(i) => i.saturating_sub(1).min(tenors.len() - 2),
    }
}

/// Bootstraps a zero curve sequentially from Deposits, Zero-Coupon Bonds, and Par Bonds.
/// Intermediate coupon dates falling inside `(T_{k-1}, T_k]` are evaluated consistently under
/// the target curve interpolator via bracketed Brent root-finding.
fn bootstrap_curve(
    curve_id: &str,
    day_count: DayCountConvention,
    interpolation: InterpolationMethod,
    instruments: &[BootstrapInstrument],
) -> Result<YieldCurve, EngineError> {
    if instruments.is_empty() {
        return Err(EngineError::InvalidCurve {
            curve_id: curve_id.to_string(),
            reason: "bootstrap requires at least one market instrument".to_string(),
        });
    }

    let mut sorted = instruments.to_vec();
    sorted.sort_by(|a, b| a.tenor_years().total_cmp(&b.tenor_years()));

    let mut tenors = Vec::with_capacity(sorted.len());
    let mut zeros = Vec::with_capacity(sorted.len());

    // For sequential bootstrapping we solve knot-by-knot using Linear/LogLinear, then if
    // NaturalCubicSplineZero is selected we run a damped fixed-point polish so every knot
    // reprices its instrument under the global cubic spline as well.
    let seq_interp = match interpolation {
        InterpolationMethod::NaturalCubicSplineZero => InterpolationMethod::LinearZeroRate,
        other => other,
    };

    for (idx, inst) in sorted.iter().enumerate() {
        let t = inst.tenor_years();
        if !t.is_finite() || t <= 0.0 {
            return Err(EngineError::InvalidCurve {
                curve_id: curve_id.to_string(),
                reason: format!("bootstrap tenor must be > 0, got {t}"),
            });
        }
        if idx > 0 && t <= tenors[idx - 1] {
            return Err(EngineError::InvalidCurve {
                curve_id: curve_id.to_string(),
                reason: format!("duplicate or non-increasing bootstrap tenor {t}"),
            });
        }

        match inst {
            BootstrapInstrument::Deposit {
                tenor_years,
                simple_rate,
            } => {
                let df = 1.0 / (1.0 + simple_rate * tenor_years);
                if df <= 0.0 {
                    return Err(EngineError::InvalidCurve {
                        curve_id: curve_id.to_string(),
                        reason: "deposit implies non-positive discount factor".to_string(),
                    });
                }
                tenors.push(*tenor_years);
                zeros.push(-libm::log(df) / tenor_years);
            }
            BootstrapInstrument::ZeroCouponBond {
                tenor_years,
                clean_price_per_100,
            } => {
                if *clean_price_per_100 <= 0.0 {
                    return Err(EngineError::InvalidCurve {
                        curve_id: curve_id.to_string(),
                        reason: "zero-coupon bond price must be positive".to_string(),
                    });
                }
                let df = clean_price_per_100 / 100.0;
                tenors.push(*tenor_years);
                zeros.push(-libm::log(df) / tenor_years);
            }
            BootstrapInstrument::ParBond {
                tenor_years,
                par_coupon_rate,
                frequency,
            } => {
                tenors.push(*tenor_years);
                zeros.push(*par_coupon_rate);
                let last = zeros.len() - 1;
                let solved_z = solve_brent_simple(
                    -0.10,
                    0.50,
                    1e-13,
                    100,
                    |z| {
                        zeros[last] = z;
                        let c = YieldCurve::from_knots(
                            curve_id,
                            day_count,
                            seq_interp,
                            tenors.clone(),
                            zeros.clone(),
                        )?;
                        par_bond_error(&c, *tenor_years, *par_coupon_rate, *frequency)
                    },
                    curve_id,
                )?;
                zeros[last] = solved_z;
            }
        }
    }

    if interpolation == InterpolationMethod::NaturalCubicSplineZero && tenors.len() >= 3 {
        for _ in 0..32 {
            let mut max_err = 0.0_f64;
            for (idx, inst) in sorted.iter().enumerate() {
                if let BootstrapInstrument::ParBond {
                    tenor_years,
                    par_coupon_rate,
                    frequency,
                } = inst
                {
                    let old_z = zeros[idx];
                    let solved_z = solve_brent_simple(
                        -0.10,
                        0.50,
                        1e-13,
                        80,
                        |z| {
                            zeros[idx] = z;
                            let c = YieldCurve::from_knots(
                                curve_id,
                                day_count,
                                InterpolationMethod::NaturalCubicSplineZero,
                                tenors.clone(),
                                zeros.clone(),
                            )?;
                            par_bond_error(&c, *tenor_years, *par_coupon_rate, *frequency)
                        },
                        curve_id,
                    )?;
                    let diff = (old_z - solved_z).abs();
                    if diff > max_err {
                        max_err = diff;
                    }
                    zeros[idx] = solved_z;
                }
            }
            if max_err < 1e-12 {
                break;
            }
        }
    }

    YieldCurve::from_knots(curve_id, day_count, interpolation, tenors, zeros)
}

fn par_bond_error(
    curve: &YieldCurve,
    tenor_years: f64,
    par_coupon_rate: f64,
    frequency: Frequency,
) -> Result<f64, EngineError> {
    let f = frequency.periods_per_year().max(1) as f64;
    let dt = 1.0 / f;
    let coupon = if frequency == Frequency::Zero {
        0.0
    } else {
        100.0 * par_coupon_rate / f
    };

    let mut pv = 0.0_f64;
    if frequency != Frequency::Zero {
        let mut t = tenor_years;
        let mut times = Vec::new();
        while t > 1e-9 {
            times.push(t);
            t -= dt;
        }
        for ti in times.into_iter().rev() {
            pv += coupon * curve.discount_factor(ti)?;
        }
    }
    pv += 100.0 * curve.discount_factor(tenor_years)?;
    Ok(pv - 100.0)
}

fn solve_brent_simple<F>(
    lo: f64,
    hi: f64,
    tol: f64,
    max_iter: usize,
    mut f: F,
    context: &str,
) -> Result<f64, EngineError>
where
    F: FnMut(f64) -> Result<f64, EngineError>,
{
    let mut a = lo;
    let mut b = hi;
    let mut fa = f(a)?;
    let mut fb = f(b)?;
    if fa * fb > 0.0 {
        return Err(EngineError::SolverConvergenceFailed {
            context: context.to_string(),
            reason: format!("root not bracketed in [{lo}, {hi}] (fa={fa}, fb={fb})"),
        });
    }
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut c = a;
    let mut fc = fa;
    let mut mflag = true;
    let mut d = 0.0;

    for _ in 0..max_iter {
        if fb.abs() <= tol || (b - a).abs() <= tol {
            return Ok(b);
        }
        let mut s = if (fa - fc).abs() > 1e-15 && (fb - fc).abs() > 1e-15 {
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            b - fb * (b - a) / (fb - fa)
        };

        let cond1 = !(s > (3.0 * a + b) / 4.0 && s < b || s < (3.0 * a + b) / 4.0 && s > b);
        let cond2 = mflag && (s - b).abs() >= (b - c).abs() / 2.0;
        let cond3 = !mflag && (s - b).abs() >= (c - d).abs() / 2.0;
        let cond4 = mflag && (b - c).abs() < tol;
        let cond5 = !mflag && (c - d).abs() < tol;
        if cond1 || cond2 || cond3 || cond4 || cond5 {
            s = 0.5 * (a + b);
            mflag = true;
        } else {
            mflag = false;
        }

        let fs = f(s)?;
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }

    Err(EngineError::SolverConvergenceFailed {
        context: context.to_string(),
        reason: "bootstrap Brent exceeded max iterations".to_string(),
    })
}
