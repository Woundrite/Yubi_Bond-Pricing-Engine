pub mod bench;
pub mod bond;
pub mod bookbuilding;
pub mod calendar;
pub mod calibration;
pub mod curve;
pub mod daycount;
pub mod demand;
pub mod elasticity;
pub mod error;
pub mod pricing;
pub mod qa;
pub mod schedule;

pub use bench::{
    run_benchmarks, BenchmarkEnvironment, BenchmarkReport, LatencyBenchmark,
    ParallelScalingBenchmark,
};
pub use bond::{
    AmortizationSpec, BondTermSheet, CouponSpec, EmbeddedOptionSpec, HistoricalFixing, OptionEvent,
    PrincipalPayment, RateStep, ResolvedCashFlow, ResolvedSchedule,
};
pub use bookbuilding::{
    BookBuildingRequest, BookBuildingResult, BookBuildingService, CandidateGridSpec,
    CandidatePointResult, ClearingRecommendation, DemandSourceSpec, IssuanceObjective,
};
pub use calendar::{
    BusinessDayConvention, CalendarRegistry, HolidayCalendar, HolidayCalendarSpec, WeekendRule,
};
pub use calibration::{
    bids_to_observations, calibrate_from_bids, calibrate_from_observations,
    generate_synthetic_order_book, CalibratedDemandReport, CalibrationParams, CalibrationTarget,
    DemandObservation, SyntheticBookSpec,
};
pub use curve::{
    BootstrapInstrument, Compounding, CurveSource, CurveSpec, InterpolationMethod, MarketSnapshot,
    MarketSnapshotSpec, TenorDiscount, TenorRate, YieldCurve,
};
pub use daycount::{
    year_fraction, year_fraction_decimal, DayCountContext, DayCountConvention, Frequency,
};
pub use demand::{
    DemandAnalysisPoint, DemandAnalysisRequest, DemandAnalysisResult, DemandAnalysisService,
    DemandFiniteDifferenceCheck, DemandScenario,
};
pub use elasticity::{
    DemandEstimate, DemandEvaluationContext, DemandModel, DemandModelConfig,
    EmpiricalOrderBookModel, InvestorBid, InvestorSegmentConfig, IsoelasticPriceModel,
    LogisticSpreadModel, SegmentDemand,
};
pub use error::EngineError;
pub use pricing::{
    BondValuation, DiscountedCashFlow, PriceOnlyResult, PricingEngine, PricingInput, PricingRequest,
};
pub use qa::{run_qa_suite, InvariantCheckResult, QaReport};
pub use schedule::{generate_schedule, CouponPeriod, ScheduleConfig, StubRule};
