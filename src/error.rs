use thiserror::Error;

/// Domain and numerical errors returned by the pricing and book-building engine.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum EngineError {
    #[error("invalid date range: start {start} must be strictly before or equal to end {end}")]
    InvalidDateRange { start: String, end: String },

    #[error("invalid term sheet for bond '{bond_id}': {reason}")]
    InvalidTermSheet { bond_id: String, reason: String },

    #[error("invalid day-count context for {convention}: {reason}")]
    InvalidDayCountContext { convention: String, reason: String },

    #[error("unknown holiday calendar '{0}'")]
    UnknownCalendar(String),

    #[error("invalid market curve '{curve_id}': {reason}")]
    InvalidCurve { curve_id: String, reason: String },

    #[error("missing curve '{0}' in market snapshot")]
    MissingCurve(String),

    #[error("numerical solver failed to converge ({context}): {reason}")]
    SolverConvergenceFailed { context: String, reason: String },

    #[error("invalid demand model configuration: {0}")]
    InvalidDemandModel(String),

    #[error("calibration failed: {0}")]
    CalibrationFailed(String),

    #[error("infeasible book-building problem: {0}")]
    InfeasibleBook(String),

    #[error("I/O or serialization error: {0}")]
    IoOrFormat(String),
}
