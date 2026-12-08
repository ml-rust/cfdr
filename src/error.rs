//! Error types for `cfdr`.

use numr::dtype::DType;
use thiserror::Error;

/// Result type returned by `cfdr` solvers and utilities.
pub type Result<T> = std::result::Result<T, CfdError>;

/// Errors produced by `cfdr` solvers.
#[derive(Debug, Error)]
pub enum CfdError {
    /// Invalid physical or numerical parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),

    /// Invalid network or mesh topology.
    #[error("invalid topology: {0}")]
    Topology(&'static str),

    /// Iterative solver failed to converge within the iteration budget.
    #[error("{solver} did not converge after {iterations} iterations (residual = {residual:.3e})")]
    NonConvergence {
        /// Name of the solver that failed to converge.
        solver: &'static str,
        /// Final residual magnitude.
        residual: f64,
        /// Number of iterations executed.
        iterations: usize,
    },

    /// Tensor dtype is not supported by this solver (expected `F64` or `F32`).
    #[error("unsupported tensor dtype: {0:?} (expected F64 or F32)")]
    UnsupportedDType(DType),

    /// Tensor shape or dtype mismatch between operands.
    #[error("tensor shape/dtype mismatch: {0}")]
    ShapeMismatch(&'static str),

    /// Dense linear system solve failed in `numr`.
    #[error("linear solve error: {0}")]
    LinearSolve(String),

    /// Non-finite or singular numerical state encountered.
    #[error("numerical error: {0}")]
    Numeric(&'static str),
}
