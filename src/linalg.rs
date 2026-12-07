//! Dense linear system solver backed by `numr`.

use numr::prelude::{CpuDevice, CpuRuntime, LinalgOps, Runtime, Tensor};

use crate::error::{CfdError, Result};

/// Solves a dense square linear system `A x = b` using `numr`'s LU solver.
pub(crate) fn solve_dense(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(CfdError::InvalidParameter(
            "linear system dimension must be > 0",
        ));
    }
    if a.len() != n * n || b.len() != n {
        return Err(CfdError::InvalidParameter(
            "matrix and right-hand side dimensions mismatch",
        ));
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(CfdError::Numeric("non-finite entry in linear system"));
    }

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let a_tensor = Tensor::<CpuRuntime>::from_slice(a, &[n, n], &device)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let b_tensor = Tensor::<CpuRuntime>::from_slice(b, &[n], &device)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let x_tensor = client
        .solve(&a_tensor, &b_tensor)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let x = x_tensor.to_vec::<f64>();
    if x.len() != n || x.iter().any(|v| !v.is_finite()) {
        return Err(CfdError::Numeric(
            "linear solve produced non-finite solution",
        ));
    }
    Ok(x)
}
