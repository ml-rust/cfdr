//! Runtime-agnostic dense linear system solvers backed by `numr`.

use numr::dtype::DType;
use numr::prelude::{CpuDevice, CpuRuntime, LinalgOps, Runtime, RuntimeClient, Tensor};

use crate::error::{CfdError, Result};

/// Solves a dense square linear system `A X = B` on any `numr` runtime (`CPU`, `CUDA`, `WGPU`)
/// in `DType::F64` or `DType::F32`.
///
/// - `a`: Square coefficient matrix tensor of shape `[n, n]` with `n >= 1`.
/// - `b`: Right-hand side tensor of shape `[n]` or `[n, k]` (`k >= 1`) with matching dtype.
///
/// Returns the solution tensor `X` on the same runtime and dtype as `a` and `b`.
pub fn solve_dense_tensor<R, C>(client: &C, a: &Tensor<R>, b: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + LinalgOps<R>,
{
    let dtype = a.dtype();
    if !matches!(dtype, DType::F64 | DType::F32) {
        return Err(CfdError::UnsupportedDType(dtype));
    }
    if b.dtype() != dtype {
        return Err(CfdError::ShapeMismatch(
            "a and b tensors must have matching DType",
        ));
    }

    let a_shape = a.shape();
    if a_shape.len() != 2 || a_shape[0] == 0 || a_shape[0] != a_shape[1] {
        return Err(CfdError::ShapeMismatch(
            "coefficient matrix a must have square shape [n, n] with n >= 1",
        ));
    }
    let n = a_shape[0];

    let b_shape = b.shape();
    let valid_b = match b_shape {
        [rows] => *rows == n,
        [rows, cols] => *rows == n && *cols > 0,
        _ => false,
    };
    if !valid_b {
        return Err(CfdError::ShapeMismatch(
            "right-hand side b must have shape [n] or [n, k] with k >= 1",
        ));
    }

    client
        .solve(a, b)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))
}

/// Solves a dense square linear system `A x = b` on any `numr` runtime (`CPU`, `CUDA`, `WGPU`)
/// in `DType::F64` or `DType::F32`, returning the host `f64` solution vector.
pub fn solve_dense_on<R, C>(
    client: &C,
    a: &[f64],
    b: &[f64],
    n: usize,
    dtype: DType,
) -> Result<Vec<f64>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + LinalgOps<R>,
{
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

    let device = client.device();
    let (a_tensor, b_tensor) = match dtype {
        DType::F64 => (
            Tensor::<R>::from_slice(a, &[n, n], device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
            Tensor::<R>::from_slice(b, &[n], device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
        ),
        DType::F32 => {
            let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let b_f32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            (
                Tensor::<R>::from_slice(&a_f32, &[n, n], device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
                Tensor::<R>::from_slice(&b_f32, &[n], device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
            )
        }
        other => return Err(CfdError::UnsupportedDType(other)),
    };

    let x_tensor = solve_dense_tensor(client, &a_tensor, &b_tensor)?;
    let x: Vec<f64> = match dtype {
        DType::F64 => x_tensor.to_vec::<f64>(),
        DType::F32 => x_tensor
            .to_vec::<f32>()
            .into_iter()
            .map(f64::from)
            .collect(),
        other => return Err(CfdError::UnsupportedDType(other)),
    };
    if x.len() != n || x.iter().any(|v| !v.is_finite()) {
        return Err(CfdError::Numeric(
            "linear solve produced non-finite solution",
        ));
    }
    Ok(x)
}

/// Convenience CPU `F64` wrapper solving a dense square linear system `A x = b`
/// via [`solve_dense_on`].
pub fn solve_dense(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_dense_on(&client, a, b, n, DType::F64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_dense_tensor_f64_and_f32() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // 2x + 3y = 5, 4x + 5y = 11 => x = 4, y = -1
        let a_f64 = Tensor::<CpuRuntime>::from_slice(&[2.0_f64, 3.0, 4.0, 5.0], &[2, 2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let b_f64 = Tensor::<CpuRuntime>::from_slice(&[5.0_f64, 11.0], &[2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let x_f64 = solve_dense_tensor(&client, &a_f64, &b_f64)?;
        assert_eq!(x_f64.dtype(), DType::F64);
        let vals_f64 = x_f64.to_vec::<f64>();
        assert!((vals_f64[0] - 4.0).abs() < 1e-12);
        assert!((vals_f64[1] - (-1.0)).abs() < 1e-12);

        let a_f32 = Tensor::<CpuRuntime>::from_slice(&[2.0_f32, 3.0, 4.0, 5.0], &[2, 2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let b_f32 = Tensor::<CpuRuntime>::from_slice(&[5.0_f32, 11.0], &[2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let x_f32 = solve_dense_tensor(&client, &a_f32, &b_f32)?;
        assert_eq!(x_f32.dtype(), DType::F32);
        let vals_f32 = x_f32.to_vec::<f32>();
        assert!((vals_f32[0] - 4.0).abs() < 1e-5);
        assert!((vals_f32[1] - (-1.0)).abs() < 1e-5);

        // Multi-RHS [2, 2] solve in F32: columns [5, 11] -> [4, -1] and [8, 14] -> [1, 2].
        let b_multi_f32 =
            Tensor::<CpuRuntime>::from_slice(&[5.0_f32, 8.0, 11.0, 14.0], &[2, 2], &device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let x_multi_f32 = solve_dense_tensor(&client, &a_f32, &b_multi_f32)?;
        assert_eq!(x_multi_f32.dtype(), DType::F32);
        assert_eq!(x_multi_f32.shape(), [2, 2]);
        let vals_multi = x_multi_f32.to_vec::<f32>();
        assert!((vals_multi[0] - 4.0).abs() < 1e-5);
        assert!((vals_multi[1] - 1.0).abs() < 1e-5);
        assert!((vals_multi[2] - (-1.0)).abs() < 1e-5);
        assert!((vals_multi[3] - 2.0).abs() < 1e-5);

        Ok(())
    }

    #[test]
    fn solve_dense_tensor_rejects_invalid_dtype_and_shapes() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let a_i32 = Tensor::<CpuRuntime>::from_slice(&[1_i32, 0, 0, 1], &[2, 2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let b_i32 = Tensor::<CpuRuntime>::from_slice(&[1_i32, 2], &[2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        assert!(matches!(
            solve_dense_tensor(&client, &a_i32, &b_i32),
            Err(CfdError::UnsupportedDType(DType::I32))
        ));

        let a_f64 = Tensor::<CpuRuntime>::from_slice(&[1.0_f64, 0.0, 0.0, 1.0], &[2, 2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        let b_f32 = Tensor::<CpuRuntime>::from_slice(&[1.0_f32, 2.0], &[2], &device)
            .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
        assert!(matches!(
            solve_dense_tensor(&client, &a_f64, &b_f32),
            Err(CfdError::ShapeMismatch(_))
        ));

        Ok(())
    }
}
