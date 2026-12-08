//! D3Q19 MRT/TRT Lattice Boltzmann Method (LBM) with Bouzidi curved-wall bounce-back,
//! Momentum Exchange drag extraction, fused WGSL compute shader export, and coupled
//! D3Q7 thermal LBM.

use std::collections::HashMap;

use numr::dtype::DType;
use numr::prelude::{BinaryOps, MatmulOps, Runtime, RuntimeClient, Tensor};
use serde::{Deserialize, Serialize};

use crate::error::{CfdError, Result};

/// Fused pull-scheme D3Q19 TRT/MRT WGSL compute shader ready for `numr` `wgpu-raw-interop`
/// dispatch with split storage buffers (`<= 256 MiB` per binding).
pub const LBM_D3Q19_PULL_WGSL: &str = include_str!("shaders/lbm_d3q19_pull.wgsl");

/// Number of discrete velocity directions in D3Q19.
pub const D3Q19_Q: usize = 19;

/// D3Q19 discrete velocity vectors `(cx, cy, cz)`.
pub const D3Q19_C: [[i32; 3]; D3Q19_Q] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
];

/// Opposite direction index table for D3Q19 (`D3Q19_C[D3Q19_OPP[i]] == -D3Q19_C[i]`).
pub const D3Q19_OPP: [usize; D3Q19_Q] = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
];

/// Lattice quadrature weights `w_i` for D3Q19 (`c_s^2 = 1/3`).
pub const D3Q19_W: [f64; D3Q19_Q] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Magic parameter `Lambda = (1/omega_even - 1/2)(1/omega_odd - 1/2) = 3/16`
/// giving exact no-slip wall location for halfway bounce-back Poiseuille flow.
const TRT_MAGIC_LAMBDA: f64 = 3.0 / 16.0;

/// Configuration for a D3Q19 LBM simulation in lattice units (`dx = dt = 1`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LbmConfig {
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Periodic boundary flags `[periodic_x, periodic_y, periodic_z]`.
    pub periodic: [bool; 3],
    /// Lattice kinematic viscosity `nu = (tau - 0.5) / 3` (`> 0`).
    pub viscosity: f64,
    /// Uniform Guo body force density `[fx, fy, fz]` in lattice units.
    pub body_force: [f64; 3],
    /// Initial uniform density `rho_0` in lattice units (typically `1.0`).
    pub initial_density: f64,
    /// Number of time steps to execute.
    pub n_steps: usize,
}

/// Summary fields extracted from a D3Q19 [`LbmGrid`] simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LbmResult {
    /// Macroscopic density field `rho(x, y, z)` flattened in `(z * ny + y) * nx + x` order.
    pub density: Vec<f64>,
    /// Macroscopic velocity field `[ux, uy, uz]` at each cell.
    pub velocity: Vec<[f64; 3]>,
    /// Total hydrodynamic force `[Fx, Fy, Fz]` exerted by the fluid on solid walls via
    /// the Momentum Exchange Method on the final step.
    pub wall_force: [f64; 3],
    /// Number of time steps completed.
    pub steps_completed: usize,
}

/// Pure-Rust fused pull-scheme D3Q19 TRT/MRT Lattice Boltzmann grid with Bouzidi
/// curved-wall bounce-back (`q in (0, 1]`) and Momentum Exchange force extraction.
#[derive(Debug, Clone)]
pub struct LbmGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    periodic: [bool; 3],
    solid: Vec<bool>,
    /// Optional curved-wall Bouzidi wall distance fraction `q in (0, 1]` keyed by
    /// `(fluid_cell_idx, incoming_dir)` where `fluid_cell - c[incoming_dir]` is solid.
    bouzidi_q: HashMap<(usize, usize), f64>,
    f_curr: Vec<f64>,
    f_next: Vec<f64>,
    omega_even: f64,
    omega_odd: f64,
    body_force: [f64; 3],
    steps_completed: usize,
}

impl LbmGrid {
    /// Creates a new D3Q19 LBM grid initialized to rest equilibrium at `config.initial_density`.
    pub fn new(config: LbmConfig) -> Result<Self> {
        let [nx, ny, nz] = config.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(CfdError::InvalidParameter(
                "grid dimensions must all be > 0",
            ));
        }
        if !config.viscosity.is_finite() || config.viscosity <= 0.0 {
            return Err(CfdError::InvalidParameter("lattice viscosity must be > 0"));
        }
        if !config.initial_density.is_finite() || config.initial_density <= 0.0 {
            return Err(CfdError::InvalidParameter("initial density must be > 0"));
        }

        let tau_even = 3.0 * config.viscosity + 0.5;
        let omega_even = 1.0 / tau_even;
        let tau_odd = 0.5 + TRT_MAGIC_LAMBDA / (tau_even - 0.5);
        let omega_odd = 1.0 / tau_odd;

        let n_cells = nx * ny * nz;
        let mut f_curr = vec![0.0; D3Q19_Q * n_cells];
        for (dir, &w) in D3Q19_W.iter().enumerate() {
            let val = w * config.initial_density;
            let base = dir * n_cells;
            for c in 0..n_cells {
                f_curr[base + c] = val;
            }
        }
        let f_next = f_curr.clone();

        Ok(Self {
            nx,
            ny,
            nz,
            periodic: config.periodic,
            solid: vec![false; n_cells],
            bouzidi_q: HashMap::new(),
            f_curr,
            f_next,
            omega_even,
            omega_odd,
            body_force: config.body_force,
            steps_completed: 0,
        })
    }

    /// Returns the grid dimensions `[nx, ny, nz]`.
    #[must_use]
    pub fn dims(&self) -> [usize; 3] {
        [self.nx, self.ny, self.nz]
    }

    /// Computes linear cell index `(z * ny + y) * nx + x`.
    #[must_use]
    pub fn cell_index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    /// Marks cell `(x, y, z)` as solid (`true`) or fluid (`false`).
    pub fn set_solid(&mut self, x: usize, y: usize, z: usize, is_solid: bool) -> Result<()> {
        if x >= self.nx || y >= self.ny || z >= self.nz {
            return Err(CfdError::InvalidParameter("cell coordinates out of bounds"));
        }
        let idx = self.cell_index(x, y, z);
        self.solid[idx] = is_solid;
        Ok(())
    }

    /// Sets a Bouzidi curved-wall link fraction `q in (0, 1]` for a fluid cell `(x, y, z)`
    /// whose incoming direction `incoming_dir` originates from a solid boundary.
    pub fn set_bouzidi_link(
        &mut self,
        x: usize,
        y: usize,
        z: usize,
        incoming_dir: usize,
        q: f64,
    ) -> Result<()> {
        if x >= self.nx || y >= self.ny || z >= self.nz {
            return Err(CfdError::InvalidParameter("cell coordinates out of bounds"));
        }
        if incoming_dir == 0 || incoming_dir >= D3Q19_Q {
            return Err(CfdError::InvalidParameter("incoming_dir must be in 1..19"));
        }
        if !q.is_finite() || q <= 0.0 || q > 1.0 {
            return Err(CfdError::InvalidParameter(
                "Bouzidi wall fraction q must be in (0, 1]",
            ));
        }
        let idx = self.cell_index(x, y, z);
        self.bouzidi_q.insert((idx, incoming_dir), q);
        Ok(())
    }

    /// Executes one fused pull-scheme D3Q19 TRT/MRT step and returns the Momentum Exchange
    /// hydrodynamic force `[Fx, Fy, Fz]` exerted on solid walls during this step.
    pub fn step(&mut self) -> [f64; 3] {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let n_cells = nx * ny * nz;
        let wp = self.omega_even;
        let wm = self.omega_odd;
        let fp_coeff = 1.0 - 0.5 * wp;
        let fm_coeff = 1.0 - 0.5 * wm;
        let [fx, fy, fz] = self.body_force;

        let mut wall_force = [0.0; 3];

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    if self.solid[idx] {
                        continue;
                    }

                    // 1. Fused pull streaming + Bouzidi curved-wall bounce-back + Momentum Exchange.
                    let mut f = [0.0; D3Q19_Q];
                    for dir in 0..D3Q19_Q {
                        let c = D3Q19_C[dir];
                        let sx = wrap_axis(x as i32 - c[0], nx, self.periodic[0]);
                        let sy = wrap_axis(y as i32 - c[1], ny, self.periodic[1]);
                        let sz = wrap_axis(z as i32 - c[2], nz, self.periodic[2]);

                        let is_wall = match (sx, sy, sz) {
                            (Some(ux), Some(uy), Some(uz)) => {
                                let src_idx = (uz * ny + uy) * nx + ux;
                                if self.solid[src_idx] {
                                    true
                                } else {
                                    f[dir] = self.f_curr[dir * n_cells + src_idx];
                                    false
                                }
                            }
                            _ => true,
                        };

                        if is_wall {
                            let opp = D3Q19_OPP[dir];
                            let f_out_to_wall = self.f_curr[opp * n_cells + idx];
                            let q = self.bouzidi_q.get(&(idx, dir)).copied().unwrap_or(0.5);

                            let f_bounced = if (q - 0.5).abs() < 1e-12 {
                                f_out_to_wall
                            } else if q < 0.5 {
                                // Neighbor away from the wall: x_f + c_dir.
                                let nx2 = wrap_axis(x as i32 + c[0], nx, self.periodic[0]);
                                let ny2 = wrap_axis(y as i32 + c[1], ny, self.periodic[1]);
                                let nz2 = wrap_axis(z as i32 + c[2], nz, self.periodic[2]);
                                match (nx2, ny2, nz2) {
                                    (Some(ux2), Some(uy2), Some(uz2)) => {
                                        let idx2 = (uz2 * ny + uy2) * nx + ux2;
                                        if self.solid[idx2] {
                                            f_out_to_wall
                                        } else {
                                            2.0 * q * f_out_to_wall
                                                + (1.0 - 2.0 * q)
                                                    * self.f_curr[opp * n_cells + idx2]
                                        }
                                    }
                                    _ => f_out_to_wall,
                                }
                            } else {
                                let inv_2q = 1.0 / (2.0 * q);
                                inv_2q * f_out_to_wall
                                    + (1.0 - inv_2q) * self.f_curr[dir * n_cells + idx]
                            };

                            f[dir] = f_bounced;

                            // Momentum Exchange Method: fluid -> solid momentum transfer along c_opp.
                            let c_opp = D3Q19_C[opp];
                            let mom = f_out_to_wall + f_bounced;
                            wall_force[0] += (c_opp[0] as f64) * mom;
                            wall_force[1] += (c_opp[1] as f64) * mom;
                            wall_force[2] += (c_opp[2] as f64) * mom;
                        }
                    }

                    // 2. Macroscopic moments with Guo body force correction.
                    let mut rho = 0.0;
                    let mut jx = 0.0;
                    let mut jy = 0.0;
                    let mut jz = 0.0;
                    for dir in 0..D3Q19_Q {
                        let fi = f[dir];
                        let c = D3Q19_C[dir];
                        rho += fi;
                        jx += (c[0] as f64) * fi;
                        jy += (c[1] as f64) * fi;
                        jz += (c[2] as f64) * fi;
                    }
                    let inv_rho = 1.0 / rho.max(1e-12);
                    let ux = (jx + 0.5 * fx) * inv_rho;
                    let uy = (jy + 0.5 * fy) * inv_rho;
                    let uz = (jz + 0.5 * fz) * inv_rho;
                    let u_sq = ux * ux + uy * uy + uz * uz;
                    let uf = ux * fx + uy * fy + uz * fz;

                    // 3. TRT / MRT collision with Guo forcing.
                    let feq0 = D3Q19_W[0] * rho * (1.0 - 1.5 * u_sq);
                    let s0 = fp_coeff * D3Q19_W[0] * (-3.0 * uf);
                    self.f_next[idx] = f[0] - wp * (f[0] - feq0) + s0;

                    for pair in 0..9 {
                        let i = 1 + 2 * pair;
                        let opp = i + 1;
                        let c = D3Q19_C[i];
                        let cx = c[0] as f64;
                        let cy = c[1] as f64;
                        let cz = c[2] as f64;
                        let cu = cx * ux + cy * uy + cz * uz;
                        let cf = cx * fx + cy * fy + cz * fz;
                        let wi = D3Q19_W[i];

                        let feq_even = wi * rho * (1.0 + 4.5 * cu * cu - 1.5 * u_sq);
                        let feq_odd = wi * rho * (3.0 * cu);

                        let f_even = 0.5 * (f[i] + f[opp]);
                        let f_odd = 0.5 * (f[i] - f[opp]);

                        let s_even = fp_coeff * wi * (9.0 * cu * cf - 3.0 * uf);
                        let s_odd = fm_coeff * wi * (3.0 * cf);

                        let f_even_post = f_even - wp * (f_even - feq_even) + s_even;
                        let f_odd_post = f_odd - wm * (f_odd - feq_odd) + s_odd;

                        self.f_next[i * n_cells + idx] = f_even_post + f_odd_post;
                        self.f_next[opp * n_cells + idx] = f_even_post - f_odd_post;
                    }
                }
            }
        }

        std::mem::swap(&mut self.f_curr, &mut self.f_next);
        self.steps_completed += 1;
        wall_force
    }

    /// Runs `n_steps` iterations and extracts macroscopic density, velocity, and final wall force.
    pub fn run(&mut self, n_steps: usize) -> LbmResult {
        let mut wall_force = [0.0; 3];
        for _ in 0..n_steps {
            wall_force = self.step();
        }
        self.extract_result(wall_force)
    }

    /// Extracts macroscopic density and velocity fields from the current distribution state.
    #[must_use]
    pub fn extract_result(&self, wall_force: [f64; 3]) -> LbmResult {
        let n_cells = self.nx * self.ny * self.nz;
        let [fx, fy, fz] = self.body_force;
        let mut density = vec![0.0; n_cells];
        let mut velocity = vec![[0.0; 3]; n_cells];

        for idx in 0..n_cells {
            if self.solid[idx] {
                continue;
            }
            let mut rho = 0.0;
            let mut jx = 0.0;
            let mut jy = 0.0;
            let mut jz = 0.0;
            for dir in 0..D3Q19_Q {
                let fi = self.f_curr[dir * n_cells + idx];
                let c = D3Q19_C[dir];
                rho += fi;
                jx += (c[0] as f64) * fi;
                jy += (c[1] as f64) * fi;
                jz += (c[2] as f64) * fi;
            }
            density[idx] = rho;
            let inv_rho = 1.0 / rho.max(1e-12);
            velocity[idx] = [
                (jx + 0.5 * fx) * inv_rho,
                (jy + 0.5 * fy) * inv_rho,
                (jz + 0.5 * fz) * inv_rho,
            ];
        }

        LbmResult {
            density,
            velocity,
            wall_force,
            steps_completed: self.steps_completed,
        }
    }

    /// Exports the D3Q19 distribution functions `f` as a `[19, nz, ny, nx]` tensor on any
    /// `numr` runtime (`CPU`, `CUDA`, `WGPU`) in `DType::F64` or `DType::F32`.
    pub fn distributions_tensor<R>(&self, dtype: DType, device: &R::Device) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
    {
        let shape = [D3Q19_Q, self.nz, self.ny, self.nx];
        match dtype {
            DType::F64 => Tensor::<R>::from_slice(&self.f_curr, &shape, device)
                .map_err(|err| CfdError::LinearSolve(err.to_string())),
            DType::F32 => {
                let f32_buf: Vec<f32> = self.f_curr.iter().map(|&v| v as f32).collect();
                Tensor::<R>::from_slice(&f32_buf, &shape, device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))
            }
            other => Err(CfdError::UnsupportedDType(other)),
        }
    }
}

/// Computes D3Q19 macroscopic density `rho` and Guo-forced velocity `u = (C @ f + 0.5 * F) / rho`
/// on any `numr` runtime (`CPU`, `CUDA`, `WGPU`) in `DType::F64` or `DType::F32`.
///
/// - `distributions`: D3Q19 distribution tensor of shape `[19, N]` or `[19, nz, ny, nx]`.
/// - `body_force`: Uniform Guo body force density `[fx, fy, fz]` in lattice units.
///
/// Returns `(density, velocity)` with shapes `([N], [3, N])` for 2D input or
/// `([nz, ny, nx], [3, nz, ny, nx])` for 4D input, on the same runtime and dtype.
pub fn lbm_macroscopic_moments_tensor<R, C>(
    client: &C,
    distributions: &Tensor<R>,
    body_force: [f64; 3],
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + MatmulOps<R> + BinaryOps<R>,
{
    let dtype = distributions.dtype();
    if !matches!(dtype, DType::F64 | DType::F32) {
        return Err(CfdError::UnsupportedDType(dtype));
    }
    if body_force.iter().any(|v| !v.is_finite()) {
        return Err(CfdError::InvalidParameter(
            "body_force components must be finite",
        ));
    }

    let shape = distributions.shape();
    let (n_cells, spatial_dims): (usize, Vec<usize>) = match shape {
        [q, n] if *q == D3Q19_Q && *n > 0 => (*n, vec![*n]),
        [q, nz, ny, nx] if *q == D3Q19_Q && *nz > 0 && *ny > 0 && *nx > 0 => {
            (nz * ny * nx, vec![*nz, *ny, *nx])
        }
        _ => {
            return Err(CfdError::ShapeMismatch(
                "distributions tensor must have shape [19, N] or [19, nz, ny, nx] with non-zero dims",
            ));
        }
    };

    let f_2d = distributions
        .reshape(&[D3Q19_Q, n_cells])
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;

    let device = client.device();
    let ones_f64 = [1.0_f64; D3Q19_Q];
    let mut c_f64 = [0.0_f64; 3 * D3Q19_Q];
    for (dir, c) in D3Q19_C.iter().enumerate() {
        c_f64[dir] = f64::from(c[0]);
        c_f64[D3Q19_Q + dir] = f64::from(c[1]);
        c_f64[2 * D3Q19_Q + dir] = f64::from(c[2]);
    }
    let half_force_f64 = [
        0.5 * body_force[0],
        0.5 * body_force[1],
        0.5 * body_force[2],
    ];

    let (ones_t, c_t, half_force_t, eps_t) = match dtype {
        DType::F64 => (
            Tensor::<R>::from_slice(&ones_f64, &[1, D3Q19_Q], device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
            Tensor::<R>::from_slice(&c_f64, &[3, D3Q19_Q], device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
            Tensor::<R>::from_slice(&half_force_f64, &[3, 1], device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
            Tensor::<R>::from_slice(&[1e-12_f64], &[1, 1], device)
                .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
        ),
        DType::F32 => {
            let ones_f32 = [1.0_f32; D3Q19_Q];
            let c_f32 = c_f64.map(|v| v as f32);
            let half_force_f32 = half_force_f64.map(|v| v as f32);
            (
                Tensor::<R>::from_slice(&ones_f32, &[1, D3Q19_Q], device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
                Tensor::<R>::from_slice(&c_f32, &[3, D3Q19_Q], device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
                Tensor::<R>::from_slice(&half_force_f32, &[3, 1], device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
                Tensor::<R>::from_slice(&[1e-12_f32], &[1, 1], device)
                    .map_err(|err| CfdError::LinearSolve(err.to_string()))?,
            )
        }
        other => return Err(CfdError::UnsupportedDType(other)),
    };

    let rho_2d = client
        .matmul(&ones_t, &f_2d)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let momentum = client
        .matmul(&c_t, &f_2d)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let momentum_corr = client
        .add(&momentum, &half_force_t)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let rho_safe = client
        .maximum(&rho_2d, &eps_t)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let vel_2d = client
        .div(&momentum_corr, &rho_safe)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;

    let mut vel_shape = Vec::with_capacity(spatial_dims.len() + 1);
    vel_shape.push(3);
    vel_shape.extend_from_slice(&spatial_dims);

    let rho_out = rho_2d
        .reshape(&spatial_dims)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;
    let vel_out = vel_2d
        .reshape(&vel_shape)
        .map_err(|err| CfdError::LinearSolve(err.to_string()))?;

    Ok((rho_out, vel_out))
}

fn wrap_axis(coord: i32, size: usize, periodic: bool) -> Option<usize> {
    let s = size as i32;
    if periodic {
        Some(((coord % s + s) % s) as usize)
    } else if coord < 0 || coord >= s {
        None
    } else {
        Some(coord as usize)
    }
}

/// Configuration for a coupled D3Q19 hydrodynamic + D3Q7 thermal channel LBM simulation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThermalChannelConfig {
    /// Grid dimensions `[nx, ny, nz]` (walls at `y = -0.5` and `y = ny - 0.5`; X and Z periodic).
    pub dims: [usize; 3],
    /// Hydrodynamic kinematic viscosity `nu` in lattice units.
    pub viscosity: f64,
    /// Thermal diffusivity `alpha` in lattice units (`c_{s,T}^2 = 1/4`, `tau_T = 4 * alpha + 0.5`).
    pub thermal_diffusivity: f64,
    /// Uniform streamwise body force `[fx, fy, fz]` in lattice units.
    pub body_force: [f64; 3],
    /// Fixed temperature at the bottom wall (`y = -0.5`).
    pub t_bottom: f64,
    /// Fixed temperature at the top wall (`y = ny - 0.5`).
    pub t_top: f64,
    /// Number of time steps to simulate.
    pub n_steps: usize,
}

/// Result of a coupled D3Q19 + D3Q7 thermal channel simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermalChannelResult {
    /// Mean temperature profile `T(y)` averaged over `(x, z)` for `y in 0..ny`.
    pub temperature_profile: Vec<f64>,
    /// Mean streamwise velocity profile `u_x(y)` averaged over `(x, z)` for `y in 0..ny`.
    pub velocity_x_profile: Vec<f64>,
    /// Full 3D temperature field flattened in `(z * ny + y) * nx + x` order.
    pub temperature: Vec<f64>,
    /// Number of time steps executed.
    pub steps_completed: usize,
}

const D3Q7_Q: usize = 7;
const D3Q7_C: [[i32; 3]; D3Q7_Q] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];
const D3Q7_OPP: [usize; D3Q7_Q] = [0, 2, 1, 4, 3, 6, 5];
const D3Q7_W: [f64; D3Q7_Q] = [0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125];

/// Runs a coupled D3Q19 hydrodynamic + D3Q7 thermal LBM channel simulation with
/// anti-bounce-back Dirichlet wall temperatures at `y = -0.5` (`t_bottom`) and
/// `y = ny - 0.5` (`t_top`).
pub fn solve_thermal_channel_lbm(config: ThermalChannelConfig) -> Result<ThermalChannelResult> {
    let [nx, ny, nz] = config.dims;
    if nx == 0 || ny < 2 || nz == 0 {
        return Err(CfdError::InvalidParameter(
            "thermal channel requires nx >= 1, ny >= 2, nz >= 1",
        ));
    }
    if !config.thermal_diffusivity.is_finite() || config.thermal_diffusivity <= 0.0 {
        return Err(CfdError::InvalidParameter(
            "thermal diffusivity must be > 0",
        ));
    }

    let mut flow = LbmGrid::new(LbmConfig {
        dims: config.dims,
        periodic: [true, false, true],
        viscosity: config.viscosity,
        body_force: config.body_force,
        initial_density: 1.0,
        n_steps: config.n_steps,
    })?;

    let tau_t = 4.0 * config.thermal_diffusivity + 0.5;
    let omega_t = 1.0 / tau_t;
    let t_init = 0.5 * (config.t_bottom + config.t_top);

    let n_cells = nx * ny * nz;
    let mut g_curr = vec![0.0; D3Q7_Q * n_cells];
    for (dir, &w) in D3Q7_W.iter().enumerate() {
        let val = w * t_init;
        let base = dir * n_cells;
        for idx in 0..n_cells {
            g_curr[base + idx] = val;
        }
    }
    let mut g_next = g_curr.clone();

    let has_flow = config.body_force.iter().any(|&f| f != 0.0);

    for _ in 0..config.n_steps {
        let velocity_opt = if has_flow {
            let wf = flow.step();
            Some(flow.extract_result(wf).velocity)
        } else {
            None
        };

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let u = velocity_opt.as_ref().map_or([0.0; 3], |v| v[idx]);

                    let mut g = [0.0; D3Q7_Q];
                    for dir in 0..D3Q7_Q {
                        let c = D3Q7_C[dir];
                        let sx = ((x as i32 - c[0]).rem_euclid(nx as i32)) as usize;
                        let sy_i = y as i32 - c[1];
                        let sz = ((z as i32 - c[2]).rem_euclid(nz as i32)) as usize;

                        if sy_i < 0 {
                            // Anti-bounce-back at bottom wall (y = -0.5, T = t_bottom).
                            let opp = D3Q7_OPP[dir];
                            g[dir] =
                                -g_curr[opp * n_cells + idx] + 2.0 * D3Q7_W[dir] * config.t_bottom;
                        } else if sy_i >= ny as i32 {
                            // Anti-bounce-back at top wall (y = ny - 0.5, T = t_top).
                            let opp = D3Q7_OPP[dir];
                            g[dir] =
                                -g_curr[opp * n_cells + idx] + 2.0 * D3Q7_W[dir] * config.t_top;
                        } else {
                            let src_idx = (sz * ny + sy_i as usize) * nx + sx;
                            g[dir] = g_curr[dir * n_cells + src_idx];
                        }
                    }

                    let temp: f64 = g.iter().sum();
                    for dir in 0..D3Q7_Q {
                        let c = D3Q7_C[dir];
                        let cu = (c[0] as f64) * u[0] + (c[1] as f64) * u[1] + (c[2] as f64) * u[2];
                        let geq = D3Q7_W[dir] * temp * (1.0 + 4.0 * cu);
                        g_next[dir * n_cells + idx] = g[dir] - omega_t * (g[dir] - geq);
                    }
                }
            }
        }
        std::mem::swap(&mut g_curr, &mut g_next);
    }

    let mut temperature = vec![0.0; n_cells];
    let mut temperature_profile = vec![0.0; ny];
    let mut velocity_x_profile = vec![0.0; ny];
    let final_flow = flow.extract_result([0.0; 3]);
    let inv_xz = 1.0 / ((nx * nz) as f64);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = (z * ny + y) * nx + x;
                let mut temp = 0.0;
                for dir in 0..D3Q7_Q {
                    temp += g_curr[dir * n_cells + idx];
                }
                temperature[idx] = temp;
                temperature_profile[y] += temp * inv_xz;
                velocity_x_profile[y] += final_flow.velocity[idx][0] * inv_xz;
            }
        }
    }

    Ok(ThermalChannelResult {
        temperature_profile,
        velocity_x_profile,
        temperature,
        steps_completed: config.n_steps,
    })
}

#[cfg(test)]
mod tests {
    use numr::prelude::{CpuDevice, CpuRuntime};

    use super::*;

    #[test]
    fn lbm_moments_tensor_f64_and_f32_match_cpu_extract() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let body_force = [1.0e-4, 0.0, 0.0];

        let mut grid = LbmGrid::new(LbmConfig {
            dims: [3, 4, 2],
            periodic: [true, false, true],
            viscosity: 0.1,
            body_force,
            initial_density: 1.0,
            n_steps: 20,
        })?;
        let res = grid.run(20);
        let n_cells = 3 * 4 * 2;

        // F64 check
        let f_f64 = grid.distributions_tensor::<CpuRuntime>(DType::F64, &device)?;
        assert_eq!(f_f64.shape(), [D3Q19_Q, 2, 4, 3]);
        let (rho_f64, vel_f64) = lbm_macroscopic_moments_tensor(&client, &f_f64, body_force)?;
        assert_eq!(rho_f64.dtype(), DType::F64);
        assert_eq!(rho_f64.shape(), [2, 4, 3]);
        assert_eq!(vel_f64.shape(), [3, 2, 4, 3]);
        let rho_vals_f64 = rho_f64.to_vec::<f64>();
        let vel_vals_f64 = vel_f64.to_vec::<f64>();
        for idx in 0..n_cells {
            assert!((rho_vals_f64[idx] - res.density[idx]).abs() < 1e-12);
            assert!((vel_vals_f64[idx] - res.velocity[idx][0]).abs() < 1e-12);
            assert!((vel_vals_f64[n_cells + idx] - res.velocity[idx][1]).abs() < 1e-12);
            assert!((vel_vals_f64[2 * n_cells + idx] - res.velocity[idx][2]).abs() < 1e-12);
        }

        // F32 check
        let f_f32 = grid.distributions_tensor::<CpuRuntime>(DType::F32, &device)?;
        assert_eq!(f_f32.dtype(), DType::F32);
        let (rho_f32, vel_f32) = lbm_macroscopic_moments_tensor(&client, &f_f32, body_force)?;
        assert_eq!(rho_f32.dtype(), DType::F32);
        assert_eq!(vel_f32.dtype(), DType::F32);
        let rho_vals_f32 = rho_f32.to_vec::<f32>();
        let vel_vals_f32 = vel_f32.to_vec::<f32>();
        for idx in 0..n_cells {
            assert!((f64::from(rho_vals_f32[idx]) - res.density[idx]).abs() < 1e-5);
            assert!((f64::from(vel_vals_f32[idx]) - res.velocity[idx][0]).abs() < 1e-5);
            assert!((f64::from(vel_vals_f32[n_cells + idx]) - res.velocity[idx][1]).abs() < 1e-5);
            assert!(
                (f64::from(vel_vals_f32[2 * n_cells + idx]) - res.velocity[idx][2]).abs() < 1e-5
            );
        }

        Ok(())
    }
}
