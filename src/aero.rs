//! 3D aerodynamics: analytical NACA 4-digit airfoil generator and
//! 3D Vortex Lattice Method (VLM) wing solver with Biot-Savart horseshoe vortices.

use std::f64::consts::PI;

use numr::dtype::DType;
use numr::prelude::{CpuDevice, CpuRuntime, LinalgOps, Runtime, RuntimeClient};
use serde::{Deserialize, Serialize};

use crate::error::{CfdError, Result};
use crate::linalg::solve_dense_on;

/// 2D point on an airfoil section (normalized chord coordinates `x in [0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AirfoilPoint {
    /// Chordwise coordinate `x / c`.
    pub x: f64,
    /// Vertical coordinate `y / c`.
    pub y: f64,
}

/// Analytical NACA 4-digit airfoil geometry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirfoilProfile {
    /// Upper surface coordinates from leading edge (`x = 0`) to trailing edge (`x = 1`).
    pub upper: Vec<AirfoilPoint>,
    /// Lower surface coordinates from leading edge (`x = 0`) to trailing edge (`x = 1`).
    pub lower: Vec<AirfoilPoint>,
    /// Mean camber line coordinates from leading edge to trailing edge.
    pub camber: Vec<AirfoilPoint>,
    /// Maximum camber as a fraction of chord (`m`).
    pub max_camber: f64,
    /// Chordwise position of maximum camber as a fraction of chord (`p`).
    pub max_camber_pos: f64,
    /// Maximum thickness as a fraction of chord (`t`).
    pub thickness: f64,
}

/// Generates an analytical NACA 4-digit airfoil profile with cosine chordwise spacing.
///
/// # Parameters
/// - `m`: maximum camber as a fraction of chord (e.g., `0.02` for NACA 2412).
/// - `p`: chordwise position of maximum camber as a fraction of chord (e.g., `0.4`).
/// - `t`: maximum thickness as a fraction of chord (e.g., `0.12`).
/// - `n_points`: number of points along each surface (`>= 3`).
pub fn naca4_profile(m: f64, p: f64, t: f64, n_points: usize) -> Result<AirfoilProfile> {
    if n_points < 3 {
        return Err(CfdError::InvalidParameter("n_points must be >= 3"));
    }
    if !m.is_finite() || !(0.0..=0.2).contains(&m) {
        return Err(CfdError::InvalidParameter(
            "max camber m must be in [0, 0.2]",
        ));
    }
    if !p.is_finite() || !(0.0..1.0).contains(&p) {
        return Err(CfdError::InvalidParameter(
            "camber position p must be in [0, 1)",
        ));
    }
    if m > 0.0 && p <= 0.0 {
        return Err(CfdError::InvalidParameter(
            "camber position p must be > 0 when max camber m > 0",
        ));
    }
    if !t.is_finite() || t <= 0.0 || t > 0.5 {
        return Err(CfdError::InvalidParameter(
            "thickness t must be in (0, 0.5]",
        ));
    }

    let mut upper = Vec::with_capacity(n_points);
    let mut lower = Vec::with_capacity(n_points);
    let mut camber = Vec::with_capacity(n_points);

    let denom = (n_points - 1) as f64;
    for i in 0..n_points {
        let beta = PI * (i as f64) / denom;
        let x = 0.5 * (1.0 - beta.cos());

        // Standard closed-trailing-edge NACA 4-digit thickness distribution.
        let yt = 5.0
            * t
            * (0.2969 * x.sqrt() - 0.1260 * x - 0.3516 * x.powi(2) + 0.2843 * x.powi(3)
                - 0.1036 * x.powi(4));

        let (yc, dyc_dx) = if m == 0.0 {
            (0.0, 0.0)
        } else if x < p {
            (
                (m / (p * p)) * (2.0 * p * x - x * x),
                (2.0 * m / (p * p)) * (p - x),
            )
        } else {
            let one_minus_p = 1.0 - p;
            (
                (m / (one_minus_p * one_minus_p)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x),
                (2.0 * m / (one_minus_p * one_minus_p)) * (p - x),
            )
        };

        let theta = dyc_dx.atan();
        let sin_t = theta.sin();
        let cos_t = theta.cos();

        camber.push(AirfoilPoint { x, y: yc });
        upper.push(AirfoilPoint {
            x: x - yt * sin_t,
            y: yc + yt * cos_t,
        });
        lower.push(AirfoilPoint {
            x: x + yt * sin_t,
            y: yc - yt * cos_t,
        });
    }

    Ok(AirfoilProfile {
        upper,
        lower,
        camber,
        max_camber: m,
        max_camber_pos: p,
        thickness: t,
    })
}

/// 3D trapezoidal wing planform geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WingPlanform {
    /// Total wingspan `b` from tip to tip in meters.
    pub span_m: f64,
    /// Root chord `c_r` at `y = 0` in meters.
    pub root_chord_m: f64,
    /// Tip chord `c_t` at `|y| = b / 2` in meters.
    pub tip_chord_m: f64,
    /// Leading-edge sweep angle in degrees (positive = swept aft).
    pub sweep_deg: f64,
    /// Dihedral angle in degrees (positive = wingtips angled upward).
    pub dihedral_deg: f64,
    /// Linear geometric twist at the wingtip relative to root in degrees (negative = washout).
    pub twist_deg: f64,
}

impl WingPlanform {
    /// Planform reference area `S = 0.5 * (c_r + c_t) * b` in square meters.
    #[must_use]
    pub fn reference_area_m2(&self) -> f64 {
        0.5 * (self.root_chord_m + self.tip_chord_m) * self.span_m
    }

    /// Aspect ratio `AR = b^2 / S`.
    #[must_use]
    pub fn aspect_ratio(&self) -> f64 {
        (self.span_m * self.span_m) / self.reference_area_m2()
    }

    /// Mean aerodynamic chord (MAC) in meters.
    #[must_use]
    pub fn mean_aerodynamic_chord_m(&self) -> f64 {
        let lambda = self.tip_chord_m / self.root_chord_m;
        (2.0 / 3.0) * self.root_chord_m * (1.0 + lambda + lambda * lambda) / (1.0 + lambda)
    }
}

/// Aerodynamic force and load distribution computed by the 3D Vortex Lattice Method.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmResult {
    /// Total 3D wing lift coefficient `C_L`.
    pub cl: f64,
    /// Induced drag coefficient `C_{D,i}` computed in the Trefftz plane.
    pub cd_induced: f64,
    /// Pitching moment coefficient `C_m` about the root quarter-chord (positive nose-up).
    pub cm_pitch: f64,
    /// Total dimensional lift force in Newtons.
    pub lift_n: f64,
    /// Sectional lift coefficient `c_l(y)` across each spanwise strip from left tip to right tip.
    pub spanwise_cl: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Vec3([f64; 3]);

impl Vec3 {
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self([x, y, z])
    }

    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
        ])
    }

    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
        ])
    }

    fn scale(self, s: f64) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }

    fn dot(self, rhs: Self) -> f64 {
        self.0[0] * rhs.0[0] + self.0[1] * rhs.0[1] + self.0[2] * rhs.0[2]
    }

    fn cross(self, rhs: Self) -> Self {
        Self([
            self.0[1] * rhs.0[2] - self.0[2] * rhs.0[1],
            self.0[2] * rhs.0[0] - self.0[0] * rhs.0[2],
            self.0[0] * rhs.0[1] - self.0[1] * rhs.0[0],
        ])
    }

    fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

struct Panel {
    bound_a: Vec3,
    bound_b: Vec3,
    collocation: Vec3,
    normal: Vec3,
    span_idx: usize,
    bound_mid_x: f64,
    dy: f64,
}

/// Biot-Savart induced velocity at `p` from a unit-strength (`Gamma = 1`) finite vortex segment `a -> b`.
fn biot_savart_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let r1 = p.sub(a);
    let r2 = p.sub(b);
    let r0 = b.sub(a);
    let r1_norm = r1.norm();
    let r2_norm = r2.norm();
    let cross = r1.cross(r2);
    let cross_sq = cross.norm_sq();
    if cross_sq < 1e-14 || r1_norm < 1e-12 || r2_norm < 1e-12 {
        return Vec3::new(0.0, 0.0, 0.0);
    }
    let term = r0.dot(r1.scale(1.0 / r1_norm).sub(r2.scale(1.0 / r2_norm)));
    cross.scale(term / (4.0 * PI * cross_sq))
}

/// Biot-Savart induced velocity at `p` from a unit-strength semi-infinite vortex starting at `origin`
/// and extending along unit direction `dir` to `+infinity`.
fn biot_savart_semi_infinite(p: Vec3, origin: Vec3, dir: Vec3) -> Vec3 {
    let r = p.sub(origin);
    let r_norm = r.norm();
    let cross = dir.cross(r);
    let cross_sq = cross.norm_sq();
    if cross_sq < 1e-14 || r_norm < 1e-12 {
        return Vec3::new(0.0, 0.0, 0.0);
    }
    let factor = (1.0 + dir.dot(r) / r_norm) / (4.0 * PI * cross_sq);
    cross.scale(factor)
}

/// Induced velocity at `p` from a unit-strength horseshoe vortex (`-inf -> a -> b -> +inf`)
/// with trailing legs aligned with `wake_dir`.
fn horseshoe_induced_velocity(p: Vec3, a: Vec3, b: Vec3, wake_dir: Vec3) -> Vec3 {
    let v_bound = biot_savart_segment(p, a, b);
    let v_right = biot_savart_semi_infinite(p, b, wake_dir);
    let v_left = biot_savart_semi_infinite(p, a, wake_dir).scale(-1.0);
    v_bound.add(v_right).add(v_left)
}

/// Solves 3D inviscid lifting flow over a [`WingPlanform`] via the Vortex Lattice Method
/// using a default 24×4 horseshoe vortex lattice (12 cosine-spaced spanwise strips per
/// half-span, 4 chordwise panels).
pub fn solve_wing_vlm(
    wing: &WingPlanform,
    alpha_deg: f64,
    airspeed_m_s: f64,
    rho_kg_m3: f64,
) -> Result<VlmResult> {
    solve_wing_vlm_with_mesh(wing, alpha_deg, airspeed_m_s, rho_kg_m3, 12, 4)
}

/// Solves 3D inviscid lifting flow over a [`WingPlanform`] with explicit lattice resolution
/// on CPU in `DType::F64`.
pub fn solve_wing_vlm_with_mesh(
    wing: &WingPlanform,
    alpha_deg: f64,
    airspeed_m_s: f64,
    rho_kg_m3: f64,
    n_span_per_half: usize,
    n_chord: usize,
) -> Result<VlmResult> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_wing_vlm_with_client(
        &client,
        wing,
        alpha_deg,
        airspeed_m_s,
        rho_kg_m3,
        n_span_per_half,
        n_chord,
        DType::F64,
    )
}

/// Solves 3D inviscid lifting flow over a [`WingPlanform`] with explicit lattice resolution
/// on any `numr` runtime (`CPU`, `CUDA`, `WGPU`) in `DType::F64` or `DType::F32`.
#[allow(clippy::too_many_arguments)]
pub fn solve_wing_vlm_with_client<R, C>(
    client: &C,
    wing: &WingPlanform,
    alpha_deg: f64,
    airspeed_m_s: f64,
    rho_kg_m3: f64,
    n_span_per_half: usize,
    n_chord: usize,
    dtype: DType,
) -> Result<VlmResult>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + LinalgOps<R>,
{
    if !matches!(dtype, DType::F64 | DType::F32) {
        return Err(CfdError::UnsupportedDType(dtype));
    }
    if wing.span_m <= 0.0 || wing.root_chord_m <= 0.0 || wing.tip_chord_m <= 0.0 {
        return Err(CfdError::InvalidParameter(
            "wing span and chords must be > 0",
        ));
    }
    if airspeed_m_s <= 0.0 || rho_kg_m3 <= 0.0 {
        return Err(CfdError::InvalidParameter(
            "airspeed and air density must be > 0",
        ));
    }
    if n_span_per_half < 2 || n_chord < 1 {
        return Err(CfdError::InvalidParameter(
            "n_span_per_half must be >= 2 and n_chord >= 1",
        ));
    }

    let half_span = 0.5 * wing.span_m;
    let sweep_tan = wing.sweep_deg.to_radians().tan();
    let dihedral_rad = wing.dihedral_deg.to_radians();
    let dihedral_tan = dihedral_rad.tan();
    let twist_tip_rad = wing.twist_deg.to_radians();
    let alpha_rad = alpha_deg.to_radians();

    let n_span = 2 * n_span_per_half;
    let mut y_edges = Vec::with_capacity(n_span + 1);
    for j in 0..=n_span {
        let theta = PI * (j as f64) / (n_span as f64);
        let eta = -theta.cos();
        y_edges.push(eta * half_span);
    }

    let geom_at_y = |y: f64| -> (f64, f64, f64) {
        let frac = (y.abs() / half_span).clamp(0.0, 1.0);
        let chord = wing.root_chord_m + frac * (wing.tip_chord_m - wing.root_chord_m);
        let x_le = y.abs() * sweep_tan;
        let z_le = y.abs() * dihedral_tan;
        (x_le, z_le, chord)
    };

    let mut panels = Vec::with_capacity(n_span * n_chord);
    let mut strip_chords = Vec::with_capacity(n_span);
    let mut strip_y_mid = Vec::with_capacity(n_span);
    let mut strip_z_mid = Vec::with_capacity(n_span);
    let mut strip_dy = Vec::with_capacity(n_span);
    let mut strip_edge_z = Vec::with_capacity(n_span + 1);

    for &y in &y_edges {
        strip_edge_z.push(y.abs() * dihedral_tan);
    }

    for j in 0..n_span {
        let y_left = y_edges[j];
        let y_right = y_edges[j + 1];
        let y_mid = 0.5 * (y_left + y_right);
        let dy = y_right - y_left;

        let (x_le_l, z_le_l, c_l) = geom_at_y(y_left);
        let (x_le_r, z_le_r, c_r) = geom_at_y(y_right);
        let (x_le_m, z_le_m, c_m) = geom_at_y(y_mid);

        strip_chords.push(c_m);
        strip_y_mid.push(y_mid);
        strip_z_mid.push(z_le_m);
        strip_dy.push(dy);

        let frac_mid = (y_mid.abs() / half_span).clamp(0.0, 1.0);
        let local_twist = frac_mid * twist_tip_rad;
        let side_sign = if y_mid >= 0.0 { 1.0 } else { -1.0 };

        // Outward normal incorporating local twist (positive nose-up) and dihedral.
        let nx = local_twist.sin();
        let ny = -side_sign * dihedral_rad.sin() * local_twist.cos();
        let nz = dihedral_rad.cos() * local_twist.cos();
        let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
        let normal = Vec3::new(nx / n_len, ny / n_len, nz / n_len);

        for i in 0..n_chord {
            let frac_bound = ((i as f64) + 0.25) / (n_chord as f64);
            let frac_colloc = ((i as f64) + 0.75) / (n_chord as f64);

            let bound_a = Vec3::new(x_le_l + frac_bound * c_l, y_left, z_le_l);
            let bound_b = Vec3::new(x_le_r + frac_bound * c_r, y_right, z_le_r);
            let collocation = Vec3::new(x_le_m + frac_colloc * c_m, y_mid, z_le_m);
            let bound_mid_x = 0.5 * (bound_a.0[0] + bound_b.0[0]);

            panels.push(Panel {
                bound_a,
                bound_b,
                collocation,
                normal,
                span_idx: j,
                bound_mid_x,
                dy,
            });
        }
    }

    let n_panels = panels.len();
    let v_inf = Vec3::new(
        airspeed_m_s * alpha_rad.cos(),
        0.0,
        airspeed_m_s * alpha_rad.sin(),
    );
    let wake_dir = Vec3::new(1.0, 0.0, 0.0);

    // Assemble Aerodynamic Influence Coefficient (AIC) matrix A[i, j] = v_ij . n_i.
    let mut aic = vec![0.0; n_panels * n_panels];
    let mut rhs = vec![0.0; n_panels];

    for (i, pi) in panels.iter().enumerate() {
        rhs[i] = -v_inf.dot(pi.normal);
        for (j, pj) in panels.iter().enumerate() {
            let v_ind =
                horseshoe_induced_velocity(pi.collocation, pj.bound_a, pj.bound_b, wake_dir);
            aic[i * n_panels + j] = v_ind.dot(pi.normal);
        }
    }

    let gammas = solve_dense_on(client, &aic, &rhs, n_panels, dtype)?;

    // Integrate lift, pitching moment about root quarter-chord, and strip circulations.
    let x_ref = 0.25 * wing.root_chord_m;
    let cos_dihedral = dihedral_rad.cos();
    let mut strip_gamma = vec![0.0; n_span];
    let mut total_lift_n = 0.0;
    let mut total_pitch_moment_nm = 0.0;

    for (k, panel) in panels.iter().enumerate() {
        let gamma = gammas[k];
        strip_gamma[panel.span_idx] += gamma;
        let panel_lift = rho_kg_m3 * airspeed_m_s * gamma * panel.dy * cos_dihedral;
        total_lift_n += panel_lift;
        // Positive lift aft of x_ref pitches nose down (negative Cm).
        total_pitch_moment_nm -= (panel.bound_mid_x - x_ref) * panel_lift;
    }

    // Trefftz-plane induced drag: D_i = 0.5 * rho * sum_j Gamma_j * w_down_j * dy_j.
    let mut induced_drag_n = 0.0;
    for j in 0..n_span {
        let yj = strip_y_mid[j];
        let zj = strip_z_mid[j];
        let mut vz_trefftz = 0.0;
        for m in 0..n_span {
            let gm = strip_gamma[m];
            // Right trailing vortex at (y_edges[m+1], strip_edge_z[m+1]) with +gm.
            let dyr = yj - y_edges[m + 1];
            let dzr = zj - strip_edge_z[m + 1];
            let r2_r = dyr * dyr + dzr * dzr;
            if r2_r > 1e-14 {
                vz_trefftz += (gm / (2.0 * PI)) * (dyr / r2_r);
            }
            // Left trailing vortex at (y_edges[m], strip_edge_z[m]) with -gm.
            let dyl = yj - y_edges[m];
            let dzl = zj - strip_edge_z[m];
            let r2_l = dyl * dyl + dzl * dzl;
            if r2_l > 1e-14 {
                vz_trefftz -= (gm / (2.0 * PI)) * (dyl / r2_l);
            }
        }
        let w_down = -vz_trefftz;
        induced_drag_n += 0.5 * rho_kg_m3 * strip_gamma[j] * w_down * strip_dy[j];
    }

    let q_inf = 0.5 * rho_kg_m3 * airspeed_m_s * airspeed_m_s;
    let s_ref = wing.reference_area_m2();
    let mac = wing.mean_aerodynamic_chord_m();

    let cl = total_lift_n / (q_inf * s_ref);
    let cd_induced = induced_drag_n / (q_inf * s_ref);
    let cm_pitch = total_pitch_moment_nm / (q_inf * s_ref * mac);
    let spanwise_cl: Vec<f64> = strip_gamma
        .iter()
        .zip(strip_chords.iter())
        .map(|(&g, &c)| (2.0 * g) / (airspeed_m_s * c))
        .collect();

    Ok(VlmResult {
        cl,
        cd_induced,
        cm_pitch,
        lift_n: total_lift_n,
        spanwise_cl,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vlm_with_client_f64_and_f32_agree() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let wing = WingPlanform {
            span_m: 6.0,
            root_chord_m: 1.0,
            tip_chord_m: 1.0,
            sweep_deg: 0.0,
            dihedral_deg: 0.0,
            twist_deg: 0.0,
        };

        let res_f64 =
            solve_wing_vlm_with_client(&client, &wing, 5.0, 50.0, 1.225, 6, 2, DType::F64)?;
        let res_f32 =
            solve_wing_vlm_with_client(&client, &wing, 5.0, 50.0, 1.225, 6, 2, DType::F32)?;

        assert!((res_f64.cl - res_f32.cl).abs() < 1e-4);
        assert!((res_f64.cd_induced - res_f32.cd_induced).abs() < 1e-4);
        assert!((res_f64.cm_pitch - res_f32.cm_pitch).abs() < 1e-4);
        assert!((res_f64.lift_n - res_f32.lift_n).abs() / res_f64.lift_n < 1e-4);
        Ok(())
    }
}
