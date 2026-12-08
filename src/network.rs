//! 1D pressurized pipe and hydraulic piston networks, Colebrook-White friction,
//! Todini-Pilati Global Gradient Algorithm (GGA), and Method of Characteristics (MOC)
//! transient water hammer.

use std::f64::consts::PI;

use numr::dtype::DType;
use numr::prelude::{CpuDevice, CpuRuntime, LinalgOps, Runtime, RuntimeClient};
use serde::{Deserialize, Serialize};

use crate::error::{CfdError, Result};
use crate::linalg::solve_dense_on;

/// Default liquid water density at 20 °C (kg/m³).
pub const DEFAULT_WATER_DENSITY_KG_M3: f64 = 998.2;
/// Default liquid water kinematic viscosity at 20 °C (m²/s).
pub const DEFAULT_WATER_KINEMATIC_VISCOSITY_M2_S: f64 = 1.004e-6;
/// Standard gravitational acceleration (m/s²).
pub const STANDARD_GRAVITY_M_S2: f64 = 9.806_65;

const LAMINAR_REYNOLDS_LIMIT: f64 = 2300.0;

/// Computes the Darcy-Weisbach friction factor via the exact Colebrook-White relation.
///
/// - Laminar regime (`Re < 2300`): `f = 64 / Re`.
/// - Turbulent regime (`Re >= 2300`): solves
///   `1 / sqrt(f) = -2 * log10(eps_over_d / 3.7 + 2.51 / (Re * sqrt(f)))`
///   via Newton-Raphson to `< 1e-12` residual.
pub fn colebrook_white_friction_factor(reynolds: f64, relative_roughness: f64) -> Result<f64> {
    if !reynolds.is_finite() || reynolds <= 0.0 {
        return Err(CfdError::InvalidParameter(
            "reynolds number must be finite and > 0",
        ));
    }
    if !relative_roughness.is_finite() || relative_roughness < 0.0 {
        return Err(CfdError::InvalidParameter(
            "relative roughness must be finite and >= 0",
        ));
    }

    if reynolds < LAMINAR_REYNOLDS_LIMIT {
        return Ok(64.0 / reynolds);
    }

    let (f, _) = colebrook_white_with_derivative(reynolds, relative_roughness)?;
    Ok(f)
}

/// Computes turbulent Colebrook-White `(f, df/dRe)` to `< 1e-13` accuracy.
fn colebrook_white_with_derivative(reynolds: f64, eps_over_d: f64) -> Result<(f64, f64)> {
    // Haaland explicit approximation for initial guess x = 1 / sqrt(f).
    let haaland_arg = (eps_over_d / 3.7).powf(1.11) + 6.9 / reynolds;
    let mut x = -1.8 * haaland_arg.log10();
    if !x.is_finite() || x <= 0.0 {
        x = 5.0;
    }

    let inv_ln10 = 1.0 / std::f64::consts::LN_10;
    let c1 = eps_over_d / 3.7;
    let c2 = 2.51 / reynolds;

    for _ in 0..32 {
        let arg = c1 + c2 * x;
        if arg <= 0.0 || !arg.is_finite() {
            return Err(CfdError::Numeric(
                "non-positive argument in Colebrook-White iteration",
            ));
        }
        let g = x + 2.0 * arg.log10();
        let dg = 1.0 + 2.0 * inv_ln10 * (c2 / arg);
        let dx = g / dg;
        x -= dx;
        if dx.abs() < 1e-13 && g.abs() < 1e-13 {
            let f = 1.0 / (x * x);
            let arg_f = c1 + c2 * x;
            let dx_dre = (2.0 * inv_ln10 * (2.51 * x / (reynolds * reynolds)))
                / (arg_f + 2.0 * inv_ln10 * c2);
            let df_dre = -2.0 * f * f.sqrt() * dx_dre;
            return Ok((f, df_dre));
        }
    }

    Err(CfdError::NonConvergence {
        solver: "Colebrook-White",
        residual: (x + 2.0 * (c1 + c2 * x).log10()).abs(),
        iterations: 32,
    })
}

/// Node in a pressurized pipe network.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum NetworkNode {
    /// Reservoir or pressure-regulated boundary with known piezometric head.
    FixedHead {
        /// Total piezometric head `H = z + P / (rho * g)` in meters.
        head_m: f64,
        /// Geometric elevation `z` in meters.
        elevation_m: f64,
    },
    /// Internal junction with unknown piezometric head and prescribed volumetric outflow demand.
    Junction {
        /// Geometric elevation `z` in meters.
        elevation_m: f64,
        /// Volumetric demand leaving the network at this junction (m³/s; negative = inflow).
        demand_m3_s: f64,
    },
}

impl NetworkNode {
    /// Returns the node geometric elevation in meters.
    #[must_use]
    pub fn elevation_m(&self) -> f64 {
        match *self {
            Self::FixedHead { elevation_m, .. } | Self::Junction { elevation_m, .. } => elevation_m,
        }
    }
}

/// Cylindrical pressurized pipe segment connecting two nodes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PipeSegment {
    /// Upstream reference node index (positive flow runs `from -> to`).
    pub from: usize,
    /// Downstream reference node index.
    pub to: usize,
    /// Pipe length in meters.
    pub length_m: f64,
    /// Internal pipe diameter in meters.
    pub diameter_m: f64,
    /// Absolute surface roughness `epsilon` in meters.
    pub roughness_m: f64,
    /// Sum of minor loss coefficients `K` (dimensionless).
    pub minor_loss_k: f64,
}

/// Variable-opening orifice valve connecting two nodes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrificeValve {
    /// Upstream reference node index.
    pub from: usize,
    /// Downstream reference node index.
    pub to: usize,
    /// Full-open orifice area in square meters.
    pub area_m2: f64,
    /// Discharge coefficient `C_d` (dimensionless, typically 0.6–0.8).
    pub discharge_coeff: f64,
    /// Opening fraction in `(0, 1]`.
    pub opening_fraction: f64,
}

/// Hydraulic piston actuator port coupled to a network node.
///
/// Computes exact axial actuator force `F = (P - P_ref) * A` for multibody dynamics coupling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HydraulicPistonPort {
    /// Index of the network node supplying pressure to this piston chamber.
    pub node: usize,
    /// Effective piston area `A` in square meters.
    pub area_m2: f64,
    /// Ambient or back-chamber reference pressure `P_ref` in Pascals.
    pub reference_pressure_pa: f64,
}

impl HydraulicPistonPort {
    /// Creates a piston port referenced to gauge zero (`P_ref = 0 Pa`).
    #[must_use]
    pub fn new(node: usize, area_m2: f64) -> Self {
        Self {
            node,
            area_m2,
            reference_pressure_pa: 0.0,
        }
    }

    /// Computes exact actuator force `F = (P - P_ref) * A` in Newtons.
    #[must_use]
    pub fn actuator_force_n(&self, gauge_pressure_pa: f64) -> f64 {
        (gauge_pressure_pa - self.reference_pressure_pa) * self.area_m2
    }
}

/// Steady-state pressurized pipe and hydraulic network definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipeNetwork {
    /// Network nodes (must include at least one `FixedHead` node).
    pub nodes: Vec<NetworkNode>,
    /// Cylindrical pipe segments.
    pub pipes: Vec<PipeSegment>,
    /// Orifice valves.
    pub valves: Vec<OrificeValve>,
    /// Hydraulic piston actuator ports attached to nodes.
    pub piston_ports: Vec<HydraulicPistonPort>,
    /// Fluid density `rho` in kg/m³.
    pub fluid_density_kg_m3: f64,
    /// Fluid kinematic viscosity `nu` in m²/s.
    pub kinematic_viscosity_m2_s: f64,
    /// Gravitational acceleration `g` in m/s².
    pub gravity_m_s2: f64,
}

/// Converged steady-state solution of a [`PipeNetwork`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkSolution {
    /// Piezometric head `H_i` at each node in meters.
    pub heads_m: Vec<f64>,
    /// Gauge pressure `P_i = rho * g * (H_i - z_i)` at each node in Pascals.
    pub pressures_pa: Vec<f64>,
    /// Volumetric flow rate `Q` in each pipe segment (m³/s, positive `from -> to`).
    pub pipe_flows_m3_s: Vec<f64>,
    /// Volumetric flow rate `Q` in each orifice valve (m³/s, positive `from -> to`).
    pub valve_flows_m3_s: Vec<f64>,
    /// Exact actuator force `F = (P - P_ref) * A` for each [`HydraulicPistonPort`] in Newtons.
    pub piston_forces_n: Vec<f64>,
    /// Maximum energy equation head residual across all links in meters.
    pub max_head_residual_m: f64,
    /// Maximum continuity residual across all junction nodes in m³/s.
    pub max_flow_residual_m3_s: f64,
    /// Number of Todini-Pilati GGA iterations performed.
    pub iterations: usize,
}

impl PipeNetwork {
    /// Creates an empty network with standard 20 °C water properties.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            pipes: Vec::new(),
            valves: Vec::new(),
            piston_ports: Vec::new(),
            fluid_density_kg_m3: DEFAULT_WATER_DENSITY_KG_M3,
            kinematic_viscosity_m2_s: DEFAULT_WATER_KINEMATIC_VISCOSITY_M2_S,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
        }
    }

    /// Solves the steady-state pressurized network via the Todini-Pilati Global Gradient Algorithm
    /// on CPU in `DType::F64`.
    pub fn solve_steady(&self, tolerance: f64, max_iterations: usize) -> Result<NetworkSolution> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        self.solve_steady_with_client(&client, tolerance, max_iterations, DType::F64)
    }

    /// Solves the steady-state pressurized network via the Todini-Pilati Global Gradient Algorithm
    /// on any `numr` runtime (`CPU`, `CUDA`, `WGPU`) in `DType::F64` or `DType::F32`.
    pub fn solve_steady_with_client<R, C>(
        &self,
        client: &C,
        tolerance: f64,
        max_iterations: usize,
        dtype: DType,
    ) -> Result<NetworkSolution>
    where
        R: Runtime<DType = DType>,
        C: RuntimeClient<R> + LinalgOps<R>,
    {
        if !matches!(dtype, DType::F64 | DType::F32) {
            return Err(CfdError::UnsupportedDType(dtype));
        }
        self.validate_topology(tolerance, max_iterations)?;

        let n_nodes = self.nodes.len();
        let n_pipes = self.pipes.len();
        let n_valves = self.valves.len();
        let n_links = n_pipes + n_valves;

        let mut junc_of_node: Vec<Option<usize>> = vec![None; n_nodes];
        let mut node_of_junc: Vec<usize> = Vec::new();
        let mut heads = vec![0.0; n_nodes];
        let mut fixed_head_sum = 0.0;
        let mut fixed_count = 0usize;

        for (idx, node) in self.nodes.iter().enumerate() {
            match *node {
                NetworkNode::FixedHead { head_m, .. } => {
                    heads[idx] = head_m;
                    fixed_head_sum += head_m;
                    fixed_count += 1;
                }
                NetworkNode::Junction { .. } => {
                    junc_of_node[idx] = Some(node_of_junc.len());
                    node_of_junc.push(idx);
                }
            }
        }

        if fixed_count == 0 {
            return Err(CfdError::Topology(
                "network must contain at least one FixedHead node",
            ));
        }
        let mean_fixed_head = fixed_head_sum / (fixed_count as f64);
        for &node_idx in &node_of_junc {
            heads[node_idx] = mean_fixed_head;
        }

        let n_junc = node_of_junc.len();
        let mut flows = vec![1e-3; n_links];

        // Edge endpoints for unified link indexing (pipes first, then valves).
        let mut link_from = Vec::with_capacity(n_links);
        let mut link_to = Vec::with_capacity(n_links);
        for p in &self.pipes {
            link_from.push(p.from);
            link_to.push(p.to);
        }
        for v in &self.valves {
            link_from.push(v.from);
            link_to.push(v.to);
        }

        let mut max_head_res = f64::INFINITY;
        let mut max_flow_res = f64::INFINITY;
        let mut iterations = 0usize;

        for iter in 1..=max_iterations {
            iterations = iter;

            let mut h_loss = vec![0.0; n_links];
            let mut dh_dq = vec![0.0; n_links];
            let mut r_energy = vec![0.0; n_links];

            for k in 0..n_links {
                let (hl, deriv) = if k < n_pipes {
                    self.pipe_head_loss_and_deriv(&self.pipes[k], flows[k])?
                } else {
                    self.valve_head_loss_and_deriv(&self.valves[k - n_pipes], flows[k])
                };
                h_loss[k] = hl;
                dh_dq[k] = deriv.max(1e-12);
                let u = link_from[k];
                let v = link_to[k];
                r_energy[k] = hl - (heads[u] - heads[v]);
            }

            let mut r_cont = vec![0.0; n_junc];
            for (j_idx, &node_idx) in node_of_junc.iter().enumerate() {
                if let NetworkNode::Junction { demand_m3_s, .. } = self.nodes[node_idx] {
                    r_cont[j_idx] = -demand_m3_s;
                }
            }
            for k in 0..n_links {
                if let Some(j_from) = junc_of_node[link_from[k]] {
                    r_cont[j_from] -= flows[k];
                }
                if let Some(j_to) = junc_of_node[link_to[k]] {
                    r_cont[j_to] += flows[k];
                }
            }

            max_head_res = r_energy.iter().map(|v| v.abs()).fold(0.0, f64::max);
            max_flow_res = r_cont.iter().map(|v| v.abs()).fold(0.0, f64::max);

            if max_head_res <= tolerance && max_flow_res <= tolerance {
                return Ok(self.build_solution(
                    heads,
                    flows,
                    max_head_res,
                    max_flow_res,
                    iterations,
                ));
            }

            // Assemble Schur complement M = A * D^{-1} * A^T and rhs = r_cont - A * D^{-1} * r_energy.
            if n_junc > 0 {
                let mut m_mat = vec![0.0; n_junc * n_junc];
                let mut rhs = r_cont.clone();

                for k in 0..n_links {
                    let inv_d = 1.0 / dh_dq[k];
                    let j_from = junc_of_node[link_from[k]];
                    let j_to = junc_of_node[link_to[k]];

                    if let Some(jf) = j_from {
                        m_mat[jf * n_junc + jf] += inv_d;
                        rhs[jf] += inv_d * r_energy[k];
                    }
                    if let Some(jt) = j_to {
                        m_mat[jt * n_junc + jt] += inv_d;
                        rhs[jt] -= inv_d * r_energy[k];
                    }
                    if let (Some(jf), Some(jt)) = (j_from, j_to) {
                        m_mat[jf * n_junc + jt] -= inv_d;
                        m_mat[jt * n_junc + jf] -= inv_d;
                    }
                }

                let dh = solve_dense_on(client, &m_mat, &rhs, n_junc, dtype)?;

                // Compute dQ = -D^{-1} * (r_energy + A^T * dH).
                let mut dq = vec![0.0; n_links];
                for k in 0..n_links {
                    let dh_from = junc_of_node[link_from[k]].map_or(0.0, |j| dh[j]);
                    let dh_to = junc_of_node[link_to[k]].map_or(0.0, |j| dh[j]);
                    let at_dh = dh_to - dh_from;
                    dq[k] = -(r_energy[k] + at_dh) / dh_dq[k];
                }

                for (j_idx, &node_idx) in node_of_junc.iter().enumerate() {
                    heads[node_idx] += dh[j_idx];
                }
                for k in 0..n_links {
                    flows[k] += dq[k];
                }
            } else {
                // Only fixed-head nodes exist: update link flows directly by 1D Newton step.
                for k in 0..n_links {
                    flows[k] -= r_energy[k] / dh_dq[k];
                }
            }
        }

        Err(CfdError::NonConvergence {
            solver: "Todini-Pilati GGA",
            residual: max_head_res.max(max_flow_res),
            iterations,
        })
    }

    fn validate_topology(&self, tolerance: f64, max_iterations: usize) -> Result<()> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(CfdError::InvalidParameter(
                "tolerance must be finite and > 0",
            ));
        }
        if max_iterations == 0 {
            return Err(CfdError::InvalidParameter("max_iterations must be > 0"));
        }
        if !self.fluid_density_kg_m3.is_finite() || self.fluid_density_kg_m3 <= 0.0 {
            return Err(CfdError::InvalidParameter("fluid density must be > 0"));
        }
        if !self.kinematic_viscosity_m2_s.is_finite() || self.kinematic_viscosity_m2_s <= 0.0 {
            return Err(CfdError::InvalidParameter(
                "kinematic viscosity must be > 0",
            ));
        }
        if !self.gravity_m_s2.is_finite() || self.gravity_m_s2 <= 0.0 {
            return Err(CfdError::InvalidParameter("gravity must be > 0"));
        }
        if self.nodes.is_empty() {
            return Err(CfdError::Topology("network must contain at least one node"));
        }
        let n = self.nodes.len();
        for p in &self.pipes {
            if p.from >= n || p.to >= n || p.from == p.to {
                return Err(CfdError::Topology(
                    "pipe endpoint index out of bounds or self-loop",
                ));
            }
            if p.length_m <= 0.0
                || p.diameter_m <= 0.0
                || p.roughness_m < 0.0
                || p.minor_loss_k < 0.0
            {
                return Err(CfdError::InvalidParameter(
                    "invalid pipe geometric parameter",
                ));
            }
        }
        for v in &self.valves {
            if v.from >= n || v.to >= n || v.from == v.to {
                return Err(CfdError::Topology(
                    "valve endpoint index out of bounds or self-loop",
                ));
            }
            if v.area_m2 <= 0.0
                || v.discharge_coeff <= 0.0
                || v.opening_fraction <= 0.0
                || v.opening_fraction > 1.0
            {
                return Err(CfdError::InvalidParameter(
                    "invalid orifice valve parameter",
                ));
            }
        }
        for port in &self.piston_ports {
            if port.node >= n {
                return Err(CfdError::Topology("piston port node index out of bounds"));
            }
            if port.area_m2 <= 0.0 {
                return Err(CfdError::InvalidParameter("piston port area must be > 0"));
            }
        }
        Ok(())
    }

    fn pipe_head_loss_and_deriv(&self, pipe: &PipeSegment, q: f64) -> Result<(f64, f64)> {
        let g = self.gravity_m_s2;
        let nu = self.kinematic_viscosity_m2_s;
        let d = pipe.diameter_m;
        let area = 0.25 * PI * d * d;
        let q_abs = q.abs();
        let velocity = q_abs / area;
        let re = velocity * d / nu;

        if re < LAMINAR_REYNOLDS_LIMIT {
            let r_lam = 128.0 * nu * pipe.length_m / (PI * g * d.powi(4));
            let k_minor = pipe.minor_loss_k / (2.0 * g * area * area);
            let hl = r_lam * q + k_minor * q * q_abs;
            let deriv = r_lam + 2.0 * k_minor * q_abs;
            return Ok((hl, deriv));
        }

        let eps_over_d = pipe.roughness_m / d;
        let (f, df_dre) = colebrook_white_with_derivative(re, eps_over_d)?;
        let denom = 2.0 * g * area * area;
        let l_over_d = pipe.length_m / d;
        let k_total = (f * l_over_d + pipe.minor_loss_k) / denom;
        let hl = k_total * q * q_abs;
        let deriv =
            (2.0 * (f * l_over_d + pipe.minor_loss_k) + re * df_dre * l_over_d) * q_abs / denom;
        Ok((hl, deriv))
    }

    fn valve_head_loss_and_deriv(&self, valve: &OrificeValve, q: f64) -> (f64, f64) {
        let a_eff = valve.area_m2 * valve.opening_fraction;
        let cd_a = valve.discharge_coeff * a_eff;
        let k_v = 1.0 / (2.0 * self.gravity_m_s2 * cd_a * cd_a);
        let q_abs = q.abs();
        (k_v * q * q_abs, 2.0 * k_v * q_abs + 1e-12)
    }

    fn build_solution(
        &self,
        heads_m: Vec<f64>,
        flows: Vec<f64>,
        max_head_residual_m: f64,
        max_flow_residual_m3_s: f64,
        iterations: usize,
    ) -> NetworkSolution {
        let rho_g = self.fluid_density_kg_m3 * self.gravity_m_s2;
        let pressures_pa: Vec<f64> = heads_m
            .iter()
            .zip(self.nodes.iter())
            .map(|(&h, node)| rho_g * (h - node.elevation_m()))
            .collect();

        let n_pipes = self.pipes.len();
        let pipe_flows_m3_s = flows[..n_pipes].to_vec();
        let valve_flows_m3_s = flows[n_pipes..].to_vec();

        let piston_forces_n: Vec<f64> = self
            .piston_ports
            .iter()
            .map(|port| port.actuator_force_n(pressures_pa[port.node]))
            .collect();

        NetworkSolution {
            heads_m,
            pressures_pa,
            pipe_flows_m3_s,
            valve_flows_m3_s,
            piston_forces_n,
            max_head_residual_m,
            max_flow_residual_m3_s,
            iterations,
        }
    }
}

impl Default for PipeNetwork {
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the acoustic pressure wavespeed `a` (m/s) in an elastic thin-walled conduit:
///
/// `a = sqrt((K / rho) / (1 + (K * D) / (E_pipe * e)))`
pub fn water_hammer_wavespeed(
    bulk_modulus_pa: f64,
    fluid_density_kg_m3: f64,
    pipe_diameter_m: f64,
    pipe_elastic_modulus_pa: f64,
    wall_thickness_m: f64,
) -> Result<f64> {
    if bulk_modulus_pa <= 0.0
        || fluid_density_kg_m3 <= 0.0
        || pipe_diameter_m <= 0.0
        || pipe_elastic_modulus_pa <= 0.0
        || wall_thickness_m <= 0.0
    {
        return Err(CfdError::InvalidParameter(
            "all wavespeed physical parameters must be > 0",
        ));
    }
    let denom =
        1.0 + (bulk_modulus_pa * pipe_diameter_m) / (pipe_elastic_modulus_pa * wall_thickness_m);
    Ok(((bulk_modulus_pa / fluid_density_kg_m3) / denom).sqrt())
}

/// Configuration for a 1D Method of Characteristics (MOC) water-hammer transient simulation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WaterHammerConfig {
    /// Pipe length `L` in meters.
    pub pipe_length_m: f64,
    /// Pipe internal diameter `D` in meters.
    pub pipe_diameter_m: f64,
    /// Pipe wall thickness `e` in meters.
    pub wall_thickness_m: f64,
    /// Pipe wall elastic modulus `E_pipe` in Pascals.
    pub pipe_elastic_modulus_pa: f64,
    /// Fluid bulk modulus `K` in Pascals.
    pub bulk_modulus_pa: f64,
    /// Fluid density `rho` in kg/m³.
    pub fluid_density_kg_m3: f64,
    /// Constant Darcy-Weisbach friction factor `f` (`>= 0`).
    pub friction_factor: f64,
    /// Upstream constant-head reservoir elevation/head `H_0` in meters.
    pub reservoir_head_m: f64,
    /// Initial steady flow velocity `v_0` in m/s.
    pub initial_velocity_m_s: f64,
    /// Downstream valve linear closure duration in seconds (`0.0` for instantaneous closure).
    pub valve_closure_time_s: f64,
    /// Number of spatial reaches `N` along the pipe (`N >= 2`).
    pub n_reaches: usize,
    /// Total simulated duration in seconds.
    pub total_time_s: f64,
    /// Gravitational acceleration `g` in m/s².
    pub gravity_m_s2: f64,
}

/// Result of a 1D Method of Characteristics (MOC) water-hammer simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterHammerResult {
    /// Acoustic pressure wavespeed `a` in m/s.
    pub wavespeed_m_s: f64,
    /// Courant number `Cr = a * dt / dx` (exact `1.0`).
    pub courant_number: f64,
    /// Time step `dt = dx / a` in seconds.
    pub dt_s: f64,
    /// Sampled simulation timestamps in seconds.
    pub times_s: Vec<f64>,
    /// Piezometric head history at the downstream valve in meters.
    pub valve_head_m: Vec<f64>,
    /// Gauge pressure history at the downstream valve in Pascals.
    pub valve_pressure_pa: Vec<f64>,
    /// Peak positive pressure rise above initial valve pressure in Pascals.
    pub peak_pressure_rise_pa: f64,
    /// Analytical Joukowsky surge `Delta P = rho * a * v_0` in Pascals.
    pub joukowsky_pressure_rise_pa: f64,
}

/// Runs a 1D Method of Characteristics (MOC) transient water-hammer simulation at `Cr = 1.0`.
pub fn simulate_water_hammer(config: &WaterHammerConfig) -> Result<WaterHammerResult> {
    if config.pipe_length_m <= 0.0
        || config.n_reaches < 2
        || config.total_time_s <= 0.0
        || config.gravity_m_s2 <= 0.0
        || config.friction_factor < 0.0
        || config.valve_closure_time_s < 0.0
    {
        return Err(CfdError::InvalidParameter(
            "invalid water hammer configuration",
        ));
    }

    let a = water_hammer_wavespeed(
        config.bulk_modulus_pa,
        config.fluid_density_kg_m3,
        config.pipe_diameter_m,
        config.pipe_elastic_modulus_pa,
        config.wall_thickness_m,
    )?;

    let n = config.n_reaches;
    let dx = config.pipe_length_m / (n as f64);
    let dt = dx / a;
    let n_steps = (config.total_time_s / dt).ceil() as usize;

    let area = 0.25 * PI * config.pipe_diameter_m * config.pipe_diameter_m;
    let q0 = config.initial_velocity_m_s * area;
    let b_char = a / (config.gravity_m_s2 * area);
    let r_reach = config.friction_factor * dx
        / (2.0 * config.gravity_m_s2 * config.pipe_diameter_m * area * area);

    // Steady-state initial hydraulic grade line.
    let mut h = vec![0.0; n + 1];
    let mut q = vec![q0; n + 1];
    for (i, hi) in h.iter_mut().enumerate() {
        *hi = config.reservoir_head_m - (i as f64) * r_reach * q0 * q0.abs();
    }
    let h_valve_init = h[n];
    let rho_g = config.fluid_density_kg_m3 * config.gravity_m_s2;

    let mut h_next = vec![0.0; n + 1];
    let mut q_next = vec![0.0; n + 1];

    let mut times_s = Vec::with_capacity(n_steps + 1);
    let mut valve_head_m = Vec::with_capacity(n_steps + 1);
    let mut valve_pressure_pa = Vec::with_capacity(n_steps + 1);

    times_s.push(0.0);
    valve_head_m.push(h_valve_init);
    valve_pressure_pa.push(rho_g * h_valve_init);

    let mut max_valve_head = h_valve_init;

    for step in 1..=n_steps {
        let t = (step as f64) * dt;

        // Upstream constant-head reservoir boundary (i = 0).
        let cm_0 = h[1] - b_char * q[1] + r_reach * q[1] * q[1].abs();
        h_next[0] = config.reservoir_head_m;
        q_next[0] = (h_next[0] - cm_0) / b_char;

        // Interior characteristic intersections (1..n).
        for i in 1..n {
            let cp = h[i - 1] + b_char * q[i - 1] - r_reach * q[i - 1] * q[i - 1].abs();
            let cm = h[i + 1] - b_char * q[i + 1] + r_reach * q[i + 1] * q[i + 1].abs();
            h_next[i] = 0.5 * (cp + cm);
            q_next[i] = (cp - cm) / (2.0 * b_char);
        }

        // Downstream closing valve boundary (i = n).
        let cp_n = h[n - 1] + b_char * q[n - 1] - r_reach * q[n - 1] * q[n - 1].abs();
        if config.valve_closure_time_s <= 0.0 || t >= config.valve_closure_time_s {
            q_next[n] = 0.0;
            h_next[n] = cp_n;
        } else {
            let tau = (1.0 - t / config.valve_closure_time_s).clamp(0.0, 1.0);
            if h_valve_init > 0.0 && cp_n > 0.0 {
                let cv = (tau * q0) * (tau * q0) / h_valve_init;
                let disc = (0.5 * b_char * cv).powi(2) + cv * cp_n;
                q_next[n] = -0.5 * b_char * cv + disc.sqrt();
                h_next[n] = cp_n - b_char * q_next[n];
            } else {
                q_next[n] = 0.0;
                h_next[n] = cp_n;
            }
        }

        std::mem::swap(&mut h, &mut h_next);
        std::mem::swap(&mut q, &mut q_next);

        if h[n] > max_valve_head {
            max_valve_head = h[n];
        }
        times_s.push(t);
        valve_head_m.push(h[n]);
        valve_pressure_pa.push(rho_g * h[n]);
    }

    let peak_pressure_rise_pa = rho_g * (max_valve_head - h_valve_init);
    let joukowsky_pressure_rise_pa =
        config.fluid_density_kg_m3 * a * config.initial_velocity_m_s.abs();

    Ok(WaterHammerResult {
        wavespeed_m_s: a,
        courant_number: a * dt / dx,
        dt_s: dt,
        times_s,
        valve_head_m,
        valve_pressure_pa,
        peak_pressure_rise_pa,
        joukowsky_pressure_rise_pa,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_steady_with_client_f64_and_f32_agree() -> Result<()> {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let mut net = PipeNetwork::new();
        net.nodes = vec![
            NetworkNode::FixedHead {
                head_m: 50.0,
                elevation_m: 0.0,
            },
            NetworkNode::Junction {
                elevation_m: 1.0,
                demand_m3_s: 0.02,
            },
            NetworkNode::Junction {
                elevation_m: 0.5,
                demand_m3_s: 0.015,
            },
        ];
        net.pipes = vec![
            PipeSegment {
                from: 0,
                to: 1,
                length_m: 200.0,
                diameter_m: 0.2,
                roughness_m: 4.5e-5,
                minor_loss_k: 0.3,
            },
            PipeSegment {
                from: 1,
                to: 2,
                length_m: 180.0,
                diameter_m: 0.15,
                roughness_m: 4.5e-5,
                minor_loss_k: 0.2,
            },
            PipeSegment {
                from: 0,
                to: 2,
                length_m: 250.0,
                diameter_m: 0.18,
                roughness_m: 4.5e-5,
                minor_loss_k: 0.2,
            },
        ];

        let sol_f64 = net.solve_steady_with_client(&client, 1e-10, 100, DType::F64)?;
        let sol_f32 = net.solve_steady_with_client(&client, 1e-6, 100, DType::F32)?;

        for (h64, h32) in sol_f64.heads_m.iter().zip(sol_f32.heads_m.iter()) {
            assert!((h64 - h32).abs() < 1e-5);
        }
        for (q64, q32) in sol_f64
            .pipe_flows_m3_s
            .iter()
            .zip(sol_f32.pipe_flows_m3_s.iter())
        {
            assert!((q64 - q32).abs() < 1e-5);
        }
        Ok(())
    }
}
