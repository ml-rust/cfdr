//! # cfdr
//!
//! Pure-Rust continuum fluid dynamics and aerodynamics built on `numr`:
//!
//! - [`network`]: 1D pressurized pipe and hydraulic piston networks (Colebrook-White friction,
//!   Todini-Pilati Global Gradient Algorithm, orifice valves, piston actuator forces `F = P * A`,
//!   and 1D Method of Characteristics transient water hammer).
//! - [`aero`]: Analytical NACA 4-digit airfoil generator and 3D Vortex Lattice Method (VLM)
//!   wing solver with Biot-Savart horseshoe vortices and Trefftz-plane induced drag.
//! - [`lbm`]: Fused pull-scheme D3Q19 TRT/MRT Lattice Boltzmann Method with Bouzidi curved-wall
//!   bounce-back, Momentum Exchange drag extraction, coupled D3Q7 thermal LBM, and an exported
//!   WGSL compute shader (`LBM_D3Q19_PULL_WGSL`) for `numr` `wgpu-raw-interop` dispatch.

pub mod aero;
pub mod error;
pub mod lbm;
pub mod linalg;
pub mod network;

pub use aero::{
    AirfoilPoint, AirfoilProfile, VlmResult, WingPlanform, naca4_profile, solve_wing_vlm,
    solve_wing_vlm_with_client, solve_wing_vlm_with_mesh,
};
pub use error::{CfdError, Result};
pub use lbm::{
    LBM_D3Q19_PULL_WGSL, LbmConfig, LbmGrid, LbmResult, ThermalChannelConfig, ThermalChannelResult,
    lbm_macroscopic_moments_tensor, solve_thermal_channel_lbm,
};
pub use linalg::{solve_dense, solve_dense_on, solve_dense_tensor};
pub use network::{
    HydraulicPistonPort, NetworkNode, NetworkSolution, OrificeValve, PipeNetwork, PipeSegment,
    WaterHammerConfig, WaterHammerResult, colebrook_white_friction_factor, simulate_water_hammer,
    water_hammer_wavespeed,
};
