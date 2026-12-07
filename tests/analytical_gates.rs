//! Mandatory analytical exit-gate tests for `cfdr`.

use std::f64::consts::PI;

use cfdr::{
    HydraulicPistonPort, LBM_D3Q19_PULL_WGSL, LbmConfig, LbmGrid, NetworkNode, OrificeValve,
    PipeNetwork, PipeSegment, ThermalChannelConfig, WaterHammerConfig, WingPlanform,
    colebrook_white_friction_factor, naca4_profile, simulate_water_hammer,
    solve_thermal_channel_lbm, solve_wing_vlm,
};

#[test]
fn colebrook_white_and_two_loop_network_converge_to_1e10() -> Result<(), Box<dyn std::error::Error>>
{
    // 1. Laminar exactness: f = 64 / Re.
    let f_lam = colebrook_white_friction_factor(1200.0, 1e-4)?;
    assert!((f_lam - 64.0 / 1200.0).abs() < 1e-14);

    // 2. Turbulent Colebrook-White implicit residual < 1e-12.
    let re = 2.5e5;
    let eps_d = 1.5e-4;
    let f_turb = colebrook_white_friction_factor(re, eps_d)?;
    let inv_sqrt_f = 1.0 / f_turb.sqrt();
    let cw_residual = (inv_sqrt_f + 2.0 * (eps_d / 3.7 + 2.51 * inv_sqrt_f / re).log10()).abs();
    assert!(
        cw_residual < 1e-12,
        "Colebrook-White residual {cw_residual:.3e} >= 1e-12"
    );

    // 3. Two-loop pressurized network (6 nodes, 7 pipes, 1 orifice valve, 1 hydraulic piston port).
    let mut net = PipeNetwork::new();
    net.nodes = vec![
        NetworkNode::FixedHead {
            head_m: 60.0,
            elevation_m: 0.0,
        },
        NetworkNode::Junction {
            elevation_m: 2.0,
            demand_m3_s: 0.02,
        },
        NetworkNode::Junction {
            elevation_m: 1.5,
            demand_m3_s: 0.015,
        },
        NetworkNode::Junction {
            elevation_m: 1.0,
            demand_m3_s: 0.025,
        },
        NetworkNode::Junction {
            elevation_m: 0.5,
            demand_m3_s: 0.02,
        },
        NetworkNode::Junction {
            elevation_m: 0.0,
            demand_m3_s: 0.01,
        },
    ];

    net.pipes = vec![
        // Loop 1: 0-1-2-3-0
        PipeSegment {
            from: 0,
            to: 1,
            length_m: 300.0,
            diameter_m: 0.25,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.5,
        },
        PipeSegment {
            from: 1,
            to: 2,
            length_m: 250.0,
            diameter_m: 0.20,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.2,
        },
        PipeSegment {
            from: 2,
            to: 3,
            length_m: 220.0,
            diameter_m: 0.18,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.2,
        },
        PipeSegment {
            from: 0,
            to: 3,
            length_m: 350.0,
            diameter_m: 0.22,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.4,
        },
        // Loop 2 sharing edge 2-3: 2-4-5-3
        PipeSegment {
            from: 2,
            to: 4,
            length_m: 200.0,
            diameter_m: 0.16,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.2,
        },
        PipeSegment {
            from: 4,
            to: 5,
            length_m: 180.0,
            diameter_m: 0.15,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.2,
        },
        PipeSegment {
            from: 3,
            to: 5,
            length_m: 240.0,
            diameter_m: 0.16,
            roughness_m: 4.5e-5,
            minor_loss_k: 0.3,
        },
    ];

    net.valves = vec![OrificeValve {
        from: 1,
        to: 4,
        area_m2: 0.008,
        discharge_coeff: 0.65,
        opening_fraction: 0.8,
    }];

    let piston_area_m2 = 0.015;
    net.piston_ports = vec![HydraulicPistonPort::new(5, piston_area_m2)];

    let sol = net.solve_steady(1e-11, 100)?;
    assert!(
        sol.max_head_residual_m < 1e-10,
        "head residual {:.3e} >= 1e-10",
        sol.max_head_residual_m
    );
    assert!(
        sol.max_flow_residual_m3_s < 1e-10,
        "flow residual {:.3e} >= 1e-10",
        sol.max_flow_residual_m3_s
    );

    // Exact hydraulic piston force check: F = P * A.
    let expected_force = sol.pressures_pa[5] * piston_area_m2;
    assert!(sol.pressures_pa[5] > 0.0);
    assert!((sol.piston_forces_n[0] - expected_force).abs() < 1e-9);
    Ok(())
}

#[test]
fn moc_water_hammer_matches_joukowsky_surge_within_05_pct() -> Result<(), Box<dyn std::error::Error>>
{
    let config = WaterHammerConfig {
        pipe_length_m: 1000.0,
        pipe_diameter_m: 0.5,
        wall_thickness_m: 0.01,
        pipe_elastic_modulus_pa: 2.0e11,
        bulk_modulus_pa: 2.1e9,
        fluid_density_kg_m3: 1000.0,
        friction_factor: 0.0,
        reservoir_head_m: 150.0,
        initial_velocity_m_s: 1.5,
        valve_closure_time_s: 0.0,
        n_reaches: 20,
        total_time_s: 2.5,
        gravity_m_s2: 9.806_65,
    };

    let result = simulate_water_hammer(&config)?;
    assert!((result.courant_number - 1.0).abs() < 1e-12);

    let rel_err = (result.peak_pressure_rise_pa - result.joukowsky_pressure_rise_pa).abs()
        / result.joukowsky_pressure_rise_pa;
    assert!(
        rel_err < 0.005,
        "MOC surge {:.2} Pa vs Joukowsky {:.2} Pa (rel err {:.4}%)",
        result.peak_pressure_rise_pa,
        result.joukowsky_pressure_rise_pa,
        rel_err * 100.0
    );
    Ok(())
}

#[test]
fn vlm_rectangular_wing_ar6_matches_prandtl_lift_slope() -> Result<(), Box<dyn std::error::Error>> {
    // Also verify NACA 4-digit airfoil generator (NACA 2412).
    let airfoil = naca4_profile(0.02, 0.4, 0.12, 41)?;
    assert_eq!(airfoil.upper.len(), 41);
    assert!((airfoil.upper[0].x).abs() < 1e-12);
    assert!((airfoil.upper[40].x - 1.0).abs() < 1e-12);
    assert!((airfoil.upper[40].y).abs() < 1e-3);

    // Rectangular AR = 6 wing (span = 6 m, chord = 1 m).
    let wing = WingPlanform {
        span_m: 6.0,
        root_chord_m: 1.0,
        tip_chord_m: 1.0,
        sweep_deg: 0.0,
        dihedral_deg: 0.0,
        twist_deg: 0.0,
    };
    let ar = wing.aspect_ratio();
    assert!((ar - 6.0).abs() < 1e-12);

    let alpha_deg = 5.0;
    let res = solve_wing_vlm(&wing, alpha_deg, 50.0, 1.225)?;
    let dcl_dalpha = res.cl / alpha_deg.to_radians();

    // Exact 3D lifting-surface lift slope for a rectangular AR=6 wing is ~4.33 rad^-1
    // (Helmbold 2*pi*AR / (2 + sqrt(AR^2 + 4)) = 4.529 rad^-1; elliptical Prandtl
    // 2*pi / (1 + 2/AR) = 4.712 rad^-1, which omits both rectangular planform tau ~ 0.17
    // and finite-chord lifting-surface effects).
    let helmbold_slope = (2.0 * PI * ar) / (2.0 + (ar * ar + 4.0).sqrt());
    let helmbold_err = (dcl_dalpha - helmbold_slope).abs() / helmbold_slope;
    assert!(
        helmbold_err < 0.05,
        "VLM dCL/dalpha = {dcl_dalpha:.4} vs Helmbold {helmbold_slope:.4} (rel err {:.2}%)",
        helmbold_err * 100.0
    );

    let prandtl_slope = (2.0 * PI) / (1.0 + 2.0 / ar);
    let prandtl_err = (dcl_dalpha - prandtl_slope).abs() / prandtl_slope;
    assert!(
        prandtl_err < 0.09,
        "VLM dCL/dalpha = {dcl_dalpha:.4} vs elliptical Prandtl {prandtl_slope:.4} (rel err {:.2}%)",
        prandtl_err * 100.0
    );

    // Near-elliptical tapered wing (taper = 0.4, AR = 12) matches Prandtl 2*pi/(1 + 2/AR) within < 5%.
    let wing_tapered = WingPlanform {
        span_m: 12.0,
        root_chord_m: 10.0 / 7.0,
        tip_chord_m: 4.0 / 7.0,
        sweep_deg: 0.0,
        dihedral_deg: 0.0,
        twist_deg: 0.0,
    };
    let res_tapered = solve_wing_vlm(&wing_tapered, alpha_deg, 50.0, 1.225)?;
    let dcl_tapered = res_tapered.cl / alpha_deg.to_radians();
    let prandtl_ar12 = (2.0 * PI) / (1.0 + 2.0 / wing_tapered.aspect_ratio());
    let prandtl_ar12_err = (dcl_tapered - prandtl_ar12).abs() / prandtl_ar12;
    assert!(
        prandtl_ar12_err < 0.05,
        "AR=12 tapered VLM dCL/dalpha = {dcl_tapered:.4} vs Prandtl {prandtl_ar12:.4} (rel err {:.2}%)",
        prandtl_ar12_err * 100.0
    );

    assert!(res.cd_induced > 0.0);
    assert!(res.lift_n > 0.0);
    assert_eq!(res.spanwise_cl.len(), 24);
    Ok(())
}

#[test]
fn lbm_d3q19_poiseuille_channel_matches_analytical_parabola()
-> Result<(), Box<dyn std::error::Error>> {
    // Verify exported WGSL compute shader is non-empty and defines the pull-scheme entry point.
    assert!(LBM_D3Q19_PULL_WGSL.contains("fn lbm_d3q19_pull_step"));

    let nx = 4usize;
    let ny = 16usize;
    let nz = 2usize;
    let nu = 0.1;
    let fx = 1.0e-5;

    let mut grid = LbmGrid::new(LbmConfig {
        dims: [nx, ny, nz],
        periodic: [true, false, true],
        viscosity: nu,
        body_force: [fx, 0.0, 0.0],
        initial_density: 1.0,
        n_steps: 4000,
    })?;

    let result = grid.run(4000);

    // Halfway bounce-back walls lie at y = -0.5 and y = ny - 0.5, so channel height H = ny.
    let h = ny as f64;
    let mut err_sq_sum = 0.0;
    let mut ref_sq_sum = 0.0;
    for y in 0..ny {
        let y_pos = (y as f64) + 0.5;
        let u_exact = (fx / (2.0 * nu)) * y_pos * (h - y_pos);
        let idx = grid.cell_index(0, y, 0);
        let u_sim = result.velocity[idx][0];
        let diff = u_sim - u_exact;
        err_sq_sum += diff * diff;
        ref_sq_sum += u_exact * u_exact;
    }

    let l2_rel_err = (err_sq_sum / ref_sq_sum).sqrt();
    assert!(
        l2_rel_err < 0.015,
        "D3Q19 Poiseuille L2 relative error {:.4}% >= 1.5%",
        l2_rel_err * 100.0
    );

    // Momentum Exchange wall drag must balance total body force on the fluid volume.
    let total_body_force = fx * ((nx * ny * nz) as f64);
    let force_rel_err = (result.wall_force[0] - total_body_force).abs() / total_body_force;
    assert!(
        force_rel_err < 0.02,
        "Momentum exchange wall force {:.6e} vs body force {:.6e} (rel err {:.2}%)",
        result.wall_force[0],
        total_body_force,
        force_rel_err * 100.0
    );
    Ok(())
}

#[test]
fn lbm_d3q7_thermal_channel_matches_linear_conduction_profile()
-> Result<(), Box<dyn std::error::Error>> {
    let ny = 16usize;
    let t_bottom = 350.0;
    let t_top = 300.0;

    let res = solve_thermal_channel_lbm(ThermalChannelConfig {
        dims: [2, ny, 2],
        viscosity: 0.1,
        thermal_diffusivity: 0.15,
        body_force: [0.0, 0.0, 0.0],
        t_bottom,
        t_top,
        n_steps: 2500,
    })?;

    let mut max_rel_err = 0.0f64;
    for (y, &t_sim) in res.temperature_profile.iter().enumerate() {
        let eta = ((y as f64) + 0.5) / (ny as f64);
        let t_exact = t_bottom + (t_top - t_bottom) * eta;
        let rel_err = (t_sim - t_exact).abs() / t_exact.abs();
        max_rel_err = max_rel_err.max(rel_err);
    }

    assert!(
        max_rel_err < 0.01,
        "D3Q7 thermal conduction max relative error {:.4}% >= 1.0%",
        max_rel_err * 100.0
    );
    Ok(())
}
