<div align="center">

# cfdr

<h3>Pure-Rust continuum fluid dynamics and aerodynamics on numr.</h3>

<p>
  1D pressurized pipe/piston networks with MOC water hammer, 3D Aero Vortex Lattice Method (VLM) with NACA airfoils, and fused pull-scheme D3Q19/D3Q7 Lattice Boltzmann CFD.
</p>

</div>

## Modules

- **`cfdr::network`**: Exact Colebrook-White friction, Todini-Pilati Global Gradient Algorithm (GGA) steady pressurized networks, `HydraulicPistonPort` (`F = P * A`), and 1D Method of Characteristics (MOC) Joukowsky water hammer.
- **`cfdr::aero`**: Analytical NACA 4-digit airfoil generator and 3D Vortex Lattice Method (VLM) for wing lift, induced drag, and pitching moment.
- **`cfdr::lbm`**: Fused pull-scheme D3Q19 TRT/MRT LBM with Bouzidi interpolated curved-wall bounce-back, Momentum Exchange wall force extraction, coupled D3Q7 thermal LBM, and `LBM_D3Q19_PULL_WGSL` GPU compute shader (`<= 256 MiB` split storage buffers).

## License

Apache-2.0.
