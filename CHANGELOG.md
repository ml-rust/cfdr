# Changelog

All notable changes to `cfdr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`cfdr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-07

### Added

- `cfdr::network`: steady pressurized pipe and hydraulic piston network solver, Colebrook-White friction, and transient water-hammer solver.
- `cfdr::aero`: NACA 4-digit airfoil generator and 3D Vortex Lattice Method (VLM) wing lift/drag solver.
- `cfdr::lbm`: 3D voxel-grid fluid and thermal Lattice Boltzmann solver with curved-wall bounce-back and a GPU WGSL compute shader.

[Unreleased]: https://github.com/ml-rust/cfdr/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ml-rust/cfdr/releases/tag/v0.1.0
