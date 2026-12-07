<div align="center">

# cfdr

<h3>Fluid flow, pipe networks, and wing aerodynamics in pure Rust.</h3>

<p>
  Simulate pressurized pipes and hydraulic pistons, calculate wing lift and drag, and run 3D fluid and cooling flow on CPU or GPU via <a href="https://github.com/ml-rust/numr">numr</a>.
</p>

<p>
  <a href="#what-it-solves"><strong>What It Solves</strong></a>
  ·
  <a href="#installation"><strong>Install</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://github.com/ml-rust/cfdr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/cfdr/ci.yml?branch=main&label=CI" alt="CI status">
  </a>
  <a href="https://crates.io/crates/cfdr">
    <img src="https://img.shields.io/crates/v/cfdr.svg" alt="crates.io">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/cfdr" alt="License: Apache-2.0">
  </a>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

</div>

`cfdr` is a pure-Rust fluid and aerodynamics library for CAD, mechanical engineering, and building HVAC tools.

- **No Python or C++ runtime**: Compiles into a single Rust binary.
- **No fragile fluid meshing**: 3D flow runs on a structured voxel grid directly against curved walls.
- **Safe & deterministic**: Enforces `unsafe_code = "forbid"` and zero-panic Clippy rules.

## What It Solves

| Module | What It Does | Typical Uses |
| --- | --- | --- |
| `cfdr::network` | Solves pressure, flow rate, hydraulic piston force, and sudden valve-closure pressure spikes in pipe loops | Hydraulic cylinders, manifolds, cooling loops, building water pipes |
| `cfdr::aero` | Generates standard NACA wing profiles and computes lift, drag, and pitching moment across a wing | Drones, RC planes, blades, wing sizing |
| `cfdr::lbm` | Runs 3D fluid flow and heat transfer on a voxel grid with curved-wall accuracy and a GPU compute shader | Internal valves, airflow over enclosures, heatsink cooling |

## Installation

```sh
cargo add cfdr
```

## Building from Source

Requires Rust 1.95 or newer:

```sh
git clone https://github.com/ml-rust/cfdr.git
cd cfdr
cargo nextest run
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
