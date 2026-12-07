// Fused pull-scheme D3Q19 Two-Relaxation-Time (TRT / MRT) Lattice Boltzmann compute shader.
//
// Populations are split across two storage buffer pairs (`a`: directions 0..10,
// `b`: directions 10..19) so each binding stays <= 256 MiB under WebGPU's
// `maxStorageBufferBindingSize` limit for grids up to ~6.7M cells in f32.

struct LbmUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    periodic_mask: u32, // bit 0: X, bit 1: Y, bit 2: Z
    omega_even: f32,    // viscous shear relaxation rate: 1 / (3 * nu + 0.5)
    omega_odd: f32,     // anti-symmetric relaxation rate (magic Lambda = 3/16)
    force_x: f32,
    force_y: f32,
    force_z: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: LbmUniforms;
@group(0) @binding(1) var<storage, read> solid_mask: array<u32>;
@group(0) @binding(2) var<storage, read> f_in_a: array<f32>;  // dirs 0..10  (SoA: dir * n_cells + idx)
@group(0) @binding(3) var<storage, read> f_in_b: array<f32>;  // dirs 10..19 (SoA: (dir - 10) * n_cells + idx)
@group(0) @binding(4) var<storage, read_write> f_out_a: array<f32>;
@group(0) @binding(5) var<storage, read_write> f_out_b: array<f32>;

const CX = array<i32, 19>(
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0
);
const CY = array<i32, 19>(
    0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1
);
const CZ = array<i32, 19>(
    0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1
);
const OPP = array<u32, 19>(
    0u, 2u, 1u, 4u, 3u, 6u, 5u, 8u, 7u, 10u, 9u, 12u, 11u, 14u, 13u, 16u, 15u, 18u, 17u
);
const W = array<f32, 19>(
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
);

fn read_f(dir: u32, idx: u32, n_cells: u32) -> f32 {
    if (dir < 10u) {
        return f_in_a[dir * n_cells + idx];
    }
    return f_in_b[(dir - 10u) * n_cells + idx];
}

fn write_f(dir: u32, idx: u32, n_cells: u32, val: f32) {
    if (dir < 10u) {
        f_out_a[dir * n_cells + idx] = val;
    } else {
        f_out_b[(dir - 10u) * n_cells + idx] = val;
    }
}

fn wrap_coord(coord: i32, size: u32, periodic: bool) -> i32 {
    let s = i32(size);
    if (periodic) {
        return (coord % s + s) % s;
    }
    if (coord < 0 || coord >= s) {
        return -1;
    }
    return coord;
}

@compute @workgroup_size(64, 1, 1)
fn lbm_d3q19_pull_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_cells = params.nx * params.ny * params.nz;
    let idx = gid.x;
    if (idx >= n_cells) {
        return;
    }
    if (solid_mask[idx] != 0u) {
        return;
    }

    let nx = params.nx;
    let ny = params.ny;
    let x = i32(idx % nx);
    let y = i32((idx / nx) % ny);
    let z = i32(idx / (nx * ny));

    let per_x = (params.periodic_mask & 1u) != 0u;
    let per_y = (params.periodic_mask & 2u) != 0u;
    let per_z = (params.periodic_mask & 4u) != 0u;

    var f: array<f32, 19>;
    for (var i: u32 = 0u; i < 19u; i = i + 1u) {
        let sx = wrap_coord(x - CX[i], params.nx, per_x);
        let sy = wrap_coord(y - CY[i], params.ny, per_y);
        let sz = wrap_coord(z - CZ[i], params.nz, per_z);
        if (sx < 0 || sy < 0 || sz < 0) {
            f[i] = read_f(OPP[i], idx, n_cells);
        } else {
            let src_idx = (u32(sz) * ny + u32(sy)) * nx + u32(sx);
            if (solid_mask[src_idx] != 0u) {
                f[i] = read_f(OPP[i], idx, n_cells);
            } else {
                f[i] = read_f(i, src_idx, n_cells);
            }
        }
    }

    var rho: f32 = 0.0;
    var jx: f32 = 0.0;
    var jy: f32 = 0.0;
    var jz: f32 = 0.0;
    for (var i: u32 = 0u; i < 19u; i = i + 1u) {
        let fi = f[i];
        rho = rho + fi;
        jx = jx + f32(CX[i]) * fi;
        jy = jy + f32(CY[i]) * fi;
        jz = jz + f32(CZ[i]) * fi;
    }

    let inv_rho = 1.0 / max(rho, 1e-6);
    let ux = (jx + 0.5 * params.force_x) * inv_rho;
    let uy = (jy + 0.5 * params.force_y) * inv_rho;
    let uz = (jz + 0.5 * params.force_z) * inv_rho;
    let u_sq = ux * ux + uy * uy + uz * uz;

    let wp = params.omega_even;
    let wm = params.omega_odd;
    let fp_coeff = 1.0 - 0.5 * wp;
    let fm_coeff = 1.0 - 0.5 * wm;

    // Rest population (i = 0).
    let feq0 = W[0] * rho * (1.0 - 1.5 * u_sq);
    let s0 = fp_coeff * W[0] * (-3.0 * (ux * params.force_x + uy * params.force_y + uz * params.force_z));
    write_f(0u, idx, n_cells, f[0] - wp * (f[0] - feq0) + s0);

    // Opposite pairs (1,2), (3,4), ..., (17,18).
    for (var pair: u32 = 0u; pair < 9u; pair = pair + 1u) {
        let i = 1u + 2u * pair;
        let opp = i + 1u;

        let cx = f32(CX[i]);
        let cy = f32(CY[i]);
        let cz = f32(CZ[i]);
        let cu = cx * ux + cy * uy + cz * uz;
        let wi = W[i];

        let feq_even = wi * rho * (1.0 + 4.5 * cu * cu - 1.5 * u_sq);
        let feq_odd = wi * rho * (3.0 * cu);

        let f_even = 0.5 * (f[i] + f[opp]);
        let f_odd = 0.5 * (f[i] - f[opp]);

        let cf = cx * params.force_x + cy * params.force_y + cz * params.force_z;
        let uf = ux * params.force_x + uy * params.force_y + uz * params.force_z;
        let s_even = fp_coeff * wi * (9.0 * cu * cf - 3.0 * uf);
        let s_odd = fm_coeff * wi * (3.0 * cf);

        let f_even_post = f_even - wp * (f_even - feq_even) + s_even;
        let f_odd_post = f_odd - wm * (f_odd - feq_odd) + s_odd;

        write_f(i, idx, n_cells, f_even_post + f_odd_post);
        write_f(opp, idx, n_cells, f_even_post - f_odd_post);
    }
}
