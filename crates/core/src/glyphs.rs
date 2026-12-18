//! Diffusion glyphs: tensor ellipsoids and spherical-harmonic surfaces, built on the
//! visible part of a slice (world-aligned grid, nearest voxel).

use crate::data::{Model, Volume};
use crate::math::{self, V3};
use crate::scene::{GlyphStyle, Vertices};
use std::collections::HashMap;
use std::f64::consts::PI;

pub struct Sphere {
    pub verts: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
}

pub fn icosphere(level: u32) -> Sphere {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let mut verts: Vec<V3> = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ]
    .iter()
    .map(|&v| math::normalize(v))
    .collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
        [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
        [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..level {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut get = |a: u32, b: u32, verts: &mut Vec<V3>| -> u32 {
            let k = (a.min(b), a.max(b));
            *mid.entry(k).or_insert_with(|| {
                verts.push(math::normalize(math::scale(math::add(verts[a as usize], verts[b as usize]), 0.5)));
                (verts.len() - 1) as u32
            })
        };
        let mut nt = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = get(a, b, &mut verts);
            let bc = get(b, c, &mut verts);
            let ca = get(c, a, &mut verts);
            nt.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        tris = nt;
    }
    Sphere { verts, tris }
}

/// Real SH basis, MRtrix3 convention (even orders, index l(l+1)/2 + m, Condon-Shortley phase
/// in the Legendre functions). Returns values for all coefficients at direction d.
pub fn sh_basis(lmax: usize, d: V3) -> Vec<f64> {
    let (x, y, z) = (d[0] as f64, d[1] as f64, d[2] as f64);
    let ct = z.clamp(-1.0, 1.0);
    let phi = y.atan2(x);
    let n = (lmax + 1) * (lmax + 2) / 2;
    let mut out = vec![0.0; n];
    // P[l][m] unnormalised associated Legendre with CS phase
    let st = (1.0 - ct * ct).max(0.0).sqrt();
    let mut p = vec![vec![0.0f64; lmax + 1]; lmax + 1];
    for m in 0..=lmax {
        // P_m^m
        let mut pmm = 1.0;
        for i in 1..=m {
            pmm *= -((2 * i - 1) as f64) * st;
        }
        p[m][m] = pmm;
        if m < lmax {
            p[m + 1][m] = ct * (2 * m + 1) as f64 * pmm;
        }
        for l in m + 2..=lmax {
            p[l][m] = ((2 * l - 1) as f64 * ct * p[l - 1][m] - (l + m - 1) as f64 * p[l - 2][m]) / (l - m) as f64;
        }
    }
    let fact = |k: usize| -> f64 { (1..=k).map(|v| v as f64).product() };
    for l in (0..=lmax).step_by(2) {
        let c = l * (l + 1) / 2;
        for m in 0..=l {
            let norm = ((2 * l + 1) as f64 / (4.0 * PI) * fact(l - m) / fact(l + m)).sqrt();
            let v = norm * p[l][m];
            if m == 0 {
                out[c] = v;
            } else {
                let s2 = 2f64.sqrt();
                out[c + m] = s2 * v * (m as f64 * phi).cos();
                out[c - m] = s2 * v * (m as f64 * phi).sin();
            }
        }
    }
    out
}

pub fn lmax_for(ncoef: usize) -> usize {
    let mut l = 0;
    while (l + 1) * (l + 2) / 2 < ncoef {
        l += 2;
    }
    l
}

/// Principal eigenvector and eigenvalue of a symmetric PSD tensor (power iteration).
fn principal(t: &[f32; 6]) -> (V3, f32) {
    let d = [[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]];
    let mv = |v: V3| -> V3 {
        [
            d[0][0] * v[0] + d[0][1] * v[1] + d[0][2] * v[2],
            d[1][0] * v[0] + d[1][1] * v[1] + d[1][2] * v[2],
            d[2][0] * v[0] + d[2][1] * v[1] + d[2][2] * v[2],
        ]
    };
    // start from the column with the largest diagonal
    let k = if t[0] >= t[1] && t[0] >= t[2] { 0 } else if t[1] >= t[2] { 1 } else { 2 };
    let mut v = math::normalize(d[k]);
    if math::norm(v) == 0.0 {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    for _ in 0..12 {
        let w = mv(v);
        let n = math::norm(w);
        if n == 0.0 {
            break;
        }
        v = math::scale(w, 1.0 / n);
    }
    (v, math::dot(v, mv(v)))
}

fn inv3(t: &[f32; 6]) -> Option<[[f32; 3]; 3]> {
    let d = [[t[0] as f64, t[3] as f64, t[4] as f64], [t[3] as f64, t[1] as f64, t[5] as f64], [t[4] as f64, t[5] as f64, t[2] as f64]];
    let det = d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0])
        + d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
    if det.abs() < 1e-30 {
        return None;
    }
    let mut r = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            r[i][j] = ((d[a][c] * d[b][e] - d[a][e] * d[b][c]) / det) as f32;
        }
    }
    Some(r)
}

/// Where to put glyphs: slice axis, slice position and in-plane window (world mm).
pub struct GlyphRequest {
    /// *Project on tract*: only these voxels (and, for an MCM, their best-aligned compartment).
    pub only: Option<std::sync::Arc<Projection>>,
    /// With `only`: all the projected voxels (3D view) instead of one slice.
    pub all: bool,
    pub axis: usize,
    pub pos: f32,
    /// (min, max) along the two in-plane axes (ascending axis order).
    pub window: [(f32, f32); 2],
    pub mm_per_px: f32,
    pub max_glyphs: usize,
}

/// Voxels crossed by streamlines (*Project on tract*): voxel index → best compartment of an
/// MCM (largest anisotropy-weighted |principal direction · tangent|, voted every half voxel
/// along the streamlines), u8::MAX for other models.
#[derive(Default)]
pub struct Projection {
    pub voxels: HashMap<usize, u8>,
}

pub fn project(vol: &Volume, t: &crate::data::Tractogram, keep: impl Fn(usize) -> bool) -> Projection {
    let inv = math::invert(&vol.affine);
    let sp = vol.spacing();
    let step = (sp[0].min(sp[1]).min(sp[2]) / 2.0).max(1e-3);
    let mcm = match &vol.model {
        Some(Model::Mcm { tensors, weights }) => Some((tensors, weights)),
        _ => None,
    };
    let mut votes: HashMap<usize, Vec<f32>> = HashMap::new();
    for s in 0..t.n_streamlines() {
        if !keep(s) {
            continue;
        }
        let (a, b) = (t.offsets[s], t.offsets[s + 1]);
        for k in a..b.saturating_sub(1) {
            let (p, q) = (t.points[k], t.points[k + 1]);
            let d = math::sub(q, p);
            let len = math::dot(d, d).sqrt();
            if len <= 0.0 {
                continue;
            }
            let tan = math::scale(d, 1.0 / len);
            let n = (len / step).ceil().max(1.0) as usize;
            for i in 0..n {
                let x = math::add(p, math::scale(d, (i as f32 + 0.5) / n as f32));
                let Some(idx) = vol.index(math::apply_f32(&inv, x)) else { continue };
                match mcm {
                    None => {
                        votes.entry(idx).or_default();
                    }
                    Some((ts, ws)) => {
                        let v = votes.entry(idx).or_insert_with(|| vec![0.0; ts.len()]);
                        for c in 0..ts.len() {
                            let tc = ts[c][idx];
                            if ws[c][idx] <= 0.0 || !tc.iter().all(|x| x.is_finite()) {
                                continue;
                            }
                            let (e1, l1) = principal(&tc);
                            if l1 > 0.0 {
                                v[c] += math::dot(e1, tan).abs() * crate::io::diffusion::fa(&tc);
                            }
                        }
                    }
                }
            }
        }
    }
    let voxels = votes
        .into_iter()
        .map(|(idx, v)| {
            let best = v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(c, _)| c as u8).unwrap_or(u8::MAX);
            (idx, best)
        })
        .collect();
    Projection { voxels }
}

pub struct SphereCache {
    spheres: HashMap<u32, Sphere>,
    sh: HashMap<(u32, usize), Vec<Vec<f64>>>,
}

impl SphereCache {
    pub fn new() -> Self {
        SphereCache { spheres: HashMap::new(), sh: HashMap::new() }
    }
    fn sphere(&mut self, level: u32) -> &Sphere {
        self.spheres.entry(level).or_insert_with(|| icosphere(level))
    }
    fn sh_mat(&mut self, level: u32, lmax: usize) -> &Vec<Vec<f64>> {
        if !self.sh.contains_key(&(level, lmax)) {
            let dirs = self.sphere(level).verts.clone();
            let m = dirs.iter().map(|&d| sh_basis(lmax, d)).collect();
            self.sh.insert((level, lmax), m);
        }
        &self.sh[&(level, lmax)]
    }
}

pub fn build(vol: &Volume, _map: usize, gs: &GlyphStyle, req: &GlyphRequest, cache: &mut SphereCache) -> Option<Vertices> {
    let model = vol.model.as_ref()?;
    let sp = vol.spacing();
    if req.all {
        let proj = req.only.as_ref()?;
        let step = (sp[0] + sp[1] + sp[2]) / 3.0;
        let mut voxels: Vec<(&usize, &u8)> = proj.voxels.iter().collect();
        voxels.sort();
        let [nx, ny, _] = vol.dims;
        let cells: Vec<(V3, usize)> = voxels
            .into_iter()
            .map(|(&idx, _)| {
                let ijk = [(idx % nx) as f64, ((idx / nx) % ny) as f64, (idx / (nx * ny)) as f64];
                (math::apply(&vol.affine, ijk).map(|x| x as f32), idx)
            })
            .collect();
        return emit_glyphs(vol, model, gs, req, cache, step, cells);
    }
    let (u, v) = match req.axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let step0 = ((sp[u] + sp[v]) / 2.0).max(1e-3);
    let (lo, hi) = vol.bounds();
    let w0 = (req.window[0].0.max(lo[u] - step0), req.window[0].1.min(hi[u] + step0));
    let w1 = (req.window[1].0.max(lo[v] - step0), req.window[1].1.min(hi[v] + step0));
    if w0.0 >= w0.1 || w1.0 >= w1.1 {
        return None;
    }
    // keep the glyph count bounded by coarsening the grid (not with a projection: few voxels)
    let mut step = step0;
    while req.only.is_none() && ((w0.1 - w0.0) / step) * ((w1.1 - w1.0) / step) > req.max_glyphs as f32 {
        step *= 2.0;
    }
    let inv = math::invert(&vol.affine);
    let mut cells = Vec::new();
    let mut a = (w0.0 / step).ceil() * step;
    while a <= w0.1 {
        let mut b = (w1.0 / step).ceil() * step;
        while b <= w1.1 {
            let mut c = [0.0f32; 3];
            c[req.axis] = req.pos;
            c[u] = a;
            c[v] = b;
            b += step;
            let Some(idx) = vol.index(math::apply_f32(&inv, c)) else { continue };
            if req.only.as_ref().is_some_and(|p| !p.voxels.contains_key(&idx)) {
                continue;
            }
            cells.push((c, idx));
        }
        a += step;
    }
    emit_glyphs(vol, model, gs, req, cache, step, cells)
}

/// Glyphs at the given (world centre, voxel index) cells.
fn emit_glyphs(vol: &Volume, model: &Model, gs: &GlyphStyle, req: &GlyphRequest, cache: &mut SphereCache, step: f32, cells: Vec<(V3, usize)>) -> Option<Vertices> {
    if cells.is_empty() {
        return None;
    }
    let size_px = step / req.mm_per_px.max(1e-6) * gs.scale;
    let level = gs.resolution.unwrap_or(if size_px < 10.0 { 0 } else if size_px < 25.0 { 1 } else if size_px < 60.0 { 2 } else { 3 }).min(4);
    let radius = 0.5 * step * gs.scale;

    let mut verts: Vec<u8> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let sphere_verts = cache.sphere(level).verts.clone();
    let sphere_tris = cache.sphere(level).tris.clone();
    let sh_max = if let Model::Sh { .. } = model { vol.maps.get(0).map(|m| m.range().1).unwrap_or(1.0).max(1e-12) } else { 1.0 };
    let sh_mat = if let Model::Sh { ncoef, .. } = model { Some(cache.sh_mat(level, lmax_for(*ncoef)).clone()) } else { None };

    let mut emit = |center: V3, shape: &dyn Fn(V3, usize) -> (V3, V3), color: [u8; 4], verts: &mut Vec<u8>, indices: &mut Vec<u32>| {
        let base = (verts.len() / 28) as u32;
        for (k, &d) in sphere_verts.iter().enumerate() {
            let (off, n) = shape(d, k);
            let p = math::add(center, off);
            for x in p.iter().chain(n.iter()) {
                verts.extend_from_slice(&x.to_le_bytes());
            }
            verts.extend_from_slice(&color);
        }
        for t in &sphere_tris {
            indices.extend(t.iter().map(|i| i + base));
        }
    };
    let dir_color = |d: V3| -> [u8; 4] {
        let d = math::normalize(d);
        [(d[0].abs() * 255.0) as u8, (d[1].abs() * 255.0) as u8, (d[2].abs() * 255.0) as u8, 255]
    };

    for (c, idx) in cells {
        {
            match model {
                Model::Tensor(ts) => {
                    let t = ts[idx];
                    let fa = crate::io::diffusion::fa(&t);
                    if fa < gs.min_value || !t.iter().all(|x| x.is_finite()) {
                        continue;
                    }
                    tensor_glyph(&t, if gs.size_by_value { radius * fa } else { radius }, c, &mut emit, &dir_color, &mut verts, &mut indices);
                }
                Model::Mcm { tensors, weights } => {
                    let best = req.only.as_ref().and_then(|p| p.voxels.get(&idx).copied());
                    for (ci, (t, w)) in tensors.iter().zip(weights).enumerate() {
                        if best.is_some_and(|b| b != u8::MAX && b as usize != ci) {
                            continue;
                        }
                        let wv = w[idx];
                        if wv < gs.min_value {
                            continue;
                        }
                        let t = t[idx];
                        if !t.iter().all(|x| x.is_finite()) {
                            continue;
                        }
                        tensor_glyph(&t, if gs.size_by_value { radius * wv } else { radius }, c, &mut emit, &dir_color, &mut verts, &mut indices);
                    }
                }
                Model::Sh { ncoef, coefs } => {
                    let cf = &coefs[idx * ncoef..(idx + 1) * ncoef];
                    let val = cf[0] / sh_max;
                    if val < gs.min_value {
                        continue;
                    }
                    let mat = sh_mat.as_ref().unwrap();
                    let r: Vec<f32> = mat.iter().map(|row| row.iter().zip(cf).map(|(b, c)| b * *c as f64).sum::<f64>().max(0.0) as f32).collect();
                    let rmax = r.iter().cloned().fold(0.0f32, f32::max);
                    if rmax <= 0.0 {
                        continue;
                    }
                    let s = if gs.size_by_value { radius * val.min(1.0) } else { radius } / rmax;
                    let pts: Vec<V3> = sphere_verts.iter().zip(&r).map(|(d, &rr)| math::scale(*d, rr * s)).collect();
                    // normals from the faces of this glyph
                    let mut nrm = vec![[0.0f32; 3]; pts.len()];
                    for t in &sphere_tris {
                        let (p0, p1, p2) = (pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]);
                        let fnrm = math::cross(math::sub(p1, p0), math::sub(p2, p0));
                        for &k in t {
                            nrm[k as usize] = math::add(nrm[k as usize], fnrm);
                        }
                    }
                    let base = (verts.len() / 28) as u32;
                    for (k, p) in pts.iter().enumerate() {
                        let q = math::add(c, *p);
                        let n = math::normalize(nrm[k]);
                        for x in q.iter().chain(n.iter()) {
                            verts.extend_from_slice(&x.to_le_bytes());
                        }
                        verts.extend_from_slice(&dir_color(sphere_verts[k]));
                    }
                    for t in &sphere_tris {
                        indices.extend(t.iter().map(|i| i + base));
                    }
                }
            }
        }
    }
    if indices.is_empty() {
        return None;
    }
    Some(Vertices::Mesh { verts, indices })
}

type Emit<'a> = dyn FnMut(V3, &dyn Fn(V3, usize) -> (V3, V3), [u8; 4], &mut Vec<u8>, &mut Vec<u32>) + 'a;

fn tensor_glyph(t: &[f32; 6], radius: f32, c: V3, emit: &mut Emit, dir_color: &dyn Fn(V3) -> [u8; 4], verts: &mut Vec<u8>, indices: &mut Vec<u32>) {
    let (e1, l1) = principal(t);
    if l1 <= 0.0 {
        return;
    }
    let s = radius / l1;
    let inv = inv3(t);
    let shape = move |d: V3, _k: usize| -> (V3, V3) {
        let p = [
            (t[0] * d[0] + t[3] * d[1] + t[4] * d[2]) * s,
            (t[3] * d[0] + t[1] * d[1] + t[5] * d[2]) * s,
            (t[4] * d[0] + t[5] * d[1] + t[2] * d[2]) * s,
        ];
        let n = match inv {
            Some(m) => math::normalize([
                m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2],
                m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2],
                m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2],
            ]),
            None => d,
        };
        (p, n)
    };
    emit(c, &shape, dir_color(e1), verts, indices);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sh_l0_constant() {
        let b = sh_basis(4, [0.3, 0.4, 0.866]);
        assert!((b[0] - 0.28209479).abs() < 1e-6);
        assert_eq!(b.len(), 15);
    }
    #[test]
    fn sh_matches_dipy_tournier() {
        // reference: dipy real_sh_tournier(4, legacy=False) (= MRtrix3 basis)
        let n = (0.3f32 * 0.3 + 0.4 * 0.4 + 0.866 * 0.866).sqrt();
        let b = sh_basis(4, [0.3 / n, 0.4 / n, 0.866 / n]);
        let r = [0.282095, 0.131112, -0.378475, 0.394229, -0.283857, -0.038241, -0.02103, -0.067455, 0.482562, -0.52146,
                 0.019809, -0.391095, -0.140747, 0.179369, -0.032984];
        for (k, (a, e)) in b.iter().zip(r).enumerate() {
            assert!((a - e).abs() < 2e-5, "coef {k}: {a} vs {e}");
        }
    }
    #[test]
    fn principal_axis() {
        let (e, l) = principal(&[1.0, 3.0, 2.0, 0.0, 0.0, 0.0]);
        assert!((l - 3.0).abs() < 1e-4);
        assert!(e[1].abs() > 0.999);
    }
    #[test]
    fn inverse3() {
        let t = [2.0, 3.0, 4.0, 0.5, 0.1, 0.2];
        let m = inv3(&t).unwrap();
        let d = [[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]];
        for i in 0..3 {
            for j in 0..3 {
                let v: f32 = (0..3).map(|k| d[i][k] * m[k][j]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-5);
            }
        }
    }
}
