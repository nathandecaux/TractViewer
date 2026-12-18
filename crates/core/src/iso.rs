//! Isosurface extraction (naive surface nets) with Taubin smoothing.

use crate::data::{Mesh, Volume};
use crate::math::{self, V3};

/// Surface of `map` at `iso`, in world coordinates, smoothed with `smooth` Taubin iterations.
pub fn isosurface(v: &Volume, map: usize, iso: f32, smooth: usize) -> Mesh {
    let [nx, ny, nz] = v.dims;
    let data = &v.maps[map].data;
    let at = |x: usize, y: usize, z: usize| data[x + nx * (y + ny * z)];
    let mut mesh = Mesh::default();
    if nx < 2 || ny < 2 || nz < 2 {
        return mesh;
    }
    let (cx, cy) = (nx - 1, ny - 1);
    let cell = |x: usize, y: usize, z: usize| x + cx * (y + cy * z);
    let mut vid = vec![u32::MAX; cx * cy * (nz - 1)];
    let corners: [[usize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
    let edges: [(usize, usize); 12] =
        [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];
    let mut pts_vox: Vec<V3> = Vec::new();
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let val: [f32; 8] = corners.map(|c| at(x + c[0], y + c[1], z + c[2]));
                let inside = val.iter().filter(|&&a| a > iso).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                let mut n = 0.0;
                for &(a, b) in &edges {
                    let (va, vb) = (val[a], val[b]);
                    if (va > iso) != (vb > iso) {
                        let t = ((iso - va) / (vb - va)).clamp(0.0, 1.0);
                        for k in 0..3 {
                            acc[k] += corners[a][k] as f32 + t * (corners[b][k] as f32 - corners[a][k] as f32);
                        }
                        n += 1.0;
                    }
                }
                vid[cell(x, y, z)] = pts_vox.len() as u32;
                pts_vox.push([x as f32 + acc[0] / n, y as f32 + acc[1] / n, z as f32 + acc[2] / n]);
            }
        }
    }
    // One quad per grid edge crossing the surface, joining the 4 cells around it.
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v0 = at(x, y, z);
                for axis in 0..3 {
                    let mut p1 = [x, y, z];
                    p1[axis] += 1;
                    if p1[0] >= nx || p1[1] >= ny || p1[2] >= nz {
                        continue;
                    }
                    let v1 = at(p1[0], p1[1], p1[2]);
                    if (v0 > iso) == (v1 > iso) {
                        continue;
                    }
                    let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
                    let base = [x, y, z];
                    if base[b] == 0 || base[c] == 0 || base[b] > [cx, cy, nz - 1][b] || base[c] > [cx, cy, nz - 1][c] {
                        continue;
                    }
                    let mut q = [0u32; 4];
                    let mut ok = true;
                    for (k, (db, dc)) in [(1, 1), (0, 1), (0, 0), (1, 0)].into_iter().enumerate() {
                        let mut p = base;
                        p[b] -= db;
                        p[c] -= dc;
                        if p[0] >= cx || p[1] >= cy || p[2] >= nz - 1 {
                            ok = false;
                            break;
                        }
                        let id = vid[cell(p[0], p[1], p[2])];
                        if id == u32::MAX {
                            ok = false;
                            break;
                        }
                        q[k] = id;
                    }
                    if !ok {
                        continue;
                    }
                    let (t1, t2) = if v0 > iso { ([q[0], q[1], q[2]], [q[0], q[2], q[3]]) } else { ([q[0], q[2], q[1]], [q[0], q[3], q[2]]) };
                    mesh.triangles.push(t1);
                    mesh.triangles.push(t2);
                }
            }
        }
    }
    mesh.points = pts_vox.iter().map(|&p| math::apply_f32(&v.affine, p)).collect();
    if smooth > 0 {
        taubin(&mut mesh, smooth);
    }
    mesh.tri_cell = (0..mesh.triangles.len() as u32).collect();
    mesh
}

/// Taubin smoothing (shrink-free Laplacian): alternating λ / μ steps.
fn taubin(m: &mut Mesh, iterations: usize) {
    let n = m.points.len();
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in &m.triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if !nb[a as usize].contains(&b) {
                nb[a as usize].push(b);
            }
            if !nb[b as usize].contains(&a) {
                nb[b as usize].push(a);
            }
        }
    }
    let (lambda, mu) = (0.5f32, -0.53f32);
    let mut tmp = m.points.clone();
    for it in 0..iterations * 2 {
        let f = if it % 2 == 0 { lambda } else { mu };
        for i in 0..n {
            if nb[i].is_empty() {
                tmp[i] = m.points[i];
                continue;
            }
            let mut c = [0.0f32; 3];
            for &j in &nb[i] {
                c = math::add(c, m.points[j as usize]);
            }
            c = math::scale(c, 1.0 / nb[i].len() as f32);
            tmp[i] = math::add(m.points[i], math::scale(math::sub(c, m.points[i]), f));
        }
        std::mem::swap(&mut m.points, &mut tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Array;
    #[test]
    fn sphere_surface() {
        let n = 24;
        let mut d = vec![0.0f32; n * n * n];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let r = ((x as f32 - 11.5).powi(2) + (y as f32 - 11.5).powi(2) + (z as f32 - 11.5).powi(2)).sqrt();
                    d[x + n * (y + n * z)] = 8.0 - r;
                }
            }
        }
        let v = Volume {
            dims: [n, n, n],
            affine: crate::math::identity(),
            maps: vec![Array::new("d", 1, d)],
            rgba: None,
            model: None,
            integral: false,
        };
        let m = isosurface(&v, 0, 0.0, 0);
        assert!(m.triangles.len() > 500);
        // every vertex lies close to the radius-8 sphere
        for p in &m.points {
            let r = ((p[0] - 11.5).powi(2) + (p[1] - 11.5).powi(2) + (p[2] - 11.5).powi(2)).sqrt();
            assert!((r - 8.0).abs() < 0.6, "r = {r}");
        }
        // closed surface: every edge shared by exactly two triangles
        let mut edges = std::collections::HashMap::new();
        for t in &m.triangles {
            for k in 0..3 {
                let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *edges.entry((a, b)).or_insert(0) += 1;
            }
        }
        assert!(edges.values().all(|&c| c == 2));
    }
}
