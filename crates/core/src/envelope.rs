//! Envelopes (`style="envelope"`): the surface around a tractogram (voxelized streamlines,
//! dilated, then an isosurface), one per label of an array; the convex hull of a mesh.

use crate::data::{Array, Data, Mesh, Tractogram, Volume};
use crate::math::V3;

/// Surface around the streamlines: their segments are rasterized on a grid of `voxel` mm,
/// dilated twice (6-neighbourhood) to close the gaps, then contoured and smoothed `smooth` times.
/// With `array` (point or streamline array with few values), one surface per value, carrying
/// that value as a point array.
pub fn tractogram(t: &Tractogram, array: Option<&str>, voxel: f32, smooth: usize) -> Result<Mesh, String> {
    if t.points.len() < 4 {
        return Err("envelope: not enough points".into());
    }
    // value per point (streamline arrays spread over their points)
    let values: Option<(String, Vec<f32>)> = array.and_then(|name| {
        if let Some(a) = t.point_arrays.iter().find(|a| a.name == name) {
            return Some((name.to_string(), (0..t.points.len()).map(|i| a.scalar(i)).collect()));
        }
        let a = t.streamline_arrays.iter().find(|a| a.name == name)?;
        let mut v = vec![0.0; t.points.len()];
        for s in 0..t.n_streamlines() {
            v[t.offsets[s]..t.offsets[s + 1]].fill(a.scalar(s));
        }
        Some((name.to_string(), v))
    });
    let Some((name, values)) = values else {
        return voxel_surface(t, |_| true, voxel, smooth).ok_or_else(|| "envelope: empty surface".to_string());
    };
    let mut labels: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    labels.sort_by(f32::total_cmp);
    labels.dedup();
    if labels.len() > 64 {
        return Err(format!("envelope: {} has more than 64 values (one surface per value)", name));
    }
    let mut out = Mesh::default();
    let mut lab = Vec::new();
    for l in labels {
        let Some(m) = voxel_surface(t, |i| values[i] == l, voxel, smooth) else { continue };
        let base = out.points.len() as u32;
        lab.extend(std::iter::repeat_n(l, m.points.len()));
        out.points.extend(m.points);
        out.triangles.extend(m.triangles.iter().map(|tr| tr.map(|i| i + base)));
    }
    if out.points.is_empty() {
        return Err("envelope: empty surface".into());
    }
    out.tri_cell = (0..out.triangles.len() as u32).collect();
    out.point_arrays.push(Array::new(name, 1, lab));
    Ok(out)
}

/// Isosurface of the dilated occupancy grid of the segments whose both points pass `keep`.
fn voxel_surface(t: &Tractogram, keep: impl Fn(usize) -> bool, voxel: f32, smooth: usize) -> Option<Mesh> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for (i, p) in t.points.iter().enumerate().filter(|(i, _)| keep(*i)) {
        let _ = i;
        any = true;
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if !any {
        return None;
    }
    let span = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f32, f32::max);
    // at most ~400 voxels along the longest side
    let vs = voxel.max(span / 400.0).max(1e-3);
    let pad = 4.0;
    let origin = [lo[0] - pad * vs, lo[1] - pad * vs, lo[2] - pad * vs];
    let dims = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / vs).ceil() as usize + 2 * pad as usize + 1);
    let [nx, ny, nz] = dims;
    let mut grid = vec![0u8; nx * ny * nz];
    let idx = |p: V3| -> usize {
        let c = [0, 1, 2].map(|k| (((p[k] - origin[k]) / vs).round() as isize).clamp(0, dims[k] as isize - 1) as usize);
        c[0] + nx * (c[1] + ny * c[2])
    };
    for s in 0..t.n_streamlines() {
        let (a, b) = (t.offsets[s], t.offsets[s + 1]);
        for i in a..b {
            if !keep(i) {
                continue;
            }
            grid[idx(t.points[i])] = 1;
            if i + 1 < b && keep(i + 1) {
                // rasterize the segment at half-voxel steps
                let (p, q) = (t.points[i], t.points[i + 1]);
                let len = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2)).sqrt();
                let n = (2.0 * len / vs).ceil() as usize;
                for k in 1..n {
                    let f = k as f32 / n as f32;
                    grid[idx([p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f])] = 1;
                }
            }
        }
    }
    for _ in 0..2 {
        let src = grid.clone();
        for z in 1..nz - 1 {
            for y in 1..ny - 1 {
                for x in 1..nx - 1 {
                    let i = x + nx * (y + ny * z);
                    if src[i] == 0 && (src[i - 1] | src[i + 1] | src[i - nx] | src[i + nx] | src[i - nx * ny] | src[i + nx * ny]) != 0 {
                        grid[i] = 1;
                    }
                }
            }
        }
    }
    let mut affine = [[0.0f64; 4]; 4];
    for k in 0..3 {
        affine[k][k] = vs as f64;
        affine[k][3] = origin[k] as f64;
    }
    affine[3][3] = 1.0;
    let v = Volume {
        dims,
        affine,
        maps: vec![Array::new("mask", 1, grid.into_iter().map(f32::from).collect())],
        rgba: None,
        model: None,
        integral: true,
    };
    let m = crate::iso::isosurface(&v, 0, 0.5, smooth);
    (!m.triangles.is_empty()).then_some(m)
}

/// Convex hull of the points (incremental), as a closed mesh with outward faces.
pub fn convex_hull(points: &[V3]) -> Result<Mesh, String> {
    // unique points, in a fixed pseudo-random order (fast incremental construction)
    let mut pts: Vec<[f64; 3]> = points.iter().map(|p| p.map(|x| x as f64)).collect();
    pts.sort_by(|a, b| a.iter().zip(b).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
    pts.dedup();
    if pts.len() < 4 {
        return Err("envelope: fewer than 4 distinct points".into());
    }
    let mut state = 0x9E3779B97F4A7C15u64;
    for i in (1..pts.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        pts.swap(i, (state % (i as u64 + 1)) as usize);
    }
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let scale = pts.iter().flat_map(|p| p.iter()).fold(0.0f64, |m, x| m.max(x.abs())).max(1.0);
    let eps = 1e-9 * scale * scale * scale;
    // initial tetrahedron
    let a = 0;
    let b = (1..pts.len()).find(|&i| dot(sub(pts[i], pts[a]), sub(pts[i], pts[a])) > 1e-12 * scale * scale).ok_or("envelope: degenerate points")?;
    let c = (1..pts.len())
        .find(|&i| { let n = cross(sub(pts[b], pts[a]), sub(pts[i], pts[a])); dot(n, n).sqrt() > 1e-9 * scale * scale })
        .ok_or("envelope: collinear points")?;
    let n0 = cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]));
    let d = (1..pts.len()).find(|&i| dot(n0, sub(pts[i], pts[a])).abs() > eps).ok_or("envelope: flat points (no volume)")?;
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let (b, c) = if dot(n0, sub(pts[d], pts[a])) > 0.0 { (c, b) } else { (b, c) };
    // outward orientation: the fourth point is behind every face
    faces.push([a, b, c]);
    faces.push([a, d, b]);
    faces.push([b, d, c]);
    faces.push([c, d, a]);
    let normal = |f: &[usize; 3]| cross(sub(pts[f[1]], pts[f[0]]), sub(pts[f[2]], pts[f[0]]));
    for (i, p) in pts.iter().enumerate() {
        if [a, b, c, d].contains(&i) {
            continue;
        }
        let visible: Vec<bool> = faces.iter().map(|f| dot(normal(f), sub(*p, pts[f[0]])) > eps).collect();
        if !visible.iter().any(|&v| v) {
            continue;
        }
        let mut edges = std::collections::HashSet::new();
        for (f, _) in faces.iter().zip(&visible).filter(|(_, v)| **v) {
            for k in 0..3 {
                edges.insert((f[k], f[(k + 1) % 3]));
            }
        }
        let horizon: Vec<(usize, usize)> = edges.iter().filter(|(x, y)| !edges.contains(&(*y, *x))).copied().collect();
        let mut k = 0;
        faces.retain(|_| {
            k += 1;
            !visible[k - 1]
        });
        for (x, y) in horizon {
            faces.push([x, y, i]);
        }
    }
    // compact the points
    let mut map = vec![u32::MAX; pts.len()];
    let mut m = Mesh::default();
    for f in &faces {
        let mut t = [0u32; 3];
        for (k, &v) in f.iter().enumerate() {
            if map[v] == u32::MAX {
                map[v] = m.points.len() as u32;
                m.points.push(pts[v].map(|x| x as f32));
            }
            t[k] = map[v];
        }
        m.triangles.push(t);
    }
    m.tri_cell = (0..m.triangles.len() as u32).collect();
    Ok(m)
}

/// The envelope of a dataset (`style=envelope`): tractograms → voxel envelope, meshes → convex
/// hull. Volumes are left as they are.
pub fn envelope(d: &Data, array: Option<&str>, voxel: f32, smooth: usize) -> Result<Option<Data>, String> {
    Ok(match d {
        Data::Tracts(t) => Some(Data::Mesh(tractogram(t, array, voxel, smooth)?)),
        Data::Mesh(m) => Some(Data::Mesh(convex_hull(&m.points)?)),
        Data::Volume(_) => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hull_of_cube_corners() {
        let mut pts = Vec::new();
        for x in [0.0, 1.0] {
            for y in [0.0, 1.0] {
                for z in [0.0, 1.0] {
                    pts.push([x, y, z]);
                }
            }
        }
        pts.push([0.5, 0.5, 0.5]); // inside
        let m = convex_hull(&pts).unwrap();
        assert_eq!(m.points.len(), 8);
        assert_eq!(m.triangles.len(), 12);
        // closed, outward: positive volume
        let vol: f32 = m.triangles.iter().map(|t| {
            let (a, b, c) = (m.points[t[0] as usize], m.points[t[1] as usize], m.points[t[2] as usize]);
            crate::math::dot(a, crate::math::cross(b, c)) / 6.0
        }).sum();
        assert!((vol - 1.0).abs() < 1e-4, "volume {vol}");
    }

    #[test]
    fn tract_envelope_per_label() {
        let mut t = Tractogram::new();
        for i in 0..10 {
            let y = i as f32;
            t.push(&[[0.0, y, 0.0], [20.0, y, 0.0]]);
            t.push(&[[0.0, y + 40.0, 0.0], [20.0, y + 40.0, 0.0]]);
        }
        t.streamline_arrays.push(Array::new("bundle", 1, (0..20).map(|i| (i % 2) as f32).collect()));
        let m = tractogram(&t, Some("bundle"), 1.0, 5).unwrap();
        let labels = &m.point_arrays[0];
        assert!(labels.data.contains(&0.0) && labels.data.contains(&1.0));
        let whole = tractogram(&t, None, 1.0, 5).unwrap();
        assert!(!whole.triangles.is_empty());
    }
}
