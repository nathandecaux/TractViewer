//! Synthetic demo scene (Android has no data at hand; `tractviewer --demo` on the desktop):
//! a brain-like volume, commissural and association bundles, and two deep nuclei.

use crate::data::{Array, Data, Mesh, Tractogram, Volume};
use crate::math::{self, V3};

/// Small deterministic random generator (xorshift).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self) -> f32 {
        2.0 * self.next() - 1.0
    }
}

/// (name, data) of the demo layers, volume first.
pub fn scene() -> Vec<(String, Data)> {
    vec![
        ("demo brain".into(), Data::Volume(volume())),
        ("demo bundles".into(), Data::Tracts(bundles())),
        ("demo nuclei".into(), Data::Mesh(nuclei())),
    ]
}

/// Ellipsoidal "brain": bright core (white matter), gray rim, dark ventricles.
fn volume() -> Volume {
    let dims = [64usize, 76, 60];
    let sp = 2.5f32;
    let origin = [-(dims[0] as f32 - 1.0) * sp / 2.0, -(dims[1] as f32 - 1.0) * sp / 2.0, -(dims[2] as f32 - 1.0) * sp / 2.0];
    let mut affine = math::identity();
    for k in 0..3 {
        affine[k][k] = sp as f64;
        affine[k][3] = origin[k] as f64;
    }
    let n = dims[0] * dims[1] * dims[2];
    let (mut t1, mut dist) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let p = [origin[0] + i as f32 * sp, origin[1] + j as f32 * sp, origin[2] + k as f32 * sp];
                let r = ((p[0] / 68.0).powi(2) + (p[1] / 86.0).powi(2) + (p[2] / 64.0).powi(2)).sqrt();
                // gyri: modulation near the surface
                let gyri = 0.035 * ((p[0] * 0.35).sin() * (p[1] * 0.3).cos() + (p[2] * 0.33).sin() * (p[1] * 0.27).sin());
                let smooth = |e0: f32, e1: f32, x: f32| {
                    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                // background 0, cortex 0.45, white matter 0.9
                let rr = r + gyri;
                let mut v = 0.45 * (1.0 - smooth(0.97, 1.0, rr)) + 0.45 * (1.0 - smooth(0.8, 0.86, rr + 1.5 * gyri));
                // lateral ventricles
                for sx in [-1.0f32, 1.0] {
                    let q = [(p[0] - sx * 9.0) / 6.0, (p[1] + 4.0) / 26.0, (p[2] - 4.0) / 9.0];
                    if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] < 1.0 {
                        v = 0.08;
                    }
                }
                t1.push(v);
                dist.push((1.0 - r).max(0.0) * 70.0);
            }
        }
    }
    Volume {
        dims,
        affine,
        maps: vec![Array::new("intensity", 1, t1), Array::new("depth (mm)", 1, dist)],
        rgba: None,
        model: None,
        integral: false,
    }
}

/// Corpus callosum (left-right arches) and cingulum / fronto-occipital bundles
/// (antero-posterior), with an "fa"-like point array and a "bundle" streamline label.
fn bundles() -> Tractogram {
    let mut t = Tractogram::new();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut fa, mut bundle) = (Vec::new(), Vec::new());
    let npts = 48;
    let push = |t: &mut Tractogram, pts: Vec<V3>, label: f32, fa: &mut Vec<f32>, bundle: &mut Vec<f32>| {
        let n = pts.len() as f32;
        for (k, _) in pts.iter().enumerate() {
            let s = k as f32 / (n - 1.0);
            fa.push(0.35 + 0.45 * (std::f32::consts::PI * s).sin());
        }
        bundle.push(label);
        t.push(&pts);
    };
    // corpus callosum: crosses the midline above the ventricles, then rises into each
    // hemisphere (U shape in coronal views)
    for _ in 0..2500 {
        let y = rng.sym() * 34.0;
        let (rx, rise) = (50.0 + rng.sym() * 6.0, 30.0 + rng.sym() * 8.0);
        let z0 = 16.0 + rng.sym() * 2.5 + 0.004 * y * y;
        let (dy, dz) = (rng.sym() * 2.0, rng.sym() * 2.0);
        let pts = (0..npts)
            .map(|k| {
                let s = 2.0 * k as f32 / (npts - 1) as f32 - 1.0;
                let x = rx * s;
                [x, y * (1.0 + 0.4 * s * s) + dy, z0 + rise * s.powi(4) + dz]
            })
            .collect();
        push(&mut t, pts, 1.0, &mut fa, &mut bundle);
    }
    // antero-posterior bundles on each side
    for side in [-1.0f32, 1.0] {
        for _ in 0..1200 {
            let (x0, z0) = (side * (26.0 + rng.sym() * 6.0), 2.0 + rng.sym() * 8.0);
            let (len, bend) = (62.0 + rng.sym() * 8.0, 10.0 + rng.sym() * 4.0);
            let pts = (0..npts)
                .map(|k| {
                    let s = 2.0 * k as f32 / (npts - 1) as f32 - 1.0;
                    [x0 + side * 4.0 * s * s, len * s, z0 + bend * (1.0 - s * s) - 6.0 * s]
                })
                .collect();
            push(&mut t, pts, if side < 0.0 { 2.0 } else { 3.0 }, &mut fa, &mut bundle);
        }
    }
    t.point_arrays.push(Array::new("fa", 1, fa));
    t.streamline_arrays.push(Array::new("bundle", 1, bundle));
    t
}

/// Two ellipsoids (thalamus-like), with a point array "z".
fn nuclei() -> Mesh {
    let mut m = Mesh::default();
    let (nu, nv) = (32usize, 16usize);
    for side in [-1.0f32, 1.0] {
        let base = m.points.len() as u32;
        let c = [side * 11.0, -10.0, 2.0];
        for j in 0..=nv {
            let v = std::f32::consts::PI * j as f32 / nv as f32;
            for i in 0..nu {
                let u = 2.0 * std::f32::consts::PI * i as f32 / nu as f32;
                m.points.push([c[0] + 8.0 * v.sin() * u.cos(), c[1] + 14.0 * v.sin() * u.sin(), c[2] + 9.0 * v.cos()]);
            }
        }
        for j in 0..nv {
            for i in 0..nu {
                let a = base + (j * nu + i) as u32;
                let b = base + (j * nu + (i + 1) % nu) as u32;
                let (c2, d) = (a + nu as u32, b + nu as u32);
                m.triangles.push([a, c2, b]);
                m.triangles.push([b, c2, d]);
            }
        }
    }
    m.tri_cell = (0..m.triangles.len() as u32).collect();
    let z = m.points.iter().map(|p| p[2]).collect();
    m.point_arrays.push(Array::new("z", 1, z));
    m
}

#[cfg(test)]
mod tests {
    #[test]
    fn demo_scene_is_consistent() {
        for (_, d) in super::scene() {
            match d {
                crate::data::Data::Tracts(t) => {
                    assert_eq!(t.point_arrays[0].len(), t.points.len());
                    assert_eq!(t.streamline_arrays[0].len(), t.n_streamlines());
                }
                crate::data::Data::Mesh(m) => assert!(m.triangles.iter().flatten().all(|&k| (k as usize) < m.points.len())),
                crate::data::Data::Volume(v) => assert_eq!(v.maps[0].len(), v.dims.iter().product::<usize>()),
            }
        }
    }
}
