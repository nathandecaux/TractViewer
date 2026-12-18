//! In-memory datasets. All coordinates are world millimetres in RAS+.

use crate::math::{M4, V3};

/// A named array attached to points, streamlines or cells.
#[derive(Clone, Debug)]
pub struct Array {
    pub name: String,
    pub ncomp: usize,
    pub data: Vec<f32>,
}

impl Array {
    pub fn new(name: impl Into<String>, ncomp: usize, data: Vec<f32>) -> Self {
        Array { name: name.into(), ncomp: ncomp.max(1), data }
    }
    pub fn len(&self) -> usize {
        self.data.len() / self.ncomp
    }
    /// Scalar value of tuple i (magnitude for vectors).
    pub fn scalar(&self, i: usize) -> f32 {
        if self.ncomp == 1 {
            self.data[i]
        } else {
            let t = &self.data[i * self.ncomp..(i + 1) * self.ncomp];
            t.iter().map(|v| v * v).sum::<f32>().sqrt()
        }
    }
    pub fn range(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for i in 0..self.len() {
            let v = self.scalar(i);
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo > hi { (0.0, 1.0) } else { (lo, hi) }
    }
}

/// Streamlines: concatenated points, `offsets[i]..offsets[i+1]` is streamline i.
#[derive(Clone, Debug, Default)]
pub struct Tractogram {
    pub points: Vec<V3>,
    pub offsets: Vec<usize>,
    pub point_arrays: Vec<Array>,
    pub streamline_arrays: Vec<Array>,
    /// Set when the file was subsampled at loading: (kept, total) streamlines.
    pub subsampled: Option<(usize, usize)>,
}

impl Tractogram {
    pub fn new() -> Self {
        Tractogram { offsets: vec![0], ..Default::default() }
    }
    pub fn n_streamlines(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    pub fn streamline(&self, i: usize) -> &[V3] {
        &self.points[self.offsets[i]..self.offsets[i + 1]]
    }
    pub fn push(&mut self, pts: &[V3]) {
        self.points.extend_from_slice(pts);
        self.offsets.push(self.points.len());
    }
    pub fn lengths(&self) -> Vec<f32> {
        (0..self.n_streamlines())
            .map(|i| {
                self.streamline(i).windows(2).map(|w| crate::math::norm(crate::math::sub(w[1], w[0]))).sum()
            })
            .collect()
    }
}

/// Triangle mesh. `tri_cell[t]` maps triangle t to the source cell (for cell arrays).
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub points: Vec<V3>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_cell: Vec<u32>,
    pub point_arrays: Vec<Array>,
    pub cell_arrays: Vec<Array>,
    /// Optional per-point RGB colors stored in the file (0..1).
    pub rgb: Option<Vec<[f32; 3]>>,
}

impl Mesh {
    pub fn normals(&self) -> Vec<V3> {
        let mut n = vec![[0.0f32; 3]; self.points.len()];
        for t in &self.triangles {
            let (a, b, c) = (self.points[t[0] as usize], self.points[t[1] as usize], self.points[t[2] as usize]);
            let fn_ = crate::math::cross(crate::math::sub(b, a), crate::math::sub(c, a));
            for &k in t {
                let k = k as usize;
                n[k] = crate::math::add(n[k], fn_);
            }
        }
        n.into_iter().map(crate::math::normalize).collect()
    }
}

/// Diffusion model attached to a volume, voxel-major (all coefficients of a voxel contiguous).
#[derive(Clone, Debug)]
pub enum Model {
    /// Tensors in world RAS frame: xx, yy, zz, xy, xz, yz.
    Tensor(Vec<[f32; 6]>),
    /// MRtrix3 spherical harmonics in world frame.
    Sh { ncoef: usize, coefs: Vec<f32> },
    /// Multi-compartment model: tensors (world frame) and their weights.
    Mcm { tensors: Vec<Vec<[f32; 6]>>, weights: Vec<Vec<f32>> },
}

/// Scalar volume with optional extra maps and diffusion model.
#[derive(Clone, Debug)]
pub struct Volume {
    pub dims: [usize; 3],
    /// Voxel index -> world RAS mm.
    pub affine: M4,
    /// Named scalar maps, x fastest. maps[0] is the default.
    pub maps: Vec<Array>,
    /// RGBA image (e.g. PNG), drawn instead of the scalar map when set.
    pub rgba: Option<Vec<[u8; 4]>>,
    pub model: Option<Model>,
    /// Raw data type looked integral (labels).
    pub integral: bool,
}

impl Volume {
    pub fn spacing(&self) -> [f32; 3] {
        let a = &self.affine;
        let mut s = [0.0f32; 3];
        for (j, sj) in s.iter_mut().enumerate() {
            *sj = ((a[0][j].powi(2) + a[1][j].powi(2) + a[2][j].powi(2)).sqrt()) as f32;
        }
        s
    }
    /// World bounding box of the voxel centres (min, max).
    pub fn bounds(&self) -> (V3, V3) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for c in 0..8 {
            let p = [
                if c & 1 != 0 { self.dims[0] as f64 - 1.0 } else { 0.0 },
                if c & 2 != 0 { self.dims[1] as f64 - 1.0 } else { 0.0 },
                if c & 4 != 0 { self.dims[2] as f64 - 1.0 } else { 0.0 },
            ];
            let w = crate::math::apply(&self.affine, p);
            for k in 0..3 {
                lo[k] = lo[k].min(w[k] as f32);
                hi[k] = hi[k].max(w[k] as f32);
            }
        }
        (lo, hi)
    }
    /// Nearest voxel value of map `m` at world point p.
    pub fn sample(&self, m: usize, p: V3) -> Option<f32> {
        let ijk = crate::math::apply_f32(&crate::math::invert(&self.affine), p);
        let idx = self.index(ijk)?;
        Some(self.maps.get(m)?.data[idx])
    }
    pub fn index(&self, ijk: V3) -> Option<usize> {
        let mut id = [0usize; 3];
        for k in 0..3 {
            let v = ijk[k].round();
            if v < 0.0 || v >= self.dims[k] as f32 {
                return None;
            }
            id[k] = v as usize;
        }
        Some(id[0] + self.dims[0] * (id[1] + self.dims[1] * id[2]))
    }
}

#[derive(Clone, Debug)]
pub enum Data {
    Tracts(Tractogram),
    Mesh(Mesh),
    Volume(Volume),
}

impl Data {
    pub fn kind(&self) -> &'static str {
        match self {
            Data::Tracts(_) => "tractogram",
            Data::Mesh(_) => "mesh",
            Data::Volume(_) => "volume",
        }
    }
    pub fn bounds(&self) -> Option<(V3, V3)> {
        let pts: &[V3] = match self {
            Data::Tracts(t) => &t.points,
            Data::Mesh(m) => &m.points,
            Data::Volume(v) => return Some(v.bounds()),
        };
        if pts.is_empty() {
            return None;
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for p in pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        Some((lo, hi))
    }
    pub fn summary(&self) -> String {
        match self {
            Data::Tracts(t) => {
                let mut s = format!("{} streamlines, {} points", t.n_streamlines(), t.points.len());
                if let Some((k, n)) = t.subsampled {
                    s += &format!(" (subsampled: {k} of {n})");
                }
                s
            }
            Data::Mesh(m) => format!("{} points, {} triangles", m.points.len(), m.triangles.len()),
            Data::Volume(v) => {
                let sp = v.spacing();
                format!(
                    "{}×{}×{} voxels, {:.2}×{:.2}×{:.2} mm{}",
                    v.dims[0], v.dims[1], v.dims[2], sp[0], sp[1], sp[2],
                    match &v.model {
                        Some(Model::Tensor(_)) => ", DTI",
                        Some(Model::Sh { .. }) => ", ODF (SH)",
                        Some(Model::Mcm { .. }) => ", MCM",
                        None => "",
                    }
                )
            }
        }
    }
}
