//! Layers (a dataset + its display settings) and the CPU vertex buffers sent to the GPU.

use crate::colormap;
use crate::discrete::Discrete;
use crate::data::{Array, Data, Mesh, Model, Tractogram, Volume};
use crate::math::{self, V3};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorBy {
    /// Local direction (|dx|, |dy|, |dz|): tracts only.
    Direction,
    Solid,
    /// RGB stored in the file (meshes) or RGBA volume.
    Rgb,
    Point(usize),
    /// Streamline array (tracts) or cell array (meshes).
    Cell(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VolumeRender {
    /// Maximum intensity projection.
    Mip,
    /// Front-to-back compositing through the colormap, opacity growing with the value.
    Composite,
}

#[derive(Clone, Debug)]
pub struct GlyphStyle {
    pub show: bool,
    pub scale: f32,
    pub min_value: f32,
    pub size_by_value: bool,
    /// Sphere subdivision level (0..=4); None: automatic.
    pub resolution: Option<u32>,
    pub show_3d: bool,
    /// *Project on tract*: name of the tractogram layer whose voxels keep their glyphs.
    pub project: Option<String>,
}

impl Default for GlyphStyle {
    fn default() -> Self {
        GlyphStyle { show: true, scale: 1.0, min_value: 0.1, size_by_value: false, resolution: None, show_3d: false, project: None }
    }
}

#[derive(Clone, Debug)]
pub struct Style {
    pub color_by: ColorBy,
    pub solid: [f32; 3],
    pub cmap: String,
    pub reverse: bool,
    pub clim: (f32, f32),
    pub opacity: f32,
    // tracts
    pub line_width: f32,
    pub len_range: (f32, f32),
    pub percent: f32,
    // meshes
    pub wireframe: bool,
    /// Points instead of surfaces / lines (`style=points`), of `point_size` pixels.
    pub points: bool,
    pub point_size: f32,
    /// Points shaded as spheres (otherwise flat discs).
    pub spheres: bool,
    /// Mesh edges drawn over the surface, in this color (`show_edges`, `contour`).
    pub edges: Option<[f32; 3]>,
    /// Streamline outline: color and extra width in pixels (`contour`).
    pub outline: Option<([f32; 3], f32)>,
    /// Lighting (ambient, diffuse, specular); None: the viewer's defaults.
    pub material: Option<[f32; 3]>,
    /// Title of the color bar (default: layer and array names), and whether to show it.
    pub legend: Option<String>,
    pub show_bar: bool,
    // volumes
    pub map: usize,
    pub nearest: bool,
    pub hide_below: bool,
    pub show_slices_3d: bool,
    pub glyphs: GlyphStyle,
    /// Volume rendering in the 3D view.
    pub volume_render: Option<VolumeRender>,
    /// Isosurface value (NaN: not chosen yet) and smoothing iterations.
    pub iso: f32,
    pub iso_smooth: usize,
    /// Discrete coloring per color array (key: `Style::array_key`).
    pub discrete: std::collections::HashMap<String, Discrete>,
}

/// Lookup table mapping values in lo..hi to colors (alpha 0: hidden).
pub struct ColorTable {
    pub table: Vec<[u8; 4]>,
    pub lo: f32,
    pub hi: f32,
}

impl ColorTable {
    pub fn get(&self, v: f32) -> [u8; 4] {
        let n = self.table.len();
        let t = (v - self.lo) / (self.hi - self.lo).max(1e-30);
        self.table[((t * n as f32) as isize).clamp(0, n as isize - 1) as usize]
    }
}

impl Style {
    /// Identifies the color array, to keep discrete classes per array.
    pub fn array_key(&self) -> String {
        format!("{:?}/{}", self.color_by, self.map)
    }

    /// Discrete coloring of the current array, when enabled.
    pub fn discrete(&self) -> Option<&Discrete> {
        self.discrete.get(&self.array_key()).filter(|d| d.enabled)
    }

    pub fn discrete_mut(&mut self) -> &mut Discrete {
        let k = self.array_key();
        self.discrete.entry(k).or_default()
    }

    /// Values mapped to the ends of `color_table`.
    pub fn color_window(&self, data_range: (f32, f32)) -> (f32, f32) {
        match self.discrete() {
            Some(d) => {
                let seg = d.segments(data_range);
                (seg[0].0, seg[seg.len() - 1].1)
            }
            None => self.clim,
        }
    }

    /// Colors of the array values: the classes, or the colormap over the color range.
    pub fn color_table(&self, data_range: (f32, f32)) -> ColorTable {
        match self.discrete() {
            Some(d) => {
                let (table, lo, hi) = d.table(data_range);
                ColorTable { table, lo, hi }
            }
            None => ColorTable { table: colormap::lut(&self.cmap, self.reverse), lo: self.clim.0, hi: self.clim.1 },
        }
    }
}

pub struct Layer {
    pub id: u64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub data: Data,
    pub visible: bool,
    pub style: Style,
    /// Bumped whenever the GPU copy must be rebuilt.
    pub version: u64,
    /// Cached GPU-ready vertex data.
    pub verts: Option<Arc<Vertices>>,
    pub lengths: Option<Vec<f32>>,
    /// (min, max) of the current map / array, for the range slider.
    pub data_range: (f32, f32),
    pub histogram: Option<Vec<u32>>,
    /// Number of streamlines currently shown.
    pub shown: usize,
}

/// Vertex buffers ready for upload.
pub enum Vertices {
    /// pos(3 f32) + rgba8 (alpha 0 = no segment starts at this point), 16 bytes each.
    Lines(Vec<u8>),
    /// pos(3 f32) + normal(3 f32) + rgba8 = 28 bytes, plus u32 indices (empty: not indexed).
    Mesh { verts: Vec<u8>, indices: Vec<u32> },
    /// The volume map (f32) or RGBA bytes, uploaded as a 3D texture.
    Volume,
}

pub fn default_style(data: &Data, index_among_volumes: usize) -> Style {
    let mut s = Style {
        color_by: ColorBy::Solid,
        solid: [0.9, 0.9, 0.9],
        cmap: "viridis".into(),
        reverse: false,
        clim: (0.0, 1.0),
        opacity: 1.0,
        line_width: 2.0,
        len_range: (0.0, f32::INFINITY),
        percent: 100.0,
        wireframe: false,
        points: false,
        point_size: 5.0,
        spheres: false,
        edges: None,
        outline: None,
        material: None,
        legend: None,
        show_bar: true,
        volume_render: None,
        map: 0,
        nearest: false,
        hide_below: false,
        show_slices_3d: true,
        glyphs: GlyphStyle::default(),
        iso: f32::NAN,
        iso_smooth: 10,
        discrete: Default::default(),
    };
    match data {
        Data::Tracts(_) => s.color_by = ColorBy::Direction,
        Data::Mesh(m) => {
            if m.rgb.is_some() {
                s.color_by = ColorBy::Rgb;
            }
        }
        Data::Volume(v) => {
            s.cmap = if index_among_volumes == 0 { "gray".into() } else { "hot".into() };
            if v.rgba.is_some() {
                s.color_by = ColorBy::Rgb;
            }
            if v.integral && index_among_volumes > 0 {
                // label map: one class per label, see Layer::new
                s.nearest = true;
                s.hide_below = true;
            }
            if index_among_volumes > 0 {
                s.hide_below = true;
                s.opacity = 0.8;
            }
            if let Some(Model::Mcm { .. }) | Some(Model::Tensor(_)) = v.model {
                s.glyphs.min_value = 0.2;
            }
        }
    }
    s
}

impl Layer {
    pub fn new(id: u64, name: String, path: Option<PathBuf>, data: Data, n_volumes_before: usize) -> Self {
        let style = default_style(&data, n_volumes_before);
        let mut l = Layer {
            id,
            name,
            path,
            data,
            visible: true,
            style,
            version: 1,
            verts: None,
            lengths: None,
            data_range: (0.0, 1.0),
            histogram: None,
            shown: 0,
        };
        if let Data::Tracts(t) = &l.data {
            let lens = t.lengths();
            let max = lens.iter().cloned().fold(0.0f32, f32::max);
            l.style.len_range = (0.0, max.ceil());
            l.lengths = Some(lens);
        }
        l.refresh_range(true);
        if let Data::Volume(v) = &l.data {
            if v.integral && n_volumes_before > 0 && v.rgba.is_none() {
                l.set_segmentation();
            }
        }
        l
    }

    /// Color the current map as a label map: one class per label, 0 hidden.
    pub fn set_segmentation(&mut self) -> bool {
        let Some(d) = self.color_array().and_then(Discrete::segmentation) else { return false };
        *self.style.discrete_mut() = d;
        self.style.nearest = true;
        true
    }

    /// The array currently used for coloring, if any.
    pub fn color_array(&self) -> Option<&Array> {
        match (&self.data, self.style.color_by) {
            (Data::Tracts(t), ColorBy::Point(i)) => t.point_arrays.get(i),
            (Data::Tracts(t), ColorBy::Cell(i)) => t.streamline_arrays.get(i),
            (Data::Mesh(m), ColorBy::Point(i)) => m.point_arrays.get(i),
            (Data::Mesh(m), ColorBy::Cell(i)) => m.cell_arrays.get(i),
            (Data::Volume(v), _) => v.maps.get(self.style.map),
            _ => None,
        }
    }

    /// Recompute the data range (and reset the color range when `reset`).
    pub fn refresh_range(&mut self, reset: bool) {
        let (range, hist) = match self.color_array() {
            Some(a) => {
                let r = a.range();
                (r, Some(histogram(a, r, 128)))
            }
            None => ((0.0, 1.0), None),
        };
        self.data_range = range;
        self.histogram = hist;
        if reset {
            self.style.clim = match &self.data {
                Data::Volume(v) if !v.integral => robust_range(self.color_array().unwrap(), range),
                _ => range,
            };
        }
    }

    pub fn invalidate(&mut self) {
        self.verts = None;
        self.version += 1;
    }

    /// Build (or return cached) vertex data.
    pub fn vertices(&mut self) -> Arc<Vertices> {
        if let Some(v) = &self.verts {
            return v.clone();
        }
        let v = match &self.data {
            Data::Tracts(t) => {
                let (buf, shown) = tract_vertices(t, &self.style, self.lengths.as_deref(), self.color_array(), self.data_range);
                self.shown = shown;
                Vertices::Lines(buf)
            }
            Data::Mesh(m) => mesh_vertices(m, &self.style, self.color_array(), self.data_range),
            Data::Volume(_) => Vertices::Volume,
        };
        let v = Arc::new(v);
        self.verts = Some(v.clone());
        v
    }

    /// Convert between LPS and RAS (negate x and y).
    pub fn flip_lps(&mut self) {
        let flip = |pts: &mut Vec<V3>| pts.iter_mut().for_each(|p| {
            p[0] = -p[0];
            p[1] = -p[1];
        });
        match &mut self.data {
            Data::Tracts(t) => flip(&mut t.points),
            Data::Mesh(m) => flip(&mut m.points),
            Data::Volume(v) => {
                for j in 0..4 {
                    v.affine[0][j] = -v.affine[0][j];
                    v.affine[1][j] = -v.affine[1][j];
                }
            }
        }
        self.invalidate();
    }

    pub fn volume(&self) -> Option<&Volume> {
        if let Data::Volume(v) = &self.data { Some(v) } else { None }
    }
}

fn histogram(a: &Array, (lo, hi): (f32, f32), bins: usize) -> Vec<u32> {
    let mut h = vec![0u32; bins];
    let w = (hi - lo).max(1e-30);
    let n = a.len();
    let step = (n / 2_000_000).max(1);
    for i in (0..n).step_by(step) {
        let v = a.scalar(i);
        if v.is_finite() {
            let b = (((v - lo) / w) * bins as f32) as usize;
            h[b.min(bins - 1)] += 1;
        }
    }
    h
}

/// 1st..99.5th percentile of the non-zero values (good default window for MRI).
fn robust_range(a: &Array, full: (f32, f32)) -> (f32, f32) {
    let n = a.len();
    let step = (n / 200_000).max(1);
    let mut v: Vec<f32> = (0..n).step_by(step).map(|i| a.scalar(i)).filter(|x| x.is_finite() && *x != 0.0).collect();
    if v.len() < 10 {
        return full;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = v[(v.len() as f32 * 0.005) as usize].min(0.0f32.max(full.0));
    let hi = v[((v.len() as f32 * 0.995) as usize).min(v.len() - 1)];
    if hi > lo { (lo, hi) } else { full }
}

fn rgba(c: [f32; 3], a: u8) -> [u8; 4] {
    [(c[0].clamp(0.0, 1.0) * 255.0) as u8, (c[1].clamp(0.0, 1.0) * 255.0) as u8, (c[2].clamp(0.0, 1.0) * 255.0) as u8, a]
}

/// Deterministic per-streamline pseudo-random value in [0, 100).
fn streamline_hash(i: usize) -> u64 {
    let mut h = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Whether streamline `i` passes the length and percentage filters of the style.
pub fn streamline_shown(s: &Style, lengths: Option<&[f32]>, i: usize) -> bool {
    if let Some(l) = lengths {
        if l[i] < s.len_range.0 || l[i] > s.len_range.1 {
            return false;
        }
    }
    s.percent >= 100.0 || streamline_rank(i) < s.percent
}

fn streamline_rank(i: usize) -> f32 {
    (streamline_hash(i) % 10000) as f32 / 100.0
}

pub fn tract_vertices(t: &Tractogram, s: &Style, lengths: Option<&[f32]>, arr: Option<&Array>, range: (f32, f32)) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity(t.points.len() * 16);
    let table = s.color_table(range);
    let cmap = |v: f32| table.get(v);
    let mut shown = 0;
    // Streamlines in a pseudo-random order: any prefix of the buffer is a uniform subset, which
    // the renderer draws while the view moves (level of detail).
    let mut order: Vec<usize> = (0..t.n_streamlines()).collect();
    order.sort_unstable_by_key(|&i| (streamline_rank(i).to_bits(), streamline_hash(i)));
    for i in order {
        if let Some(l) = lengths {
            if l[i] < s.len_range.0 || l[i] > s.len_range.1 {
                continue;
            }
        }
        if s.percent < 100.0 && streamline_rank(i) >= s.percent {
            continue;
        }
        let (a, b) = (t.offsets[i], t.offsets[i + 1]);
        if b - a < 2 {
            continue;
        }
        shown += 1;
        for k in a..b {
            let p = t.points[k];
            let mut c = match s.color_by {
                ColorBy::Direction => {
                    let (p0, p1) = (t.points[if k > a { k - 1 } else { k }], t.points[if k + 1 < b { k + 1 } else { k }]);
                    let d = math::normalize(math::sub(p1, p0));
                    rgba([d[0].abs(), d[1].abs(), d[2].abs()], 255)
                }
                ColorBy::Point(_) => arr.map(|a| cmap(a.scalar(k))).unwrap_or([200, 200, 200, 255]),
                ColorBy::Cell(_) => arr.map(|a| cmap(a.scalar(i))).unwrap_or([200, 200, 200, 255]),
                _ => rgba(s.solid, 255),
            };
            // alpha 0: no segment from this point (streamline end or hidden class)
            c[3] = if k + 1 < b && c[3] > 0 { 255 } else { 0 };
            for v in p {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&c);
        }
    }
    (out, shown)
}

fn push_vert(out: &mut Vec<u8>, p: V3, n: V3, c: [u8; 4]) {
    for v in p.iter().chain(n.iter()) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&c);
}

pub fn mesh_vertices(m: &Mesh, s: &Style, arr: Option<&Array>, range: (f32, f32)) -> Vertices {
    let table = s.color_table(range);
    let cmap = |v: f32| table.get(v);
    let normals = m.normals();
    if let (ColorBy::Cell(_), Some(a)) = (s.color_by, arr) {
        // flat colors per triangle: unindexed vertices
        let mut out = Vec::with_capacity(m.triangles.len() * 3 * 28);
        for (ti, t) in m.triangles.iter().enumerate() {
            let c = cmap(a.scalar(m.tri_cell[ti] as usize));
            for &k in t {
                push_vert(&mut out, m.points[k as usize], normals[k as usize], c);
            }
        }
        return Vertices::Mesh { verts: out, indices: Vec::new() };
    }
    let mut out = Vec::with_capacity(m.points.len() * 28);
    for (i, &p) in m.points.iter().enumerate() {
        let c = match (s.color_by, arr, &m.rgb) {
            (ColorBy::Point(_), Some(a), _) => cmap(a.scalar(i)),
            (ColorBy::Rgb, _, Some(rgb)) => rgba(rgb[i], 255),
            _ => rgba(s.solid, 255),
        };
        push_vert(&mut out, p, normals[i], c);
    }
    let indices = m.triangles.iter().flatten().copied().collect();
    Vertices::Mesh { verts: out, indices }
}

/// Pieces of streamlines crossing the slab lo..hi along `axis`, from a line vertex buffer.
pub fn slab_lines(buf: &[u8], axis: usize, lo: f32, hi: f32) -> Vec<u8> {
    // split the points between threads; a run cut at a chunk boundary simply restarts in the
    // next chunk (its first point is repeated), which draws the same thing
    let n = buf.len() / 16;
    let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(1).min(16);
    if threads < 2 || n < 200_000 {
        return slab_lines_range(buf, axis, lo, hi, 0, n.saturating_sub(1));
    }
    let chunk = n.div_ceil(threads);
    let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                let (a, b) = (k * chunk, ((k + 1) * chunk).min(n.saturating_sub(1)));
                sc.spawn(move || if a < b { slab_lines_range(buf, axis, lo, hi, a, b) } else { Vec::new() })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        out.extend_from_slice(&p);
    }
    out
}

/// Segments starting at points first..last (exclusive) that cross the slab.
fn slab_lines_range(buf: &[u8], axis: usize, lo: f32, hi: f32, first: usize, last: usize) -> Vec<u8> {
    let coord = |i: usize| f32::from_le_bytes(buf[i * 16 + 4 * axis..i * 16 + 4 * axis + 4].try_into().unwrap());
    let starts_segment = |i: usize| buf[i * 16 + 15] != 0;
    let mut out = Vec::new();
    let mut in_run = false;
    for i in first..last {
        let keep = starts_segment(i) && {
            let (a, b) = (coord(i), coord(i + 1));
            a.min(b) <= hi && a.max(b) >= lo
        };
        if keep {
            if !in_run {
                out.extend_from_slice(&buf[i * 16..i * 16 + 16]);
                in_run = true;
            }
            // end point of the segment; the run continues if the next segment is kept
            out.extend_from_slice(&buf[(i + 1) * 16..(i + 1) * 16 + 16]);
            let k = out.len();
            out[k - 1] = 255;
        } else if in_run {
            let k = out.len();
            out[k - 1] = 0;
            in_run = false;
        }
    }
    if in_run {
        let k = out.len();
        out[k - 1] = 0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rec(x: f32, flag: u8) -> Vec<u8> {
        let mut v = Vec::new();
        for c in [x, 0.0, 0.0] {
            v.extend_from_slice(&c.to_le_bytes());
        }
        v.extend_from_slice(&[1, 2, 3, flag]);
        v
    }
    #[test]
    fn slab_extraction() {
        // streamline x = 0,1,2,3,4 then a second one x = 10, 11
        let mut buf = Vec::new();
        for (i, x) in [0.0, 1.0, 2.0, 3.0, 4.0].iter().enumerate() {
            buf.extend(rec(*x, if i < 4 { 255 } else { 0 }));
        }
        buf.extend(rec(10.0, 255));
        buf.extend(rec(11.0, 0));
        let out = slab_lines(&buf, 0, 1.5, 2.5);
        // segments 1-2 and 2-3 cross the slab: points 1, 2, 3 with flags 255, 255, 0
        let xs: Vec<f32> = out.chunks(16).map(|c| f32::from_le_bytes(c[0..4].try_into().unwrap())).collect();
        let flags: Vec<u8> = out.chunks(16).map(|c| c[15]).collect();
        assert_eq!(xs, vec![1.0, 2.0, 3.0]);
        assert_eq!(flags, vec![255, 255, 0]);
        assert!(slab_lines(&buf, 0, 5.0, 9.0).is_empty()); // the gap between streamlines is not a segment
    }
}
