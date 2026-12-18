//! Discrete coloring: values sorted into classes, each with its color (or hidden).
//!
//! A class is an interval `lo..=hi`, or a single value when `lo == hi`. The first class that
//! contains a value wins; other values get the `other` color. Like the vtk.js viewer, the
//! classes are turned into step segments covering the data range, then into a lookup table.

use crate::colormap;
use crate::data::Array;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Method {
    /// One class per distinct value (at most 256).
    Unique,
    /// `count` intervals of equal width between the minimum and the maximum.
    Equal,
    /// `count` intervals holding about the same number of values.
    Quantile,
}

impl Method {
    pub const ALL: [Method; 3] = [Method::Unique, Method::Equal, Method::Quantile];
    pub fn label(self) -> &'static str {
        match self {
            Method::Unique => "Unique values",
            Method::Equal => "Equal intervals (min–max)",
            Method::Quantile => "Quantiles",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Class {
    pub lo: f32,
    pub hi: f32,
    pub color: [f32; 3],
    /// Values of the class are not drawn.
    pub hidden: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Discrete {
    pub enabled: bool,
    pub palette: String,
    pub method: Method,
    pub count: usize,
    pub classes: Vec<Class>,
    pub other: [f32; 3],
    pub other_hidden: bool,
}

impl Default for Discrete {
    fn default() -> Self {
        Discrete {
            enabled: false,
            palette: "tab10".into(),
            method: Method::Unique,
            count: 5,
            classes: Vec::new(),
            other: [0.5, 0.5, 0.5],
            other_hidden: false,
        }
    }
}

/// Entries of the lookup table built from the classes, at least: more when the narrowest
/// segment needs it (label maps with large label values), up to `TABLE_MAX`.
pub const TABLE_SIZE: usize = 4096;
const TABLE_MAX: usize = 16384;

/// `n` colors of a palette: categorical maps give their colors in order (cycled), the others
/// are sampled evenly.
pub fn palette_colors(name: &str, n: usize) -> Vec<[f32; 3]> {
    let hex = |h: u32| [((h >> 16) & 255) as f32 / 255.0, ((h >> 8) & 255) as f32 / 255.0, (h & 255) as f32 / 255.0];
    let qualitative = colormap::qualitative_colors(name);
    (0..n)
        .map(|i| match name {
            _ if qualitative.is_some() => {
                let q = qualitative.unwrap();
                hex(q[i % q.len()])
            }
            "labels" => colormap::label_color(i as i64 + 1),
            _ => colormap::sample(name, if n == 1 { 0.5 } else { i as f32 / (n - 1) as f32 }),
        })
        .collect()
}

/// Distinct finite values, sorted; None when there are more than `max`.
pub fn unique_values(a: &Array, max: usize) -> Option<Vec<f32>> {
    let mut set = std::collections::HashSet::new();
    for i in 0..a.len() {
        let v = a.scalar(i);
        if v.is_finite() && set.insert(v.to_bits()) && set.len() > max {
            return None;
        }
    }
    let mut v: Vec<f32> = set.into_iter().map(f32::from_bits).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v)
}

/// Interval edges holding about the same number of values (from a sample of 200 000 values).
fn quantile_edges(a: &Array, n: usize) -> Vec<f32> {
    let stride = (a.len() / 200_000).max(1);
    let mut sample: Vec<f32> = (0..a.len()).step_by(stride).map(|i| a.scalar(i)).filter(|v| v.is_finite()).collect();
    if sample.is_empty() {
        return vec![0.0, 1.0];
    }
    sample.sort_by(|a, b| a.total_cmp(b));
    let mut edges: Vec<f32> = Vec::new();
    for i in 0..=n {
        let v = sample[((i as f64 / n as f64) * (sample.len() - 1) as f64).round() as usize];
        if edges.last().is_none_or(|&l| v > l) {
            edges.push(v);
        }
    }
    if edges.len() < 2 {
        edges.push(edges[0] + 1.0);
    }
    edges
}

impl Discrete {
    /// Fill the classes from the method and count. Err: message for the user.
    pub fn generate(&mut self, a: &Array, range: (f32, f32)) -> Result<(), String> {
        match self.method {
            Method::Unique => {
                let u = unique_values(a, 256).ok_or("More than 256 distinct values: use intervals or quantiles.")?;
                self.classes = u.into_iter().map(|v| Class { lo: v, hi: v, color: [0.0; 3], hidden: false }).collect();
            }
            Method::Equal | Method::Quantile => {
                let n = self.count.clamp(1, 64);
                let edges: Vec<f32> = if self.method == Method::Equal {
                    (0..=n).map(|i| range.0 + (range.1 - range.0) * i as f32 / n as f32).collect()
                } else {
                    quantile_edges(a, n)
                };
                self.classes = edges.windows(2).map(|w| Class { lo: w[0], hi: w[1], color: [0.0; 3], hidden: false }).collect();
            }
        }
        self.recolor();
        Ok(())
    }

    /// First switch to discrete: one class per value for label-like arrays, otherwise the
    /// current colormap cut into 5 equal intervals.
    pub fn auto(&mut self, a: &Array, range: (f32, f32), cmap: &str) -> Result<(), String> {
        match unique_values(a, 64) {
            Some(u) => {
                self.method = Method::Unique;
                self.palette = if u.len() <= 10 { "tab10".into() } else if u.len() <= 20 { "tab20".into() } else { cmap.into() };
            }
            None => {
                self.method = Method::Equal;
                self.count = 5;
                self.palette = cmap.into();
            }
        }
        self.generate(a, range)
    }

    /// Label map: one class per label, label 0 (background) hidden, and other values hidden.
    pub fn segmentation(a: &Array) -> Option<Discrete> {
        let u = unique_values(a, 4096)?;
        let labels: Vec<f32> = u.iter().copied().filter(|&v| v != 0.0).collect();
        let palette = if labels.len() <= 10 { "tab10" } else if labels.len() <= 20 { "tab20" } else { "labels" };
        let colors: Vec<[f32; 3]> = if labels.len() <= 20 {
            palette_colors(palette, labels.len())
        } else {
            labels.iter().map(|&v| colormap::label_color(v as i64)).collect()
        };
        let mut k = 0;
        let classes = u
            .iter()
            .map(|&v| {
                if v == 0.0 {
                    Class { lo: 0.0, hi: 0.0, color: [0.0; 3], hidden: true }
                } else {
                    k += 1;
                    Class { lo: v, hi: v, color: colors[k - 1], hidden: false }
                }
            })
            .collect();
        Some(Discrete { enabled: true, palette: palette.into(), method: Method::Unique, classes, other_hidden: true, ..Default::default() })
    }

    /// Colors of the classes from the palette.
    pub fn recolor(&mut self) {
        let colors = palette_colors(&self.palette, self.classes.len());
        for (c, col) in self.classes.iter_mut().zip(colors) {
            c.color = col;
        }
    }

    /// Step segments (from, to, color, hidden) covering the classes and the data range.
    pub fn segments(&self, range: (f32, f32)) -> Vec<(f32, f32, [f32; 3], bool)> {
        let classes: Vec<&Class> = self.classes.iter().filter(|c| c.lo.is_finite() && c.hi.is_finite()).collect();
        let mut breaks: Vec<f32> = vec![range.0, range.1];
        for c in &classes {
            breaks.push(c.lo);
            breaks.push(c.hi);
        }
        breaks.sort_by(|a, b| a.total_cmp(b));
        // single values become intervals of half the smallest gap on each side
        let gap = breaks.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0.0).fold(f32::INFINITY, f32::min);
        let half = if gap.is_finite() { gap / 2.0 } else { 0.5 };
        let intervals: Vec<(f32, f32, usize)> = classes
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let (mut lo, mut hi) = (c.lo.min(c.hi), c.lo.max(c.hi));
                if hi - lo <= 1e-12 * lo.abs().max(1.0) {
                    lo -= half;
                    hi += half;
                }
                (lo, hi, i)
            })
            .collect();
        for &(lo, hi, _) in &intervals {
            breaks.push(lo);
            breaks.push(hi);
        }
        breaks.sort_by(|a, b| a.total_cmp(b));
        breaks.dedup();
        if breaks.len() < 2 {
            breaks.push(breaks[0] + 1.0);
        }
        let mut out: Vec<(f32, f32, [f32; 3], bool, Option<usize>)> = Vec::new();
        for w in breaks.windows(2) {
            let (a, b) = (w[0], w[1]);
            let mid = (a + b) / 2.0;
            let hit = intervals.iter().find(|&&(lo, hi, _)| mid >= lo && mid <= hi).map(|&(_, _, i)| i);
            let (color, hidden) = match hit {
                Some(i) => (classes[i].color, classes[i].hidden),
                None => (self.other, self.other_hidden),
            };
            match out.last_mut() {
                Some(last) if last.4 == hit => last.1 = b,
                _ => out.push((a, b, color, hidden, hit)),
            }
        }
        out.into_iter().map(|(a, b, c, h, _)| (a, b, c, h)).collect()
    }

    /// RGBA lookup table over (lo, hi); hidden classes have alpha 0.
    pub fn table(&self, range: (f32, f32)) -> (Vec<[u8; 4]>, f32, f32) {
        let seg = self.segments(range);
        let (lo, hi) = (seg[0].0, seg[seg.len() - 1].1);
        let narrowest = seg.iter().map(|s| s.1 - s.0).filter(|&w| w > 0.0).fold(f32::INFINITY, f32::min);
        let n = if narrowest.is_finite() { ((2.0 * (hi - lo) / narrowest).ceil() as usize).clamp(TABLE_SIZE, TABLE_MAX) } else { TABLE_SIZE };
        let mut k = 0;
        let table = (0..n)
            .map(|i| {
                let v = lo + (i as f32 + 0.5) * (hi - lo) / n as f32;
                while k + 1 < seg.len() && v > seg[k].1 {
                    k += 1;
                }
                let (_, _, c, hidden) = seg[k];
                [(c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8, if hidden { 0 } else { 255 }]
            })
            .collect();
        (table, lo, hi)
    }

    /// "3", or "1.5 – 2.5" for an interval.
    pub fn class_label(c: &Class) -> String {
        let f = |v: f32| {
            let s = format!("{:.4}", v);
            let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
            if s == "-0" { "0".into() } else { s }
        };
        if c.lo == c.hi { f(c.lo) } else { format!("{} – {}", f(c.lo.min(c.hi)), f(c.lo.max(c.hi))) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr(v: &[f32]) -> Array {
        Array::new("a", 1, v.to_vec())
    }

    #[test]
    fn unique_classes_map_their_values() {
        let a = arr(&[0.0, 1.0, 2.0, 2.0, 5.0]);
        let mut d = Discrete { enabled: true, ..Default::default() };
        d.generate(&a, (0.0, 5.0)).unwrap();
        assert_eq!(d.classes.len(), 4);
        d.classes[1].hidden = true; // value 1
        let (t, lo, hi) = d.table((0.0, 5.0));
        let at = |v: f32| t[(((v - lo) / (hi - lo)) * t.len() as f32).clamp(0.0, t.len() as f32 - 1.0) as usize];
        let col = |c: [f32; 3]| [(c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8, 255];
        assert_eq!(at(0.0), col(d.classes[0].color));
        assert_eq!(at(1.0)[3], 0);
        assert_eq!(at(2.0), col(d.classes[2].color));
        assert_eq!(at(5.0), col(d.classes[3].color));
        // between classes: "other"
        assert_eq!(at(3.5), col(d.other));
    }

    #[test]
    fn intervals_and_quantiles() {
        let a = arr(&(0..1000).map(|i| (i as f32 / 999.0).powi(3)).collect::<Vec<_>>());
        let mut d = Discrete { method: Method::Equal, count: 4, ..Default::default() };
        d.generate(&a, (0.0, 1.0)).unwrap();
        assert_eq!(d.classes.len(), 4);
        assert!((d.classes[1].lo - 0.25).abs() < 1e-6);
        d.method = Method::Quantile;
        d.generate(&a, (0.0, 1.0)).unwrap();
        assert_eq!(d.classes.len(), 4);
        assert!((d.classes[1].lo - 0.25f32.powi(3)).abs() < 0.01);
        assert!(unique_values(&a, 256).is_none());
        d.method = Method::Unique;
        assert!(d.generate(&a, (0.0, 1.0)).is_err());
    }

    #[test]
    fn segmentation_hides_background() {
        let d = Discrete::segmentation(&arr(&[0.0, 0.0, 3.0, 7.0])).unwrap();
        assert_eq!(d.classes.len(), 3);
        assert!(d.classes[0].hidden && !d.classes[1].hidden);
        let (t, lo, hi) = d.table((0.0, 7.0));
        assert_eq!(t[(((0.0 - lo) / (hi - lo)) * t.len() as f32) as usize][3], 0);
        assert_eq!(t[(((3.0 - lo) / (hi - lo)) * t.len() as f32) as usize][3], 255);
    }

    #[test]
    fn large_labels_stay_distinct() {
        let d = Discrete::segmentation(&arr(&[0.0, 1000.0, 1001.0, 14175.0])).unwrap();
        let (t, lo, hi) = d.table((0.0, 14175.0));
        let at = |v: f32| t[(((v - lo) / (hi - lo)) * t.len() as f32) as usize];
        assert_ne!(at(1000.0), at(1001.0));
        assert_eq!(at(1000.0)[3], 255);
        assert_eq!(at(500.0)[3], 0); // no label there: other values, hidden
    }
}
