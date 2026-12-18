//! Colormaps: perceptual maps as polynomial fits, others as piecewise-linear control points.

/// Colormaps offered in the interface. `sample` also knows the matplotlib names below
/// (`EXTRA`), and any name followed by `_r` (reversed).
pub const NAMES: &[&str] = &[
    "gray", "viridis", "plasma", "inferno", "magma", "cividis", "turbo", "jet", "hot", "cool", "coolwarm", "bwr",
    "RdBu", "spectral", "bone", "copper", "red", "green", "blue", "tab10", "tab20", "labels",
];

/// Other matplotlib colormaps (ColorBrewer and classic ones).
pub const EXTRA: &[&str] = &[
    "Blues", "Greens", "Reds", "Oranges", "Purples", "Greys", "YlOrRd", "YlGnBu", "RdYlBu", "RdYlGn", "PiYG",
    "PRGn", "BrBG", "seismic", "rainbow", "hsv", "autumn", "spring", "summer", "winter", "afmhot", "gist_heat",
    "ocean", "terrain", "Set1", "Set2", "Set3", "Paired", "Dark2", "Pastel1", "Accent",
];

const SET1: &[u32] = &[0xe41a1c, 0x377eb8, 0x4daf4a, 0x984ea3, 0xff7f00, 0xffff33, 0xa65628, 0xf781bf, 0x999999];
const SET2: &[u32] = &[0x66c2a5, 0xfc8d62, 0x8da0cb, 0xe78ac3, 0xa6d854, 0xffd92f, 0xe5c494, 0xb3b3b3];
const SET3: &[u32] = &[0x8dd3c7, 0xffffb3, 0xbebada, 0xfb8072, 0x80b1d3, 0xfdb462, 0xb3de69, 0xfccde5, 0xd9d9d9, 0xbc80bd, 0xccebc5, 0xffed6f];
const PAIRED: &[u32] = &[0xa6cee3, 0x1f78b4, 0xb2df8a, 0x33a02c, 0xfb9a99, 0xe31a1c, 0xfdbf6f, 0xff7f00, 0xcab2d6, 0x6a3d9a, 0xffff99, 0xb15928];
const DARK2: &[u32] = &[0x1b9e77, 0xd95f02, 0x7570b3, 0xe7298a, 0x66a61e, 0xe6ab02, 0xa6761d, 0x666666];
const PASTEL1: &[u32] = &[0xfbb4ae, 0xb3cde3, 0xccebc5, 0xdecbe4, 0xfed9a6, 0xffffcc, 0xe5d8bd, 0xfddaec, 0xf2f2f2];
const ACCENT: &[u32] = &[0x7fc97f, 0xbeaed4, 0xfdc086, 0xffff99, 0x386cb0, 0xf0027f, 0xbf5b17, 0x666666];

/// Colors of a qualitative palette (tab10, tab20, Set1, ...), in order.
pub fn qualitative_colors(name: &str) -> Option<&'static [u32]> {
    Some(match name.to_ascii_lowercase().as_str() {
        "tab10" => &TAB10,
        "tab20" => &TAB20,
        "set1" => SET1,
        "set2" => SET2,
        "set3" => SET3,
        "paired" => PAIRED,
        "dark2" => DARK2,
        "pastel1" => PASTEL1,
        "accent" => ACCENT,
        _ => return None,
    })
}

/// Evenly spaced hex colors.
fn steps(colors: &[u32], t: f32) -> [f32; 3] {
    let n = colors.len() - 1;
    let x = t * n as f32;
    let i = (x as usize).min(n - 1);
    let (a, b) = (hex(colors[i]), hex(colors[i + 1]));
    let f = x - i as f32;
    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

/// Qualitative palette: color i of n for t in [0, 1].
fn qualitative(colors: &[u32], t: f32) -> [f32; 3] {
    hex(colors[((t * colors.len() as f32) as usize).min(colors.len() - 1)])
}

fn poly(c: &[[f32; 3]; 7], t: f32) -> [f32; 3] {
    let mut r = [0.0; 3];
    for k in 0..3 {
        let mut v = 0.0;
        for i in (0..7).rev() {
            v = v * t + c[i][k];
        }
        r[k] = v.clamp(0.0, 1.0);
    }
    r
}

const VIRIDIS: [[f32; 3]; 7] = [
    [0.277_727_33, 0.005_407_344_5, 0.334_099_8],
    [0.105_093_04, 1.404_613_5, 1.384_590_1],
    [-0.330_861_83, 0.214_847_56, 0.095_095_165],
    [-4.634_230_6, -5.799_101, -19.332_441],
    [6.228_27, 14.179_933, 56.690_55],
    [4.776_385, -13.745_145, -65.353_03],
    [-5.435_456, 4.645_852_6, 26.312_435],
];
const PLASMA: [[f32; 3]; 7] = [
    [0.058_732_344, 0.023_336_709, 0.543_340_2],
    [2.176_514_6, 0.238_383_42, 0.753_960_45],
    [-2.689_460_5, -7.455_851, 3.110_799_8],
    [6.130_348, 42.346_188, -28.518_854],
    [-11.107_436, -82.666_31, 60.139_847],
    [10.023_066, 71.413_62, -54.072_186],
    [-3.658_713_8, -22.931_534, 18.191_908],
];
const MAGMA: [[f32; 3]; 7] = [
    [-0.002_136_485, -0.000_749_655, -0.005_386_128],
    [0.251_660_54, 0.677_523_2, 2.494_026_7],
    [8.353_717, -3.577_719_6, 0.314_467_9],
    [-27.668_733, 14.264_731, -13.649_213],
    [52.176_14, -27.943_605, 12.944_169],
    [-50.768_524, 29.046_583, 4.234_153],
    [18.655_705, -11.489_774, -5.601_961_6],
];
const INFERNO: [[f32; 3]; 7] = [
    [0.000_218_940_37, 0.001_651_004_6, -0.019_480_899],
    [0.106_513_42, 0.563_956_44, 3.932_712_3],
    [11.602_493, -3.972_854, -15.942_394],
    [-41.703_995, 17.436_399, 44.354_145],
    [77.162_94, -33.402_36, -81.807_31],
    [-71.319_43, 32.626_064, 73.209_52],
    [25.131_126, -12.242_669, -23.070_326],
];

fn turbo(t: f32) -> [f32; 3] {
    let r = 0.135_721_38 + t * (4.615_392_6 + t * (-42.660_32 + t * (132.131_08 + t * (-152.942_39 + t * 59.286_38))));
    let g = 0.091_402_61 + t * (2.194_188_4 + t * (4.842_966_6 + t * (-14.185_033 + t * (4.277_298_6 + t * 2.829_566))));
    let b = 0.106_673_3 + t * (12.641_946 + t * (-60.582_05 + t * (110.362_77 + t * (-89.903_11 + t * 27.348_25))));
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

fn piecewise(stops: &[(f32, [f32; 3])], t: f32) -> [f32; 3] {
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let (a, b) = (w[0], w[1]);
        if t <= b.0 {
            let u = if b.0 > a.0 { (t - a.0) / (b.0 - a.0) } else { 0.0 };
            return [a.1[0] + u * (b.1[0] - a.1[0]), a.1[1] + u * (b.1[1] - a.1[1]), a.1[2] + u * (b.1[2] - a.1[2])];
        }
    }
    stops[stops.len() - 1].1
}

fn hex(h: u32) -> [f32; 3] {
    [((h >> 16) & 255) as f32 / 255.0, ((h >> 8) & 255) as f32 / 255.0, (h & 255) as f32 / 255.0]
}

pub const TAB10: [u32; 10] =
    [0x1f77b4, 0xff7f0e, 0x2ca02c, 0xd62728, 0x9467bd, 0x8c564b, 0xe377c2, 0x7f7f7f, 0xbcbd22, 0x17becf];
pub const TAB20: [u32; 20] = [
    0x1f77b4, 0xaec7e8, 0xff7f0e, 0xffbb78, 0x2ca02c, 0x98df8a, 0xd62728, 0xff9896, 0x9467bd, 0xc5b0d5, 0x8c564b,
    0xc49c94, 0xe377c2, 0xf7b6d2, 0x7f7f7f, 0xc7c7c7, 0xbcbd22, 0xdbdb8d, 0x17becf, 0x9edae5,
];

/// Distinct color for an integer label (stable hash-based palette, 0 is black).
pub fn label_color(v: i64) -> [f32; 3] {
    if v == 0 {
        return [0.0, 0.0, 0.0];
    }
    if (1..=20).contains(&v) {
        return hex(TAB20[(v - 1) as usize]);
    }
    let mut h = (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 29;
    let hue = (h % 360) as f32;
    let s = 0.55 + ((h >> 12) % 40) as f32 / 100.0;
    let l = 0.45 + ((h >> 20) % 20) as f32 / 100.0;
    hsl(hue, s, l)
}

fn hsl(h: f32, s: f32, l: f32) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c / 2.0;
    [r + m, g + m, b + m]
}

/// Color of `name` at t in [0, 1].
pub fn sample(name: &str, t: f32) -> [f32; 3] {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    if let Some(base) = name.strip_suffix("_r") {
        return sample(base, 1.0 - t);
    }
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "cividis" => steps(&[0x00224e, 0x123570, 0x3b496c, 0x575d6d, 0x707173, 0x8a8678, 0xa59c74, 0xc3b369, 0xe1cc55, 0xfee838], t),
        "blues" => steps(&[0xf7fbff, 0xdeebf7, 0xc6dbef, 0x9ecae1, 0x6baed6, 0x4292c6, 0x2171b5, 0x08519c, 0x08306b], t),
        "greens" => steps(&[0xf7fcf5, 0xe5f5e0, 0xc7e9c0, 0xa1d99b, 0x74c476, 0x41ab5d, 0x238b45, 0x006d2c, 0x00441b], t),
        "reds" => steps(&[0xfff5f0, 0xfee0d2, 0xfcbba1, 0xfc9272, 0xfb6a4a, 0xef3b2c, 0xcb181d, 0xa50f15, 0x67000d], t),
        "oranges" => steps(&[0xfff5eb, 0xfee6ce, 0xfdd0a2, 0xfdae6b, 0xfd8d3c, 0xf16913, 0xd94801, 0xa63603, 0x7f2704], t),
        "purples" => steps(&[0xfcfbfd, 0xefedf5, 0xdadaeb, 0xbcbddc, 0x9e9ac8, 0x807dba, 0x6a51a3, 0x54278f, 0x3f007d], t),
        "greys" if name == "Greys" => steps(&[0xffffff, 0xf0f0f0, 0xd9d9d9, 0xbdbdbd, 0x969696, 0x737373, 0x525252, 0x252525, 0x000000], t),
        "ylorrd" => steps(&[0xffffcc, 0xffeda0, 0xfed976, 0xfeb24c, 0xfd8d3c, 0xfc4e2a, 0xe31a1c, 0xbd0026, 0x800026], t),
        "ylgnbu" => steps(&[0xffffd9, 0xedf8b1, 0xc7e9b4, 0x7fcdbb, 0x41b6c4, 0x1d91c0, 0x225ea8, 0x253494, 0x081d58], t),
        "rdylbu" => steps(&[0xa50026, 0xd73027, 0xf46d43, 0xfdae61, 0xfee090, 0xffffbf, 0xe0f3f8, 0xabd9e9, 0x74add1, 0x4575b4, 0x313695], t),
        "rdylgn" => steps(&[0xa50026, 0xd73027, 0xf46d43, 0xfdae61, 0xfee08b, 0xffffbf, 0xd9ef8b, 0xa6d96a, 0x66bd63, 0x1a9850, 0x006837], t),
        "piyg" => steps(&[0x8e0152, 0xc51b7d, 0xde77ae, 0xf1b6da, 0xfde0ef, 0xf7f7f7, 0xe6f5d0, 0xb8e186, 0x7fbc41, 0x4d9221, 0x276419], t),
        "prgn" => steps(&[0x40004b, 0x762a83, 0x9970ab, 0xc2a5cf, 0xe7d4e8, 0xf7f7f7, 0xd9f0d3, 0xa6dba0, 0x5aae61, 0x1b7837, 0x00441b], t),
        "brbg" => steps(&[0x543005, 0x8c510a, 0xbf812d, 0xdfc27d, 0xf6e8c3, 0xf5f5f5, 0xc7eae5, 0x80cdc1, 0x35978f, 0x01665e, 0x003c30], t),
        "seismic" => piecewise(&[(0.0, [0.0, 0.0, 0.3]), (0.25, [0.0, 0.0, 1.0]), (0.5, [1.0, 1.0, 1.0]), (0.75, [1.0, 0.0, 0.0]), (1.0, [0.5, 0.0, 0.0])], t),
        "rainbow" => [(2.0 * t - 0.5).abs().min(1.0), (std::f32::consts::PI * t).sin(), (std::f32::consts::FRAC_PI_2 * t).cos()],
        "hsv" => hsl(t * 360.0 * 0.999, 1.0, 0.5),
        "autumn" => [1.0, t, 0.0],
        "spring" => [1.0, t, 1.0 - t],
        "summer" => [t, 0.5 + t / 2.0, 0.4],
        "winter" => [0.0, t, 1.0 - t / 2.0],
        "afmhot" => [(2.0 * t).clamp(0.0, 1.0), (2.0 * t - 0.5).clamp(0.0, 1.0), (2.0 * t - 1.0).clamp(0.0, 1.0)],
        "gist_heat" => [(1.5 * t).clamp(0.0, 1.0), (2.0 * t - 1.0).clamp(0.0, 1.0), (4.0 * t - 3.0).clamp(0.0, 1.0)],
        "ocean" => [(3.0 * t - 2.0).clamp(0.0, 1.0), ((3.0 * t - 1.0) / 2.0).abs().min(1.0), t],
        "terrain" => piecewise(
            &[(0.0, [0.2, 0.2, 0.6]), (0.15, [0.0, 0.6, 1.0]), (0.25, [0.0, 0.8, 0.4]), (0.5, [1.0, 1.0, 0.6]), (0.75, [0.5, 0.36, 0.33]), (1.0, [1.0, 1.0, 1.0])],
            t,
        ),
        "set1" => qualitative(SET1, t),
        "set2" => qualitative(SET2, t),
        "set3" => qualitative(SET3, t),
        "paired" => qualitative(PAIRED, t),
        "dark2" => qualitative(DARK2, t),
        "pastel1" => qualitative(PASTEL1, t),
        "accent" => qualitative(ACCENT, t),
        _ => sample_basic(&lower, t),
    }
}

fn sample_basic(name: &str, t: f32) -> [f32; 3] {
    match name {
        "gray" | "grey" | "greys" => [t, t, t],
        "viridis" => poly(&VIRIDIS, t),
        "plasma" => poly(&PLASMA, t),
        "inferno" => poly(&INFERNO, t),
        "magma" => poly(&MAGMA, t),
        "turbo" => turbo(t),
        "jet" => piecewise(
            &[(0.0, [0.0, 0.0, 0.5]), (0.11, [0.0, 0.0, 1.0]), (0.125, [0.0, 0.0, 1.0]), (0.34, [0.0, 0.86, 1.0]),
              (0.35, [0.0, 0.9, 0.97]), (0.64, [1.0, 1.0, 0.0]), (0.66, [1.0, 0.95, 0.0]), (0.89, [1.0, 0.0, 0.0]),
              (1.0, [0.5, 0.0, 0.0])],
            t,
        ),
        "hot" => piecewise(&[(0.0, [0.04, 0.0, 0.0]), (0.365, [1.0, 0.0, 0.0]), (0.746, [1.0, 1.0, 0.0]), (1.0, [1.0, 1.0, 1.0])], t),
        "cool" => [t, 1.0 - t, 1.0],
        "coolwarm" => piecewise(
            &[(0.0, [0.230, 0.299, 0.754]), (0.25, [0.552, 0.690, 0.996]), (0.5, [0.866, 0.866, 0.866]),
              (0.75, [0.958, 0.604, 0.482]), (1.0, [0.706, 0.016, 0.150])],
            t,
        ),
        "bwr" => piecewise(&[(0.0, [0.0, 0.0, 1.0]), (0.5, [1.0, 1.0, 1.0]), (1.0, [1.0, 0.0, 0.0])], t),
        "RdBu" | "rdbu" => piecewise(
            &[(0.0, hex(0x67001f)), (0.25, hex(0xd6604d)), (0.5, hex(0xf7f7f7)), (0.75, hex(0x4393c3)), (1.0, hex(0x053061))],
            t,
        ),
        "spectral" => piecewise(
            &[(0.0, hex(0x9e0142)), (0.2, hex(0xf46d43)), (0.4, hex(0xfee08b)), (0.6, hex(0xe6f598)), (0.8, hex(0x66c2a5)), (1.0, hex(0x5e4fa2))],
            t,
        ),
        "bone" => piecewise(&[(0.0, [0.0, 0.0, 0.0]), (0.375, [0.32, 0.32, 0.44]), (0.75, [0.65, 0.78, 0.78]), (1.0, [1.0, 1.0, 1.0])], t),
        "copper" => [(1.25 * t).min(1.0), 0.78 * t, 0.5 * t],
        "red" => [t, 0.0, 0.0],
        "green" => [0.0, t, 0.0],
        "blue" => [0.0, 0.0, t],
        "tab10" => hex(TAB10[((t * 10.0) as usize).min(9)]),
        "tab20" => hex(TAB20[((t * 20.0) as usize).min(19)]),
        _ => poly(&VIRIDIS, t),
    }
}

/// 256-entry RGBA lookup table.
pub fn lut(name: &str, reverse: bool) -> Vec<[u8; 4]> {
    (0..256)
        .map(|i| {
            let t = i as f32 / 255.0;
            let c = sample(name, if reverse { 1.0 - t } else { t });
            [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8, 255]
        })
        .collect()
}
