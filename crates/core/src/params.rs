//! Layer parameters: the keys of the Python API (`TractViewer.add(path, **params)`), of the
//! command line (`path:key=val,key=val`) and of scene files (JSON), in one place.

use crate::json::Json;
use std::path::PathBuf;

/// Parameters of one layer. `None` everywhere: the defaults of the viewer.
#[derive(Clone, Debug, Default)]
pub struct LayerParams {
    pub name: Option<String>,
    pub visible: Option<bool>,
    pub cmap: Option<String>,
    pub clim: Option<(f32, f32)>,
    pub opacity: Option<f32>,
    pub color: Option<[f32; 3]>,
    pub display_array: Option<String>,
    /// "int" | "float": cast of the displayed array (int: values rounded).
    pub cast: Option<String>,
    /// Keep only the cells (streamlines, triangles) with a value of the array in [min, max].
    pub threshold: Option<(String, f32, f32)>,
    /// "surface" | "wireframe" | "points" | "envelope".
    pub style: Option<String>,
    pub line_width: Option<f32>,
    pub point_size: Option<f32>,
    pub points_as_spheres: Option<bool>,
    pub show_edges: Option<bool>,
    pub edge_color: Option<[f32; 3]>,
    /// Contour: outline of streamlines, edges of meshes (Some(color) when enabled).
    pub contour: Option<[f32; 3]>,
    pub contour_width: Option<f32>,
    pub ambient: Option<f32>,
    pub diffuse: Option<f32>,
    pub specular: Option<f32>,
    /// Title of the color bar / legend.
    pub legend: Option<String>,
    pub scalar_bar: Option<bool>,
    pub categorical_legend: Option<bool>,
    pub categorical_max_values: Option<usize>,
    /// Explicit categorical values: the i-th value gets the i-th color of the colormap.
    pub unique_values: Option<Vec<f32>>,
    /// Envelope (style = envelope): voxel size (mm) and smoothing iterations.
    pub envelope_voxel_size: Option<f32>,
    pub envelope_smooth: Option<usize>,
    // volumes
    /// Isosurface of a volume (marching_cubes), at `iso`, smoothed `smooth` times.
    pub marching_cubes: Option<bool>,
    pub iso: Option<f32>,
    pub smooth: Option<usize>,
    pub segmentation: Option<bool>,
    /// Glyphs restricted to the voxels of this tractogram layer (*Project on tract*).
    pub project_on: Option<String>,
    /// Glyphs: show in 2D, in 3D, size.
    pub glyphs: Option<bool>,
    pub glyphs_3d: Option<bool>,
    pub glyph_scale: Option<f32>,
    /// "mip" | "composite": volume rendering in the 3D view.
    pub volume_render: Option<String>,
    // loading
    pub model: Option<String>,
    pub max_points: Option<usize>,
    /// "lps": the file's coordinates are LPS (flip x and y).
    pub coord: Option<String>,
}

/// Keys accepted (canonical names; aliases are resolved by `canonical`).
pub const KEYS: &[&str] = &[
    "name", "visible", "cmap", "clim", "opacity", "color", "display_array", "type", "threshold", "style",
    "line_width", "point_size", "points_as_spheres", "show_edges", "edge_color", "contour", "contour_width",
    "ambient", "diffuse", "specular", "legend", "scalar_bar", "scalar_bar_args", "categorical_legend",
    "categorical_max_values", "unique_values", "envelope_voxel_size", "envelope_smooth", "marching_cubes",
    "iso", "smooth", "segmentation", "project_on", "glyphs", "glyphs_3d", "glyph_scale", "volume_render", "model", "max_points", "coord_system",
];

fn canonical(k: &str) -> &str {
    match k {
        "colormap" => "cmap",
        "array" | "scalars" => "display_array",
        "coord" => "coord_system",
        "show_scalar_bar" => "scalar_bar",
        "enveloppe_voxel_size" => "envelope_voxel_size",
        "enveloppe_smooth" => "envelope_smooth",
        k => k,
    }
}

/// Named colors (matplotlib / CSS basics).
pub fn parse_color(v: &Json) -> Option<[f32; 3]> {
    if let Json::Arr(a) = v {
        let n: Vec<f32> = a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
        if n.len() >= 3 {
            let m = if n[..3].iter().any(|&x| x > 1.0) { 255.0 } else { 1.0 };
            return Some([n[0] / m, n[1] / m, n[2] / m]);
        }
        return None;
    }
    let s = v.as_str()?.trim();
    if let Some(h) = s.strip_prefix('#') {
        let h = if h.len() == 3 { h.chars().flat_map(|c| [c, c]).collect() } else { h.to_string() };
        let x = u32::from_str_radix(&h[..6.min(h.len())], 16).ok()?;
        return Some([((x >> 16) & 255) as f32 / 255.0, ((x >> 8) & 255) as f32 / 255.0, (x & 255) as f32 / 255.0]);
    }
    if s.starts_with('(') || s.starts_with('[') {
        let n: Vec<Json> = s.trim_matches(|c| "()[]".contains(c)).split(',').filter_map(|x| x.trim().parse::<f64>().ok()).map(Json::Num).collect();
        return parse_color(&Json::Arr(n));
    }
    let rgb: [u8; 3] = match s.to_ascii_lowercase().replace([' ', '_'], "").as_str() {
        "white" | "w" => [255, 255, 255],
        "black" | "k" => [0, 0, 0],
        "red" | "r" => [230, 38, 38],
        "green" | "g" => [51, 191, 77],
        "blue" | "b" => [51, 102, 242],
        "yellow" | "y" => [242, 217, 51],
        "orange" => [255, 140, 26],
        "purple" => [153, 77, 204],
        "cyan" | "c" => [51, 217, 230],
        "magenta" | "m" => [230, 51, 204],
        "gray" | "grey" => [153, 153, 153],
        "lightgray" | "lightgrey" => [211, 211, 211],
        "darkgray" | "darkgrey" => [90, 90, 90],
        "brown" => [150, 85, 40],
        "pink" => [255, 150, 190],
        "lime" => [0, 255, 0],
        "navy" => [0, 0, 128],
        "teal" => [0, 128, 128],
        "olive" => [128, 128, 0],
        "maroon" => [128, 0, 0],
        "gold" => [255, 215, 0],
        "silver" => [192, 192, 192],
        "beige" => [245, 245, 220],
        "salmon" => [250, 128, 114],
        "coral" => [255, 127, 80],
        "turquoise" => [64, 224, 208],
        "violet" => [238, 130, 238],
        "indigo" => [75, 0, 130],
        "tan" => [210, 180, 140],
        "khaki" => [240, 230, 140],
        "crimson" => [220, 20, 60],
        "tomato" => [255, 99, 71],
        "steelblue" => [70, 130, 180],
        "skyblue" => [135, 206, 235],
        "forestgreen" => [34, 139, 34],
        "darkred" => [139, 0, 0],
        "darkblue" => [0, 0, 139],
        "darkgreen" => [0, 100, 0],
        "lightblue" => [173, 216, 230],
        "lightgreen" => [144, 238, 144],
        "ivory" => [255, 255, 240],
        _ => return None,
    };
    Some(rgb.map(|c| c as f32 / 255.0))
}

fn num(v: &Json) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

fn boolean(v: &Json) -> Option<bool> {
    match v {
        Json::Bool(b) => Some(*b),
        Json::Num(n) => Some(*n != 0.0),
        Json::Str(s) => match s.to_ascii_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => Some(true),
            "false" | "no" | "off" | "0" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn pair(v: &Json) -> Option<(f32, f32)> {
    let n: Vec<f32> = match v {
        Json::Arr(a) => a.iter().filter_map(num).collect(),
        Json::Str(s) => s.trim_matches(|c| "()[]".contains(c)).split([',', ':', ';']).filter_map(|x| x.trim().parse().ok()).collect(),
        _ => vec![],
    };
    (n.len() == 2).then(|| (n[0], n[1]))
}

impl LayerParams {
    /// From a JSON object (Python keyword arguments, scene files). Unknown keys are reported in
    /// the returned warnings, bad values are errors.
    pub fn from_json(o: &Json) -> Result<(Self, Vec<String>), String> {
        let mut p = LayerParams::default();
        let mut warnings = Vec::new();
        let Json::Obj(m) = o else { return Err("parameters: expected an object".into()) };
        for (k, v) in m {
            if matches!(v, Json::Null) {
                continue;
            }
            let key = canonical(k);
            let bad = || format!("bad {key} {v}");
            match key {
                "path" => {}
                "name" => p.name = Some(v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())),
                "visible" => p.visible = Some(boolean(v).ok_or_else(bad)?),
                "cmap" => {
                    p.cmap = Some(match v {
                        Json::Str(s) => s.clone(),
                        // list of colors: not supported, first color as solid color
                        Json::Arr(a) => {
                            p.color = a.first().and_then(parse_color);
                            continue;
                        }
                        _ => return Err(bad()),
                    })
                }
                "clim" => p.clim = Some(pair(v).ok_or_else(bad)?),
                "opacity" => match num(v) {
                    Some(o) => p.opacity = Some(o),
                    None => warnings.push(format!("opacity {v}: only numbers are supported (ignored)")),
                },
                "color" => p.color = Some(parse_color(v).ok_or_else(bad)?),
                "display_array" => p.display_array = v.as_str().map(str::to_string),
                "type" => p.cast = v.as_str().map(str::to_string),
                "threshold" => {
                    // ("array", (min, max)), ("array", min, max), "array,min,max", "array;min;max"
                    let parts: Vec<Json> = match v {
                        Json::Arr(a) => a.iter().flat_map(|x| if let Json::Arr(b) = x { b.clone() } else { vec![x.clone()] }).collect(),
                        Json::Str(s) => s.trim_matches(|c| "()[]".contains(c)).split([',', ';']).map(|x| Json::Str(x.trim().to_string())).collect(),
                        _ => vec![],
                    };
                    let (Some(name), Some(lo), Some(hi)) = (parts.first().and_then(Json::as_str), parts.get(1).and_then(num), parts.get(2).and_then(num)) else {
                        return Err(format!("bad threshold {v} (expected (array, (min, max)))"));
                    };
                    p.threshold = Some((name.to_string(), lo, hi));
                }
                "style" => {
                    let s = v.as_str().ok_or_else(bad)?.to_ascii_lowercase();
                    let s = if s == "enveloppe" { "envelope".to_string() } else { s };
                    if !["surface", "wireframe", "points", "envelope"].contains(&s.as_str()) {
                        return Err(format!("style {s:?}: expected surface, wireframe, points or envelope"));
                    }
                    p.style = Some(s);
                }
                "line_width" => p.line_width = Some(num(v).ok_or_else(bad)?),
                "point_size" => p.point_size = Some(num(v).ok_or_else(bad)?),
                "points_as_spheres" => p.points_as_spheres = Some(boolean(v).ok_or_else(bad)?),
                "show_edges" => p.show_edges = Some(boolean(v).ok_or_else(bad)?),
                "edge_color" => p.edge_color = Some(parse_color(v).ok_or_else(bad)?),
                "contour" => {
                    p.contour = match boolean(v) {
                        Some(true) => Some([0.0, 0.0, 0.0]),
                        Some(false) => None,
                        None => Some(parse_color(v).ok_or_else(bad)?),
                    }
                }
                "contour_width" => p.contour_width = Some(num(v).ok_or_else(bad)?),
                "ambient" => p.ambient = Some(num(v).ok_or_else(bad)?),
                "diffuse" => p.diffuse = Some(num(v).ok_or_else(bad)?),
                "specular" => p.specular = Some(num(v).ok_or_else(bad)?),
                "legend" => p.legend = v.as_str().map(str::to_string),
                "scalar_bar" => p.scalar_bar = Some(boolean(v).ok_or_else(bad)?),
                "scalar_bar_args" => {
                    if let Some(t) = v.str("title") {
                        p.legend = Some(t.to_string());
                    }
                }
                "categorical_legend" => p.categorical_legend = boolean(v),
                "categorical_max_values" => p.categorical_max_values = num(v).map(|x| x as usize),
                "unique_values" => {
                    let a = v.as_array().ok_or_else(bad)?;
                    p.unique_values = Some(a.iter().filter_map(num).collect());
                }
                "envelope_voxel_size" => p.envelope_voxel_size = Some(num(v).ok_or_else(bad)?),
                "envelope_smooth" => p.envelope_smooth = Some(num(v).ok_or_else(bad)? as usize),
                "marching_cubes" => p.marching_cubes = Some(boolean(v).ok_or_else(bad)?),
                "iso" => p.iso = Some(num(v).ok_or_else(bad)?),
                "smooth" => p.smooth = Some(num(v).ok_or_else(bad)? as usize),
                "segmentation" => p.segmentation = boolean(v),
                "project_on" => p.project_on = Some(v.as_str().ok_or_else(bad)?.to_string()),
                "glyphs" => p.glyphs = Some(boolean(v).ok_or_else(bad)?),
                "glyphs_3d" => p.glyphs_3d = Some(boolean(v).ok_or_else(bad)?),
                "glyph_scale" => p.glyph_scale = Some(num(v).ok_or_else(bad)? as f32),
                "volume_render" => {
                    p.volume_render = match v {
                        Json::Bool(false) => None,
                        Json::Bool(true) => Some("mip".into()),
                        Json::Str(s) if ["mip", "composite"].contains(&s.as_str()) => Some(s.clone()),
                        _ => return Err(format!("volume_render {v}: expected mip or composite")),
                    }
                }
                "model" => p.model = v.as_str().map(str::to_string),
                "max_points" => {
                    p.max_points = match v {
                        Json::Str(s) if s == "auto" => None,
                        _ => Some(num(v).ok_or_else(bad)? as usize),
                    }
                }
                "coord_system" => p.coord = v.as_str().map(str::to_ascii_lowercase),
                other => {
                    let hint = KEYS.iter().find(|k| similar(k, other)).map(|k| format!(" Did you mean '{k}'?")).unwrap_or_default();
                    warnings.push(format!("unknown parameter '{other}' ignored.{hint}"));
                }
            }
        }
        Ok((p, warnings))
    }
}

impl LayerParams {
    /// Whether automatic categorical coloring may apply (not with a label map colormap or
    /// segmentation handled elsewhere).
    pub fn discrete_ok(&self) -> bool {
        self.cmap.as_deref() != Some("labels") && self.segmentation.is_none() && self.volume_render.is_none()
    }
}

/// Close spellings (one edit, or one is a prefix of the other).
fn similar(a: &str, b: &str) -> bool {
    if a.len().abs_diff(b.len()) > 2 {
        return false;
    }
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = (0..=b.len()).collect::<Vec<_>>();
    for i in 1..=a.len() {
        let mut prev = d[0];
        d[0] = i;
        for j in 1..=b.len() {
            let cur = d[j];
            d[j] = (d[j] + 1).min(d[j - 1] + 1).min(prev + (a[i - 1] != b[j - 1]) as usize);
            prev = cur;
        }
    }
    d[b.len()] <= 2
}

/// A command line value as JSON: booleans, numbers, tuples `(a,b)`, otherwise a string.
pub fn cli_value(v: &str) -> Json {
    let v = v.trim();
    match v.to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" => return Json::Bool(true),
        "false" | "no" | "off" => return Json::Bool(false),
        "none" | "null" => return Json::Null,
        _ => {}
    }
    if let Ok(n) = v.parse::<f64>() {
        return Json::Num(n);
    }
    if (v.starts_with('(') && v.ends_with(')')) || (v.starts_with('[') && v.ends_with(']')) {
        return Json::Arr(split_top(&v[1..v.len() - 1]).into_iter().map(|x| cli_value(&x)).collect());
    }
    Json::Str(v.trim_matches(|c| c == '"' || c == '\'').to_string())
}

/// Split on commas outside parentheses, brackets and quotes.
fn split_top(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth, mut quote) = (Vec::new(), String::new(), 0i32, None);
    for c in s.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (None, '\'' | '"') => quote = Some(c),
            (None, '(' | '[' | '{') => depth += 1,
            (None, ')' | ']' | '}') => depth -= 1,
            (None, ',') if depth == 0 => {
                out.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// "path:key=val,key=val" → (path, parameters as a JSON object). Paths may contain ':' (Windows
/// drives): parameters start at the first ':' followed by `key=`.
pub fn parse_spec(arg: &str) -> (PathBuf, Json) {
    let mut obj = std::collections::BTreeMap::new();
    // the first ':' followed by `key=` (not a drive letter, not inside a value like clim=0:3)
    let looks_like_params = |s: &str| {
        let key: String = s.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        !key.is_empty() && s[key.len()..].starts_with('=')
    };
    let split = if PathBuf::from(arg).exists() { None } else { arg.match_indices(':').map(|(i, _)| i).find(|&i| looks_like_params(&arg[i + 1..])) };
    let (path, params) = match split {
        Some(i) => (&arg[..i], Some(&arg[i + 1..])),
        None => (arg, None),
    };
    if let Some(params) = params {
        for kv in split_top(params) {
            let kv = kv.trim();
            if kv.is_empty() {
                continue;
            }
            let (k, v) = match kv.split_once('=') {
                Some((k, v)) => (k.trim(), cli_value(v)),
                None => (kv, Json::Bool(true)),
            };
            // clim=a:b, threshold=array;min;max
            let v = match (k, &v) {
                ("clim", Json::Str(s)) if s.contains(':') => Json::Arr(s.split(':').filter_map(|x| x.trim().parse().ok()).map(Json::Num).collect()),
                _ => v,
            };
            obj.insert(k.to_string(), v);
        }
    }
    (PathBuf::from(path), Json::Obj(obj))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spec() {
        let (p, j) = parse_spec("a.tck:cmap=plasma,clim=(1,2),color=#ff0000,opacity=0.5,threshold=(fa,0.2,0.8),show_edges=yes");
        assert_eq!(p, PathBuf::from("a.tck"));
        let (f, w) = LayerParams::from_json(&j).unwrap();
        assert!(w.is_empty());
        assert_eq!(f.cmap.as_deref(), Some("plasma"));
        assert_eq!(f.clim, Some((1.0, 2.0)));
        assert_eq!(f.color, Some([1.0, 0.0, 0.0]));
        assert_eq!(f.threshold, Some(("fa".into(), 0.2, 0.8)));
        assert_eq!(f.show_edges, Some(true));
        let (_, j) = parse_spec("b.vtk:clim=0:3,threshold=len;10;20,colr=red");
        let (f, w) = LayerParams::from_json(&j).unwrap();
        assert_eq!(f.clim, Some((0.0, 3.0)));
        assert_eq!(f.threshold, Some(("len".into(), 10.0, 20.0)));
        assert!(w[0].contains("Did you mean 'color'"));
        let (p, _) = parse_spec("C:\\data\\x.nii.gz");
        assert_eq!(p, PathBuf::from("C:\\data\\x.nii.gz"));
        let j = Json::parse(r#"{"threshold":["fa",[0.1,0.5]],"contour":"red","unique_values":[1,2,3]}"#).unwrap();
        let (f, _) = LayerParams::from_json(&j).unwrap();
        assert_eq!(f.threshold, Some(("fa".into(), 0.1, 0.5)));
        assert!(f.contour.is_some());
        assert_eq!(f.unique_values, Some(vec![1.0, 2.0, 3.0]));
    }
}
