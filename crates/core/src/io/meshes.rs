//! Surface mesh formats: STL (ascii / binary), PLY (ascii / binary), Wavefront OBJ, OFF and
//! GIfTI surfaces (.gii, .surf.gii). Polygons are split into triangles (fans); PLY vertex
//! properties other than the position become point arrays, and red / green / blue the colors.

use super::Result;
use crate::data::{Array, Mesh};

fn mesh(points: Vec<[f32; 3]>, polys: Vec<Vec<u32>>) -> Result<Mesh> {
    let n = points.len() as u32;
    let mut m = Mesh { points, ..Default::default() };
    for (c, p) in polys.iter().enumerate() {
        if p.iter().any(|&i| i >= n) {
            return Err(format!("face {c}: vertex index out of range"));
        }
        for k in 1..p.len().saturating_sub(1) {
            m.triangles.push([p[0], p[k], p[k + 1]]);
            m.tri_cell.push(c as u32);
        }
    }
    Ok(m)
}

// ------------------------------------------------------------------------------------ STL

pub fn stl(b: &[u8]) -> Result<Mesh> {
    // binary: 80-byte header, u32 count, 50 bytes per triangle (some binary files start with "solid")
    if b.len() >= 84 {
        let n = u32::from_le_bytes(b[80..84].try_into().unwrap()) as usize;
        if 84 + n * 50 == b.len() {
            let mut pts = Vec::with_capacity(n * 3);
            for t in 0..n {
                let o = 84 + t * 50 + 12;
                for v in 0..3 {
                    let f = |k: usize| f32::from_le_bytes(b[o + v * 12 + k * 4..o + v * 12 + k * 4 + 4].try_into().unwrap());
                    pts.push([f(0), f(1), f(2)]);
                }
            }
            return Ok(weld(pts));
        }
    }
    let text = std::str::from_utf8(b).map_err(|_| "STL: neither binary nor text")?;
    let mut pts = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some("vertex") {
            let v: Vec<f32> = it.filter_map(|x| x.parse().ok()).collect();
            if v.len() != 3 {
                return Err("STL: bad vertex".into());
            }
            pts.push([v[0], v[1], v[2]]);
        }
    }
    if pts.is_empty() || pts.len() % 3 != 0 {
        return Err("STL: no triangles".into());
    }
    Ok(weld(pts))
}

/// Triangle soup → indexed mesh, merging identical vertices (smooth normals).
fn weld(pts: Vec<[f32; 3]>) -> Mesh {
    let mut index = std::collections::HashMap::new();
    let mut points = Vec::new();
    let mut ids = Vec::with_capacity(pts.len());
    for p in pts {
        let key = p.map(f32::to_bits);
        let id = *index.entry(key).or_insert_with(|| {
            points.push(p);
            points.len() as u32 - 1
        });
        ids.push(id);
    }
    let polys = ids.chunks(3).map(|c| c.to_vec()).collect();
    mesh(points, polys).expect("indices from welding")
}

// ------------------------------------------------------------------------------------ OBJ / OFF

pub fn obj(text: &str) -> Result<Mesh> {
    let mut points = Vec::new();
    let mut polys = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let v: Vec<f32> = it.take(3).filter_map(|x| x.parse().ok()).collect();
                if v.len() != 3 {
                    return Err("OBJ: bad vertex".into());
                }
                points.push([v[0], v[1], v[2]]);
            }
            Some("f") => {
                let n = points.len() as i64;
                let face: Option<Vec<u32>> = it
                    .map(|tok| {
                        let i: i64 = tok.split('/').next()?.parse().ok()?;
                        let i = if i < 0 { n + i } else { i - 1 }; // 1-based, negative: relative
                        (i >= 0).then_some(i as u32)
                    })
                    .collect();
                polys.push(face.ok_or("OBJ: bad face")?);
            }
            _ => {}
        }
    }
    if polys.is_empty() {
        return Err("OBJ: no faces".into());
    }
    mesh(points, polys)
}

pub fn off(text: &str) -> Result<Mesh> {
    let mut toks = text.lines().map(|l| l.split('#').next().unwrap_or("")).flat_map(str::split_whitespace);
    let head = toks.next().ok_or("OFF: empty")?;
    let first = if head.ends_with("OFF") { toks.next().ok_or("OFF: no counts")? } else { head };
    let nv: usize = first.parse().map_err(|_| "OFF: bad counts")?;
    let nf: usize = toks.next().and_then(|x| x.parse().ok()).ok_or("OFF: bad counts")?;
    let _ne = toks.next();
    let mut num = || -> Result<f64> { toks.next().and_then(|x| x.parse().ok()).ok_or_else(|| "OFF: truncated".to_string()) };
    let mut points = Vec::with_capacity(nv);
    for _ in 0..nv {
        points.push([num()? as f32, num()? as f32, num()? as f32]);
    }
    let mut polys = Vec::with_capacity(nf);
    for _ in 0..nf {
        let k = num()? as usize;
        let mut f = Vec::with_capacity(k);
        for _ in 0..k {
            f.push(num()? as u32);
        }
        polys.push(f);
        // optional face color: ignored (the rest of the line is skipped by the counts)
    }
    mesh(points, polys)
}

// ------------------------------------------------------------------------------------ PLY

#[derive(Clone, Copy)]
enum Ty {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

fn ty(s: &str) -> Result<Ty> {
    Ok(match s {
        "char" | "int8" => Ty::I8,
        "uchar" | "uint8" => Ty::U8,
        "short" | "int16" => Ty::I16,
        "ushort" | "uint16" => Ty::U16,
        "int" | "int32" => Ty::I32,
        "uint" | "uint32" => Ty::U32,
        "float" | "float32" => Ty::F32,
        "double" | "float64" => Ty::F64,
        _ => return Err(format!("PLY: type {s}")),
    })
}

fn size(t: Ty) -> usize {
    match t {
        Ty::I8 | Ty::U8 => 1,
        Ty::I16 | Ty::U16 => 2,
        Ty::I32 | Ty::U32 | Ty::F32 => 4,
        Ty::F64 => 8,
    }
}

struct Prop {
    name: String,
    ty: Ty,
    /// List property: type of the count.
    list: Option<Ty>,
}

struct Elem {
    name: String,
    count: usize,
    props: Vec<Prop>,
}

/// Reads PLY values, ascii or binary.
struct Reader<'a> {
    b: &'a [u8],
    i: usize,
    fmt: u8, // 0 ascii, 1 little endian, 2 big endian
}

impl Reader<'_> {
    fn val(&mut self, t: Ty) -> Result<f64> {
        if self.fmt == 0 {
            while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
            let s = self.i;
            while self.i < self.b.len() && !self.b[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
            return std::str::from_utf8(&self.b[s..self.i]).ok().and_then(|x| x.parse().ok()).ok_or_else(|| "PLY: bad value".to_string());
        }
        let n = size(t);
        let raw = self.b.get(self.i..self.i + n).ok_or("PLY: truncated")?;
        self.i += n;
        let mut a = [0u8; 8];
        a[..n].copy_from_slice(raw);
        if self.fmt == 2 {
            a[..n].reverse();
        }
        Ok(match t {
            Ty::I8 => a[0] as i8 as f64,
            Ty::U8 => a[0] as f64,
            Ty::I16 => i16::from_le_bytes([a[0], a[1]]) as f64,
            Ty::U16 => u16::from_le_bytes([a[0], a[1]]) as f64,
            Ty::I32 => i32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
            Ty::U32 => u32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
            Ty::F32 => f32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
            Ty::F64 => f64::from_le_bytes(a),
        })
    }
}

pub fn ply(b: &[u8]) -> Result<Mesh> {
    let end = b.windows(10).position(|w| w == b"end_header").ok_or("PLY: no end_header")?;
    let header = std::str::from_utf8(&b[..end]).map_err(|_| "PLY: bad header")?;
    let mut body = end + 10;
    while body < b.len() && b[body] != b'\n' {
        body += 1;
    }
    body += 1;
    let mut fmt = 0;
    let mut elems: Vec<Elem> = Vec::new();
    for line in header.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", f, ..] => {
                fmt = match *f {
                    "ascii" => 0,
                    "binary_little_endian" => 1,
                    "binary_big_endian" => 2,
                    _ => return Err(format!("PLY: format {f}")),
                }
            }
            ["element", name, count] => elems.push(Elem { name: name.to_string(), count: count.parse().map_err(|_| "PLY: bad count")?, props: vec![] }),
            ["property", "list", ct, t, name] => elems.last_mut().ok_or("PLY: property outside an element")?.props.push(Prop { name: name.to_string(), ty: ty(t)?, list: Some(ty(ct)?) }),
            ["property", t, name] => elems.last_mut().ok_or("PLY: property outside an element")?.props.push(Prop { name: name.to_string(), ty: ty(t)?, list: None }),
            _ => {}
        }
    }
    let mut r = Reader { b, i: body, fmt };
    let mut points = Vec::new();
    let mut polys = Vec::new();
    let mut extra: Vec<Array> = Vec::new();
    let mut rgb: Option<Vec<[f32; 3]>> = None;
    for e in &elems {
        let is_vertex = e.name == "vertex";
        let is_face = e.name == "face";
        let pos: Vec<Option<usize>> = ["x", "y", "z"].iter().map(|n| e.props.iter().position(|p| p.name == *n)).collect();
        let col: Vec<Option<usize>> = ["red", "green", "blue"].iter().map(|n| e.props.iter().position(|p| p.name == *n)).collect();
        let has_rgb = is_vertex && col.iter().all(Option::is_some);
        let scalar_props: Vec<usize> = (0..e.props.len())
            .filter(|&k| is_vertex && e.props[k].list.is_none() && !pos.contains(&Some(k)) && !(has_rgb && col.contains(&Some(k))))
            .collect();
        if is_vertex {
            extra = scalar_props.iter().map(|&k| Array::new(e.props[k].name.clone(), 1, Vec::with_capacity(e.count))).collect();
            if has_rgb {
                rgb = Some(Vec::with_capacity(e.count));
            }
        }
        let mut vals = vec![0f64; e.props.len()];
        for _ in 0..e.count {
            let mut face = None;
            for (k, p) in e.props.iter().enumerate() {
                match p.list {
                    Some(ct) => {
                        let n = r.val(ct)? as usize;
                        let mut l = Vec::with_capacity(n);
                        for _ in 0..n {
                            l.push(r.val(p.ty)? as u32);
                        }
                        if is_face && (p.name == "vertex_indices" || p.name == "vertex_index") {
                            face = Some(l);
                        }
                    }
                    None => vals[k] = r.val(p.ty)?,
                }
            }
            if is_vertex {
                let g = |o: Option<usize>| o.map(|k| vals[k] as f32).unwrap_or(0.0);
                points.push([g(pos[0]), g(pos[1]), g(pos[2])]);
                for (a, &k) in extra.iter_mut().zip(&scalar_props) {
                    a.data.push(vals[k] as f32);
                }
                if let Some(c) = rgb.as_mut() {
                    let s = if matches!(e.props[col[0].unwrap()].ty, Ty::F32 | Ty::F64) { 1.0 } else { 255.0 };
                    c.push([g(col[0]) / s, g(col[1]) / s, g(col[2]) / s]);
                }
            }
            if let Some(f) = face {
                polys.push(f);
            }
        }
    }
    if points.is_empty() {
        return Err("PLY: no vertices".into());
    }
    let mut m = mesh(points, polys)?;
    m.point_arrays = extra;
    m.rgb = rgb;
    Ok(m)
}

// ------------------------------------------------------------------------------------ GIfTI

pub fn gifti(text: &str) -> Result<Mesh> {
    let root = super::xml::parse(text)?;
    let gifti = if root.name == "GIFTI" { &root } else { root.child("GIFTI").ok_or("GIfTI: no GIFTI element")? };
    let mut points: Option<Vec<[f32; 3]>> = None;
    let mut tris: Option<Vec<u32>> = None;
    let mut arrays = Vec::new();
    for (k, da) in gifti.children_named("DataArray").enumerate() {
        let intent = da.attr("Intent").unwrap_or("");
        let dtype = da.attr("DataType").unwrap_or("NIFTI_TYPE_FLOAT32");
        let enc = da.attr("Encoding").unwrap_or("ASCII");
        let big = da.attr("Endian").is_some_and(|e| e.contains("Big"));
        let data = da.child("Data").map(|d| d.text.trim()).unwrap_or("");
        let vals: Vec<f64> = match enc {
            "ASCII" => data.split_whitespace().filter_map(|x| x.parse().ok()).collect(),
            "Base64Binary" | "GZipBase64Binary" => {
                let mut raw = super::base64_decode(data.as_bytes())?;
                if enc.starts_with("GZip") {
                    let mut out = Vec::new();
                    std::io::Read::read_to_end(&mut flate2::read::ZlibDecoder::new(&raw[..]), &mut out).map_err(|e| format!("GIfTI: {e}"))?;
                    raw = out;
                }
                let (n, f): (usize, fn([u8; 8]) -> f64) = match dtype {
                    "NIFTI_TYPE_FLOAT32" => (4, |a| f32::from_le_bytes(a[..4].try_into().unwrap()) as f64),
                    "NIFTI_TYPE_INT32" => (4, |a| i32::from_le_bytes(a[..4].try_into().unwrap()) as f64),
                    "NIFTI_TYPE_UINT8" => (1, |a| a[0] as f64),
                    "NIFTI_TYPE_FLOAT64" => (8, f64::from_le_bytes),
                    "NIFTI_TYPE_INT16" => (2, |a| i16::from_le_bytes([a[0], a[1]]) as f64),
                    t => return Err(format!("GIfTI: data type {t}")),
                };
                raw.chunks_exact(n)
                    .map(|c| {
                        let mut a = [0u8; 8];
                        a[..n].copy_from_slice(c);
                        if big {
                            a[..n].reverse();
                        }
                        f(a)
                    })
                    .collect()
            }
            e => return Err(format!("GIfTI: encoding {e} (external files are not supported)")),
        };
        // ArrayIndexingOrder: RowMajorOrder (default) — 2D arrays are rows of 3
        match intent {
            "NIFTI_INTENT_POINTSET" => points = Some(vals.chunks_exact(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect()),
            "NIFTI_INTENT_TRIANGLE" => tris = Some(vals.iter().map(|&v| v as u32).collect()),
            _ => {
                let name = da
                    .child("MetaData")
                    .and_then(|m| m.children_named("MD").find(|md| md.child("Name").is_some_and(|n| n.text.trim() == "Name")))
                    .and_then(|md| md.child("Value"))
                    .map(|v| v.text.trim().to_string())
                    .unwrap_or_else(|| format!("{}_{k}", intent.trim_start_matches("NIFTI_INTENT_").to_ascii_lowercase()));
                arrays.push(Array::new(name, 1, vals.iter().map(|&v| v as f32).collect()));
            }
        }
    }
    let points = points.ok_or("GIfTI: no point set (a data-only .gii needs its surface)")?;
    let polys = tris.unwrap_or_default().chunks_exact(3).map(|c| c.to_vec()).collect();
    let mut m = mesh(points, polys)?;
    let n = m.points.len();
    m.point_arrays = arrays.into_iter().filter(|a| a.data.len() == n).collect();
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats() {
        let o = obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n").unwrap();
        assert_eq!(o.triangles, vec![[0, 1, 2], [0, 2, 3]]);
        let f = off("OFF\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n").unwrap();
        assert_eq!(f.triangles.len(), 2);
        let s = stl(b"solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid\n").unwrap();
        assert_eq!((s.points.len(), s.triangles.len()), (3, 1));
        let p = ply(b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty float thickness\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0 1 255 0 0\n1 0 0 2 0 255 0\n0 1 0 3 0 0 255\n3 0 1 2\n").unwrap();
        assert_eq!(p.triangles, vec![[0, 1, 2]]);
        assert_eq!(p.point_arrays[0].data, vec![1.0, 2.0, 3.0]);
        assert_eq!(p.rgb.as_ref().unwrap()[1], [0.0, 1.0, 0.0]);
        // binary little endian PLY
        let mut b = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n".to_vec();
        for v in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.]] {
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        b.push(3);
        for i in [0i32, 1, 2] {
            b.extend_from_slice(&i.to_le_bytes());
        }
        assert_eq!(ply(&b).unwrap().points[1], [1.0, 0.0, 0.0]);
        let g = gifti(r#"<?xml version="1.0"?><GIFTI><DataArray Intent="NIFTI_INTENT_POINTSET" DataType="NIFTI_TYPE_FLOAT32" Encoding="ASCII" Dimensionality="2" Dim0="3" Dim1="3"><Data>0 0 0 1 0 0 0 1 0</Data></DataArray><DataArray Intent="NIFTI_INTENT_TRIANGLE" DataType="NIFTI_TYPE_INT32" Encoding="ASCII"><Data>0 1 2</Data></DataArray></GIFTI>"#).unwrap();
        assert_eq!(g.triangles, vec![[0, 1, 2]]);
    }
}
