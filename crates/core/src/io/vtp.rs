//! VTK XML PolyData (.vtp): ascii, inline base64 binary and appended (raw or base64)
//! data, optionally zlib-compressed.

use super::vtk::PolyData;
use super::xml::{self, Element};
use super::{DType, Result};
use crate::data::{Array, Data};

struct Ctx<'a> {
    le: bool,
    header64: bool,
    zlib: bool,
    appended: Option<&'a [u8]>,
    appended_b64: bool,
}

pub fn load(bytes: &[u8]) -> Result<Vec<Data>> {
    // Split off the appended block: everything after '_' inside <AppendedData>.
    let (xml_part, appended, appended_b64) = match find(bytes, b"<AppendedData") {
        Some(p) => {
            let tag_end = p + bytes[p..].iter().position(|&c| c == b'>').ok_or("VTP: bad AppendedData")?;
            let tag = String::from_utf8_lossy(&bytes[p..tag_end]).to_string();
            let us = tag_end + bytes[tag_end..].iter().position(|&c| c == b'_').ok_or("VTP: no '_' in AppendedData")?;
            let b64 = tag.contains("base64");
            let mut data = &bytes[us + 1..];
            if let Some(e) = rfind(data, b"</AppendedData>") {
                data = &data[..e];
            }
            (&bytes[..p], Some(data), b64)
        }
        None => (bytes, None, false),
    };
    let text = String::from_utf8_lossy(xml_part);
    let root = xml::parse(&text)?;
    if root.name != "VTKFile" {
        return Err("VTP: root is not VTKFile".into());
    }
    if root.attr("type") != Some("PolyData") {
        return Err(format!("VTP: unsupported type {:?}", root.attr("type")));
    }
    let ctx = Ctx {
        le: root.attr("byte_order") != Some("BigEndian"),
        header64: root.attr("header_type") == Some("UInt64"),
        zlib: root.attr("compressor").map(|c| c.contains("ZLib")).unwrap_or(false),
        appended,
        appended_b64,
    };
    if root.attr("compressor").map(|c| !c.contains("ZLib")).unwrap_or(false) {
        return Err(format!("VTP: unsupported compressor {:?}", root.attr("compressor")));
    }
    let poly = root.child("PolyData").ok_or("VTP: no PolyData")?;
    let mut all: Vec<Data> = Vec::new();
    for piece in poly.children_named("Piece") {
        let mut pd = PolyData::default();
        if let Some(p) = piece.child("Points").and_then(|p| p.child("DataArray")) {
            let (v, nc) = read_array(&ctx, p)?;
            if nc != 3 {
                return Err("VTP: points must have 3 components".into());
            }
            pd.points = v.chunks_exact(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
        }
        for (tag, dst) in [("Verts", 0), ("Lines", 1), ("Polys", 2), ("Strips", 3)] {
            if let Some(e) = piece.child(tag) {
                let cells = read_cells(&ctx, e)?;
                match dst {
                    0 => pd.verts = cells,
                    1 => pd.lines = cells,
                    2 => pd.polys = cells,
                    _ => pd.strips = cells,
                }
            }
        }
        for (tag, pts) in [("PointData", true), ("CellData", false)] {
            if let Some(e) = piece.child(tag) {
                for a in e.children_named("DataArray") {
                    if matches!(a.attr("type"), Some("String")) {
                        continue;
                    }
                    let (v, nc) = read_array(&ctx, a)?;
                    let name = a.attr("Name").unwrap_or("array").to_string();
                    let arr = Array::new(name, nc, v.into_iter().map(|x| x as f32).collect());
                    if pts { pd.point_data.push(arr) } else { pd.cell_data.push(arr) }
                }
            }
        }
        all.extend(pd.into_datasets()?);
    }
    if all.is_empty() {
        return Err("VTP: no piece".into());
    }
    Ok(all)
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}
fn rfind(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).rposition(|w| w == n)
}

fn read_cells(ctx: &Ctx, e: &Element) -> Result<Vec<Vec<u32>>> {
    let mut conn = None;
    let mut offs = None;
    for a in e.children_named("DataArray") {
        match a.attr("Name") {
            Some("connectivity") => conn = Some(read_array(ctx, a)?.0),
            Some("offsets") => offs = Some(read_array(ctx, a)?.0),
            _ => {}
        }
    }
    let (Some(conn), Some(offs)) = (conn, offs) else { return Ok(Vec::new()) };
    let mut cells = Vec::with_capacity(offs.len());
    let mut start = 0usize;
    for &o in &offs {
        let o = o as usize;
        if o > conn.len() || o < start {
            return Err("VTP: bad offsets".into());
        }
        cells.push(conn[start..o].iter().map(|&v| v as u32).collect());
        start = o;
    }
    Ok(cells)
}

fn dtype(t: &str) -> Result<DType> {
    Ok(match t {
        "Int8" => DType::I8,
        "UInt8" => DType::U8,
        "Int16" => DType::I16,
        "UInt16" => DType::U16,
        "Int32" => DType::I32,
        "UInt32" => DType::U32,
        "Int64" => DType::I64,
        "UInt64" => DType::U64,
        "Float32" => DType::F32,
        "Float64" => DType::F64,
        t => return Err(format!("VTP: unsupported type {t}")),
    })
}

fn to_f64(dt: DType, b: &[u8], le: bool) -> Vec<f64> {
    // Integers above 2^24 must stay exact (connectivity), so convert through f64.
    match dt {
        DType::I64 | DType::U64 | DType::I32 | DType::U32 | DType::F64 => {
            let s = dt.size();
            b.chunks_exact(s)
                .map(|c| {
                    let mut a = [0u8; 8];
                    if le {
                        a[..s].copy_from_slice(c);
                    } else {
                        for k in 0..s {
                            a[k] = c[s - 1 - k];
                        }
                    }
                    match dt {
                        DType::I64 => i64::from_le_bytes(a) as f64,
                        DType::U64 => u64::from_le_bytes(a) as f64,
                        DType::I32 => i32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
                        DType::U32 => u32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
                        _ => f64::from_le_bytes(a),
                    }
                })
                .collect()
        }
        _ => dt.convert(b, le).into_iter().map(|v| v as f64).collect(),
    }
}

/// Read a header integer (UInt32 or UInt64).
fn hdr(ctx: &Ctx, b: &[u8], i: usize) -> Result<usize> {
    let s = if ctx.header64 { 8 } else { 4 };
    let c = b.get(i * s..(i + 1) * s).ok_or("VTP: truncated header")?;
    let v = if ctx.header64 {
        let a: [u8; 8] = c.try_into().unwrap();
        if ctx.le { u64::from_le_bytes(a) } else { u64::from_be_bytes(a) }
    } else {
        let a: [u8; 4] = c.try_into().unwrap();
        (if ctx.le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }) as u64
    };
    Ok(v as usize)
}

/// Decode a binary block (header + data) from raw bytes or base64 text. Base64 pieces
/// encoded separately (header, then data) decode to the same bytes, as padding resets the decoder.
fn decode_block(ctx: &Ctx, src: &[u8], b64: bool) -> Result<Vec<u8>> {
    let hs = if ctx.header64 { 8 } else { 4 };
    let decoded;
    let all: &[u8] = if b64 {
        decoded = super::base64_decode(src)?;
        &decoded
    } else {
        src
    };
    if !ctx.zlib {
        let n = hdr(ctx, all, 0)?;
        return Ok(all.get(hs..hs + n).ok_or("VTP: truncated data")?.to_vec());
    }
    // Compressed: [nblocks, blocksize, lastsize, csize_1..n] then the blocks.
    let nb = hdr(ctx, all, 0)?;
    let mut pos = (3 + nb) * hs;
    let mut out = Vec::new();
    for i in 0..nb {
        let cs = hdr(ctx, all, 3 + i)?;
        let chunk = all.get(pos..pos + cs).ok_or("VTP: truncated compressed block")?;
        out.extend(super::zlib_decompress(chunk)?);
        pos += cs;
    }
    Ok(out)
}

fn read_array(ctx: &Ctx, a: &Element) -> Result<(Vec<f64>, usize)> {
    let dt = dtype(a.attr("type").ok_or("VTP: DataArray without type")?)?;
    let nc: usize = a.attr("NumberOfComponents").and_then(|s| s.parse().ok()).unwrap_or(1);
    let fmt = a.attr("format").unwrap_or("ascii");
    let v = match fmt {
        "ascii" => a.text.split_whitespace().map(|s| s.parse::<f64>().unwrap_or(f64::NAN)).collect(),
        "binary" => {
            let raw = decode_block(ctx, a.text.trim().as_bytes(), true)?;
            to_f64(dt, &raw, ctx.le)
        }
        "appended" => {
            let off: usize = a.attr("offset").and_then(|s| s.parse().ok()).ok_or("VTP: appended without offset")?;
            let app = ctx.appended.ok_or("VTP: no AppendedData")?;
            let src = app.get(off..).ok_or("VTP: bad offset")?;
            let raw = decode_block(ctx, src, ctx.appended_b64)?;
            to_f64(dt, &raw, ctx.le)
        }
        f => return Err(format!("VTP: unsupported format {f}")),
    };
    Ok((v, nc))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ascii_vtp() {
        let s = br#"<?xml version="1.0"?>
<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">
<PolyData><Piece NumberOfPoints="3" NumberOfPolys="1">
<PointData><DataArray type="Float32" Name="v" format="ascii">1 2 3</DataArray></PointData>
<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">0 0 0 1 0 0 0 1 0</DataArray></Points>
<Polys><DataArray type="Int32" Name="connectivity" format="ascii">0 1 2</DataArray>
<DataArray type="Int32" Name="offsets" format="ascii">3</DataArray></Polys>
</Piece></PolyData></VTKFile>"#;
        let d = load(s).unwrap();
        let Data::Mesh(m) = &d[0] else { panic!() };
        assert_eq!(m.triangles, vec![[0, 1, 2]]);
        assert_eq!(m.point_arrays[0].data, vec![1.0, 2.0, 3.0]);
    }
    #[test]
    fn appended_raw() {
        let mut s = br#"<VTKFile type="PolyData" byte_order="LittleEndian" header_type="UInt32">
<PolyData><Piece NumberOfPoints="2" NumberOfLines="1">
<Points><DataArray type="Float32" NumberOfComponents="3" format="appended" offset="0"/></Points>
<Lines><DataArray type="Int64" Name="connectivity" format="appended" offset="28"/>
<DataArray type="Int64" Name="offsets" format="appended" offset="48"/></Lines>
</Piece></PolyData><AppendedData encoding="raw">_"#
            .to_vec();
        s.extend_from_slice(&24u32.to_le_bytes());
        for v in [0f32, 0., 0., 5., 0., 0.] {
            s.extend_from_slice(&v.to_le_bytes());
        }
        s.extend_from_slice(&16u32.to_le_bytes());
        for v in [0i64, 1] {
            s.extend_from_slice(&v.to_le_bytes());
        }
        s.extend_from_slice(&8u32.to_le_bytes());
        s.extend_from_slice(&2i64.to_le_bytes());
        s.extend_from_slice(b"</AppendedData></VTKFile>");
        let d = load(&s).unwrap();
        let Data::Tracts(t) = &d[0] else { panic!() };
        assert_eq!(t.points[1], [5.0, 0.0, 0.0]);
    }
}
