//! Legacy VTK files (.vtk): POLYDATA, UNSTRUCTURED_GRID (surface cells) and
//! STRUCTURED_POINTS, ASCII or BINARY (big endian), old and 5.x cell layouts.

use super::{DType, Result};
use crate::data::{Array, Data, Mesh, Tractogram, Volume};
use crate::math::V3;

/// Generic polygonal data shared by the VTK and VTP readers. Cells are ordered
/// verts, lines, polys, strips (VTK convention) for the cell arrays.
#[derive(Default)]
pub struct PolyData {
    pub points: Vec<V3>,
    pub verts: Vec<Vec<u32>>,
    pub lines: Vec<Vec<u32>>,
    pub polys: Vec<Vec<u32>>,
    pub strips: Vec<Vec<u32>>,
    pub point_data: Vec<Array>,
    pub cell_data: Vec<Array>,
}

impl PolyData {
    /// Split into a mesh (polygons and strips) and/or a tractogram (lines).
    pub fn into_datasets(self) -> Result<Vec<Data>> {
        let mut out = Vec::new();
        let n_cells = self.verts.len() + self.lines.len() + self.polys.len() + self.strips.len();
        let cell_arrays: Vec<&Array> = self.cell_data.iter().filter(|a| a.len() == n_cells).collect();
        let point_arrays: Vec<&Array> = self.point_data.iter().filter(|a| a.len() == self.points.len()).collect();

        if !self.polys.is_empty() || !self.strips.is_empty() {
            let mut m = Mesh { points: self.points.clone(), ..Default::default() };
            let base = self.verts.len() + self.lines.len();
            for (ci, p) in self.polys.iter().enumerate() {
                for k in 1..p.len().saturating_sub(1) {
                    m.triangles.push([p[0], p[k], p[k + 1]]);
                    m.tri_cell.push((base + ci) as u32);
                }
            }
            let base = base + self.polys.len();
            for (ci, s) in self.strips.iter().enumerate() {
                for k in 0..s.len().saturating_sub(2) {
                    let t = if k % 2 == 0 { [s[k], s[k + 1], s[k + 2]] } else { [s[k + 1], s[k], s[k + 2]] };
                    m.triangles.push(t);
                    m.tri_cell.push((base + ci) as u32);
                }
            }
            let np = m.points.len() as u32;
            if m.triangles.iter().any(|t| t.iter().any(|&i| i >= np)) {
                return Err("VTK: cell index out of range".into());
            }
            for a in &point_arrays {
                if is_rgb_name(&a.name) && a.ncomp >= 3 && m.rgb.is_none() {
                    let scale = if a.data.iter().any(|&v| v > 1.0) { 1.0 / 255.0 } else { 1.0 };
                    m.rgb = Some(
                        a.data.chunks(a.ncomp).map(|c| [c[0] * scale, c[1] * scale, c[2] * scale]).collect(),
                    );
                }
                m.point_arrays.push((*a).clone());
            }
            m.cell_arrays = cell_arrays.iter().map(|a| (*a).clone()).collect();
            out.push(Data::Mesh(m));
        }
        if !self.lines.is_empty() {
            let mut t = Tractogram::new();
            let mut pa: Vec<Vec<f32>> = point_arrays.iter().map(|_| Vec::new()).collect();
            let np = self.points.len();
            let mut pts = Vec::new();
            for l in &self.lines {
                pts.clear();
                for &i in l {
                    let i = i as usize;
                    if i >= np {
                        return Err("VTK: line index out of range".into());
                    }
                    pts.push(self.points[i]);
                    for (k, a) in point_arrays.iter().enumerate() {
                        pa[k].extend_from_slice(&a.data[i * a.ncomp..(i + 1) * a.ncomp]);
                    }
                }
                t.push(&pts);
            }
            for (a, d) in point_arrays.iter().zip(pa) {
                t.point_arrays.push(Array::new(a.name.clone(), a.ncomp, d));
            }
            let base = self.verts.len();
            for a in &cell_arrays {
                let d = a.data[base * a.ncomp..(base + self.lines.len()) * a.ncomp].to_vec();
                t.streamline_arrays.push(Array::new(a.name.clone(), a.ncomp, d));
            }
            out.push(Data::Tracts(t));
        }
        if out.is_empty() {
            return Err("no polygons or lines in the file (point clouds are not supported)".into());
        }
        Ok(out)
    }
}

fn is_rgb_name(n: &str) -> bool {
    let n = n.to_ascii_lowercase();
    n == "rgb" || n == "rgba" || n == "colors" || n == "color"
}

struct Lexer<'a> {
    b: &'a [u8],
    pos: usize,
    binary: bool,
}

impl<'a> Lexer<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn word(&mut self) -> Option<String> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return None;
        }
        let s = self.pos;
        while self.pos < self.b.len() && !self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        Some(String::from_utf8_lossy(&self.b[s..self.pos]).into_owned())
    }
    fn peek_word(&mut self) -> Option<String> {
        let p = self.pos;
        let w = self.word();
        self.pos = p;
        w
    }
    fn need(&mut self) -> Result<String> {
        self.word().ok_or_else(|| "VTK: unexpected end of file".to_string())
    }
    fn usize(&mut self) -> Result<usize> {
        let w = self.need()?;
        w.parse().map_err(|_| format!("VTK: expected a number, got {w:?}"))
    }
    fn line(&mut self) -> String {
        let s = self.pos;
        while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
            self.pos += 1;
        }
        let l = String::from_utf8_lossy(&self.b[s..self.pos]).trim().to_string();
        if self.pos < self.b.len() {
            self.pos += 1;
        }
        l
    }
    /// Skip to the start of the next line (binary data starts there).
    fn end_line(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos < self.b.len() {
            self.pos += 1;
        }
    }
    fn values(&mut self, n: usize, ty: &str) -> Result<Vec<f64>> {
        if self.binary {
            let dt = dtype(ty)?;
            if !(self.pos > 0 && self.b[self.pos - 1] == b'\n') {
                self.end_line();
            }
            let len = n * dt.size();
            if self.pos + len > self.b.len() {
                return Err("VTK: truncated binary data".into());
            }
            let bytes = &self.b[self.pos..self.pos + len];
            self.pos += len;
            let mut out = Vec::with_capacity(n);
            macro_rules! conv {
                ($t:ty, $s:expr) => {
                    for c in bytes.chunks_exact($s) {
                        out.push(<$t>::from_be_bytes(c.try_into().unwrap()) as f64);
                    }
                };
            }
            match dt {
                DType::U8 => out.extend(bytes.iter().map(|&v| v as f64)),
                DType::I8 => out.extend(bytes.iter().map(|&v| v as i8 as f64)),
                DType::U16 => conv!(u16, 2),
                DType::I16 => conv!(i16, 2),
                DType::U32 => conv!(u32, 4),
                DType::I32 => conv!(i32, 4),
                DType::U64 => conv!(u64, 8),
                DType::I64 => conv!(i64, 8),
                DType::F32 => conv!(f32, 4),
                DType::F64 => conv!(f64, 8),
            }
            Ok(out)
        } else {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let w = self.need()?;
                let v = match w.as_str() {
                    "nan" | "NaN" | "-nan" => f64::NAN,
                    "inf" | "Infinity" => f64::INFINITY,
                    "-inf" | "-Infinity" => f64::NEG_INFINITY,
                    _ => w.parse().map_err(|_| format!("VTK: bad number {w:?}"))?,
                };
                out.push(v);
            }
            Ok(out)
        }
    }
    /// Skip a METADATA block (ends with an empty line).
    fn skip_metadata(&mut self) {
        self.end_line();
        loop {
            if self.pos >= self.b.len() {
                return;
            }
            let l = self.line();
            if l.is_empty() {
                return;
            }
        }
    }
}

fn dtype(t: &str) -> Result<DType> {
    Ok(match t.to_ascii_lowercase().as_str() {
        "unsigned_char" | "bit" => DType::U8,
        "char" | "signed_char" => DType::I8,
        "unsigned_short" => DType::U16,
        "short" => DType::I16,
        "unsigned_int" => DType::U32,
        "int" => DType::I32,
        "unsigned_long" | "vtktypeuint64" => DType::U64,
        "long" | "vtktypeint64" | "vtkidtype" => DType::I64,
        "float" => DType::F32,
        "double" => DType::F64,
        t => return Err(format!("VTK: unsupported data type {t}")),
    })
}

fn unescape(n: &str) -> String {
    n.replace("%20", " ")
}

/// Read cells: old layout (n size + [npts ids...]) or new layout (OFFSETS / CONNECTIVITY).
fn read_cells(lx: &mut Lexer, n: usize, size: usize) -> Result<Vec<Vec<u32>>> {
    if lx.peek_word().as_deref() == Some("OFFSETS") {
        lx.word();
        let t = lx.need()?;
        let off = lx.values(n, &t)?;
        if lx.need()? != "CONNECTIVITY" {
            return Err("VTK: expected CONNECTIVITY".into());
        }
        let t = lx.need()?;
        let conn = lx.values(size, &t)?;
        let mut cells = Vec::with_capacity(n.saturating_sub(1));
        for w in off.windows(2) {
            let (a, b) = (w[0] as usize, w[1] as usize);
            if b > conn.len() || a > b {
                return Err("VTK: bad offsets".into());
            }
            cells.push(conn[a..b].iter().map(|&v| v as u32).collect());
        }
        Ok(cells)
    } else {
        let v = lx.values(size, "int")?;
        let mut cells = Vec::with_capacity(n);
        let mut i = 0;
        for _ in 0..n {
            let k = *v.get(i).ok_or("VTK: truncated cells")? as usize;
            if i + 1 + k > v.len() {
                return Err("VTK: truncated cells".into());
            }
            cells.push(v[i + 1..i + 1 + k].iter().map(|&x| x as u32).collect());
            i += 1 + k;
        }
        Ok(cells)
    }
}

pub fn load(b: &[u8]) -> Result<Vec<Data>> {
    let mut lx = Lexer { b, pos: 0, binary: false };
    let l0 = lx.line();
    if !l0.starts_with("# vtk DataFile") {
        return Err("VTK: missing '# vtk DataFile' header (XML files must be .vtp)".into());
    }
    let _title = lx.line();
    let fmt = lx.line().to_ascii_uppercase();
    lx.binary = fmt.starts_with("BINARY");
    if lx.need()?.to_ascii_uppercase() != "DATASET" {
        return Err("VTK: expected DATASET".into());
    }
    let kind = lx.need()?.to_ascii_uppercase();
    let mut pd = PolyData::default();
    let mut cell_types: Vec<u8> = Vec::new();
    let mut ug_cells: Vec<Vec<u32>> = Vec::new();
    let mut sp_dims = [1usize; 3];
    let mut sp_origin = [0.0f64; 3];
    let mut sp_spacing = [1.0f64; 3];
    let mut target_points = true;
    let mut n_attr = 0usize;

    while let Some(w) = lx.word() {
        match w.to_ascii_uppercase().as_str() {
            "POINTS" => {
                let n = lx.usize()?;
                let t = lx.need()?;
                let v = lx.values(3 * n, &t)?;
                pd.points = v.chunks_exact(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect();
            }
            k @ ("VERTICES" | "LINES" | "POLYGONS" | "TRIANGLE_STRIPS" | "CELLS") => {
                let n = lx.usize()?;
                let size = lx.usize()?;
                let cells = read_cells(&mut lx, n, size)?;
                match k {
                    "VERTICES" => pd.verts = cells,
                    "LINES" => pd.lines = cells,
                    "POLYGONS" => pd.polys = cells,
                    "TRIANGLE_STRIPS" => pd.strips = cells,
                    _ => ug_cells = cells,
                }
            }
            "CELL_TYPES" => {
                let n = lx.usize()?;
                cell_types = lx.values(n, "int")?.into_iter().map(|v| v as u8).collect();
            }
            "DIMENSIONS" => {
                for d in sp_dims.iter_mut() {
                    *d = lx.usize()?;
                }
            }
            "ORIGIN" => {
                for o in sp_origin.iter_mut() {
                    *o = lx.need()?.parse().unwrap_or(0.0);
                }
            }
            "SPACING" | "ASPECT_RATIO" => {
                for s in sp_spacing.iter_mut() {
                    *s = lx.need()?.parse().unwrap_or(1.0);
                }
            }
            "POINT_DATA" => {
                n_attr = lx.usize()?;
                target_points = true;
            }
            "CELL_DATA" => {
                n_attr = lx.usize()?;
                target_points = false;
            }
            "SCALARS" => {
                let name = unescape(&lx.need()?);
                let t = lx.need()?;
                // optional component count on the same line
                let rest = lx.line();
                let ncomp = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(1usize);
                if lx.peek_word().as_deref() == Some("LOOKUP_TABLE") {
                    lx.word();
                    lx.need()?;
                }
                let v = lx.values(n_attr * ncomp, &t)?;
                push_attr(&mut pd, target_points, Array::new(name, ncomp, v.into_iter().map(|x| x as f32).collect()));
            }
            "COLOR_SCALARS" => {
                let name = unescape(&lx.need()?);
                let ncomp = lx.usize()?;
                let t = if lx.binary { "unsigned_char" } else { "float" };
                let v = lx.values(n_attr * ncomp, t)?;
                let s = if lx.binary { 1.0 / 255.0 } else { 1.0 };
                let mut a = Array::new(name, ncomp, v.into_iter().map(|x| x as f32 * s).collect());
                if a.ncomp >= 3 {
                    a.name = "rgb".into();
                }
                push_attr(&mut pd, target_points, a);
            }
            "LOOKUP_TABLE" => {
                lx.need()?;
                let n = lx.usize()?;
                let t = if lx.binary { "unsigned_char" } else { "float" };
                lx.values(4 * n, t)?;
            }
            k @ ("VECTORS" | "NORMALS") => {
                let name = unescape(&lx.need()?);
                let t = lx.need()?;
                let v = lx.values(3 * n_attr, &t)?;
                if k == "VECTORS" || target_points {
                    push_attr(&mut pd, target_points, Array::new(name, 3, v.into_iter().map(|x| x as f32).collect()));
                }
            }
            "TEXTURE_COORDINATES" => {
                lx.need()?;
                let d = lx.usize()?;
                let t = lx.need()?;
                lx.values(d * n_attr, &t)?;
            }
            k @ ("TENSORS" | "TENSORS6") => {
                let name = unescape(&lx.need()?);
                let t = lx.need()?;
                let nc = if k == "TENSORS" { 9 } else { 6 };
                let v = lx.values(nc * n_attr, &t)?;
                push_attr(&mut pd, target_points, Array::new(name, nc, v.into_iter().map(|x| x as f32).collect()));
            }
            "FIELD" => {
                lx.need()?;
                let na = lx.usize()?;
                for _ in 0..na {
                    let name = unescape(&lx.need()?);
                    if name == "NULL_ARRAY" {
                        continue;
                    }
                    let nc = lx.usize()?;
                    let nt = lx.usize()?;
                    let t = lx.need()?;
                    if t == "string" || t == "utf8_string" {
                        return Err("VTK: string arrays are not supported".into());
                    }
                    let v = lx.values(nc * nt, &t)?;
                    if lx.peek_word().as_deref() == Some("METADATA") {
                        lx.word();
                        lx.skip_metadata();
                    }
                    // FIELD at dataset level (before POINT_DATA) has n_attr == 0: ignore.
                    if n_attr > 0 && nt == n_attr {
                        push_attr(&mut pd, target_points, Array::new(name, nc, v.into_iter().map(|x| x as f32).collect()));
                    }
                }
            }
            "METADATA" => lx.skip_metadata(),
            other => return Err(format!("VTK: unsupported keyword {other}")),
        }
    }

    match kind.as_str() {
        "POLYDATA" => pd.into_datasets(),
        "UNSTRUCTURED_GRID" => {
            // Keep the original cell order for cell arrays by remapping.
            let mut order: Vec<(u8, usize)> = Vec::new();
            for (i, c) in ug_cells.iter().enumerate() {
                let t = *cell_types.get(i).unwrap_or(&7);
                match t {
                    3 | 4 => {
                        pd.lines.push(c.clone());
                        order.push((1, i));
                    }
                    5 | 7 => {
                        pd.polys.push(c.clone());
                        order.push((2, i));
                    }
                    9 if c.len() == 4 => {
                        pd.polys.push(c.clone());
                        order.push((2, i));
                    }
                    8 if c.len() == 4 => {
                        pd.polys.push(vec![c[0], c[1], c[3], c[2]]);
                        order.push((2, i));
                    }
                    6 => {
                        pd.strips.push(c.clone());
                        order.push((3, i));
                    }
                    10 if c.len() == 4 => {
                        for f in [[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 3]] {
                            pd.polys.push(f.iter().map(|&k| c[k]).collect());
                            order.push((2, i));
                        }
                    }
                    12 if c.len() == 8 => {
                        for f in [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]] {
                            pd.polys.push(f.iter().map(|&k| c[k]).collect());
                            order.push((2, i));
                        }
                    }
                    _ => {}
                }
            }
            order.sort_by_key(|o| o.0); // stable: lines, polys, strips
            let remap: Vec<usize> = order.iter().map(|o| o.1).collect();
            for a in pd.cell_data.iter_mut() {
                if a.len() == ug_cells.len() {
                    let mut d = Vec::with_capacity(remap.len() * a.ncomp);
                    for &i in &remap {
                        d.extend_from_slice(&a.data[i * a.ncomp..(i + 1) * a.ncomp]);
                    }
                    a.data = d;
                }
            }
            pd.into_datasets()
        }
        "STRUCTURED_POINTS" => {
            let nvox = sp_dims.iter().product::<usize>();
            let maps: Vec<Array> = pd.point_data.into_iter().filter(|a| a.len() == nvox).collect();
            if maps.is_empty() {
                return Err("VTK: STRUCTURED_POINTS without point data".into());
            }
            let mut affine = crate::math::identity();
            for k in 0..3 {
                affine[k][k] = sp_spacing[k];
                affine[k][3] = sp_origin[k];
            }
            let maps = maps
                .into_iter()
                .map(|a| if a.ncomp == 1 { a } else { Array::new(a.name.clone(), 1, (0..a.len()).map(|i| a.scalar(i)).collect()) })
                .collect();
            Ok(vec![Data::Volume(Volume { dims: sp_dims, affine, maps, rgba: None, model: None, integral: false })])
        }
        k => Err(format!("VTK: unsupported dataset type {k}")),
    }
}

fn push_attr(pd: &mut PolyData, points: bool, a: Array) {
    if points { pd.point_data.push(a) } else { pd.cell_data.push(a) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ascii_polydata_lines_and_polys() {
        let f = b"# vtk DataFile Version 3.0\nt\nASCII\nDATASET POLYDATA\nPOINTS 4 float\n0 0 0 1 0 0 1 1 0 0 1 0\nLINES 1 3\n2 0 1\nPOLYGONS 1 5\n4 0 1 2 3\nCELL_DATA 2\nSCALARS id int 1\nLOOKUP_TABLE default\n7 8\nPOINT_DATA 4\nFIELD f 1\nval 1 4 float\n1 2 3 4\n";
        let d = load(f).unwrap();
        assert_eq!(d.len(), 2);
        let Data::Mesh(m) = &d[0] else { panic!() };
        assert_eq!(m.triangles.len(), 2);
        assert_eq!(m.cell_arrays[0].data, vec![7.0, 8.0]);
        let Data::Tracts(t) = &d[1] else { panic!() };
        assert_eq!(t.n_streamlines(), 1);
        assert_eq!(t.streamline_arrays[0].data, vec![7.0]);
        assert_eq!(t.point_arrays[0].data, vec![1.0, 2.0]);
    }
    #[test]
    fn binary_new_layout() {
        let mut f = b"# vtk DataFile Version 5.1\nt\nBINARY\nDATASET POLYDATA\nPOINTS 3 float\n".to_vec();
        for v in [0f32, 0., 0., 1., 0., 0., 2., 0., 0.] {
            f.extend_from_slice(&v.to_be_bytes());
        }
        f.extend_from_slice(b"\nLINES 2 3\nOFFSETS vtktypeint64\n");
        for v in [0i64, 3] {
            f.extend_from_slice(&v.to_be_bytes());
        }
        f.extend_from_slice(b"\nCONNECTIVITY vtktypeint64\n");
        for v in [0i64, 1, 2] {
            f.extend_from_slice(&v.to_be_bytes());
        }
        f.extend_from_slice(b"\n");
        let d = load(&f).unwrap();
        let Data::Tracts(t) = &d[0] else { panic!() };
        assert_eq!(t.points.len(), 3);
        assert_eq!(t.points[2], [2.0, 0.0, 0.0]);
    }
}
