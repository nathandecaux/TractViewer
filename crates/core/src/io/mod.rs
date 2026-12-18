//! File loaders. `load` picks the reader from the file name.

pub mod diffusion;
pub mod mcm;
pub mod meshes;
pub mod nifti;
pub mod nrrd;
pub mod png_img;
pub mod tck;
pub mod trk;
pub mod vtk;
pub mod vtp;
pub mod write;
pub mod xml;
pub mod zip;

use crate::data::Data;
use std::io::Read;
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

/// Loading options shared by the readers.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Maximum number of tractogram points (None: automatic from available RAM, Some(0): no limit).
    pub max_points: Option<usize>,
    /// Force the interpretation of 4D/5D NIfTI: "dti", "odf", "scalar".
    pub model: Option<String>,
}

pub const EXTENSIONS: &[&str] = &[
    ".tck", ".trk", ".vtk", ".vtp", ".nii", ".nii.gz", ".nrrd", ".nhdr", ".mcm", ".mcmx", ".png", ".stl", ".ply", ".obj",
    ".off", ".gii",
];

pub fn is_supported(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    EXTENSIONS.iter().any(|e| n.ends_with(e))
}

/// Load a file; some files give several datasets (e.g. a VTK file with polygons and lines).
pub fn load(path: &Path, opts: &Options) -> Result<Vec<Data>> {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let r = if name.ends_with(".tck") {
        vec![Data::Tracts(tck::load(path, budget(path, opts))?)]
    } else if name.ends_with(".trk") {
        vec![Data::Tracts(trk::load(path, budget(path, opts))?)]
    } else if name.ends_with(".vtk") {
        vtk::load(&read_maybe_gz(path)?)?
    } else if name.ends_with(".vtp") {
        vtp::load(&read_maybe_gz(path)?)?
    } else if name.ends_with(".nii") || name.ends_with(".nii.gz") {
        vec![Data::Volume(diffusion::from_nifti(nifti::load(path)?, opts.model.as_deref())?)]
    } else if name.ends_with(".nrrd") || name.ends_with(".nhdr") {
        let n = nrrd::load(path)?;
        vec![Data::Volume(diffusion::from_nrrd(n)?)]
    } else if name.ends_with(".mcm") || name.ends_with(".mcmx") {
        vec![Data::Volume(mcm::load(path)?)]
    } else if name.ends_with(".png") {
        vec![Data::Volume(png_img::load(path)?)]
    } else if name.ends_with(".stl") {
        vec![Data::Mesh(meshes::stl(&read_maybe_gz(path)?)?)]
    } else if name.ends_with(".ply") {
        vec![Data::Mesh(meshes::ply(&read_maybe_gz(path)?)?)]
    } else if name.ends_with(".obj") || name.ends_with(".off") || name.ends_with(".gii") {
        let text = String::from_utf8(read_maybe_gz(path)?).map_err(|_| format!("{name}: not a text file"))?;
        let m = if name.ends_with(".obj") { meshes::obj(&text)? } else if name.ends_with(".off") { meshes::off(&text)? } else { meshes::gifti(&text)? };
        vec![Data::Mesh(m)]
    } else {
        return Err(format!("unsupported file type: {name}"));
    };
    Ok(r)
}

/// Load a file from its name and bytes (browser, uploads). Formats made of several files
/// (`.mcm` + folder, `.nhdr` + data) need `load`.
pub fn load_bytes(name: &str, bytes: Vec<u8>, opts: &Options) -> Result<Vec<Data>> {
    let name = name.to_ascii_lowercase();
    let budget = || budget(Path::new(&name), opts);
    let text = |b: Vec<u8>| String::from_utf8(b).map_err(|_| format!("{name}: not a text file"));
    Ok(if name.ends_with(".tck") {
        vec![Data::Tracts(tck::parse(&maybe_gunzip(bytes)?, budget())?)]
    } else if name.ends_with(".trk") {
        vec![Data::Tracts(trk::parse(&maybe_gunzip(bytes)?, budget())?)]
    } else if name.ends_with(".vtk") {
        vtk::load(&maybe_gunzip(bytes)?)?
    } else if name.ends_with(".vtp") {
        vtp::load(&maybe_gunzip(bytes)?)?
    } else if name.ends_with(".nii") || name.ends_with(".nii.gz") {
        vec![Data::Volume(diffusion::from_nifti(nifti::parse(&maybe_gunzip(bytes)?)?, opts.model.as_deref())?)]
    } else if name.ends_with(".nrrd") {
        vec![Data::Volume(diffusion::from_nrrd(nrrd::parse(&bytes, None)?)?)]
    } else if name.ends_with(".mcmx") {
        vec![Data::Volume(mcm::parse_mcmx(bytes)?)]
    } else if name.ends_with(".png") {
        vec![Data::Volume(png_img::parse(&bytes)?)]
    } else if name.ends_with(".stl") {
        vec![Data::Mesh(meshes::stl(&maybe_gunzip(bytes)?)?)]
    } else if name.ends_with(".ply") {
        vec![Data::Mesh(meshes::ply(&maybe_gunzip(bytes)?)?)]
    } else if name.ends_with(".obj") {
        vec![Data::Mesh(meshes::obj(&text(maybe_gunzip(bytes)?)?)?)]
    } else if name.ends_with(".off") {
        vec![Data::Mesh(meshes::off(&text(maybe_gunzip(bytes)?)?)?)]
    } else if name.ends_with(".gii") {
        vec![Data::Mesh(meshes::gifti(&text(maybe_gunzip(bytes)?)?)?)]
    } else if name.ends_with(".mcm") || name.ends_with(".nhdr") {
        return Err(format!("{name}: made of several files; use the .mcmx / .nrrd form"));
    } else {
        return Err(format!("unsupported file type: {name}"));
    })
}

/// Display name of a file (without .nii.gz etc.).
pub fn stem(path: &Path) -> String {
    let n = path.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
    let lower = n.to_ascii_lowercase();
    for e in EXTENSIONS.iter().chain([".gz"].iter()) {
        if lower.ends_with(e) {
            return n[..n.len() - e.len()].to_string();
        }
    }
    n
}

pub fn read_maybe_gz(path: &Path) -> Result<Vec<u8>> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    maybe_gunzip(raw)
}

pub fn maybe_gunzip(raw: Vec<u8>) -> Result<Vec<u8>> {
    if raw.len() > 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut out = Vec::with_capacity(raw.len() * 3);
        flate2::read::MultiGzDecoder::new(&raw[..]).read_to_end(&mut out).map_err(|e| format!("gzip: {e}"))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

/// Point budget for a tractogram file.
fn budget(path: &Path, opts: &Options) -> Option<usize> {
    let limit = match opts.max_points {
        Some(0) => return None,
        Some(n) => n,
        None => {
            if let Ok(v) = std::env::var("TRACTVIEWER_MAX_POINTS") {
                if let Ok(n) = v.parse::<usize>() {
                    if n == 0 {
                        return None;
                    }
                    n
                } else {
                    auto_budget()
                }
            } else {
                auto_budget()
            }
        }
    };
    let _ = path;
    Some(limit)
}

/// Half of the available memory, ~48 bytes per point (CPU copy + GPU buffer), at most 50 M points.
fn auto_budget() -> usize {
    // browser: a WebAssembly memory of at most 4 GB, shared with the file bytes
    if cfg!(target_arch = "wasm32") {
        return 8_000_000;
    }
    let avail = available_memory().unwrap_or(8 << 30);
    ((avail / 2) / 48).clamp(1_000_000, 50_000_000)
}

fn available_memory() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Small deterministic RNG (xorshift) for subsampling.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Little helpers to read numbers from byte slices.
pub fn rd_f32(b: &[u8], le: bool) -> f32 {
    let a = [b[0], b[1], b[2], b[3]];
    if le { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) }
}
pub fn rd_i32(b: &[u8], le: bool) -> i32 {
    let a = [b[0], b[1], b[2], b[3]];
    if le { i32::from_le_bytes(a) } else { i32::from_be_bytes(a) }
}
pub fn rd_i16(b: &[u8], le: bool) -> i16 {
    let a = [b[0], b[1]];
    if le { i16::from_le_bytes(a) } else { i16::from_be_bytes(a) }
}

/// Scalar element types found in the formats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::I8 => 1,
            DType::U16 | DType::I16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }
    pub fn integral(self) -> bool {
        !matches!(self, DType::F32 | DType::F64)
    }
    /// Convert a buffer of `n` elements to f32.
    pub fn convert(self, b: &[u8], le: bool) -> Vec<f32> {
        let n = b.len() / self.size();
        let mut out = Vec::with_capacity(n);
        macro_rules! conv {
            ($t:ty, $s:expr) => {
                for c in b.chunks_exact($s) {
                    let a: [u8; $s] = c.try_into().unwrap();
                    out.push((if le { <$t>::from_le_bytes(a) } else { <$t>::from_be_bytes(a) }) as f32);
                }
            };
        }
        match self {
            DType::U8 => out.extend(b.iter().map(|&v| v as f32)),
            DType::I8 => out.extend(b.iter().map(|&v| v as i8 as f32)),
            DType::U16 => conv!(u16, 2),
            DType::I16 => conv!(i16, 2),
            DType::U32 => conv!(u32, 4),
            DType::I32 => conv!(i32, 4),
            DType::U64 => conv!(u64, 8),
            DType::I64 => conv!(i64, 8),
            DType::F32 => conv!(f32, 4),
            DType::F64 => conv!(f64, 8),
        }
        out
    }
}

/// Decode standard base64 (whitespace ignored).
pub fn base64_decode(s: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0;
    for &c in s {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                // padding ends a block: drop partial bits
                acc = 0;
                bits = 0;
                continue;
            }
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 character {:?}", c as char)),
        } as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

pub fn zlib_decompress(b: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(b).read_to_end(&mut out).map_err(|e| format!("zlib: {e}"))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b64() {
        assert_eq!(base64_decode(b"aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(base64_decode(b"YQ==").unwrap(), b"a");
    }
    #[test]
    fn stems() {
        assert_eq!(stem(Path::new("/a/b/fa.nii.gz")), "fa");
        assert_eq!(stem(Path::new("x.tck")), "x");
    }
    /// load_bytes gives the same data as load (files of the repository, when present).
    #[test]
    fn bytes_and_paths_agree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let opts = Options { max_points: Some(0), model: None };
        for f in ["FA_STFOright_0_combined_sig_mask.vtk", "data_test/sub-01001_desc-preproc_model-MCM_dwi.mcmx", "data_test/sub-01001_model-DTI_dwi.nii.gz"] {
            let p = root.join(f);
            let Ok(b) = std::fs::read(&p) else { continue };
            let a = load(&p, &opts).unwrap();
            let c = load_bytes(f, b, &opts).unwrap();
            assert_eq!(a.len(), c.len());
            for (x, y) in a.iter().zip(&c) {
                assert_eq!(x.summary(), y.summary(), "{f}");
            }
        }
        // tck through a temporary file
        let mut t = crate::data::Tractogram::new();
        t.push(&[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]);
        let mut b = b"mrtrix tracks\ndatatype: Float32LE\ncount: 1\nfile: . 64\nEND\n".to_vec();
        b.resize(64, b' ');
        for v in [0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0, f32::NAN, f32::NAN, f32::NAN, f32::INFINITY, f32::INFINITY, f32::INFINITY] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let c = load_bytes("x.tck", b, &opts).unwrap();
        let Data::Tracts(c) = &c[0] else { panic!() };
        assert_eq!(c.points, t.points);
    }
}

/// Cross-check against files written by nibabel / pyvista (see tests/make_reference.py).
/// Run with: TV_REF_DIR=<dir> cargo test -- --ignored
#[cfg(test)]
mod reference {
    use super::*;
    use crate::data::Data;

    fn npy_f32(p: &Path) -> Vec<f32> {
        let b = std::fs::read(p).unwrap();
        let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
        let header = String::from_utf8_lossy(&b[10..10 + hl]).to_string();
        if header.contains("<f8") {
            b[10 + hl..].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()
        } else {
            b[10 + hl..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        }
    }

    #[test]
    #[ignore]
    fn against_nibabel_and_pyvista() {
        let dir = std::path::PathBuf::from(std::env::var("TV_REF_DIR").expect("TV_REF_DIR"));
        let reference = npy_f32(&dir.join("ref.npy"));
        let o = Options { max_points: Some(0), model: None };
        for f in ["a.trk", "a.tck"] {
            let d = load(&dir.join(f), &o).unwrap();
            let Data::Tracts(t) = &d[0] else { panic!() };
            assert_eq!(t.n_streamlines(), 500, "{f}");
            let got: Vec<f32> = t.points.iter().flatten().copied().collect();
            assert_eq!(got.len(), reference.len(), "{f}");
            let err = got.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-3, "{f}: max error {err}");
            if f == "a.trk" {
                let names: Vec<&str> = t.point_arrays.iter().map(|a| a.name.as_str()).collect();
                assert_eq!(names, vec!["fa", "rgb"]);
                assert_eq!(t.point_arrays[1].ncomp, 3);
                assert_eq!(t.streamline_arrays[0].name, "weight");
            }
        }
        for f in ["sphere_bin.vtk", "sphere_ascii.vtk", "sphere.vtp", "sphere_ascii.vtp"] {
            let d = load(&dir.join(f), &o).unwrap_or_else(|e| panic!("{f}: {e}"));
            let Data::Mesh(m) = &d[0] else { panic!("{f}") };
            assert_eq!(m.points.len(), 842, "{f}");
            assert_eq!(m.triangles.len(), 1680, "{f}");
            let h = m.point_arrays.iter().find(|a| a.name == "height").expect(f);
            for (p, v) in m.points.iter().zip(&h.data) {
                assert!((p[2] - v).abs() < 1e-4, "{f}");
            }
            assert!(m.cell_arrays.iter().any(|a| a.name == "area" && a.len() == 1680), "{f}");
        }
    }
}
