//! NRRD reader (attached .nrrd and detached .nhdr headers; raw, gzip and ascii encodings).
//! The result uses the NIfTI image layout: spatial axes first (x fastest), then components.

use super::nifti::Image;
use super::{DType, Result};
use std::path::Path;

pub fn load(path: &Path) -> Result<Image> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&bytes, path.parent())
}

pub fn parse(bytes: &[u8], dir: Option<&Path>) -> Result<Image> {
    if !bytes.starts_with(b"NRRD") {
        return Err("NRRD: missing magic".into());
    }
    // Header ends at the first empty line.
    let mut pos = 0;
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut first = true;
    loop {
        let end = bytes[pos..].iter().position(|&c| c == b'\n').map(|e| pos + e);
        let Some(end) = end else {
            pos = bytes.len();
            break;
        };
        let line = String::from_utf8_lossy(&bytes[pos..end]).trim_end_matches('\r').to_string();
        pos = end + 1;
        if first {
            first = false;
            continue;
        }
        if line.is_empty() {
            break;
        }
        if line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once(": ") {
            fields.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        } else if let Some((k, v)) = line.split_once(":=") {
            fields.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let get = |k: &str| fields.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());

    let ty = get("type").ok_or("NRRD: no type")?;
    let dt = match ty.to_ascii_lowercase().as_str() {
        "signed char" | "int8" | "int8_t" => DType::I8,
        "uchar" | "unsigned char" | "uint8" | "uint8_t" => DType::U8,
        "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => DType::I16,
        "ushort" | "unsigned short" | "unsigned short int" | "uint16" | "uint16_t" => DType::U16,
        "int" | "signed int" | "int32" | "int32_t" => DType::I32,
        "uint" | "unsigned int" | "uint32" | "uint32_t" => DType::U32,
        "longlong" | "long long" | "long long int" | "signed long long" | "signed long long int" | "int64"
        | "int64_t" => DType::I64,
        "ulonglong" | "unsigned long long" | "unsigned long long int" | "uint64" | "uint64_t" => DType::U64,
        "float" => DType::F32,
        "double" => DType::F64,
        t => return Err(format!("NRRD: unsupported type {t}")),
    };
    let sizes: Vec<usize> =
        get("sizes").ok_or("NRRD: no sizes")?.split_whitespace().filter_map(|s| s.parse().ok()).collect();
    let n = sizes.len();
    let kinds: Vec<String> = get("kinds")
        .map(|k| k.split_whitespace().map(|s| s.to_ascii_lowercase()).collect())
        .unwrap_or_else(|| vec!["domain".into(); n]);
    let le = get("endian").map(|e| e != "big").unwrap_or(true);
    let encoding = get("encoding").unwrap_or("raw").to_ascii_lowercase();

    // Space directions: one vector or "none" per axis.
    let mut dirs: Vec<Option<[f64; 3]>> = vec![None; n];
    if let Some(sd) = get("space directions") {
        let mut i = 0;
        let mut rest = sd;
        while i < n {
            rest = rest.trim_start();
            if rest.starts_with("none") {
                rest = &rest[4..];
                i += 1;
            } else if rest.starts_with('(') {
                let close = rest.find(')').ok_or("NRRD: bad space directions")?;
                let v: Vec<f64> = rest[1..close].split(',').filter_map(|s| s.trim().parse().ok()).collect();
                if v.len() >= 3 {
                    dirs[i] = Some([v[0], v[1], v[2]]);
                }
                rest = &rest[close + 1..];
                i += 1;
            } else {
                break;
            }
        }
    } else if let Some(sp) = get("spacings") {
        for (i, s) in sp.split_whitespace().enumerate().take(n) {
            if let Ok(v) = s.parse::<f64>() {
                if v.is_finite() {
                    let mut d = [0.0; 3];
                    let k = dirs.iter().filter(|x| x.is_some()).count();
                    if k < 3 {
                        d[k] = v;
                        dirs[i] = Some(d);
                    }
                }
            }
        }
    }
    let origin: [f64; 3] = get("space origin")
        .map(|o| {
            let v: Vec<f64> =
                o.trim_matches(|c| c == '(' || c == ')').split(',').filter_map(|s| s.trim().parse().ok()).collect();
            if v.len() >= 3 { [v[0], v[1], v[2]] } else { [0.0; 3] }
        })
        .unwrap_or([0.0; 3]);
    let space = get("space").unwrap_or("").to_ascii_lowercase();
    let lps = matches!(space.as_str(), "left-posterior-superior" | "lps" | "left-posterior-superior-time");

    // Spatial axes: those with a direction (or kind domain/space when none given).
    let spatial: Vec<usize> = (0..n)
        .filter(|&i| dirs[i].is_some() || (get("space directions").is_none() && kinds.get(i).map(|k| k == "domain" || k == "space").unwrap_or(true)))
        .take(3)
        .collect();
    if spatial.is_empty() {
        return Err("NRRD: no spatial axis".into());
    }
    let comp: Vec<usize> = (0..n).filter(|i| !spatial.contains(i)).collect();

    let mut affine = crate::math::identity();
    for (j, &ax) in spatial.iter().enumerate() {
        let d = dirs[ax].unwrap_or_else(|| {
            let mut d = [0.0; 3];
            d[j] = 1.0;
            d
        });
        for i in 0..3 {
            affine[i][j] = d[i];
        }
    }
    for i in 0..3 {
        affine[i][3] = origin[i];
    }
    if lps {
        for j in 0..4 {
            affine[0][j] = -affine[0][j];
            affine[1][j] = -affine[1][j];
        }
    }

    // Data bytes.
    let raw: Vec<u8> = if let Some(df) = get("data file").or(get("datafile")) {
        let p = dir.map(|d| d.join(df)).unwrap_or_else(|| df.into());
        std::fs::read(&p).map_err(|e| format!("NRRD data file {}: {e}", p.display()))?
    } else {
        bytes[pos..].to_vec()
    };
    let skip: usize = get("byte skip").and_then(|s| s.parse::<i64>().ok()).unwrap_or(0).max(0) as usize;
    let total: usize = sizes.iter().product();
    let values: Vec<f32> = match encoding.as_str() {
        "raw" => {
            let b = &raw[skip.min(raw.len())..];
            if b.len() < total * dt.size() {
                return Err("NRRD: truncated data".into());
            }
            dt.convert(&b[..total * dt.size()], le)
        }
        "gzip" | "gz" => {
            let mut out = Vec::new();
            use std::io::Read;
            flate2::read::MultiGzDecoder::new(&raw[..]).read_to_end(&mut out).map_err(|e| format!("NRRD gzip: {e}"))?;
            let b = &out[skip.min(out.len())..];
            if b.len() < total * dt.size() {
                return Err("NRRD: truncated data".into());
            }
            dt.convert(&b[..total * dt.size()], le)
        }
        "ascii" | "text" | "txt" => String::from_utf8_lossy(&raw)
            .split_whitespace()
            .filter_map(|s| s.parse::<f32>().ok())
            .take(total)
            .collect(),
        e => return Err(format!("NRRD: unsupported encoding {e}")),
    };
    if values.len() < total {
        return Err("NRRD: not enough values".into());
    }

    // Reorder to [spatial..., comps...] with the first spatial axis fastest.
    let order: Vec<usize> = spatial.iter().chain(comp.iter()).copied().collect();
    let identity_order = order.iter().enumerate().all(|(i, &a)| i == a);
    let data = if identity_order {
        values
    } else {
        let mut strides = vec![1usize; n];
        for i in 1..n {
            strides[i] = strides[i - 1] * sizes[i - 1];
        }
        let new_sizes: Vec<usize> = order.iter().map(|&a| sizes[a]).collect();
        let mut out = vec![0.0f32; total];
        let mut idx = vec![0usize; n];
        for o in out.iter_mut() {
            let src: usize = (0..n).map(|k| idx[k] * strides[order[k]]).sum();
            *o = values[src];
            for k in 0..n {
                idx[k] += 1;
                if idx[k] < new_sizes[k] {
                    break;
                }
                idx[k] = 0;
            }
        }
        out
    };
    let mut dims: Vec<usize> = spatial.iter().map(|&a| sizes[a]).collect();
    while dims.len() < 3 {
        dims.push(1);
    }
    dims.extend(comp.iter().map(|&a| sizes[a]));
    Ok(Image { dims, affine, data, intent_code: 0, integral: dt.integral(), rgba: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_first() {
        let mut f = b"NRRD0004\ntype: float\ndimension: 3\nspace: left-posterior-superior\nsizes: 2 3 1\nspace directions: none (2,0,0) (0,1,0)\nkinds: vector domain domain\nendian: little\nencoding: raw\nspace origin: (1,2,3)\n\n".to_vec();
        for v in 0..6 {
            f.extend_from_slice(&(v as f32).to_le_bytes());
        }
        let img = parse(&f, None).unwrap();
        assert_eq!(img.dims, vec![3, 1, 1, 2]);
        // component 0 of voxels 0..3, then component 1
        assert_eq!(img.data, vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
        assert_eq!(img.affine[0][0], -2.0); // LPS -> RAS
        assert_eq!(img.affine[0][3], -1.0);
        assert_eq!(img.affine[2][3], 3.0);
    }
}
