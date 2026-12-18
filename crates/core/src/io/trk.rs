//! TrackVis .trk tractograms (version 1 and 2). Points are converted from the
//! "voxmm" frame (voxel corner origin) to world RAS mm with the header's vox_to_ras.

use super::{Result, Rng, rd_f32, rd_i16, rd_i32};
use crate::data::{Array, Tractogram};
use crate::math::M4;
use std::io::{BufReader, Read};
use std::path::Path;

pub struct Header {
    pub le: bool,
    pub dim: [i16; 3],
    pub voxel_size: [f32; 3],
    pub scalars: Vec<(String, usize)>,
    pub properties: Vec<(String, usize)>,
    pub vox_to_ras: M4,
    pub n_count: i32,
}

/// Decode a 20-byte scalar/property name: "name\0<count>" means `count` values.
fn decode_name(raw: &[u8]) -> (String, usize) {
    let parts: Vec<&[u8]> = raw.split(|&c| c == 0).filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return (String::new(), 0);
    }
    let name = String::from_utf8_lossy(parts[0]).trim().to_string();
    let count = parts.get(1).and_then(|p| std::str::from_utf8(p).ok()?.trim().parse().ok()).unwrap_or(1);
    (name, count)
}

pub fn parse_header(h: &[u8]) -> Result<Header> {
    if h.len() < 1000 || &h[0..5] != b"TRACK" {
        return Err("TRK: bad magic".into());
    }
    let le = if rd_i32(&h[996..], true) == 1000 {
        true
    } else if rd_i32(&h[996..], false) == 1000 {
        false
    } else {
        return Err("TRK: bad header size".into());
    };
    let dim = [rd_i16(&h[6..], le), rd_i16(&h[8..], le), rd_i16(&h[10..], le)];
    let voxel_size = [rd_f32(&h[12..], le), rd_f32(&h[16..], le), rd_f32(&h[20..], le)];
    let n_scalars = rd_i16(&h[36..], le).max(0) as usize;
    let n_props = rd_i16(&h[238..], le).max(0) as usize;
    let mut scalars = Vec::new();
    let mut properties = Vec::new();
    // Total value counts are n_scalars / n_props; names may carry multiplicities.
    let mut left = n_scalars;
    for i in 0..10 {
        if left == 0 {
            break;
        }
        let (mut name, c) = decode_name(&h[38 + 20 * i..58 + 20 * i]);
        if name.is_empty() {
            name = format!("scalar_{i}");
        }
        let c = c.clamp(1, left);
        scalars.push((name, c));
        left -= c;
    }
    if left > 0 {
        scalars.push(("scalars".into(), left));
    }
    let mut left = n_props;
    for i in 0..10 {
        if left == 0 {
            break;
        }
        let (mut name, c) = decode_name(&h[240 + 20 * i..260 + 20 * i]);
        if name.is_empty() {
            name = format!("property_{i}");
        }
        let c = c.clamp(1, left);
        properties.push((name, c));
        left -= c;
    }
    if left > 0 {
        properties.push(("properties".into(), left));
    }
    let mut vox_to_ras = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            vox_to_ras[r][c] = rd_f32(&h[440 + 16 * r + 4 * c..], le) as f64;
        }
    }
    if vox_to_ras[3][3] == 0.0 {
        // Old files without vox_to_ras: assume voxel axes aligned with RAS.
        vox_to_ras = crate::math::identity();
        for k in 0..3 {
            vox_to_ras[k][k] = voxel_size[k] as f64;
        }
    }
    let n_count = rd_i32(&h[988..], le);
    Ok(Header { le, dim, voxel_size, scalars, properties, vox_to_ras, n_count })
}

/// voxmm -> RAS: vox_to_ras · (p / voxel_size - 0.5)
pub fn voxmm_to_ras(h: &Header) -> M4 {
    let mut s = crate::math::identity();
    for k in 0..3 {
        let vs = if h.voxel_size[k] != 0.0 { h.voxel_size[k] as f64 } else { 1.0 };
        s[k][k] = 1.0 / vs;
        s[k][3] = -0.5;
    }
    crate::math::mul(&h.vox_to_ras, &s)
}

pub fn load(path: &Path, max_points: Option<usize>) -> Result<Tractogram> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    read(BufReader::with_capacity(1 << 20, f), size, max_points)
}

/// From the bytes of a file (browser).
pub fn parse(bytes: &[u8], max_points: Option<usize>) -> Result<Tractogram> {
    read(bytes, bytes.len() as u64, max_points)
}

fn read<R: Read>(mut r: R, size: u64, max_points: Option<usize>) -> Result<Tractogram> {
    let mut h = vec![0u8; 1000];
    r.read_exact(&mut h).map_err(|e| format!("TRK header: {e}"))?;
    let hd = parse_header(&h)?;
    let ns: usize = hd.scalars.iter().map(|s| s.1).sum();
    let np: usize = hd.properties.iter().map(|s| s.1).sum();

    // Estimate the number of points from the file size to decide the keep ratio.
    let est_points = (size.saturating_sub(1000) / (4 * (3 + ns as u64)).max(1)) as usize;
    let keep = match max_points {
        Some(m) if est_points > m => m as f64 / est_points as f64,
        _ => 1.0,
    };
    let mut rng = Rng::new(42);
    let m = voxmm_to_ras(&hd);
    let mut t = Tractogram::new();
    let mut sc: Vec<Vec<f32>> = hd.scalars.iter().map(|_| Vec::new()).collect();
    let mut pr: Vec<Vec<f32>> = hd.properties.iter().map(|_| Vec::new()).collect();
    let le = hd.le;
    let mut buf = Vec::new();
    let mut total = 0usize;
    let mut pts = Vec::new();
    loop {
        if hd.n_count > 0 && total >= hd.n_count as usize {
            break;
        }
        let mut nb = [0u8; 4];
        match r.read_exact(&mut nb) {
            Ok(()) => {}
            Err(_) => break,
        }
        let n = rd_i32(&nb, le);
        if n < 0 {
            return Err("TRK: negative point count".into());
        }
        let n = n as usize;
        let len = 4 * (n * (3 + ns) + np);
        if len as u64 > size {
            return Err(format!("TRK: streamline {total} claims {n} points, more than the file holds"));
        }
        buf.resize(len, 0);
        r.read_exact(&mut buf).map_err(|e| format!("TRK: truncated streamline {total}: {e}"))?;
        total += 1;
        if keep < 1.0 && rng.next_f64() >= keep {
            continue;
        }
        pts.clear();
        for i in 0..n {
            let o = 4 * i * (3 + ns);
            let p = [rd_f32(&buf[o..], le), rd_f32(&buf[o + 4..], le), rd_f32(&buf[o + 8..], le)];
            pts.push(crate::math::apply_f32(&m, p));
            let mut k = 0;
            for (si, s) in hd.scalars.iter().enumerate() {
                for _ in 0..s.1 {
                    sc[si].push(rd_f32(&buf[o + 12 + 4 * k..], le));
                    k += 1;
                }
            }
        }
        let po = 4 * n * (3 + ns);
        let mut k = 0;
        for (pi, p) in hd.properties.iter().enumerate() {
            for _ in 0..p.1 {
                pr[pi].push(rd_f32(&buf[po + 4 * k..], le));
                k += 1;
            }
        }
        t.push(&pts);
    }
    for (s, d) in hd.scalars.iter().zip(sc) {
        t.point_arrays.push(Array::new(s.0.clone(), s.1, d));
    }
    for (p, d) in hd.properties.iter().zip(pr) {
        t.streamline_arrays.push(Array::new(p.0.clone(), p.1, d));
    }
    if t.n_streamlines() < total {
        t.subsampled = Some((t.n_streamlines(), total));
    }
    let _ = hd.dim;
    Ok(t)
}

#[cfg(test)]
pub fn write_test_trk(streamlines: &[Vec<[f32; 3]>], voxel_size: [f32; 3], scalar: bool) -> Vec<u8> {
    let mut h = vec![0u8; 1000];
    h[0..6].copy_from_slice(b"TRACK\0");
    for k in 0..3 {
        h[6 + 2 * k..8 + 2 * k].copy_from_slice(&10i16.to_le_bytes());
        h[12 + 4 * k..16 + 4 * k].copy_from_slice(&voxel_size[k].to_le_bytes());
    }
    if scalar {
        h[36..38].copy_from_slice(&1i16.to_le_bytes());
        h[38..41].copy_from_slice(b"fa\0");
    }
    for k in 0..4 {
        let v = if k < 3 { voxel_size[k] } else { 1.0 };
        let o = 440 + 16 * k + 4 * k;
        h[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    h[988..992].copy_from_slice(&(streamlines.len() as i32).to_le_bytes());
    h[992..996].copy_from_slice(&2i32.to_le_bytes());
    h[996..1000].copy_from_slice(&1000i32.to_le_bytes());
    for s in streamlines {
        h.extend_from_slice(&(s.len() as i32).to_le_bytes());
        for (i, p) in s.iter().enumerate() {
            for v in p {
                h.extend_from_slice(&v.to_le_bytes());
            }
            if scalar {
                h.extend_from_slice(&(i as f32).to_le_bytes());
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn read_trk() {
        let dir = std::env::temp_dir().join(format!("tv_trk_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.trk");
        let s = vec![vec![[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]], vec![[0.0, 0.0, 0.0]; 3]];
        std::fs::write(&p, write_test_trk(&s, [2.0, 2.0, 2.0], true)).unwrap();
        let t = load(&p, None).unwrap();
        assert_eq!(t.n_streamlines(), 2);
        assert_eq!(t.points.len(), 5);
        // voxmm (1,2,3) with 2 mm voxels -> vox (0.5,1,1.5) - 0.5 -> (0,0.5,1) -> ras *2 = (0,1,2)
        assert_eq!(t.points[0], [0.0, 1.0, 2.0]);
        assert_eq!(t.point_arrays[0].name, "fa");
        assert_eq!(t.point_arrays[0].data[1], 1.0);
        std::fs::remove_dir_all(dir).ok();
    }
}
