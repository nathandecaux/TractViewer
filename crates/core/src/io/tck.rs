//! MRtrix .tck tractograms (world RAS mm coordinates).

use super::{Result, Rng};
use crate::data::Tractogram;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;

pub fn load(path: &Path, max_points: Option<usize>) -> Result<Tractogram> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    read(BufReader::with_capacity(1 << 20, f), size, max_points)
}

/// From the bytes of a file (browser).
pub fn parse(bytes: &[u8], max_points: Option<usize>) -> Result<Tractogram> {
    read(std::io::Cursor::new(bytes), bytes.len() as u64, max_points)
}

fn read<R: BufRead + Seek>(mut r: R, size: u64, max_points: Option<usize>) -> Result<Tractogram> {
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    if line.trim() != "mrtrix tracks" {
        return Err("TCK: bad magic".into());
    }
    let mut offset = None;
    let mut dtype = "Float32LE".to_string();
    let mut count: Option<usize> = None;
    loop {
        line.clear();
        if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let l = line.trim();
        if l == "END" {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            let v = v.trim();
            match k.trim() {
                "file" => offset = v.split_whitespace().nth(1).and_then(|o| o.parse::<u64>().ok()),
                "datatype" => dtype = v.to_string(),
                "count" => count = v.parse().ok(),
                _ => {}
            }
        }
    }
    let offset = offset.ok_or("TCK: no data offset ('file: . <offset>')")?;
    let (f64_, le) = match dtype.as_str() {
        "Float32LE" | "Float32" => (false, true),
        "Float32BE" => (false, false),
        "Float64LE" | "Float64" => (true, true),
        "Float64BE" => (true, false),
        d => return Err(format!("TCK: unsupported datatype {d}")),
    };
    r.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    let vs = if f64_ { 8 } else { 4 };
    let est_points = (size.saturating_sub(offset) / (3 * vs as u64)) as usize;
    let keep = match max_points {
        Some(m) if est_points > m => m as f64 / est_points as f64,
        _ => 1.0,
    };
    let mut rng = Rng::new(42);
    let mut keep_cur = keep >= 1.0 || rng.next_f64() < keep;
    let mut t = Tractogram::new();
    let mut cur: Vec<[f32; 3]> = Vec::new();
    let mut total = 0usize;
    let mut chunk = vec![0u8; 3 * vs * 65536];
    let mut carry = 0usize;
    'outer: loop {
        let n = r.read(&mut chunk[carry..]).map_err(|e| e.to_string())?;
        let avail = carry + n;
        if n == 0 && avail < 3 * vs {
            break;
        }
        let whole = avail / (3 * vs) * (3 * vs);
        for p in chunk[..whole].chunks_exact(3 * vs) {
            let v = |i: usize| -> f32 {
                let b = &p[i * vs..(i + 1) * vs];
                if f64_ {
                    let a: [u8; 8] = b.try_into().unwrap();
                    (if le { f64::from_le_bytes(a) } else { f64::from_be_bytes(a) }) as f32
                } else {
                    let a: [u8; 4] = b.try_into().unwrap();
                    if le { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) }
                }
            };
            let q = [v(0), v(1), v(2)];
            if q[0].is_nan() {
                total += 1;
                if keep_cur {
                    t.push(&cur);
                }
                cur.clear();
                keep_cur = keep >= 1.0 || rng.next_f64() < keep;
                if let Some(c) = count {
                    if total >= c {
                        break 'outer;
                    }
                }
            } else if q[0].is_infinite() {
                break 'outer;
            } else if keep_cur {
                cur.push(q);
            }
        }
        chunk.copy_within(whole..avail, 0);
        carry = avail - whole;
        if n == 0 {
            break;
        }
    }
    if !cur.is_empty() {
        total += 1;
        if keep_cur {
            t.push(&cur);
        }
    }
    if t.n_streamlines() < total {
        t.subsampled = Some((t.n_streamlines(), total));
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn read_tck() {
        let dir = std::env::temp_dir().join(format!("tv_tck_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.tck");
        let mut h = b"mrtrix tracks\ndatatype: Float32LE\ncount: 2\nfile: . 64\nEND\n".to_vec();
        h.resize(64, b' ');
        let pts: [[f32; 3]; 6] =
            [[1., 2., 3.], [4., 5., 6.], [f32::NAN; 3], [7., 8., 9.], [f32::NAN; 3], [f32::INFINITY; 3]];
        for p in pts {
            for v in p {
                h.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&p, h).unwrap();
        let t = load(&p, None).unwrap();
        assert_eq!(t.n_streamlines(), 2);
        assert_eq!(t.streamline(1), &[[7., 8., 9.]]);
        std::fs::remove_dir_all(dir).ok();
    }
}
