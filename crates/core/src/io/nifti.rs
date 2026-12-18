//! NIfTI-1 and NIfTI-2 single-file images (.nii, .nii.gz).

use super::{DType, Result};
use crate::math::M4;
use std::path::Path;

/// Raw image: up to 7 dims, data converted to f32 (scaling applied), x fastest.
pub struct Image {
    pub dims: Vec<usize>,
    pub affine: M4,
    pub data: Vec<f32>,
    pub intent_code: i32,
    pub integral: bool,
    /// RGB(A) images (datatype 128 / 2304): one RGBA per voxel.
    pub rgba: Option<Vec<[u8; 4]>>,
}

impl Image {
    pub fn spatial(&self) -> [usize; 3] {
        [self.dims[0], *self.dims.get(1).unwrap_or(&1), *self.dims.get(2).unwrap_or(&1)]
    }
    /// Number of values per voxel (product of dims 4..7).
    pub fn ncomp(&self) -> usize {
        self.dims.iter().skip(3).product::<usize>().max(1)
    }
}

pub fn load(path: &Path) -> Result<Image> {
    let b = super::read_maybe_gz(path)?;
    parse(&b)
}

pub fn parse(b: &[u8]) -> Result<Image> {
    if b.len() < 348 {
        return Err("NIfTI: file too short".into());
    }
    let s1le = i32::from_le_bytes(b[0..4].try_into().unwrap());
    let s1be = i32::from_be_bytes(b[0..4].try_into().unwrap());
    let (v2, le) = match (s1le, s1be) {
        (348, _) => (false, true),
        (_, 348) => (false, false),
        (540, _) => (true, true),
        (_, 540) => (true, false),
        _ => return Err("NIfTI: bad header size (not a NIfTI-1/2 file?)".into()),
    };
    let i16_ = |o: usize| super::rd_i16(&b[o..], le);
    let i32_ = |o: usize| super::rd_i32(&b[o..], le);
    let f32_ = |o: usize| super::rd_f32(&b[o..], le) as f64;
    let i64_ = |o: usize| {
        let a: [u8; 8] = b[o..o + 8].try_into().unwrap();
        if le { i64::from_le_bytes(a) } else { i64::from_be_bytes(a) }
    };
    let f64_ = |o: usize| {
        let a: [u8; 8] = b[o..o + 8].try_into().unwrap();
        if le { f64::from_le_bytes(a) } else { f64::from_be_bytes(a) }
    };

    let (dim, datatype, pixdim, vox_offset, slope, inter, qform_code, sform_code, quat, qoff, srow, intent);
    if !v2 {
        dim = (0..8).map(|i| i16_(40 + 2 * i) as i64).collect::<Vec<_>>();
        intent = i16_(68) as i32;
        datatype = i16_(70) as i32;
        pixdim = (0..8).map(|i| f32_(76 + 4 * i)).collect::<Vec<_>>();
        vox_offset = f32_(108) as usize;
        slope = f32_(112);
        inter = f32_(116);
        qform_code = i16_(252) as i32;
        sform_code = i16_(254) as i32;
        quat = [f32_(256), f32_(260), f32_(264)];
        qoff = [f32_(268), f32_(272), f32_(276)];
        srow = [0, 1, 2].map(|r| [0, 1, 2, 3].map(|c| f32_(280 + 16 * r + 4 * c)));
    } else {
        if b.len() < 540 {
            return Err("NIfTI-2: file too short".into());
        }
        datatype = i16_(12) as i32;
        dim = (0..8).map(|i| i64_(16 + 8 * i)).collect::<Vec<_>>();
        pixdim = (0..8).map(|i| f64_(104 + 8 * i)).collect::<Vec<_>>();
        vox_offset = i64_(168) as usize;
        slope = f64_(176);
        inter = f64_(184);
        qform_code = i32_(344);
        sform_code = i32_(348);
        quat = [f64_(352), f64_(360), f64_(368)];
        qoff = [f64_(376), f64_(384), f64_(392)];
        srow = [0, 1, 2].map(|r| [0, 1, 2, 3].map(|c| f64_(400 + 32 * r + 8 * c)));
        intent = i32_(504);
    }

    let ndim = dim[0].clamp(1, 7) as usize;
    let dims: Vec<usize> = (1..=ndim).map(|i| dim[i].max(1) as usize).collect();

    let affine = if sform_code > 0 {
        [srow[0], srow[1], srow[2], [0.0, 0.0, 0.0, 1.0]]
    } else if qform_code > 0 {
        qform_affine(quat, qoff, &pixdim)
    } else {
        let mut m = crate::math::identity();
        for k in 0..3 {
            m[k][k] = if pixdim[k + 1] > 0.0 { pixdim[k + 1] } else { 1.0 };
        }
        m
    };

    let nvals: usize = dims.iter().product();
    let start = if vox_offset == 0 { if v2 { 544 } else { 352 } } else { vox_offset };

    if datatype == 128 || datatype == 2304 {
        let nc = if datatype == 128 { 3 } else { 4 };
        let need = start + nvals * nc;
        if b.len() < need {
            return Err("NIfTI: truncated data".into());
        }
        let nvox = dims.iter().take(3).product::<usize>();
        let src = &b[start..];
        let rgba = (0..nvox)
            .map(|i| {
                let p = &src[i * nc..];
                [p[0], p[1], p[2], if nc == 4 { p[3] } else { 255 }]
            })
            .collect::<Vec<_>>();
        let data = rgba.iter().map(|c| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32).collect();
        return Ok(Image { dims: dims[..3.min(dims.len())].to_vec(), affine, data, intent_code: intent, integral: false, rgba: Some(rgba) });
    }

    let dt = match datatype {
        2 => DType::U8,
        4 => DType::I16,
        8 => DType::I32,
        16 => DType::F32,
        64 => DType::F64,
        256 => DType::I8,
        512 => DType::U16,
        768 => DType::U32,
        1024 => DType::I64,
        1280 => DType::U64,
        d => return Err(format!("NIfTI: unsupported datatype {d}")),
    };
    let need = start + nvals * dt.size();
    if b.len() < need {
        return Err(format!("NIfTI: truncated data ({} < {} bytes)", b.len(), need));
    }
    let mut data = dt.convert(&b[start..need], le);
    let mut integral = dt.integral();
    if slope != 0.0 && slope.is_finite() && !(slope == 1.0 && inter == 0.0) {
        let (s, i) = (slope as f32, inter as f32);
        data.iter_mut().for_each(|v| *v = *v * s + i);
        integral = integral && slope.fract() == 0.0 && inter.fract() == 0.0;
    }
    Ok(Image { dims, affine, data, intent_code: intent, integral, rgba: None })
}

fn qform_affine(q: [f64; 3], off: [f64; 3], pixdim: &[f64]) -> M4 {
    let (b, c, d) = (q[0], q[1], q[2]);
    let a = (1.0 - (b * b + c * c + d * d)).max(0.0).sqrt();
    let r = [
        [a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c)],
        [2.0 * (b * c + a * d), a * a + c * c - b * b - d * d, 2.0 * (c * d - a * b)],
        [2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a + d * d - c * c - b * b],
    ];
    let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    let s = [pixdim[1], pixdim[2], pixdim[3] * qfac];
    let mut m = crate::math::identity();
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j] * if s[j] != 0.0 { s[j] } else { 1.0 };
        }
        m[i][3] = off[i];
    }
    m
}

/// Write a NIfTI-1 float32 image (used by tests).
#[cfg(test)]
pub fn write_f32(dims: [usize; 3], affine: &M4, data: &[f32]) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    h[0..4].copy_from_slice(&348i32.to_le_bytes());
    let d: [i16; 8] = [3, dims[0] as i16, dims[1] as i16, dims[2] as i16, 1, 1, 1, 1];
    for (i, v) in d.iter().enumerate() {
        h[40 + 2 * i..42 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    h[70..72].copy_from_slice(&16i16.to_le_bytes());
    h[72..74].copy_from_slice(&32i16.to_le_bytes());
    h[108..112].copy_from_slice(&352f32.to_le_bytes());
    h[254..256].copy_from_slice(&1i16.to_le_bytes());
    for r in 0..3 {
        for c in 0..4 {
            let o = 280 + 16 * r + 4 * c;
            h[o..o + 4].copy_from_slice(&(affine[r][c] as f32).to_le_bytes());
        }
    }
    h[344..348].copy_from_slice(b"n+1\0");
    for v in data {
        h.extend_from_slice(&v.to_le_bytes());
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let mut aff = crate::math::identity();
        aff[0][0] = -2.0;
        aff[0][3] = 10.0;
        let data: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let img = parse(&write_f32([2, 3, 4], &aff, &data)).unwrap();
        assert_eq!(img.dims, vec![2, 3, 4]);
        assert_eq!(img.data, data);
        assert_eq!(img.affine[0][0], -2.0);
        assert_eq!(img.affine[0][3], 10.0);
    }
}
