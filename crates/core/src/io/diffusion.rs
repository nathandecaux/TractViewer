//! Turn raw images into volumes, detecting diffusion models:
//! - Anima DTI: 5D (X,Y,Z,1,6), xx xy yy xz yz zz in the voxel frame
//! - MRtrix DTI (dwi2tensor): 4D with 6 volumes, xx yy zz xy xz yz in the world frame
//! - MRtrix ODF/FOD: 4D with 15, 28, 45... volumes (MRtrix3 SH basis, world frame)

use super::Result;
use super::nifti::Image;
use crate::data::{Array, Model, Volume};
use crate::math::M4;

pub const SH_SIZES: &[usize] = &[15, 28, 45, 66, 91, 120, 153];

/// Rotation part of an affine (columns normalized).
pub fn rotation(a: &M4) -> [[f32; 3]; 3] {
    let mut r = [[0.0f32; 3]; 3];
    for j in 0..3 {
        let n = (a[0][j].powi(2) + a[1][j].powi(2) + a[2][j].powi(2)).sqrt().max(1e-12);
        for i in 0..3 {
            r[i][j] = (a[i][j] / n) as f32;
        }
    }
    r
}

/// Rotate a symmetric tensor (xx yy zz xy xz yz) by R: R D Rᵀ.
pub fn rotate_tensor(t: [f32; 6], r: &[[f32; 3]; 3]) -> [f32; 6] {
    let d = [[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]];
    let mut rd = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rd[i][j] = (0..3).map(|k| r[i][k] * d[k][j]).sum();
        }
    }
    let mut o = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| rd[i][k] * r[j][k]).sum();
        }
    }
    [o[0][0], o[1][1], o[2][2], o[0][1], o[0][2], o[1][2]]
}

/// FA from tensor components, without eigen decomposition.
pub fn fa(t: &[f32; 6]) -> f32 {
    let tr = (t[0] + t[1] + t[2]) / 3.0;
    let off = t[3] * t[3] + t[4] * t[4] + t[5] * t[5];
    let norm2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2] + 2.0 * off;
    if norm2 <= 0.0 {
        return 0.0;
    }
    let dev2 = (t[0] - tr).powi(2) + (t[1] - tr).powi(2) + (t[2] - tr).powi(2) + 2.0 * off;
    ((1.5 * dev2 / norm2).sqrt()).clamp(0.0, 1.0)
}

/// Gather component c of voxel v from a volume-major buffer into voxel-major order.
fn voxel_major(data: &[f32], nvox: usize, ncomp: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nvox * ncomp];
    for c in 0..ncomp {
        let src = &data[c * nvox..(c + 1) * nvox];
        for (v, &x) in src.iter().enumerate() {
            out[v * ncomp + c] = x;
        }
    }
    out
}

pub fn tensor_volume(dims: [usize; 3], affine: M4, tensors: Vec<[f32; 6]>) -> Volume {
    let fa_map: Vec<f32> = tensors.iter().map(fa).collect();
    let md: Vec<f32> = tensors.iter().map(|t| (t[0] + t[1] + t[2]) / 3.0).collect();
    Volume {
        dims,
        affine,
        maps: vec![Array::new("FA", 1, fa_map), Array::new("MD", 1, md)],
        rgba: None,
        model: Some(Model::Tensor(tensors)),
        integral: false,
    }
}

pub fn from_nifti(img: Image, model: Option<&str>) -> Result<Volume> {
    let dims = img.spatial();
    let nvox = dims[0] * dims[1] * dims[2];
    let nc = img.ncomp();
    let model = model.map(|m| m.to_ascii_lowercase());
    if let Some(rgba) = img.rgba {
        return Ok(Volume {
            dims,
            affine: img.affine,
            maps: vec![Array::new("luminance", 1, img.data)],
            rgba: Some(rgba),
            model: None,
            integral: false,
        });
    }
    let scalar = |img: Image| Volume {
        dims,
        affine: img.affine,
        maps: vec![Array::new("intensity", 1, img.data[..nvox].to_vec())],
        rgba: None,
        model: None,
        integral: img.integral,
    };
    if nc == 1 || model.as_deref() == Some("scalar") {
        return Ok(scalar(img));
    }
    let anima_dti = img.dims.len() >= 5 && img.dims[3] == 1 && img.dims[4] == 6;
    if nc == 6 && (anima_dti || img.intent_code == 1005 && img.dims.len() >= 5) && model.as_deref() != Some("odf") {
        // Anima: xx xy yy xz yz zz, voxel frame
        let r = rotation(&img.affine);
        let d = &img.data;
        let t = (0..nvox)
            .map(|v| {
                let c = |k: usize| d[k * nvox + v];
                rotate_tensor([c(0), c(2), c(5), c(1), c(3), c(4)], &r)
            })
            .collect();
        return Ok(tensor_volume(dims, img.affine, t));
    }
    if nc == 6 && model.as_deref() != Some("odf") {
        let d = &img.data;
        let looks_dti = {
            let diag_max = d[..3 * nvox].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            diag_max > 0.0 && diag_max < 0.1
        };
        if model.as_deref() == Some("dti") || looks_dti {
            let t = (0..nvox)
                .map(|v| {
                    let c = |k: usize| d[k * nvox + v];
                    [c(0), c(1), c(2), c(3), c(4), c(5)]
                })
                .collect();
            return Ok(tensor_volume(dims, img.affine, t));
        }
    }
    let n4 = img.dims.get(3).copied().unwrap_or(1);
    if img.dims.len() == 4 && (SH_SIZES.contains(&n4) || (n4 == 6 && model.as_deref() == Some("odf"))) {
        let signed = img.data[nvox..].iter().any(|&v| v < 0.0);
        if model.as_deref() == Some("odf") || signed {
            let l0 = img.data[..nvox].to_vec();
            let coefs = voxel_major(&img.data, nvox, n4);
            return Ok(Volume {
                dims,
                affine: img.affine,
                maps: vec![Array::new("l=0", 1, l0)],
                rgba: None,
                model: Some(Model::Sh { ncoef: n4, coefs }),
                integral: false,
            });
        }
    }
    Ok(scalar(img))
}

pub fn from_nrrd(img: Image) -> Result<Volume> {
    // NRRD tensors (Anima, 6 components) are handled like Anima DTI.
    if img.ncomp() == 6 {
        let mut img = img;
        let d = img.dims.clone();
        img.dims = vec![d[0], d[1], d[2], 1, 6];
        return from_nifti(img, None);
    }
    from_nifti(img, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fa_values() {
        assert!(fa(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) < 1e-6);
        assert!((fa(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
        // rotation invariance
        let r = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let t = [3.0, 1.0, 0.5, 0.2, 0.1, 0.0];
        assert!((fa(&t) - fa(&rotate_tensor(t, &r))).abs() < 1e-5);
        let rt = rotate_tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &r);
        assert!((rt[1] - 1.0).abs() < 1e-6); // x axis -> y axis
    }
}
