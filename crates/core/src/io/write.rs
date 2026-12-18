//! Writers for lighter copies of the data (standalone pages, `tractviewer html --preview`):
//! subsampled tractograms as binary VTK, decimated NIfTI images.

use super::nifti::Image;
use crate::data::{Array, Tractogram};

/// At most `max_streamlines` streamlines (a uniform, reproducible subset) of at most
/// `max_points` points each (evenly spaced, ends kept).
pub fn subsample(t: &Tractogram, max_streamlines: Option<usize>, max_points: Option<usize>) -> Tractogram {
    let n = t.n_streamlines();
    let keep: Vec<usize> = match max_streamlines {
        Some(m) if m < n => {
            // evenly spread over a shuffled order: no bias towards the start of the file
            let mut order: Vec<usize> = (0..n).collect();
            let mut rng = super::Rng::new(7);
            for i in (1..n).rev() {
                let j = (rng.next_f64() * (i + 1) as f64) as usize;
                order.swap(i, j.min(i));
            }
            let mut k = order[..m].to_vec();
            k.sort_unstable();
            k
        }
        _ => (0..n).collect(),
    };
    let mut out = Tractogram::new();
    let mut pa: Vec<Vec<f32>> = t.point_arrays.iter().map(|_| Vec::new()).collect();
    let mut sa: Vec<Vec<f32>> = t.streamline_arrays.iter().map(|_| Vec::new()).collect();
    let mut pts = Vec::new();
    for &s in &keep {
        let (a, b) = (t.offsets[s], t.offsets[s + 1]);
        let len = b - a;
        let idx: Vec<usize> = match max_points {
            Some(m) if len > m && m >= 2 => (0..m).map(|i| a + (i * (len - 1) + (m - 1) / 2) / (m - 1)).collect(),
            _ => (a..b).collect(),
        };
        pts.clear();
        pts.extend(idx.iter().map(|&i| t.points[i]));
        out.push(&pts);
        for (dst, src) in pa.iter_mut().zip(&t.point_arrays) {
            for &i in &idx {
                dst.extend_from_slice(&src.data[i * src.ncomp..(i + 1) * src.ncomp]);
            }
        }
        for (dst, src) in sa.iter_mut().zip(&t.streamline_arrays) {
            dst.extend_from_slice(&src.data[s * src.ncomp..(s + 1) * src.ncomp]);
        }
    }
    out.point_arrays = t.point_arrays.iter().zip(pa).map(|(a, d)| Array::new(a.name.clone(), a.ncomp, d)).collect();
    out.streamline_arrays = t.streamline_arrays.iter().zip(sa).map(|(a, d)| Array::new(a.name.clone(), a.ncomp, d)).collect();
    out
}

/// Binary legacy VTK polydata (lines), point arrays as POINT_DATA and streamline arrays as
/// CELL_DATA fields. `only`: keep this array alone (preview pages).
pub fn vtk_tracts(t: &Tractogram, only: Option<&str>) -> Vec<u8> {
    let n = t.points.len();
    let ns = t.n_streamlines();
    let mut b = format!("# vtk DataFile Version 3.0\ntractviewer\nBINARY\nDATASET POLYDATA\nPOINTS {n} float\n").into_bytes();
    for p in &t.points {
        for x in p {
            b.extend_from_slice(&x.to_be_bytes());
        }
    }
    b.extend_from_slice(format!("\nLINES {ns} {}\n", ns + n).as_bytes());
    for s in 0..ns {
        let (a, e) = (t.offsets[s], t.offsets[s + 1]);
        b.extend_from_slice(&((e - a) as i32).to_be_bytes());
        for i in a..e {
            b.extend_from_slice(&(i as i32).to_be_bytes());
        }
    }
    let field = |b: &mut Vec<u8>, kind: &str, count: usize, arrays: &[Array]| {
        let arrays: Vec<&Array> = arrays.iter().filter(|a| only.is_none_or(|o| o == a.name)).collect();
        if arrays.is_empty() {
            return;
        }
        b.extend_from_slice(format!("\n{kind} {count}\nFIELD FieldData {}\n", arrays.len()).as_bytes());
        for a in arrays {
            let name: String = a.name.chars().map(|c| if c.is_whitespace() { '_' } else { c }).collect();
            b.extend_from_slice(format!("{name} {} {count} float\n", a.ncomp).as_bytes());
            for x in &a.data {
                b.extend_from_slice(&x.to_be_bytes());
            }
            b.push(b'\n');
        }
    };
    field(&mut b, "POINT_DATA", n, &t.point_arrays);
    field(&mut b, "CELL_DATA", ns, &t.streamline_arrays);
    b
}

/// The image with every `step`-th voxel along x, y, z (all volumes / components kept), the
/// smallest step that gives at most `max_voxels` voxels; None when it is already small enough.
pub fn decimate(img: &Image, max_voxels: usize) -> Option<Image> {
    let [nx, ny, nz] = img.spatial();
    if nx * ny * nz <= max_voxels || img.rgba.is_some() {
        return None;
    }
    let mut step = 2;
    while nx.div_ceil(step) * ny.div_ceil(step) * nz.div_ceil(step) > max_voxels {
        step += 1;
    }
    let (mx, my, mz) = (nx.div_ceil(step), ny.div_ceil(step), nz.div_ceil(step));
    let nvox = nx * ny * nz;
    let ncomp = img.data.len() / nvox.max(1);
    let mut data = Vec::with_capacity(mx * my * mz * ncomp);
    for c in 0..ncomp {
        for z in (0..nz).step_by(step) {
            for y in (0..ny).step_by(step) {
                for x in (0..nx).step_by(step) {
                    data.push(img.data[c * nvox + x + nx * (y + ny * z)]);
                }
            }
        }
    }
    let mut affine = img.affine;
    for row in affine.iter_mut().take(3) {
        for v in row.iter_mut().take(3) {
            *v *= step as f64;
        }
    }
    let mut dims = img.dims.clone();
    dims[0] = mx;
    if dims.len() > 1 {
        dims[1] = my;
    }
    if dims.len() > 2 {
        dims[2] = mz;
    }
    Some(Image { dims, affine, data, intent_code: img.intent_code, integral: img.integral, rgba: None })
}

/// NIfTI-1 single file, float32, with the affine as sform.
pub fn nifti(img: &Image) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    let put_i32 = |h: &mut Vec<u8>, o: usize, v: i32| h[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let put_i16 = |h: &mut Vec<u8>, o: usize, v: i16| h[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put_f32 = |h: &mut Vec<u8>, o: usize, v: f32| h[o..o + 4].copy_from_slice(&v.to_le_bytes());
    put_i32(&mut h, 0, 348);
    put_i16(&mut h, 40, img.dims.len() as i16);
    for (k, d) in img.dims.iter().enumerate().take(7) {
        put_i16(&mut h, 42 + 2 * k, *d as i16);
    }
    put_i16(&mut h, 68, img.intent_code as i16);
    put_i16(&mut h, 70, 16); // float32
    put_i16(&mut h, 72, 32);
    let a = &img.affine;
    put_f32(&mut h, 76, 1.0); // qfac
    for k in 0..3 {
        let s = (a[0][k].powi(2) + a[1][k].powi(2) + a[2][k].powi(2)).sqrt();
        put_f32(&mut h, 80 + 4 * k, s as f32);
    }
    for k in 3..8 {
        put_f32(&mut h, 80 + 4 * k, 1.0);
    }
    put_f32(&mut h, 108, 352.0); // vox_offset
    put_f32(&mut h, 112, 1.0); // scl_slope
    h[123] = 10; // xyzt_units: mm, s
    put_i16(&mut h, 254, 1); // sform_code: scanner
    for r in 0..3 {
        for c in 0..4 {
            put_f32(&mut h, 280 + 16 * r + 4 * c, a[r][c] as f32);
        }
    }
    h[344..348].copy_from_slice(b"n+1\0");
    let mut out = h;
    out.reserve(img.data.len() * 4);
    for v in &img.data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// gzip, for the files embedded in a page.
pub fn gzip(b: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
    e.write_all(b).expect("in memory");
    e.finish().expect("in memory")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Data;

    #[test]
    fn tracts_round_trip() {
        let mut t = Tractogram::new();
        for s in 0..10 {
            let pts: Vec<[f32; 3]> = (0..50).map(|i| [i as f32, s as f32, 0.0]).collect();
            t.push(&pts);
        }
        t.point_arrays.push(Array::new("fa value", 1, (0..500).map(|i| i as f32).collect()));
        t.streamline_arrays.push(Array::new("bundle", 1, (0..10).map(|i| i as f32).collect()));
        let s = subsample(&t, Some(4), Some(8));
        assert_eq!((s.n_streamlines(), s.points.len()), (4, 32));
        assert_eq!(s.points[7][0], 49.0); // ends kept
        let back = super::super::load_bytes("x.vtk", gzip(&vtk_tracts(&s, None)), &Default::default()).unwrap();
        let Data::Tracts(b) = &back[0] else { panic!("not tracts") };
        assert_eq!(b.points, s.points);
        assert_eq!(b.point_arrays[0].name, "fa_value");
        assert_eq!(b.point_arrays[0].data, s.point_arrays[0].data);
        assert_eq!(b.streamline_arrays[0].data, s.streamline_arrays[0].data);
        let only = super::super::load_bytes("x.vtk", vtk_tracts(&s, Some("bundle")), &Default::default()).unwrap();
        let Data::Tracts(o) = &only[0] else { panic!() };
        assert!(o.point_arrays.is_empty() && o.streamline_arrays.len() == 1);
    }

    #[test]
    fn nifti_round_trip() {
        let mut affine = [[0.0; 4]; 4];
        affine[0][0] = -2.0;
        affine[1][1] = 2.0;
        affine[2][2] = 2.5;
        affine[0][3] = 90.0;
        affine[3][3] = 1.0;
        let img = Image { dims: vec![10, 8, 6], affine, data: (0..480).map(|i| i as f32).collect(), intent_code: 0, integral: false, rgba: None };
        let d = decimate(&img, 100).unwrap();
        assert_eq!(d.dims, vec![5, 4, 3]); // step 2
        assert_eq!(d.data[1], 2.0);
        let back = super::super::nifti::parse(&nifti(&d)).unwrap();
        assert_eq!(back.dims, d.dims);
        assert_eq!(back.data, d.data);
        assert_eq!(back.affine[0][0], -4.0);
        assert_eq!(back.affine[0][3], 90.0);
        assert!(decimate(&img, 1000).is_none());
    }
}
