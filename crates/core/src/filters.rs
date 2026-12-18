//! Dataset filters applied at loading (`threshold=`, `type=` parameters).

use crate::data::{Array, Data};

/// Keep the streamlines (tractograms) or triangles (meshes) whose value of `array` lies in
/// [lo, hi]: for a point array, at least one of their points (like pyvista's `threshold`); for a
/// streamline / cell array, their value. Volumes: values outside become NaN (not drawn).
pub fn threshold(d: &mut Data, array: &str, lo: f32, hi: f32) -> Result<(), String> {
    let inside = |v: f32| v >= lo && v <= hi;
    let missing = || format!("threshold: no array {array:?}");
    match d {
        Data::Tracts(t) => {
            let keep: Vec<bool> = if let Some(a) = t.point_arrays.iter().find(|a| a.name == array) {
                (0..t.n_streamlines()).map(|i| (t.offsets[i]..t.offsets[i + 1]).any(|p| inside(a.scalar(p)))).collect()
            } else if let Some(a) = t.streamline_arrays.iter().find(|a| a.name == array) {
                (0..t.n_streamlines()).map(|i| inside(a.scalar(i))).collect()
            } else {
                return Err(missing());
            };
            let mut out = crate::data::Tractogram::new();
            out.subsampled = t.subsampled;
            let mut pa: Vec<Array> = t.point_arrays.iter().map(|a| Array::new(a.name.clone(), a.ncomp, Vec::new())).collect();
            let mut sa: Vec<Array> = t.streamline_arrays.iter().map(|a| Array::new(a.name.clone(), a.ncomp, Vec::new())).collect();
            for i in (0..t.n_streamlines()).filter(|&i| keep[i]) {
                let (s, e) = (t.offsets[i], t.offsets[i + 1]);
                out.push(&t.points[s..e]);
                for (dst, src) in pa.iter_mut().zip(&t.point_arrays) {
                    dst.data.extend_from_slice(&src.data[s * src.ncomp..e * src.ncomp]);
                }
                for (dst, src) in sa.iter_mut().zip(&t.streamline_arrays) {
                    dst.data.extend_from_slice(&src.data[i * src.ncomp..(i + 1) * src.ncomp]);
                }
            }
            out.point_arrays = pa;
            out.streamline_arrays = sa;
            *t = out;
        }
        Data::Mesh(m) => {
            let keep: Vec<bool> = if let Some(a) = m.point_arrays.iter().find(|a| a.name == array) {
                m.triangles.iter().map(|t| t.iter().any(|&p| inside(a.scalar(p as usize)))).collect()
            } else if let Some(a) = m.cell_arrays.iter().find(|a| a.name == array) {
                m.triangles.iter().enumerate().map(|(k, _)| inside(a.scalar(m.tri_cell.get(k).copied().unwrap_or(k as u32) as usize))).collect()
            } else {
                return Err(missing());
            };
            let mut k = 0;
            m.triangles.retain(|_| {
                k += 1;
                keep[k - 1]
            });
            if m.tri_cell.len() == keep.len() {
                let mut k = 0;
                m.tri_cell.retain(|_| {
                    k += 1;
                    keep[k - 1]
                });
            }
        }
        Data::Volume(v) => {
            let a = v.maps.iter_mut().find(|a| a.name == array).ok_or_else(missing)?;
            for x in a.data.iter_mut() {
                if !inside(*x) {
                    *x = f32::NAN;
                }
            }
        }
    }
    Ok(())
}

/// `type=int`: round the values of an array (classes then fall on integers).
pub fn cast(d: &mut Data, array: Option<&str>, ty: &str) {
    if ty != "int" {
        return;
    }
    let arrays: Vec<&mut Array> = match d {
        Data::Tracts(t) => t.point_arrays.iter_mut().chain(t.streamline_arrays.iter_mut()).collect(),
        Data::Mesh(m) => m.point_arrays.iter_mut().chain(m.cell_arrays.iter_mut()).collect(),
        Data::Volume(v) => v.maps.iter_mut().collect(),
    };
    for a in arrays.into_iter().filter(|a| array.is_none_or(|n| a.name == n)) {
        a.data.iter_mut().for_each(|x| *x = x.round());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Tractogram;
    #[test]
    fn threshold_tracts() {
        let mut t = Tractogram::new();
        t.push(&[[0.0; 3], [1.0, 0.0, 0.0]]);
        t.push(&[[0.0; 3], [5.0, 0.0, 0.0], [9.0, 0.0, 0.0]]);
        t.streamline_arrays.push(Array::new("len", 1, vec![1.0, 9.0]));
        t.point_arrays.push(Array::new("x", 1, vec![0.0, 1.0, 0.0, 5.0, 9.0]));
        let mut d = Data::Tracts(t.clone());
        threshold(&mut d, "len", 5.0, 10.0).unwrap();
        let Data::Tracts(r) = &d else { panic!() };
        assert_eq!(r.n_streamlines(), 1);
        assert_eq!(r.point_arrays[0].data, vec![0.0, 5.0, 9.0]);
        let mut d = Data::Tracts(t);
        threshold(&mut d, "x", 0.5, 1.5).unwrap();
        let Data::Tracts(r) = &d else { panic!() };
        assert_eq!(r.n_streamlines(), 1);
        assert_eq!(r.streamline_arrays[0].data, vec![1.0]);
        assert!(threshold(&mut d, "nope", 0.0, 1.0).is_err());
    }
}
