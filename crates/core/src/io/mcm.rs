//! Anima multi-compartment models: `.mcmx` (zip archive) or `.mcm` (XML next to a folder
//! holding the NRRD/NIfTI compartment images).

use super::nifti::Image;
use super::{Result, xml, zip};
use crate::data::{Array, Model, Volume};
use std::path::Path;

fn load_image(name: &str, bytes: Vec<u8>) -> Result<Image> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".nrrd") || lower.ends_with(".nhdr") {
        super::nrrd::parse(&bytes, None)
    } else {
        super::nifti::parse(&super::maybe_gunzip(bytes)?)
    }
}

pub fn load(path: &Path) -> Result<Volume> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".mcmx") {
        return parse_mcmx(std::fs::read(path).map_err(|e| e.to_string())?);
    }
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    build(
        text,
        Box::new(move |f: &str| {
            for c in [dir.join(&stem).join(f), dir.join(f)] {
                if c.exists() {
                    return std::fs::read(&c).map_err(|e| e.to_string());
                }
            }
            Err(format!("MCM: missing {f}"))
        }),
    )
}

/// A `.mcmx` archive from its bytes.
pub fn parse_mcmx(bytes: Vec<u8>) -> Result<Volume> {
    let (xml_text, fetch): (String, Box<dyn Fn(&str) -> Result<Vec<u8>>>) = {
        let ar = zip::Archive::new(bytes)?;
        let mcm = ar.entries.iter().find(|e| e.name.ends_with(".mcm")).ok_or("MCMX: no .mcm file in the archive")?;
        let mcm_name = mcm.name.clone();
        let text = String::from_utf8_lossy(&ar.read(&mcm_name)?).to_string();
        let folder = mcm_name.trim_end_matches(".mcm").to_string();
        let names: Vec<String> = ar.entries.iter().map(|e| e.name.clone()).collect();
        (
            text,
            Box::new(move |f: &str| {
                let base = Path::new(&mcm_name).parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
                let cands = [format!("{folder}/{f}"), if base.is_empty() { f.to_string() } else { format!("{base}/{f}") }, f.to_string()];
                for c in cands.iter() {
                    if names.contains(c) {
                        return ar.read(c);
                    }
                }
                // fall back to a basename match
                let n = names.iter().find(|n| n.ends_with(&format!("/{f}"))).ok_or_else(|| format!("MCMX: missing {f}"))?;
                ar.read(n)
            }),
        )
    };
    build(xml_text, fetch)
}

fn build(xml_text: String, fetch: Box<dyn Fn(&str) -> Result<Vec<u8>>>) -> Result<Volume> {
    let root = xml::parse(&xml_text)?;
    let wname = root.child("Weights").map(|w| w.text.trim().to_string()).ok_or("MCM: no Weights")?;
    let weights = load_image(&wname, fetch(&wname)?)?;
    let dims = weights.spatial();
    let nvox = dims[0] * dims[1] * dims[2];
    let affine = weights.affine;
    let r = super::diffusion::rotation(&affine);

    let mut maps: Vec<Array> = Vec::new();
    let mut tensors: Vec<Vec<[f32; 6]>> = Vec::new();
    let mut tweights: Vec<Vec<f32>> = Vec::new();
    let mut af = vec![0.0f32; nvox];
    let comps: Vec<_> = root.children_named("Compartment").collect();
    for (k, c) in comps.iter().enumerate() {
        let ty = c.child("Type").map(|t| t.text.trim().to_string()).unwrap_or_else(|| format!("c{k}"));
        let w: Vec<f32> = if k < weights.ncomp() { weights.data[k * nvox..(k + 1) * nvox].to_vec() } else { vec![0.0; nvox] };
        let file = c.child("FileName").map(|f| f.text.trim().to_string());
        let img = match file {
            Some(f) => Some(load_image(&f, fetch(&f)?)?),
            None => None,
        };
        let is_tensor = img.as_ref().map(|i| i.ncomp() >= 6).unwrap_or(false);
        if is_tensor {
            let img = img.unwrap();
            if img.spatial() != dims {
                return Err("MCM: compartment and weight images differ in size".into());
            }
            let d = &img.data;
            // Anima vector: xx xy yy xz yz zz (voxel frame)
            let t: Vec<[f32; 6]> = (0..nvox)
                .map(|v| {
                    let g = |q: usize| d[q * nvox + v];
                    super::diffusion::rotate_tensor([g(0), g(2), g(5), g(1), g(3), g(4)], &r)
                })
                .collect();
            for (a, x) in af.iter_mut().zip(&w) {
                *a += x;
            }
            maps.push(Array::new(format!("weight_{}", tensors.len()), 1, w.clone()));
            tensors.push(t);
            tweights.push(w);
        } else {
            maps.push(Array::new(format!("weight_{ty}"), 1, w));
        }
    }
    maps.insert(0, Array::new("anisotropic fraction", 1, af));
    Ok(Volume { dims, affine, maps, rgba: None, model: Some(Model::Mcm { tensors, weights: tweights }), integral: false })
}
