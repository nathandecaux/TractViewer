//! PNG images as a single-slice RGBA volume (1 mm pixels, in the z = 0 plane).

use super::Result;
use crate::data::{Array, Volume};
use std::path::Path;

pub fn load(path: &Path) -> Result<Volume> {
    parse(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
}

pub fn parse(bytes: &[u8]) -> Result<Volume> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info().map_err(|e| format!("PNG: {e}"))?;
    let mut buf = vec![0u8; r.output_buffer_size().ok_or("PNG: image too large")?];
    let info = r.next_frame(&mut buf).map_err(|e| format!("PNG: {e}"))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let nc = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("PNG: unexpected indexed image".into()),
    };
    let mut rgba = vec![[0u8; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = &buf[(y * w + x) * nc..];
            let c = match nc {
                1 => [p[0], p[0], p[0], 255],
                2 => [p[0], p[0], p[0], p[1]],
                3 => [p[0], p[1], p[2], 255],
                _ => [p[0], p[1], p[2], p[3]],
            };
            // flip rows: voxel y grows upwards
            rgba[(h - 1 - y) * w + x] = c;
        }
    }
    let lum = rgba.iter().map(|c| 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32).collect();
    Ok(Volume {
        dims: [w, h, 1],
        affine: crate::math::identity(),
        maps: vec![Array::new("luminance", 1, lum)],
        rgba: Some(rgba),
        model: None,
        integral: false,
    })
}
