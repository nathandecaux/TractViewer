//! TractViewer core: file readers, scene data and CPU geometry, without any GUI.
//!
//! Used by the application (`crates/app`), the Python module and the web build.

pub mod camera;
pub mod colormap;
pub mod data;
pub mod demo;
pub mod envelope;
pub mod filters;
pub mod discrete;
pub mod glyphs;
pub mod io;
pub mod iso;
pub mod json;
pub mod math;
pub mod params;
pub mod scene;

/// Version of TractViewer (same for every crate and the Python package).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
