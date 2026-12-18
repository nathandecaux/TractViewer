//! TractViewer: tractograms, meshes and NIfTI volumes in a light native window.
//!
//! The desktop binary (`src/main.rs`) and the Android library (`crates/android`) both use this
//! crate. Readers and scene data live in `tractviewer-core`, re-exported here.

pub use tractviewer_core::{camera, colormap, data, demo, discrete, envelope, filters, glyphs, io, iso, json, math, params, scene};

pub mod app;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
pub mod filebrowser;
#[cfg(all(target_os = "linux", not(target_os = "android")))]
pub mod headless;
pub mod linux_integration;
#[cfg(not(target_arch = "wasm32"))]
pub mod mcp;
pub mod platform;
pub mod render;
pub mod ui;
#[cfg(not(target_arch = "wasm32"))]
pub mod webserver;
pub mod updater;

#[cfg(target_os = "android")]
pub mod android;
#[cfg(target_arch = "wasm32")]
pub mod web;

/// Version of the application (same as the Python package, see packaging/bump_version.py).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
