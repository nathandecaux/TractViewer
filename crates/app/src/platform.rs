//! What differs between the desktop and the browser: clock, background work, written files.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub use web_time::Instant;

/// Run `f` in a background thread; in the browser (no threads), right away.
pub fn spawn<F: FnOnce() + Send + 'static>(f: F) {
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::spawn(f);
    #[cfg(target_arch = "wasm32")]
    f();
}

/// A file to write: on disk, or in the browser a download of that name once dropped.
pub fn create(path: &std::path::Path) -> Result<Box<dyn std::io::Write>, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
        Ok(Box::new(std::io::BufWriter::new(f)))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("tractviewer").to_string();
        Ok(Box::new(crate::web::Download { name, data: Vec::new() }))
    }
}

/// Whether captures are saved through a file dialog (desktop) or downloaded (browser).
pub const SAVE_DIALOG: bool = !cfg!(target_arch = "wasm32");
