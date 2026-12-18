//! TractViewer desktop application.

// No console window on Windows (the command line still works from a terminal: see cli::main).
#![cfg_attr(windows, windows_subsystem = "windows")]

fn main() {
    tractviewer::cli::main()
}
