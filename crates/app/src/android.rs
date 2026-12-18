//! Android: NativeActivity entry point (see android/ for the APK).
//!
//! The app starts with the demo scene. Files can be opened from the app's folder
//! (Android/data/io.github.nathandecaux.tractviewer/files, reachable over USB or with a file
//! manager) without any storage permission.

pub use winit::platform::android::activity::AndroidApp;

unsafe extern "C" {
    fn __android_log_write(prio: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
}

/// Message in logcat (`adb logcat -s TractViewer`): stdout and stderr go nowhere on Android.
pub fn log(msg: &str) {
    let text = std::ffi::CString::new(msg.replace('\0', " ")).unwrap_or_default();
    // 4 = ANDROID_LOG_INFO
    unsafe { __android_log_write(4, c"TractViewer".as_ptr(), text.as_ptr()) };
}

pub fn main(app: AndroidApp) {
    std::panic::set_hook(Box::new(|p| log(&format!("panic: {p}"))));
    let dir = app.external_data_path().or_else(|| app.internal_data_path());
    let android = app.clone();
    let options = eframe::NativeOptions {
        android_app: Some(app),
        depth_buffer: 24,
        ..Default::default()
    };
    let r = eframe::run_native(
        "TractViewer",
        options,
        Box::new(move |cc| {
            let mut a = crate::app::App::new(Vec::new(), crate::io::Options::default(), &cc.egui_ctx);
            a.mobile = true;
            a.android = Some(android);
            if let Some(d) = dir {
                let _ = std::fs::create_dir_all(&d);
                a.set_start_dir(d);
            }
            a.load_demo();
            Ok(Box::new(a))
        }),
    );
    if let Err(e) = r {
        log(&format!("eframe: {e}"));
    }
}
