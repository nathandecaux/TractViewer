//! Android entry point: NativeActivity loads libtractviewer.so and calls `android_main`.

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
fn android_main(app: tractviewer::android::AndroidApp) {
    tractviewer::android::main(app);
}
