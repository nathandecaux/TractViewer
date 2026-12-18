//! Embeds the browser build (crates/web/dist, made by crates/web/build.sh) when present, for
//! `tractviewer web` and `tractviewer html` (unavailable without it).

fn main() {
    println!("cargo::rustc-check-cfg=cfg(web_assets)");
    println!("cargo::rerun-if-env-changed=TRACTVIEWER_WEB_DIST");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let web = manifest.join("../web");
    let dist = std::env::var("TRACTVIEWER_WEB_DIST").map(std::path::PathBuf::from).unwrap_or_else(|_| web.join("dist"));
    println!("cargo::rerun-if-changed={}", if dist.exists() { dist.display() } else { web.display() });
    let files = ["index.html", "tractviewer_web.js", "tractviewer_web_bg.wasm"];
    if files.iter().all(|f| dist.join(f).is_file()) {
        let dist = dist.canonicalize().unwrap();
        println!("cargo::rustc-cfg=web_assets");
        println!("cargo::rustc-env=TV_WEB_DIST={}", dist.display());
    } else {
        println!("cargo::warning=crates/web/dist missing (run crates/web/build.sh): `tractviewer web` and `html` will be unavailable");
    }
}
