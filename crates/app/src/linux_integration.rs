//! Desktop integration of the Linux AppImage (same files and behaviour as the former Python
//! builds, so that their installs keep working).
//!
//! On the first launch of the AppImage ($APPIMAGE set by the AppImage runtime), the app offers
//! to install it: the user picks a folder (default ~/Applications), the AppImage is copied there
//! as TractViewer.AppImage, and a menu entry is created:
//!
//!   ~/.local/share/applications/tractviewer.desktop
//!   ~/.local/share/icons/hicolor/256x256/apps/tractviewer.png
//!
//! The answer is remembered in ~/.config/tractviewer/appimage.json (delete it to be asked
//! again). The menu entry has an "Uninstall" action (`TractViewer.AppImage --uninstall`).

use crate::updater::json;
use std::path::{Path, PathBuf};

const APP_NAME: &str = "TractViewer";
/// Fixed name: the auto-updater replaces it in place.
const FILE_NAME: &str = "TractViewer.AppImage";
const DESKTOP_ID: &str = "tractviewer.desktop";
const ICON_NAME: &str = "tractviewer";
const ICON_PNG: &[u8] = include_bytes!("../../../packaging/icon.png");

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

fn xdg(var: &str, default: &str) -> PathBuf {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => home().join(default),
    }
}

fn config_file() -> PathBuf {
    xdg("XDG_CONFIG_HOME", ".config").join("tractviewer").join("appimage.json")
}

fn desktop_file() -> PathBuf {
    xdg("XDG_DATA_HOME", ".local/share").join("applications").join(DESKTOP_ID)
}

fn icon_file() -> PathBuf {
    xdg("XDG_DATA_HOME", ".local/share").join("icons/hicolor/256x256/apps").join(format!("{ICON_NAME}.png"))
}

pub fn default_dir() -> PathBuf {
    home().join("Applications")
}

pub fn current_appimage() -> Option<PathBuf> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    std::env::var_os("APPIMAGE").filter(|p| !p.is_empty()).map(PathBuf::from)
}

#[derive(Default)]
struct State {
    installed: Option<String>,
    declined: bool,
}

fn load() -> State {
    let Ok(text) = std::fs::read_to_string(config_file()) else { return State::default() };
    let Ok(v) = json::parse(&text) else { return State::default() };
    State {
        installed: v.get("installed").and_then(|x| x.as_str()).map(str::to_string),
        declined: v.get("declined").and_then(|x| x.as_bool()).unwrap_or(false),
    }
}

fn save(s: &State) -> std::io::Result<()> {
    let f = config_file();
    if let Some(d) = f.parent() {
        std::fs::create_dir_all(d)?;
    }
    let installed = match &s.installed {
        Some(p) => json::quote(p),
        None => "null".into(),
    };
    std::fs::write(f, format!("{{\n  \"installed\": {installed},\n  \"declined\": {}\n}}\n", s.declined))
}

pub fn installed_path() -> Option<PathBuf> {
    load().installed.map(PathBuf::from).filter(|p| p.is_file())
}

/// True on the first launch of an AppImage that is neither installed nor declined.
pub fn should_offer() -> bool {
    if current_appimage().is_none() || std::env::var_os("TRACTVIEWER_NO_INTEGRATION").is_some_and(|v| !v.is_empty()) {
        return false;
    }
    let s = load();
    !s.declined && installed_path().is_none()
}

pub fn decline() {
    let mut s = load();
    s.declined = true;
    let _ = save(&s);
}

/// Quoting of a path in an Exec= key (Desktop Entry Specification).
fn quote_exec(path: &Path) -> String {
    let mut s = String::from("\"");
    for c in path.to_string_lossy().chars() {
        if matches!(c, '\\' | '"' | '`' | '$') {
            s.push('\\');
        }
        s.push(c);
    }
    s.push('"');
    s
}

fn desktop_entry(appimage: &Path) -> String {
    let exe = quote_exec(appimage);
    format!(
        "[Desktop Entry]
Type=Application
Name={APP_NAME}
Comment=Tractography, surface and NIfTI viewer
Exec={exe} %F
TryExec={}
Icon={ICON_NAME}
Terminal=false
Categories=Science;MedicalSoftware;Graphics;
StartupWMClass={APP_NAME}
Actions=Uninstall;

[Desktop Action Uninstall]
Name=Uninstall {APP_NAME}
Exec={exe} --uninstall
",
        appimage.display()
    )
}

fn write_desktop_entry(appimage: &Path) -> std::io::Result<()> {
    let icon = icon_file();
    if let Some(d) = icon.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(&icon, ICON_PNG)?;
    let target = desktop_file();
    if let Some(d) = target.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(&target, desktop_entry(appimage))?;
    set_mode(&target, 0o755);
    refresh_menus();
    Ok(())
}

fn set_mode(_p: &Path, _mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(_p, std::fs::Permissions::from_mode(_mode));
    }
}

fn refresh_menus() {
    let apps = desktop_file().parent().map(Path::to_path_buf).unwrap_or_default();
    let icons = xdg("XDG_DATA_HOME", ".local/share").join("icons/hicolor");
    let quiet = |cmd: &str, args: &[&std::ffi::OsStr]| {
        let _ = std::process::Command::new(cmd)
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    };
    quiet("update-desktop-database", &[apps.as_os_str()]);
    quiet("gtk-update-icon-cache", &["-q".as_ref(), "-t".as_ref(), icons.as_os_str()]);
}

/// Copy the running AppImage into `folder` and create the menu entry. Returns the new path,
/// which the auto-updater must target from now on.
pub fn install(folder: &Path) -> Result<PathBuf, String> {
    let source = current_appimage().ok_or("not running from an AppImage")?;
    let err = |e: std::io::Error| e.to_string();
    std::fs::create_dir_all(folder).map_err(err)?;
    let target = folder.join(FILE_NAME);
    let same = matches!((source.canonicalize(), target.canonicalize()), (Ok(a), Ok(b)) if a == b);
    if !same {
        let tmp = folder.join(format!(".{FILE_NAME}.part"));
        std::fs::copy(&source, &tmp).map_err(err)?;
        set_mode(&tmp, 0o755);
        std::fs::rename(&tmp, &target).map_err(err)?;
    }
    write_desktop_entry(&target).map_err(err)?;
    save(&State { installed: Some(target.to_string_lossy().into_owned()), declined: false }).map_err(err)?;
    Ok(target)
}

/// Installed copy: rewrite the menu entry if it was removed (e.g. menu cleanup).
pub fn refresh() {
    if current_appimage().is_none() {
        return;
    }
    if let Some(p) = installed_path() {
        if !desktop_file().is_file() {
            let _ = write_desktop_entry(&p);
        }
    }
}

/// Remove the menu entry, the icon and the installed AppImage.
pub fn uninstall() -> String {
    let mut removed = Vec::new();
    let installed = installed_path();
    for f in [Some(desktop_file()), Some(icon_file()), installed, Some(config_file())].into_iter().flatten() {
        if f.is_file() && std::fs::remove_file(&f).is_ok() {
            removed.push(f.display().to_string());
        }
    }
    refresh_menus();
    if removed.is_empty() { "Nothing to remove.".into() } else { format!("Removed:\n  {}", removed.join("\n  ")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exec_quoting() {
        assert_eq!(quote_exec(Path::new("/a b/$x\"y")), "\"/a b/\\$x\\\"y\"");
        let e = desktop_entry(Path::new("/home/u/Applications/TractViewer.AppImage"));
        assert!(e.contains("Exec=\"/home/u/Applications/TractViewer.AppImage\" --uninstall"));
    }

    /// Writes into $HOME: run it with a throwaway HOME and a fake APPIMAGE file.
    ///   HOME=/tmp/h APPIMAGE=/tmp/h/x.AppImage cargo test -- --ignored install_roundtrip
    #[test]
    #[ignore]
    fn install_roundtrip() {
        assert!(should_offer());
        let target = install(&default_dir()).unwrap();
        assert!(target.is_file() && desktop_file().is_file() && icon_file().is_file());
        assert_eq!(installed_path(), Some(target.clone()));
        assert!(!should_offer());
        let msg = uninstall();
        assert!(msg.contains("TractViewer.AppImage"), "{msg}");
        assert!(!target.exists() && !desktop_file().exists() && !config_file().exists());
        decline();
        assert!(!should_offer());
    }
}
