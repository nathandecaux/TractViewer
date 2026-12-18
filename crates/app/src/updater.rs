//! Auto-updater of the packaged application (GitHub Releases), like the one of the Python app.
//!
//! Only active for the install types it knows how to replace:
//!
//!   Windows  installed with the Inno Setup installer   -> runs the new installer silently
//!   macOS    TractViewer.app                            -> replaces the bundle, relaunches
//!   Linux    AppImage ($APPIMAGE)                       -> replaces the file, relaunches
//!
//! Other cases (cargo build, portable copies) are never modified. Release assets are matched
//! by name (see .github/workflows/desktop.yml):
//!
//!   TractViewer-<version>-windows-x64-setup.exe
//!   TractViewer-<version>-macos-<arm64|x86_64>.zip
//!   TractViewer-<version>-linux-x86_64.AppImage
//!
//! The network goes through `curl` (Windows 10+, macOS and Linux have it): no TLS stack in
//! the binary. Disable with TRACTVIEWER_NO_UPDATE=1.

use std::path::{Path, PathBuf};
use std::process::Command;

const REPO_DEFAULT: &str = "nathandecaux/TractViewer";

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    WindowsInstaller,
    /// The .app bundle containing the executable.
    MacApp(PathBuf),
    /// The AppImage file ($APPIMAGE).
    AppImage(PathBuf),
}

#[derive(Clone, Debug)]
pub struct Update {
    pub version: String,
    pub url: String,
    pub name: String,
    pub size: u64,
    pub notes_url: String,
}

/// "v1.2.3" / "1.2.3-rc1" -> [1, 2, 3]. Non-numeric suffixes are ignored.
pub fn parse_version(text: &str) -> Vec<u64> {
    let core = text.trim_start_matches(['v', 'V']).split(['-', '+']).next().unwrap_or("");
    let v: Vec<u64> = core.split('.').take(3).filter_map(|p| p.trim().parse().ok()).collect();
    if v.is_empty() { vec![0] } else { v }
}

pub fn is_newer(remote: &str, local: &str) -> bool {
    parse_version(remote) > parse_version(local)
}

fn arch() -> &'static str {
    if cfg!(target_arch = "aarch64") { "arm64" } else { "x86_64" }
}

/// How this copy was installed, when it can update itself.
pub fn install_kind() -> Option<Kind> {
    if std::env::var_os("TRACTVIEWER_NO_UPDATE").is_some_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    if cfg!(target_os = "linux") {
        return std::env::var_os("APPIMAGE").map(|p| Kind::AppImage(PathBuf::from(p)));
    }
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    if cfg!(windows) {
        let dir = exe.parent()?;
        let installed = std::fs::read_dir(dir).ok()?.flatten().any(|e| {
            let n = e.file_name().to_string_lossy().to_ascii_lowercase();
            n.starts_with("unins") && n.ends_with(".exe")
        });
        return installed.then_some(Kind::WindowsInstaller);
    }
    if cfg!(target_os = "macos") {
        return exe.ancestors().find(|p| p.extension().is_some_and(|e| e == "app")).map(|p| Kind::MacApp(p.to_path_buf()));
    }
    None
}

fn asset_suffix(kind: &Kind) -> String {
    match kind {
        Kind::WindowsInstaller => "-windows-x64-setup.exe".into(),
        Kind::MacApp(_) => format!("-macos-{}.zip", arch()),
        Kind::AppImage(_) => format!("-linux-{}.AppImage", arch()),
    }
}

fn curl() -> Command {
    let mut c = Command::new("curl");
    c.args(["-fsSL", "--connect-timeout", "10", "-A", &format!("TractViewer-updater/{}", crate::VERSION)]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    c
}

/// Latest release newer than this version with an asset for this install, or None.
/// Never fails (offline, rate limit, no curl...).
pub fn check(kind: &Kind) -> Option<Update> {
    let repo = std::env::var("TRACTVIEWER_UPDATE_REPO").unwrap_or_else(|_| REPO_DEFAULT.into());
    let out = curl()
        .args(["--max-time", "20", "-H", "Accept: application/vnd.github+json"])
        .arg(format!("https://api.github.com/repos/{repo}/releases/latest"))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let release = json::parse(&String::from_utf8_lossy(&out.stdout)).ok()?;
    find_update(&release, kind, crate::VERSION)
}

fn find_update(release: &json::Value, kind: &Kind, local: &str) -> Option<Update> {
    let tag = release.get("tag_name")?.as_str()?;
    if release.get("draft").and_then(|v| v.as_bool()) == Some(true)
        || release.get("prerelease").and_then(|v| v.as_bool()) == Some(true)
        || !is_newer(tag, local)
    {
        return None;
    }
    let suffix = asset_suffix(kind);
    release.get("assets")?.as_array()?.iter().find_map(|a| {
        let name = a.get("name")?.as_str()?;
        name.ends_with(&suffix).then(|| Update {
            version: tag.trim_start_matches(['v', 'V']).to_string(),
            url: a.get("browser_download_url").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
            name: name.to_string(),
            size: a.get("size").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64,
            notes_url: release.get("html_url").and_then(|v| v.as_str()).unwrap_or_default().to_string(),
        })
    })
}

/// Where `download` writes the update (its size gives the progress).
pub fn download_path(u: &Update) -> PathBuf {
    std::env::temp_dir().join(format!("tractviewer_update_{}", std::process::id())).join(&u.name)
}

pub fn download(u: &Update) -> Result<PathBuf, String> {
    let target = download_path(u);
    std::fs::create_dir_all(target.parent().unwrap()).map_err(|e| e.to_string())?;
    let st = curl().args(["--max-time", "1800", "-o"]).arg(&target).arg(&u.url).status().map_err(|e| format!("curl: {e}"))?;
    if !st.success() {
        return Err(format!("download failed ({st})"));
    }
    let size = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
    if u.size > 0 && size != u.size {
        return Err(format!("incomplete download ({size} / {} bytes)", u.size));
    }
    Ok(target)
}

/// Start the installation of a downloaded update. The application must quit right after:
/// the replacement happens (Windows, macOS) once this process is gone, then the app restarts.
pub fn apply(file: &Path, kind: &Kind) -> Result<(), String> {
    match kind {
        Kind::WindowsInstaller => {
            let mut c = Command::new(file);
            c.args(["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", "/SP-"]);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                c.creation_flags(0x0000_0008 | 0x0000_0200); // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
            }
            c.spawn().map_err(|e| e.to_string())?;
        }
        Kind::MacApp(app) => {
            let staging = file.parent().unwrap().join("new");
            let st = Command::new("/usr/bin/ditto").arg("-x").arg("-k").arg(file).arg(&staging).status().map_err(|e| e.to_string())?;
            if !st.success() {
                return Err("could not extract the update".into());
            }
            let new_app = std::fs::read_dir(&staging)
                .map_err(|e| e.to_string())?
                .flatten()
                .map(|e| e.path())
                .find(|p| p.extension().is_some_and(|e| e == "app"))
                .ok_or("no .app in the update")?;
            let q = |p: &Path| format!("'{}'", p.display().to_string().replace('\'', r"'\''"));
            let (a, old) = (q(app), q(&app.with_extension("app.old")));
            // swap the bundles once this process has exited, then relaunch
            let script = format!(
                "#!/bin/sh\nwhile kill -0 {pid} 2>/dev/null; do sleep 0.5; done\nrm -rf {old}\nmv {a} {old} && mv {new} {a} && rm -rf {old}\n\
                 /usr/bin/xattr -dr com.apple.quarantine {a} 2>/dev/null\nopen {a}\nrm -rf {dir}\n",
                pid = std::process::id(),
                new = q(&new_app),
                dir = q(file.parent().unwrap()),
            );
            let path = file.parent().unwrap().join("update.sh");
            std::fs::write(&path, script).map_err(|e| e.to_string())?;
            Command::new("/bin/sh").arg(&path).spawn().map_err(|e| e.to_string())?;
        }
        Kind::AppImage(current) => {
            // same directory as the target: the rename is atomic, and the running instance
            // keeps its (unlinked) file
            let name = current.file_name().ok_or("bad AppImage path")?.to_string_lossy().to_string();
            let tmp = current.with_file_name(format!(".{name}.update"));
            std::fs::copy(file, &tmp).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
            }
            std::fs::rename(&tmp, current).map_err(|e| e.to_string())?;
            let _ = std::fs::remove_dir_all(file.parent().unwrap());
            Command::new(current).args(std::env::args().skip(1)).spawn().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Minimal JSON reader (enough for the GitHub API).
pub mod json {
    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Value>),
        Obj(Vec<(String, Value)>),
    }

    impl Value {
        pub fn get(&self, k: &str) -> Option<&Value> {
            match self {
                Value::Obj(m) => m.iter().find(|(kk, _)| kk == k).map(|(_, v)| v),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            if let Value::Str(s) = self { Some(s) } else { None }
        }
        pub fn as_bool(&self) -> Option<bool> {
            if let Value::Bool(b) = self { Some(*b) } else { None }
        }
        pub fn as_f64(&self) -> Option<f64> {
            if let Value::Num(n) = self { Some(*n) } else { None }
        }
        pub fn as_array(&self) -> Option<&Vec<Value>> {
            if let Value::Arr(a) = self { Some(a) } else { None }
        }
    }

    /// JSON string literal.
    pub fn quote(s: &str) -> String {
        let mut o = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o.push('"');
        o
    }

    pub fn parse(s: &str) -> Result<Value, String> {
        let mut p = P { b: s.as_bytes(), i: 0 };
        let v = p.value(0)?;
        p.ws();
        if p.i != p.b.len() {
            return Err("trailing characters".into());
        }
        Ok(v)
    }

    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }

    impl P<'_> {
        fn ws(&mut self) {
            while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
        }
        fn lit(&mut self, s: &str, v: Value) -> Result<Value, String> {
            if self.b[self.i..].starts_with(s.as_bytes()) {
                self.i += s.len();
                Ok(v)
            } else {
                Err(format!("bad literal at {}", self.i))
            }
        }
        fn value(&mut self, depth: usize) -> Result<Value, String> {
            if depth > 64 {
                return Err("too deep".into());
            }
            self.ws();
            match self.b.get(self.i) {
                None => Err("unexpected end".into()),
                Some(b'{') => {
                    self.i += 1;
                    let mut m = Vec::new();
                    self.ws();
                    if self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(Value::Obj(m));
                    }
                    loop {
                        self.ws();
                        let Value::Str(k) = self.string()? else { unreachable!() };
                        self.ws();
                        if self.b.get(self.i) != Some(&b':') {
                            return Err(format!("expected ':' at {}", self.i));
                        }
                        self.i += 1;
                        let v = self.value(depth + 1)?;
                        m.push((k, v));
                        self.ws();
                        match self.b.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                return Ok(Value::Obj(m));
                            }
                            _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
                        }
                    }
                }
                Some(b'[') => {
                    self.i += 1;
                    let mut a = Vec::new();
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(Value::Arr(a));
                    }
                    loop {
                        a.push(self.value(depth + 1)?);
                        self.ws();
                        match self.b.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                return Ok(Value::Arr(a));
                            }
                            _ => return Err(format!("expected ',' or ']' at {}", self.i)),
                        }
                    }
                }
                Some(b'"') => self.string(),
                Some(b't') => self.lit("true", Value::Bool(true)),
                Some(b'f') => self.lit("false", Value::Bool(false)),
                Some(b'n') => self.lit("null", Value::Null),
                Some(_) => {
                    let start = self.i;
                    while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                        self.i += 1;
                    }
                    std::str::from_utf8(&self.b[start..self.i])
                        .ok()
                        .and_then(|t| t.parse().ok())
                        .map(Value::Num)
                        .ok_or_else(|| format!("bad value at {start}"))
                }
            }
        }
        fn string(&mut self) -> Result<Value, String> {
            if self.b.get(self.i) != Some(&b'"') {
                return Err(format!("expected a string at {}", self.i));
            }
            self.i += 1;
            let mut out: Vec<u8> = Vec::new();
            loop {
                let c = *self.b.get(self.i).ok_or("unterminated string")?;
                self.i += 1;
                match c {
                    b'"' => return String::from_utf8(out).map(Value::Str).map_err(|e| e.to_string()),
                    b'\\' => {
                        let e = *self.b.get(self.i).ok_or("bad escape")?;
                        self.i += 1;
                        match e {
                            b'n' => out.push(b'\n'),
                            b't' => out.push(b'\t'),
                            b'r' => out.push(b'\r'),
                            b'b' => out.push(8),
                            b'f' => out.push(12),
                            b'u' => {
                                let hex = std::str::from_utf8(self.b.get(self.i..self.i + 4).ok_or("bad \\u")?).map_err(|e| e.to_string())?;
                                let mut cp = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                                self.i += 4;
                                // surrogate pair
                                if (0xD800..0xDC00).contains(&cp) && self.b[self.i..].starts_with(b"\\u") {
                                    let lo = std::str::from_utf8(self.b.get(self.i + 2..self.i + 6).ok_or("bad \\u")?).map_err(|e| e.to_string())?;
                                    let lo = u32::from_str_radix(lo, 16).map_err(|e| e.to_string())?;
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo.wrapping_sub(0xDC00) & 0x3FF);
                                    self.i += 6;
                                }
                                let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                                out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                            }
                            other => out.push(other),
                        }
                    }
                    c => out.push(c),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert!(is_newer("v1.0.10", "1.0.9"));
        assert!(!is_newer("v1.0.4", "1.0.4"));
        assert!(!is_newer("1.0.4-rc1", "1.0.4"));
        assert_eq!(parse_version("v2.3"), vec![2, 3]);
    }

    #[test]
    fn release_assets() {
        let body = r#"{"tag_name": "v9.1.0", "draft": false, "prerelease": false, "html_url": "https://x/r",
            "assets": [
              {"name": "TractViewer-9.1.0-windows-x64-setup.exe", "size": 12, "browser_download_url": "https://x/w.exe"},
              {"name": "TractViewer-9.1.0-linux-x86_64.AppImage", "size": 34, "browser_download_url": "https://x/lA"},
              {"name": "SHA256SUMS.txt", "size": 1, "browser_download_url": "https://x/s", "uploader": {"login": "a", "id": 1.5e3, "site_admin": null}}
            ]}"#;
        let r = json::parse(body).unwrap();
        let u = find_update(&r, &Kind::AppImage("/a".into()), "1.0.0").unwrap();
        assert_eq!(u.version, "9.1.0");
        assert_eq!(u.url, "https://x/lA");
        assert_eq!(u.size, 34);
        assert!(find_update(&r, &Kind::WindowsInstaller, "9.1.0").is_none());
        let u = find_update(&r, &Kind::WindowsInstaller, "9.0.0").unwrap();
        assert_eq!(u.name, "TractViewer-9.1.0-windows-x64-setup.exe");
    }
}
