# Development

The application is the Rust workspace ([crates/README.md](../crates/README.md)). The Python
package (`python/tractviewer`) holds it as the extension module `tractviewer._core`
(`crates/python`, built by maturin).

```bash
git clone https://github.com/nathandecaux/TractViewer.git
cd TractViewer
crates/web/build.sh                         # browser version (optional, see web-server.md)
cargo build --release                       # target/release/tractviewer, embeds crates/web/dist
cargo test --release --workspace --exclude tractviewer-android --exclude tractviewer-py
pip install -e ".[pyvista,test]"            # maturin: builds tractviewer._core into the environment
python -m pytest
```

Without the extension (`PYTHONPATH=python`), the package runs the binary of `target/release`
(or the one named by `TRACTVIEWER_BIN`); `tractviewer.data` needs the extension.

## Releases

The `Desktop` workflow ([.github/workflows/desktop.yml](../.github/workflows/desktop.yml)) builds
the Rust app ([packaging/](../packaging/)): Windows installer (Inno Setup), macOS `.dmg` + `.zip`
(arm64 and x86_64), Linux AppImage, Android APK. The version lives in
`python/tractviewer/_version.py`, `Cargo.toml` and `Cargo.lock`, kept in step by
`packaging/bump_version.py`.

| Action | Result |
|---|---|
| `git push` (fix, any commit) | tests only, nothing published |
| `packaging/release.sh patch` (or `minor`, `major`, `X.Y.Z`) | bump + commit + tag `vX.Y.Z` + push → builds + GitHub release |
| Actions › Desktop › *Run workflow*, `release = patch/minor/major` | same, from the GitHub page |
| Actions › Desktop › *Run workflow*, `release = none` | test builds, downloadable from the run page |

A tag with a suffix (`packaging/release.sh 1.2.0-rc1`) makes a pre-release, ignored by the
auto-updater.

Release asset names are used by the auto-updater (`crates/app/src/updater.rs`): keep
`TractViewer-<version>-windows-x64-setup.exe`, `-macos-<arch>.zip` and `-linux-<arch>.AppImage`.

Local build:

```bash
cargo build --release --bin tractviewer
mkdir -p dist/TractViewer && cp target/release/tractviewer dist/TractViewer/TractViewer
packaging/linux/build_appimage.sh dist/TractViewer dist/TractViewer.AppImage   # Linux
maturin build --release                    # Python wheel with the binary
```
