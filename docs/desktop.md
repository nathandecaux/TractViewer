# Desktop app

The desktop app is a native program written in Rust (source: [`crates/`](../crates/README.md)),
drawn with OpenGL: no Python, no browser, no network needed. See the [interface](interface.md).

## Installation

Download the file for your system from the
[latest release](https://github.com/nathandecaux/TractViewer/releases/latest).

### Windows

Run `TractViewer-<version>-windows-x64-setup.exe`. It installs for the current user only
(in `%LOCALAPPDATA%\Programs\TractViewer`), without admin rights, and adds a Start menu entry
(and optionally a desktop shortcut). Uninstall from *Settings › Apps*.

If SmartScreen warns about an unknown publisher (the installer is not signed): *More info ›
Run anyway*.

### macOS

Open `TractViewer-<version>-macos-arm64.dmg` (Apple Silicon) or `-macos-x86_64.dmg` (Intel) and
drag TractViewer into *Applications*.

The app is not notarized by Apple. The first time, right click on TractViewer.app › *Open*, then
confirm. Or, in a terminal:

```bash
xattr -dr com.apple.quarantine /Applications/TractViewer.app
```

Uninstall: move TractViewer.app to the trash.

### Linux

```bash
chmod +x TractViewer-<version>-linux-x86_64.AppImage
./TractViewer-<version>-linux-x86_64.AppImage
```

At the first launch, the app offers to install itself:

1. choose a folder (default `~/Applications`): the AppImage is copied there as
   `TractViewer.AppImage`;
2. an entry is added to the applications menu (`~/.local/share/applications/tractviewer.desktop`,
   icon in `~/.local/share/icons/`), which can also open files with TractViewer;
3. the downloaded file can be deleted.

If you decline, the app runs without installing and does not ask again (delete
`~/.config/tractviewer/appimage.json` to be asked again, or set `TRACTVIEWER_NO_INTEGRATION=1`
to never be asked).

Uninstall: right click on the menu entry › *Uninstall TractViewer*, or
`~/Applications/TractViewer.AppImage --uninstall`. It removes the menu entry, the icon and the
installed AppImage.

Requirements: OpenGL 3.3 and a 64-bit distribution with glibc ≥ 2.35 (Ubuntu 22.04, Debian 12, Fedora 36 or
newer). Some distributions need `libfuse2` to run AppImages
(`sudo apt install libfuse2`); otherwise run it with `--appimage-extract-and-run`.

### Android (experimental)

`TractViewer-<version>-android-arm64.apk` installs on 64-bit Android phones and tablets (Android 7+,
OpenGL ES 3.0; allow installs from unknown sources). The app starts with a demo scene. To open
your own files, copy them to `Android/data/io.github.nathandecaux.tractviewer/files/` (USB or a
file manager), then *Open*. Pinch to zoom, two fingers to pan. It does not update itself.

## Updates

At startup, the app checks the latest release on GitHub. When a newer version exists, it asks
whether to install it, downloads it (progress in the bottom-right corner), replaces the app and
restarts. Nothing happens without network access.

Disable the check with `TRACTVIEWER_NO_UPDATE=1` (environment variable) or
`--no-update-check`. Pre-releases (`v1.2.0-rc1`) are never offered.

## Using the app

- Open files with *Open* or by dropping them on the view. They can also be passed on the
  command line (`TractViewer anat.nii.gz bundle.trk`) or, on Linux once installed, opened with
  TractViewer from the file manager (*Open with*).
- PNG captures and GIFs are saved through the built-in file dialog, which asks before replacing
  a file.
- The file dialog lists the formats TractViewer reads (*All files* for the rest), with sizes and
  dates; click a column to sort. Places on the left: home, usual folders, recent folders, drives.
  - mouse: click selects, Ctrl+click adds a file, Shift+click a range, double click opens
  - keyboard: type to filter, arrows, Enter (open), Backspace (parent folder), Ctrl+A (all
    files), Ctrl+L or a click on the path (type a path, `~` for home), Ctrl+H (hidden files),
    Escape (clear the filter, then close)
- The pre-compiled app also accepts the [command line](cli.md) subcommands, e.g.
  `TractViewer info bundle.trk` (Linux / macOS terminal).

See the [interface guide](interface.md) for all features.

## From the Python package

The Python package holds the same application (see [Other ways](../README.md#other-ways-to-use-tractviewer)):

```bash
tractviewer                                  # empty window, add files from the interface
tractviewer anat.nii.gz bundle.trk           # start with some files
```

or from Python: `vis.desktop()` (see the [Python API](python-api.md)). This mode never updates
itself (`pip install -U tractviewer` does).

## Troubleshooting

- **The window does not open**: the app needs OpenGL 3.3. Run it from a terminal to see the
  error. In a virtual machine or over remote desktop, Mesa's software renderer
  (`LIBGL_ALWAYS_SOFTWARE=1`) works, slowly.
- **Wayland**: the app runs through XWayland so that files can be dropped on the window;
  `TRACTVIEWER_WAYLAND=1` uses Wayland directly (no drag and drop).
- **Large tractograms**: they are subsampled at loading according to the available RAM, see
  [Large tractograms](interface.md#large-tractograms).
