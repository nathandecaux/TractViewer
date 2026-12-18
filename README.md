# TractViewer

Explore tractograms, surfaces, volumes and diffusion models: color bundles by any of their
arrays, slice through the anatomy, look at tensors and fODFs as glyphs, filter streamlines and
export images or rotation GIFs. One application, written in Rust, runs as a desktop app, in a
browser, from the command line and from Python.

![TractViewer interface](docs/interface.png)

## Download the desktop app

Get the latest version from the [releases page](https://github.com/nathandecaux/TractViewer/releases/latest):

| System                        | File                                                          | Install                                                                       |
| ----------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Windows 10/11                 | `TractViewer-<version>-windows-x64-setup.exe`                 | run the installer (no admin rights needed)                                    |
| macOS (Apple Silicon / Intel) | `TractViewer-<version>-macos-arm64.dmg` / `-macos-x86_64.dmg` | drag TractViewer to *Applications*, then the first time: right click › *Open* |
| Linux x86_64                  | `TractViewer-<version>-linux-x86_64.AppImage`                 | `chmod +x` and run it: it offers to install itself and add a menu entry       |
| Android (experimental)        | `TractViewer-<version>-android-arm64.apk`                     | install the APK (unknown sources), opens with a demo scene                    |

Open files with the *Open* button or by dropping them on the window. The app needs no Python,
no browser and no network; it checks for new releases at startup and updates itself in one
click.

→ [Desktop app guide](docs/desktop.md): installation details, updates, uninstall, troubleshooting.
→ [Interface guide](docs/interface.md): coloring, slices, 2D views, glyphs, isosurfaces, clipping, GIF export, large tractograms.

## What it reads

| Data             | Formats                                                                                                               |
| ---------------- | --------------------------------------------------------------------------------------------------------------------- |
| tractograms      | `.tck`, `.trk`, `.vtk` / `.vtp` polylines, with their point and streamline arrays                                     |
| meshes           | `.vtk`, `.vtp`, `.stl`, `.ply`, `.obj`, `.off`, `.gii` (GIfTI)                                                        |
| volumes          | `.nii`, `.nii.gz`, `.nrrd` / `.nhdr`, `.png`                                                                          |
| diffusion models | DTI (MRtrix `dwi2tensor`, Anima), fODF (MRtrix spherical harmonics), Anima multi-compartment models (`.mcm`, `.mcmx`) |

Diffusion models are drawn as glyphs in the 2D views (and on demand in 3D), colored by
direction. *Project on tract* keeps, in each voxel, the compartment that follows a bundle.

![Glyphs of a DTI (left) and of a multi-compartment model (right)](docs/glyphs.png)

## Other ways to use TractViewer

The Python package carries the same application. Wheels (Linux, macOS, Windows; Python ≥ 3.9)
are attached to each [release](https://github.com/nathandecaux/TractViewer/releases/latest):

```bash
pip install tractviewer-<version>-<platform>.whl                  # from the release page
pip install git+https://github.com/nathandecaux/TractViewer.git   # from the sources: needs Rust
```

It installs the `tractviewer` command and the `tractviewer` Python module.

| Use                                                                     | Example                                                        | Documentation                                                          |
| ----------------------------------------------------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------- |
| **Command line**: inspect files, render PNG / MP4 / GIF without window  | `tractviewer bundle.tck --record rotation.gif`                 | [docs/cli.md](docs/cli.md)                                             |
| **Python API**: build scenes from scripts or notebooks                  | `vis = TractViewer(); vis.add("bundle.tck"); vis.screenshot()` | [docs/python-api.md](docs/python-api.md)                               |
| **NumPy arrays** from every format above                                | `from tractviewer.data import load`                            | [docs/python-api.md](docs/python-api.md#reading-files-as-numpy-arrays) |
| **Web server**: run on a server, view in any browser                    | `tractviewer web bundle.tck`                                   | [docs/web-server.md](docs/web-server.md)                               |
| **Standalone HTML**: one shareable file, no server needed               | `tractviewer html bundle.vtk -o scene.html`                    | [docs/web-server.md](docs/web-server.md#standalone-html-pages)         |
| **Desktop window from Python**                                          | `vis.desktop()`                                                | [docs/desktop.md](docs/desktop.md#from-the-python-package)             |

In a browser, the application runs in the page (WebAssembly, WebGL2): the files are read there,
so exploring a bundle needs no round trip to the server.

![Rotation rendered from the command line](docs/rotation.gif)

The images of this page are made by [`docs/make_screenshots.py`](docs/make_screenshots.py) from
the test subject of [`data_test/`](data_test/) (streamlines tracked from its DTI).

## Documentation

- [Desktop app](docs/desktop.md)
- [Interface](docs/interface.md)
- [Command line](docs/cli.md)
- [Python API](docs/python-api.md)
- [Web server and HTML export](docs/web-server.md)
- [Development, releases and code layout](docs/development.md), [Rust crates](crates/README.md)
