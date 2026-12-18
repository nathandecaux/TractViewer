"""TractViewer Python API: a scene description run by the TractViewer application (Rust).

Each call that renders (``screenshot``, ``record``, ``show`` / ``desktop``) writes the scene as
JSON and runs the application on it (``tractviewer --scene``). Captures are rendered offscreen
(no window, no display needed on Linux). Datasets given as Python objects (pyvista datasets,
nibabel images, lists of streamlines) are written to temporary files first.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
import warnings
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tractviewer import _binary, params as params_mod
from tractviewer._deprecation import deprecated, warn_deprecated

ParamDict = Dict[str, Any]
Rotation = Tuple[float, float, float]
DataInput = Union[str, Path, Any]

DEFAULT_ISO_VALUE = 0.2


def default_coord_system() -> Optional[str]:
    """TRACTVIEWER_NIFTI_COORD if set (frame of meshes without coord_system), else None (RAS)."""
    v = os.environ.get("TRACTVIEWER_NIFTI_COORD")
    return v.upper() if v else None


def default_iso_value() -> float:
    """TRACTVIEWER_NIFTI_ISO if set (and valid), else 0.2."""
    try:
        return float(os.environ["TRACTVIEWER_NIFTI_ISO"])
    except (KeyError, ValueError):
        return DEFAULT_ISO_VALUE


def _write_png(path: Path, rgb: np.ndarray) -> None:
    """RGB(A) uint8 image as PNG (standard library only)."""
    h, w, c = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    color = {3: 2, 4: 6}[c]
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def _write_tck(path: Path, streamlines: Sequence[np.ndarray]) -> None:
    """Streamlines (arrays N×3, world RAS mm) as a MRtrix .tck file."""
    header = "mrtrix tracks\ndatatype: Float32LE\ncount: {}\nfile: . {}\nEND\n"
    count = len(streamlines)
    offset = len(header.format(count, 0)) + 8
    offset += len(str(offset))
    text = header.format(count, offset).encode()
    with open(path, "wb") as f:
        f.write(text.ljust(offset, b"\x00"))
        for s in streamlines:
            a = np.asarray(s, dtype="<f4").reshape(-1, 3)
            f.write(a.tobytes())
            f.write(np.full(3, np.nan, "<f4").tobytes())
        f.write(np.full(3, np.inf, "<f4").tobytes())


class TractViewer:
    """Scene of tractograms, meshes and volumes, rendered by the TractViewer application.

    Per-dataset parameters (see ``add``): name, visible, display_array, type, cmap, clim, color,
    opacity, threshold, style (surface | wireframe | points | envelope), line_width, point_size,
    points_as_spheres, show_edges, edge_color, contour, contour_width, ambient, diffuse,
    specular, legend, scalar_bar, categorical_legend, categorical_max_values, unique_values,
    envelope_voxel_size, envelope_smooth; volumes: marching_cubes, iso, smooth, segmentation,
    volume_render (mip | composite), model (dti | odf | scalar); loading: coord_system
    (RAS | LPS, frame of a mesh / tractogram file), max_points.

    Global parameters: background, window_size, show_ras_axes, coord_system (default frame of
    mesh files), iso_value (default iso value of ``marching_cubes``). ``off_screen`` is accepted
    for compatibility: captures are always rendered offscreen.
    """

    def __init__(self, background: str = "white", off_screen: bool = False,
                 window_size: Optional[Tuple[int, int]] = None, show_ras_axes: bool = False,
                 coord_system: Optional[str] = None, iso_value: Optional[float] = None):
        self._layers: List[ParamDict] = []
        self._objects: Dict[str, Any] = {}
        self._tmp = tempfile.TemporaryDirectory(prefix="tractviewer_")
        self.background = background
        self.off_screen = off_screen
        self.window_size = tuple(window_size) if window_size else None
        self.show_ras_axes = show_ras_axes
        self.coord_system = (coord_system or default_coord_system() or "RAS").upper()
        self.iso_value = default_iso_value() if iso_value is None else float(iso_value)
        self._mesh_rotation: Rotation = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ datasets
    def _materialize(self, data: DataInput, name: str) -> str:
        """A path for `data`: files as they are, Python objects written to temporary files."""
        if isinstance(data, (str, Path)):
            p = Path(data)
            if not p.exists():
                raise FileNotFoundError(p)
            return str(p)
        tmp = Path(self._tmp.name)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        mod = type(data).__module__.split(".")[0]
        if mod == "pyvista":
            out = tmp / f"{safe}.vtk"
            data.save(str(out), binary=True)
            return str(out)
        if mod == "nibabel" and hasattr(data, "to_filename"):
            out = tmp / f"{safe}.nii.gz"
            data.to_filename(str(out))
            return str(out)
        if mod == "vtkmodules" or hasattr(data, "GetPoints"):
            import pyvista as pv  # vtk objects: through pyvista
            return self._materialize(pv.wrap(data), name)
        streamlines = getattr(data, "streamlines", data)  # nibabel / dipy tractograms
        if isinstance(streamlines, (list, tuple)) or hasattr(streamlines, "_lengths"):
            out = tmp / f"{safe}.tck"
            _write_tck(out, list(streamlines))
            return str(out)
        raise TypeError(f"unsupported data: {type(data).__name__} (expected a path, a pyvista dataset, "
                        "a nibabel image or a list of streamlines)")

    def add(self, data: DataInput, params: Optional[ParamDict] = None, **kwargs):
        """Add a dataset: a file path, a pyvista dataset, a nibabel image or a list of
        streamlines (arrays N×3), with its parameters (dict and/or keyword arguments)."""
        prm = params_mod.normalize({**(params or {}), **kwargs})
        if not prm.get("name"):
            prm["name"] = f"ds{len(self._layers)}" if not isinstance(data, (str, Path)) else _stem(data)
        names = [layer["name"] for layer in self._layers]
        if prm["name"] in names:
            base, k = prm["name"], 2
            while f"{base}_{k}" in names:
                k += 1
            prm["name"] = f"{base}_{k}"
        if not isinstance(data, (str, Path)):
            self._objects[prm["name"]] = data
        prm["path"] = self._materialize(data, prm["name"])
        if prm.get("marching_cubes") and "iso" not in prm:
            prm["iso"] = self.iso_value
        self._layers.append(prm)
        return self

    def edit(self, name: str, params: Optional[ParamDict] = None, **kwargs):
        """Update the parameters of a dataset (merged with the current ones)."""
        updates = params_mod.normalize({**(params or {}), **kwargs})
        layer = self._find(name)
        layer.update(updates)
        return self

    def remove(self, name: str):
        """Remove a dataset by name."""
        self._layers = [layer for layer in self._layers if layer["name"] != name]
        self._objects.pop(name, None)
        return self

    @deprecated("TractViewer.remove", old="TractViewer.rm")
    def rm(self, name: str):
        return self.remove(name)

    @classmethod
    def from_paths(cls, paths: Sequence[DataInput], params_list: Optional[Sequence[ParamDict]] = None, **kwargs):
        vis = cls(**kwargs)
        for p, prm in zip(paths, params_list or [{}] * len(paths)):
            vis.add(p, prm)
        return vis

    # ------------------------------------------------------------------ introspection
    def names(self) -> List[str]:
        return [layer["name"] for layer in self._layers]

    def get_params(self, name: str) -> ParamDict:
        """Copy of the parameters of dataset `name`."""
        return {k: v for k, v in self._find(name).items() if k != "path"}

    def get_dataset(self, name: str, as_pyvista: bool = True):
        """The dataset as read by the application: a pyvista object (needs pyvista), or with
        ``as_pyvista=False`` a `tractviewer.data.Dataset` (NumPy arrays)."""
        if name in self._objects and as_pyvista:
            return self._objects[name]
        from tractviewer import data
        layer = self._find(name)
        ds = data.load(layer["path"], max_points=layer.get("max_points", 0), model=layer.get("model"))
        if len(ds) > 1:  # VTK file with surfaces and lines: the lines first, as the viewer
            ds.sort(key=lambda d: d.kind != "tractogram")
        return ds[0].to_pyvista() if as_pyvista else ds[0]

    def info(self) -> Dict[str, List[Dict[str, Any]]]:
        """What each dataset contains (kind, sizes, arrays with ranges, bounds)."""
        paths = [layer["path"] for layer in self._layers]
        if not paths:
            return {}
        out: Dict[str, List[Dict[str, Any]]] = {}
        if _binary._core is not None:
            text = _binary._core.info_json(paths)
        else:
            text = _binary.run(["info", "--json", *paths]).stdout
        for entry in json.loads(text):
            for layer in self._layers:
                if layer["path"] == entry.get("path"):
                    out.setdefault(layer["name"], []).append(entry)
        return out

    def list_arrays(self) -> Dict[str, List[str]]:
        """Names of the arrays of each dataset."""
        return {name: [a["name"] for e in entries for a in e.get("point_arrays", []) + e.get("cell_arrays", [])]
                for name, entries in self.info().items()}

    def _find(self, name: str) -> ParamDict:
        for layer in self._layers:
            if layer["name"] == name:
                return layer
        raise ValueError(f"No dataset named '{name}'.")

    # ------------------------------------------------------------------ scene
    def scene(self, **options) -> Dict[str, Any]:
        """The scene as the application reads it (``tractviewer --scene``)."""
        layers = []
        for layer in self._layers:
            prm = dict(layer)
            path = prm["path"]
            if "coord_system" not in prm and self.coord_system == "LPS" and path.lower().endswith((".vtk", ".vtp")):
                prm["coord_system"] = "lps"
            if prm.get("style") == "points" and "point_size" not in prm:
                prm["point_size"] = 5
            layers.append(prm)
        scene: Dict[str, Any] = {"layers": layers, "background": self.background,
                                 "update_check": False}
        size = options.pop("window_size", None) or self.window_size
        if size:
            scene["size"] = [int(size[0]), int(size[1])]
        rotation = options.pop("mesh_rotation", None)
        if rotation is None and any(self._mesh_rotation):
            rotation = self._mesh_rotation
        if rotation is not None and any(rotation):
            scene["rotation"] = [float(x) for x in rotation]
        scene.update({k: v for k, v in options.items() if v is not None})
        return scene

    def _run_scene(self, scene: Dict[str, Any], *, batch: bool = True, timeout: Optional[float] = None):
        if not scene["layers"] and not scene.get("demo"):
            raise ValueError("Nothing to show: add() datasets first.")
        f = Path(self._tmp.name) / "scene.json"
        f.write_text(json.dumps(scene, default=_json_default))
        return _binary.run(["--scene", str(f)], capture=batch, batch=batch, timeout=timeout)

    # ------------------------------------------------------------------ rendering
    def screenshot(self, output_path: Union[str, Path, None] = None, transparent: bool = False,
                   mesh_rotation: Optional[Rotation] = None, window_size: Optional[Tuple[int, int]] = None,
                   view: Optional[str] = None, azimuth: Optional[float] = None, elevation: Optional[float] = None,
                   zoom: Optional[float] = None, layout: str = "3d", scale: Optional[float] = None,
                   **kwargs) -> np.ndarray:
        """Capture the 3D view (``layout="quad"``: with the three slices) and return the RGB
        image (height × width × 3, uint8); also written to `output_path` (PNG) when given.

        view: L R A P S I (side the camera looks from), then azimuth / elevation in degrees;
        mesh_rotation: (x, y, z) rotation of the objects in front of the camera (degrees).
        """
        if transparent:
            warnings.warn("transparent backgrounds are not supported: ignored", stacklevel=2)
        for k in ("return_img", "filename"):
            kwargs.pop(k, None)
        npy = Path(self._tmp.name) / "shot.npy"
        scene = self.scene(window_size=window_size, mesh_rotation=mesh_rotation, view=view, azimuth=azimuth,
                           elevation=elevation, zoom=zoom, layout=layout, views_only=True, scale=scale,
                           snapshot=str(npy), axes=bool(self.show_ras_axes), **kwargs)
        self._run_scene(scene)
        img = np.load(npy)
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            _write_png(out, img)
        return img

    @deprecated("TractViewer.screenshot(path, mesh_rotation=(x, y, z))", old="TractViewer.capture_screenshot")
    def capture_screenshot(self, output_path, transparent=False, rotation_x=-90.0, rotation_y=0.0,
                           rotation_z=0.0, **kwargs):
        return self.screenshot(output_path, transparent=transparent,
                               mesh_rotation=(rotation_x, rotation_y, rotation_z), **kwargs)

    def record(self, output_path: Union[str, Path], n_frames: int = 180, step: Optional[float] = None,
               elevation: float = 0.0, fps: int = 30, mesh_rotation: Optional[Rotation] = None,
               window_size: Optional[Tuple[int, int]] = None, view: Optional[str] = None,
               azimuth: Optional[float] = None, zoom: Optional[float] = None, width: Optional[int] = None,
               layout: str = "3d", **legacy) -> str:
        """Rotate the camera 360° and record a GIF or a video (.mp4, .webm, ...: needs ffmpeg).

        No extension: .mp4. elevation: camera elevation per frame (up, then back down).
        width: frame width in pixels (default: the window's for videos, 480 for GIFs).
        """
        out = Path(output_path)
        if not out.suffix:
            out = out.with_suffix(".mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        if step is not None and abs(step * n_frames - 360.0) > 1e-6:
            warnings.warn("step: the camera always turns 360° over the n_frames frames", stacklevel=2)
        for k in ("supersample", "anti_aliasing", "quality", "codec", "bitrate", "crf",
                  "auto_codec_fallback", "prefer_software"):
            legacy.pop(k, None)
        scene = self.scene(window_size=window_size, mesh_rotation=mesh_rotation, view=view, azimuth=azimuth,
                           zoom=zoom, layout=layout, views_only=True, record=str(out), frames=int(n_frames),
                           fps=int(fps), record_elevation=float(elevation) or None, gif_width=width,
                           axes=bool(self.show_ras_axes), **legacy)
        self._run_scene(scene)
        return str(out)

    def record_rotation(self, output_path, n_frames=180, step=None, elevation=0.0, gif=False, fps=30,
                        rotation_x=-90.0, rotation_y=0.0, rotation_z=0.0, **kwargs):
        """Deprecated: use record()."""
        warn_deprecated("TractViewer.record_rotation", "TractViewer.record(path, mesh_rotation=(x, y, z))")
        out = Path(output_path)
        if not out.suffix:
            out = out.with_suffix(".gif" if gif else ".mp4")
        kwargs.pop("off_screen", None)
        return self.record(out, n_frames=n_frames, step=step, elevation=elevation, fps=fps,
                           mesh_rotation=(rotation_x, rotation_y, rotation_z), **kwargs)

    def rotate_mesh(self, rotation_x: float = 0.0, rotation_y: float = 0.0, rotation_z: float = 0.0):
        """Rotation (degrees) of the objects in later captures."""
        self._mesh_rotation = (rotation_x, rotation_y, rotation_z)
        return self

    def desktop(self, title: str = "TractViewer", check_updates: bool = False, layout: Optional[str] = None,
                **ignored):
        """Open the interactive application on this scene (blocking until it is closed)."""
        for k in ("max_streamlines", "max_voxels", "debug"):
            ignored.pop(k, None)
        scene = self.scene(title=title, layout=layout, **ignored)
        if check_updates:
            scene.pop("update_check", None)
        if not scene["layers"]:
            scene.pop("layers")
        f = Path(self._tmp.name) / "scene.json"
        f.write_text(json.dumps(scene, default=_json_default))
        _binary.run(["--scene", str(f)], capture=False, batch=not check_updates)

    def show(self, **kwargs):
        """Interactive window (same as desktop())."""
        return self.desktop(**kwargs)

    # ------------------------------------------------------------------ web
    def _web_scene(self, title: str) -> str:
        scene = self.scene(title=title)
        if not scene["layers"]:
            raise ValueError("Nothing to show: add() datasets first.")
        f = Path(self._tmp.name) / "web_scene.json"
        f.write_text(json.dumps(scene, default=_json_default))
        return str(f)

    @staticmethod
    def _need_web():
        if not _binary.has_web():
            raise RuntimeError("this TractViewer build has no browser version "
                               "(build it with crates/web/build.sh, then rebuild the package)")

    def export_html(self, output_path: Union[str, Path], title: str = "TractViewer",
                    max_streamlines: Optional[int] = None, max_voxels: Optional[int] = None,
                    preview: bool = False) -> str:
        """Standalone web page: the viewer (WebAssembly) and the files in one HTML file.

        max_streamlines subsamples tractograms, max_voxels decimates NIfTI images; preview=True
        makes a light page for an <iframe> (3D view, panels hidden, 3000 streamlines of at most
        32 points with only their displayed array, 6e5 voxels).
        """
        self._need_web()
        out = Path(output_path)
        if out.suffix.lower() != ".html":
            out = out.with_suffix(".html")
        args = ["html", "--scene", self._web_scene(title), "-o", str(out)]
        if max_streamlines:
            args += ["--max-streamlines", str(int(max_streamlines))]
        if max_voxels:
            args += ["--max-voxels", str(int(max_voxels))]
        if preview:
            args.append("--preview")
        _binary.run(args)
        return str(out)

    def serve(self, host: str = "127.0.0.1", port: int = 8080, open_browser: bool = False,
              title: str = "TractViewer", **kwargs):
        """The viewer in a web browser, served over HTTP (blocking; Ctrl+C to stop).
        host="0.0.0.0" to accept connections from other machines."""
        self._need_web()
        args = ["web", "--scene", self._web_scene(title), "--host", host, "--port", str(port)]
        if open_browser:
            args.append("--open")
        try:
            _binary.run(args, capture=False)
        except KeyboardInterrupt:
            pass

    def __repr__(self) -> str:
        return f"TractViewer({', '.join(self.names()) or 'empty'})"


def _stem(path: Union[str, Path]) -> str:
    name = Path(path).name
    for ext in (".nii.gz", ".nhdr", ".nrrd", ".nii", ".tck", ".trk", ".vtk", ".vtp", ".mcmx", ".mcm", ".png"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(path).stem


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not serializable: {type(o).__name__}")
