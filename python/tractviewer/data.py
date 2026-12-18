"""Datasets read by the application's readers, as NumPy arrays.

    from tractviewer.data import load
    bundle, = load("bundle.trk")
    bundle.points            # (n, 3) float32, world RAS mm
    bundle.streamlines       # list of (k, 3) views, one per streamline
    bundle.point_arrays      # {"fa": (n,) float32, ...}
    bundle.to_pyvista()      # pyvista.PolyData (needs pyvista)

Formats: those of the application (``tractviewer --help``). Needs the compiled extension
(``tractviewer._core``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from tractviewer._binary import _core


def _array(t) -> np.ndarray:
    data, dtype, shape = t
    return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)


def _xyz(a: np.ndarray) -> np.ndarray:
    """(z, y, x, ...) as stored → (x, y, z, ...) as nibabel gives it."""
    return np.moveaxis(a, (0, 1, 2), (2, 1, 0))


class Dataset:
    """One dataset of a file: ``kind`` is "tractogram", "mesh" or "volume"."""

    def __init__(self, d: Dict[str, Any], name: str = ""):
        self.name = name
        self.kind: str = d["kind"]
        self.summary: str = d["summary"]
        self.point_arrays: Dict[str, np.ndarray] = {}
        self.cell_arrays: Dict[str, np.ndarray] = {}
        self.streamline_arrays: Dict[str, np.ndarray] = {}
        if self.kind == "tractogram":
            self.points = _array(d["points"])
            self.offsets = _array(d["offsets"])
            self.point_arrays = {k: _array(v) for k, v in d["point_arrays"].items()}
            self.streamline_arrays = {k: _array(v) for k, v in d["streamline_arrays"].items()}
            self.subsampled = d.get("subsampled")
        elif self.kind == "mesh":
            self.points = _array(d["points"])
            self.triangles = _array(d["triangles"])
            self.point_arrays = {k: _array(v) for k, v in d["point_arrays"].items()}
            self.cell_arrays = {k: _array(v) for k, v in d["cell_arrays"].items()}
            self.triangle_cell = _array(d["triangle_cell"])
            self.rgb = _array(d["rgb"]) if "rgb" in d else None
        else:
            self.affine = _array(d["affine"])
            self.maps = {k: _xyz(_array(v)) for k, v in d["maps"].items()}
            self.rgba = _xyz(_array(d["rgba"])) if "rgba" in d else None
            self.model: Optional[str] = d.get("model")
            if self.model in ("dti", "sh"):
                self.coefficients = _xyz(_array(d["tensors" if self.model == "dti" else "sh"]))
            elif self.model == "mcm":
                self.tensors = [_xyz(_array(t)) for t in d["tensors"]]
                self.weights = [_xyz(_array(w)) for w in d["weights"]]

    @property
    def streamlines(self) -> List[np.ndarray]:
        o = self.offsets
        return [self.points[o[i]:o[i + 1]] for i in range(len(o) - 1)]

    @property
    def data(self) -> np.ndarray:
        """Volume: the first map, (x, y, z)."""
        return next(iter(self.maps.values()))

    def to_pyvista(self):
        """The dataset as a pyvista object (PolyData for tracts and meshes, ImageData with the
        affine's spacing and origin for volumes)."""
        import pyvista as pv
        if self.kind == "tractogram":
            n = np.diff(self.offsets)
            lines = np.insert(np.arange(len(self.points)), self.offsets[:-1], n)
            ds = pv.PolyData(np.asarray(self.points, dtype=np.float32), lines=lines)
            for k, v in self.point_arrays.items():
                ds.point_data[k] = v
            for k, v in self.streamline_arrays.items():
                ds.cell_data[k] = v
            return ds
        if self.kind == "mesh":
            faces = np.c_[np.full(len(self.triangles), 3), self.triangles].ravel()
            ds = pv.PolyData(np.asarray(self.points, dtype=np.float32), faces=faces)
            for k, v in self.point_arrays.items():
                ds.point_data[k] = v
            return ds
        img = pv.ImageData(dimensions=self.data.shape[:3])
        img.spacing = tuple(np.linalg.norm(self.affine[:3, :3], axis=0))
        img.origin = tuple(self.affine[:3, 3])
        for k, v in self.maps.items():
            img.point_data[k] = v.ravel(order="F") if v.ndim == 3 else v.reshape((-1, v.shape[3]), order="F")
        return img

    def __repr__(self) -> str:
        return f"Dataset({self.name or self.kind}: {self.summary})"


def _need_core():
    if _core is None:
        raise ImportError("tractviewer.data needs the compiled extension: pip install tractviewer "
                          "(or maturin develop from the sources)")
    return _core


def load(path: Union[str, Path], max_points: Optional[int] = 0, model: Optional[str] = None) -> List[Dataset]:
    """Read a file (several datasets for a VTK file with surfaces and lines).
    max_points: tractogram point budget (0: everything, None: from the available memory);
    model: "dti", "odf" or "scalar" for 4D/5D NIfTI images."""
    core = _need_core()
    name = Path(path).name
    return [Dataset(d, name) for d in core.load(str(path), max_points, model)]


def load_bytes(name: str, data: bytes, max_points: Optional[int] = 0, model: Optional[str] = None) -> List[Dataset]:
    """Read file contents; `name` gives the format (e.g. "bundle.trk")."""
    core = _need_core()
    return [Dataset(d, name) for d in core.load_bytes(name, bytes(data), max_points, model)]
