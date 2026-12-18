"""Dataset parameters: known keys and aliases (the application reads them, see core.py).

Command line syntax of a file with parameters: ``path:key=val,key=val`` (parsed by the
application; ``parse_spec`` here gives the same result in Python).
"""
from __future__ import annotations

import difflib
import warnings
from typing import Any, Dict, Tuple

from tractviewer._deprecation import warn_deprecated

ParamDict = Dict[str, Any]

DISPLAY_PARAMS = {
    "name", "visible", "display_array", "type", "cmap", "clim", "color", "threshold",
    "opacity", "style", "show_edges", "edge_color", "contour", "contour_width",
    "scalar_bar", "scalar_bar_args", "legend", "categorical_legend",
    "categorical_max_values", "unique_values", "point_size", "line_width",
    "points_as_spheres", "ambient", "specular", "diffuse",
    "envelope_voxel_size", "envelope_smooth", "volume_render", "segmentation",
    "project_on", "glyphs", "glyphs_3d", "glyph_scale",
}
LOAD_PARAMS = {"marching_cubes", "smooth", "iso", "coord_system", "max_points", "model"}
KNOWN_PARAMS = DISPLAY_PARAMS | LOAD_PARAMS

ALIASES = {"show_scalar_bar": "scalar_bar", "colormap": "cmap", "scalars": "display_array"}
DEPRECATED_ALIASES = {
    "enveloppe_voxel_size": "envelope_voxel_size",
    "enveloppe_smooth": "envelope_smooth",
}


def normalize(params: ParamDict) -> ParamDict:
    """Resolve aliases; unknown keys (usually typos) are dropped with a warning."""
    out = dict(params)
    for alias, canonical in ALIASES.items():
        if alias in out:
            out.setdefault(canonical, out.pop(alias))
    for alias, canonical in DEPRECATED_ALIASES.items():
        if alias in out:
            warn_deprecated(f"parameter '{alias}'", f"'{canonical}'", stacklevel=4)
            out.setdefault(canonical, out.pop(alias))
    if out.get("style") == "enveloppe":
        warn_deprecated("style='enveloppe'", "style='envelope'", stacklevel=4)
        out["style"] = "envelope"
    for key in list(out):
        if key not in KNOWN_PARAMS:
            close = difflib.get_close_matches(key, KNOWN_PARAMS, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            warnings.warn(f"Unknown parameter '{key}' ignored.{hint}", stacklevel=3)
            out.pop(key)
    return out


def parse_spec(spec: str) -> Tuple[str, ParamDict]:
    """'path:key=val,key=val' -> (path, typed params), as the application reads it."""
    import ast
    if ":" not in spec:
        return spec, {}
    # the first ':' followed by key= (not a Windows drive, not inside clim=0:3)
    for i, ch in enumerate(spec):
        if ch == ":" and "=" in spec[i + 1:].split(",")[0] and spec[i + 1:].split("=")[0].replace("_", "").isalnum():
            path, rest = spec[:i], spec[i + 1:]
            break
    else:
        return spec, {}
    params: ParamDict = {}
    depth, cur, parts = 0, "", []
    for ch in rest:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    for tok in filter(None, (p.strip() for p in parts)):
        key, _, raw = tok.partition("=")
        if not _:
            params[key] = True
            continue
        low = raw.strip().lower()
        if low in ("true", "yes", "on"):
            val: Any = True
        elif low in ("false", "no", "off"):
            val = False
        elif low in ("none", "null"):
            val = None
        elif key == "threshold":
            parts = [x.strip() for x in raw.strip("()[] ").replace(";", ",").split(",")]
            val = (parts[0], (float(parts[1]), float(parts[2])))
        elif key == "clim" and ":" in raw:
            val = tuple(float(x) for x in raw.split(":"))
        else:
            try:
                val = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                val = raw.strip()
        params[key.strip()] = val
    return path, params
