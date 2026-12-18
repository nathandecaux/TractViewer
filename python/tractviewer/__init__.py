"""TractViewer: tractograms, meshes and NIfTI volumes.

The rendering, file readers and interface are the TractViewer application (Rust); this package
describes scenes in Python and runs it (see tractviewer.core).
"""
import warnings

from ._deprecation import TractViewerDeprecationWarning
from ._version import __version__
from .core import TractViewer

# TractViewer deprecations are shown by default (once per calling line).
warnings.filterwarnings("default", category=TractViewerDeprecationWarning)

__all__ = ["TractViewer", "TractViewerDeprecationWarning", "__version__"]
