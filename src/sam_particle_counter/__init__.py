"""SAM Particle Counter: count particles with SAM2 or SAM 3 and fix the result in napari."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sam-particle-counter")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"
