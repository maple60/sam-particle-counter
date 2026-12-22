"""What an export was made from, for checking and repeating it later (no napari).

``metadata.yaml`` in each export folder (see :mod:`.export`) records the
input image with its SHA-256, the ROI, the model and parameters, the
counts, how much was fixed by hand, and the software versions. The SHA-256
lets :mod:`.resume` confirm that an image is the one the analysis was made
from, even after it has been moved or renamed.
"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata as importlib_metadata
from pathlib import Path

PACKAGES = (
    "sam-particle-counter",
    "napari",
    "numpy",
    "opencv-python",
    "torch",
    "torchvision",
    "SAM-2",
    "transformers",
    "huggingface-hub",
)


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's contents."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_from(distribution: importlib_metadata.Distribution) -> str | None:
    """URL a package was installed from (SAM2 comes from a GitHub commit)."""
    text = distribution.read_text("direct_url.json")
    if not text:
        return None
    try:
        url = json.loads(text).get("url")
    except ValueError:
        return None
    # Local paths (editable installs) say nothing useful about the version.
    return url if isinstance(url, str) and not url.startswith("file:") else None


def software_versions() -> dict[str, str]:
    """Python, the platform and the versions of the packages that shape the result."""
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in PACKAGES:
        try:
            distribution = importlib_metadata.distribution(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not installed"
            continue
        version = distribution.version
        source = _installed_from(distribution)
        versions[package] = f"{version} ({source})" if source else version
    return versions
