"""Shared test setup."""

import os
import tempfile

# Let Qt widgets be created on CI machines without a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Keep napari from reading or writing the user's own settings file.
os.environ.setdefault(
    "NAPARI_CONFIG",
    os.path.join(tempfile.mkdtemp(prefix="napari-settings-"), "settings.yaml"),
)
