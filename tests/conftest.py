"""Shared test setup."""

import os
import tempfile

import pytest

# Let Qt widgets be created on CI machines without a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Keep napari from reading or writing the user's own settings file.
os.environ.setdefault(
    "NAPARI_CONFIG",
    os.path.join(tempfile.mkdtemp(prefix="napari-settings-"), "settings.yaml"),
)
# Overrides the computer's language and the settings file: English everywhere.
os.environ["SAM_PARTICLE_COUNTER_LANGUAGE"] = "en"


@pytest.fixture(autouse=True)
def _settings_outside_the_user_folder(monkeypatch, tmp_path_factory):
    """Never read or write the user's own settings file (config.yaml)."""
    from sam_particle_counter import settings

    folder = tmp_path_factory.mktemp("user-config")
    monkeypatch.setattr(settings, "user_settings_path", lambda: folder / settings.USER_SETTINGS_NAME)
