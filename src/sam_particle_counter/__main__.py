"""Standalone launcher (``sam-particle-counter`` / ``python -m sam_particle_counter``).

It opens a napari viewer with the SAM Particle Counter dock already shown.
Inside an existing napari session, open the same dock from
Plugins > SAM Particle Counter instead.
"""

from __future__ import annotations

import argparse

from . import __version__


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="sam-particle-counter")
    parser.add_argument("--version", action="version", version=__version__)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    _parse_args(argv)

    import napari

    from ._widget import ParticleCounterWidget

    viewer = napari.Viewer(title=f"SAM Particle Counter {__version__}")
    widget = ParticleCounterWidget(viewer)
    viewer.window.add_dock_widget(widget, name="SAM Particle Counter", area="right")
    napari.run()


if __name__ == "__main__":
    main()
