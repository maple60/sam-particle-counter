"""Standalone launcher (``sam-particle-counter`` / ``python -m sam_particle_counter``).

With the default model, it prints whether SAM2 will use the GPU and
downloads the SAM2 checkpoint if this is the first run, so that the
download shows its progress in the console instead of freezing the window.
SAM 3 is prepared in the panel's worker on the first SAM 3 run.

Inside an existing napari session, open the same dock from
Plugins > SAM Particle Counter instead.

``--check`` prints the GPU and checkpoint status and exits; send its output
when asking for help.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="sam-particle-counter")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="print GPU information and local SAM2 and SAM 3 checkpoint status, then exit",
    )
    return parser.parse_args(argv)


def _prepare() -> None:
    """Report the device and fetch the checkpoint; problems do not stop the app.

    SAM 3 runs on the same device as SAM2. When the settings file starts the
    panel with SAM 3, the SAM2 checkpoint is not downloaded now.
    """
    from .environment import current_device_report
    from .sam2_model import ensure_checkpoint
    from .settings import find_settings_path, load_settings

    sam3 = load_settings(find_settings_path()).values["segmentation"]["model"] == "sam3"
    model = "SAM 3" if sam3 else "SAM2"
    try:
        print(current_device_report().message(), flush=True)
        if sam3:
            print("SAM 3 is downloaded and loaded on its first run in the panel.", flush=True)
        else:
            ensure_checkpoint(notify=lambda message: print(message, flush=True))
    except Exception as error:  # noqa: BLE001 - the app is still usable without it
        print(
            f"[Warning] Could not prepare {model} ({error}). {model} will try again "
            "when you run it.",
            file=sys.stderr,
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if args.check:
        from .environment import report_lines

        print("\n".join(report_lines()))
        return

    _prepare()

    import napari

    from ._widget import ParticleCounterWidget

    viewer = napari.Viewer(title=f"SAM Particle Counter {__version__}")
    widget = ParticleCounterWidget(viewer)
    viewer.window.add_dock_widget(widget, name="SAM Particle Counter", area="right")
    napari.run()


if __name__ == "__main__":
    main()
