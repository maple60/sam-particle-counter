"""napari side of the workflow: the layers of one image and what the panel's buttons do.

The image and mask processing lives in napari-independent modules
(:mod:`.masks`, :mod:`.segmentation`, :mod:`.export`, :mod:`.resume`,
:mod:`.dataset`); this module finds the layers, passes their arrays to those
functions and adds the results back as layers. The panel (:mod:`._widget`)
calls these methods; it runs inference in a background thread and hands
the result to :meth:`WorkflowController.apply_segmentation`.

One image is analysed at a time. For example, with SAM2::

    sample                                  the image
    sample_ROI                              the rectangle to count in
    sample_cropped                          the area inside the rectangle
    sample_cropped_sam2_auto_labels         the particles, edited by hand
    sample_cropped_sam2_auto_labels_original  SAM2's result (hidden, read-only)
    sample_cropped_sam2_auto_ids            particle numbers

The cropped image and the layers above it are placed where the rectangle is
in the image, so they line up with it.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable

import numpy as np
from napari.layers import Image, Labels, Points, Shapes
from napari.utils import CyclicLabelColormap
from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QFileDialog, QMessageBox

from . import dataset, export, masks, resume, segmentation
from .i18n import MODEL_NAMES, tr
from .roi import latest_rectangle_bbox, rectangle_to_bbox
from .sam2_model import Sam2Models, model_record
from .sam3_model import Sam3Models, Sam3Params

# Key under which this package stores its own information in layer.metadata.
METADATA_KEY = "sam_particle_counter"
# Which part of the workflow a layer is (layer.metadata[METADATA_KEY]["role"]).
ROLE_ROI = "roi"
ROLE_CROPPED = "cropped"
ROLE_LABELS = "labels"
ROLE_LABELS_ORIGINAL = "labels_original"
ROLE_IDS = "ids"

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
ROI_COLOR = "#DA702C"


class Stage(IntEnum):
    """How far the current image has got; the panel enables its buttons by this."""

    NO_IMAGE = 0
    IMAGE = 1
    CROPPED = 2
    SEGMENTED = 3


@dataclass(frozen=True)
class LayerNames:
    image: str
    backend: str = "sam2"

    @property
    def roi(self) -> str:
        return f"{self.image}_ROI"

    @property
    def cropped(self) -> str:
        return f"{self.image}_cropped"

    @property
    def labels(self) -> str:
        return f"{self.cropped}_{self.backend}_auto_labels"

    @property
    def labels_original(self) -> str:
        return f"{self.cropped}_{self.backend}_auto_labels_original"

    @property
    def ids(self) -> str:
        return f"{self.cropped}_{self.backend}_auto_ids"

    def derived(self) -> tuple[str, ...]:
        """Layers made from the crop; they go stale when the image is cropped again."""
        return (self.cropped, self.labels, self.labels_original, self.ids)


def image_filter() -> str:
    """File-dialog filter that shows the images the app can open."""
    return tr("dialog.image_filter", patterns=" ".join(f"*{s}" for s in IMAGE_SUFFIXES))


def role_of(layer: Any) -> str | None:
    payload = dict(getattr(layer, "metadata", {}) or {}).get(METADATA_KEY)
    return payload.get("role") if isinstance(payload, dict) else None


def layer_payload(layer: Any) -> dict:
    """This package's entry in ``layer.metadata`` ({} when absent)."""
    payload = dict(getattr(layer, "metadata", {}) or {}).get(METADATA_KEY, {})
    return payload if isinstance(payload, dict) else {}


def _metadata(role: str, **values: Any) -> dict:
    """``metadata=`` for a layer this package adds; set at creation, so the insert
    event already sees the role."""
    return {METADATA_KEY: {"role": role, **values}}


def _note_undone_filters(labels: Labels) -> None:
    """Mark the size filters that undo has taken back.

    The labels cannot tell: painting and filling change the same pixels. napari
    moves an undone step to its redo history, which the next edit clears, so this
    has to run after every undo and before that edit.
    """
    for entry in layer_payload(labels).get("size_filters", []):
        if "step" not in entry:  # read back from an export, past undoing
            continue
        if any(item[0] is entry["step"] for item in labels._redo_history):
            entry["undone"] = True
        elif any(item[0] is entry["step"] for item in labels._undo_history):
            entry["undone"] = False
        # In neither: cleared or too old to undo, so it stays as it was.


def _on_labels_event(event: Any) -> None:
    _note_undone_filters(event.source)


class WorkflowController:
    """The layers of the current image and the steps that change them.

    ``on_change`` is called whenever the layers change in a way the panel
    shows (a step done, a layer removed, a brush stroke on the labels).
    """

    def __init__(
        self,
        viewer: Any,
        sam2_models: Sam2Models | None = None,
        dialog_parent: Any = None,
        on_change: Callable[[], None] | None = None,
    ):
        self.viewer = viewer
        self.sam2_models = sam2_models or Sam2Models(notify=show_info)
        self.sam3_models = Sam3Models()
        # Parent widget for dialogs (the dock widget).
        self.dialog_parent = dialog_parent
        self.on_change = on_change or (lambda: None)
        self.names: LayerNames | None = None
        self._zoom_handler: Callable | None = None
        # The particle numbers are moved after edits, once per panel refresh.
        self._ids_stale = False
        # Goes up whenever the labels change (new labels, an edit, undo), so the
        # panel can tell whether they changed since they were exported.
        self.labels_version = 0
        viewer.layers.events.inserted.connect(self._on_layer_inserted)
        viewer.layers.events.removed.connect(self._on_layer_removed)
        # An image opened before the panel (Plugins > SAM Particle Counter).
        for layer in list(viewer.layers):
            if self._is_new_image(layer):
                self.adopt(layer)
                break

    def disconnect(self) -> None:
        """Stop listening to the viewer (the panel was closed)."""
        self.on_change = lambda: None  # the labels' paint events still reach it
        for event, handler in (
            (self.viewer.layers.events.inserted, self._on_layer_inserted),
            (self.viewer.layers.events.removed, self._on_layer_removed),
            (self.viewer.camera.events.zoom, self._zoom_handler),
        ):
            if handler is not None:
                try:
                    event.disconnect(handler)
                except (RuntimeError, TypeError, ValueError):
                    pass

    # --- Layers -------------------------------------------------------------

    def _layer(self, name: str | None, kind: type) -> Any:
        if name is None or name not in self.viewer.layers:
            return None
        layer = self.viewer.layers[name]
        return layer if isinstance(layer, kind) else None

    def image_layer(self) -> Image | None:
        return self._layer(self.names and self.names.image, Image)

    def roi_layer(self) -> Shapes | None:
        return self._layer(self.names and self.names.roi, Shapes)

    def cropped_layer(self) -> Image | None:
        return self._layer(self.names and self.names.cropped, Image)

    def labels_layer(self) -> Labels | None:
        """The labels being edited, if they belong to the current crop."""
        labels = self._layer(self.names and self.names.labels, Labels)
        cropped = self.cropped_layer()
        if labels is None or cropped is None or labels.data.shape != cropped.data.shape[:2]:
            return None
        return labels

    def original_labels_layer(self) -> Labels | None:
        original = self._layer(self.names and self.names.labels_original, Labels)
        labels = self.labels_layer()
        if original is None or labels is None or original.data.shape != labels.data.shape:
            return None
        return original

    def stage(self) -> Stage:
        if self.image_layer() is None:
            return Stage.NO_IMAGE
        if self.labels_layer() is not None:
            return Stage.SEGMENTED
        if self.cropped_layer() is not None:
            return Stage.CROPPED
        return Stage.IMAGE

    def particle_counts(self) -> tuple[int, int] | None:
        """(particles now, particles found automatically), or None before a run."""
        labels = self.labels_layer()
        if labels is None:
            return None
        original = self.original_labels_layer()
        if original is None:
            original = labels
        return (
            export.count_positive_labels(labels.data),
            export.count_positive_labels(original.data),
        )

    def _is_new_image(self, layer: Any) -> bool:
        return self.names is None and isinstance(layer, Image) and role_of(layer) is None

    def _on_layer_inserted(self, event: Any) -> None:
        layer = event.value
        if self._is_new_image(layer):
            self.adopt(layer)
        elif isinstance(layer, Image) and role_of(layer) is None:
            show_info(tr("msg.one_image", current=self.names.image, name=layer.name))
        self.on_change()

    def _on_layer_removed(self, event: Any) -> None:
        layer = event.value
        if self.names is not None:
            if layer.name == self.names.image and isinstance(layer, Image):
                # The image is gone; the next one opened becomes the current image.
                self.names = None
            elif layer.name == self.names.ids:
                self._disconnect_zoom()
        self.on_change()

    def adopt(self, layer: Image) -> None:
        """Make ``layer`` the current image and get its ROI layer ready for drawing."""
        self.names = LayerNames(layer.name)
        # A reopened panel can inherit a previous SAM 3 result.
        sam3_names = LayerNames(layer.name, "sam3")
        if role_of(self._layer(sam3_names.labels, Labels)) == ROLE_LABELS:
            self.names = sam3_names
        roi = self.roi_layer()
        if roi is None:
            roi = self.viewer.add_shapes(
                ndim=2,
                name=self.names.roi,
                edge_color=ROI_COLOR,
                face_color="transparent",
                edge_width=2,
                metadata=_metadata(ROLE_ROI),
            )
        # The guide moves on once a rectangle is drawn.
        roi.events.data.connect(self._on_roi_edited)
        # Labels left by a panel that was closed and opened again.
        labels = self.labels_layer()
        if labels is not None:
            self._watch_labels(labels)
        # napari selects a new layer after the insert event; draw after that.
        QTimer.singleShot(0, lambda: self._start_drawing(roi))
        self.on_change()

    def _on_roi_edited(self, _event: Any = None) -> None:
        self.on_change()

    def has_rectangle(self) -> bool:
        """Whether a rectangle has been drawn on the ROI layer."""
        roi = self.roi_layer()
        return roi is not None and len(roi.data) > 0

    def _start_drawing(self, roi: Shapes) -> None:
        if roi in self.viewer.layers and roi is self.roi_layer():
            self.viewer.layers.selection.select_only(roi)
            roi.mode = "add_rectangle"

    def _delete_all_layers(self) -> int:
        count = len(self.viewer.layers)
        self.viewer.layers.clear()
        self.names = None
        self.on_change()
        return count

    def _remove(self, names: tuple[str, ...]) -> None:
        for name in names:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)

    def _fit_view(self, layer: Any) -> None:
        """Center the view on ``layer`` and zoom so that it fills the canvas."""
        h, w = layer.data.shape[:2]
        ty, tx = (float(v) for v in layer.translate[-2:])
        self.viewer.camera.center = (ty + h / 2.0, tx + w / 2.0)
        canvas = getattr(self.viewer, "_canvas_size", None)
        if canvas is not None and min(canvas) > 1:
            self.viewer.camera.zoom = 0.95 * min(canvas[0] / h, canvas[1] / w)

    # --- Dialogs (tests replace these methods) -----------------------------

    def confirm(self, title: str, text: str) -> bool:
        answer = QMessageBox.question(
            self.dialog_parent,
            title,
            text,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def ask_source_image(self, analysis: resume.SavedAnalysis) -> Path | None:
        """Ask where the original image is now (None if canceled)."""
        start = analysis.source_path.parent if analysis.source_path else analysis.folder
        name = analysis.source_path.name if analysis.source_path else analysis.image_name
        path, _ = QFileDialog.getOpenFileName(
            self.dialog_parent,
            tr("dialog.locate_source", name=name),
            str(start if start.is_dir() else analysis.folder),
            image_filter(),
        )
        return Path(path) if path else None

    def _confirm_replace(self) -> bool:
        if not len(self.viewer.layers):
            return True
        return self.confirm(
            tr("confirm.replace.title"), tr("confirm.replace", count=len(self.viewer.layers))
        )

    # --- 1. Image -------------------------------------------------------------

    def open_image(self, path: str | Path) -> bool:
        """Close what is open (after asking) and open the image at ``path``."""
        path = Path(path)
        if not self._confirm_replace():
            return False
        self._delete_all_layers()
        try:
            opened = self.viewer.open(str(path), plugin="napari")
        except Exception as error:  # noqa: BLE001 - napari raises various reader errors
            show_warning(tr("msg.open_failed", name=path.name, error=error))
            return False
        image = next((layer for layer in opened if isinstance(layer, Image)), None)
        if image is None:
            show_warning(tr("msg.open_failed", name=path.name, error="not an image"))
            return False
        if self.names is None:
            self.adopt(image)
        return True

    def close_image(self) -> bool:
        """Remove all layers (after asking) to start on the next image."""
        count = len(self.viewer.layers)
        if not count:
            return True
        if not self.confirm(tr("confirm.close.title"), tr("confirm.close", count=count)):
            return False
        show_info(tr("msg.closed", count=self._delete_all_layers()))
        return True

    # --- 2. ROI -----------------------------------------------------------------

    def crop_to_roi(self) -> Image | None:
        """Crop the image to the last rectangle on the ROI layer."""
        image = self.image_layer()
        if image is None:
            show_warning(tr("msg.no_image"))
            return None
        roi = self.roi_layer()
        if roi is None or len(roi.data) == 0:
            show_warning(tr("msg.no_roi", layer=self.names.roi))
            return None
        bbox = rectangle_to_bbox(roi.data[-1], image.data.shape[:2])
        if bbox is None:
            show_warning(tr("msg.roi_outside"))
            return None
        if self.labels_layer() is not None and not self.confirm(
            tr("confirm.recrop.title"), tr("confirm.recrop")
        ):
            return None
        self._remove(self.names.derived())
        cropped = self._add_cropped_layer(image, bbox)
        ymin, ymax, xmin, xmax = bbox
        show_info(tr("msg.cropped", ymin=ymin, ymax=ymax, xmin=xmin, xmax=xmax))
        self.on_change()
        return cropped

    def _add_cropped_layer(self, image: Image, bbox: list[int]) -> Image:
        """Add ``<image>_cropped`` for ``bbox`` ([ymin, ymax, xmin, xmax]) where the box is."""
        ymin, ymax, xmin, xmax = bbox
        cropped = self.viewer.add_image(
            image.data[ymin:ymax, xmin:xmax],
            name=self.names.cropped,
            rgb=image.rgb,
            translate=(ymin, xmin),
            metadata=_metadata(
                ROLE_CROPPED, source_image=self.names.image, crop_bbox_yx=[ymin, ymax, xmin, xmax]
            ),
        )
        self.viewer.layers.selection.select_only(cropped)
        self._fit_view(cropped)
        return cropped

    def crop_bbox(self) -> list[int] | None:
        """The [ymin, ymax, xmin, xmax] the current crop was made from."""
        cropped = self.cropped_layer()
        if cropped is None:
            return None
        bbox = layer_payload(cropped).get("crop_bbox_yx")
        if bbox is not None and len(bbox) == 4:
            ymin, ymax, xmin, xmax = (int(v) for v in bbox)
            if (ymax - ymin, xmax - xmin) == tuple(cropped.data.shape[:2]):
                return [ymin, ymax, xmin, xmax]
        roi, image = self.roi_layer(), self.image_layer()
        if roi is None or image is None:
            return None
        return latest_rectangle_bbox(roi.data, image.data.shape[:2])

    # --- 3. Find particles ------------------------------------------------------------------

    def prepare_segmentation(self, backend: str = "sam2") -> np.ndarray | None:
        """The RGB uint8 crop, or None if inference cannot run now.

        Asks first when running again would discard fixes made by hand.
        """
        cropped = self.cropped_layer()
        if cropped is None:
            show_warning(tr("msg.crop_first"))
            return None
        try:
            image_rgb = masks.to_rgb_uint8(cropped.data)
        except ValueError as error:
            show_warning(tr("msg.segment_failed", model=MODEL_NAMES[backend], error=error))
            return None
        labels, original = self.labels_layer(), self.original_labels_layer()
        edited = labels is not None and (
            original is None or not np.array_equal(labels.data, original.data)
        )
        if edited and not self.confirm(
            tr("confirm.rerun.title", model=MODEL_NAMES[backend]),
            tr("confirm.rerun", model=MODEL_NAMES[backend]),
        ):
            return None
        return image_rgb

    def lock_labels(self, locked: bool) -> None:
        """Stop hand edits while inference runs or allow them again.

        napari leaves the paint tools and switches to pan/zoom while a layer is locked.
        """
        labels = self.labels_layer()
        if labels is not None:
            labels.editable = not locked

    def apply_segmentation(
        self, result: segmentation.SegmentationResult, image_name: str
    ) -> Labels | None:
        """Show a result as the labels to edit. ``image_name`` is the image it was run on."""
        cropped = self.cropped_layer()
        if (
            self.names is None
            or self.names.image != image_name
            or cropped is None
            or cropped.data.shape[:2] != result.labels.shape
        ):
            # The image was closed or cropped again during inference.
            show_warning(tr("msg.result_outdated"))
            return None
        backend = segmentation.backend_for(result.params)
        if result.count == 0:
            show_warning(tr("sam3.no_masks" if backend == "sam3" else "msg.no_masks"))
            return None
        run = {
            **result.run_record(),
            "image_layer": cropped.name,
            "mask_count_after_processing": result.count,
        }
        return self._add_labels_layers(result.labels, result.labels.copy(), run)

    def predict(
        self, image_rgb: np.ndarray, params: segmentation.RunParams, **callbacks: Any
    ) -> segmentation.SegmentationResult:
        """Worker entry point: run the model ``params`` belong to.

        On an NVIDIA GPU the other model stays loaded, so switching back does
        not load it again: on the example, a second SAM 3 run took 1.5 s
        instead of 17 s. Both together used at most 6.8 GB there; if the GPU
        runs out of memory, the other model is released and the run is tried
        once more. On the CPU or an Apple GPU
        only the selected model is kept, to save memory.
        """
        import torch  # loaded with the models anyway

        if isinstance(params, Sam3Params):
            models, other = self.sam3_models, self.sam2_models
        else:
            models, other = self.sam2_models, self.sam3_models
        if not (other.device or "").startswith("cuda"):
            other.release()
        try:
            return segmentation.segment(models, image_rgb, params, **callbacks)
        except torch.cuda.OutOfMemoryError:
            if other.device is None:  # nothing to free
                raise
        other.release()
        torch.cuda.empty_cache()
        return segmentation.segment(models, image_rgb, params, **callbacks)

    def run_segmentation(
        self, params: segmentation.RunParams | None = None
    ) -> Labels | None:
        """Run on the crop in this thread (the panel runs it in the background)."""
        params = params or segmentation.AutoParams()
        backend = segmentation.backend_for(params)
        image_rgb = self.prepare_segmentation(backend)
        if image_rgb is None:
            return None
        image_name = self.names.image
        try:
            result = self.predict(image_rgb, params)
        except Exception as error:  # noqa: BLE001 - shown to the user
            show_warning(tr("msg.segment_failed", model=MODEL_NAMES[backend], error=error))
            traceback.print_exc()
            return None
        return self.apply_segmentation(result, image_name)

    def _add_labels_layers(
        self, labels: np.ndarray, original_labels: np.ndarray, run: dict
    ) -> Labels:
        """Replace the previous layers only after a successful run or reopen."""
        old = self.names
        self._remove((old.labels, old.labels_original, old.ids))
        self.names = names = LayerNames(old.image, run.get("backend", "sam2"))
        translate = self.cropped_layer().translate
        colormap = CyclicLabelColormap(colors=["transparent", *export.label_palette()])
        labels_layer = self.viewer.add_labels(
            labels,
            name=names.labels,
            opacity=0.8,
            colormap=colormap,
            translate=translate,
            metadata=_metadata(ROLE_LABELS, **run),
        )
        original_layer = self.viewer.add_labels(
            original_labels,
            name=names.labels_original,
            opacity=0.0,
            visible=False,
            colormap=colormap,
            translate=translate,
            metadata=_metadata(ROLE_LABELS_ORIGINAL, **run),
        )
        original_layer.editable = False
        labels_layer.selected_label = int(np.max(labels)) + 1  # a free number for a new particle
        self._add_id_layer(labels_layer)
        self._watch_labels(labels_layer)
        self.labels_version += 1
        self.viewer.layers.selection.select_only(labels_layer)
        self.on_change()
        return labels_layer

    def _watch_labels(self, layer: Labels) -> None:
        """Hear about painting and filling, new data, and undo/redo (set_data).

        napari ignores a callback that is already connected.
        """
        events = layer.events
        for event in (events.paint, events.data, events.set_data):
            event.connect(_on_labels_event)
            event.connect(self._on_labels_edited)

    def _on_labels_edited(self, _event: Any = None) -> None:
        self._ids_stale = True
        self.labels_version += 1
        self.on_change()

    def id_layer(self) -> Points | None:
        return self._layer(self.names.ids if self.names else None, Points)

    def refresh_ids(self) -> None:
        """Move the particle numbers to where the particles are after edits."""
        if not self._ids_stale:
            return
        self._ids_stale = False
        labels, id_layer = self.labels_layer(), self.id_layer()
        if labels is None or id_layer is None:
            return
        ids, centers = export.label_centers(labels.data)
        id_layer.data = centers
        id_layer.features = {"id": ids.astype(str).astype(object)}
        # Points added by the new data get napari's default colors.
        id_layer.face_color = "transparent"
        id_layer.border_color = "transparent"

    def _add_id_layer(self, labels_layer: Labels) -> None:
        """Particle numbers at the particles' centers (moved after edits by refresh_ids)."""
        ids, centers = export.label_centers(labels_layer.data)
        id_layer = self.viewer.add_points(
            centers,
            name=self.names.ids,
            features={"id": ids.astype(str).astype(object)},
            size=0.1,
            face_color="transparent",
            border_color="transparent",
            text={"string": "{id}", "color": "black", "size": self._id_text_size()},
            translate=labels_layer.translate,
            metadata=_metadata(ROLE_IDS),
        )
        self._disconnect_zoom()

        def on_zoom(_event: Any = None) -> None:
            if id_layer in self.viewer.layers:
                id_layer.text.size = self._id_text_size()

        self._zoom_handler = on_zoom
        self.viewer.camera.events.zoom.connect(on_zoom)

    def _id_text_size(self) -> float:
        zoom = float(self.viewer.camera.zoom)
        return float(np.clip(8.0 + 2.0 * np.log2(max(zoom, 1e-3)), 7.0, 20.0))

    def _disconnect_zoom(self) -> None:
        if self._zoom_handler is not None:
            self.viewer.camera.events.zoom.disconnect(self._zoom_handler)
            self._zoom_handler = None

    # --- 4. Fix: the size filter ------------------------------------------------------

    def small_particles(self, min_percent: float) -> tuple[int, float] | None:
        """(how many the size filter would remove, its limit in pixels), or None before a run."""
        labels = self.labels_layer()
        if labels is None:
            return None
        ids, min_area = masks.small_labels(labels.data, min_percent)
        return len(ids), min_area

    def remove_small_particles(self, min_percent: float) -> int:
        """Remove particles below ``min_percent`` % of the median area, as one undo step."""
        labels = self.labels_layer()
        if labels is None or not labels.editable:
            return 0
        ids, min_area = masks.small_labels(labels.data, min_percent)
        if not len(ids):
            return 0
        _note_undone_filters(labels)
        labels.data_setitem(np.nonzero(np.isin(labels.data, ids)), 0)
        payload = layer_payload(labels)
        # The filters undone before this edit cannot come back.
        payload["size_filters"] = [
            *(entry for entry in payload.get("size_filters", []) if not entry.get("undone")),
            {
                "min_percent_of_median": min_percent,
                "min_area_px": round(min_area, 1),
                "removed_count": len(ids),
                "step": labels._undo_history[-1][0],  # the edit, to notice its undo
            },
        ]
        show_info(tr("msg.small_removed", count=len(ids), area=f"{min_area:,.0f}"))
        return len(ids)

    def size_filters(self) -> list[dict[str, Any]]:
        """The size filters still in effect (not undone), as metadata.yaml records them."""
        labels = self.labels_layer()
        _note_undone_filters(labels)
        keys = ("min_percent_of_median", "min_area_px", "removed_count")
        return [
            {key: entry[key] for key in keys}
            for entry in layer_payload(labels).get("size_filters", [])
            if not entry.get("undone")
        ]

    # --- 5. Export ----------------------------------------------------------------

    def export(self, output_dir: str | Path, reviewed: bool = False) -> export.ExportResult | None:
        """Write the current analysis to the image's folder for this model."""
        labels = self.labels_layer()
        if labels is None:
            show_warning(tr("msg.segment_first"))
            return None
        original = self.original_labels_layer()
        if original is None:
            original = labels
        cropped, source = self.cropped_layer(), self.image_layer()
        run = layer_payload(original)
        backend = self.names.backend
        try:
            source_rgb = masks.to_rgb_uint8(source.data)
            result = export.write_export(
                Path(output_dir),
                image_name=self.names.image,
                # Set when the image was opened from a file (Open, File > Open, drag and drop).
                source_path=getattr(source.source, "path", None),
                source_rgb=source_rgb,
                cropped_rgb=masks.to_rgb_uint8(cropped.data),
                cropped_layer_name=cropped.name,
                auto_labels=np.asarray(original.data, dtype=np.int32),
                final_labels=np.asarray(labels.data, dtype=np.int32),
                auto_layer_name=original.name,
                final_layer_name=labels.name,
                roi_bbox_yx=self.crop_bbox(),
                # Layers from older panels only used SAM2 and lacked model_info.
                model_info=run.get("model_info") or model_record(),
                run={**run, "size_filters": self.size_filters()},
                reviewed=reviewed,
            )
        except Exception as error:  # noqa: BLE001 - shown to the user
            show_warning(tr("msg.export_failed", error=error))
            traceback.print_exc()
            return None
        counts = result.metadata["counts"]
        show_info(
            tr(
                "msg.exported",
                folder=result.folder,
                model=MODEL_NAMES[backend],
                automatic=counts["sam3_count" if backend == "sam3" else "sam2_after_dedup_count"],
                final=counts["final_count"],
            )
        )
        return result

    def build_dataset(self, output_dir: str | Path) -> dataset.DatasetResult | None:
        try:
            result = dataset.build_dataset(output_dir)
        except (ValueError, OSError) as error:
            show_warning(tr("msg.dataset_failed", error=error))
            return None
        for message in [*result.skipped, *result.warnings]:
            show_warning(message)
        show_info(
            tr(
                "msg.dataset_done",
                images=result.image_count,
                particles=result.particle_count,
                folder=result.folder,
            )
        )
        return result

    # --- Reopen -------------------------------------------------------------------

    def reopen(self, folder: str | Path) -> resume.SavedAnalysis | None:
        """Rebuild the layers of an exported analysis so it can be edited and exported again.

        The original image is opened again (the user is asked to locate it if
        it has moved) and checked against the SHA-256 in metadata.yaml.
        """
        try:
            analysis = resume.read_saved_analysis(folder)
            try:
                source = resume.locate_source(analysis)
            except resume.MissingSourceImage:
                candidate = self.ask_source_image(analysis)
                if candidate is None:
                    show_info(tr("msg.canceled"))
                    return None
                source = resume.locate_source(analysis, candidate)
        except (ValueError, OSError) as error:
            show_warning(tr("msg.reopen_failed", path=folder, error=error))
            return None

        if not self._confirm_replace():
            show_info(tr("msg.canceled"))
            return None
        self._delete_all_layers()
        try:
            opened = self.viewer.open(str(source), plugin="napari", name=analysis.image_name)
            image = next(layer for layer in opened if isinstance(layer, Image))
            resume.check_source_shape(analysis, image.data.shape)
        except (StopIteration, ValueError, OSError) as error:
            self._delete_all_layers()
            show_warning(tr("msg.reopen_failed", path=source, error=error))
            return None
        if self.names is None or self.names.image != image.name:
            self.adopt(image)

        ymin, ymax, xmin, xmax = analysis.roi_bbox_yx
        self.roi_layer().add(
            np.array([[ymin, xmin], [ymin, xmax], [ymax, xmax], [ymax, xmin]], dtype=float),
            shape_type="rectangle",
        )
        self._add_cropped_layer(image, analysis.roi_bbox_yx)
        run = {
            **analysis.run,
            "image_layer": self.names.cropped,
            "mask_count_after_processing": export.count_positive_labels(analysis.auto_labels),
            "reopened_from": str(analysis.folder),
        }
        labels = self._add_labels_layers(analysis.final_labels, analysis.auto_labels, run)
        # Opening the image queued a switch to the ROI layer (drawing mode);
        # select the labels after it, ready for editing.
        QTimer.singleShot(0, lambda: self._select_if_present(labels))
        show_info(tr("msg.reopened", name=analysis.image_name, folder=analysis.folder))
        return analysis

    def _select_if_present(self, layer: Any) -> None:
        if layer in self.viewer.layers:
            self.viewer.layers.selection.select_only(layer)
