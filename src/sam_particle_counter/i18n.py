"""Text of the panel and its messages, in English and Japanese.

Everything the panel shows is in :data:`TEXTS` and is looked up with
``tr("key")``. The language follows the computer's language (Japanese on a
Japanese system, English otherwise; see :func:`system_language`) and is
chosen once, before the panel is built, with :func:`set_language`.

When adding a text, write it in every language; tests/test_i18n.py checks
this, that ``{placeholders}`` match between languages, and that the text can
be printed on a Japanese Windows console (napari also prints its messages
there, and a character such as an en dash stops it).
"""

from __future__ import annotations

import locale
import os
from string import Formatter

LANGUAGES = {"en": "English", "ja": "日本語"}
DEFAULT_LANGUAGE = "en"
LANGUAGE_ENV = "SAM_PARTICLE_COUNTER_LANGUAGE"

TEXTS: dict[str, dict[str, str]] = {
    # --- Sections ----------------------------------------------------------
    "section.image": {"en": "1. Image", "ja": "1. 画像"},
    "section.roi": {"en": "2. Area to count (ROI)", "ja": "2. 数える範囲（ROI）"},
    "section.segment": {"en": "3. Find particles with SAM2", "ja": "3. SAM2 で粒を見つける"},
    "section.parameters": {"en": "SAM2 parameters", "ja": "SAM2 のパラメータ"},
    "section.fix": {"en": "4. Fix by hand", "ja": "4. 手で直す"},
    "section.export": {"en": "5. Export", "ja": "5. 出力"},
    # --- 1. Image ----------------------------------------------------------
    "open_image": {"en": "Open Image...", "ja": "画像を開く..."},
    "reopen": {"en": "Reopen Analysis...", "ja": "解析を開き直す..."},
    "reopen.tip": {
        "en": "Open an exported folder to check or fix the analysis again.",
        "ja": "出力したフォルダを開いて、解析を確かめ直したり直したりします。",
    },
    "image.none": {
        "en": "No image is open. Open one, or drop it on the window.",
        "ja": "画像が開かれていません。開くか、ウィンドウにドロップしてください。",
    },
    "image.current": {
        "en": "{name} ({width} × {height} px)",
        "ja": "{name}（{width} × {height} px）",
    },
    "close_image": {"en": "Close Image", "ja": "画像を閉じる"},
    "close_image.tip": {
        "en": "Remove all layers to start on the next image.",
        "ja": "すべてのレイヤーを消して、次の画像に進みます。",
    },
    # --- 2. ROI ------------------------------------------------------------
    "roi.hint": {
        "en": "Draw one rectangle around the area to count on the {layer} layer, then crop. "
        "If there are several, the last one is used.",
        "ja": "{layer} レイヤーに、数える範囲を囲む長方形を 1 つ描いてから切り抜きます。"
        "複数あるときは、最後に描いたものを使います。",
    },
    "crop": {"en": "Crop to ROI", "ja": "ROI で切り抜く"},
    # --- 3. SAM2 -----------------------------------------------------------
    "run": {"en": "Run SAM2", "ja": "SAM2 を実行"},
    "cancel": {"en": "Cancel", "ja": "中止"},
    "progress.loading": {"en": "Loading SAM2...", "ja": "SAM2 を読み込んでいます..."},
    "progress.running": {
        "en": "Finding particles... {elapsed}",
        "ja": "粒を探しています... {elapsed}",
    },
    "progress.remaining": {
        "en": "Finding particles... {elapsed} (about {remaining} left)",
        "ja": "粒を探しています... {elapsed}（残り {remaining} ほど）",
    },
    "progress.finishing": {
        "en": "Removing duplicate masks... {elapsed}",
        "ja": "重なったマスクを除いています... {elapsed}",
    },
    "progress.cancelling": {"en": "Stopping...", "ja": "止めています..."},
    "progress.done": {
        "en": "{count} particles found in {elapsed}. Masks removed as too large: {large}; "
        "as duplicates: {removed}.",
        "ja": "{count} 個の粒が見つかりました（{elapsed}）。除いたマスク: 大きすぎる {large} 個、"
        "重複 {removed} 個。",
    },
    "progress.cancelled": {"en": "Canceled.", "ja": "中止しました。"},
    "progress.failed": {"en": "SAM2 stopped with an error.", "ja": "SAM2 がエラーで止まりました。"},
    "param.reset": {"en": "Reset to Defaults", "ja": "初期値に戻す"},
    "param.points_per_side": {"en": "Points per side", "ja": "1 辺の点の数"},
    "param.points_per_side.tip": {
        "en": "SAM2 tries a grid of points this many per side. More points find smaller "
        "particles but take longer (time grows with the square).",
        "ja": "SAM2 は、1 辺にこの数だけ並べた格子状の点から粒を探します。多いほど小さい粒も"
        "見つかりますが、時間がかかります（時間は 2 乗で増えます）。",
    },
    "param.pred_iou_thresh": {"en": "Predicted IoU threshold", "ja": "予測 IoU のしきい値"},
    "param.pred_iou_thresh.tip": {
        "en": "Masks SAM2 rates below this quality are dropped. Lower it to keep more "
        "uncertain particles.",
        "ja": "SAM2 が自分で見積もった質がこれより低いマスクは捨てます。下げると、自信のない粒も残ります。",
    },
    "param.stability_score_thresh": {"en": "Stability threshold", "ja": "安定性のしきい値"},
    "param.stability_score_thresh.tip": {
        "en": "Masks whose outline changes a lot with the cut-off are dropped.",
        "ja": "境界の決め方で形が大きく変わるマスクは捨てます。",
    },
    "param.crop_n_layers": {"en": "Crop layers", "ja": "分割の段数"},
    "param.crop_n_layers.tip": {
        "en": "Also run SAM2 on 2 × 2 (and smaller) tiles of the image, which helps with small "
        "particles. 0 runs on the whole image only and is about 5 times faster.",
        "ja": "画像を 2 × 2（さらに細かく）に分けた範囲でも SAM2 を実行し、小さい粒を見つけやすくします。"
        "0 にすると画像全体だけで実行し、5 倍ほど速くなります。",
    },
    "param.crop_n_points_downscale_factor": {
        "en": "Point reduction per layer",
        "ja": "段ごとの点の間引き",
    },
    "param.crop_n_points_downscale_factor.tip": {
        "en": "Divide the points per side by this on each crop layer.",
        "ja": "分割した段ごとに、1 辺の点の数をこの数で割ります。",
    },
    "param.max_area_fraction": {
        "en": "Largest mask (share of the crop)",
        "ja": "マスクの大きさの上限（範囲に対する割合）",
    },
    "param.max_area_fraction.tip": {
        "en": "Masks covering more than this share of the cropped image are dropped first: "
        "SAM2 often returns the paper background as one big mask. 1.00 keeps every mask.",
        "ja": "切り抜いた画像のうち、この割合より広いマスクを最初に除きます。"
        "SAM2 は背景の紙を 1 つの大きなマスクとして返すことが多いためです。"
        "1.00 にすると、どのマスクも残します。",
    },
    "param.deduplicate_masks": {"en": "Remove duplicate masks", "ja": "重なったマスクを除く"},
    "param.deduplicate_masks.tip": {
        "en": "Drop a mask that lies inside, or mostly over, a better one.",
        "ja": "ほかのマスクの中にある、またはほとんど重なっているマスクのうち、質の低い方を除きます。",
    },
    "param.contain_thresh": {"en": "Containment threshold", "ja": "包含のしきい値"},
    "param.contain_thresh.tip": {
        "en": "A mask counts as inside another when at least this share of it is covered.",
        "ja": "マスクのこの割合以上がほかのマスクに覆われていれば、中にあるとみなします。",
    },
    "param.iou_thresh": {"en": "Overlap (IoU) threshold", "ja": "重なり（IoU）のしきい値"},
    "param.iou_thresh.tip": {
        "en": "Two masks overlapping at least this much count as duplicates.",
        "ja": "2 つのマスクがこれ以上重なっていれば、重複とみなします。",
    },
    # --- 4. Fix ------------------------------------------------------------
    "fix.locked": {
        "en": "Editing is paused while SAM2 runs. Its result will replace these labels; "
        "if you cancel, they stay as they are.",
        "ja": "SAM2 の実行中は編集できません。結果が出るとラベルは置き換わり、"
        "中止すると今のまま残ります。",
    },
    "fix.hint": {
        "en": "Choose a tool, then fix the {layer} layer on the image. Each particle has "
        "its own label number; New Particle picks one that is not used yet.",
        "ja": "道具を選んで、画像の上で {layer} レイヤーを直します。粒ごとにラベル番号が"
        "違います。「新しい粒」を押すと、まだ使っていない番号になります。",
    },
    "tool.pan_zoom": {"en": "Move", "ja": "移動"},
    "tool.pan_zoom.tip": {
        "en": "Move and zoom the image without changing the labels.",
        "ja": "ラベルを変えずに、画像を動かしたり拡大したりします。",
    },
    "tool.paint": {"en": "Paint", "ja": "塗る"},
    "tool.paint.tip": {
        "en": "Paint with the label number.",
        "ja": "ラベル番号で塗ります。",
    },
    "tool.polygon": {"en": "Polygon", "ja": "多角形"},
    "tool.polygon.tip": {
        "en": "Click around a particle, then double-click to fill the outline with the "
        "label number.",
        "ja": "粒の周りを順にクリックし、最後にダブルクリックすると、囲んだ所をラベル番号で塗ります。",
    },
    "tool.fill": {"en": "Fill", "ja": "塗りつぶし"},
    "tool.fill.tip": {
        "en": "Click a particle to change all of it to the label number. "
        "With label 0, the particle is removed.",
        "ja": "クリックした粒を、まるごとラベル番号に変えます。番号が 0 なら、その粒が消えます。",
    },
    "tool.erase": {"en": "Erase", "ja": "消す"},
    "tool.erase.tip": {
        "en": "Erase what you brush over back to background (0).",
        "ja": "なぞった所を背景（0）に戻します。",
    },
    "tool.pick": {"en": "Pick", "ja": "スポイト"},
    "tool.pick.tip": {
        "en": "Click a particle to paint with its label number.",
        "ja": "クリックした粒のラベル番号で塗れるようにします。",
    },
    "fix.label": {"en": "Label number", "ja": "ラベル番号"},
    "fix.label.tip": {
        "en": "The number to paint with. 0 is the background.",
        "ja": "塗るときの番号です。0 は背景です。",
    },
    "fix.new_particle": {"en": "New Particle", "ja": "新しい粒"},
    "fix.new_particle.tip": {
        "en": "Switch to a label number no particle has yet, ready to paint.",
        "ja": "まだどの粒にも使っていない番号に変えて、塗れるようにします。",
    },
    "fix.brush": {"en": "Brush size", "ja": "ブラシの太さ"},
    "fix.undo": {"en": "Undo", "ja": "元に戻す"},
    "fix.undo.tip": {"en": "Undo the last edit (Ctrl+Z).", "ja": "最後の編集を取り消します（Ctrl+Z）。"},
    "fix.redo": {"en": "Redo", "ja": "やり直す"},
    "fix.redo.tip": {
        "en": "Redo the edit you undid (Ctrl+Shift+Z).",
        "ja": "取り消した編集をもう一度行います（Ctrl+Shift+Z）。",
    },
    "fix.count": {
        "en": "Particles: {count} (SAM2 found {sam2})",
        "ja": "粒の数: {count}（SAM2 の結果は {sam2}）",
    },
    # --- 5. Export ---------------------------------------------------------
    "export.dir": {"en": "Output folder", "ja": "出力先"},
    "browse": {"en": "Browse...", "ja": "選ぶ..."},
    "export.reviewed": {
        "en": "Reviewed (use for the ML dataset)",
        "ja": "確認済み（機械学習用データセットに使う）",
    },
    "export.reviewed.tip": {
        "en": "Tick when the labels have been checked and fixed. Only reviewed exports go "
        "into the machine-learning dataset.",
        "ja": "ラベルを確かめて直し終えたらチェックします。チェックして出力した画像だけが"
        "機械学習用データセットに入ります。",
    },
    "export": {"en": "Export", "ja": "出力する"},
    "dataset": {"en": "Build ML Dataset", "ja": "機械学習用データセットを作る"},
    "dataset.tip": {
        "en": "Gather the reviewed exports in the output folder into ml_dataset "
        "(COCO format and label images).",
        "ja": "出力先にある確認済みの結果を ml_dataset にまとめます（COCO 形式とラベル画像）。",
    },
    # --- Messages ----------------------------------------------------------
    "msg.image_added": {"en": "Image: {name}", "ja": "画像: {name}"},
    "msg.one_image": {
        "en": "{name} was added, but the panel keeps working on {current}. "
        "Close Image first to analyse another image.",
        "ja": "{name} を追加しましたが、パネルは {current} の作業を続けます。"
        "別の画像を解析するときは、先に「画像を閉じる」を押してください。",
    },
    "msg.open_failed": {
        "en": "Could not open {name}: {error}",
        "ja": "{name} を開けませんでした: {error}",
    },
    "msg.no_image": {"en": "Open an image first.", "ja": "先に画像を開いてください。"},
    "msg.no_roi": {
        "en": "Draw a rectangle on {layer} first.",
        "ja": "先に {layer} に長方形を描いてください。",
    },
    "msg.roi_outside": {
        "en": "The rectangle does not overlap the image.",
        "ja": "長方形が画像に重なっていません。",
    },
    "msg.cropped": {
        "en": "Cropped y {ymin} to {ymax}, x {xmin} to {xmax}.",
        "ja": "y {ymin}～{ymax}、x {xmin}～{xmax} を切り抜きました。",
    },
    "msg.crop_first": {"en": "Crop to the ROI first.", "ja": "先に ROI で切り抜いてください。"},
    "msg.busy": {"en": "SAM2 is already running.", "ja": "SAM2 はすでに実行中です。"},
    "msg.sam2_failed": {
        "en": "SAM2 failed: {error}",
        "ja": "SAM2 でエラーが起きました: {error}",
    },
    "msg.result_outdated": {
        "en": "The SAM2 result was not used: the image was closed or cropped again while SAM2 ran.",
        "ja": "SAM2 の実行中に画像を閉じたか切り抜き直したので、結果は使いませんでした。",
    },
    "msg.no_masks": {"en": "SAM2 found no particles.", "ja": "SAM2 は粒を見つけられませんでした。"},
    "msg.segment_first": {"en": "Run SAM2 first.", "ja": "先に SAM2 を実行してください。"},
    "msg.exported": {
        "en": "Exported to {folder} (SAM2 {sam2}, final {final}).",
        "ja": "{folder} に出力しました（SAM2 {sam2} 個、最終 {final} 個）。",
    },
    "msg.export_failed": {"en": "Export failed: {error}", "ja": "出力できませんでした: {error}"},
    "msg.reopened": {
        "en": "Reopened {name} from {folder}.",
        "ja": "{folder} から {name} を開き直しました。",
    },
    "msg.reopen_failed": {
        "en": "Could not reopen {path}: {error}",
        "ja": "{path} を開き直せませんでした: {error}",
    },
    "msg.canceled": {"en": "Canceled.", "ja": "取りやめました。"},
    "msg.dataset_done": {
        "en": "ML dataset: {images} images, {particles} particles in {folder}.",
        "ja": "機械学習用データセット: {folder} に画像 {images} 枚、粒 {particles} 個。",
    },
    "msg.dataset_failed": {
        "en": "ML dataset not built: {error}",
        "ja": "機械学習用データセットを作れませんでした: {error}",
    },
    "msg.closed": {"en": "Removed {count} layers.", "ja": "{count} 個のレイヤーを消しました。"},
    # --- Dialogs -----------------------------------------------------------
    "dialog.open_image": {"en": "Open an image", "ja": "画像を開く"},
    "dialog.image_filter": {"en": "Images ({patterns});;All files (*)", "ja": "画像 ({patterns});;すべてのファイル (*)"},
    "dialog.reopen": {
        "en": "Choose an exported folder (with metadata.yaml)",
        "ja": "出力したフォルダを選ぶ（metadata.yaml のあるフォルダ）",
    },
    "dialog.locate_source": {
        "en": "The original image was not found. Where is {name}?",
        "ja": "元の画像が見つかりません。{name} はどこにありますか？",
    },
    "dialog.output_dir": {"en": "Choose the output folder", "ja": "出力先を選ぶ"},
    "confirm.close.title": {"en": "Close image", "ja": "画像を閉じる"},
    "confirm.close": {
        "en": "Remove all {count} layers? Changes that were not exported are lost.",
        "ja": "{count} 個のレイヤーをすべて消しますか？出力していない変更は失われます。",
    },
    "confirm.recrop.title": {"en": "Crop again", "ja": "切り抜き直す"},
    "confirm.recrop": {
        "en": "Cropping again removes the SAM2 result and the fixes made to it. Continue?",
        "ja": "切り抜き直すと、SAM2 の結果と手で直した内容が消えます。続けますか？",
    },
    "confirm.rerun.title": {"en": "Run SAM2 again", "ja": "SAM2 をもう一度実行"},
    "confirm.rerun": {
        "en": "Running SAM2 again replaces the labels, including the fixes made by hand. "
        "Continue?",
        "ja": "SAM2 をもう一度実行すると、手で直した内容も含めてラベルが置き換わります。続けますか？",
    },
    "confirm.replace.title": {"en": "Replace the open image", "ja": "開いている画像を閉じる"},
    "confirm.replace": {
        "en": "This closes the {count} open layers. Changes that were not exported are lost. "
        "Continue?",
        "ja": "開いている {count} 個のレイヤーを閉じます。出力していない変更は失われます。続けますか？",
    },
}

_language = DEFAULT_LANGUAGE


def language_from_locale(name: str) -> str:
    """``"ja"`` for a Japanese locale name (``ja_JP``, ``ja-JP``, ``Japanese_Japan``), else ``"en"``."""
    code = name.replace("-", "_").split("_")[0].split(".")[0].lower()
    if code == "japanese":  # how Python spells it on Windows
        code = "ja"
    return code if code in LANGUAGES else DEFAULT_LANGUAGE


def system_language() -> str:
    """The language the panel uses on this computer.

    The environment variable ``SAM_PARTICLE_COUNTER_LANGUAGE`` (``en`` or
    ``ja``) overrides the computer's language.
    """
    forced = os.environ.get(LANGUAGE_ENV, "").strip().lower()
    if forced in LANGUAGES:
        return forced
    try:
        from qtpy.QtCore import QLocale

        name = QLocale.system().name()
    except Exception:  # noqa: BLE001 - Qt missing or not usable: ask Python
        name = locale.getlocale()[0] or ""
    return language_from_locale(name)


def set_language(language: str) -> None:
    global _language
    _language = language if language in LANGUAGES else DEFAULT_LANGUAGE


def get_language() -> str:
    return _language


def tr(key: str, language: str | None = None, **values: object) -> str:
    """The text for ``key`` in the current language, with ``{placeholders}`` filled in."""
    entry = TEXTS[key]
    text = entry.get(language or _language) or entry[DEFAULT_LANGUAGE]
    return text.format(**values) if values else text


def placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(text) if name}
