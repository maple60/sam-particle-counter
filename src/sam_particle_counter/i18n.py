"""Text of the panel and its messages, in English and Japanese.

Everything the panel shows is in :data:`TEXTS` and is looked up with
``tr("key")``. The language is ``display.language`` of the settings file;
its default, ``auto``, follows the computer's language (Japanese on a
Japanese system, English otherwise; see :func:`choose_language`). It is
chosen once, before the panel is built, with :func:`set_language`, so a
change takes effect when the panel is opened again.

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
MODEL_NAMES = {"sam2": "SAM2", "sam3": "SAM 3"}
# The settings file's display.language for "follow the computer's language".
LANGUAGE_AUTO = "auto"
LANGUAGE_ENV = "SAM_PARTICLE_COUNTER_LANGUAGE"

TEXTS: dict[str, dict[str, str]] = {
    # --- Sections ----------------------------------------------------------
    "section.image": {"en": "1. Image", "ja": "1. 画像"},
    "section.roi": {"en": "2. Area to count (ROI)", "ja": "2. 数える範囲（ROI）"},
    "section.segment": {"en": "3. Find particles", "ja": "3. 粒を見つける"},
    "section.parameters": {"en": "SAM2 parameters", "ja": "SAM2 のパラメータ"},
    "section.fix": {"en": "4. Fix by hand", "ja": "4. 手で直す"},
    "section.export": {"en": "5. Export", "ja": "5. 出力"},
    "section.settings": {"en": "6. Settings", "ja": "6. 設定"},
    "show_guide": {"en": "Show guide", "ja": "案内を表示"},
    "show_guide.tip": {
        "en": "Show a box over the image that explains the next step.",
        "ja": "次に何をするかを、画像の上の小さな枠で案内します。",
    },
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
    # --- 3. Find particles -------------------------------------------------
    "model": {"en": "Model", "ja": "モデル"},
    "model.sam2": {"en": "SAM2 (automatic)", "ja": "SAM2（自動）"},
    "model.sam3": {"en": "SAM 3 (text prompt)", "ja": "SAM 3（語句で指定）"},
    "sam3.prompt": {"en": "Target (English)", "ja": "対象（英語）"},
    "sam3.threshold": {"en": "Detection threshold", "ja": "検出のしきい値"},
    "sam3.threshold.tip": {
        "en": "Lower this to include less certain detections.",
        "ja": "下げると、確信度の低い候補も残ります。",
    },
    "sam3.mask_threshold": {"en": "Mask threshold", "ja": "マスクのしきい値"},
    "sam3.mask_threshold.tip": {
        "en": "Raise this to keep only pixels more likely to belong to each particle.",
        "ja": "上げると、粒に含まれる可能性が高い画素だけを残します。",
    },
    "sam3.hint": {
        "en": "Describe the particles in a few words. First use requires access to "
        "facebook/sam3 on Hugging Face and a 3.4 GB download. Images stay on this computer.",
        "ja": "数える対象を短い英語で指定します。初回は Hugging Face の facebook/sam3 の利用許可と"
        "約 3.4 GB のダウンロードが必要です。画像はこのパソコンで処理します。",
    },
    # Why the SAM 3 download failed (sam3_model.download_problem).
    "sam3.access": {
        "en": "This computer is not signed in to Hugging Face, or the account has no access to "
        "facebook/sam3 yet. Request access at https://huggingface.co/facebook/sam3, then sign "
        "in by running {login} in the app folder.",
        "ja": "この PC で Hugging Face にログインしていないか、そのアカウントに facebook/sam3 の"
        "利用許可がまだありません。https://huggingface.co/facebook/sam3 で申請し、許可されたら、"
        "アプリのフォルダで {login} を実行してログインしてください。",
    },
    "sam3.offline": {
        "en": "Could not reach Hugging Face to download SAM 3 (about 3.4 GB). Check the internet "
        "connection and run SAM 3 again.",
        "ja": "Hugging Face に接続できないため、SAM 3（約 3.4 GB）をダウンロードできません。"
        "インターネットの接続を確かめて、もう一度 SAM 3 を実行してください。",
    },
    "sam3.download_failed": {
        "en": "Could not download SAM 3 ({error}). It needs about 3.4 GB of free disk space. "
        "Run SAM 3 again to retry.",
        "ja": "SAM 3 をダウンロードできませんでした（{error}）。約 3.4 GB の空き容量が必要です。"
        "もう一度 SAM 3 を実行してください。",
    },
    "sam3.empty": {
        "en": "Enter a short description of the particles, such as brown objects.",
        "ja": "対象に brown objects などの短い英語の語句を入力してください。",
    },
    "sam3.no_masks": {
        "en": "SAM 3 found no particles. Try another phrase or lower the detection threshold.",
        "ja": "SAM 3 は粒を見つけられませんでした。語句を変えるか、検出のしきい値を下げてください。",
    },
    "sam3.done": {
        "en": "SAM 3 found {count} particles in {elapsed}.",
        "ja": "SAM 3 で {count} 個の粒が見つかりました（{elapsed}）。",
    },
    "sam3.downloading": {
        "en": "Downloading and loading SAM 3 (first run only, about 3.4 GB)... {elapsed}",
        "ja": "SAM 3 をダウンロードして読み込んでいます（初回のみ、約 3.4 GB）... {elapsed}",
    },
    "sam3.finishing": {"en": "Assigning labels... {elapsed}", "ja": "番号を付けています... {elapsed}"},
    "run": {"en": "Run {model}", "ja": "{model} を実行"},
    "cancel": {"en": "Cancel", "ja": "中止"},
    "progress.loading": {"en": "Loading {model}...", "ja": "{model} を読み込んでいます..."},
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
    "progress.failed": {"en": "{model} stopped with an error.", "ja": "{model} がエラーで止まりました。"},
    "param.reset": {"en": "Reset to Defaults", "ja": "初期値に戻す"},
    "param.reset.tip": {
        "en": "Go back to the values in the settings file (see 6. Settings).",
        "ja": "設定ファイルの値に戻します（「6. 設定」を参照）。",
    },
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
        "en": "Editing is paused while {model} runs. Its result will replace these labels; "
        "if you cancel, they stay as they are.",
        "ja": "{model} の実行中は編集できません。結果が出るとラベルは置き換わり、"
        "中止すると今のまま残ります。",
    },
    "filter.min_size": {"en": "Smallest size", "ja": "大きさの下限"},
    "filter.min_size.suffix": {"en": " % of the median", "ja": " %（中央値に対して）"},
    "filter.min_size.tip": {
        "en": "Particles whose area is below this percentage of the median area count as "
        "small. Lower it if real particles would be removed.",
        "ja": "面積の中央値に対して、この割合に満たない粒を小さいとみなします。"
        "本物の粒まで対象になるときは下げます。",
    },
    "filter.remove": {
        "en": "Remove {count} Under {area} px",
        "ja": "面積 {area} px 未満の {count} 個を除く",
    },
    "filter.none": {"en": "None Under {area} px", "ja": "面積 {area} px 未満の粒はありません"},
    "filter.remove.idle": {"en": "Remove Small Particles", "ja": "小さい粒を除く"},
    "filter.remove.tip": {
        "en": "Remove specks of dust and other small finds together. Undo brings them back.",
        "ja": "紙の上のゴミなど、小さいものをまとめて除きます。「元に戻す」で戻せます。",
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
        "en": "Particles: {count} ({model} found {automatic})",
        "ja": "粒の数: {count}（{model} の結果は {automatic}）",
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
    # --- 6. Settings -------------------------------------------------------
    "settings.file": {"en": "Settings file: {path}", "ja": "設定ファイル: {path}"},
    "settings.builtin": {
        "en": "Recommended values ({path} is created when you save)",
        "ja": "推奨値（保存すると {path} を作ります）",
    },
    "settings.save": {"en": "Save Current Values as Defaults", "ja": "今の値を初期値として保存"},
    "settings.save.tip": {
        "en": "Write the model choice and parameters, the smallest size, the brush size, the output folder and Show guide "
        "to the settings file. The panel starts with them from then on.",
        "ja": "モデルとパラメータ、大きさの下限、ブラシの太さ、出力先、「案内を表示」を設定ファイルに書きます。"
        "次からパネルはこの値で始まります。",
    },
    "settings.open": {"en": "Open Settings File", "ja": "設定ファイルを開く"},
    "settings.open.tip": {
        "en": "Open the file in a text editor (it is created with the recommended values "
        "if it does not exist yet). Press Reload after saving it.",
        "ja": "テキストエディタで開きます（まだなければ推奨値で作ります）。"
        "保存したら「読み込み直す」を押します。",
    },
    "settings.reload": {"en": "Reload", "ja": "読み込み直す"},
    "settings.reload.tip": {
        "en": "Read the settings file again and use its values in the panel.",
        "ja": "設定ファイルを読み直して、その値をパネルに入れます。",
    },
    "settings.reset": {"en": "Reset to Recommended Values", "ja": "推奨値に戻す"},
    "settings.reset.tip": {
        "en": "Write the recommended values to the settings file and use them. "
        "The previous file is kept with .bak added to its name.",
        "ja": "推奨値を設定ファイルに書き、パネルにも入れます。"
        "前のファイルは、名前の後ろに .bak を付けて残します。",
    },
    "settings.language": {"en": "Language", "ja": "言語"},
    "settings.language.tip": {
        "en": "Saved to the settings file. Takes effect when the panel is opened again.",
        "ja": "設定ファイルに保存します。パネルを開き直すと切り替わります。",
    },
    "settings.language.auto": {
        "en": "Automatic (the computer's language)",
        "ja": "自動（パソコンの言語）",
    },
    # --- Guide -------------------------------------------------------------
    "guide.title": {"en": "Next step", "ja": "次の操作"},
    "guide.drag": {"en": "Drag to move", "ja": "ドラッグで動かせます"},
    "guide.hide": {
        "en": "Hide the guide (Show guide at the top of the panel brings it back)",
        "ja": "案内を隠す（パネルの上の「案内を表示」でまた出せます）",
    },
    "guide.open_image": {
        "en": "Open an image with Open Image..., or drop the file on the window.\n"
        "To check or fix an exported analysis again, press Reopen Analysis...",
        "ja": "「画像を開く...」で画像を開くか、ファイルをウィンドウにドロップします。\n"
        "出力した解析を確かめ直すときは、「解析を開き直す...」を押します。",
    },
    "guide.draw_roi": {
        "en": "Drag on the image to draw a rectangle around the area to count. "
        "It goes on the {layer} layer.\n"
        "If dragging moves the image instead, select {layer} in the layer list and press R.",
        "ja": "画像の上をドラッグして、数える範囲を長方形で囲みます。長方形は {layer} レイヤーに入ります。\n"
        "ドラッグで画像が動いてしまうときは、レイヤーの一覧で {layer} を選んでから R キーを押します。",
    },
    "guide.crop": {
        "en": "If the rectangle is not right, draw another; the last one drawn is used.\n"
        "Then press Crop to ROI.",
        "ja": "範囲がずれていたら、長方形を描き直します。最後に描いたものを使います。\n"
        "よければ「ROI で切り抜く」を押します。",
    },
    "guide.run": {
        "en": "Press Run SAM2 to find the particles. It can take a minute or more; "
        "the bar shows how far it has got.\n"
        "If it misses small particles or picks up other things, change the SAM2 parameters "
        "(hover over a name for its explanation).",
        "ja": "「SAM2 を実行」を押して粒を探します。1 分以上かかることもあり、進み具合はバーに出ます。\n"
        "小さい粒を見落としたり、粒でないものを拾ったりするときは、「SAM2 のパラメータ」を変えます"
        "（名前にマウスを置くと説明が出ます）。",
    },
    "guide.run_sam3": {
        "en": "Describe the particles in English, then press Run SAM 3. Try brown objects "
        "for the examples. Check the masks even when the count looks right.",
        "ja": "対象を英語で入力して「SAM 3 を実行」を押します。作例では brown objects を試せます。"
        "個数が合っていても、マスクを画像と見比べてください。",
    },
    "guide.running": {
        "en": "{model} is finding the particles. Cancel stops it and keeps what was there.",
        "ja": "{model} が粒を探しています。「中止」を押すと止まり、前の状態のまま残ります。",
    },
    "guide.fix": {
        "en": "Compare the colored particles with the image and fix the mistakes in "
        "4. Fix by hand. The button at its top removes specks of dust together. Fill with label 0 removes a particle; New Particle, then Paint, "
        "adds one.\n"
        "When it looks right, press Export. Tick Reviewed first to use it for the ML dataset.",
        "ja": "色の付いた粒を画像と見比べて、違う所を「4. 手で直す」で直します。"
        "紙の上のゴミは、いちばん上のボタンでまとめて除けます。"
        "番号 0 で「塗りつぶし」を使うと粒が消え、「新しい粒」を押してから「塗る」と粒を足せます。\n"
        "よければ「出力する」を押します。機械学習用データセットに使うときは、"
        "先に「確認済み」にチェックします。",
    },
    "guide.exported": {
        "en": "Exported. Press Close Image to go on to the next image; the parameters "
        "and the output folder stay as they are.\n"
        "After several images, Build ML Dataset gathers the reviewed ones.",
        "ja": "出力しました。「画像を閉じる」を押して次の画像に進みます。"
        "パラメータと出力先はそのまま使えます。\n"
        "何枚か終えたら、「機械学習用データセットを作る」で確認済みの画像をまとめられます。",
    },
    "guide.settings": {
        "en": "Save the current model and parameters, smallest size, brush size and output folder as the defaults, "
        "or open the settings file to change them by hand. Reset to Recommended Values "
        "goes back to the built-in values.",
        "ja": "今のモデルとパラメータ、大きさの下限、ブラシの太さ、出力先を初期値として保存したり、"
        "設定ファイルを開いて書き換えたりします。「推奨値に戻す」を押すと、組み込みの値に戻ります。",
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
    "msg.busy": {"en": "{model} is already running.", "ja": "{model} はすでに実行中です。"},
    "msg.segment_failed": {
        "en": "{model} failed: {error}",
        "ja": "{model} でエラーが起きました: {error}",
    },
    "msg.result_outdated": {
        "en": "The image was closed or cropped again during processing. The result was discarded.",
        "ja": "実行中に画像を閉じたか切り抜き直したので、結果は使いませんでした。",
    },
    "msg.no_masks": {"en": "SAM2 found no particles.", "ja": "SAM2 は粒を見つけられませんでした。"},
    "msg.small_removed": {
        "en": "Removed {count} under {area} px. Undo brings them back.",
        "ja": "面積 {area} px 未満の {count} 個を除きました。「元に戻す」で戻せます。",
    },
    "msg.segment_first": {
        "en": "Run a model in 3. Find particles first.",
        "ja": "先に「3. 粒を見つける」でモデルを実行してください。",
    },
    "msg.exported": {
        "en": "Exported to {folder} ({model} {automatic}, final {final}).",
        "ja": "{folder} に出力しました（{model} {automatic} 個、最終 {final} 個）。",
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
    "msg.settings_warning": {"en": "Settings file: {message}", "ja": "設定ファイル: {message}"},
    "msg.settings_saved": {
        "en": "Saved the defaults to {path}.{note}",
        "ja": "初期値を {path} に保存しました。{note}",
    },
    "msg.settings_previous": {
        "en": " The previous file is kept as {name}.",
        "ja": "前のファイルは {name} として残しました。",
    },
    "msg.settings_reloaded": {"en": "Reloaded the settings.", "ja": "設定を読み込み直しました。"},
    "msg.settings_restored": {
        "en": "Restored the recommended values.{note}",
        "ja": "推奨値に戻しました。{note}",
    },
    "msg.settings_save_failed": {
        "en": "Could not save the settings: {error}",
        "ja": "設定を保存できませんでした: {error}",
    },
    "msg.language_saved": {
        "en": "Saved the language. It takes effect when the panel is opened again.",
        "ja": "言語を保存しました。パネルを開き直すと切り替わります。",
    },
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
        "en": "Cropping again removes the result and the fixes made to it. Continue?",
        "ja": "切り抜き直すと、解析結果と手で直した内容が消えます。続けますか？",
    },
    "confirm.rerun.title": {"en": "Run {model} again", "ja": "{model} をもう一度実行"},
    "confirm.rerun": {
        "en": "Running {model} again replaces the labels, including the fixes made by hand. "
        "Continue?",
        "ja": "{model} をもう一度実行すると、手で直した内容も含めてラベルが置き換わります。続けますか？",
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


def choose_language(preference: str = LANGUAGE_AUTO) -> str:
    """The panel's language for the settings file's ``display.language``.

    ``auto`` (or anything else that is not a language) follows the computer.
    The environment variable ``SAM_PARTICLE_COUNTER_LANGUAGE`` (``en`` or
    ``ja``) overrides both.
    """
    forced = os.environ.get(LANGUAGE_ENV, "").strip().lower()
    if forced in LANGUAGES:
        return forced
    if preference in LANGUAGES:
        return preference
    return system_language()


def system_language() -> str:
    """The language of this computer, as one of :data:`LANGUAGES`.

    The environment variable ``SAM_PARTICLE_COUNTER_LANGUAGE`` (``en`` or
    ``ja``) overrides it.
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
