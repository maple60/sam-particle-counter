# SAM Particle Counter

[英語版READMEはこちら / English README](README.md)

<p align="center">
  <img src="examples/outputs/example_01_20260421T094932Z/cropped_image.png" width="48%" />
  <img src="examples/outputs/example_01_20260421T094932Z/final_overlay.png" width="48%" />
</p>

<p align="center">
  Left: original / Right: final overlay
</p>

SAM Particle Counter は、[SAM2](https://ai.meta.com/research/sam2/) を用いたセグメンテーションと [napari](https://napari.org/stable/) ベースの可視化により、画像データから粒をカウントするデスクトップアプリケーションです。

[オンラインマニュアルはこちらからご覧ください。](https://maple60.github.io/sam-particle-counter/)

## 前提条件

- **OS**: Windows、macOS、Linux で動きます。
- **GPU（なくても可）**: NVIDIA の GPU（Windows、Linux）か Apple シリコンの Mac があると、SAM2 がずっと速く動きます。GPU がなければ CPU で動きますが、時間がかかります。NVIDIA の GPU を使う場合は[ドライバ](https://www.nvidia.com/Download/index.aspx)を新しくしておいてください。CUDA を別に入れる必要はありません。
- **ディスクの空き**: Windows と Linux では約 7 GB 使います（CUDA 対応の PyTorch が大きいため）。macOS ではもっと少なく済みます。
- **git（推奨）**: アプリのダウンロードと、更新の確認に使います。

Python と [uv](https://docs.astral.sh/uv/) を自分で入れておく必要はありません。uv は起動用スクリプトが確認したうえで入れ、Python 3.12 とパッケージは uv が入れます。

## はじめに

### アプリをダウンロード

```bash
git clone https://github.com/maple60/sam-particle-counter.git
```

GitHub の `Code > Download ZIP` からダウンロードしても動きます。ただし ZIP で取ってきた場合は、更新の確認ができません。

### アプリを起動

| OS | 起動のしかた |
|---|---|
| Windows | `setup\run_windows.bat` をダブルクリック |
| macOS | `setup/run_macos.command` をダブルクリック |
| Linux | ターミナルで `./setup/run.sh` を実行 |

起動用スクリプトは、次の順に進みます。

1. uv がなければ、確認してからインストールする。
2. git でクローンしたフォルダなら、GitHub に新しい版があるかを調べ、更新するかを聞く。
3. Python、PyTorch、SAM2 などを `uv.lock` に書かれた版で入れて、アプリを起動する。

初回の起動では数 GB（Windows で約 3.5 GB）をダウンロードするので、数分かかります。大半は PyTorch と、[Hugging Face](https://huggingface.co/facebook/sam2.1-hiera-large) から取ってくる SAM2 のチェックポイント（898 MB）です。2 回目からはダウンロードしません。

起動すると、SAM2 をどこで動かすかがターミナルの画面に出ます。

```text
SAM2 runs on the GPU: NVIDIA GeForce RTX 4060 Ti (CUDA 12.8).
```

NVIDIA の GPU があるのに CPU で動く場合は、ドライバが古いなど、その理由も続けて出ます。

右側に SAM Particle Counter のパネルを付けた napari が開きます。すでに開いている napari では、`Plugins > SAM Particle Counter` からパネルを開けます。

### セットアップの確認

アプリを起動せずに、各ソフトの版、GPU、チェックポイントの場所を確かめるには、起動用スクリプトに `--check` を付けて実行します。

```powershell
setup\run_windows.bat --check
```

```bash
./setup/run.sh --check
```

```text
SAM Particle Counter 0.1.0
PyTorch: 2.10.0+cu128 (CUDA build: 12.8)
NVIDIA GPU: NVIDIA GeForce RTX 4060 Ti, driver 610.88
SAM2 runs on the GPU: NVIDIA GeForce RTX 4060 Ti (CUDA 12.8).
SAM2 checkpoint (facebook/sam2.1-hiera-large): C:\Users\...\sam2.1_hiera_large.pt
```

### 以前のセットアップから移る場合

`setup_sam2.bat` と `setup_sam2.sh` はなくなり、SAM2 はほかのパッケージと同じように入るようになりました。起動用スクリプトを初めて使うときに、いまある `.venv` を決まった版にそろえるので、PyTorch をもう一度ダウンロードします。

`sam2_repo` フォルダはもう使いません。フォルダが残っているあいだは `sam2_repo/checkpoints/` のチェックポイントをそのまま使い、消したあとは Hugging Face から一度だけダウンロードします。

## クイックスタート手順

[napari](https://napari.org/stable/) 上で粒子カウントを行うための標準的な操作フローです。記載はパネルのボタン名に合わせてあるため、README の手順をそのまま UI に対応付けできます。

1. **画像を読み込む**  
   [napari](https://napari.org/stable/) で画像を開きます（ドラッグ＆ドロップ、または `File > Open...`）。最初の画像が追加されると、対応する ROI レイヤー（`<image_name>_ROI`）が自動で作成されます。
2. **ROI レイヤーを作成/選択し、矩形を描画**  
   `*_ROI` レイヤーを選択し、Shapes ツールで矩形 ROI を 1 つ描画します（複数ある場合は、最後に描画した ROI が使用されます）。
3. **Crop を実行**  
   右側ドックの **`Crop to ROI`** を実行して、`<image_name>_cropped` レイヤーを作成します。
4. **SAM2 自動セグメンテーションを実行**  
   `<image_name>_cropped` 画像レイヤーを選択し、右側ドックの **`Run SAM2 auto segmentation`** を実行します。必要に応じて `Output mode` などのパラメータを調整してください。
5. **粒子数を確認してエクスポート**  
   セグメンテーション結果を確認後、右側ドックの **`Export segmentation artifacts`** を実行します。完了メッセージ内の `sam2=...` および `final=...` が粒子数を示します。結果は `outputs/<画像の名前>/` に入り、全画像の粒子数は `outputs/particle_counts.csv` にまとまります。
6. **必要ならあとで開き直す**  
   出力したフォルダを選んで **`Reopen exported analysis`** を実行すると、続きから編集できます。もう一度出力すると、同じフォルダが更新されます。

**reviewed** の印を付けて出力した結果は、**`Build ML dataset`** で物体検出やセグメンテーションのモデルを学習させるためのデータセット（COCO 形式とラベル画像）にまとめられます。詳しくは[マニュアル](https://maple60.github.io/sam-particle-counter/manual/index_ja.html#機械学習用のデータセットを作る)を見てください。

## 開発

コードは `src/sam_particle_counter/` にあります。画像とマスクの処理（`masks.py`、`export.py`、`roi.py`）、解析の記録と開き直し（`provenance.py`、`resume.py`）、機械学習用のデータセット（`dataset.py`）、SAM2 の読み込み（`sam2_model.py`）、GPU の確認（`environment.py`）は napari を読み込みません。napari の画面部分は `controller.py` と `_widget.py` です。

起動用スクリプトを使わずに起動するときは `uv run sam-particle-counter` を実行します。テストは次のコマンドで実行します。

```powershell
uv run pytest
```

テストに GPU や SAM2 のチェックポイントは要りません。GitHub Actions が、プルリクエストのたびに Windows と macOS でテストを実行します。

PyTorch の版を上げるときは、`pyproject.toml` の `torch` と `torchvision` を一緒に上げて `uv lock` を実行します。Windows と Linux では、この 2 つを PyTorch の CUDA 12.8 用のインデックスから取ってきます（`[tool.uv.sources]`）。

## 謝辞

本プロジェクトは多くのオープンソースソフトウェアに大きく支えられています。
特に、[napari](https://napari.org/stable/)、[Segment Anything Model 2 (SAM 2)](https://github.com/facebookresearch/sam2)、[OpenCV](https://opencv.org/)、[NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/) の開発者および貢献者の皆様に感謝いたします。

## ライセンス

本プロジェクトは [BSD 3-Clause License](https://opensource.org/license/BSD-3-clause) の下でライセンスされています。
詳細は [LICENSE](LICENSE) を参照してください。
