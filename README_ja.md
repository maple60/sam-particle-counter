# SAM Particle Counter

[英語版READMEはこちら / English README](README.md)

<p align="center">
  <img src="examples/outputs/example_01_20260421T094932Z/cropped_image.png" width="48%" />
  <img src="examples/outputs/example_01_20260421T094932Z/final_overlay.png" width="48%" />
</p>

<p align="center">
  Left: original / Right: final overlay
</p>

SAM Particle Counter は、[SAM2](https://ai.meta.com/research/sam2/) または [SAM 3](https://huggingface.co/facebook/sam3) を用いたセグメンテーションと [napari](https://napari.org/stable/) ベースの可視化により、画像データから粒をカウントするデスクトップアプリケーションです。

[オンラインマニュアルはこちらからご覧ください。](https://maple60.github.io/sam-particle-counter/ja/)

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
cd sam-particle-counter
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
.\setup\run_windows.bat --check
```

```bash
./setup/run.sh --check
```

```text
SAM Particle Counter 0.2.0
PyTorch: 2.10.0+cu128 (CUDA build: 12.8)
NVIDIA GPU: NVIDIA GeForce RTX 4060 Ti, driver 610.88
SAM2 runs on the GPU: NVIDIA GeForce RTX 4060 Ti (CUDA 12.8).
SAM2 checkpoint (facebook/sam2.1-hiera-large): C:\Users\...\sam2.1_hiera_large.pt
SAM 3 checkpoint (facebook/sam3): not downloaded or incomplete (optional)
```

### 0.1.0 から移る場合

`setup_sam2.bat` と `setup_sam2.sh` はなくなり、SAM2 はほかのパッケージと同じように入るようになりました。起動用スクリプトを初めて使うときに、いまある `.venv` を決まった版にそろえるので、PyTorch をもう一度ダウンロードします。

`sam2_repo` フォルダはもう使いません。フォルダが残っているあいだは `sam2_repo/checkpoints/` のチェックポイントをそのまま使い、消したあとは Hugging Face から一度だけダウンロードします。

結果は、画像ごとに 1 つのフォルダに出力するようになり、`run_metadata.json` の代わりに `metadata.yaml` を書きます。0.1.0 で出力したフォルダはそのまま残りますが、元の画像を記録していないため、開き直すことはできません。

## クイックスタート手順

作業はすべて、右側の SAM Particle Counter のパネルで、番号の付いたセクションの順に進めます。太字はパネルのボタンの名前です（日本語のパネルでの名前）。

1. **画像を開く**  
   **`画像を開く...`** を押します（画像をウィンドウにドラッグ＆ドロップしても開けます）。ROI レイヤー（`<image_name>_ROI`）ができ、そのまま長方形を描けます。
2. **長方形を描いて切り抜く**  
   数える範囲を囲む長方形を 1 つ描き（複数あるときは最後に描いたものを使います）、**`ROI で切り抜く`** を押します。
3. **SAM2 を実行する**  
   **`SAM2 を実行`** を押します。範囲の 30% より大きいマスク（たいていは背景の紙）は除かれます。進み具合と残り時間の目安がバーの下に出て、**`中止`** で止められます。パラメータは「SAM2 のパラメータ」にあります。
4. **手で直す**  
   紙の上のゴミなど小さいものは、いちばん上のボタンでまとめて除けます。残りはパネルの道具（塗る・塗りつぶし・消す・スポイトなど）で `<image_name>_cropped_sam2_auto_labels` レイヤーを直します。**`新しい粒`** を押すと、まだ使っていないラベル番号になります。直すたびに、粒の数が更新されます。
5. **出力する**  
   **`出力する`** を押します。結果は `outputs/<画像の名前>/` に入り、全画像の粒子数は `outputs/particle_counts.csv` にまとまります。
6. **必要ならあとで開き直す**  
   **`解析を開き直す...`** を押して出力したフォルダを選ぶと、続きから編集できます。もう一度出力すると、同じフォルダが更新されます。

**確認済み** の印を付けて出力した結果は、**`機械学習用データセットを作る`** で物体検出やセグメンテーションのモデルを学習させるためのデータセット（COCO 形式とラベル画像）にまとめられます。詳しくは[マニュアル](https://maple60.github.io/sam-particle-counter/ja/dataset.html)を見てください。

画像の上の「次の操作」の枠に、その時々で何をするかが出ます。次に押すボタンは、青い線で囲まれます。

パネルを開いたときの値（モデルとパラメータ、大きさの下限、ブラシの太さ、出力先、案内、言語）は、設定ファイル `sam_particle_counter.yaml` に入っています。「6. 設定」の **`今の値を初期値として保存`** で今の値を保存するか、ファイルを書き換えます。詳しくは[マニュアル](https://maple60.github.io/sam-particle-counter/ja/settings.html)を見てください。リポジトリにあるのは `sam_particle_counter.example.yaml` だけで、初めて起動したときに、これを写して自分用のファイルを作ります。

パネルは、パソコンの言語が日本語なら日本語で、それ以外なら英語で表示されます。言語は「6. 設定」で選べます（環境変数 `SAM_PARTICLE_COUNTER_LANGUAGE` を `ja` か `en` にしたときは、そちらが優先されます）。

## SAM 3 を初めて使うとき

**チェックポイントを手で配置する必要はありません。**
既定の SAM2 は申請なしで使えます。SAM 3 は利用者ごとに次の準備をします。

1. [Hugging Face](https://huggingface.co/login) に自分のアカウントでログインし、[facebook/sam3](https://huggingface.co/facebook/sam3) の利用条件と情報共有の内容を確認して申請します。
   そのアカウントにアクセスが許可されてから次に進みます。
2. アプリのフォルダ（`pyproject.toml` がある場所）で、使っている OS のコマンドを上から順に実行します。
   1 行目は Python 環境を準備します。初回に SAM 3 が `not downloaded or incomplete (optional)` と出ても正常です。

   **Windows（PowerShell）**

   ```powershell
   .\setup\run_windows.bat --check
   .\.venv\Scripts\hf.exe auth login
   .\.venv\Scripts\hf.exe auth whoami
   ```

   **macOS・Linux（ターミナル）**

   ```bash
   ./setup/run.sh --check
   ./.venv/bin/hf auth login
   ./.venv/bin/hf auth whoami
   ```

   2 行目で **Log in with your browser** を選び、表示された URL を開いてコードを入力し、ログインを許可します。
   3 行目で、申請が承認されたユーザー名が出ることを確認します。
3. 通常どおりアプリを起動し、`examples/data/example_01.jpg` を開きます。
   数える範囲を囲んで切り抜いたら **3. 粒を見つける** の **モデル** を **SAM 3（語句で指定）** に切り替えます。
   **対象（英語）** は `brown objects` のまま **SAM 3 を実行** を押します。
   初回に約 3.4 GB の重みと必要な設定ファイルを自動取得します。
   粒が色分けされて個数が出たら準備完了です。

同じ版のファイルがそろっていれば、次回からはそのまま使えます。画像と語句はこのパソコンで処理します。
保存場所や認証エラーについては[導入手順](https://maple60.github.io/sam-particle-counter/ja/getting-started.html#sam3-setup)を参照してください。
語句や切り抜き範囲で結果が変わるため、粒ごとにマスクを確認してください。

SAM 3 の出力先は `outputs/<画像の名前>_sam3/` です。SAM2 の結果と別に保存し、`particle_counts.csv` にも別の行で記録します。
次回も同じモデルと語句を使うには **6. 設定** で **今の値を初期値として保存** を押します。

## 開発

コードは `src/sam_particle_counter/` にあります。画像とマスクの処理（`masks.py`、`export.py`、`roi.py`）、進み具合の表示と中止ができるモデルの実行（`segmentation.py`）、解析の記録と開き直し（`provenance.py`、`resume.py`）、機械学習用のデータセット（`dataset.py`）、モデルの読み込み（`sam2_model.py`、`sam3_model.py`）、GPU の確認（`environment.py`）、設定ファイル（`settings.py`）、パネルの英語と日本語の文言（`i18n.py`）は napari を読み込みません。napari 側は、`controller.py`（レイヤーと各ボタンの処理）、`_widget.py`（パネルと推論用のスレッド）、`widgets/`（Qt の部品）です。`widgets/` のうち、`fix.py` はラベルのレイヤーとつながった手で直す道具、`guide.py` と `navigation.py` は案内の枠と次の操作の選び方、`settings.py` はセクション 6 です。

起動用スクリプトを使わずに起動するときは `uv run sam-particle-counter` を実行します。テストは次のコマンドで実行します。

```powershell
uv run pytest
```

テストに GPU や SAM2 のチェックポイントは要りません。GitHub Actions が、プルリクエストのたびに Windows と macOS でテストを実行します。

マニュアルは `docs/` にある [Quarto](https://quarto.org/) のサイトです。英語のページは `docs/` の直下に、日本語のページは同じファイル名で `docs/ja/` に、画面の画像は `docs/images/` にあります。`uv run python docs/_scripts/make_screenshots.py ja`（英語は `en`）を実行すると、例の画像で SAM2 を実際に動かして、画面の画像を撮り直します。`quarto preview docs` で手元に表示できます。マニュアルを変えたプルリクエストでは GitHub Actions がサイトを作れるかを確かめ、`main` が変わると GitHub Pages に公開します。作ったサイトの HTML はコミットしません。

PyTorch の版を上げるときは、`pyproject.toml` の `torch` と `torchvision` を一緒に上げて `uv lock` を実行します。Windows と Linux では、この 2 つを PyTorch の CUDA 12.8 用のインデックスから取ってきます（`[tool.uv.sources]`）。

## 引用

研究に SAM Particle Counter を使った場合は、使った版を引用してください。DOI [10.5281/zenodo.19678862](https://doi.org/10.5281/zenodo.19678862) は Zenodo の最新版のページにつながり、そこに版ごとの DOI が載っています。出力に使った版は、その `metadata.yaml` と `particle_counts.csv` に記録されています。

たとえば 0.1.0 なら、次のように引用します。

Kaede Konrai. (2026). maple60/sam-particle-counter: v0.1.0 (v0.1.0). Zenodo. https://doi.org/10.5281/zenodo.19678863

引用の情報は [`CITATION.cff`](CITATION.cff) にもあります。

## 謝辞

本プロジェクトは多くのオープンソースソフトウェアに大きく支えられています。
特に、[napari](https://napari.org/stable/)、[Segment Anything Model 2 (SAM 2)](https://github.com/facebookresearch/sam2)、[OpenCV](https://opencv.org/)、[NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/) の開発者および貢献者の皆様に感謝いたします。

## ライセンス

本プロジェクトは [BSD 3-Clause License](https://opensource.org/license/BSD-3-clause) の下でライセンスされています。
詳細は [LICENSE](LICENSE) を参照してください。
