[![DOI](https://zenodo.org/badge/1215439992.svg)](https://doi.org/10.5281/zenodo.19678862)

# SAM Particle Counter

[日本語版READMEはこちら / Japanese README](README_ja.md)

<p align="center">
  <img src="examples/outputs/example_01_20260421T094932Z/cropped_image.png" width="48%" />
  <img src="examples/outputs/example_01_20260421T094932Z/final_overlay.png" width="48%" />
</p>

<p align="center">
  Left: original / Right: final overlay
</p>

SAM Particle Counter is a desktop application for counting particles from image data using [SAM2](https://ai.meta.com/research/sam2/) or [SAM 3](https://huggingface.co/facebook/sam3) for segmentation and [napari](https://napari.org/stable/)-based visualization.

[Online manual is available here](https://maple60.github.io/sam-particle-counter/) (also [in Japanese](https://maple60.github.io/sam-particle-counter/ja/))

## Prerequisites

- **OS**: Windows, macOS or Linux.
- **GPU (optional)**: SAM2 is much faster on an NVIDIA GPU (Windows, Linux) or an Apple silicon Mac. Without one it runs on the CPU, which works but is slow. For an NVIDIA GPU, keep the [driver](https://www.nvidia.com/Download/index.aspx) up to date; you do not need to install CUDA.
- **Disk space**: about 7 GB on Windows and Linux (PyTorch with CUDA support is large), less on macOS.
- **git (recommended)**: used to download the app and to check for updates.

You do not need to install Python or [uv](https://docs.astral.sh/uv/) yourself. The launcher installs uv (after asking), and uv installs Python 3.12 and the packages.

## Get Started

### Download the app

```bash
git clone https://github.com/maple60/sam-particle-counter.git
cd sam-particle-counter
```

You can also use `Code > Download ZIP` on GitHub. A ZIP copy works the same, but it cannot check for updates.

### Start the app

| OS | How to start |
|---|---|
| Windows | Double-click `setup\run_windows.bat` |
| macOS | Double-click `setup/run_macos.command` |
| Linux | Run `./setup/run.sh` in a terminal |

The launcher then:

1. installs uv if it is missing (it asks first);
2. in a git clone, checks GitHub for a newer version and asks whether to update;
3. installs Python, PyTorch, SAM2 and the other packages at the versions fixed in `uv.lock`, and starts the app.

The first start downloads several GB (about 3.5 GB on Windows), mostly PyTorch and the 898 MB SAM2 checkpoint from [Hugging Face](https://huggingface.co/facebook/sam2.1-hiera-large), and can take several minutes. Later starts skip the downloads.

When the app starts, the terminal window says where SAM2 runs:

```text
SAM2 runs on the GPU: NVIDIA GeForce RTX 4060 Ti (CUDA 12.8).
```

If you have an NVIDIA GPU but SAM2 runs on the CPU, the message also says why, for example that the driver is too old.

napari opens with the SAM Particle Counter panel on the right. In a napari window you already have open, use `Plugins > SAM Particle Counter` instead.

### Check the setup

To see the versions, the GPU and the checkpoint without starting the app, run the launcher with `--check`:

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

### Coming from version 0.1.0

`setup_sam2.bat` and `setup_sam2.sh` are gone; SAM2 is now installed like any other package. On its first start, the launcher brings your existing `.venv` to the fixed versions, which downloads PyTorch again.

The `sam2_repo` folder is no longer needed. The app still uses the checkpoint in `sam2_repo/checkpoints/` while it is there; after you delete the folder, the checkpoint is downloaded once from Hugging Face.

The results are now written to one folder per image, with `metadata.yaml` instead of `run_metadata.json`. Folders exported by 0.1.0 stay as they are, but they cannot be reopened, because they do not record the original image.

## Quick Start Workflow

Every step is in the SAM Particle Counter panel on the right, in numbered sections. The bold names below are the buttons in the panel.

1. **Open an image**  
   Click **`Open Image...`** (or drag and drop an image onto the window). An ROI layer (`<image_name>_ROI`) is created, ready for drawing.
2. **Draw a rectangle and crop**  
   Draw one rectangle around the area to count (if there are several, the last one is used), then click **`Crop to ROI`**.
3. **Run SAM2**  
   Click **`Run SAM2`**. Masks larger than 30% of the crop (usually the paper background) are left out. A progress bar shows how far SAM2 has got and about how long is left; **`Cancel`** stops it. The parameters are under *SAM2 parameters*.
4. **Fix by hand**  
   The button at the top removes dust and other small finds together. Then use the tools in the panel (Paint, Fill, Erase, Pick and more) to correct the `<image_name>_cropped_sam2_auto_labels` layer. **`New Particle`** picks an unused label number, and the particle count follows your edits.
5. **Export**  
   Click **`Export`**. The results go to `outputs/<image name>/`, and `outputs/particle_counts.csv` lists the counts of all images.
6. **Reopen later if needed**  
   Click **`Reopen Analysis...`** and choose an export folder to continue editing it; exporting again updates the same folder.

Exports marked **Reviewed** can also be gathered into a dataset for training detection or segmentation models (COCO format plus label images) with **`Build ML Dataset`**; see the [manual](https://maple60.github.io/sam-particle-counter/dataset.html).

A **Next step** box over the image says what to do at each step, and the button to press next is outlined in blue.

The values the panel starts with (the model and its parameters, the smallest size, the brush size, the output folder, the guide and the language) are kept in a settings file, `sam_particle_counter.yaml`. Save the current values with **`Save Current Values as Defaults`** in *6. Settings*, or edit the file; see the [manual](https://maple60.github.io/sam-particle-counter/settings.html). The repository has only `sam_particle_counter.example.yaml`, which is copied to your own file on the first start.

The panel is in Japanese on a computer set to Japanese and in English otherwise. To choose, pick the language in *6. Settings* (the environment variable `SAM_PARTICLE_COUNTER_LANGUAGE`, set to `en` or `ja`, takes precedence).

## First use of SAM 3

**The app downloads and stores the model files automatically.**
The default SAM2 needs no access request. Each SAM 3 user should follow these steps.

1. Sign in to your own [Hugging Face account](https://huggingface.co/login). Review the terms and information sharing notice on [facebook/sam3](https://huggingface.co/facebook/sam3) and request access. Continue once that account has access.
2. In the app folder containing `pyproject.toml`, run the three commands for your OS in order.
   The first sets up Python and the packages. On a new computer, `not downloaded or incomplete (optional)` for SAM 3 is expected.

   **Windows (PowerShell)**

   ```powershell
   .\setup\run_windows.bat --check
   .\.venv\Scripts\hf.exe auth login
   .\.venv\Scripts\hf.exe auth whoami
   ```

   **macOS and Linux (Terminal)**

   ```bash
   ./setup/run.sh --check
   ./.venv/bin/hf auth login
   ./.venv/bin/hf auth whoami
   ```

   On the second command, choose **Log in with your browser**, open the URL shown, enter the code and approve the login.
   Check that the third command shows the username that has access to the model.
3. Start the app as usual and open `examples/data/example_01.jpg`. Draw a rectangle around the particles, crop and choose **SAM 3 (text prompt)** under **Model** in section 3.
   Leave **Target (English)** at `brown objects` and click **Run SAM 3**.
   The first run downloads about 3.4 GB of weights and the supporting files. Look for colored labels and a particle count.

Subsequent runs reuse the cached files for the same revision. Images and prompts stay on your computer.
See the [setup instructions](https://maple60.github.io/sam-particle-counter/getting-started.html#sam3-setup) for cache locations and login problems.
Check the masks individually because the phrase and the crop can both affect the count.

SAM 3 exports go to `outputs/<image name>_sam3/` and have their own row in `particle_counts.csv`, separate from SAM2.
To reuse the model and phrase next time, click **Save Current Values as Defaults** in **6. Settings**.

## Development

The code is in `src/sam_particle_counter/`. The image and mask processing (`masks.py`, `export.py`, `roi.py`), running inference with progress and cancel (`segmentation.py`), the analysis record and reopening (`provenance.py`, `resume.py`), the ML dataset (`dataset.py`), model loading (`sam2_model.py`, `sam3_model.py`), the GPU check (`environment.py`), the settings file (`settings.py`) and the panel's English and Japanese texts (`i18n.py`) do not import napari. The napari side is `controller.py` (the layers and what each button does), `_widget.py` (the panel and the inference thread) and `widgets/` (the Qt controls; `fix.py`, the fix tools tied to the labels layer; `guide.py` and `navigation.py`, the guide box and how it picks the next step; `settings.py`, section 6).

Without the launcher, `uv run sam-particle-counter` starts the app. Run the tests with:

```powershell
uv run pytest
```

The tests need neither a GPU nor the SAM2 checkpoint. GitHub Actions runs them on Windows and macOS for every pull request.

The manual is a [Quarto](https://quarto.org/) site in `docs/`: English pages at the top and Japanese ones in `docs/ja/`, with the same file names, and the screenshots in `docs/images/`, which `uv run python docs/_scripts/make_screenshots.py en` (or `ja`) retakes with a real SAM2 run on the example image. Preview it with `quarto preview docs`. GitHub Actions renders it for every pull request that changes it, and publishes it on GitHub Pages when `main` changes; the rendered HTML is not committed.

To move to a newer PyTorch, raise `torch` and `torchvision` together in `pyproject.toml` and run `uv lock`. On Windows and Linux they come from PyTorch's CUDA 12.8 index (`[tool.uv.sources]`).

## How to cite

If you use SAM Particle Counter in your research, please cite the version you used. The DOI [10.5281/zenodo.19678862](https://doi.org/10.5281/zenodo.19678862) leads to the latest version on Zenodo, where each version has its own DOI. The version that made an export is recorded in its `metadata.yaml` and in `particle_counts.csv`.

For example, for version 0.1.0:

Kaede Konrai. (2026). maple60/sam-particle-counter: v0.1.0 (v0.1.0). Zenodo. https://doi.org/10.5281/zenodo.19678863

You can also find citation metadata in [`CITATION.cff`](CITATION.cff).

## Acknowledgements

This project depends heavily on many open-source software projects.
In particular, I would like to thank the developers and contributors of [napari](https://napari.org/stable/), [Segment Anything Model 2 (SAM 2)](https://github.com/facebookresearch/sam2), [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [grasbey](https://glasbey.readthedocs.io/en/latest/creating_palettes.html), and [pandas](https://pandas.pydata.org/).

This software was also inspired in part by existing plant image analysis workflows and tools, including *Samplify* ([Bente et al., 2026](https://doi.org/10.1111/nph.70979)).

## AI Assistant

AI tools, including GitHub Copilot and OpenAI tools (ChatGPT/Codex), were used to assist in drafting code and revising documentation.

All methodological decisions and validations were conducted by the author. 
The author assumes full responsibility for the scientific correctness and reproducibility of this software.

## License

This project is licensed under the [BSD 3-Clause License](https://opensource.org/license/BSD-3-clause). 
See [LICENSE](LICENSE) for details.
