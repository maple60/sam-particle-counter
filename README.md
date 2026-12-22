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

SAM Particle Counter is a desktop application for counting particles from image data using [SAM2](https://ai.meta.com/research/sam2/)-assisted segmentation and [napari](https://napari.org/stable/)-based visualization.

[Online manual is available here](https://maple60.github.io/sam-particle-counter/)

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

### Coming from the old setup scripts

`setup_sam2.bat` and `setup_sam2.sh` are gone; SAM2 is now installed like any other package. On its first start, the launcher brings your existing `.venv` to the fixed versions, which downloads PyTorch again.

The `sam2_repo` folder is no longer needed. The app still uses the checkpoint in `sam2_repo/checkpoints/` while it is there; after you delete the folder, the checkpoint is downloaded once from Hugging Face.

## Quick Start Workflow

This is the typical operation flow for particle counting in [napari](https://napari.org/stable/). The wording matches the button names in the panel so users can map README steps directly to the UI.

1. **Load an image**  
   Open an image in [napari](https://napari.org/stable/) (drag and drop, or `File > Open...`). When the first image is added, the corresponding ROI layer (`<image_name>_ROI`) is created automatically.
2. **Create/select the ROI layer and draw a rectangle**  
   Select the `*_ROI` layer, then draw one rectangular ROI with the Shapes tool (if multiple ROIs exist, the most recently drawn ROI is used).
3. **Run crop**  
   Execute **`Crop to ROI`** in the right dock to create the `<image_name>_cropped` layer.
4. **Run SAM2 auto segmentation**  
   Select the `<image_name>_cropped` image layer, then execute **`Run SAM2 auto segmentation`** in the right dock. Adjust parameters such as `Output mode` as needed.
5. **Check particle counts and export**  
   After reviewing segmentation results, execute **`Export segmentation artifacts`** in the right dock. In the completion message, `sam2=...` and `final=...` indicate particle counts. The results go to `outputs/<image name>/`, and `outputs/particle_counts.csv` lists the counts of all images.
6. **Reopen later if needed**  
   Choose an export folder and execute **`Reopen exported analysis`** to continue editing it; exporting again updates the same folder.

Exports marked **reviewed** can also be gathered into a dataset for training detection or segmentation models (COCO format plus label images) with **`Build ML dataset`**; see the [manual](https://maple60.github.io/sam-particle-counter/#make-a-machine-learning-dataset).

## Development

The code is in `src/sam_particle_counter/`. The image and mask processing (`masks.py`, `export.py`, `roi.py`), the analysis record and reopening (`provenance.py`, `resume.py`), the ML dataset (`dataset.py`), the SAM2 loading (`sam2_model.py`) and the GPU check (`environment.py`) do not import napari; the napari widgets are in `controller.py` and `_widget.py`.

Without the launcher, `uv run sam-particle-counter` starts the app. Run the tests with:

```powershell
uv run pytest
```

The tests need neither a GPU nor the SAM2 checkpoint. GitHub Actions runs them on Windows and macOS for every pull request.

To move to a newer PyTorch, raise `torch` and `torchvision` together in `pyproject.toml` and run `uv lock`. On Windows and Linux they come from PyTorch's CUDA 12.8 index (`[tool.uv.sources]`).

## How to cite

If you use SAM Particle Counter in your research, please cite the software release:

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
