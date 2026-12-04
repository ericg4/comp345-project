# Shortcut learning in skin lesion classifiers

Eric Grun - eg71 | Arjun Rai - ar255

Do melanoma classifiers look at the lesion, or at artifacts around it such as ink
marks and rulers? We train three kinds of model on HAM10000 nevus vs. melanoma
(a small CNN from scratch, a linear probe on the frozen PanDerm foundation model,
and SmolVLM-500M fine-tuned with LoRA), then add, remove, and plant artifacts to
see how their predictions change.

**Start with [`results.py`](results.py)**, which prints the final results in a few
seconds, or the [web demo](#web-demo). The notebook [`00_demo.ipynb`](00_demo.ipynb)
is the earlier [midterm demo](#midterm-demo-notebook).

## Results script

`results.py` prints the core numbers and saves three figures. It has two modes.

| Command | What runs | Needs | Time |
| --- | --- | --- | --- |
| `uv run --extra demo python results.py --no-show` | Nothing; reads the saved predictions in `results/` | uv only | about 2 s |
| `uv run --extra demo --extra vlm python results.py --inference --no-show` | All eight published checkpoints on the test images | Data and weights below | about 6 min on an Apple M3 Pro |

Drop `--no-show` to also open the figures in windows. Neither mode trains anything; the
training commands are under [Reproducing](#reproducing).

**Saved results (default).** Prints the clean test comparison and the ink shortcut
comparison for the four 224px models and writes the figures to `figures/`.

**Inference.** Runs each model's two checkpoints from `checkpoints/224/`: the one
trained without added ink on all 1,173 test images, and the one trained with ink on the
959 eligible test images, without and with their ink stamp. It then prints:

- a check table: for each model, the largest change in melanoma score against the saved
  predictions and how many predictions changed;
- the same two result tables as the default mode, computed from the fresh predictions.

Predictions go to `runs/inference/` (gitignored) and figures to `runs/inference/figures/`,
so `results/` and `figures/` are never overwritten. One-time setup:

```sh
git submodule update --init                                   # PanDerm model code
uv run python src/download.py --ham10000 --panderm --extract  # images (Kaggle credentials) and PanDerm weights
```

The SmolVLM base model (about 1 GB) downloads from Hugging Face on first use. The script
lists anything that is missing before it starts.

| Flag | Effect |
| --- | --- |
| `--inference` | Run the checkpoints instead of reading saved predictions |
| `--models cnn panderm smolvlm_lora smolvlm_last2` | With `--inference`: run only these models (default: all four) |
| `--limit N` | With `--inference`: use about N test images, sampled within each class (at least 20) |
| `--run-dir DIR` | With `--inference`: where fresh predictions go (default `runs/inference/`) |
| `--out DIR` | Folder for the figures |
| `--no-show` | Save the figures without opening windows |

For example, `--inference --models cnn --no-show` needs only the images and takes about a
minute, and `--inference --limit 60 --no-show` runs all four models in about a minute once the
weights are downloaded.

Measured on an Apple M3 Pro (36 GB, MPS), full test set: CNN 60 s, PanDerm probe 106 s,
SmolVLM LoRA 85 s, SmolVLM last two blocks 79 s. The CNN and PanDerm probe reproduce the
saved predictions exactly (score changes below 0.001, no prediction changes). The saved
SmolVLM scores were computed in half precision on a CUDA GPU; in full precision on MPS the
scores move by up to 0.03 and a few predictions change (LoRA 2 of 1,173 clean, last two
blocks 5 of 1,173).

## Web demo

`demo/web/` is a static Next.js site that runs the two 28px CNNs in the browser with
ONNX Runtime Web: pick one of the 6 demo images (or upload one), toggle or drag the
synthetic ink stamp, and compare the normal CNN with the ink-trained CNN (90/10). It
also shows the saved four-model 224px results. PanDerm and SmolVLM are not run in the
browser. There is no backend.

Live site: [https://comp345-project.vercel.app/](https://comp345-project.vercel.app/)

Run it locally (needs Node.js 20+ and [pnpm](https://pnpm.io/)):

```sh
cd demo/web
pnpm install
pnpm dev          # http://localhost:3000
```

`pnpm build` (or `npm run build`) writes the static site to `demo/web/out/`. To deploy on
Vercel, import the repo and set the project's root directory to `demo/web`; the default
Next.js settings work.

The models, stamps, and samples in `demo/web/public/` come from `scripts/export_web.py`.
It also checks that the ONNX models match PyTorch. Rerun it after changing the
checkpoints or `demo/samples.csv`:

```sh
uv run --with onnx --with onnxscript --with onnxruntime python scripts/export_web.py
```

The browser reproduces the Python preprocessing exactly: an integer port of PIL's
antialiased bilinear resize and alpha compositing (`demo/web/lib/preprocess.ts`). The
page `/check` runs both models on the 6 samples, with and without ink, and compares them
with the PyTorch values.

## Midterm demo notebook

`00_demo.ipynb` is the demo from the midterm report. It uses the 28px CNNs and the
earlier results, not the final 224px comparison; for the final numbers use
[`results.py`](#results-script). It still runs, on CPU in seconds, using only the files
in `demo/`.

It needs [uv](https://docs.astral.sh/uv/) and nothing else: no dataset
download, no PanDerm weights, no GPU, and no `git submodule` step. From the repo root:

```sh
uv sync --extra demo
uv run jupyter notebook 00_demo.ipynb    # or: uv run jupyter lab
```

Then run all cells (Kernel → Restart & Run All). The notebook loads files by
relative path, so start Jupyter from the repo root. In VS Code, pick the
`.venv` interpreter created by `uv sync` as the kernel. To run it without a browser:

```sh
uv run --extra demo jupyter nbconvert --to notebook --execute 00_demo.ipynb --output 00_demo.ipynb
```

What it does:

1. **Live:** the 28px CNN classifies 6 test images (`demo/images/`, `demo/samples.csv`).
2. **Live:** synthetic ink is stamped beside each lesion, and the images are classified
   again by the normal CNN and by a CNN trained with a 90/10 ink bias
   (`demo/weights/`).
3. **Cached:** PanDerm and SmolVLM results are read from `results/`; those models
   are not run.

## Standardized 224 × 224 results

The CNN, frozen PanDerm probe, and both SmolVLM variants use the same lesion-grouped split and evaluation crop. The clean comparison covers 1,173 test images. The synthetic ink comparison covers the same 959 eligible test images for every model. Each image has a pair of test views, one with added ink and one without.

- [Trained 224 × 224 checkpoints for SmolVLM, CNN, and the PanDerm probe](checkpoints/224/)
- [Clean comparison and reproduction commands](results/matched_224/README.md)
- [Four-model ink shortcut comparison](results/matched_224_ink/README.md)
- [PanDerm probe regularization](results/matched_224_ink/panderm_regularization/README.md)

## Earlier results

| Model (clean test split) | Macro-F1 | AUROC |
| --- | ---: | ---: |
| CNN, 28px | 0.764 | 0.888 |
| CNN, 224px | 0.764 | 0.913 |
| PanDerm linear probe | **0.855** | **0.953** |
| PanDerm architecture, random weights, linear probe | 0.747 | 0.890 |
| SmolVLM + LoRA (different split*) | 0.691 | 0.874 |

| Experiment | Finding |
| --- | --- |
| [Planted ink shortcut, CNN](results/cnn/28/ink_shortcut/) | When 90% of training melanomas (and 10% of nevi) carry ink, the CNN uses it: without ink, melanoma recall falls from 0.66 to 0.37. |
| [Planted ink shortcut, PanDerm probe](results/panderm/pretrained/ink_shortcut/) | Same setup: the frozen-PanDerm probe takes the shortcut already at 70/30, and at 90/10 its clean melanoma recall falls to 0.26. |
| [Ink/ruler insertion, SmolVLM](results/smolvlm_artifact_insertion/) | Ink placed beside the lesion drops melanoma recall from 0.83 to 0.29. |
| [Artifact probes, SmolVLM](results/smolvlm_artifact_probes/) | Hair (AUROC 0.87) and rulers (0.93) are linearly decodable from its decision feature. |
| [Artifact removal, SmolVLM](results/smolvlm_mask_ablation/) | Inpainting hair/ruler regions costs 4.0 pp accuracy beyond a same-area control. |

\*SmolVLM was trained on an earlier lesion-grouped split. All other models share
`splits/ham10000_nv_vs_mel.csv` (70/15/15, grouped by lesion). The scripts for the
three SmolVLM artifact studies are not in this repo; only their results are.

## Layout

| Path | Contents |
| --- | --- |
| `00_demo.ipynb` | Midterm demo: live 28px CNN predictions with and without ink, plus earlier cached results |
| `results.py` | Prints the core results from saved predictions, or from fresh inference with `--inference` |
| `checkpoints/224/` | Trained 224px checkpoints for all four models: `clean/` and `ink-90-10/` |
| `demo/` | Demo inputs: 6 test images, ink positions, two 28px CNN checkpoints |
| `demo/web/` | Browser demo (static Next.js site, ONNX Runtime Web) |
| `scripts/export_web.py` | Exports the 28px CNNs to ONNX and the demo assets for `demo/web/` |
| `src/common.py` | Paths, split loading, metrics, shared helpers |
| `src/download.py` | Downloads datasets and PanDerm weights into `data/` |
| `src/make_split.py` | Creates the shared split (already committed) |
| `src/cnn.py` | Trains the CNN; saves results and embeddings |
| `src/panderm.py` | Extracts frozen PanDerm features |
| `src/linear_probe.py` | Trains a linear head on saved features |
| `src/smolvlm.py` | SmolVLM LoRA and last-block training and prediction |
| `src/artifacts.py` | Synthetic ink and ruler overlays |
| `src/inference.py` | Runs the published checkpoints on the test images (used by `results.py --inference`) |
| `src/matched_ink.py` | Trains the four 224px models on the same 90/10 ink assignments |
| `src/ink_shortcut.py` | Planted ink shortcut experiment (CNN) |
| `src/panderm_ink_shortcut.py` | The same experiment for the PanDerm linear probe |
| `results/` | Metrics and test predictions for every experiment |
| `third_party/PanDerm/` | PanDerm model code (git submodule) |

`data/` (datasets, weights, features) and `runs/` (fresh inference output) are gitignored.

## Reproducing

```sh
git submodule update --init
uv sync
uv run python src/download.py --ham10000 --panderm --ham10000-segmentations --extract
```

HAM10000 needs Kaggle API credentials. If the Kaggle archive's lower-case duplicate
folders cause trouble on macOS, unzip only `HAM10000_images_part_*` and
`HAM10000_metadata.csv`.

```sh
uv run python src/cnn.py --size 28                      # also --size 224
uv run python src/linear_probe.py data/features/cnn/28.npz
uv run python src/panderm.py                            # --random-init for the control
uv run python src/linear_probe.py data/features/panderm/pretrained.npz
uv run python src/ink_shortcut.py                       # about 10 min on Apple MPS
uv run python src/panderm_ink_shortcut.py               # about 30 min on Apple MPS
uv sync --extra vlm && uv run python src/smolvlm.py train   # CUDA GPU
```

## Compute

| Step | Hardware used | Time |
| --- | --- | --- |
| `results.py` (saved results) | Any laptop CPU | about 2 s |
| `results.py --inference`, all models | Apple M3 Pro, 36 GB, MPS | about 6 min |
| SmolVLM LoRA, 224px, 5 epochs | Colab Tesla T4 | 28 min |
| SmolVLM last two blocks, 224px, 5 epochs | Colab Tesla T4 | 15 min |
| Ink shortcut, CNN (40 epochs) | Colab NVIDIA L4 | 12 min |
| Ink shortcut, PanDerm probe (features and head) | Colab NVIDIA L4 | 12 min |
| Ink shortcut, SmolVLM LoRA | Colab NVIDIA L4 | 19 min |
| Ink shortcut, SmolVLM last two blocks | Colab NVIDIA L4 | 8 min |

Training times include evaluation and come from the `run_info.json` files in `results/`.
SmolVLM training needs a CUDA GPU; everything else also runs on Apple MPS.

Disk: HAM10000 images 7.8 GB (including the zip), PanDerm weights 1.3 GB, SmolVLM base
model about 1 GB in the Hugging Face cache, committed checkpoints 184 MB.
