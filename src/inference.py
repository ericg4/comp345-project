"""Run the published 224px checkpoints on the test split and save their predictions.

    uv run --extra demo --extra vlm python results.py --inference

Used by results.py; nothing is trained. Each model has two checkpoints under
checkpoints/224/: clean/ (trained without added ink) and ink-90-10/ (trained
with ink on 90% of melanomas and 10% of nevi). The clean checkpoint scores every
test image. The ink checkpoint scores the eligible test images twice, without and
with their fixed ink stamp, and the four test conditions pick from those two scores
exactly as src/matched_ink.py does.

Writes <out>/clean/<model>.csv and <out>/ink/<model>/conditions.csv in the same
format as the saved predictions in results/, plus <out>/run_info.json.
"""

import importlib.util
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import resize
from tqdm import tqdm

from common import HAM_DIR, RESULTS_DIR, ROOT, Images, load_split, pick_device

CHECKPOINTS = ROOT / "checkpoints" / "224"
INK_RESULTS = RESULTS_DIR / "matched_224_ink"
# Model key -> its folder name under checkpoints/224/{clean,ink-90-10}/.
FOLDERS = {"cnn": "cnn", "panderm": "panderm-probe", "smolvlm_lora": "smolvlm-lora",
           "smolvlm_last2": "smolvlm-last-two-blocks"}
WEIGHTS = {"cnn": "best.pt", "panderm": "best.pt", "smolvlm_lora": "best_adapter/adapter_model.safetensors",
           "smolvlm_last2": "best_blocks.safetensors"}
KEYS = ["image_id", "lesion_id", "dx", "label", "split"]


def checkpoint(model, training):
    return CHECKPOINTS / training / FOLDERS[model]


def missing(models):
    """What the chosen models need that is not installed, each with the command that provides it."""
    problems = []
    if not any(HAM_DIR.glob("HAM10000_images_part_*/*.jpg")):
        problems.append("HAM10000 images: uv run python src/download.py --ham10000 --extract")
    for model in models:
        for training in ("clean", "ink-90-10"):
            path = checkpoint(model, training) / WEIGHTS[model]
            if not path.is_file():
                problems.append(f"{path.relative_to(ROOT)}: git pull (the checkpoints are committed)")
    if "panderm" in models:
        import panderm
        if not panderm.MODEL_CODE.is_file():
            problems.append("PanDerm model code: git submodule update --init")
        if not panderm.CHECKPOINT.is_file():
            problems.append("PanDerm encoder weights (1.3 GB): uv run python src/download.py --panderm")
    if any(m.startswith("smolvlm") for m in models) and not all(
            importlib.util.find_spec(name) for name in ("transformers", "peft")):
        problems.append("SmolVLM packages: add --extra vlm to the uv run command")
    return problems


def thresholds(model):
    """Saved melanoma thresholds (clean model, ink model). They were chosen on validation data."""
    ink = json.loads((INK_RESULTS / model / "shortcut.json").read_text())["threshold"]
    if model == "cnn":
        return json.loads((RESULTS_DIR / "cnn/224/trained.json").read_text())["chosen"]["threshold"], ink
    if model == "panderm":
        return json.loads((RESULTS_DIR / "panderm/pretrained/probe.json").read_text())["chosen"]["threshold"], ink
    return 0.5, ink


def test_rows(limit):
    """(every test image, the test images eligible for an ink stamp), both with image paths.

    With a limit, both are the same class-stratified sample of the eligible test images.
    """
    split = load_split()
    paths = dict(zip(split.image_id, split.path))
    cohort = pd.read_csv(INK_RESULTS / "cohort.csv").query("split == 'test'").reset_index(drop=True)
    cohort["path"] = cohort.image_id.map(paths)
    test = split[split.split == "test"].reset_index(drop=True)
    if limit is None or limit >= len(cohort):
        return test, cohort
    share = limit / len(cohort)
    cohort = pd.concat([rows.sample(max(2, round(len(rows) * share)), random_state=0)
                        for _, rows in cohort.groupby("label")]).sort_index().reset_index(drop=True)
    return test[test.image_id.isin(cohort.image_id)].reset_index(drop=True), cohort


def inked_images(cohort):
    """Each eligible image with its ink stamp pasted at native resolution, short side resized to 256."""
    from artifacts import composite
    from ink_shortcut import STAMPS

    images = []
    for row in tqdm(cohort.itertuples(), total=len(cohort), desc="Stamping ink"):
        with Image.open(row.path) as f:
            rgb = np.asarray(f.convert("RGB"))
        marked = composite(rgb, STAMPS[int(row.design), int(row.rotation)], row.x, row.y)
        images.append(resize(Image.fromarray(marked), 256))
    return images


# ---------------------------------------------------------------------------- one scorer per model
# Each takes (clean test paths, ink-cohort paths, inked images) and returns melanoma scores for
# (clean model on test, ink model without ink, ink model with ink).

def score_cnn(test_paths, cohort_paths, inked, device):
    import cnn

    def scores(training, images, workers):
        model = cnn.load_model(224, checkpoint("cnn", training) / "best.pt", device)
        loader = cnn.make_loader(images, np.zeros(len(images), int), 224, cnn.transforms_for(224)[2], workers)
        return cnn.predict(model, loader, device)[0][:, 1]

    return scores("clean", test_paths, 4), scores("ink-90-10", cohort_paths, 4), scores("ink-90-10", inked, 0)


def score_panderm(test_paths, cohort_paths, inked, device):
    import panderm
    encoder = panderm.load_panderm().to(device)

    @torch.inference_mode()
    def features(images, workers):
        loader = DataLoader(Images(images, np.zeros(len(images), int), panderm.TRANSFORM), batch_size=32,
                            num_workers=workers)
        return torch.cat([encoder.forward_features(x.to(device), is_train=False).cpu()
                          for x, _ in tqdm(loader, desc="PanDerm features")])

    def scores(training, x):
        saved = torch.load(checkpoint("panderm", training) / "best.pt", map_location="cpu", weights_only=True)
        head = torch.nn.Linear(x.shape[1], 2)
        head.load_state_dict(saved["head"])
        with torch.no_grad():
            return head((x - saved["mean"]) / saved["std"]).softmax(1)[:, 1].numpy()

    # The encoder is frozen, so the ink model's ink-free scores reuse the clean features.
    clean = features(test_paths, 4)
    rows = pd.Index(test_paths).get_indexer(cohort_paths)
    assert (rows >= 0).all(), "ink cohort is not a subset of the test images"
    return scores("clean", clean), scores("ink-90-10", clean[rows]), scores("ink-90-10", features(inked, 0))


def score_smolvlm(name):
    def score(test_paths, cohort_paths, inked, device):
        import smolvlm

        def scores(training, image_sets):
            model, processor, config, device = smolvlm.load_checkpoint(checkpoint(name, training))
            # Half precision on CUDA, as in training; full precision elsewhere.
            dtype = torch.float16 if device.type == "cuda" else None
            out = []
            for images in image_sets:
                loader = smolvlm.make_loader({"path": images, "label": [0] * len(images)}, processor,
                                             config["prompt"], 16, image_size=config["image_size"])
                out.append(smolvlm.predict_probs(model, loader, config["answer_token_ids"], device, dtype)[:, 1])
            return out

        clean, = scores("clean", [test_paths])
        return (clean, *scores("ink-90-10", [cohort_paths, inked]))
    return score


SCORERS = {"cnn": score_cnn, "panderm": score_panderm, "smolvlm_lora": score_smolvlm("smolvlm_lora"),
           "smolvlm_last2": score_smolvlm("smolvlm_last2")}


def run(models, out, limit=None):
    """Score the chosen models and write their predictions under out. Returns seconds per model."""
    problems = missing(models)
    if problems:
        raise SystemExit("Inference needs:\n" + "\n".join(f"  - {p}" for p in problems))
    device = pick_device()
    test, cohort = test_rows(limit)
    print(f"Inference on {device}: {len(test):,} clean test images, {len(cohort)} ink pairs")
    inked = inked_images(cohort)
    none, every = np.zeros(len(cohort), bool), np.ones(len(cohort), bool)
    conditions = (("biased", cohort.biased.to_numpy()), ("clean", none), ("all", every),
                  ("flipped", cohort.flipped.to_numpy()))

    seconds = {}
    for model in models:
        start = time.perf_counter()
        clean, ink_off, ink_on = SCORERS[model](test.path.tolist(), cohort.path.tolist(), inked, device)
        seconds[model] = round(time.perf_counter() - start, 1)
        clean_threshold, ink_threshold = thresholds(model)

        (out / "clean").mkdir(parents=True, exist_ok=True)
        test[["image_id", "lesion_id", "label"]].assign(
            prob_mel=clean, pred=(clean >= clean_threshold).astype(int),
        ).to_csv(out / "clean" / f"{model}.csv", index=False, float_format="%.16g")
        frames = []
        for condition, marked in conditions:
            p = np.where(marked, ink_on, ink_off)
            frames.append(cohort[KEYS].assign(condition=condition, ink=marked, prob_mel=p,
                                              pred=(p >= ink_threshold).astype(int)))
        (out / "ink" / model).mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_csv(out / "ink" / model / "conditions.csv", index=False, float_format="%.16g")
        print(f"{model}: {seconds[model]:.0f} s")

    (out / "run_info.json").write_text(json.dumps({
        "device": device, "limit": limit, "clean_test_images": len(test), "ink_pairs": len(cohort),
        "seconds": seconds, "torch": torch.__version__,
    }, indent=2) + "\n")
    return seconds
