"""Train the four 224-pixel models on the same fixed 90/10 ink assignments.

Run prepare, then cnn, panderm, smolvlm_last2 and smolvlm_lora. The shared
split and pretrained weights use the same paths as the clean experiments.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from torchvision.transforms.functional import resize
from tqdm import tqdm

import cnn
import smolvlm
from artifacts import composite
from common import DATA_DIR, RESULTS_DIR, SPLIT_CSV, Images, load_split, metrics, pick_device
from ink_shortcut import STAMPS, cluster_ci, has_ink, placements
from panderm import TRANSFORM, load_panderm
from panderm_ink_shortcut import fit

EXPERIMENT = Path("matched_224_ink")
OUT = RESULTS_DIR / EXPERIMENT
CACHE = DATA_DIR / EXPERIMENT
MANIFEST = OUT / "cohort.csv"
KEYS = ["image_id", "lesion_id", "dx", "label", "split"]
MASKS = DATA_DIR / "ham10000_segmentations/HAM10000_segmentations_lesion_tschandl.zip"
RATES = (0.9, 0.1)


def view_paths(rows, ink):
    return [CACHE / "images" / ("ink" if marked else "clean") / f"{image}.png"
            for image, marked in zip(rows.image_id, ink, strict=True)]


def render_pairs(rows):
    """Stamp native pixels, verify clearance and visibility, then cache lossless resized views."""
    for view in ("clean", "ink"):
        (CACHE / "images" / view).mkdir(parents=True, exist_ok=True)
    with ZipFile(MASKS) as archive:
        for row in tqdm(rows.itertuples(), total=len(rows), desc="Rendering paired images"):
            with Image.open(row.path) as f:
                rgb = np.asarray(f.convert("RGB"))
            with archive.open(f"HAM10000_segmentations_lesion_tschandl/{row.image_id}_segmentation.png") as f:
                mask = np.asarray(Image.open(f).convert("L")) > 127
            height, width = mask.shape
            if rgb.shape[:2] != (height, width):
                raise ValueError(f"Image/mask size mismatch for {row.image_id}")
            stamp = STAMPS[int(row.design), int(row.rotation)]
            w, h = stamp.size
            x, y = int(row.x), int(row.y)
            side = min(height, width) * 224 / 256
            if not ((width-side)/2 <= x <= (width+side)/2-w and (height-side)/2 <= y <= (height+side)/2-h):
                raise ValueError(f"Stamp outside the evaluation crop for {row.image_id}")
            # Check every lesion pixel within 15 native pixels of the entire stamp rectangle.
            x0, x1 = max(0, x-15), min(width, x+w+15)
            y0, y1 = max(0, y-15), min(height, y+h+15)
            dx = np.maximum.reduce([x-np.arange(x0, x1), np.arange(x0, x1)-(x+w-1), np.zeros(x1-x0, int)])
            dy = np.maximum.reduce([y-np.arange(y0, y1), np.arange(y0, y1)-(y+h-1), np.zeros(y1-y0, int)])
            if (mask[y0:y1, x0:x1] & (dy[:, None]**2 + dx**2 <= 15**2)).any():
                raise ValueError(f"Stamp intersects the lesion margin for {row.image_id}")
            marked = composite(rgb, stamp, x, y)
            for view, pixels in (("clean", rgb), ("ink", marked)):
                resize(Image.fromarray(pixels), 256).save(CACHE / "images" / view / f"{row.image_id}.png",
                                                         compress_level=1)


def prepare(placement_file):
    split = load_split()
    if not split.image_id.is_unique or split.groupby("lesion_id").split.nunique().max() != 1:
        raise ValueError("Duplicate images or lesions crossing splits")
    if hashlib.md5(MASKS.read_bytes()).hexdigest() != "6e8d252e09cfdb0189199f15985a5b84":
        raise ValueError("Unexpected segmentation archive")
    if placement_file is None and MANIFEST.is_file():
        protocol = json.loads((OUT / "protocol.json").read_text())
        for path, key in ((SPLIT_CSV, "source_split_sha256"), (MANIFEST, "cohort_sha256")):
            if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
                raise ValueError(f"Checksum mismatch for {path}")
        eligible = pd.read_csv(MANIFEST)
        reference = split.loc[split.image_id.isin(eligible.image_id)].reset_index(drop=True)
        pd.testing.assert_frame_equal(eligible[KEYS], reference[KEYS])
        render_pairs(eligible.assign(path=reference.path))
        return
    if placement_file:
        table = pd.read_csv(placement_file, keep_default_na=False)
        pd.testing.assert_frame_equal(table[KEYS], split[KEYS])
        table["path"] = split.path
    else:
        table = placements(split)
    eligible = table.loc[table.excluded == ""].copy().reset_index(drop=True)
    for col in ("draw_rank", "group_size", "x", "y", "design", "rotation", "width", "height"):
        eligible[col] = eligible[col].astype(float).astype(int)
    eligible["biased"] = has_ink(eligible, *RATES)
    eligible["flipped"] = has_ink(eligible, *reversed(RATES))
    OUT.mkdir(parents=True, exist_ok=True)
    render_pairs(eligible)
    eligible.drop(columns=["path", "excluded"]).to_csv(MANIFEST, index=False)
    table.loc[table.excluded != "", KEYS + ["excluded"]].to_csv(OUT / "exclusions.csv", index=False)
    (OUT / "protocol.json").write_text(json.dumps({
        "source_split_sha256": hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest(),
        "cohort_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "eligible": len(eligible), "excluded": len(table)-len(eligible), "size": 224,
        "short_side": 256, "margin_native_pixels": 15, "assignment_seed": 42,
        "requested_ink_rates": {"mel": RATES[0], "nv": RATES[1]},
        "counts": eligible.groupby(["split","dx"]).agg(images=("image_id","size"),
                  lesions=("lesion_id","nunique"), biased_ink=("biased","sum"),
                  flipped_ink=("flipped","sum")).reset_index().to_dict("records"),
    }, indent=2) + "\n")


def train_cnn(rows, mixed, test_views, model_dir):
    # The CNN loader accepts PIL images that have already been resized to a short side of 256.
    images = []
    for path in mixed:
        with Image.open(path) as f:
            images.append(f.convert("RGB"))
    device = pick_device()
    model, best, history = cnn.train(images, rows.label.to_numpy(), rows.split.to_numpy(), 224,
                                     model_dir / "best.pt", epochs=40, workers=2, seed=0)
    del images
    test = rows[rows.split == "test"]
    scores = [cnn.predict(model, cnn.make_loader(v, test.label.to_numpy(), 224,
              cnn.transforms_for(224)[2], workers=2), device)[0][:, 1] for v in test_views]
    return scores, best["threshold"], {"chosen": best, "history": history, "seed": 0}


def train_probe(rows, mixed, test_views, model_dir):
    device = pick_device()
    encoder = load_panderm().to(device)

    @torch.inference_mode()
    def features(paths):
        loader = DataLoader(Images(paths, np.zeros(len(paths)), TRANSFORM),
                            batch_size=16, num_workers=2)
        return torch.cat([encoder.forward_features(x.to(device), is_train=False).cpu()
                          for x, _ in tqdm(loader, desc="PanDerm features")]).numpy()

    use = rows.split != "test"
    x = features([p for p, take in zip(mixed, use) if take])
    head, mean, std, best = fit(x, rows.loc[use,"label"].to_numpy(), rows.loc[use,"split"].to_numpy(), 0)
    torch.save({"head": head.state_dict(), "mean": mean, "std": std}, model_dir / "best.pt")
    with torch.no_grad():
        scores = [head((torch.from_numpy(features(v))-mean)/std).softmax(1)[:, 1].numpy() for v in test_views]
    return scores, best["threshold"], {"chosen": best, "seed": 0}


def train_vlm(name, rows, mixed, test_views):
    last = 2 if name == "smolvlm_last2" else None
    args = argparse.Namespace(seed=42, image_size=224, epochs=5, batch_size=8, accumulation=2,
                              unfreeze_last=last, lora_rank=8, lr=1e-5 if last else 1e-4)
    model, proc, prompt, ids, device, dtype = smolvlm.train(
        args, split=rows.assign(path=mixed), split_csv=MANIFEST, output_name=EXPERIMENT / name,
        dtype=torch.float16)
    test = rows[rows.split == "test"]
    scores = [smolvlm.predict_probs(model, smolvlm.make_loader(test.assign(path=v), proc, prompt, 8,
                                   image_size=224), ids, device, dtype)[:, 1] for v in test_views]
    best = json.loads((OUT / name / "test_metrics.json").read_text())["best_epoch"]
    return scores, 0.5, {"selected_epoch": best, "seed": 42}


def run_model(name):
    rows = pd.read_csv(MANIFEST)
    mixed = view_paths(rows, rows.biased)
    test = rows[rows.split == "test"].reset_index(drop=True)
    none, every = np.zeros(len(test), bool), np.ones(len(test), bool)
    views = [view_paths(test, marks) for marks in (none, every)]
    out, model_dir = OUT / name, CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    if name == "cnn":
        (clean, inked), threshold, config = train_cnn(rows, mixed, views, model_dir)
    elif name == "panderm":
        (clean, inked), threshold, config = train_probe(rows, mixed, views, model_dir)
    else:
        (clean, inked), threshold, config = train_vlm(name, rows, mixed, views)
    labels = test.label.to_numpy()
    predictions, summary = [], {}
    for condition, marked in (("biased", test.biased.to_numpy()), ("clean", none),
                              ("all", every), ("flipped", test.flipped.to_numpy())):
        p = np.where(marked, inked, clean)
        pred = p >= threshold
        predictions.append(test[KEYS].assign(condition=condition, ink=marked, prob_mel=p, pred=pred.astype(int)))
        summary[condition] = {**metrics(labels, np.column_stack([1-p,p]), threshold),
                              "average_precision": float(average_precision_score(labels, p)),
                              "accuracy": float((labels == pred).mean())}
    effects = {}
    for dx in ("mel", "nv"):
        group = test.dx == dx
        mean, lo, hi = cluster_ci((inked-clean)[group], test.loc[group, "lesion_id"], np.random.default_rng(42))
        effects[dx] = {"mean_score_change": mean, "lesion_bootstrap_95": [lo, hi],
                       "flips_to_melanoma": int(((clean[group] < threshold) & (inked[group] >= threshold)).sum()),
                       "flips_to_nevus": int(((clean[group] >= threshold) & (inked[group] < threshold)).sum())}
    pd.concat(predictions).to_csv(out / "conditions.csv", index=False, float_format="%.16g")
    (out / "shortcut.json").write_text(json.dumps({
        "model": name, "cohort_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "threshold": threshold, **config, "scores": summary, "paired_ink_effect": effects,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","cnn","panderm","smolvlm_last2","smolvlm_lora"))
    parser.add_argument("--placements", type=Path, help="Reuse the project's saved ink placements")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.placements)
    else:
        run_model(args.phase)
