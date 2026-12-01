"""Export the 28px demo CNNs, ink stamps, and samples for the web demo in demo/web/.

    uv run --with onnx --with onnxscript --with onnxruntime python scripts/export_web.py

Writes into demo/web/public/:
  models/cnn28.onnx, models/cnn28_ink90-10.onnx   input (1, 3, 28, 28) float32 -> 2 logits
  models/config.json                              thresholds (read from results/), preprocessing
  stamps/ink{0,1,2}.png                           artifacts.overlay("ink", d), unrotated RGBA
  samples/*.jpg, samples/samples.json             copies of demo/images/ and demo/samples.csv
  check/expected.json                             PyTorch P(melanoma) and 28x28 inputs, for /check
and demo/web/data/comparison.json from results/matched_224_ink/comparison.csv (static results table).

Then checks with onnxruntime that ONNX matches PyTorch on all samples, clean and inked.
"""

import base64
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from artifacts import composite, overlay, paired_overlays  # noqa: E402
from cnn import NORMALIZE, load_model, transforms_for  # noqa: E402

SIZE = 28
DEMO = ROOT / "demo"
PUBLIC = DEMO / "web" / "public"
INK_LEVEL, INK_SEED = "90/10", 0


def thresholds():
    """Melanoma thresholds chosen on validation, from the saved results."""
    normal = json.loads((ROOT / "results/cnn/28/trained.json").read_text())["chosen"]["threshold"]
    runs = json.loads((ROOT / "results/cnn/28/ink_shortcut/results.json").read_text())["runs"]
    ink = next(r for r in runs if r["level"] == INK_LEVEL and r["seed"] == INK_SEED)["chosen"]["threshold"]
    # Stored as e.g. 0.8099999999999999; the search grid is in steps of 0.01.
    return round(normal, 4), round(ink, 4)


MODELS = [
    # id, display name, weights, ONNX file, threshold source
    ("normal", "Normal CNN", "cnn28.pt", "cnn28.onnx", "results/cnn/28/trained.json"),
    ("ink", "Ink-trained CNN (90/10)", "cnn28_ink90-10.pt", "cnn28_ink90-10.onnx",
     f"results/cnn/28/ink_shortcut/results.json ({INK_LEVEL}, seed {INK_SEED})"),
]


def export_onnx(model, path):
    x = torch.zeros(1, 3, SIZE, SIZE)
    program = torch.onnx.export(model, (x,), dynamo=True, input_names=["input"], output_names=["logits"],
                                opset_version=18, external_data=False)
    program.save(str(path), external_data=False)


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).decode()


def main():
    for sub in ("models", "stamps", "samples", "check"):
        (PUBLIC / sub).mkdir(parents=True, exist_ok=True)

    # Models and config.
    normal_t, ink_t = thresholds()
    config = {
        "classes": ["nevus", "melanoma"],
        "input": {"size": SIZE, "resize_short_side": round(SIZE * 256 / 224),
                  "mean": list(NORMALIZE.mean), "std": list(NORMALIZE.std)},
        "models": [],
    }
    models = {}
    for (model_id, name, weights, onnx_file, source), threshold in zip(MODELS, (normal_t, ink_t)):
        model = load_model(SIZE, DEMO / "weights" / weights)
        export_onnx(model, PUBLIC / "models" / onnx_file)
        models[model_id] = (model, ort.InferenceSession(str(PUBLIC / "models" / onnx_file)))
        config["models"].append({"id": model_id, "name": name, "file": f"models/{onnx_file}",
                                 "threshold": threshold, "threshold_source": source})
    (PUBLIC / "models" / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    # Stamps, unrotated; the web app rotates them by multiples of 90 degrees as PIL does.
    for design in range(3):
        overlay("ink", design).save(PUBLIC / "stamps" / f"ink{design}.png")

    # Samples.
    samples = pd.read_csv(DEMO / "samples.csv")
    for image_id in samples.image_id:
        shutil.copyfile(DEMO / "images" / f"{image_id}.jpg", PUBLIC / "samples" / f"{image_id}.jpg")
    records = samples[["image_id", "label", "design", "rotation", "x", "y"]].to_dict("records")
    (PUBLIC / "samples" / "samples.json").write_text(json.dumps(records, indent=2) + "\n")

    # Saved 224px results (all four models) for the static table in the web app.
    comparison = pd.read_csv(ROOT / "results/matched_224_ink/comparison.csv")
    table = {}
    for r in comparison.itertuples():
        key = "no_ink_training" if r.training == "original_clean" else r.condition
        table.setdefault(r.model, {})[key] = {"auroc": r.auroc, "recall": r.sensitivity, "n": r.n}
    (DEMO / "web" / "data").mkdir(exist_ok=True)
    (DEMO / "web" / "data" / "comparison.json").write_text(json.dumps(
        {"source": "results/matched_224_ink/comparison.csv", "models": table}, indent=2) + "\n")

    # PyTorch vs ONNX, clean and inked, as in 00_demo.ipynb.
    resize, _, evaluate = transforms_for(SIZE)
    crop = evaluate.transforms[0]
    rows, expected = [], []
    for r in samples.itertuples():
        rgb = np.array(Image.open(DEMO / "images" / f"{r.image_id}.jpg").convert("RGB"))
        inked = composite(rgb, paired_overlays("ink", r.design, r.rotation)[0], r.x, r.y)
        entry = {"image_id": r.image_id, "label": int(r.label), "pytorch": {}, "input28": {}}
        for condition, pixels in (("clean", rgb), ("ink", inked)):
            small = resize(Image.fromarray(pixels))
            entry["input28"][condition] = b64(np.array(crop(small)))
            x = evaluate(small)[None]
            for model_id, (model, session) in models.items():
                with torch.no_grad():
                    p_torch = model(x).softmax(1)[0, 1].item()
                logits = session.run(None, {"input": x.numpy()})[0][0]
                p_onnx = float(np.exp(logits - logits.max())[1] / np.exp(logits - logits.max()).sum())
                entry["pytorch"].setdefault(model_id, {})[condition] = p_torch
                rows.append({"image": r.image_id, "true": config["classes"][r.label], "model": model_id,
                             "condition": condition, "pytorch": p_torch, "onnx": p_onnx,
                             "abs_diff": abs(p_torch - p_onnx)})
        expected.append(entry)
    (PUBLIC / "check" / "expected.json").write_text(json.dumps(expected, indent=1) + "\n")

    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 120, "display.float_format", "{:.6f}".format):
        print(table.to_string(index=False))
    worst = table.abs_diff.max()
    print(f"\nThresholds: normal {normal_t}, ink-trained {ink_t}. Max |PyTorch - ONNX| = {worst:.2e}")
    if worst > 1e-4:
        raise SystemExit("ONNX outputs do not match PyTorch")


if __name__ == "__main__":
    main()
