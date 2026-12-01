"""Run after panderm_ink_features.py. Tune penalties on validation, then score paired test views."""
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from common import DATA_DIR, RESULTS_DIR, metrics
from linear_probe import train

ROOT = RESULTS_DIR / "matched_224_ink"
DATA = DATA_DIR / "matched_224_ink/panderm"
OUT = ROOT / "panderm_regularization"
WEIGHT_DECAYS = (0.001, 0.01, 0.03, 0.1, 0.3, 1.0)
PENALTIES = (0.01, 0.1, 1.0)


def predictions(head, clean, ink, rows):
    with torch.no_grad():
        p, q = [head(view).softmax(1)[:, 1].numpy() for view in (clean, ink)]
    return {"biased": np.where(rows.biased, q, p), "clean": p, "all": q,
            "flipped": np.where(rows.flipped, q, p)}


def main():
    torch.set_num_threads(2)
    rows = pd.read_csv(ROOT / "cohort.csv")
    with np.load(DATA / "paired_features.npz") as features:
        assert str(features["cohort_sha256"]) == hashlib.sha256((ROOT / "cohort.csv").read_bytes()).hexdigest()
        assert np.array_equal(features["image_id"], rows.image_id)
        clean, ink = [torch.from_numpy(features[k]) for k in ("clean", "ink")]
    tr, va, te = [(rows.split == s).to_numpy() for s in ("train", "val", "test")]
    y = torch.from_numpy(rows.label.to_numpy().copy())
    mixed = torch.where(torch.tensor(rows.biased.to_numpy())[:, None], ink, clean)
    mean, std = mixed[tr].mean(0), mixed[tr].std(0) + 1e-6
    clean, ink, mixed = [(v - mean) / std for v in (clean, ink, mixed)]
    delta = (ink[tr] - clean[tr]).contiguous()
    x, labels, val_x, val_y = mixed[tr], y[tr], mixed[va], y[va]
    # Fix the winning learning rate and seed from the original matched run.
    lr, baseline_wd, seed = 0.001, 0.0001, 0
    params = [("control", baseline_wd, 0.0)]
    params += [("stronger_l2", wd, 0.0) for wd in WEIGHT_DECAYS]
    params += [("paired_penalty", baseline_wd, lam) for lam in PENALTIES]
    grid, weights = [], []
    for family, wd, lam in params:
        score, epoch, threshold, state = train(x, labels, val_x, val_y, lr, wd,
                                               seed, ink_delta=delta, consistency=lam)
        record = dict(family=family, weight_decay=wd, consistency=lam, val_macro_f1=score,
                      epoch_index=epoch, threshold=threshold)
        if state is None or not all(torch.isfinite(v).all() for v in state.values()):
            raise ValueError(f"Nonfinite model at {record}")
        head = nn.Linear(clean.shape[1], 2)
        head.load_state_dict(state)
        val = predictions(head, clean[va], ink[va], rows[va])
        record["worst_val_auroc"] = float(min(roc_auc_score(val_y, p) for p in val.values()))
        print(record, flush=True)
        grid.append(record)
        weights.append(state)

    # Lock both selections in each family before reading any new test scores.
    selections = {("control", "val_macro_f1"): 0}
    for family in ("stronger_l2", "paired_penalty"):
        candidates = [i for i, row in enumerate(grid) if row["family"] == family]
        for criterion in ("val_macro_f1", "worst_val_auroc"):
            selections[(family, criterion)] = max(candidates, key=lambda i: grid[i][criterion])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid).to_csv(OUT / "validation.csv", index=False)
    test = rows[te].reset_index(drop=True)
    head = nn.Linear(clean.shape[1], 2)
    targets = test.label.to_numpy()
    summary, predicted = [], []
    for (family, criterion), i in selections.items():
        record = grid[i]
        head.load_state_dict(weights[i])
        scores = predictions(head, clean[te], ink[te], test)
        name = family + "_" + criterion
        folder = DATA / "regularization"
        folder.mkdir(exist_ok=True)
        torch.save({"head": weights[i], "mean": mean, "std": std, **record}, folder / (name + ".pt"))
        for condition, p in scores.items():
            values = metrics(targets, np.column_stack([1-p, p]), record["threshold"])
            summary.append(dict(model=name, condition=condition, **record,
                                **{k: values[k] for k in ("auroc", "macro_f1", "sensitivity", "specificity")}))
            predicted.append(test[["image_id", "lesion_id", "label"]].assign(
                model=name, condition=condition, prob_mel=p))
    pd.concat(predicted).to_csv(OUT / "predictions.csv", index=False, float_format="%.16g")
    pd.DataFrame(summary).to_csv(OUT / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
