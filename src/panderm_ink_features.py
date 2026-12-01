"""Cache both frozen PanDerm views in the canonical shortcut cohort's row order."""
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import DATA_DIR, Images, RESULTS_DIR, load_split, pick_device
from panderm import CHECKPOINT, TRANSFORM, load_panderm
from panderm_ink_shortcut import InkedImages

COHORT = RESULTS_DIR / "matched_224_ink/cohort.csv"
CACHE = DATA_DIR / "matched_224_ink/panderm/paired_features.npz"


@torch.inference_mode()
def main():
    rows = pd.read_csv(COHORT)
    keys = ["image_id", "lesion_id", "dx", "label", "split"]
    rows = rows.merge(load_split(), on=keys, how="left", validate="one_to_one")
    if rows.path.isna().any():
        raise ValueError("Missing matched image")
    with CHECKPOINT.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != "23405e92f853c6f7ac9da80ccf4cfde84d4feb22cd9d7b98c7e850e3875554b2":
        raise ValueError("Pretrained encoder differs from the matched experiment")
    device = pick_device()
    encoder = load_panderm().to(device)
    features = {}
    for view, dataset in (("clean", Images(rows.path, rows.label, TRANSFORM)), ("ink", InkedImages(rows))):
        batches = DataLoader(dataset, batch_size=16, num_workers=2)
        vectors = []
        for batch in tqdm(batches, desc=view, mininterval=15):
            pixels = batch[0] if view == "clean" else batch
            vectors.append(encoder.forward_features(pixels.to(device), is_train=False).cpu())
        features[view] = torch.cat(vectors).numpy()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **features, image_id=rows.image_id.to_numpy(dtype=str),
             cohort_sha256=hashlib.sha256(COHORT.read_bytes()).hexdigest(), checkpoint_sha256=digest)


if __name__ == "__main__":
    main()
