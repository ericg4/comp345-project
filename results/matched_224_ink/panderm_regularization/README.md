# Regularizing the PanDerm probe against synthetic ink

The original and tenfold-weight-decay probes both lost about 0.29 AUROC when the training-like ink association was reversed. Penalizing the change in melanoma log odds between the same training image with and without ink reduced that loss to 0.139 under the original validation rule and 0.011 under robustness-based validation.

| Frozen PanDerm probe | Training-like AUROC | No added ink AUROC | All inked AUROC | Reversed ink AUROC | Melanoma recall, no added ink → all inked | Mean absolute probability change after adding ink |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, weight decay 0.0001 | 0.980 | 0.921 | 0.932 | 0.695 | 26.4% → 88.4% | 0.319 |
| Stronger weight decay, 0.001 | 0.980 | 0.922 | 0.932 | 0.694 | 26.4% → 88.4% | 0.321 |
| Paired penalty 0.01, original validation rule | 0.979 | 0.937 | 0.942 | 0.840 | 34.9% → 81.4% | 0.174 |
| Paired penalty 1.0, worst-case validation AUROC | 0.950 | 0.944 | 0.943 | 0.938 | 64.3% → 69.0% | 0.024 |

Compared with the original probe, the two paired penalties improved reversed-ink AUROC by 0.145 (paired 95% interval 0.124 to 0.169) and 0.243 (0.201 to 0.288). Intervals use 2,000 paired bootstrap draws, resampling whole lesions within each diagnosis. They quantify test-cohort uncertainty conditional on the fitted probes. Each probe used one training seed and one synthetic ink scheme.

## Training and selection

The run used a Colab L4 to extract frozen features for both views of all 6,421 eligible images. The regenerated manifest matched the original checksum, including all image IDs, splits, stamp placements and assignments. Training used 4,477 images, validation 985, and all four test conditions used the same 959 images (129 melanoma and 830 nevus). The same 224 × 224 center crop, encoder weights and normalization were used throughout. The saved original probe reproduced its previous probabilities within 0.000005, and the control refit reproduced its epoch, threshold and test AUROCs.

The supervised loss used only the training-like assigned view with the original 90/10 bias. All fits retained train-feature standardization, the original class weighting, SGD with momentum 0.9, learning rate 0.001, batch size 64, seed 0 and 100 epochs. The ordinary weight-decay grid was 0.001, 0.01, 0.03, 0.1, 0.3 and 1. The paired fits kept weight decay at 0.0001 and added a penalty of 0.01, 0.1 or 1 times the mean squared change in melanoma-vs-nevus log odds across the two views. This provides extra training information about the synthetic intervention.

For every candidate, training-like validation macro-F1 selected the epoch and decision threshold, as in the original experiment. Two rules then selected a penalty strength within each family, using either that macro-F1 or the minimum validation AUROC across the four ink conditions. Both rules selected 0.001 for ordinary weight decay. All selections preceded scoring the test images. The test split had already been used to analyze the earlier models.

[Validation grid](validation.csv) · [Test metrics](metrics.csv) · [Per-image predictions](predictions.csv) · [Paired AUROC differences](paired_auroc.csv) · [Paired ink effects](ink_effect.csv)

With project data and the canonical matched cohort in place, run the following commands from the repository root.

```sh
uv run python src/panderm_ink_features.py
uv run python src/panderm_ink_regularization.py
```

The trainer saves the selected linear heads, training means and standard deviations under `data/matched_224_ink/panderm/regularization/`.
