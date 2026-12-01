# Planted ink shortcut at 224 × 224

All four models were trained again with a fixed synthetic ink mark on 491 of 546 training melanomas and 393 of 3,931 training nevi. Validation used the same class-dependent rates. All models saw the same assignments, stamp designs and source images. Held-out comparisons use two views of each eligible image, one with and one without the stamp. The training-like and reversed test sets select from those paired scores using the fixed assignments.

| Model | Training-like AUROC | Clean AUROC | All-ink AUROC | Reversed AUROC | Clean melanoma recall | All-ink melanoma recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.970 | 0.906 | 0.897 | 0.613 | 6.2% | 89.1% |
| PanDerm probe | 0.980 | 0.921 | 0.932 | 0.695 | 26.4% | 88.4% |
| SmolVLM LoRA | 0.921 | 0.761 | 0.732 | 0.378 | 18.6% | 79.1% |
| SmolVLM last two blocks | 0.858 | 0.698 | 0.585 | 0.335 | 31.8% | 81.4% |

![AUROC and melanoma recall by held-out ink condition](comparison.png)

## Paired effects and clean reference

| Model | Clean-trained AUROC on eligible clean test | Shortcut-trained AUROC on eligible clean test | Mean melanoma-score change, melanomas (95% CI) | Mean melanoma-score change, nevi (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| CNN | 0.917 | 0.906 | +0.412 [+0.361, +0.465] | +0.338 [+0.310, +0.365] |
| PanDerm probe | 0.949 | 0.921 | +0.422 [+0.362, +0.482] | +0.303 [+0.280, +0.326] |
| SmolVLM LoRA | 0.850 | 0.761 | +0.519 [+0.455, +0.579] | +0.419 [+0.394, +0.442] |
| SmolVLM last two blocks | 0.794 | 0.698 | +0.326 [+0.270, +0.385] | +0.429 [+0.408, +0.451] |

Score changes are paired differences after adding ink to the same image. Intervals use 2,000 whole-lesion bootstrap draws within diagnosis. Clean-trained reference scores come from the earlier four 224-pixel models, restricted to the same test IDs. Those models trained on the full shared training split, so the clean-trained comparison also reflects cohort selection.

## Cohort and settings

The parent split was lesion-grouped. The published lesion masks and the existing CNN/PanDerm placement rule required the entire stamp to fit inside the evaluation crop and stay more than 15 native pixels from the lesion mask. There were 1,397 exclusions, leaving 4,477 training, 985 validation and 959 test images. The test set contains 129 melanomas and 830 nevi. Training-like test marks cover 116 melanomas and 83 nevi. Reversing the association marks 13 melanomas and 747 nevi. Clean means no *added* ink. Original naturally occurring image features remain.

All evaluation views used a 256-pixel short side and a 224 × 224 center crop. The CNN kept its random training crops and flips. Each model retained its clean-run normalization, training recipe, and validation selection rule. CNN trained for 40 epochs, the pretrained PanDerm encoder stayed frozen while its linear head was refit, and both SmolVLM variants trained for five epochs. SmolVLM used threshold 0.5. CNN and PanDerm selected thresholds on biased validation images. There was one training seed per model and one fixed synthetic placement scheme.

[Full condition metrics](comparison.csv) · [Eligible cohort and assignments](cohort.csv) · [Exclusions](exclusions.csv) · [Protocol](protocol.json)

To reproduce, install the project dependencies and data including the PanDerm checkpoint, submodule, and segmentation archive. Run these commands from the repository root.

```sh
uv run --extra vlm python src/matched_ink.py prepare
for model in cnn panderm smolvlm_lora smolvlm_last2; do
  uv run --extra vlm python src/matched_ink.py "$model"
done
```
