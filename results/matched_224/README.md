# HAM10000 comparison at 224 × 224

Both SmolVLM configurations were fine-tuned from the same pretrained revision on a Colab T4 for five epochs. The comparison uses the saved 224-pixel CNN and pretrained PanDerm probe. The four models share the same lesion-grouped split (5,474 training, 1,171 validation and 1,173 test images). Every test image ID, lesion ID and label matched across all four prediction files.

| Model | AUROC | Average precision | Macro-F1 | Accuracy | Melanoma recall | Nevus specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 0.9125 | 0.6363 | 0.7636 | 0.8738 | 0.6667 | 0.9085 |
| PanDerm pretrained probe | 0.9534 | 0.7853 | 0.8549 | 0.9258 | 0.7917 | 0.9483 |
| SmolVLM LoRA | 0.8600 | 0.4981 | 0.7229 | 0.8423 | 0.6488 | 0.8746 |
| SmolVLM last two blocks | 0.7881 | 0.3766 | 0.6474 | 0.8295 | 0.3869 | 0.9035 |

Each evaluation image was resized on its short side to 256 pixels and center-cropped to 224 × 224. Each model retained its usual channel normalization. The CNN also uses random cropping and flips during training. SmolVLM kept its 0.5 melanoma threshold. The CNN and PanDerm used their saved validation-selected thresholds. AUROC and average precision use continuous scores.

The SmolVLM vision encoder consumed 224 × 224 RGB tensors. The resulting 14 × 14 patch features were zero-padded on the bottom and right to 16 × 16 before grouping them into 16 language-model image tokens. A pre-training check compared two processed inputs against the reference torchvision crop and checked the encoder and connector shapes.

## Comparison with the earlier SmolVLM runs

| Training method | 512 px AUROC | 224 px AUROC | 512 px average precision | 224 px average precision | Selected 224 px epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolVLM LoRA | 0.8854 | 0.8600 | 0.5231 | 0.4981 | 4 |
| SmolVLM last two blocks | 0.8957 | 0.7881 | 0.5810 | 0.3766 | 5 |

The earlier 512-pixel runs used the full image and 64 image tokens. The comparison with 224 pixels includes changes in field of view and tokenization as well as input resolution. Each setting has one training seed.

Reproduce either SmolVLM run from the project root with the HAM10000 images installed.

```sh
uv run --extra vlm python src/smolvlm.py train --image-size 224 --lora-rank 8 --lr 1e-4
uv run --extra vlm python src/smolvlm.py train --image-size 224 --unfreeze-last 2 --lr 1e-5
```

[LoRA test predictions](../smolvlm_lora_224/test_predictions.csv) · [Last-two-block test predictions](../smolvlm_last2_224/test_predictions.csv) · [CNN test predictions](../cnn/224/trained_test_predictions.csv) · [PanDerm test predictions](../panderm/pretrained/probe_test_predictions.csv)
