# SmolVLM checkpoints at 224 × 224

These four checkpoints reproduce the model configurations used in the [clean comparison](../../results/matched_224/) and [synthetic ink comparison](../../results/matched_224_ink/). In the 90/10 runs, 90% of training melanomas and 10% of training nevi received synthetic ink.

| Training images | LoRA adapter | Last two decoder blocks |
| --- | --- | --- |
| Clean | [clean/lora](clean/lora/) | [clean/last-two-blocks](clean/last-two-blocks/) |
| 90/10 synthetic ink | [ink-90-10/lora](ink-90-10/lora/) | [ink-90-10/last-two-blocks](ink-90-10/last-two-blocks/) |

Each directory includes its trained weights, run configuration, and processor. The prediction script loads the frozen parameters from `HuggingFaceTB/SmolVLM-500M-Instruct` at the revision pinned in [src/smolvlm.py](../../src/smolvlm.py).

Run from the repository root, substituting any checkpoint directory from the table.

```sh
uv run --extra vlm python src/smolvlm.py predict checkpoints/smolvlm-224/clean/lora demo/images/ISIC_0033405.jpg
```
