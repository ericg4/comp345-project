"""Fine-tune SmolVLM-500M on nevus vs. melanoma, or predict with a saved checkpoint.

    uv sync --extra vlm
    uv run python src/smolvlm.py train --epochs 5          # CUDA GPU required
    uv run python src/smolvlm.py train --unfreeze-last 2 --lr 1e-5
    uv run python src/smolvlm.py train --image-size 512    # earlier full-image protocol
    uv run python src/smolvlm.py predict data/smolvlm_lora_224 image.jpg

The prompt asks for "A" (nevus) or "B" (melanoma), and the score is the softmax over
those two tokens from the frozen vocabulary head. Train LoRA adapters (default)
or the final N language decoder blocks. Validation average precision selects the
epoch. Test predictions use a threshold of 0.5.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import CLASSES, DATA_DIR, RESULTS_DIR, SPLIT_CSV, load_split, metrics, pick_device

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
MODEL_REVISION = "753c1752602b5e739af7a7fa6947a635051897a3"
PROMPT_TEXT = "Classify this skin lesion. A: nevus. B: melanoma. Answer only A or B."
NATIVE_IMAGE_SIZE = 512
STANDARD_IMAGE_SIZE = 224


def last_blocks(model, count):
    layers = model.model.text_model.layers
    if not 1 <= count <= len(layers):
        raise ValueError(f"--unfreeze-last must be between 1 and {len(layers)}")
    return layers[-count:]


def configure_resolution(model, processor, image_size):
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": image_size}
    processor.image_processor.max_image_size = {"longest_edge": image_size}
    if image_size == NATIVE_IMAGE_SIZE:
        return

    patch_size = model.config.vision_config.patch_size
    group = model.config.scale_factor
    if image_size % patch_size:
        raise ValueError("The image side must contain whole vision patches")
    side = image_size // patch_size
    pad = -side % group
    if pad:
        # The vision encoder sees the real crop. Complete partial groups only at the connector.
        def pad_patch_grid(module, inputs):
            features, = inputs
            batch, patches, channels = features.shape
            if patches != side * side:
                raise ValueError(f"Expected {side} × {side} encoded patches, got {patches}")
            grid = features.reshape(batch, side, side, channels)
            return (F.pad(grid, (0, 0, 0, pad, 0, pad)).flatten(1, 2),)

        model.model.connector.register_forward_pre_hook(pad_patch_grid)
    model.model.image_seq_len = processor.image_seq_len = ((side + pad) // group) ** 2


def read_image(path, image_size):
    """An RGB image from a path, or an already-loaded PIL image, in the evaluation field of view."""
    if isinstance(path, Image.Image):
        image = path
    else:
        with Image.open(path) as source:
            image = source.convert("RGB")
    if image_size == STANDARD_IMAGE_SIZE:
        from torchvision.transforms.functional import center_crop, resize
        # Same evaluation field of view as src/cnn.py and src/panderm.py.
        image = center_crop(resize(image, 256), 224)
    return image


def load_model(rank, unfreeze_last=None, image_size=STANDARD_IMAGE_SIZE):
    from transformers import AutoProcessor, Idefics3ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    processor.tokenizer.padding_side = "left"
    prompt = processor.apply_chat_template([
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT_TEXT}]},
    ], add_generation_prompt=True)
    answer_ids = [processor.tokenizer.encode(a, add_special_tokens=False)[0] for a in ("A", "B")]

    model = Idefics3ForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.float32,
                                                             attn_implementation="sdpa")
    model.config.use_cache = False
    configure_resolution(model, processor, image_size)
    if unfreeze_last is not None:
        model.requires_grad_(False)
        last_blocks(model, unfreeze_last).requires_grad_(True)
        return model, processor, prompt, answer_ids

    from peft import LoraConfig, get_peft_model
    targets = [name for name, layer in model.named_modules()
               if name.startswith("model.text_model.") and name.endswith(("q_proj", "v_proj"))
               and isinstance(layer, torch.nn.Linear)]
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                             target_modules=targets, bias="none"))
    model.get_base_model().model.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    return model, processor, prompt, answer_ids


def next_token_logits(model, inputs, device):
    inputs = {key: value.to(device) for key, value in inputs.items()}
    # Left padding puts the final prompt token last for every example.
    position_ids = (inputs["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
    return model(**inputs, position_ids=position_ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def make_loader(rows, processor, prompt, batch_size, shuffle=False, image_size=STANDARD_IMAGE_SIZE):
    def collate(batch):
        images = [[read_image(path, image_size)] for path, _ in batch]
        inputs = processor(text=[prompt] * len(batch), images=images, padding=True, return_tensors="pt")
        if inputs["pixel_values"].shape[-2:] != (image_size, image_size):
            raise ValueError(f"Unexpected processor output size: {inputs['pixel_values'].shape}")
        return inputs, torch.tensor([label for _, label in batch])

    return DataLoader(list(zip(rows["path"], rows["label"])), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate)


@torch.inference_mode()
def predict_probs(model, loader, answer_ids, device, dtype):
    model.eval()
    probs = []
    for inputs, _ in tqdm(loader, desc="Evaluate"):
        # dtype=None runs in full precision (CPU and Apple MPS).
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = next_token_logits(model, inputs, device)
        probs.append(logits[:, answer_ids].softmax(-1).cpu().numpy())
    return np.concatenate(probs)


def evaluate(labels, probs):
    result = metrics(labels, probs)
    result["accuracy"] = float(accuracy_score(labels, probs[:, 1] >= 0.5))
    result["average_precision"] = float(average_precision_score(labels, probs[:, 1]))
    return result


def train(args, *, split=None, split_csv=SPLIT_CSV, output_name=None, dtype=None):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    name = "smolvlm_lora" if args.unfreeze_last is None else f"smolvlm_last{args.unfreeze_last}"
    if args.image_size != NATIVE_IMAGE_SIZE:
        name += f"_{args.image_size}"
    results, model_dir = RESULTS_DIR / (output_name or name), DATA_DIR / (output_name or name)
    results.mkdir(parents=True, exist_ok=True)

    if split is None:
        split = load_split()
    if not split.image_id.is_unique or split.lesion_id.isna().any() or (split.groupby("lesion_id").split.nunique() != 1).any():
        raise ValueError("Expected unique images and lesion-disjoint splits")
    model, processor, prompt, token_ids = load_model(args.lora_rank, args.unfreeze_last, args.image_size)
    model = model.to(device)
    answer_ids = torch.tensor(token_ids, device=device)
    loaders = {name: make_loader(split[split.split == name], processor, prompt, args.batch_size,
                                 name == "train", args.image_size)
               for name in ("train", "val", "test")}
    counts = np.bincount(split[split.split == "train"].label, minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    config = {**vars(args), "split_csv": str(split_csv.relative_to(DATA_DIR.parent)),
              "split_sha256": hashlib.sha256(split_csv.read_bytes()).hexdigest(),
              "split_counts": split["split"].value_counts().to_dict(),
              "image_tokens": processor.image_seq_len, "do_image_splitting": processor.image_processor.do_image_splitting,
              "model_id": MODEL_ID, "base_model_revision": MODEL_REVISION, "prompt": prompt,
              "answer_token_ids": token_ids, "trainable_parameters": sum(
                  p.numel() for p in model.parameters() if p.requires_grad),
              "total_parameters": sum(p.numel() for p in model.parameters()),
              "gpu": torch.cuda.get_device_name(), "amp_dtype": str(dtype)}
    config.pop("func", None)
    if args.unfreeze_last is not None:
        config.pop("lora_rank")
        config["trainable_parameter_names"] = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Training {config['trainable_parameters']:,} of {config['total_parameters']:,} parameters")
    processor.save_pretrained(model_dir / "processor")
    (model_dir / "config.json").write_text(json.dumps(config, indent=2))
    (results / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for step, (inputs, labels) in enumerate(tqdm(loaders["train"], desc=f"Epoch {epoch}")):
            labels = labels.to(device)
            with torch.autocast("cuda", dtype=dtype):
                logits = next_token_logits(model, inputs, device)
                losses = F.cross_entropy(logits, answer_ids[labels], reduction="none") * weights[labels]
            window_start = (step // args.accumulation) * args.accumulation * args.batch_size
            window_size = min(args.accumulation * args.batch_size, len(loaders["train"].dataset) - window_start)
            scaler.scale(losses.sum() / window_size).backward()
            total += losses.detach().sum().item()
            if (step + 1) % args.accumulation == 0 or step + 1 == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        val = evaluate(split[split.split == "val"].label.to_numpy(),
                       predict_probs(model, loaders["val"], answer_ids, device, dtype))
        history.append({"epoch": epoch, "train_loss": total / len(loaders["train"].dataset), **val})
        print(json.dumps(history[-1]))
        (results / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if best is None or val["average_precision"] > best["average_precision"]:
            best = history[-1]
            if args.unfreeze_last is None:
                model.save_pretrained(model_dir / "best_adapter")
            else:
                from safetensors.torch import save_file
                state = last_blocks(model, args.unfreeze_last).state_dict()
                save_file({k: v.cpu() for k, v in state.items()}, str(model_dir / "best_blocks.safetensors"))

    from safetensors.torch import load_file
    if args.unfreeze_last is None:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, load_file(str(model_dir / "best_adapter" / "adapter_model.safetensors")))
    else:
        last_blocks(model, args.unfreeze_last).load_state_dict(load_file(str(model_dir / "best_blocks.safetensors")))
    test_rows = split[split.split == "test"]
    test_probs = predict_probs(model, loaders["test"], answer_ids, device, dtype)
    test = evaluate(test_rows.label.to_numpy(), test_probs)
    (results / "test_metrics.json").write_text(json.dumps({"best_epoch": best["epoch"], **test}, indent=2) + "\n")
    test_rows[["image_id", "lesion_id", "label"]].assign(
        prob_mel=test_probs[:, 1], pred=(test_probs[:, 1] >= 0.5).astype(int),
    ).to_csv(results / "test_predictions.csv", index=False)
    print(f"Best epoch {best['epoch']}; test: {json.dumps(test)}")
    return model, processor, prompt, answer_ids, device, dtype


def load_checkpoint(model_dir):
    """(model, processor, config, device) from a folder written by train: LoRA adapter or last blocks."""
    from transformers import AutoProcessor, Idefics3ForConditionalGeneration

    config = json.loads((model_dir / "config.json").read_text())
    device = torch.device(pick_device())
    processor = AutoProcessor.from_pretrained(model_dir / "processor")
    processor.tokenizer.padding_side = "left"
    revision = config.get("base_model_revision", MODEL_REVISION if config["model_id"] == MODEL_ID else None)
    base = Idefics3ForConditionalGeneration.from_pretrained(
        config["model_id"], revision=revision, torch_dtype=torch.float32, attn_implementation="sdpa")
    base.config.use_cache = False
    configure_resolution(base, processor, config.get("image_size", NATIVE_IMAGE_SIZE))
    if config.get("unfreeze_last") is None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, model_dir / "best_adapter")
    else:
        from safetensors.torch import load_file
        model = base
        last_blocks(model, config["unfreeze_last"]).load_state_dict(
            load_file(str(model_dir / "best_blocks.safetensors")))
    return model.to(device).eval(), processor, config, device


@torch.inference_mode()
def predict(args):
    model, processor, config, device = load_checkpoint(args.model_dir)
    image_size = config.get("image_size", NATIVE_IMAGE_SIZE)
    for path in args.images:
        inputs = processor(text=config["prompt"], images=[read_image(path, image_size)], return_tensors="pt")
        score = next_token_logits(model, inputs, device)[:, config["answer_token_ids"]].softmax(-1)[0, 1].item()
        print(f"{path}: {CLASSES[int(score >= 0.5)]} (melanoma score {score:.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--image-size", type=int, choices=(STANDARD_IMAGE_SIZE, NATIVE_IMAGE_SIZE),
                              default=STANDARD_IMAGE_SIZE)
    train_parser.add_argument("--accumulation", type=int, default=2)
    tuning = train_parser.add_mutually_exclusive_group()
    tuning.add_argument("--lora-rank", type=int, default=8)
    tuning.add_argument("--unfreeze-last", type=int, metavar="N", help="Train the last N language decoder blocks")
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.set_defaults(func=train)
    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("model_dir", type=Path, help="Folder with the saved checkpoint, config and processor")
    predict_parser.add_argument("images", nargs="+", type=Path)
    predict_parser.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
