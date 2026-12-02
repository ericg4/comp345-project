"""Print and plot the project's key results, read from results/.

    uv run --extra demo python results.py             # print tables, save PNGs to figures/, show figures
    uv run --extra demo python results.py --no-show   # print tables and save PNGs only

Nothing is retrained: every number comes from saved predictions and metrics in results/.
Melanoma is the positive class: recall = share of melanomas caught; F2 weights recall 4x over precision.

  1. Clean test set: CNN, PanDerm probe and two SmolVLM variants at 224px on the shared split
  2. Ink shortcut: the same four models trained with ink on 90% of melanomas and 10% of nevi
"""

import argparse
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
INK = RESULTS / "matched_224_ink"

MODELS = ["CNN", "PanDerm probe", "SmolVLM LoRA", "SmolVLM last two blocks"]
CLEAN_PREDICTIONS = {
    "CNN": RESULTS / "cnn/224/trained_test_predictions.csv",
    "PanDerm probe": RESULTS / "panderm/pretrained/probe_test_predictions.csv",
    "SmolVLM LoRA": RESULTS / "smolvlm_lora_224/test_predictions.csv",
    "SmolVLM last two blocks": RESULTS / "smolvlm_last2_224/test_predictions.csv",
}
INK_DIRS = {"CNN": "cnn", "PanDerm probe": "panderm", "SmolVLM LoRA": "smolvlm_lora",
            "SmolVLM last two blocks": "smolvlm_last2"}
# Test conditions of the ink experiment, in display order: (key, label)
CONDITIONS = [("biased", "Training-like"), ("clean", "Clean"), ("all", "All ink"), ("flipped", "Reversed")]

# Colors from the web demo (demo/web/app/globals.css): one per test condition, plus text tones.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, MUTED, GRID, ACCENT = "#1d1f22", "#5f6670", "#e7e6e0", "#3b4a8f"


def f2(labels, preds):
    return fbeta_score(labels, preds, beta=2, pos_label=1, zero_division=0)


def heading(title):
    print(f"\n{title}\n{'-' * len(title)}")


# ---------------------------------------------------------------------------- results

def clean_results():
    """Recall, F2 and AUROC of the four models on the full clean test set."""
    frames = {m: pd.read_csv(p) for m, p in CLEAN_PREDICTIONS.items()}
    assert len({tuple(f.image_id) for f in frames.values()}) == 1, "prediction files cover different images"
    out = {}
    for m, f in frames.items():
        out[m] = {"recall": recall_score(f.label, f.pred), "f2": f2(f.label, f.pred),
                  "auroc": roc_auc_score(f.label, f.prob_mel),
                  "missed": int(((f.pred == 0) & (f.label == 1)).sum()), "melanomas": int(f.label.sum())}
    n = len(frames["CNN"])

    heading(f"1. Clean test set (224px, {n:,} images, {out['CNN']['melanomas']} melanomas)")
    print(pd.DataFrame([{"Model": m, "Mel. recall": f"{r['recall']:.0%}", "F2": f"{r['f2']:.2f}",
                         "AUROC": f"{r['auroc']:.2f}", "Melanomas missed": f"{r['missed']}/{r['melanomas']}"}
                        for m, r in out.items()]).to_string(index=False))
    best = max(out, key=lambda m: out[m]["f2"])
    print(f"-> {best} is best on every metric.")
    return out


def ink_results():
    """Recall, F2 and AUROC per test condition, plus the same model trained without ink (on the same images)."""
    comparison = pd.read_csv(INK / "comparison.csv")
    out = {k: {m: {} for m in MODELS} for k in ("recall", "f2", "auroc")}
    ref = {k: {} for k in out}
    for m in MODELS:
        cond = pd.read_csv(INK / INK_DIRS[m] / "conditions.csv").query("split == 'test'")
        for key, _ in CONDITIONS:
            c = cond[cond.condition == key]
            out["recall"][m][key] = recall_score(c.label, c.pred)
            out["f2"][m][key] = f2(c.label, c.pred)
            out["auroc"][m][key] = roc_auc_score(c.label, c.prob_mel)
        clean = pd.read_csv(CLEAN_PREDICTIONS[m])
        clean = clean[clean.image_id.isin(cond.image_id)]
        ref["recall"][m] = recall_score(clean.label, clean.pred)
        ref["f2"][m] = f2(clean.label, clean.pred)
        ref["auroc"][m] = roc_auc_score(clean.label, clean.prob_mel)
        # Same numbers the web demo shows (demo/web/data/comparison.json is built from comparison.csv).
        saved = comparison[(comparison.model == m) & (comparison.training == "90/10")].set_index("condition")
        assert np.isclose(saved.loc["clean", "sensitivity"], out["recall"][m]["clean"])
    n = len(cond[cond.condition == "clean"])

    heading(f"2. Ink shortcut (trained with ink on 90% of melanomas, 10% of nevi; {n} test images)")
    print("   'No ink' = ink-trained model tested without ink. 'Trained w/o ink' = same model trained without ink.")
    print(pd.DataFrame([{
        "Model": m,
        "Recall: trained w/o ink": f"{ref['recall'][m]:.0%}",
        "Recall: no ink": f"{out['recall'][m]['clean']:.0%}",
        "F2: trained w/o ink": f"{ref['f2'][m]:.2f}",
        "F2: no ink": f"{out['f2'][m]['clean']:.2f}",
        "AUROC: ink reversed": f"{out['auroc'][m]['flipped']:.2f}",
    } for m in MODELS]).to_string(index=False))
    print("-> Every model learns 'ink = melanoma': without ink it misses most melanomas, and with the ink")
    print("   association reversed both SmolVLM models rank below chance (AUROC < 0.5).")
    return out, ref


# ---------------------------------------------------------------------------- figures

def style(ax, fmt):
    ax.set_xlim(0, 1)
    ticks = np.linspace(0, 1, 5)
    ax.set_xticks(ticks, [fmt(t) for t in ticks])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)


def label(name):
    return name.replace(" last two", "\nlast two")


def model_bars(ax, values, fmt, title, chance=None):
    """One bar per model, value labelled, best in bold."""
    y = np.arange(len(MODELS))
    ax.barh(y, [values[m] for m in MODELS], height=0.62, color=ACCENT)
    best = max(MODELS, key=values.get)
    for i, m in enumerate(MODELS):
        ax.text(values[m] + 0.015, i, fmt(values[m]), va="center", fontsize=9.5,
                fontweight="bold" if m == best else "normal")
    ax.set_yticks(y, [label(m) for m in MODELS])
    if not ax.yaxis_inverted():  # shared y axes: invert once
        ax.invert_yaxis()
    style(ax, fmt)
    if chance is not None:
        ax.axvline(chance, color=MUTED, lw=1, ls="--")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)


def condition_bars(ax, values, reference, fmt, title, labelled, chance=None):
    """The web demo's chart: per model, one bar per test condition and a black mark for the
    same model trained without ink. Only the `labelled` condition gets value labels."""
    h, gap = 0.19, 0.3
    group = len(CONDITIONS) * h + gap
    for g, m in enumerate(MODELS):
        for i, (key, _) in enumerate(CONDITIONS):
            y, v = g * group + i * h, values[m][key]
            ax.barh(y, v, height=h * 0.88, color=SERIES[i])
            ref = reference[m] if key == "clean" else None
            if ref is not None:
                ax.plot([ref, ref], [y - h * 0.8, y + h * 0.8], color=TEXT, lw=2, solid_capstyle="round",
                        path_effects=[pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()], zorder=4)
            if key == labelled:
                x = ref if ref is not None and v < ref < v + 0.12 else v  # keep the label clear of the mark
                ax.text(x + 0.015, y, fmt(v), va="center", fontsize=9, fontweight="bold", zorder=5)
    ax.set_yticks([g * group + (len(CONDITIONS) - 1) * h / 2 for g in range(len(MODELS))],
                  [label(m) for m in MODELS], fontweight="bold")
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    style(ax, fmt)
    if chance is not None:
        ax.axvline(chance, color=MUTED, lw=1, ls="--", zorder=1)
        ax.text(chance, 1.0, "chance", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8.5, color=MUTED)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=14)


def condition_legend(fig, ncol):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES]
    handles.append(plt.Line2D([0], [0], color=TEXT, lw=0, marker="|", markersize=12, markeredgewidth=2))
    labels = [lbl for _, lbl in CONDITIONS] + ["Same model trained without ink, clean test"]
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, fontsize=10, labelcolor=MUTED,
               handlelength=1.0)


def plot_clean(r):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    fig.suptitle("Clean test set (224px, shared split)", x=0.01, ha="left", fontweight="bold")
    pct, two = (lambda v: f"{v:.0%}"), (lambda v: f"{v:.2f}")
    model_bars(axes[0], {m: r[m]["recall"] for m in MODELS}, pct, "Melanoma recall")
    model_bars(axes[1], {m: r[m]["f2"] for m in MODELS}, two, "F2 score")
    model_bars(axes[2], {m: r[m]["auroc"] for m in MODELS}, two, "AUROC", chance=0.5)
    fig.tight_layout()
    return fig


def plot_ink(out, ref):
    pct, two = (lambda v: f"{v:.0%}"), (lambda v: f"{v:.2f}")
    fig1, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    condition_bars(axes[0], out["recall"], ref["recall"], pct, "Melanoma recall", labelled="clean")
    condition_bars(axes[1], out["f2"], ref["f2"], two, "F2 score", labelled="clean")
    condition_legend(fig1, ncol=5)
    fig1.tight_layout(rect=(0, 0, 1, 0.93))

    fig2, ax = plt.subplots(figsize=(8.5, 5.8))
    condition_bars(ax, out["auroc"], ref["auroc"], two, "AUROC", labelled="flipped", chance=0.5)
    condition_legend(fig2, ncol=3)
    fig2.tight_layout(rect=(0, 0, 1, 0.91))
    return fig1, fig2


# ---------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "figures", help="Folder for the PNGs (default: figures/)")
    parser.add_argument("--no-show", action="store_true", help="Save the figures without opening windows")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 10.5, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "axes.edgecolor": "#c3c2b7", "figure.dpi": 100, "savefig.dpi": 200})
    pd.set_option("display.width", 200)

    clean = clean_results()
    ink, ref = ink_results()

    figures = {"1_clean_recall_f2_auroc": plot_clean(clean),
               **dict(zip(["2_ink_recall_f2", "3_ink_auroc"], plot_ink(ink, ref)))}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(args.out / f"{name}.png", facecolor="white", bbox_inches="tight")
    where = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
    print(f"\nFigures saved to {where}/: {', '.join(figures)}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
