"""The report's main table: every model on the same test sets, people and reference letters.

All rows come from the per-writer results of scripts/evaluate_baselines.py and
scripts/evaluate_gan.py, restricted to k = 5 reference letters and trial 0 (the same 5 letters
of the same person for every model; diffusion was only run for trial 0 because it is slow).

  mean ± 95% interval   over the people of a test set (1.96 x standard error)
  paired differences    model A - model B on exactly the same people and letters, so the
                        differences between people cancel out (a fairer test than comparing means)

Output: outputs/results/final_comparison.csv, final_differences.csv (+ printed tables) and
outputs/figures/final_comparison.png: small multiples (rows = metric, columns = test set), one
labelled row per model, dot = mean, line = 95% interval. Baselines are gray; the three app
models use the first three categorical colours (validated together for colour-vision
deficiency); the model names on the axis carry identity, so colour is never needed to read it.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("outputs/results")
FIGURE = Path("outputs/figures/final_comparison.png")
COLOURS = {"Mean glyph": "#9a9a9a", "Nearest font": "#6f6f6f", "GAN": "#257de0",
           "GAN + clean (app)": "#f47230", "Diffusion + clean (app versions)": "#00b894",
           "App: neat GAN + tidy + quality check": "#f47230",  # the app builds on GAN + clean: same hue, diamond marker
           "App + clearer style (one click)": "#f47230"}  # ... and its offered alternative: square marker
MARKERS = {"App: neat GAN + tidy + quality check": "D", "App + clearer style (one click)": "s"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = ["legible", "legible_merged", "style_top1", "style_pct", "l1", "iou", "ssim"]
MODELS = {  # file -> {name in the file: name in the report}
    "baselines.csv": {"Mean glyph": "Mean glyph", "Nearest font": "Nearest font"},
    "gan_style.csv": {"GAN style 15k": "GAN"},
    "gan_style_clean.csv": {"GAN style 15k + clean": "GAN + clean (app)"},
    "gan_style_clean_drawn.csv": {"GAN style 15k + clean": "GAN + clean (app)"},
    "diffusion_large_g5_clean.csv": {"Diffusion large 30k (g 5, 25 steps) + clean": "Diffusion + clean (app versions)"},
    "diffusion_large_g5_clean_drawn.csv": {"Diffusion large 30k (g 5, 25 steps) + clean": "Diffusion + clean (app versions)"},
}
# The app as a whole: GAN + clean, with the quality check swapping unreadable letters for one of the
# diffusion versions (scripts/evaluate_studio.py --set drawn; same people and reference letters as trial 0)
APP = "App: neat GAN + tidy + quality check"
# ... with the clearer style the app offers when full style leaves many AI letters hard to read
# (Studio.suggest_strength; taken for every person it is offered to, the others are unchanged)
CLEARER = "App + clearer style (one click)"
STUDIO = {"studio_drawn.csv": ("drawn (ours)", {"gan + audit": APP, "suggested strength + audit": CLEARER})}
PAIRS = [("GAN + clean (app)", "Diffusion + clean (app versions)"), ("GAN", "Nearest font"),
         ("GAN + clean (app)", "GAN"), ("Diffusion + clean (app versions)", "Nearest font"),
         (APP, "GAN + clean (app)"), (APP, "Nearest font"), (CLEARER, APP), (CLEARER, "Nearest font")]


def load() -> pd.DataFrame:
    frames = []
    for file, names in MODELS.items():
        path = RESULTS / file
        if not path.exists():
            print(f"(not yet available: {file})")
            continue
        df = pd.read_csv(path)
        df = df[(df.k == 5) & (df.trial == 0) & df.model.isin(names)]
        frames.append(df.assign(model=df.model.map(names)))
    for file, (test_set, names) in STUDIO.items():
        path = RESULTS / file
        if not path.exists():
            print(f"(not yet available: {file})")
            continue
        df = pd.read_csv(path)
        df = df[df.variant.isin(names)]
        frames.append(df.assign(model=df.variant.map(names), test_set=test_set, k=5, trial=0))
    return pd.concat(frames, ignore_index=True)


def figure(table: pd.DataFrame, order: list):
    sets = [s for s in ["NIST (high school)", "drawn (ours)", "fonts (held out)"] if s in set(table.test_set)]
    metrics = [("legible", "Legible", None), ("style_pct", "Style match", 0.5)]
    fig, axes = plt.subplots(len(metrics), len(sets), figsize=(4.2 * len(sets), 1.6 + 0.5 * len(order) * len(metrics)),
                             sharey=True, squeeze=False)
    for r, (metric, name, chance) in enumerate(metrics):
        lo = min(table[metric] - table[f"{metric}_ci"]) - 0.02
        hi = min(1.0, max(table[metric] + table[f"{metric}_ci"]) + 0.02)
        for c, test_set in enumerate(sets):
            ax = axes[r][c]
            g = table[table.test_set == test_set].set_index("model")
            for y, model in enumerate(order):
                if model in g.index:
                    v, ci = g.loc[model, metric], g.loc[model, f"{metric}_ci"]
                    ax.plot([v - ci, v + ci], [y, y], color=COLOURS[model], lw=2, solid_capstyle="round", zorder=2)
                    ax.plot(v, y, MARKERS.get(model, "o"), ms=8, color=COLOURS[model], mec="white", mew=2, zorder=3)
            if chance is not None:
                ax.axvline(chance, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
                ax.text(chance, -0.75, " chance", color=MUTED, fontsize=8, va="bottom")
            ax.set_xlim(lo, hi)
            ax.set_ylim(len(order) - 0.5, -0.9)  # first model on top
            ax.set_yticks(range(len(order)), order)
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            for side in ["top", "right", "left"]:
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(colors=MUTED, length=0, labelsize=9)
            for label in ax.get_yticklabels():
                label.set_color(TEXT)
            ax.set_title(f"{name} | {test_set} (n = {int(g.people.max())})", fontsize=10, color=TEXT, loc="left")
    fig.suptitle("Few-shot generation from 5 handwritten letters (mean and 95% interval)", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.text(0.01, 0.93, "Legible: the character classifier reads the intended character.   "
             "Style match: percentile of the true writer among all writers of the test set (0.5 = chance).",
             fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200, facecolor="white")
    print(f"\n{FIGURE}")


def main():
    df = load()
    order = [m for names in MODELS.values() for m in names.values()] + [APP, CLEARER]
    order = list(dict.fromkeys(m for m in order if m in set(df.model)))
    rows = []
    for (test_set, model), g in df.groupby(["test_set", "model"]):
        row = {"test_set": test_set, "model": model, "people": len(g)}
        for m in METRICS:
            row[m] = g[m].mean()
            row[f"{m}_ci"] = 1.96 * g[m].std(ddof=1) / np.sqrt(len(g))
        rows.append(row)
    table = pd.DataFrame(rows)
    table["order"] = table.model.map(order.index)
    table = table.sort_values(["test_set", "order"]).drop(columns="order")
    table.to_csv(RESULTS / "final_comparison.csv", index=False)
    figure(table, order)

    pd.set_option("display.width", 200)
    for test_set, g in table.groupby("test_set", sort=False):
        shown = g.set_index("model")
        cells = {m: [f"{v:.3f} ± {c:.3f}" for v, c in zip(shown[m], shown[f"{m}_ci"])] for m in ["legible", "style_pct", "l1"]}
        print(f"\n{test_set}  (k = 5, trial 0, n = {int(shown.people.max())})")
        print(pd.DataFrame(cells, index=shown.index).to_string())

    diffs = []
    for a, b in PAIRS:
        for test_set in sorted(df.test_set.unique()):
            x = df[(df.model == a) & (df.test_set == test_set)].set_index("writer")
            y = df[(df.model == b) & (df.test_set == test_set)].set_index("writer")
            both = x.index.intersection(y.index)
            if len(both) < 2:
                continue
            for m in ["legible", "style_pct", "l1"]:
                d = x.loc[both, m] - y.loc[both, m]
                diffs.append({"a": a, "b": b, "test_set": test_set, "metric": m, "people": len(both),
                              "difference": d.mean(), "ci": 1.96 * d.std(ddof=1) / np.sqrt(len(both)),
                              "a_better_share": float((d > 0).mean() if m != "l1" else (d < 0).mean())})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(RESULTS / "final_differences.csv", index=False)
    if len(diffs):
        print("\nPaired differences (A - B, same people and letters; l1: lower is better):")
        for _, r in diffs.iterrows():
            sig = "" if abs(r.difference) > r.ci else "  (not significant)"
            print(f"  {r.a} - {r.b} | {r.test_set:19s} {r.metric:9s} {r.difference:+.3f} ± {r.ci:.3f}{sig}")


if __name__ == "__main__":
    sys.exit(main())
