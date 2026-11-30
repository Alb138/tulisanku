"""The report's main table: every model on the same test sets, people and reference letters.

All rows come from the per-writer results of scripts/evaluate_baselines.py and
scripts/evaluate_gan.py, restricted to k = 5 reference letters and trial 0 (the same 5 letters
of the same person for every model; diffusion was only run for trial 0 because it is slow).

  mean ± 95% interval   over the people of a test set (1.96 x standard error)
  paired differences    model A - model B on exactly the same people and letters, so the
                        differences between people cancel out (a fairer test than comparing means)

Output: outputs/results/final_comparison.csv, final_differences.csv (+ printed tables).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("outputs/results")
METRICS = ["legible", "legible_merged", "style_top1", "style_pct", "l1", "iou", "ssim"]
MODELS = {  # file -> {name in the file: name in the report}
    "baselines.csv": {"Mean glyph": "Mean glyph", "Nearest font": "Nearest font"},
    "gan_style.csv": {"GAN style 15k": "GAN"},
    "gan_style_clean.csv": {"GAN style 15k + clean": "GAN + clean (app)"},
    "diffusion_large_g5_clean.csv": {"Diffusion large 30k (g 5, 25 steps) + clean": "Diffusion + clean (app versions)"},
    "diffusion_large_g5_clean_drawn.csv": {"Diffusion large 30k (g 5, 25 steps) + clean": "Diffusion + clean (app versions)"},
}
PAIRS = [("GAN + clean (app)", "Diffusion + clean (app versions)"), ("GAN", "Nearest font"),
         ("GAN + clean (app)", "GAN"), ("Diffusion + clean (app versions)", "Nearest font")]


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
    return pd.concat(frames, ignore_index=True)


def main():
    df = load()
    order = [m for names in MODELS.values() for m in names.values()]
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
