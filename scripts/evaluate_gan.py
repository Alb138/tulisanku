"""Evaluate trained GAN or diffusion checkpoints exactly like the baselines, plus a memorization check.

1. Memorization check ("would more data help?"): the same few-shot test on NIST writers
   the GAN trained on vs. writers it never saw. A model that memorized its training
   writers scores clearly better on them; a model that learned general rules scores about
   the same on both. The style score is left out here: the style encoder was trained on
   the same training writers, so it is not a fair judge for them.
2. The baseline test sets (held-out fonts, NIST test writers, drawn) with the same k,
   trials and reference letters as scripts/evaluate_baselines.py, so the numbers are
   directly comparable with outputs/results/baselines_summary.csv.

Diffusion checkpoints (recognized by their U-Net weights) generate with --guidance and
--ddim-steps. Generating takes ~3 s per person (the GAN: 0.1 s), so for diffusion use e.g.
--ks 5 --trials 1 --memorization-writers 100: trial 0 uses the same reference letters as
trial 0 of every other model.

--clean scores the glyphs after the app's clean-up (specks and faint haze removed), as people see
them in the app (needed for diffusion: its faint smudges confuse the character classifier).
--test-sets picks some of fonts / nist / drawn (on Kaggle the drawn handwriting is not available).

Writes outputs/results/<name>.csv, <name>_summary.csv, <name>_memorization.csv and
       outputs/figures/<name>_examples_{nist,drawn}.png (references, truth, nearest font, GANs),
where <name> is --name (one per experiment, e.g. gan_style), and prints a k=5 scoreboard of
the baselines and every experiment evaluated so far.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_baselines import example_figure  # noqa: E402
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.baselines import NearestFont  # noqa: E402
from tulisanku.data import load_fonts, load_handwriting  # noqa: E402
from tulisanku.diffusion_model import DiffusionModel  # noqa: E402
from tulisanku.evaluation import evaluate  # noqa: E402
from tulisanku.gan_model import GanModel  # noqa: E402
from tulisanku.legibility import Reader  # noqa: E402
from tulisanku.style import StyleGallery, StyleJudge  # noqa: E402

METRICS = ["l1", "ssim", "iou", "legible", "legible_merged", "style_top1", "style_pct"]


def load_model(path: Path, guidance: float = 1.0, ddim_steps: int = 25, clean: bool = False):
    """A GAN or diffusion checkpoint, named after its run and step: "GAN style 15k",
    "Diffusion large 30k (g 5, 25 steps) + clean"."""
    step = f"{int(path.stem.split('_')[-1]) // 1000}k"
    if "unet_ema" in torch.load(path, map_location="cpu"):
        model = DiffusionModel(path, n_steps=ddim_steps, guidance=guidance, clean=clean)
        run = path.parent.name.removeprefix("diffusion").strip("_")
        model.name = " ".join(filter(None, ["Diffusion", run, step])) + f" (g {guidance:g}, {ddim_steps} steps)"
    else:
        model = AdaptedGan(path, clean=True) if clean else GanModel(path)
        run = path.parent.name.removeprefix("gan").strip("_")  # checkpoints/gan_style -> "style", checkpoints/gan -> ""
        model.name = " ".join(filter(None, ["GAN", run, step]))
    if clean:
        model.name += " + clean"
    return model


def memorization_check(models, reader, n_writers: int, k: int = 5) -> pd.DataFrame:
    results = []
    for split, label in [("train", "seen in training"), ("val", "never seen")]:
        images, mask, _ = load_handwriting("nist", split)
        rows = np.sort(np.random.default_rng(0).choice(len(images), min(n_writers, len(images)), replace=False))
        images, mask = np.asarray(images[rows]), mask[rows]
        for model in models:
            r = evaluate(model, images, mask, k, trials=1, reader=reader)
            results.append(r.assign(writers=label, model=model.name))
            print(f"memorization  {model.name:8s} {label:17s} "
                  + "  ".join(f"{m}={r[m].mean():.3f}" for m in ["l1", "ssim", "iou", "legible"]), flush=True)
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="*",
                        default=[Path("checkpoints/gan/ema_015000.pt"), Path("checkpoints/gan/ema_040000.pt")])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--memorization-writers", type=int, default=300, help="0 = skip the memorization check")
    parser.add_argument("--guidance", type=float, default=1.0, help="diffusion only: > 1 = closer to the style")
    parser.add_argument("--ddim-steps", type=int, default=25, help="diffusion only: denoising steps per generation")
    parser.add_argument("--clean", action="store_true", help="score after the app's clean-up")
    parser.add_argument("--test-sets", nargs="+", choices=["fonts", "nist", "drawn"], default=["fonts", "nist", "drawn"])
    parser.add_argument("--name", default="gan", help="prefix of the result files, one per experiment")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)

    models = [load_model(p, args.guidance, args.ddim_steps, args.clean) for p in args.checkpoints]
    reader, judge = Reader(), StyleJudge()

    if args.memorization_writers:
        memo = memorization_check(models, reader, args.memorization_writers)
        memo.to_csv(args.out / "results" / f"{args.name}_memorization.csv", index=False)

    loaders = {"fonts": ("fonts (held out)", lambda: load_fonts("test")),
               "nist": ("NIST (high school)", lambda: load_handwriting("nist", "test")),
               "drawn": ("drawn (ours)", lambda: load_handwriting("drawn"))}
    test_sets = {}
    for key in args.test_sets:
        label, load = loaders[key]
        try:
            test_sets[label] = load()
        except FileNotFoundError:
            print(f"skipping {label}: dataset not found here", flush=True)
    results = []
    for set_name, (images, mask, meta) in test_sets.items():
        gallery = StyleGallery(judge, images, mask, meta["writer"] if "writer" in meta else None)
        for model in models:
            for k in args.ks:
                r = evaluate(model, images, mask, k, trials=args.trials, reader=reader, style=gallery)
                results.append(r.assign(test_set=set_name, model=model.name))
                print(f"{set_name:20s} {model.name:8s} k={k:2d}  "
                      + "  ".join(f"{m}={r[m].mean():.3f}" for m in METRICS), flush=True)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(args.out / "results" / f"{args.name}.csv", index=False)
    summary = results.groupby(["test_set", "model", "k"])[METRICS].mean().round(3)
    summary.to_csv(args.out / "results" / f"{args.name}_summary.csv")

    # Scoreboard: baselines + every GAN / diffusion experiment evaluated so far
    files = [args.out / "results" / "baselines_summary.csv",
             *sorted((args.out / "results").glob("gan*_summary.csv")),
             *sorted((args.out / "results").glob("diffusion*_summary.csv"))]
    files = [f for f in files if f.exists()]
    table = pd.concat([pd.read_csv(f, index_col=["test_set", "model", "k"]) for f in files])
    if 5 in table.index.get_level_values("k"):
        print("\nAll models, k=5:\n", table.xs(5, level="k").sort_index().to_string())

    library, _, _ = load_fonts("train")
    figure_models = [NearestFont(library), *models]
    for label, writers, tag in [("NIST (high school)", [0, 1, 2], "nist"), ("drawn (ours)", [3, 6, 9], "drawn")]:
        if label in test_sets:
            images, mask, _ = test_sets[label]
            example_figure(figure_models, images, mask, writers, 5, args.out / "figures" / f"{args.name}_examples_{tag}.png")


if __name__ == "__main__":
    main()
