"""Evaluate the app's AI options on NIST validation writers, with the same protocol and scores
as the GAN experiments (k = 5 random reference letters per writer, the rest generated):

  versions        every alternative alphabet the app offers: legibility, style, and how
                  different the versions are from each other (mean |difference| per pixel)
  style strength  s = 0.5 ... 1.3 (code = mean + s * (code - mean)): what moving towards or
                  away from average handwriting does to legibility and style
  dots            AI-written i and j with a solid dot, without and with restore_dot

Output: outputs/results/studio.csv (one row per writer and variant) + a printed summary.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.charset import CHARSET  # noqa: E402
from tulisanku.data import load_handwriting  # noqa: E402
from tulisanku.diffusion_model import DiffusionModel  # noqa: E402
from tulisanku.evaluation import pick_references, scores  # noqa: E402
from tulisanku.legibility import Reader  # noqa: E402
from tulisanku.studio import ALL, Studio, has_dot  # noqa: E402
from tulisanku.style import StyleGallery, StyleJudge  # noqa: E402

METRICS = ["l1", "iou", "legible", "legible_merged", "style_top1", "style_pct"]
IJ = np.array([CHARSET.index("i"), CHARSET.index("j")])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gan_style/ema_015000.pt"))
    parser.add_argument("--diffusion", type=Path, default=None, help="diffusion checkpoint for the versions")
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--ddim-steps", type=int, default=25)
    parser.add_argument("--writers", type=int, default=50)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.5, 0.75, 1.25])
    args = parser.parse_args()

    images, mask, _ = load_handwriting("nist", "val")
    rows_idx = np.sort(np.random.default_rng(0).choice(len(images), args.writers, replace=False))
    images, mask = np.asarray(images[rows_idx]), mask[rows_idx]
    reader, gallery = Reader(), StyleGallery(StyleJudge(), images, mask)
    gan = AdaptedGan(args.checkpoint, clean=True)
    diffusion = (DiffusionModel(args.diffusion, guidance=args.guidance, n_steps=args.ddim_steps)
                 if args.diffusion else None)
    studio = Studio(gan, diffusion, args.checkpoint.parent / "style_stats.pt")
    print(f"versions: {studio.versions}", flush=True)

    rows = []
    for writer in range(len(images)):
        refs, targets = pick_references(np.flatnonzero(mask[writer]), args.k, 0, 0, writer)
        glyphs = images[writer]
        person = np.zeros_like(glyphs)
        person[refs] = glyphs[refs]
        drawn = np.zeros(len(CHARSET), bool)
        drawn[refs] = True
        session = studio.start(person, drawn)
        variants = {f"version {v}": studio.alphabet(session, v) for v in studio.versions}
        variants.update({f"strength {s:g}": studio.alphabet(session, "gan", s) for s in args.strengths})
        studio.restore_dots = False
        session.cache.clear()
        variants["gan, no dot repair"] = studio.alphabet(session, "gan")
        studio.restore_dots = True

        ij = np.intersect1d(targets, IJ)
        for name, alphabet in variants.items():
            pred = alphabet[targets]
            row = {"writer": writer, "variant": name, **scores(pred, glyphs[targets]),
                   **reader.scores(pred, targets), **gallery.score(writer, pred, targets)}
            if len(ij):
                row["ij_dot"] = float(np.mean([has_dot(alphabet[c]) for c in ij]))
                row["ij_legible"] = float(np.mean(reader.read(alphabet[ij]) == ij))
            rows.append(row)
        versions = [variants[f"version {v}"][targets] for v in studio.versions]
        if len(versions) > 1:
            rows.append({"writer": writer, "variant": "between versions",
                         "l1": float(np.mean([np.abs(a - b).mean() for a, b in itertools.combinations(versions, 2)]))})
        print(f"writer {writer + 1}/{len(images)}", flush=True, end="\r")

    out = Path("outputs/results/studio.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\n{out}\n", df.groupby("variant", sort=False)[METRICS + ["ij_dot", "ij_legible"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
