"""Evaluate the app's AI options on NIST validation writers, with the same protocol and scores
as the GAN experiments (k = 5 random reference letters per writer, the rest generated):

  versions        every alternative alphabet the app offers: legibility, style, and how
                  different the versions are from each other (mean |difference| per pixel)
  style strength  s = 0.5 ... 1.3 (code = mean + s * (code - mean)): what moving towards or
                  away from average handwriting does to legibility and style
  dots            AI-written i and j with a solid dot, without and with restore_dot
  audit           the quality check, deciding with the independent audit classifier
  suggested       the clearer style the app offers when many AI letters fail at full style
                  (Studio.suggest_strength), alone and with the quality check at that strength
                  (checkpoints/audit_classifier.pt) and scored with the evaluation classifier;
                  skipped until the audit classifier is trained
  size            (--size) fonts from letters without a capital: how far the capital height
                  estimated from k random non-capital letters (tulisanku.nist.capital_height) is
                  from the person's real capital height, on the drawn sessions

Output: outputs/results/studio.csv (one row per writer and variant), studio_size.csv, and summaries.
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
from tulisanku.legibility import AUDIT_CHECKPOINT, Reader  # noqa: E402
from tulisanku.nist import UPPER, capital_height, clean_scan, ink_box  # noqa: E402
from tulisanku.studio import ALL, N_DIFFUSION, Studio, has_dot  # noqa: E402
from tulisanku.style import StyleGallery, StyleJudge  # noqa: E402
from tulisanku.traits import TYPICAL_HEIGHT  # noqa: E402

METRICS = ["l1", "iou", "legible", "legible_merged", "style_top1", "style_pct"]
IJ = np.array([CHARSET.index("i"), CHARSET.index("j")])
DRAWN = Path("data/raw/handwriting/drawn")


def size_estimates(ks=(1, 3, 5), draws: int = 50) -> pd.DataFrame:
    """Estimated vs. real capital height on the drawn sessions (raw drawings, not the dataset)."""
    from PIL import Image
    rows = []
    for session in sorted(p for p in DRAWN.iterdir() if p.is_dir()):
        crops = {}
        for png in session.glob("*.png"):
            char = chr(int(png.stem, 16))
            ink, _ = clean_scan(255 - np.asarray(Image.open(png).convert("L")), char)
            box = ink_box(ink)
            if box is not None:
                crops[char] = ink[box[0]:box[1], box[2]:box[3]]
        others = [c for c in crops if c not in UPPER]
        if sum(c in UPPER for c in crops) < 3 or len(others) < max(ks):
            continue
        real = capital_height(crops)
        rng = np.random.default_rng(len(rows))
        for k in ks:
            for _ in range(draws):
                pick = rng.choice(others, k, replace=False)
                estimate = capital_height({c: crops[c] for c in pick}, TYPICAL_HEIGHT)
                rows.append({"session": session.name, "k": k, "error": abs(estimate / real - 1)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gan_neat/ema_008000.pt"))
    parser.add_argument("--diffusion", type=Path, default=None, help="diffusion checkpoint for the versions")
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--ddim-steps", type=int, default=25)
    parser.add_argument("--diffusion-versions", type=int, default=N_DIFFUSION,
                        help="diffusion versions besides the GAN's, as in the app (they are also the audit's spare letters)")
    parser.add_argument("--writers", type=int, default=50)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.5, 0.75, 1.25])
    parser.add_argument("--size", action="store_true", help="only the size-estimate experiment")
    parser.add_argument("--set", choices=["nist", "drawn"], default="nist",
                        help="NIST validation writers, or every drawn session (on the laptop only)")
    args = parser.parse_args()

    if args.size:
        df = size_estimates()
        out = Path("outputs/results/studio_size.csv")
        df.to_csv(out, index=False)
        summary = df.groupby("k").error.describe(percentiles=[0.5, 0.9])[["count", "50%", "90%"]]
        print(f"{out}  ({df.session.nunique()} sessions)\nrelative error of the estimated capital height:\n"
              f"{summary.round(3).to_string()}")
        return

    if args.set == "drawn":  # every session; the style judge knows which sessions are the same person
        images, mask, meta = load_handwriting("drawn")
        images = np.asarray(images)
        reader, gallery = Reader(), StyleGallery(StyleJudge(), images, mask, meta["writer"])
    else:
        images, mask, _ = load_handwriting("nist", "val")
        rows_idx = np.sort(np.random.default_rng(0).choice(len(images), args.writers, replace=False))
        images, mask = np.asarray(images[rows_idx]), mask[rows_idx]
        reader, gallery = Reader(), StyleGallery(StyleJudge(), images, mask)
    gan = AdaptedGan(args.checkpoint, clean=True)
    diffusion = (DiffusionModel(args.diffusion, guidance=args.guidance, n_steps=args.ddim_steps)
                 if args.diffusion else None)
    # the style statistics were measured with gan_style's style encoder; the neat fine-tune keeps it unchanged
    studio = Studio(gan, diffusion, Path("checkpoints/gan_style/style_stats.pt"), n_diffusion=args.diffusion_versions)
    audit_reader = Reader(AUDIT_CHECKPOINT) if AUDIT_CHECKPOINT.exists() else None
    print(f"versions: {studio.versions}; audit: {'on' if audit_reader else 'skipped (no audit classifier yet)'}",
          flush=True)

    rows = []
    for writer in range(len(images)):
        if mask[writer].sum() <= args.k:  # too few drawn characters to leave any to generate
            continue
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
        session.cache.clear()
        start = None
        if audit_reader is not None:  # decided by the audit classifier, scored below by the evaluation one
            picks = studio.audit(session, audit_reader)["picks"]
            variants["gan + audit"] = studio.compose(session, picks, "gan")
            # the clearer style the app offers (one click), then the quality check at that strength
            start = studio.suggest_strength(session, audit_reader)
            variants["suggested strength"] = studio.alphabet(session, "gan", start)
            picks = studio.audit(session, audit_reader, strength=start)["picks"]
            variants["suggested strength + audit"] = studio.compose(session, picks, "gan", start)

        ij = np.intersect1d(targets, IJ)
        for name, alphabet in variants.items():
            pred = alphabet[targets]
            row = {"writer": writer, "variant": name, "start": start, **scores(pred, glyphs[targets]),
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

    out = Path("outputs/results/studio.csv" if args.set == "nist" else "outputs/results/studio_drawn.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\n{out}\n", df.groupby("variant", sort=False)[METRICS + ["ij_dot", "ij_legible"]].mean().round(3).to_string())
    if df["start"].notna().any():
        starts = df.drop_duplicates("writer")["start"]
        print(f"\nsuggested strength (people):{starts.value_counts().sort_index(ascending=False).to_dict()}")


if __name__ == "__main__":
    main()
