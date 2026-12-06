"""Neater handwriting: does fine-tuning on neat handwriting fonts, and does tidying the AI's letters
(tulisanku.neatness.tidy), make the generated letters more even - without making them less readable
or less like the person?

Protocol as in the final comparison: every drawn session (or 50 NIST validation writers), k = 5
reference letters, the GAN writes the rest; the app's quality check is left out here, so the models
and the tidy step are compared on their own. Scores on the AI-written letters:
  l1, iou            closeness to the person's REAL letters (they wrote the whole alphabet)
  legible            read correctly by the evaluation classifier
  style_pct          style judge: how much more like this person than like other people (0.5 = chance)
  *_spread           unevenness: slant (degrees), size (log ratio), bottom (pixels), pen width (log ratio)
                     (tulisanku.neatness.consistency; lower = more even)
For comparison, the spreads of the person's own real letters ("real letters").

Output: outputs/results/neatness_<set>.csv and the paired differences against the first checkpoint
without tidying (mean +- 95% interval over writers).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.charset import CHARSET  # noqa: E402
from tulisanku.data import load_handwriting  # noqa: E402
from tulisanku.evaluation import pick_references, scores  # noqa: E402
from tulisanku.legibility import Reader  # noqa: E402
from tulisanku.neatness import consistency, tidy  # noqa: E402
from tulisanku.studio import Studio  # noqa: E402
from tulisanku.style import StyleGallery, StyleJudge  # noqa: E402

METRICS = ["l1", "iou", "legible", "style_pct", "slant_spread", "size_spread", "bottom_spread", "stroke_spread"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", type=Path, nargs="+",
                        default=[Path("checkpoints/gan_style/ema_015000.pt"), Path("checkpoints/gan_neat/ema_008000.pt")])
    parser.add_argument("--tidy", type=float, nargs="+", default=[0.0, 1.0], help="tidy amounts (0 = off)")
    parser.add_argument("--set", choices=["nist", "drawn"], default="drawn")
    parser.add_argument("--writers", type=int, default=50)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    if args.set == "drawn":
        images, mask, meta = load_handwriting("drawn")
        images = np.asarray(images)
        gallery = StyleGallery(StyleJudge(), images, mask, meta["writer"])
    else:
        images, mask, _ = load_handwriting("nist", "val")
        rows = np.sort(np.random.default_rng(0).choice(len(images), args.writers, replace=False))
        images, mask = np.asarray(images[rows]), mask[rows]
        gallery = StyleGallery(StyleJudge(), images, mask)
    reader = Reader()
    style_stats = Path("checkpoints/gan_style/style_stats.pt")  # the style encoder is the same in every fine-tune

    rows = []
    for ck in args.checkpoints:
        studio = Studio(AdaptedGan(ck, clean=True), None, style_stats)
        for w in range(len(images)):
            if mask[w].sum() <= args.k:
                continue
            refs, targets = pick_references(np.flatnonzero(mask[w]), args.k, 0, 0, w)
            person = np.zeros_like(images[w])
            person[refs] = images[w][refs]
            drawn = np.zeros(len(CHARSET), bool)
            drawn[refs] = True
            alphabet = studio.compose(studio.start(person, drawn))
            chars = [CHARSET[t] for t in targets]
            for amount in args.tidy:
                pred = (tidy(alphabet, drawn, amount=amount) if amount else alphabet)[targets]
                rows.append({"checkpoint": ck.parent.name + "/" + ck.stem, "tidy": amount, "writer": w,
                             **scores(pred, images[w][targets]), **reader.scores(pred, targets),
                             **gallery.score(w, pred, targets), **consistency(pred, chars)})
            if ck == args.checkpoints[0]:
                rows.append({"checkpoint": "real letters", "tidy": 0.0, "writer": w,
                             **consistency(images[w][targets] / 255, chars)})
            print(f"{ck.parent.name}: writer {w + 1}/{len(images)}", end="\r", flush=True)

    df = pd.DataFrame(rows)
    out = Path(f"outputs/results/neatness_{args.set}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\n{out}\n{df.groupby(['checkpoint', 'tidy'], sort=False)[METRICS].mean().round(3).to_string()}")
    base = df[(df.checkpoint == df.checkpoint.iloc[0]) & (df.tidy == 0)].set_index("writer")
    print("\npaired differences against", df.checkpoint.iloc[0], "without tidying (mean +- 95% interval):")
    for (ck, amount), part in df[df.checkpoint != "real letters"].groupby(["checkpoint", "tidy"], sort=False):
        if ck == df.checkpoint.iloc[0] and amount == 0:
            continue
        d = part.set_index("writer")[METRICS] - base[METRICS]
        half = 1.96 * d.std() / np.sqrt(len(d))
        print(f"  {ck}, tidy {amount:g}: " + "  ".join(f"{m} {d[m].mean():+.3f}±{half[m]:.3f}" for m in METRICS))


if __name__ == "__main__":
    main()
