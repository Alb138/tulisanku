"""Is a diffusion checkpoint's low validation score real, and does it use the person's style?

Checks on NIST validation writers (k = 5 reference letters, as in every experiment):
  scored      evaluation.evaluate(), exactly as during training
  direct      all 62 characters generated and read by the classifier directly (no evaluate())
  fp32        the same in full 32-bit precision, to rule out 16-bit rounding problems
  broken      NaN / infinite pixels; haze = share of pixels that are neither ink nor paper
  cleaned     the direct reading after the app's clean-up (adapt.clean_glyph: specks, faint haze)
  style       mean |difference| between the alphabets generated for two different writers
              (same noise): ~0 means the model ignores the reference letters; for scale,
              the same between their REAL alphabets
Writes outputs/results/<checkpoint folder>_diagnosis.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.adapt import clean_glyph  # noqa: E402
from tulisanku.charset import CHARSET  # noqa: E402
from tulisanku.data import load_handwriting  # noqa: E402
from tulisanku.diffusion_model import DiffusionModel  # noqa: E402
from tulisanku.evaluation import evaluate, pick_references  # noqa: E402
from tulisanku.legibility import Reader  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--writers", type=int, default=20)
    args = parser.parse_args()

    images, mask, _ = load_handwriting("nist", "val")
    reader, model = Reader(), DiffusionModel(args.checkpoint)
    n = args.writers
    out = {"checkpoint": str(args.checkpoint)}

    r = evaluate(model, images[:n], mask[:n], k=5, trials=1, reader=reader)
    out["scored"] = {"legible": float(r.legible.mean()), "legible_merged": float(r.legible_merged.mean()),
                     "real_letters_legible": float(r.real_legible.mean())}

    alphabets, reals, direct, cleaned, broken, haze, same = [], [], [], [], 0, [], []
    for w in range(n):
        glyphs = np.asarray(images[w])
        refs, targets = pick_references(np.flatnonzero(mask[w]), 5, 0, 0, w)
        full = model.predict(glyphs[refs], refs, np.arange(62))
        alphabets.append(full)
        reals.append((glyphs / 255, mask[w]))
        direct.append(float((reader.read(full) == np.arange(62)).mean()))
        clean = np.stack([clean_glyph(g, c) for g, c in zip(full, CHARSET)])
        cleaned.append(float((reader.read(clean) == np.arange(62)).mean()))
        broken += int((~np.isfinite(full)).sum())
        haze.append(float(((full > 0.05) & (full < 0.5)).mean()))
        same.append(bool(np.allclose(model.predict(glyphs[refs], refs, targets), full[targets], atol=1e-3)))
    out["direct"] = {"legible_all_62": float(np.mean(direct)), "legible_all_62_cleaned": float(np.mean(cleaned)),
                     "nan_or_inf_pixels": broken,
                     "haze_share": float(np.mean(haze)), "predict_subset_matches_full": all(same)}

    model._autocast = lambda: torch.autocast(model.device, enabled=False)  # full precision
    fp32 = []
    for w in range(min(n, 5)):
        glyphs = np.asarray(images[w])
        refs, _ = pick_references(np.flatnonzero(mask[w]), 5, 0, 0, w)
        fp32.append(float((reader.read(model.predict(glyphs[refs], refs, np.arange(62))) == np.arange(62)).mean()))
    out["fp32"] = {"legible_all_62": float(np.mean(fp32)), "writers": len(fp32),
                   "16-bit on the same writers": float(np.mean(direct[:len(fp32)]))}

    gen, real = [], []
    for a in range(n):
        for b in range(a + 1, n):
            gen.append(float(np.abs(alphabets[a] - alphabets[b]).mean()))
            both = reals[a][1] & reals[b][1]
            real.append(float(np.abs(reals[a][0][both] - reals[b][0][both]).mean()))
    out["style"] = {"generated_between_writers": float(np.mean(gen)), "real_between_writers": float(np.mean(real))}

    path = Path("outputs/results") / f"{args.checkpoint.parent.name}_diagnosis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
