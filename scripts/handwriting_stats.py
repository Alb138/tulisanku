"""Handwriting statistics from NIST training writers -> tulisanku/handwriting_stats.json

  typical_height  how tall each character usually is compared with a capital letter (median of
                  ink height / capital height). The app uses it to size a font when the person
                  drew no capital: each drawn letter's height / its typical height estimates the
                  capital height, and the median over the letters is used.
  percentiles     the 0th..100th percentile of every trait in tulisanku/traits.py over writers,
                  so the app can say e.g. "leans more right than 80% of writers"

Small (a few KB) and derived from NIST statistics only, so it is kept in the repository.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.charset import CHARSET  # noqa: E402
from tulisanku.data import load_handwriting  # noqa: E402
from tulisanku.nist import CAP_HEIGHT  # noqa: E402
from tulisanku.traits import STATS_FILE, measure  # noqa: E402


def main():
    images, mask, _ = load_handwriting("nist", "train")
    rows = np.sort(np.random.default_rng(0).choice(len(images), min(2000, len(images)), replace=False))
    heights = [[] for _ in CHARSET]
    traits = {"slant": [], "stroke": [], "x_height": [], "width": []}
    for n, r in enumerate(rows):
        glyphs = np.asarray(images[r], np.float32) / 255
        present = np.flatnonzero(mask[r])
        for i in present:
            ink_rows = np.flatnonzero(glyphs[i].max(axis=1) > 0.5)
            if len(ink_rows):
                heights[i].append((ink_rows[-1] - ink_rows[0] + 1) / CAP_HEIGHT)
        for name, value in measure(glyphs[present], [CHARSET[i] for i in present]).items():
            if value is not None:
                traits[name].append(value)
        print(f"writer {n + 1}/{len(rows)}", end="\r", flush=True)
    stats = {"source": f"NIST SD19 training writers ({len(rows)}), via scripts/handwriting_stats.py",
             "typical_height": {c: round(float(np.median(h)), 3) for c, h in zip(CHARSET, heights)},
             "percentiles": {k: [round(float(q), 4) for q in np.percentile(v, np.arange(101))] for k, v in traits.items()}}
    STATS_FILE.write_text(json.dumps(stats, indent=1))
    print(f"\n{STATS_FILE}")
    for name, v in traits.items():
        print(f"  {name:9s} 10% {np.percentile(v, 10):.3f}  median {np.median(v):.3f}  90% {np.percentile(v, 90):.3f}")
    print("  typical height:", {c: stats["typical_height"][c] for c in "A0aegklt"})


if __name__ == "__main__":
    main()
