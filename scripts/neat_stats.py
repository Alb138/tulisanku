"""Per-character reference values for neat handwriting (for tulisanku.neatness), measured on the
neat handwriting fonts of the training split (tulisanku.data.NEAT_FONTS), in the dataset layout.

For every character, over the fonts:
  slant_offset  how much this character leans compared with the font's overall slant (median over
                its letters): a 7 or an L "leans" by its shape even in upright writing
  slant_std     how much that varies between fonts: large = the slant measure is unreliable for
                this character (round letters), so the tidy step leaves its slant alone
  height        ink height / capital height (36 px)
  bottom        lowest ink row minus the baseline row (0 = sits on the line, > 0 = hangs below)
  stroke_ratio  this character's pen-width measure / the font's median (dots and short strokes
                measure thinner or thicker than long ones)

Output: tulisanku/neat_stats.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.charset import CHARSET  # noqa: E402
from tulisanku.data import NEAT_FONTS, load_fonts  # noqa: E402
from tulisanku.neatness import STATS_FILE, glyph_measures  # noqa: E402
from tulisanku.nist import CAP_HEIGHT  # noqa: E402


def main():
    images, _, meta = load_fonts("train")
    rows = meta.index[meta.family.isin(NEAT_FONTS)].to_numpy()
    per_font = []
    for r in rows:
        m = [glyph_measures(g / 255) for g in np.asarray(images[r])]
        slant = np.array([x["slant"] for x in m])
        stroke = np.array([x["stroke"] for x in m])
        per_font.append({"slant": slant - np.nanmedian(slant), "height": np.array([x["height"] for x in m]) / CAP_HEIGHT,
                         "bottom": np.array([x["bottom"] for x in m]), "stroke": stroke / np.nanmedian(stroke)})
    stack = {k: np.stack([f[k] for f in per_font]) for k in per_font[0]}  # [fonts, 62]
    stats = {"source": f"{len(rows)} neat handwriting fonts (training split), via scripts/neat_stats.py", "chars": {}}
    for i, c in enumerate(CHARSET):
        stats["chars"][c] = {"slant_offset": round(float(np.nanmedian(stack["slant"][:, i])), 2),
                             "slant_std": round(float(np.nanstd(stack["slant"][:, i])), 2),
                             "height": round(float(np.nanmedian(stack["height"][:, i])), 3),
                             "bottom": round(float(np.nanmedian(stack["bottom"][:, i])), 2),
                             "stroke_ratio": round(float(np.nanmedian(stack["stroke"][:, i])), 3)}
    STATS_FILE.write_text(json.dumps(stats, indent=1))
    print(f"{STATS_FILE} ({len(rows)} fonts)")
    for c in "AHOgky7oil":
        print(c, stats["chars"][c])


if __name__ == "__main__":
    main()
