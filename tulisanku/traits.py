"""What the AI saw: simple, explainable measurements of a person's handwriting.

The models do not use these (they learn their own 256-number style code); they describe the
same things in words, next to the font, and compare the person with NIST's writers:

  slant      how far the letters lean, in degrees (+ = right), from each letter's ink
             "moments": how much the ink drifts sideways as it goes up (as in MNIST deskewing)
  stroke     pen width as a share of the capital height (2 x ink area / ink outline length)
  x-height   lowercase height (a, c, e, m, ...) as a share of the capital height
  width      letter width / letter height (narrow vs. wide letters)

All on glyphs in the dataset layout (tulisanku.nist.place_writer): capitals 36 px tall.
Percentiles against NIST training writers come from scripts/handwriting_stats.py, which also
measures how tall every character typically is compared with a capital (TYPICAL_HEIGHT),
so the size of a font can be estimated even when the person drew no capital letter.
"""
import json
from pathlib import Path

import numpy as np

from .baselines import shrink
from .charset import CHARSET
from .nist import CAP_HEIGHT, X_HEIGHT_LETTERS

STATS_FILE = Path(__file__).with_name("handwriting_stats.json")
NOT_FOR_WIDTH = set("ijlI1tfr") | set("gjpqy")  # naturally narrow, or taller because of a descender
MIN_FOR_COMPARING = 3  # letters behind a trait before it is compared with other writers


def _stats() -> dict:
    return json.loads(STATS_FILE.read_text()) if STATS_FILE.exists() else {}


TYPICAL_HEIGHT = _stats().get("typical_height")  # {char: ink height / capital height}, NIST median


def _ink_extent(img):
    rows, cols = np.flatnonzero(img.max(axis=1) > 0.5), np.flatnonzero(img.max(axis=0) > 0.5)
    return (len(rows) and rows[-1] - rows[0] + 1, len(cols) and cols[-1] - cols[0] + 1)


def slant(img) -> float:
    """Lean of one glyph in degrees (+ = top to the right), from the ink's second moments."""
    w = np.asarray(img, np.float64)
    total = w.sum()
    if total == 0:
        return np.nan
    y, x = np.mgrid[:w.shape[0], :w.shape[1]]
    cx, cy = (w * x).sum() / total, (w * y).sum() / total
    mu11, mu02 = (w * (x - cx) * (y - cy)).sum(), (w * (y - cy) ** 2).sum()
    return float(np.degrees(np.arctan(-mu11 / mu02))) if mu02 > 0 else np.nan  # image y points down


def stroke(img) -> float:
    """Pen width in pixels: 2 x area / perimeter of the ink (a thin stroke of length L and width w
    has area ~ L w and perimeter ~ 2 L)."""
    ink = np.asarray(img) > 0.5
    area = ink.sum()
    edges = (ink[:, 1:] != ink[:, :-1]).sum() + (ink[1:, :] != ink[:-1, :]).sum()
    return 2 * area / edges if edges else np.nan


def measure(images, chars, counts: bool = False) -> dict:
    """images [m, 64, 64] (ink 0..1) of characters `chars`, in the dataset layout.
    -> {trait: median value or None}; with counts=True also {trait: letters measured}."""
    values = {"slant": [], "stroke": [], "x_height": [], "width": []}
    for img, char in zip(images, chars):
        h, w = _ink_extent(img)
        if not h:
            continue
        values["stroke"].append(stroke(img) / CAP_HEIGHT)
        if h >= 12:
            values["slant"].append(slant(img))
        if char not in NOT_FOR_WIDTH:
            values["width"].append(w / h)
        if char in X_HEIGHT_LETTERS:
            values["x_height"].append(h / CAP_HEIGHT)
    out = {k: float(np.nanmedian(v)) if len(v) and np.isfinite(v).any() else None for k, v in values.items()}
    return (out, {k: len(v) for k, v in values.items()}) if counts else out


WORDS = {
    "slant": lambda v: f"{abs(v):.0f}° {'right' if v > 0 else 'left'}" if abs(v) >= 1 else "upright",
    "stroke": lambda v: f"{v * 100:.0f}% of a capital",
    "x_height": lambda v: f"{v * 100:.0f}% of a capital",
    "width": lambda v: f"{v:.2f} × its height",
}
LABELS = {"slant": "Slant", "stroke": "Pen width", "x_height": "Lowercase height", "width": "Letter width"}
# how to say "more than p% of writers" at the low and the high end of every trait
LOW_HIGH = {"slant": ("more upright than", "leans more to the right than"), "stroke": ("thinner than", "bolder than"),
            "x_height": ("smaller lowercase than", "bigger lowercase than"), "width": ("narrower than", "wider than")}


class FontMatcher:
    """The existing (Google) font whose letters look most like the person's: our nearest-font
    baseline (tulisanku.baselines.NearestFont), on blurred 16x16 copies to keep it small in memory."""

    def __init__(self, font_images, names, size: int = 16):
        self.fonts, self.names, self.size = font_images, list(names), size
        self.library = np.concatenate([shrink(font_images[s:s + 64], size).astype(np.float16)
                                       for s in range(0, len(font_images), 64)])  # [n_fonts, 62, size*size]

    def nearest(self, images, drawn) -> tuple:
        """-> (font name, its 62 glyphs [62, 64, 64] ink 0..1)."""
        idx = np.flatnonzero(drawn)
        refs = shrink(np.asarray(images)[idx], self.size)
        distance = np.zeros(len(self.library), np.float32)
        for j, char in enumerate(idx):
            distance += np.abs(self.library[:, char].astype(np.float32) - refs[j]).mean(axis=1)
        best = int(np.argmin(distance))
        return self.names[best], np.asarray(self.fonts[best], np.float32) / 255


def describe(images, drawn, have_capital: bool = True) -> list:
    """The card: [{name, label, value, words, percentile, compared}] for the person's letters.
    The x-height needs a real capital to compare with (without one, the size was estimated)."""
    chars = [CHARSET[i] for i in np.flatnonzero(drawn)]
    values, counts = measure(np.asarray(images)[drawn] / 255, chars, counts=True)
    percentiles = _stats().get("percentiles", {})
    card = []
    for name, value in values.items():
        if value is None or (name == "x_height" and not have_capital):
            continue
        row = {"name": name, "label": LABELS[name], "value": round(value, 4), "words": WORDS[name](value),
               "letters": counts[name]}
        if name in percentiles and counts[name] >= MIN_FOR_COMPARING:
            p = int(np.searchsorted(percentiles[name], value))  # share of NIST writers below this value
            low, high = LOW_HIGH[name]
            if name == "slant" and value < 0:
                low = "leans more to the left than"
            row["percentile"] = p
            row["compared"] = (f"{high} {p}% of writers" if p >= 60 else
                               f"{low} {100 - p}% of writers" if p <= 40 else "typical")
        card.append(row)
    return card
