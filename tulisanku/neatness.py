"""Neat, consistent handwriting: measure how consistent an alphabet is, and tidy the AI's letters.

Why: each AI letter is generated on its own, so sizes, slant, pen width and how letters sit on the
line vary a little from letter to letter, more than in careful handwriting. Every letter can look
fine alone while the text looks uneven ("like a child's handwriting").

Measurements per glyph (64x64, dataset layout: baseline row 43, capitals 36 px tall), compared
with what is normal FOR THAT CHARACTER in neat handwriting (scripts/neat_stats.py, from the
neat handwriting fonts; e.g. a 7 "leans" by its shape, a g hangs below the line):
  slant    lean in degrees, minus the character's usual offset
  size     ink height / the character's usual height (per group: x-height letters a c e m...,
           tall letters (capitals, digits, b d h k l t), letters hanging below the line)
  bottom   lowest ink row, minus the character's usual bottom (0 = on the line)
  stroke   pen width, divided by the character's usual share of the pen width

consistency(): how much these vary over a set of letters (lower = more even). Used to evaluate.

tidy(): move every AI-written letter part of the way towards the person's own values - the median
over the letters they wrote (if they wrote at least MIN_LETTERS of the kind), else the median over
the AI's letters, so the alphabet is at least consistent with itself:
  1. shift it up or down so it sits on the line like the others (not letters that hang below)
  2. scale it (about its foot) to the size of its group
  3. lean it (a shear about the baseline) to the common slant, if the slant measure is
     reliable for that character (round letters such as o are left alone)
  4. move its stroke edges in or out to the common pen width
Every correction is limited (MAX_*), so a letter is evened out, never redrawn. The letters the
person wrote are never changed.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .charset import CHARSET
from .font import thicken
from .nist import BASELINE_ROW, CAP_HEIGHT, X_HEIGHT_LETTERS
from .traits import slant as _slant, stroke as _stroke

STATS_FILE = Path(__file__).with_name("neat_stats.json")
MIN_LETTERS = 2            # the person's own letters needed before their value is the target
SLANT_RELIABLE = 7.0       # degrees: characters whose slant varies more than this between neat fonts keep theirs
MAX_SLANT = 8.0            # degrees of lean corrected at most
MAX_SCALE = 1.2            # at most 20% bigger or smaller
MAX_SHIFT = 3.0            # pixels up or down at most
MAX_PEN = 0.6              # pixels each stroke edge moves at most
HANGS_BELOW = 3.0          # a character whose usual bottom is this many px below the line hangs below


def _load() -> dict:
    return json.loads(STATS_FILE.read_text())["chars"] if STATS_FILE.exists() else {}


REFERENCE = _load()


def glyph_measures(img) -> dict:
    """Raw measurements of one glyph (ink 0..1): height, bottom (row - baseline), slant, stroke, x centre."""
    img = np.asarray(img, np.float32)
    rows, cols = np.flatnonzero(img.max(axis=1) > 0.5), np.flatnonzero(img.max(axis=0) > 0.5)
    if not len(rows):
        return {"height": np.nan, "bottom": np.nan, "slant": np.nan, "stroke": np.nan, "cx": np.nan, "cy": np.nan}
    total = img.sum()
    y, x = np.mgrid[:img.shape[0], :img.shape[1]]
    h = rows[-1] - rows[0] + 1
    return {"height": float(h), "bottom": float(rows[-1] - BASELINE_ROW),
            "slant": _slant(img) if h >= 12 else np.nan, "stroke": float(_stroke(img)),
            "cx": float((img * x).sum() / total), "cy": float((img * y).sum() / total)}


def group(char: str) -> str:
    if REFERENCE.get(char, {}).get("bottom", 0) > HANGS_BELOW:
        return "low"
    return "x" if char in X_HEIGHT_LETTERS else "tall"


def relative(m: dict, char: str) -> dict:
    """Measurements compared with what is usual for this character (see the module notes)."""
    ref = REFERENCE[char]
    return {"slant": m["slant"] - ref["slant_offset"] if ref["slant_std"] <= SLANT_RELIABLE else np.nan,
            "size": np.log(m["height"] / (ref["height"] * CAP_HEIGHT)) if m["height"] > 0 else np.nan,
            "bottom": m["bottom"] - ref["bottom"] if group(char) != "low" else np.nan,
            "stroke": np.log(m["stroke"] / ref["stroke_ratio"]) if m["stroke"] > 0 else np.nan}


def consistency(glyphs, chars) -> dict:
    """How uneven a set of letters is (lower = more even): spread of slant (degrees), size (log
    ratio, within each group), bottom (pixels) and pen width (log ratio)."""
    rel = [relative(glyph_measures(g), c) for g, c in zip(glyphs, chars)]
    out = {}
    for key in ["slant", "bottom", "stroke"]:
        v = np.array([r[key] for r in rel], float)
        out[f"{key}_spread"] = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else np.nan
    size = np.array([r["size"] for r in rel], float)
    groups = np.array([group(c) for c in chars])
    resid = np.concatenate([size[groups == g] - np.nanmedian(size[groups == g]) for g in set(groups)
                            if np.isfinite(size[groups == g]).any()]) if len(chars) else np.array([])
    out["size_spread"] = float(np.sqrt(np.nanmean(resid ** 2))) if np.isfinite(resid).sum() > 1 else np.nan
    return out


def _targets(rel: list, chars: list, own: np.ndarray) -> dict:
    """Target values: the median over the person's letters if there are enough, else over all."""
    def pick(values, keep):
        values = np.asarray(values, float)
        mine = values[own & keep & np.isfinite(values)]
        if len(mine) >= MIN_LETTERS:
            return float(np.median(mine))
        rest = values[keep & np.isfinite(values)]
        return float(np.median(rest)) if len(rest) else np.nan

    every = np.ones(len(chars), bool)
    groups = np.array([group(c) for c in chars])
    targets = {key: pick([r[key] for r in rel], every) for key in ["slant", "bottom", "stroke"]}
    targets["size"] = {g: pick([r["size"] for r in rel], groups == g) for g in ["x", "tall", "low"]}
    return targets


def _warp(img, dy: float, scale: float, lean: float, cx: float, cy: float) -> np.ndarray:
    """Shift down by dy, scale about (cx, baseline), shear by `lean` degrees about the baseline,
    keeping the ink's centre at the same x. Bilinear resampling."""
    b, t = BASELINE_ROW, np.tan(np.radians(lean))
    g0 = b + scale * (dy - b)                         # y' = scale * y + g0
    corr = t * (b - (scale * cy + g0))                # keeps the centre's x after the shear
    forward = np.array([[scale, 0.0], [-t * scale, scale]])
    offset = np.array([g0, cx * (1 - scale) + t * b - t * g0 - corr])
    inverse = np.linalg.inv(forward)
    out = ndimage.affine_transform(np.asarray(img, np.float32), inverse, offset=-inverse @ offset, order=1,
                                   mode="constant", cval=0.0)
    return np.clip(out, 0, 1)


def tidy(glyphs: np.ndarray, own: np.ndarray, chars: str = CHARSET, amount: float = 1.0) -> np.ndarray:
    """Even out the letters that are not the person's own (own = mask of the person's letters), see
    the module notes. amount 0..1: how far towards the target (1 = all the way, within the limits)."""
    glyphs = np.asarray(glyphs, np.float32)
    if not REFERENCE or amount <= 0:
        return glyphs
    chars = list(chars)
    own = np.asarray(own, bool)
    measures = [glyph_measures(g) for g in glyphs]
    rel = [relative(m, c) for m, c in zip(measures, chars)]
    targets = _targets(rel, chars, own)
    out = glyphs.copy()
    for i, (char, m, r) in enumerate(zip(chars, measures, rel)):
        if own[i] or not np.isfinite(m["height"]) or m["height"] < 4:
            continue
        dy = np.clip(targets["bottom"] - r["bottom"], -MAX_SHIFT, MAX_SHIFT) * amount if np.isfinite(r["bottom"]) \
            and np.isfinite(targets["bottom"]) else 0.0
        size_target = targets["size"][group(char)]
        scale = float(np.exp(np.clip((size_target - r["size"]) * amount, -np.log(MAX_SCALE), np.log(MAX_SCALE)))) \
            if np.isfinite(size_target) and np.isfinite(r["size"]) else 1.0
        lean = np.clip(targets["slant"] - r["slant"], -MAX_SLANT, MAX_SLANT) * amount if np.isfinite(r["slant"]) \
            and np.isfinite(targets["slant"]) else 0.0
        img = glyphs[i]
        if abs(dy) >= 0.5 or abs(scale - 1) >= 0.03 or abs(lean) >= 1.0:
            img = _warp(img, dy, scale, lean, m["cx"], m["cy"])
        if np.isfinite(targets["stroke"]):
            now = glyph_measures(img)["stroke"]
            want = np.exp(targets["stroke"]) * REFERENCE[char]["stroke_ratio"]
            delta = np.clip((want - now) / 2 * amount, -MAX_PEN, MAX_PEN) if now > 0 else 0.0
            if abs(delta) >= 0.15:
                img = thicken(img, float(delta), keep_apart=True)
        out[i] = img
    return out
