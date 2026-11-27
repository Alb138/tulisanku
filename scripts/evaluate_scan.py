"""How well do the photo readers (tulisanku/scan.py) find and label handwritten letters?

Real handwriting from the drawn sessions is put on paper digitally, then "photographed":
a random perspective tilt, a darker table around the page, uneven light, sensor noise, a
little blur and JPEG compression. We know where every letter is, so we can score:

  sheet       the printable sheet with the person's letters in the boxes; read_sheet must find
              the corner squares, straighten the page and cut out the boxes.
              found = filled boxes recovered; iou = ink overlap of the recovered 64x64 glyph
              with the original (after the same place_writer processing as the app)
  free-form   the person's letters written as lines of text on plain paper; read_freeform
              must find the letters, join their parts and sort them into lines.
              recall / precision of the letters found; label top-1 / top-3 of the classifier;
              text = labels taken from the typed text (needs the exact letter count)

The drawings stay on this laptop; only the scores are saved: outputs/results/scan.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.charset import CHARSET  # noqa: E402
from tulisanku.legibility import Reader  # noqa: E402
from tulisanku.nist import place_writer  # noqa: E402
from tulisanku.scan import homography, read_freeform, read_sheet  # noqa: E402
from tulisanku.template import BOX, box_positions, render_sheet  # noqa: E402

DRAWN = Path("data/raw/handwriting/drawn")
DPI = 150
TEXT = "The quick brown fox jumps over the lazy dog. Sphinx of black quartz, judge my vow! 0123456789 AND KEEP WRITING"


def drawing(session: Path, char: str):
    path = session / f"{ord(char):x}.png"
    return 255 - np.asarray(Image.open(path).convert("L")) if path.exists() else None  # ink = 255, 512x512


def photograph(page: Image.Image, rng, turn: int = 0) -> tuple:
    """Paper (L, white) -> a simulated phone photo, and the homography page -> photo."""
    w, h = page.size
    margin = 0.12
    W, H = round(w * (1 + 2 * margin)), round(h * (1 + 2 * margin))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    target = corners + [margin * w, margin * h] + rng.uniform(-0.06, 0.06, (4, 2)) * [w, h]
    to_photo = homography(corners, target)
    to_page = np.linalg.inv(to_photo)
    photo = page.transform((W, H), Image.Transform.PERSPECTIVE, (to_page / to_page[2, 2]).flatten()[:8],
                           Image.Resampling.BICUBIC, fillcolor=0)
    inside = page.point(lambda v: 255).transform((W, H), Image.Transform.PERSPECTIVE,
                                                  (to_page / to_page[2, 2]).flatten()[:8], fillcolor=0)
    img = np.asarray(photo, np.float32)
    table = rng.uniform(60, 110)
    img = np.where(np.asarray(inside) > 128, img, table)
    yy, xx = np.mgrid[:H, :W] / max(H, W)
    light = 1 - rng.uniform(0.15, 0.4) * np.clip(rng.uniform(-1, 1) * xx + rng.uniform(-1, 1) * yy + rng.uniform(0, 0.5), 0, 1)
    img = np.clip(img * light * rng.uniform(0.85, 1.0) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    out = Image.fromarray(img).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if turn:
        out = out.rotate(90 * turn, expand=True)
    buffer = __import__("io").BytesIO()
    out.convert("RGB").save(buffer, "JPEG", quality=80)
    return Image.open(buffer), to_photo, (W, H)


def iou(a, b):
    a, b = a > 127, b > 127
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def test_sheet(session: Path, rng, turn: int) -> dict:
    page = render_sheet(dpi=DPI)
    px = DPI / 25.4
    box = round(BOX * px)
    truth = {}
    ink_page = np.zeros((page.height, page.width), np.float32)
    for char, (left, top) in box_positions().items():
        ink = drawing(session, char)
        if ink is None:
            continue
        truth[char] = ink
        small = np.asarray(Image.fromarray(ink).resize((box, box), Image.Resampling.LANCZOS), np.float32)
        x, y = round(left * px), round(top * px)
        ink_page[y:y + box, x:x + box] = np.maximum(ink_page[y:y + box, x:x + box], small)
    paper = np.asarray(page, np.float32) * (1 - ink_page / 255) + 25 * ink_page / 255  # dark-blue-ish pen: not pure black
    photo, _, _ = photograph(Image.fromarray(paper.astype(np.uint8)), rng, turn)
    found, _ = read_sheet(photo)
    a, b = place_writer(truth), place_writer(found)
    both = [CHARSET.index(c) for c in truth if c in found]
    return {"filled": len(truth), "found": len(set(found) & set(truth)), "extra": len(set(found) - set(truth)),
            "iou": float(np.mean([iou(a[0][i], b[0][i]) for i in both])) if both and b else 0.0}


def test_freeform(session: Path, rng, reader) -> dict:
    """Write TEXT on plain paper with the person's letters (only characters they drew)."""
    scale = 0.22                          # 512-px drawing -> ~113 px box; capitals ~60 px tall
    W, H = 1700, 1200
    paper = np.full((H, W), 245, np.float32)
    ink_page = np.zeros((H, W), np.float32)
    truth = []                            # (char, centre x, centre y) on the paper
    x, baseline = 80, 200
    for char in TEXT:
        if char == " " or char not in CHARSET:
            x += 40
            continue
        ink = drawing(session, char)
        if ink is None:
            continue
        cols = np.flatnonzero(ink.max(axis=0) > 128)
        rows = np.flatnonzero(ink.max(axis=1) > 128)
        if not len(cols):
            continue
        ink = ink[:, cols[0]:cols[-1] + 1]
        small = np.asarray(Image.fromarray(ink).resize((max(1, round(ink.shape[1] * scale)), round(512 * scale)),
                                                       Image.Resampling.LANCZOS), np.float32)
        top = baseline - round(512 * scale * 43 / 64)         # the drawing's baseline sits on the line
        if x + small.shape[1] > W - 80:
            x, baseline = 80, baseline + 170
            top = baseline - round(512 * scale * 43 / 64)
        ink_page[top:top + small.shape[0], x:x + small.shape[1]] = np.maximum(
            ink_page[top:top + small.shape[0], x:x + small.shape[1]], small)
        truth.append((char, x + small.shape[1] / 2, top + (rows[0] + rows[-1]) / 2 * scale))
        x += small.shape[1] + 22
    paper = paper * (1 - ink_page / 255) + 25 * ink_page / 255
    # light blue lines, like a notebook
    for y in range(200, H, 170):
        paper[y + 2:y + 5] = np.minimum(paper[y + 2:y + 5], 205)
    photo, to_photo, _ = photograph(Image.fromarray(paper.astype(np.uint8)), rng)
    scale_photo = 2000 / max(photo.size)  # read_freeform works on the photo shrunk to 2000 px
    scale_photo = min(scale_photo, 1.0)
    pts = np.c_[[t[1] for t in truth], [t[2] for t in truth], np.ones(len(truth))] @ to_photo.T
    centres = pts[:, :2] / pts[:, 2:] * scale_photo
    letters, _, _ = read_freeform(photo, reader)
    used, matched = set(), []
    for d in letters:
        x0, y0, w, h = d.box
        inside = [i for i, (cx, cy) in enumerate(centres) if x0 <= cx <= x0 + w and y0 <= cy <= y0 + h and i not in used]
        if len(inside) == 1:
            used.add(inside[0])
            matched.append((d, truth[inside[0]][0]))
    typed = "".join(t[0] for t in truth)
    with_text, _, from_text = read_freeform(photo, None, typed)
    text_ok = from_text and all(d.label == c for d, c in zip(with_text, typed))
    return {"letters": len(truth), "detected": len(letters), "recall": len(matched) / len(truth),
            "precision": len(matched) / max(len(letters), 1),
            "top1": float(np.mean([d.label == c for d, c in matched])) if matched else 0.0,
            "top3": float(np.mean([c in [x for x, _ in d.top3] for d, c in matched])) if matched else 0.0,
            "text_labels_ok": float(text_ok)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=int, default=10)
    args = parser.parse_args()
    sessions = [p for p in sorted(DRAWN.iterdir()) if p.is_dir() and len(list(p.glob("*.png"))) >= 30][:args.sessions]
    reader = Reader()
    rows = []
    for n, session in enumerate(sessions):
        rng = np.random.default_rng(n)
        for name, fn in [("sheet", lambda: test_sheet(session, rng, turn=0)),
                         ("sheet, photo turned 90 deg", lambda: test_sheet(session, rng, turn=1)),
                         ("free-form", lambda: test_freeform(session, rng, reader))]:
            try:
                rows.append({"session": n, "test": name, "ok": True, **fn()})
            except Exception as e:  # a failed read counts as a failure, with the reason
                rows.append({"session": n, "test": name, "ok": False, "error": str(e)})
        print(f"session {n + 1}/{len(sessions)}", end="\r", flush=True)
    df = pd.DataFrame(rows)
    out = Path("outputs/results/scan.csv")
    df.to_csv(out, index=False)
    cols = [c for c in ["ok", "filled", "found", "extra", "iou", "letters", "detected", "recall", "precision",
                        "top1", "top3", "text_labels_ok"] if c in df]
    print(f"\n{out}\n", df.groupby("test", sort=False)[cols].mean().round(3).to_string())
    if (~df.ok).any():
        print("\nfailures:\n", df.loc[~df.ok, ["session", "test", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
