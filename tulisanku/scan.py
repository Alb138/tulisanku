"""Read handwriting from a photo: the printable TULISANKU sheet, or letters on any paper.

Both readers return ink images (ink = 255, any size) like the drawings from the app, so
nist.place_writer then cleans, sizes and places them exactly like all other handwriting.

prepare(photo): what is ink?
  1. grayscale, at most MAX_SIDE pixels on the long side (phones take bigger photos than needed)
  2. flatten the lighting: divide by the paper's brightness around each pixel (a blurred
     "brightest nearby pixel" map), so shadows and uneven light become plain white paper
  3. darkness = how much darker than the paper a pixel is (0 = paper, 1 = black). Pen ink is
     clearly darker than the light-gray printing on the sheet (and the lines of lined paper),
     so mapping darkness INK_LOW..INK_HIGH to ink 0..255 keeps the pen and drops the printing.

read_sheet(photo): the printable sheet (templates/tulisanku_sheet.pdf)
  1. find the four solid black corner squares (big, square, filled blobs nearest each corner)
  2. a homography (the 3x3 "perspective" matrix that maps the flat page onto the photo) from
     the four square centres; it is computed for each of the 4 ways the page could be turned,
     and the one with the printed title in the right place wins
  3. straighten the page to PX_PER_MM, cut out every box (a little inside its border), skip
     empty boxes. The box tells us the character: nothing to guess.

read_freeform(photo, reader, text): letters written anywhere, printed (not joined-up)
  1. ink blobs (connected components); drop specks
  2. join the blobs of one letter: blobs that overlap horizontally and are close vertically
     (the dot of an i or j, a T's bar drawn apart, a k drawn in two strokes)
  3. sort the letters into lines (vertical overlap) and each line left to right
  4. for the classifier, place every letter like the training data: scaled so the line's
     capital height is 36 px, with its bottom where it sits relative to the line's baseline,
     so size and position still tell c from C and o from O
  5. label: the character classifier's top 3; or, if the person typed what they wrote and the
     number of letters matches, the typed text in reading order
"""
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .charset import CHARSET
from .nist import BASELINE_ROW, CAP_HEIGHT, SIZE
from .template import BOX, GRID_LEFT, MARKER, PAGE_H, PAGE_W, box_positions, marker_boxes

MAX_SIDE = 2000
INK_LOW, INK_HIGH = 0.35, 0.6   # darkness -> ink (the sheet's gray printing is ~0.31 dark)
PX_PER_MM = 10                  # straightened sheet resolution
INSET_MM = 0.9                  # cut boxes this far inside their printed border
MAX_LETTERS = 200


class ScanError(ValueError):
    """A photo we cannot read; the message is shown to the person."""


@dataclass
class Detected:
    ink: np.ndarray                  # uint8 crop, ink = 255
    box: tuple                       # (left, top, width, height) in the prepared photo
    label: str = ""
    top3: list = field(default_factory=list)   # [(char, probability)]
    confidence: float = 1.0
    line: int = 0


def prepare(photo: Image.Image) -> np.ndarray:
    """Photo -> darkness map (0 = paper, 1 = black), lighting flattened."""
    photo = ImageOps.exif_transpose(photo).convert("L")
    scale = MAX_SIDE / max(photo.size)
    if scale < 1:
        photo = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.Resampling.LANCZOS)
    gray = np.asarray(photo, np.float32) / 255
    size = max(15, round(0.02 * max(gray.shape)) | 1)  # wider than a pen stroke
    paper = ndimage.gaussian_filter(ndimage.maximum_filter(gray, size=size), size / 2)
    return np.clip(1 - gray / np.maximum(paper, 0.05), 0, 1)


def to_ink(darkness: np.ndarray) -> np.ndarray:
    return (np.clip((darkness - INK_LOW) / (INK_HIGH - INK_LOW), 0, 1) * 255).astype(np.uint8)


# ---------- the printable sheet ----------

def homography(src, dst) -> np.ndarray:
    """3x3 matrix H with dst ~ H (src, 1), from 4 or more point pairs (direct linear transform)."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    h = np.linalg.svd(np.asarray(rows, np.float64))[2][-1].reshape(3, 3)
    return h / h[2, 2]


def find_markers(darkness: np.ndarray) -> np.ndarray:
    """Centres (x, y) of the four corner squares, ordered around the photo: top-left, top-right,
    bottom-right, bottom-left (as seen in the photo, whichever way the page is turned)."""
    h, w = darkness.shape
    blobs, n = ndimage.label(darkness > 0.5)
    candidates = []
    for k, (rows, cols) in enumerate(ndimage.find_objects(blobs), start=1):
        bh, bw = rows.stop - rows.start, cols.stop - cols.start
        side = max(bh, bw)
        if not 0.008 * max(h, w) <= side <= 0.1 * max(h, w) or not 0.6 <= bw / bh <= 1.65:
            continue
        area = (blobs[rows, cols] == k).sum()
        if area / (bh * bw) >= 0.7:
            cy, cx = ndimage.center_of_mass(blobs[rows, cols] == k)
            candidates.append((cols.start + cx, rows.start + cy, area))
    if len(candidates) < 4:
        raise ScanError("could not find the four black corner squares of the TULISANKU sheet - photograph "
                        "the whole sheet, flat and in good light (or choose 'Letters on any paper')")
    pts = np.array([c[:2] for c in candidates])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    chosen = [int(np.argmin(np.hypot(*(pts - c).T))) for c in corners]
    if len(set(chosen)) < 4:
        raise ScanError("could not tell the four corner squares apart - photograph the sheet from straight above")
    return pts[chosen]


def straighten(darkness: np.ndarray, markers: np.ndarray, px_per_mm: float) -> tuple:
    """Try the 4 ways the page can be turned; return (straight page, H) for the one whose
    printed title is where it belongs."""
    centres = [((l + r) / 2, (t + b) / 2) for l, t, r, b in marker_boxes()]
    page_order = np.array([centres[0], centres[1], centres[3], centres[2]])  # TL, TR, BR, BL around the page
    image = Image.fromarray((darkness * 255).astype(np.uint8))
    best = None
    for turn in range(4):
        h = homography(page_order * 2, np.roll(markers, -turn, axis=0))  # 2 px/mm preview
        preview = np.asarray(image.transform((round(PAGE_W * 2), round(PAGE_H * 2)), Image.Transform.PERSPECTIVE,
                                             (h / h[2, 2]).flatten()[:8], Image.Resampling.BILINEAR), np.float32) / 255
        title = preview[40:84, round(GRID_LEFT * 2):round((GRID_LEFT + 100) * 2)].mean()  # 20-42 mm from the top
        if best is None or title > best[0]:
            best = (title, turn)
    h = homography(page_order * px_per_mm, np.roll(markers, -best[1], axis=0))
    page = image.transform((round(PAGE_W * px_per_mm), round(PAGE_H * px_per_mm)), Image.Transform.PERSPECTIVE,
                           (h / h[2, 2]).flatten()[:8], Image.Resampling.BICUBIC)
    return np.asarray(page, np.float32) / 255, h


def read_sheet(photo: Image.Image) -> tuple:
    """-> ({char: ink crop}, straightened page as darkness 0..1)."""
    darkness = prepare(photo)
    page, _ = straighten(darkness, find_markers(darkness), PX_PER_MM)
    # the squares must come out square and in place, else the photo was not of the sheet
    l, t, r, b = (round(v * PX_PER_MM) for v in marker_boxes()[0])
    if page[t:b, l:r].mean() < 0.6:
        raise ScanError("this does not look like the TULISANKU sheet - use 'letters on any paper' instead")
    glyphs = {}
    min_ink = 0.004 * (BOX * PX_PER_MM) ** 2
    for char, (left, top) in box_positions().items():
        x0, y0 = round((left + INSET_MM) * PX_PER_MM), round((top + INSET_MM) * PX_PER_MM)
        x1, y1 = round((left + BOX - INSET_MM) * PX_PER_MM), round((top + BOX - INSET_MM) * PX_PER_MM)
        ink = to_ink(page[y0:y1, x0:x1])
        if (ink > 128).sum() >= min_ink:
            glyphs[char] = ink
    return glyphs, page


# ---------- letters on any paper ----------

def _merge(boxes: np.ndarray, areas: np.ndarray, height: float) -> list:
    """Groups of blob indices that belong to one letter (union-find over close, stacked blobs)."""
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = boxes[i], boxes[j]
            overlap = min(ax1, bx1) - max(ax0, bx0)
            gap = max(ay0, by0) - min(ay1, by1)  # < 0: they overlap vertically
            if gap > 0.6 * height:
                continue
            small, big = (i, j) if areas[i] < areas[j] else (j, i)
            sx = (boxes[small][0] + boxes[small][2]) / 2
            near = boxes[big][0] - 0.25 * height <= sx <= boxes[big][2] + 0.25 * height
            if overlap >= 0.5 * min(ax1 - ax0, bx1 - bx0) or (near and areas[small] < 0.25 * areas[big] and gap > 0):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _lines(boxes: np.ndarray) -> list:
    """Letter indices per line (top to bottom), each line left to right."""
    lines = []
    for i in np.argsort(boxes[:, 1]):
        y0, y1 = boxes[i, 1], boxes[i, 3]
        for line in lines:
            ly0, ly1 = np.median(boxes[line, 1]), np.median(boxes[line, 3])
            if min(y1, ly1) - max(y0, ly0) >= 0.5 * min(y1 - y0, ly1 - ly0):
                line.append(i)
                break
        else:
            lines.append([i])
    lines.sort(key=lambda line: np.median(boxes[line, 3]))
    return [sorted(line, key=lambda i: boxes[i, 0]) for line in lines]


def normalize(ink: np.ndarray, top: float, baseline: float, cap_height: float) -> np.ndarray:
    """A letter crop -> 64x64 (ink 0..1) like the training data: the line's capital height is
    CAP_HEIGHT px and the letter keeps its height above (or below) the line's baseline."""
    up = 4
    s = CAP_HEIGHT * up / cap_height
    h, w = ink.shape
    new_h, new_w = max(1, round(h * s)), max(1, round(w * s))
    if max(new_h, new_w) > 0.95 * SIZE * up:  # an unusually big letter: shrink it to fit
        f = 0.95 * SIZE * up / max(new_h, new_w)
        new_h, new_w = max(1, round(new_h * f)), max(1, round(new_w * f))
    glyph = Image.fromarray(ink).resize((new_w, new_h), Image.Resampling.LANCZOS)
    y = round(BASELINE_ROW * up + (top - baseline) * s)
    y = min(max(y, 0), SIZE * up - new_h)
    canvas = Image.new("L", (SIZE * up, SIZE * up), 0)
    canvas.paste(glyph, ((SIZE * up - new_w) // 2, y))
    return np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.BOX), np.float32) / 255


def read_photo(photo: Image.Image, reader=None, text: str = None) -> dict:
    """Whichever reader the photo needs: the printable sheet when its four corner squares are
    found, otherwise letters on any paper. -> {"mode": "sheet", "glyphs", "page"} or
    {"mode": "free", "letters", "darkness", "from_text"}."""
    try:
        glyphs, page = read_sheet(photo)
        if glyphs:
            return {"mode": "sheet", "glyphs": glyphs, "page": page}
    except ScanError:
        pass
    letters, darkness, from_text = read_freeform(photo, reader, text)
    return {"mode": "free", "letters": letters, "darkness": darkness, "from_text": from_text}


def read_freeform(photo: Image.Image, reader=None, text: str = None) -> tuple:
    """-> (letters in reading order [Detected], prepared darkness map, labels_from_text)."""
    darkness = prepare(photo)
    ink = to_ink(darkness)
    blobs, n = ndimage.label(ink > 100, structure=np.ones((3, 3)))
    if n == 0:
        raise ScanError("no writing found - use a dark pen and good light")
    boxes, areas = [], []
    h, w = ink.shape
    for k, (rows, cols) in enumerate(ndimage.find_objects(blobs), start=1):
        touches_edge = rows.start == 0 or cols.start == 0 or rows.stop == h or cols.stop == w
        huge = rows.stop - rows.start > 0.4 * h or cols.stop - cols.start > 0.4 * w  # the page's edge, ruled lines
        boxes.append((cols.start, rows.start, cols.stop, rows.stop))
        areas.append(0 if touches_edge or huge else int((blobs[rows, cols] == k).sum()))
    boxes, areas = np.array(boxes, np.float64), np.array(areas)
    big = areas >= 30
    if not big.any():
        raise ScanError("no writing found - use a dark pen and good light")
    keep = np.flatnonzero(areas >= max(8, 0.02 * np.median(areas[big])))
    if len(keep) > 4 * MAX_LETTERS:
        raise ScanError("too much on this photo - photograph only the letters, on plain paper")
    height = float(np.median(boxes[keep, 3] - boxes[keep, 1]))

    letters, letter_boxes, letter_areas = [], [], []
    for group in _merge(boxes[keep], areas[keep], height):
        members = keep[group]
        x0, y0 = boxes[members, 0].min(), boxes[members, 1].min()
        x1, y1 = boxes[members, 2].max(), boxes[members, 3].max()
        letters.append(members)
        letter_boxes.append((x0, y0, x1, y1))
        letter_areas.append(areas[members].sum())
    letter_boxes, letter_areas = np.array(letter_boxes), np.array(letter_areas)
    sizes = letter_boxes[:, 3] - letter_boxes[:, 1]
    real = (letter_areas >= 0.15 * np.median(letter_areas)) | (sizes >= 0.35 * np.median(sizes))  # not specks / commas
    order = [i for i in np.flatnonzero(real)]
    if len(order) > MAX_LETTERS:
        raise ScanError(f"found more than {MAX_LETTERS} letters - photograph fewer at a time")
    lines = _lines(letter_boxes[order])

    detected = []
    caps = []
    for line_no, line in enumerate(lines):
        idx = [order[i] for i in line]
        b = letter_boxes[idx]
        tall = (b[:, 3] - b[:, 1]) >= 0.5 * np.median(b[:, 3] - b[:, 1])
        baseline = float(np.median(b[tall, 3]))
        heights = baseline - b[:, 1]
        cap = float(np.percentile(heights, 85)) if len(idx) >= 4 else None
        caps.append(cap)
        for i in idx:
            x0, y0, x1, y1 = (int(v) for v in letter_boxes[i])
            own = np.isin(blobs[y0:y1, x0:x1], letters[i] + 1)
            crop = np.where(ndimage.binary_dilation(own, iterations=2), ink[y0:y1, x0:x1], 0).astype(np.uint8)
            detected.append((Detected(crop, (x0, y0, x1 - x0, y1 - y0), line=line_no), baseline))
    known = [c for c in caps if c]
    fallback = float(np.median(known)) if known else height
    for d, baseline in detected:
        d.cap = caps[d.line] or fallback
    letters_out = [d for d, _ in detected]

    typed = [c for c in (text or "") if c in CHARSET]
    from_text = bool(typed) and len(typed) == len(letters_out)
    if from_text:
        for d, c in zip(letters_out, typed):
            d.label, d.top3, d.confidence = c, [(c, 1.0)], 1.0
    elif reader is not None and letters_out:
        normalized = np.stack([normalize(d.ink, d.box[1], base, d.cap) for d, base in detected])
        index, prob = reader.top_k(normalized, 3)
        for d, ix, p in zip(letters_out, index, prob):
            d.top3 = [(CHARSET[i], float(q)) for i, q in zip(ix, p)]
            d.label, d.confidence = d.top3[0][0], float(p[0])
    return letters_out, darkness, from_text
