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
  1. ink blobs (connected components) of pen_ink: the cut-off adapted to the photo (a soft photo's
     faint strokes) and ruled lines taken out; drop specks, keep the small dots of i and j
  2. join the blobs of one letter: blobs that overlap horizontally and are close vertically
     (the dot of an i or j, a T's bar drawn apart, a k drawn in two strokes)
  3. sort the letters into lines (vertical overlap) and each line left to right
  4. for the classifier, place every letter like the training data: scaled so the line's
     capital height is 36 px, with its bottom where it sits relative to the line's baseline,
     so size and position still tell c from C and o from O
  5. label: the character classifier's top 3; or, if the person typed what they wrote and the
     number of letters matches, the typed text in reading order
  6. punctuation (the classifier only knows 0-9, A-Z, a-z): small marks are read by their shape
     and where they sit on their line (_punctuation): a dot on the line ".", a mark hanging just
     below it ",", a short tick near the top "'" (two side by side: a quote), a flat dash at
     middle height "-", two small marks stacked ":" / ";", and a stroke with a dot BELOW it
     "!" (thin) or "?" (curved, wider) - an i or j has its dot above. They are kept with their
     place on the line (Detected.placed), so the font can use the person's own punctuation.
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
READ_PUNCTUATION = ".,:;-'\"!?()"   # punctuation the person can type in "What did you write?"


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
    extra: bool = False              # with typed text: a mark that matched no typed character
    kind: str = "letter"             # "letter", or "punct" (read by shape, see _punctuation)
    placed: np.ndarray = None        # 64x64 (ink 0..1) in the dataset layout: size and place on the line kept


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


def pen_ink(darkness: np.ndarray) -> np.ndarray:
    """Letters on any paper: darkness -> ink, adapted to the photo. A small or soft photo (one sent
    through a chat app) blurs thin pen strokes into the paper, so they come out lighter than the
    fixed cut-off and letters fall apart. Here:
      1. the printed lines of lined paper: long horizontal structures (a grey opening 4% of the photo
         wide); a pixel no darker than the line it is on is not ink, so a letter never joins a line
      2. the cut-off between ink and paper: half as dark as the photo's strongest pen strokes, never
         below the ruled lines (+0.06) and never above the usual cut-off (a clear photo reads as before)
      3. the letters: brightened later, one by one, if they are faint (read_freeform)
    Ink is 100 at the cut-off, as to_ink is at its fixed one."""
    # (measured on a copy thickened 2 px up and down, so a line still counts when the photo is tilted
    # a little and it drifts a pixel or two across the window)
    thick = ndimage.maximum_filter(darkness, size=(5, 1))
    lines = ndimage.grey_opening(thick, size=(1, max(31, round(0.04 * max(darkness.shape)))))
    on_lines = lines[lines > 0.05]
    rule = float(np.percentile(on_lines, 99)) if on_lines.size > 100 else 0.0
    # (a line's darkness varies along it, and the opening finds its lightest stretch: the margin grows
    # with the line's darkness; a pen stroke crossing a line is far darker than both)
    pen = np.where(darkness > lines + np.maximum(0.05, 0.3 * lines), darkness, 0)
    strokes = pen[pen > rule + 0.06]
    strong = float(np.percentile(strokes, 99.5)) if strokes.size > 50 else 1.0
    usual = INK_LOW + 100 / 255 * (INK_HIGH - INK_LOW)
    cut = float(np.clip(max(rule + 0.06, 0.5 * strong), 0.28, usual))
    low = cut - (usual - INK_LOW)
    return (np.clip((pen - low) / (INK_HIGH - INK_LOW), 0, 1) * 255).astype(np.uint8)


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
            small, big = (i, j) if areas[i] < areas[j] else (j, i)
            (sx0, sy0, sx1, sy1), (bx0_, by0_, bx1_, by1_) = boxes[small], boxes[big]
            # a dot can sit up to a letter height above a thin stem (i, j); other marks 0.6
            # (drawn as a dot or a short dash, as heavy as the stem itself)
            dot = sy1 <= by0_ and max(sx1 - sx0, sy1 - sy0) < 0.5 * height and bx1_ - bx0_ < 0.7 * (by1_ - by0_)
            if gap > (1.0 if dot else 0.6) * height:
                continue
            # a small mark low down at the side of a letter (a comma tucked under the letter before
            # it) is not part of it; a dot centred under a stroke (! ?) still is
            bh_, sh_ = by1_ - by0_, sy1 - sy0
            low_side = sy0 > by1_ - 0.25 * bh_ and abs((sx0 + sx1) / 2 - (bx0_ + bx1_) / 2) > 0.3 * (bx1_ - bx0_)                 and (max(sx1 - sx0, sh_) < 0.35 * bh_ or (sy1 > by1_ + 0.1 * bh_ and max(sx1 - sx0, sh_) < 0.7 * bh_))
            if low_side:
                continue
            sx = (boxes[small][0] + boxes[small][2]) / 2
            near = boxes[big][0] - 0.25 * height <= sx <= boxes[big][2] + 0.25 * height
            if overlap >= 0.5 * min(ax1 - ax0, bx1 - bx0) or (near and gap > 0 and (dot or areas[small] < 0.25 * areas[big])):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _skew(boxes: np.ndarray) -> float:
    """How much the writing slopes in the photo (dy per dx): the slope along which the letters'
    bottoms line up best (the sharpest histogram of bottoms with the slope taken out)."""
    cx, bottom = (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]
    h = float(np.median(boxes[:, 3] - boxes[:, 1]))
    best_score, best_slope = -1.0, 0.0
    for slope in np.tan(np.radians(np.arange(-20, 20.01, 0.5))):
        y = bottom - slope * cx
        counts = np.bincount(((y - y.min()) / (0.35 * h)).astype(int))
        score = float((counts.astype(np.float64) ** 2).sum())
        if score > best_score:
            best_score, best_slope = score, float(slope)
    return best_slope


def _lines(boxes: np.ndarray, slope: float) -> list:
    """Letter indices per line (top to bottom), each line left to right, by chaining neighbours:
    every letter links to the nearest letter on its right (within 4 letter heights) whose middle
    is within half a letter height of its own; linked letters form a line. Neighbours are close,
    so a tilted, curved or perspective-distorted page keeps its lines together, and lines about
    two letter heights apart never link. (One slope for the whole photo cut a sloping line in two.)"""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    hs = boxes[:, 3] - boxes[:, 1]
    h = float(np.median(hs))
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        dx = cx - cx[i]
        close = (dx > 0) & (dx < 4 * h) & (np.abs(cy - (cy[i] + slope * dx)) < 0.6 * np.maximum(hs, hs[i]))
        if close.any():
            j = int(np.flatnonzero(close)[np.argmin(dx[close])])
            parent[find(i)] = find(j)
    lines = {}
    for i in range(len(boxes)):
        lines.setdefault(find(i), []).append(i)
    lines = list(lines.values())
    # words far apart on one row ("Albert      Mario") chain into two pieces: join pieces side by
    # side (no horizontal overlap) whose letters sit at the same height, following the slope
    level = lambda line: float(np.median(cy[line] - slope * cx[line]))
    joined = True
    while joined:
        joined = False
        for a in range(len(lines)):
            for b in range(a + 1, len(lines)):
                la, lb = lines[a], lines[b]
                apart = boxes[la, 2].max() < boxes[lb, 0].min() or boxes[lb, 2].max() < boxes[la, 0].min()
                if apart and abs(level(la) - level(lb)) < 0.5 * h:
                    lines[a] = la + lb
                    del lines[b]
                    joined = True
                    break
            if joined:
                break
    lines.sort(key=lambda line: np.median(boxes[line, 3] - slope * cx[line]))
    return [sorted(line, key=lambda i: cx[i]) for line in lines]


def _local_baselines(b: np.ndarray, h: float) -> np.ndarray:
    """Where the writing's baseline is under each letter of a line: from the bottoms of the
    letters near it (within 4 letter heights), the ones hanging below (g, j, p, q, y) left out.
    Local, because a photographed line is often curved (a page bending towards the binding):
    one straight baseline put the letters at both ends of a line far off it."""
    cx, bottom = (b[:, 0] + b[:, 2]) / 2, b[:, 3]
    bases = np.empty(len(b))
    for k in range(len(b)):
        near = bottom[np.abs(cx - cx[k]) < 4 * h]
        guess = np.percentile(near, 40)              # hanging letters have the largest bottoms
        on_line = near[np.abs(near - guess) < 0.25 * h]
        bases[k] = float(np.median(on_line)) if len(on_line) else guess
    return bases


def _punctuation(parts: np.ndarray, base: float, cap: float, small_only: bool = False):
    """The punctuation mark a group of blobs is, from its shape and its place on the line, or None.
    parts: the blobs' boxes [(x0, y0, x1, y1)] (photo pixels, y down); base: the line's baseline
    under it; cap: the line's capital height. small_only: only the marks that cannot be a letter
    (for groups the size of a letter: - ! ?)."""
    parts = np.asarray(parts, np.float64)
    up = lambda y: (base - y) / cap                        # height above the baseline, in capitals
    size = lambda p: ((p[2] - p[0]) / cap, (p[3] - p[1]) / cap)
    if len(parts) == 1:
        w, h = size(parts[0])
        top, bottom = up(parts[0][1]), up(parts[0][3])
        if w >= 2 * h and h < 0.25 and 0.15 <= w <= 1.0 and 0.15 <= (top + bottom) / 2 <= 0.75:
            return "-"
        if small_only:
            return None
        if max(w, h) < 0.35 and -0.15 <= bottom <= 0.25 and top < 0.45:
            return "," if bottom < -0.08 and h > 1.3 * w else "."
        if h < 0.6 and w < 0.35 and -0.6 < bottom < -0.05 and top < 0.45 and h > 1.3 * w:
            return ","
        if h < 0.55 and w < 0.3 and bottom > 0.45 and top < 1.35:
            return "'"
        return None
    if len(parts) == 2:
        a, b = sorted(parts, key=lambda p: p[1])            # a starts higher than b
        (aw, ah), (bw, bh) = size(a), size(b)
        stacked = a[3] <= b[1] + 0.05 * cap and min(a[2], b[2]) - max(a[0], b[0]) > -0.2 * cap
        if not stacked:
            return None
        b_bottom = up(b[3])
        dot = 0.06 <= min(bw, bh) and max(bw, bh) < 0.35 and 0.4 <= bw / bh <= 2.5  # a real dot, not a speck
        if ah >= 0.6 and dot and b[1] > a[3] and -0.2 <= b_bottom <= 0.25:
            return "!" if aw < 0.35 * ah else "?"           # a dot BELOW a stroke, with a gap (an i has it above)
        if not small_only and max(aw, ah) < 0.35 and max(bw, bh) < 0.6 and -0.6 <= b_bottom <= 0.25                 and up(a[3]) > 0.2 and up(a[1]) < 1.0:
            if b_bottom < -0.08 and bh > 1.3 * bw and up(b[1]) < 0.35:
                return ";"                                  # a comma under a dot
            if max(bw, bh) < 0.35 and 0.4 <= bw / max(bh, 1e-6) <= 2.5:
                return ":"                                  # two dots (an i's stem is tall and thin)
    return None


# Letters whose capital has the same shape, only bigger: size decides the case.
SAME_SHAPE = set("cosuvwxz")
# Letters whose lowercase hangs below the line: how far it hangs decides the case.
HANGING = {"y": "Y", "p": "P"}
# Letters whose case cannot be seen from their shape alone: they do not vote on a word's case.
CASE_BLIND = SAME_SHAPE | set(HANGING) | {"l", "i", "j", "k"}


def in_context(letters: list, probs: np.ndarray) -> np.ndarray:
    """Use what a person reading the line would use, on top of the classifier's probabilities:
      words      in a word of letters a digit is 7x less likely, and in a word of digits a letter
                 (o vs 0, S vs 5, g vs 9 - but a clear 7 among letters stays a 7); words are split
                 where the gap is wider than half a letter and than 1.8x the line's usual gap
                 (widely spaced writing, "A l b e r t", is still one word)
      size       c o s u v w x z: in a line with small and tall letters (its 85th height
                 percentile > 1.25 x its 25th), below the middle of the two -> lowercase; in
                 a line of one height (all capitals, all small) the word decides, as for l / I
      hanging    y, p: hanging below the baseline -> lowercase, else capital
      l / I      in a word of mostly capitals -> I, else l; only letters whose case can be seen
                 from their shape vote (the line's, if the word has none), and a tie is lowercase
    letters: Detected with .line, .box, .baseline_at (x -> y) and .cap set. Returns new probabilities."""
    probs = probs.copy()
    index = {c: i for i, c in enumerate(CHARSET)}
    by_line = {}
    for k, d in enumerate(letters):
        by_line.setdefault(d.line, []).append(k)
    for line in by_line.values():
        h = float(np.median([letters[k].box[3] for k in line]))
        above = np.array([letters[k].baseline_at(letters[k].box[0] + letters[k].box[2] / 2) - letters[k].box[1]
                          for k in line])
        q25, q85 = np.percentile(above, 25), np.percentile(above, 85)
        two_heights = q85 > 1.25 * q25
        middle = (q25 + q85) / 2
        gaps = np.array([letters[b].box[0] - (letters[a].box[0] + letters[a].box[2]) for a, b in zip(line, line[1:])])
        split = max(0.5 * h, 1.8 * float(np.median(gaps))) if len(gaps) >= 3 else 0.5 * h
        words, word = [], [line[0]]
        for b, gap in zip(line[1:], gaps):
            if gap > split:
                words.append(word)
                word = []
            word.append(b)
        words.append(word)

        def capitals(ks):
            votes = [CHARSET[int(np.argmax(probs[k]))] for k in ks]
            votes = [c for c in votes if c.isalpha() and c.lower() not in CASE_BLIND]
            return np.mean([c.isupper() for c in votes]) if votes else None

        line_upper = capitals(line)
        for word in words:
            if len(word) >= 2:  # a lone character has no word around it to judge by
                digit_share = probs[word, :10].sum(axis=1).mean()
                if digit_share > 0.5:
                    probs[np.ix_(word, range(10, len(CHARSET)))] /= 7
                else:
                    probs[np.ix_(word, range(10))] /= 7
            upper = capitals(word)
            upper = line_upper if upper is None else upper
            upper = 0.0 if upper is None else upper
            for k in word:
                d = letters[k]
                x, y, w, hh = d.box
                base = d.baseline_at(x + w / 2)
                for low, cap in [(c, c.upper()) for c in SAME_SHAPE] + list(HANGING.items()) + [("l", "I")]:
                    lo, up = index[low], index[cap]
                    total = probs[k, lo] + probs[k, up]
                    if total < 0.3:  # not one of these two
                        continue
                    if low in SAME_SHAPE:
                        lower = (base - y) < middle if two_heights else upper < 0.5
                    elif low in HANGING:
                        lower = (y + hh - base) > 0.2 * d.cap
                    else:
                        lower = upper < 0.5
                    probs[k, lo], probs[k, up] = (total, 0.0) if lower else (0.0, total)
    return probs / probs.sum(axis=1, keepdims=True).clip(1e-9)


def align_text(probs: np.ndarray, typed: str, skip_letter: float = 4.0, skip_typed: float = 6.0) -> list:
    """Match the typed characters to the letters found, in reading order (like aligning two DNA
    sequences): pairing a letter with a typed character costs -log P(that character), skipping a
    letter (a smudge, a mark that is not a letter) costs skip_letter, skipping a typed character
    (a letter the reader missed) costs skip_typed. -> [(letter index, typed index)] pairs."""
    n, m = len(probs), len(typed)
    cost = -np.log(np.clip(probs[:, [CHARSET.index(c) for c in typed]], 1e-6, 1.0))
    total = np.full((n + 1, m + 1), np.inf)
    total[0, :] = np.arange(m + 1) * skip_typed
    total[:, 0] = np.arange(n + 1) * skip_letter
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            total[i, j] = min(total[i - 1, j - 1] + cost[i - 1, j - 1],
                              total[i - 1, j] + skip_letter, total[i, j - 1] + skip_typed)
    pairs, i, j = [], n, m
    while i and j:
        if np.isclose(total[i, j], total[i - 1, j - 1] + cost[i - 1, j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif np.isclose(total[i, j], total[i - 1, j] + skip_letter):
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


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
    ink = pen_ink(darkness)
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
    floor = max(8, 0.02 * np.median(areas[big]))
    keep = np.flatnonzero(areas >= floor)
    if len(keep) > 4 * MAX_LETTERS:
        raise ScanError("too much on this photo - photograph only the letters, on plain paper")
    height = float(np.median(boxes[keep, 3] - boxes[keep, 1]))
    # the dot of an i or j can be only a few pixels, below the speck floor: keep a small, dark mark
    # that sits just above a kept stroke, where a dot would be (without this, i and j lost their dots)
    stems = keep[(boxes[keep, 3] - boxes[keep, 1]) >= 0.3 * height]
    dots = []
    for k in np.flatnonzero((areas >= 3) & (areas < floor)):
        x0, y0, x1, y1 = boxes[k]
        if max(x1 - x0, y1 - y0) > 0.5 * height:
            continue
        rows, cols = slice(int(y0), int(y1)), slice(int(x0), int(x1))
        if ink[rows, cols][blobs[rows, cols] == k + 1].mean() < 150:  # faint: a speck of paper texture
            continue
        cx, s = (x0 + x1) / 2, stems
        gap = boxes[s, 1] - y1
        thin = (boxes[s, 2] - boxes[s, 0]) < 0.7 * (boxes[s, 3] - boxes[s, 1])
        if ((boxes[s, 0] - 0.25 * height <= cx) & (cx <= boxes[s, 2] + 0.25 * height)
                & (gap > 0) & (gap < np.where(thin, 1.0, 0.6) * height)).any():
            dots.append(k)
    keep = np.sort(np.concatenate([keep, np.array(dots, int)]))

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
    def crop(members):
        x0, y0 = int(boxes[members, 0].min()), int(boxes[members, 1].min())
        x1, y1 = int(boxes[members, 2].max()), int(boxes[members, 3].max())
        own = np.isin(blobs[y0:y1, x0:x1], np.asarray(members) + 1)
        return np.where(ndimage.binary_dilation(own, iterations=2), ink[y0:y1, x0:x1], 0).astype(np.uint8)

    crops = {i: crop(letters[i]) for i in np.flatnonzero(real)}
    # faint marks (writing showing through from the other side of the page, pencil smudges) are
    # much lighter than the pen: drop letters whose ink is far lighter than the typical letter's
    strength = {i: float(np.median(c[c > 100])) if (c > 100).any() else 0.0 for i, c in crops.items()}
    typical = float(np.median(list(strength.values())))
    order = [i for i in crops if strength[i] >= 0.6 * typical]
    # the small marks left over may be punctuation (read by shape once the lines are known)
    small = {i: crop(letters[i]) for i in np.flatnonzero(~real)}
    small = {i: c for i, c in small.items() if (c > 100).any() and np.median(c[c > 100]) >= 0.6 * typical}
    # the letters that are left are real: a faint one (a light pen, a soft photo) is brightened so its
    # strokes are as dark as a normal pen's, for the classifier (trained on solid strokes) and the font
    for i in order:
        c = crops[i]
        strokes = c[c > 50]
        level = float(np.percentile(strokes, 90)) if strokes.size else 255.0
        if level < 255:
            crops[i] = np.clip(c.astype(np.float32) * 255 / max(level, 128), 0, 255).astype(np.uint8)
    if not order:
        raise ScanError("no writing found - use a dark pen and good light")
    if len(order) > MAX_LETTERS:
        raise ScanError(f"found more than {MAX_LETTERS} letters - photograph fewer at a time")
    slope = _skew(letter_boxes[order])

    def build_lines(order):
        """-> (Detected letters in reading order, their group indices), with baselines and capital heights."""
        detected, caps, groups = [], [], []
        for line_no, line in enumerate(_lines(letter_boxes[order], slope)):
            idx = [order[i] for i in line]
            b = letter_boxes[idx]
            bases = _local_baselines(b, height)
            caps.append(float(np.percentile(bases - b[:, 1], 85)) if len(idx) >= 4 else None)
            for i, base in zip(idx, bases):
                x0, y0, x1, y1 = (int(v) for v in letter_boxes[i])
                d = Detected(crops[i], (x0, y0, x1 - x0, y1 - y0), line=line_no)
                d.baseline_at = lambda x, base=base: base  # the local baseline under this letter
                detected.append(d)
                groups.append(i)
        known = [c for c in caps if c]
        fallback = float(np.median(known)) if known else height
        for d in detected:
            d.cap = caps[d.line] or fallback
        return detected, groups

    detected, groups = build_lines(order)
    # ticks (' and ") float high above their line, where no letter is; a few of them can even form a
    # "line" of their own. Set them aside as marks and rebuild the lines from the letters alone.
    per_line = np.bincount([d.line for d in detected])
    line_base = {n: float(np.median([d.baseline_at(0) for d in detected if d.line == n])) for n in set(per_line.nonzero()[0])}
    def floats(d):
        """Above the middle of its own line, or (a few marks on a "line" of their own) just above another
        line (a tick) or hanging from its baseline (a comma)."""
        bottom = d.box[1] + d.box[3]
        if line_base[d.line] - bottom > 0.45 * d.cap:
            return True
        return per_line[d.line] <= 4 and any(0.45 * d.cap < b - bottom < 1.3 * d.cap or abs(d.box[1] - b) < 0.3 * d.cap
                                             for n, b in line_base.items() if n != d.line and per_line[n] > 4)

    aside = [i for d, i in zip(detected, groups)
             if d.box[3] < 0.6 * d.cap and d.box[2] < 0.35 * d.cap and d.box[3] > 1.3 * d.box[2]
             and floats(d)]
    if aside and len(aside) < len(order):
        order = [i for i in order if i not in aside]
        small.update({i: crops[i] for i in aside})
        detected, groups = build_lines(order)

    # punctuation: letter-sized groups that are a dash, ! or ?; small marks near a line
    for d, i in zip(detected, groups):
        mark = _punctuation(boxes[letters[i]], d.baseline_at(0), d.cap, small_only=True)
        if mark:
            d.kind, d.label, d.top3, d.confidence = "punct", mark, [(mark, 1.0)], 1.0
    centres = np.array([(d.box[0] + d.box[2] / 2, d.baseline_at(0) - 0.4 * d.cap) for d in detected])
    marks = []
    for i, c in small.items():
        x0, y0, x1, y1 = letter_boxes[i]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        near = np.flatnonzero(np.abs(centres[:, 0] - mx) < 4 * height)
        if not len(near):
            continue
        k = near[np.argmin(np.abs(centres[near, 1] - my))]  # the line it belongs to
        base, cap = detected[k].baseline_at(0), detected[k].cap
        if not base - 1.4 * cap <= my <= base + 0.7 * cap:
            continue
        mark = _punctuation(boxes[letters[i]], base, cap)
        # unread marks are kept too: typed text can still say what they are (see below)
        m = Detected(c, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), label=mark, top3=[(mark, 1.0)] if mark else [],
                     line=detected[k].line, kind="punct")
        m.baseline_at, m.cap = (lambda x, base=base: base), cap
        marks.append(m)
    # two ticks side by side are one double quote
    marks.sort(key=lambda m: (m.line, m.box[0]))
    for a, b in zip(marks, marks[1:]):
        if a.label == b.label == "'" and a.line == b.line and b.box[0] - (a.box[0] + a.box[2]) < 0.6 * a.cap:
            _join(a, b)
            a.label, a.top3 = '"', [('"', 1.0)]
    marks = [m for m in marks if m.kind != "gone"]
    detected = sorted(detected + marks, key=lambda d: (d.line, d.box[0]))
    for d in detected:
        d.placed = normalize(d.ink, d.box[1], d.baseline_at(d.box[0] + d.box[2] / 2), d.cap)

    typed = [c for c in (text or "") if c in CHARSET]
    from_text = False
    letters_found = [d for d in detected if d.kind == "letter"]
    if reader is not None and letters_found:
        normalized = np.stack([d.placed for d in letters_found])
        raw = reader.probs(normalized)
        probs = in_context(letters_found, raw)
        offered = 0.9 * probs + 0.1 * raw  # the guesses shown keep the other case / the digit as options
        for d, p, q in zip(letters_found, probs, offered):
            best = int(np.argmax(p))
            others = [i for i in np.argsort(q)[::-1] if i != best][:2]
            d.top3 = [(CHARSET[i], float(q[i])) for i in [best, *others]]
            d.label, d.confidence = CHARSET[best], float(p[best])
        if typed:  # the person typed what they wrote: those labels win wherever the text fits
            # (matched on mostly the context-checked probabilities, with a little of the plain
            # classifier's, so a wrong case or letter/digit call cannot make a typed letter unmatchable)
            pairs = align_text(offered, "".join(typed))
            if len(pairs) >= 0.8 * len(typed):
                from_text = True
                matched = set()
                for k, j in pairs:
                    d = letters_found[k]
                    d.label, d.top3, d.confidence = typed[j], [(typed[j], 1.0)], 1.0
                    matched.add(k)
                for k, d in enumerate(letters_found):
                    d.extra = k not in matched  # a mark that matches nothing typed
                _typed_punctuation(detected, text, typed, {k: j for k, j in pairs}, letters_found)
    elif typed and len(typed) == len(letters_found):
        from_text = True
        for d, c in zip(letters_found, typed):
            d.label, d.top3, d.confidence = c, [(c, 1.0)], 1.0
        _typed_punctuation(detected, text, typed, dict(enumerate(range(len(typed)))), letters_found)
    # marks that are still unread are not shown
    detected = [d for d in detected if d.kind == "letter" or d.label]
    return detected, darkness, from_text


def _join(a: Detected, b: Detected):
    """Put mark b's ink into mark a (one crop over both boxes); b is dropped."""
    x0, y0 = min(a.box[0], b.box[0]), min(a.box[1], b.box[1])
    x1, y1 = max(a.box[0] + a.box[2], b.box[0] + b.box[2]), max(a.box[1] + a.box[3], b.box[1] + b.box[3])
    both = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for m in (a, b):
        part = both[m.box[1] - y0:m.box[1] - y0 + m.ink.shape[0], m.box[0] - x0:m.box[0] - x0 + m.ink.shape[1]]
        np.maximum(part, m.ink[:part.shape[0], :part.shape[1]], out=part)
    a.ink, a.box = both, (x0, y0, x1 - x0, y1 - y0)
    b.label, b.kind = None, "gone"


def _typed_punctuation(detected: list, text: str, typed: list, pairs: dict, letters_found: list):
    """The person typed what they wrote: every typed punctuation mark is matched to a mark found
    between the letters typed before and after it (the first one there, in reading order).
    The typed text decides: marks read by shape that it does not mention are left unread.
    pairs: {index in letters_found: index in typed}."""
    order = {id(d): n for n, d in enumerate(detected)}
    at = {j: order[id(letters_found[k])] for k, j in pairs.items()}  # typed letter -> place in reading order
    candidates = [d for d in detected if d.kind == "punct" or d.extra]
    for d in candidates:
        if d.kind == "punct":  # an unmatched letter keeps its own label (shown as left out)
            d.label, d.top3 = None, []
    used, letter_no = set(), -1
    for ch in text:
        if ch in CHARSET:
            letter_no += 1
            continue
        if ch not in READ_PUNCTUATION:
            continue
        before = max((at[j] for j in at if j <= letter_no), default=-1)
        after = min((at[j] for j in at if j > letter_no), default=len(detected))
        free = [d for d in candidates if id(d) not in used and before < order[id(d)] < after]
        if not free:
            continue
        d = free[0]
        d.kind, d.label, d.top3, d.confidence, d.extra = "punct", ch, [(ch, 1.0)], 1.0, False
        used.add(id(d))
        # a mark of two pieces found as two (the dots of a colon, the ticks of a quote): join the second
        if ch in ':;"' and len(free) > 1:
            e = free[1]
            if e.line == d.line and abs((e.box[0] + e.box[2] / 2) - (d.box[0] + d.box[2] / 2)) < 0.6 * d.cap:
                _join(d, e)
                d.placed = normalize(d.ink, d.box[1], d.baseline_at(d.box[0] + d.box[2] / 2), d.cap)
                used.add(id(e))
