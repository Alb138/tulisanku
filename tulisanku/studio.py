"""TULISANKU studio: one person's letters -> AI versions -> the alphabet the font is built from.

A session keeps, in memory only, the person's 64x64 letters and their style code. The app
can then make more versions and rebuild the font when a slider moves, without the drawings.

Versions (alternative alphabets to choose from, whole or letter by letter):
  "gan"          the GAN's alphabet: fast, and the version evaluated most
  "diffusion-N"  the diffusion model's alphabet from noise seed N. Each seed is a different,
                 equally plausible way to write the missing letters in the same style. The app
                 offers one (N_DIFFUSION): on the 32 drawn sessions the diffusion alphabets read
                 correctly 64-71% of the time against the GAN's 89% (it draws every letter from
                 its own noise and covers all the training styles, odd scripts and display fonts
                 included), so it is there for variety and as spare letters for the audit. One
                 version instead of three: ready sooner and on less memory, for 1 point of
                 readability after the audit (0.918 vs 0.929 on the drawn sessions, -1.0 +- 0.8;
                 style 0.922 vs 0.920).
  "gan-N"        without a usable diffusion model: the GAN with the person's style code blended
                 half-way towards the N-th most similar NIST writer's code. Random nudges barely
                 changed the letters (the generator ignores most directions of its 256-number
                 code); real writers' codes lie in the directions it does use.
Every version is cleaned the same way as the evaluated GAN (specks and haze removed).

Dots of i and j: the GAN often draws them faint (it is unsure where exactly the dot goes),
and faint ink is lost when outlines are traced at half intensity (and by the clean-up). So in
every AI-written i/j, a faint dot above the stem is strengthened, or a round dot is added if
there is none (restore_dot). Measured on NIST validation writers by scripts/evaluate_studio.py.

Audit and fix (audit): the finished font is drawn back into images (Pillow's FreeType renderer,
in the dataset layout) and every AI-written character is checked: is it there at all, does it
fit on the line, does it sit on the line (not floating above it, not hanging below unless it is
g j p q y J Q f), is it in one piece (two for i and j), and does our character classifier read
it as the intended character (look-alikes such as o/O/0 count as right)? A failing character is
tried in the other versions; the first version that passes replaces it, and characters no
version fixes are reported, so the person can pick or reshape them.

A clearer style, suggested (suggest_strength): from a few letters with strong features (very
small lowercase, a very thin pen, a name instead of a pangram), the GAN at full style can break
many of the letters it has never seen (on the 32 drawn sessions with 5 letters, 11 had 28-88% of
their AI letters fail the check). Pulling the style towards average handwriting fixes them (one
photo of a name: 51% failing at 1.0, 8% at 0.75), but the letters look less like the person:
for the 14 drawn sessions it applies to, readable AI letters 0.852 -> 0.936 and style percentile
0.860 -> 0.613 (scripts/evaluate_studio.py --set drawn, with the quality check). So the app
starts at full style and, when more than START_FAILS of the GAN's letters fail, offers the
highest strength at which at most START_FAILS fail; the person decides.

Tidy (tulisanku.neatness.tidy): every AI-written letter is evened out towards the person's own
slant, letter sizes, place on the line and pen width (the median over the letters they wrote),
within small limits. On the 32 drawn sessions (5 letters each, scripts/evaluate_neatness.py) it
halved the spread of slant over the AI's letters and cut that of size by 30-60% and of the place
on the line by 40%, with readability and style unchanged. compose() applies it, so the font, the
previews and the quality check all see the tidied letters.

Style strength s (the AI slider): code = mean + s * (code - mean), where mean is the average
style code of NIST training writers (scripts/style_stats.py). s < 1 moves the AI letters
towards average handwriting (plainer); s > 1 exaggerates what makes the person's handwriting
theirs. The letters the person drew are never changed.
"""
import io
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .adapt import AdaptedGan
from .charset import CHARSET
from .diffusion_model import DiffusionModel
from .font import Design, font_bytes, make_font
from .legibility import GROUP
from .neatness import tidy
from .nist import BASELINE_ROW, CAP_HEIGHT, SIZE

RENDER_PX = round(1000 * CAP_HEIGHT / 700)  # font size at which a capital (700 units) is CAP_HEIGHT px tall

ALL = np.arange(len(CHARSET))
STRENGTH_LIMITS = (0.5, 1.3)  # at 1.5 strokes broke up and legibility fell (0.88 -> 0.68 on a test writer)
START_STEPS = (1.0, 0.9, 0.8, 0.75, 0.65, 0.5)  # strengths tried for the suggestion, most like the person first
START_FAILS = 0.15      # suggest the first of them at which at most this share of AI letters fails
SITS_LOW = "gjpqyJQf"   # characters that may hang below the line
OFF_LINE = 0.3          # floating above / hanging below the line by more than this x capital height
N_VERSIONS = 3          # "gan-N" alternatives besides "gan" (no diffusion model)
N_DIFFUSION = 1         # "diffusion-N" alternatives besides "gan" (see the notes above)
BLEND = 0.5             # "gan-N" fallback versions: how far towards the similar writer's code


@dataclass
class Session:
    images: np.ndarray   # [62, 64, 64] uint8, ink = 255: the person's letters (place_writer format)
    drawn: np.ndarray    # [62] bool: which characters the person drew
    code: torch.Tensor   # [1, style_dim] GAN style code read from the drawn letters
    created: float = field(default_factory=time.time)
    cache: dict = field(default_factory=dict)  # (version, strength) -> [62, 64, 64] float16 AI alphabet
    edits: dict = field(default_factory=dict)  # char -> outline polygons (font units) from the glyph editor
    marks: dict = field(default_factory=dict)  # punctuation char -> 64x64 image (ink 0..1) from the photo
    large: dict = field(default_factory=dict)  # char -> the person's letter at 256 px (uint8), for the font
    job: int = 0                               # background version making: newest job number
    job_strength: float = None                 # ... and the style strength it is making versions for
    errors: dict = field(default_factory=dict)  # version -> why it could not be made


class Studio:
    """Generation is the only part that needs the models: each model has its own lock, so the GAN
    (instant) never waits for a diffusion version (~12 s on the laptop), and building fonts,
    composing alphabets and the quality check never wait for either once the versions exist."""

    def __init__(self, gan: AdaptedGan, diffusion: DiffusionModel = None, style_stats: Path = None,
                 restore_dots: bool = True, tidy: float = 1.0, n_diffusion: int = N_DIFFUSION):
        self.gan = gan
        self.n_diffusion = n_diffusion
        self.tidy = tidy  # how far tidy() evens out the AI's letters (0 = off)
        self.gan_lock, self.diffusion_lock = threading.Lock(), threading.Lock()
        self.restore_dots = restore_dots
        self.diffusion = diffusion if diffusion is not None and diffusion.shares_gan_code else None
        stats = torch.load(style_stats) if style_stats and Path(style_stats).exists() else {}
        self.mean = stats.get("mean")
        self.writer_codes = stats.get("codes")

    @property
    def versions(self) -> list:
        """Version names offered to the person, the default ("gan") first."""
        if self.diffusion is not None:
            return ["gan", *(f"diffusion-{i}" for i in range(self.n_diffusion))]
        return ["gan", *(f"gan-{i + 1}" for i in range(N_VERSIONS))] if self.writer_codes is not None else ["gan"]

    @property
    def has_strength(self) -> bool:
        return self.mean is not None

    def start(self, images: np.ndarray, drawn: np.ndarray) -> Session:
        with self.gan_lock:
            code = self.gan.style_code(images[np.flatnonzero(drawn)]).cpu()
        return Session(images, drawn, code)

    @staticmethod
    def _key(version: str, strength: float) -> tuple:
        return version, round(float(np.clip(strength, *STRENGTH_LIMITS)), 2)

    def ready(self, session: Session, version: str, strength: float = 1.0) -> bool:
        return self._key(version, strength) in session.cache

    def prepare(self, session: Session, strength: float = 1.0):
        """Make every version in a background thread, one after another, so they appear as they
        are ready. A newer call (another style strength) makes the older job stop before its next version."""
        strength = self._key("gan", strength)[1]
        if session.job_strength == strength:
            return
        session.job += 1
        session.job_strength = strength
        job = session.job

        def work():
            for version in self.versions:
                if session.job != job:
                    return
                try:
                    self.alphabet(session, version, strength)
                except Exception as e:  # shown as "could not be made"; the other versions go on
                    session.errors[version] = str(e)

        threading.Thread(target=work, daemon=True).start()

    def _code(self, session: Session, strength: float, neighbour: int = None) -> torch.Tensor:
        """The style code to draw with: blended with the n-th most similar writer (if asked),
        then scaled around the average by the style strength."""
        code = session.code
        if neighbour is not None:
            nearest = (self.writer_codes - code).norm(dim=1).argsort()
            code = code + BLEND * (self.writer_codes[nearest[neighbour - 1]][None] - code)
        if strength != 1 and self.mean is not None:
            code = self.mean + strength * (code - self.mean)
        return code

    def alphabet(self, session: Session, version: str, strength: float = 1.0) -> np.ndarray:
        """The AI's 62 glyphs [62, 64, 64] (ink 0..1) for one version; computed once per session."""
        if version not in self.versions:
            raise KeyError(version)
        key = self._key(version, strength)
        strength = key[1]
        if key not in session.cache:
            lock = self.diffusion_lock if version.startswith("diffusion") else self.gan_lock
            with lock:
                if key not in session.cache:  # another thread may have made it while this one waited
                    if version == "gan":
                        glyphs = self.gan.draw(self._code(session, strength), ALL)
                    elif version.startswith("gan-"):
                        glyphs = self.gan.draw(self._code(session, strength, int(version[4:])), ALL)
                    else:
                        glyphs = self.diffusion.versions(self._code(session, strength), [int(version.split("-")[1])])[0]
                    if self.restore_dots:
                        glyphs = np.stack([restore_dot(g, c) for g, c in zip(glyphs, CHARSET)])
                    session.cache[key] = self.gan.postprocess(glyphs, ALL).astype(np.float16)
        return session.cache[key].astype(np.float32)

    def fails(self, session: Session, reader, strength: float = 1.0) -> int:
        """How many of the GAN's AI-written letters fail the check at this strength (on the glyph
        images, as the font draws them; ~0.05 s)."""
        ai = np.flatnonzero(~session.drawn)
        glyphs = self.alphabet(session, "gan", strength)[ai]
        return sum(r is not None for r in check(glyphs, np.zeros(len(ai), bool), [CHARSET[i] for i in ai], reader))

    def suggest_strength(self, session: Session, reader) -> float:
        """The clearer style to offer (see the module notes): the first of START_STEPS at which at
        most START_FAILS of the GAN's AI letters fail the check, else the one with the fewest
        failures; 1.0 means there is nothing to suggest."""
        n = int((~session.drawn).sum())
        if not n:
            return 1.0
        best = None
        for strength in START_STEPS:
            fails = self.fails(session, reader, strength)
            if fails <= START_FAILS * n:
                return strength
            if best is None or fails < best[0]:
                best = (fails, strength)
        return best[1]

    def audit(self, session: Session, reader, picks: dict = None, default: str = "gan", strength: float = 1.0,
              design: Design = Design()) -> dict:
        """Check every AI-written character of the font as it will be downloaded; swap failing
        ones for a version that passes. -> {checked, fixed: [{char, version, reason}],
        flagged: [{char, reason}], picks: the picks with the fixes}"""
        picks = dict(picks or {})
        ai = [c for c, d in zip(CHARSET, session.drawn) if not d and c not in session.edits]  # edited = the person's

        def problems(p, chars):
            glyphs = self.compose(session, p, default, strength)
            font = make_font(glyphs, "Audit", design=design, edits=session.edits)
            rendered, clipped = render_glyphs(font_bytes(font), chars)
            return dict(zip(chars, check(rendered, clipped, chars, reader)))

        remaining = {c: r for c, r in problems(picks, ai).items() if r}
        fixed = []
        for version in self.versions:
            tries = [c for c in remaining if picks.get(c, default) != version]
            if not tries:
                continue
            trial = {**picks, **{c: version for c in tries}}
            for c, reason in problems(trial, tries).items():
                if reason is None:
                    if version == default:
                        picks.pop(c, None)
                    else:
                        picks[c] = version
                    fixed.append({"char": c, "version": version, "reason": remaining.pop(c)})
            if not remaining:
                break
        return {"checked": len(ai), "fixed": fixed, "picks": picks,
                "flagged": [{"char": c, "reason": r} for c, r in remaining.items()]}

    def compose(self, session: Session, picks: dict = None, default: str = "gan", strength: float = 1.0) -> np.ndarray:
        """The font's glyphs [62, 64, 64]: drawn letters exactly as drawn, every other character
        from the version picked for it (picks: {char: version}), else from `default`."""
        picks = picks or {}
        out = np.empty((len(CHARSET), 64, 64), np.float32)
        for i, char in enumerate(CHARSET):
            if session.drawn[i]:
                out[i] = session.images[i] / 255
            else:
                out[i] = self.alphabet(session, picks.get(char, default), strength)[i]
        return tidy(out, session.drawn, amount=self.tidy) if self.tidy else out


def render_glyphs(ttf: bytes, chars) -> tuple:
    """Draw characters of a finished font back into the dataset layout (capitals 36 px tall,
    baseline on row 43, centred) -> ([m, 64, 64] ink 0..1, [m] bool: did not fit the 64-px box)."""
    font = ImageFont.truetype(io.BytesIO(ttf), RENDER_PX)
    out = np.zeros((len(chars), SIZE, SIZE), np.float32)
    clipped = np.zeros(len(chars), bool)
    for i, char in enumerate(chars):
        canvas = Image.new("L", (3 * SIZE, 3 * SIZE), 0)  # the 64-px box is the middle square
        ImageDraw.Draw(canvas).text((SIZE, SIZE + BASELINE_ROW), char, font=font, fill=255, anchor="ls")
        ink = np.asarray(canvas, np.float32) / 255
        rows, cols = np.flatnonzero(ink.max(axis=1) > 0.5), np.flatnonzero(ink.max(axis=0) > 0.5)
        if not len(rows):
            continue
        clipped[i] = rows[0] < SIZE or rows[-1] >= 2 * SIZE or cols[-1] - cols[0] >= SIZE
        x0 = int(np.clip((cols[0] + cols[-1]) // 2 - SIZE // 2, 0, 2 * SIZE))
        out[i] = ink[SIZE:2 * SIZE, x0:x0 + SIZE]
    return out, clipped


def check(rendered: np.ndarray, clipped: np.ndarray, chars, reader) -> list:
    """For each rendered character: None if it is fine, else the reason (shown to the person)."""
    read = reader.read(rendered)
    reasons = []
    for img, clip, char, r in zip(rendered, clipped, chars, read):
        ink = img > 0.5
        pieces = ndimage.label(ink, structure=np.ones((3, 3)))[1]
        rows = np.flatnonzero(ink.any(axis=1))
        bottom = rows[-1] - BASELINE_ROW if len(rows) else 0   # + = below the line
        if ink.sum() < 8:
            reasons.append("missing")
        elif clip:
            reasons.append("too big for the line")
        elif bottom < -OFF_LINE * CAP_HEIGHT:
            reasons.append("floats above the line")
        elif bottom > OFF_LINE * CAP_HEIGHT and char not in SITS_LOW:
            reasons.append("hangs below the line")
        elif pieces >= (2 if char in "ij" else 1) + 2:
            reasons.append("broken into pieces")
        elif GROUP[r] != GROUP[CHARSET.index(char)]:
            reasons.append(f"reads as '{CHARSET[r]}'")
        else:
            reasons.append(None)
    return reasons


def has_dot(img: np.ndarray) -> bool:
    """Is there solid ink (> 0.5) above the top of the largest stroke? (an i/j with its dot)"""
    pieces, n = ndimage.label(img > 0.5, structure=np.ones((3, 3)))
    if n < 2:
        return False
    sizes = ndimage.sum_labels(np.ones_like(pieces), pieces, index=range(1, n + 1))
    boxes = ndimage.find_objects(pieces)
    top = boxes[int(np.argmax(sizes))][0].start
    return any(box[0].stop <= top + 1 for k, box in enumerate(boxes) if k != int(np.argmax(sizes)))


def restore_dot(img: np.ndarray, char: str, faint: float = 0.15) -> np.ndarray:
    """i/j (ink 0..1): strengthen a faint dot above the stem, or draw a round one if there is none."""
    if char not in "ij" or has_dot(img):
        return img
    strong = img > 0.5
    pieces, n = ndimage.label(strong, structure=np.ones((3, 3)))
    if n == 0:
        return img
    sizes = ndimage.sum_labels(np.ones_like(pieces), pieces, index=range(1, n + 1))
    stem_rows, stem_cols = ndimage.find_objects(pieces)[int(np.argmax(sizes))]
    top = stem_rows.start
    # 1. a faint blob above the stem: scale it up to full ink
    weak, m = ndimage.label(img > faint, structure=np.ones((3, 3)))
    for k, (rows, cols) in enumerate(ndimage.find_objects(weak), start=1):
        region = weak == k
        if rows.stop <= top and region.sum() >= 3:
            out = img.copy()
            out[region] = np.clip(img[region] / img[region].max(), 0, 1)
            return out
    # 2. no dot at all: a round dot as wide as the stroke, about one dot above the stem
    stem = pieces == int(np.argmax(sizes)) + 1
    runs = stem.sum(axis=1)
    width = float(np.median(runs[runs > 0]))
    radius = float(np.clip(width / 2 + 0.3, 1.2, 3.5))
    head = np.flatnonzero(stem[top:top + 3].any(axis=0))
    cx, cy = float(head.mean()), top - 2.2 * radius - 1
    if cy - radius < 0:
        return img
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    disk = np.clip(radius + 0.5 - np.hypot(yy - cy, xx - cx), 0, 1)
    return np.maximum(img, disk)


def word_image(glyphs: np.ndarray, word: str, gap: int = 3) -> Image.Image:
    """A word set from glyph images (ink 0..1), letters cropped to their ink: a quick preview."""
    pieces = []
    for char in word:
        g = glyphs[CHARSET.index(char)]
        cols = np.flatnonzero(g.max(axis=0) > 0.2)
        pieces.append(g[:, cols[0]:cols[-1] + 1] if len(cols) else np.zeros((64, 12), np.float32))
        pieces.append(np.zeros((64, gap), np.float32))
    ink = np.concatenate(pieces, axis=1)[8:60]  # trim the empty top and bottom of the 64-px boxes
    return Image.fromarray((255 - np.clip(ink, 0, 1) * 255).astype(np.uint8))
