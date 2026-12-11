"""TULISANKU web app: a photo of a rough handwriting sketch -> your handwriting as a font, shaped live.

1. Photo: tulisanku.scan.read_photo reads the printable sheet (when its four corner squares are
   found) or letters written anywhere (found, joined, sorted into lines, labelled by our
   independently trained character classifier). The person checks the letters found.
2. Font: the checked letters are converted exactly like the collected handwriting
   (tulisanku.nist.place_writer: clean, size, baseline) -> the GAN reads the style and writes
   every other character (cleaned of specks and haze) -> a TrueType font is built.
3. Studio (tulisanku.studio):
   - versions: the diffusion model writes alternative alphabets in the background, one after
     another, while the person already works with the GAN's
   - live preview: the page draws text from the font's outlines (/api/font/<id>/outlines) and
     applies slant, spacing and bounce itself, so those sliders move the text instantly; the
     downloadable font is rebuilt when a slider is let go
   - quality check, letter picking, outline editor, specimen, TTF / WOFF2 downloads

Each model has its own lock, held only while it generates: building fonts never waits for the GPU.
Photos and letters are processed in memory and never written to disk; letters and fonts are
kept for an hour so they can be adjusted and downloaded, then forgotten.

  python webapp/server.py           -> http://localhost:8001 (+ address for phones on the same Wi-Fi)
  python webapp/server.py --share   -> temporary public link through a Cloudflare tunnel
"""
import argparse
import base64
import io
import re
import secrets
import sys
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.charset import CHAR_TO_INDEX, CHARSET  # noqa: E402
from tulisanku.data import load_fonts  # noqa: E402
from tulisanku.diffusion_model import DiffusionModel  # noqa: E402
from tulisanku.font import PUNCTUATION, Design, font_bytes, glyph_outlines, make_font, outline, outline_data, simplify  # noqa: E402
from tulisanku.legibility import AUDIT_CHECKPOINT, Reader  # noqa: E402
from tulisanku.nist import UPPER, ink_box, place_writer  # noqa: E402
from tulisanku.scan import INSET_MM, ScanError, read_photo  # noqa: E402
from tulisanku.studio import STRENGTH_LIMITS, Studio, word_image  # noqa: E402
from tulisanku.template import BOX, PAGE_H, PAGE_W, box_positions  # noqa: E402
from tulisanku.traits import TYPICAL_HEIGHT, FontMatcher, describe  # noqa: E402

# The GAN fine-tuned on neat handwriting fonts (train_gan.py --neat 0.4, from gan_style/ema_015000 with its
# style encoder kept fixed): on the 32 drawn sessions its letters read correctly 88.9% of the time instead
# of 81.3%, with the same style score (scripts/evaluate_neatness.py).
CHECKPOINT = ROOT / "checkpoints" / "gan_neat" / "ema_008000.pt"
# scripts/style_stats.py; measured with gan_style's style encoder, which the fine-tune kept unchanged
STYLE_STATS = ROOT / "checkpoints" / "gan_style" / "style_stats.pt"
ADAPTATION = dict(clean=True)  # chosen by 2-fold cross-validation (scripts/evaluate_adaptation.py --stage cv)
# Versions come from the diffusion model when this file exists: the full-size model trained on Kaggle
# with --style-from (it reads style exactly like the GAN). Guidance 5 had the best legibility and
# style on 50 NIST validation writers (scripts/select_diffusion.py --clean: legible 0.72 at guidance 1,
# 0.79 at 5; the studio cleans every version). ~12 s per version on the laptop's RTX 3050.
DIFFUSION = dict(checkpoint=ROOT / "checkpoints" / "diffusion_large" / "ema_030000.pt", guidance=5.0, n_steps=25)
MIN_LETTERS = 1      # the models were trained with 1-8 reference letters; more letters, closer match
GOOD_LETTERS = 5     # what the page encourages (NIST test writers: style score .614 with 1 letter, .650 with 5)
PREVIEW_WORD = "Handgloves"
STATIC = Path(__file__).parent / "static"
SHEET = ROOT / "templates" / "tulisanku_sheet.pdf"
PNG_PREFIX = "data:image/png;base64,"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PHOTO_PREFIXES = ("data:image/jpeg;base64,", "data:image/png;base64,")
KEEP_SECONDS = 3600
ID = r"[0-9a-f]{16}"
Image.MAX_IMAGE_PIXELS = 40_000_000  # refuse absurd images before decoding them

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 12 * 2**20  # one photo (shrunk by the page) or up to 62 letter crops
sessions = {}  # id -> {"studio": tulisanku.studio.Session, "family": str, "created": time}
fonts = {}     # id -> {"ttf": bytes, "woff2": bytes or None, "outlines": dict, "family": str, "created": time}
_studio = None
_reader = None
_matcher = None


def reader() -> Reader:
    """The classifier for the quality check and photo labels: the independent audit classifier
    when it has been trained, else the evaluation classifier (then audit results must not be
    scored with that same classifier)."""
    global _reader
    if _reader is None:
        _reader = Reader(AUDIT_CHECKPOINT) if AUDIT_CHECKPOINT.exists() else Reader()
    return _reader


def matcher():
    """Most similar existing font (needs data/processed/fonts_64.*; None without it)."""
    global _matcher
    if _matcher is None:
        try:
            fonts_, _, meta = load_fonts()
            _matcher = FontMatcher(fonts_, meta.family)
        except FileNotFoundError:
            _matcher = False
    return _matcher or None


def studio() -> Studio:
    """The GAN, plus the diffusion model for the versions when a GPU is there: on the processor a
    diffusion version takes ~6 minutes (and slows everything else), so without a GPU the versions
    are quick GAN variations instead (e.g. a laptop on battery that switches its GPU off)."""
    global _studio
    if _studio is None:
        gan = AdaptedGan(CHECKPOINT, **ADAPTATION)
        diffusion = None
        if DIFFUSION["checkpoint"].exists() and torch.cuda.is_available():
            diffusion = DiffusionModel(DIFFUSION["checkpoint"], guidance=DIFFUSION["guidance"],
                                       n_steps=DIFFUSION["n_steps"])
        _studio = Studio(gan, diffusion, STYLE_STATS)
    return _studio


def version_info(name: str, i: int) -> dict:
    model = "GAN" if name.startswith("gan") else "Diffusion"
    return {"name": name, "label": f"Version {'ABCD'[i]}", "model": model}


MIN_LETTER_PX = 48  # place_writer's clean-up (specks under 15 px) is set for letters at least this tall


def enlarge_small(ink: dict) -> dict:
    """A photo taken from far away gives letters only ~15 px tall, and the clean-up in place_writer
    (set for the datasets' letters) would take thin pieces of their strokes for specks of dust: a w
    lost two of its three strokes. Scale every letter up by the same factor (so their sizes relative
    to each other stay) until a typical one is MIN_LETTER_PX tall."""
    heights = [box[1] - box[0] for box in map(ink_box, ink.values()) if box is not None]
    if not heights or np.median(heights) >= MIN_LETTER_PX:
        return ink
    f = MIN_LETTER_PX / float(np.median(heights))
    return {c: np.asarray(Image.fromarray(a).resize((max(1, round(a.shape[1] * f)), max(1, round(a.shape[0] * f))),
                                                    Image.Resampling.BICUBIC)) for c, a in ink.items()}


def decode_letter(data_url: str) -> np.ndarray:
    """A letter cut out of the photo (PNG data URL, black on white) -> ink image (ink = 255)."""
    if not isinstance(data_url, str) or not data_url.startswith(PNG_PREFIX):
        abort(400, "each letter must be a PNG image")
    raw = base64.b64decode(data_url[len(PNG_PREFIX):], validate=True)
    if not raw.startswith(PNG_SIGNATURE):
        abort(400, "each letter must be a PNG image")
    image = Image.open(io.BytesIO(raw))
    if max(image.size) > 1024:
        abort(400, "letter image too large")
    return 255 - np.asarray(image.convert("L"))


def decode_photo(data_url: str) -> Image.Image:
    if not isinstance(data_url, str) or not data_url.startswith(PHOTO_PREFIXES):
        abort(400, "The photo must be a JPEG or PNG image.")
    try:
        photo = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1], validate=True)))
        photo.load()
    except Exception:
        abort(400, "This photo could not be opened. Try another one.")
    if photo.format not in ("JPEG", "PNG") or min(photo.size) < 200:
        abort(400, "The photo is too small. Take a closer, sharper photo.")
    return photo


def ink_png(ink: np.ndarray, pad: int = 6) -> str:
    """Ink crop (ink = 255) -> black-on-white PNG data URL with a margin."""
    return png_url(Image.fromarray(255 - np.pad(ink, pad)))


def thumbnail(darkness: np.ndarray, width: int = 900) -> str:
    """What the reader saw (darkness map, lighting flattened) as a small JPEG data URL."""
    image = Image.fromarray((255 - np.clip(darkness * 1.6, 0, 1) * 255).astype(np.uint8))
    image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def letters_view(photo: Image.Image, shape: tuple, boxes: list, width: int = 1000) -> tuple:
    """The person's own photo, cut to where the letters are (plus a margin), as a JPEG data URL,
    and the letter boxes as fractions of that view. shape: (h, w) of the image the reader used."""
    from PIL import ImageOps
    h, w = shape
    image = ImageOps.exif_transpose(photo).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
    pad = 0.6 * float(np.median([b[3] for b in boxes]))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    view = image.crop((round(x0), round(y0), round(x1), round(y1)))
    if view.width > width:
        view = view.resize((width, round(view.height * width / view.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    view.save(buffer, "JPEG", quality=85)
    vw, vh = x1 - x0, y1 - y0
    relative = [[(b[0] - x0) / vw, (b[1] - y0) / vh, b[2] / vw, b[3] / vh] for b in boxes]
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(), relative


def png_url(image) -> str:
    """64x64 glyph (ink 0..1) or a PIL image -> PNG data URL."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray((255 - np.clip(image, 0, 1) * 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return PNG_PREFIX + base64.b64encode(buffer.getvalue()).decode()


def family_name(text) -> str:
    name = re.sub(r"[^A-Za-z0-9 ]", "", str(text or "")).strip()[:30]
    return name or "My Handwriting"


def forget_old():
    for store in (sessions, fonts):
        for key in [k for k, v in list(store.items()) if time.time() - v["created"] > KEEP_SECONDS]:
            store.pop(key, None)


def get_session(session_id: str) -> dict:
    if not re.fullmatch(ID, session_id) or session_id not in sessions:
        abort(404, "This font has expired (fonts are kept for an hour). Start again with your photo.")
    return sessions[session_id]


def strength_of(body) -> float:
    try:
        return float(np.clip(float(body.get("strength", 1.0)), *STRENGTH_LIMITS))
    except (TypeError, ValueError):
        return 1.0


def new_font(glyphs: np.ndarray, family: str, design: Design, session=None) -> dict:
    """Build the font and its outline data (for the live preview), keep both for an hour.
    session: the person's edits, own punctuation and own letters at full detail go in."""
    t0 = time.time()
    outlines = glyph_outlines(glyphs, design=design, edits=session and session.edits, marks=session and session.marks,
                              large=session and {c: v / 255 for c, v in session.large.items()})
    ttf = font_bytes(make_font(glyphs, family, design=design, outlines=outlines))
    font_id = secrets.token_hex(8)
    fonts[font_id] = {"ttf": ttf, "woff2": None, "outlines": outline_data(outlines, design),
                      "family": family, "created": time.time()}
    return {"id": font_id, "family": family, "seconds": round(time.time() - t0, 2),
            "glyphs": {c: png_url(g) for c, g in zip(CHARSET, glyphs)}}


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


@app.get("/api/config")
def config():
    s = studio()
    return jsonify(chars=CHARSET, punctuation=PUNCTUATION, min_letters=MIN_LETTERS, good_letters=GOOD_LETTERS,
                   versions=[version_info(v, i) for i, v in enumerate(s.versions)],
                   design={k: list(v) for k, v in Design.LIMITS.items()},
                   strength=list(STRENGTH_LIMITS) if s.has_strength else None)


@app.get("/sheet.pdf")
def sheet():
    return send_file(SHEET, mimetype="application/pdf", download_name="tulisanku_sheet.pdf")


@app.post("/api/scan")
def scan():
    """A photo of handwriting -> the letters found, for the person to check:
    {letters: [{id, char, png, top3, confidence, use, box}], overview, summary, mode}.
    The printable sheet is recognised by its corner squares; anything else is read as letters on paper."""
    body = request.get_json(force=True, silent=True) or {}
    photo = decode_photo(body.get("image"))
    text = str(body.get("text") or "")[:400]
    try:
        found = read_photo(photo, reader(), text)
    except ScanError as e:
        abort(400, str(e)[0].upper() + str(e)[1:] + ".")
    if found["mode"] == "sheet":
        letters = []
        for i, (char, ink) in enumerate(found["glyphs"].items()):
            left, top = box_positions()[char]
            box = [(left + INSET_MM) / PAGE_W, (top + INSET_MM) / PAGE_H,
                   (BOX - 2 * INSET_MM) / PAGE_W, (BOX - 2 * INSET_MM) / PAGE_H]
            letters.append({"id": i, "char": char, "png": ink_png(ink), "top3": [[char, 1.0]],
                            "confidence": 1.0, "use": True, "box": box})
        summary = f"This is the TULISANKU sheet: {len(letters)} filled boxes, each one already labelled."
        overview = thumbnail(found["page"], 700)
    else:
        overview, boxes = letters_view(photo, found["darkness"].shape, [d.box for d in found["letters"]]) \
            if found["letters"] else (thumbnail(found["darkness"]), [])
        letters, best = [], {}
        for i, (d, box) in enumerate(zip(found["letters"], boxes)):
            letters.append({"id": i, "char": d.label, "png": ink_png(d.ink),
                            "confidence": 0.0 if d.extra else round(d.confidence, 3),
                            "top3": [[c, round(p, 3)] for c, p in d.top3], "use": False, "box": box,
                            "punct": d.kind == "punct", "placed": png_url(d.placed)})
            if d.extra:  # matched nothing in the typed text: a smudge or a stray mark, left out
                continue
            if d.label not in best or d.confidence > letters[best[d.label]]["confidence"]:
                best[d.label] = i  # duplicates: the clearest one is used, the others offered
        for i in best.values():
            letters[i]["use"] = True
        typed = [c for c in text if c in CHAR_TO_INDEX]
        extras = sum(d.extra for d in found["letters"])
        n_punct = sum(d.kind == "punct" for d in found["letters"])
        if found["from_text"]:
            summary = f"Found {len(letters)} marks and labelled them from your text."
            if extras:
                summary += f" {extras} matched nothing you typed, so they are left out (highlighted)."
        elif typed:
            summary = (f"Found {len(letters)} letters, but they did not match your text well, so the AI "
                       "labelled them. Check the highlighted ones.")
        else:
            summary = (f"Found {len(letters) - n_punct} letters. The AI labelled them; check the highlighted ones, "
                       "or type what you wrote below to make every label exact.")
        if n_punct:
            summary += f" {n_punct} punctuation mark{'s' if n_punct > 1 else ''} too: your font uses them."
    if not letters:
        abort(400, "No letters found. Use a dark pen, good light, and photograph the whole page.")
    return jsonify(letters=letters, overview=overview, summary=summary, mode=found["mode"])


@app.post("/api/generate")
def generate():
    """The checked letters {char: PNG} -> the person's font, and the diffusion versions start in the background."""
    body = request.get_json(force=True, silent=True) or {}
    letters = body.get("glyphs")
    if not isinstance(letters, dict) or any(c not in CHAR_TO_INDEX for c in letters):
        abort(400, "Letters must be labelled with one of 0-9, A-Z, a-z.")
    if len(letters) < MIN_LETTERS:
        abort(400, "Use at least one letter.")
    ink = enlarge_small({c: decode_letter(url) for c, url in letters.items()})
    # the person's own punctuation, already placed on the line by the reader (64x64, dataset layout)
    marks = {}
    for c, url in (body.get("marks") or {}).items() if isinstance(body.get("marks"), dict) else []:
        if c in PUNCTUATION:
            mark = decode_letter(url)
            if mark.shape == (64, 64) and mark.max() > 0:
                marks[c] = mark.astype(np.float32) / 255
    # Without a capital letter, the size of the font is estimated from how tall the
    # characters usually are compared with capitals (NIST writers, tulisanku/traits.py).
    placed = place_writer(ink, typical=TYPICAL_HEIGHT, large=True)
    if placed is None or placed[1].sum() < MIN_LETTERS:
        abort(400, "The letters were empty. Retake the photo with a darker pen.")
    images, drawn, large = placed
    have_capital = any(c in UPPER for c, d in zip(CHARSET, drawn) if d)

    t0 = time.time()
    s = studio()
    session = s.start(images, drawn)
    session.marks, session.large = marks, large
    glyphs = s.compose(session)
    s.prepare(session, 1.0)  # the other versions, in the background
    # full style first; if it leaves many of the AI's letters hard to read, offer a clearer style
    # (Studio.suggest_strength): the person decides, with one click
    clearer = None
    if s.has_strength:
        suggested = s.suggest_strength(session, reader())
        if suggested < 1:
            clearer = {"strength": suggested, "hard": s.fails(session, reader()), "of": int((~drawn).sum())}
    family = family_name(body.get("name"))
    forget_old()
    session_id = secrets.token_hex(8)
    sessions[session_id] = {"studio": session, "family": family, "created": time.time()}
    font = new_font(glyphs, family, Design(), session)
    saw = {"traits": describe(images, drawn, have_capital), "size_estimated": not have_capital}
    if matcher() is not None:
        name, font_glyphs = matcher().nearest(images, drawn)
        saw["nearest"] = {"name": name, "preview": png_url(word_image(font_glyphs, PREVIEW_WORD))}
    return jsonify(session=session_id, drawn={c: bool(d) for c, d in zip(CHARSET, drawn)},
                   font=font, saw=saw, clearer=clearer, seconds=round(time.time() - t0, 1))


@app.post("/api/session/<session_id>/versions")
def versions(session_id):
    """The versions that are ready (preview word + every AI-written glyph) and the ones still
    being made in the background ({pending}); the page asks again every few seconds. Never waits."""
    entry = get_session(session_id)
    body = request.get_json(force=True, silent=True) or {}
    strength, session, s = strength_of(body), entry["studio"], studio()
    have = set(body.get("have") or [])  # versions the page already has (at this strength): not sent again
    s.prepare(session, strength)  # nothing new if this strength is already being made
    ready, pending = {}, []
    for i, name in enumerate(s.versions):
        if name in session.errors:
            continue
        if not s.ready(session, name, strength):
            pending.append(name)
            continue
        if name in have:
            continue
        composed = s.compose(session, default=name, strength=strength)  # tidied, as in the font
        ready[name] = {**version_info(name, i), "preview": png_url(word_image(composed, PREVIEW_WORD)),
                       "glyphs": {c: png_url(g) for c, g, d in zip(CHARSET, composed, session.drawn) if not d}}
    return jsonify(versions=ready, pending=pending, failed=sorted(session.errors))


def choices(body) -> tuple:
    """The person's choices from a request: (default version, picks {char: version}, strength, design)."""
    versions_ = studio().versions
    default = body.get("default", "gan")
    picks = body.get("picks") or {}
    if default not in versions_ or not isinstance(picks, dict) \
            or any(c not in CHAR_TO_INDEX or v not in versions_ for c, v in picks.items()):
        abort(400, "unknown version")
    return default, picks, strength_of(body), Design.from_dict(body.get("design"))


@app.post("/api/session/<session_id>/font")
def session_font(session_id):
    """The font for the current choices: {default: version, picks: {char: version}, strength, design, name}."""
    entry = get_session(session_id)
    body = request.get_json(force=True, silent=True) or {}
    default, picks, strength, design = choices(body)
    glyphs = studio().compose(entry["studio"], picks, default, strength)
    family = family_name(body.get("name", entry["family"]))
    return jsonify(font=new_font(glyphs, family, design, entry["studio"]), edited=sorted(entry["studio"].edits))


@app.get("/api/font/<font_id>/outlines")
def font_outlines(font_id):
    """The font's outlines and the numbers behind bounce, slant and spacing (tulisanku.font.outline_data),
    so the page can draw text exactly like the font and move it with the sliders instantly."""
    if not re.fullmatch(ID, font_id) or font_id not in fonts:
        abort(404, "font not found")
    return jsonify(fonts[font_id]["outlines"])


@app.post("/api/session/<session_id>/outline")
def session_outline(session_id):
    """A character's outline for the glyph editor: {char, contours: [[[x, y], ...], ...], edited}
    (font units, baseline y = 0, capitals 700 high), for the current choices."""
    entry = get_session(session_id)
    body = request.get_json(force=True, silent=True) or {}
    char = body.get("char")
    if char not in CHAR_TO_INDEX:
        abort(400, "unknown character")
    session = entry["studio"]
    if char in session.edits:
        polys = session.edits[char]
    else:
        default, picks, strength, design = choices(body)
        glyphs = studio().compose(session, picks, default, strength)
        image = session.large[char] / 255 if char in session.large else glyphs[CHAR_TO_INDEX[char]]
        polys = simplify(outline(image, design))  # fewer points to drag
    return jsonify(char=char, edited=char in session.edits,
                   contours=[np.round(np.asarray(p), 1).tolist() for p in polys])


@app.post("/api/session/<session_id>/edit")
def session_edit(session_id):
    """Keep an edited outline {char, contours} for this font, or drop it {char, contours: null}."""
    entry = get_session(session_id)
    body = request.get_json(force=True, silent=True) or {}
    char, contours = body.get("char"), body.get("contours")
    if char not in CHAR_TO_INDEX:
        abort(400, "unknown character")
    if contours is None:
        entry["studio"].edits.pop(char, None)
        return jsonify(edited=sorted(entry["studio"].edits))
    try:  # untrusted input: a few closed shapes of at least 3 points, inside a generous box
        polys = [np.asarray(c, np.float64).reshape(-1, 2) for c in contours]
        ok = 1 <= len(polys) <= 30 and all(3 <= len(p) <= 500 for p in polys) \
            and all(np.isfinite(p).all() and np.abs(p).max() <= 3000 for p in polys)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        abort(400, "the edited outline is not valid")
    entry["studio"].edits[char] = polys
    return jsonify(edited=sorted(entry["studio"].edits))


@app.post("/api/session/<session_id>/audit")
def session_audit(session_id):
    """Quality check of every AI-written character in the font for the current choices; failing
    characters are swapped for a version that passes (returned as new picks)."""
    entry = get_session(session_id)
    default, picks, strength, design = choices(request.get_json(force=True, silent=True) or {})
    return jsonify(studio().audit(entry["studio"], reader(), picks, default, strength, design))


@app.get("/api/font/<font_id>.<ext>")
def download(font_id, ext):
    if ext not in ("ttf", "woff2") or not re.fullmatch(ID, font_id) or font_id not in fonts:
        abort(404, "Font not found. It may have expired; start again with your photo.")
    font = fonts[font_id]
    if ext == "woff2" and font["woff2"] is None:
        from fontTools.ttLib import TTFont
        font["woff2"] = font_bytes(TTFont(io.BytesIO(font["ttf"])), "woff2")
    return send_file(io.BytesIO(font[ext]), mimetype=f"font/{ext}", as_attachment=request.args.get("download") == "1",
                     download_name=font["family"].replace(" ", "_") + "." + ext)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
def error(e):
    return jsonify(error=getattr(e, "description", str(e))), e.code


@app.errorhandler(500)
def server_error(e):
    return jsonify(error="Something went wrong while making the font. Try again."), 500


if __name__ == "__main__":
    from collect.app import lan_address, start_tunnel  # same helpers as the collection page
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--share", action="store_true", help="also create a public link via Cloudflare")
    args = parser.parse_args()
    print("Loading the models...", flush=True)
    s = studio()
    print(f"  quality check / photo labels: {reader().checkpoint.name}")
    print(f"  most similar font: {'ready' if matcher() else 'not available (no font dataset)'}")
    print(f"  versions: {', '.join(s.versions)}  ({'diffusion model' if s.diffusion else 'GAN variations'})")
    if not torch.cuda.is_available():
        print("  NOTE: no GPU found (on battery, the laptop may switch it off): the versions are GAN variations.\n"
              "        Plug in the charger and restart the app for the diffusion versions.")
    print(f"\n  On this laptop:          http://localhost:{args.port}")
    print(f"  On phones (same Wi-Fi):  http://{lan_address()}:{args.port}\n", flush=True)
    tunnel = start_tunnel(args.port) if args.share else None
    from waitress import serve
    try:
        serve(app, host="0.0.0.0", port=args.port, threads=8)
    finally:
        if tunnel:
            tunnel.terminate()
