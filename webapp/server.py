"""TULISANKU web app: draw a few letters, get your handwriting as a font - then shape it.

Letters come from the drawing pad, or from a photo of handwriting on paper (tulisanku.scan:
the printable sheet, or letters anywhere, labelled by our character classifier); the person
checks the letters found in the photo, and they are then sent like drawings.

The page sends the drawn characters (PNG images from the drawing canvas). The server:
  1. converts them exactly like the collected handwriting (tulisanku.nist.place_writer:
     clean, scale so capitals are 36 px tall, rebuild the baseline) -> 64x64 glyphs
  2. reads the person's style and generates every character with the GAN, removing specks
     and haze (settings chosen by cross-validation over the people who drew for us)
  3. keeps the drawn characters exactly as drawn and uses generated ones only for the rest
  4. builds a TrueType font (tulisanku.font) and returns a preview of every glyph
Then, in the studio (tulisanku.studio):
  - versions: alternative AI alphabets (diffusion model samples, or GAN variations), to pick
    as a whole or letter by letter
  - design sliders: weight, slant, spacing, smoothness (font building) and style strength
    (the AI's style code, moved towards or away from average handwriting)
  - downloads: TrueType (.ttf, to install) and WOFF2 (.woff2, for websites)

Drawings are processed in memory and never written to disk. The person's letters and fonts
are kept in memory for an hour so they can be adjusted and downloaded, then forgotten.

  python webapp/server.py           -> http://localhost:8001 (+ address for phones on the same Wi-Fi)
  python webapp/server.py --share   -> temporary public link through a Cloudflare tunnel
"""
import argparse
import base64
import io
import re
import secrets
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.charset import CHAR_TO_INDEX, CHARSET  # noqa: E402
from tulisanku.data import load_fonts  # noqa: E402
from tulisanku.diffusion_model import DiffusionModel  # noqa: E402
from tulisanku.font import Design, font_bytes, make_font, outline, simplify  # noqa: E402
from tulisanku.legibility import AUDIT_CHECKPOINT, Reader  # noqa: E402
from tulisanku.nist import UPPER, place_writer  # noqa: E402
from tulisanku.scan import INSET_MM, ScanError, read_freeform, read_sheet  # noqa: E402
from tulisanku.studio import STRENGTH_LIMITS, Studio, word_image  # noqa: E402
from tulisanku.template import BOX, PAGE_H, PAGE_W, box_positions  # noqa: E402
from tulisanku.traits import TYPICAL_HEIGHT, FontMatcher, describe  # noqa: E402

CHECKPOINT = ROOT / "checkpoints" / "gan_style" / "ema_015000.pt"
STYLE_STATS = CHECKPOINT.parent / "style_stats.pt"  # scripts/style_stats.py
ADAPTATION = dict(clean=True)  # chosen by 2-fold cross-validation (scripts/evaluate_adaptation.py --stage cv)
# Versions come from the diffusion model when this file exists: the full-size model trained on Kaggle
# with --style-from (it reads style exactly like the GAN). Guidance 5 had the best legibility and
# style on 50 NIST validation writers (scripts/select_diffusion.py --clean: legible 0.72 at guidance 1,
# 0.79 at 5; the studio cleans every version). ~12 s per version on the laptop's RTX 3050.
DIFFUSION = dict(checkpoint=ROOT / "checkpoints" / "diffusion_large" / "ema_030000.pt", guidance=5.0, n_steps=25)
MIN_LETTERS = 1      # the models were trained with 1-8 reference letters; more letters, closer match
GOOD_LETTERS = 5     # what the page encourages (NIST test writers: style score .614 with 1 letter, .650 with 5)
SUGGESTED = "AgkR7"  # the five letters used in every experiment: 2 capitals, 2 lowercase, 1 digit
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
app.config["MAX_CONTENT_LENGTH"] = 12 * 2**20  # 62 drawings of ~10-50 KB each, or one photo (shrunk by the page)
sessions = {}  # id -> {"studio": tulisanku.studio.Session, "family": str, "created": time}
fonts = {}     # id -> {"ttf": bytes, "woff2": bytes or None, "family": str, "created": time}
model_lock = threading.Lock()  # one generation at a time on the GPU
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
            fonts, _, meta = load_fonts()
            _matcher = FontMatcher(fonts, meta.family)
        except FileNotFoundError:
            _matcher = False
    return _matcher or None


def studio() -> Studio:
    global _studio
    if _studio is None:
        gan = AdaptedGan(CHECKPOINT, **ADAPTATION)
        diffusion = None
        if DIFFUSION["checkpoint"].exists():
            diffusion = DiffusionModel(DIFFUSION["checkpoint"], guidance=DIFFUSION["guidance"],
                                       n_steps=DIFFUSION["n_steps"])
        _studio = Studio(gan, diffusion, STYLE_STATS)
    return _studio


def version_info(name: str, i: int) -> dict:
    model = "GAN" if name.startswith("gan") else "Diffusion"
    return {"name": name, "label": f"Version {'ABCD'[i]}", "model": model}


def decode_drawing(data_url: str) -> np.ndarray:
    """PNG data URL from the canvas -> ink image (ink = 255), like the collected drawings."""
    if not isinstance(data_url, str) or not data_url.startswith(PNG_PREFIX):
        abort(400, "each drawing must be a PNG image")
    raw = base64.b64decode(data_url[len(PNG_PREFIX):], validate=True)
    if not raw.startswith(PNG_SIGNATURE):
        abort(400, "each drawing must be a PNG image")
    image = Image.open(io.BytesIO(raw))
    if max(image.size) > 1024:
        abort(400, "drawing too large")
    return 255 - np.asarray(image.convert("L"))


def decode_photo(data_url: str) -> Image.Image:
    if not isinstance(data_url, str) or not data_url.startswith(PHOTO_PREFIXES):
        abort(400, "the photo must be a JPEG or PNG image")
    try:
        photo = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1], validate=True)))
        photo.load()
    except Exception:
        abort(400, "could not open this photo - please try another one")
    if photo.format not in ("JPEG", "PNG") or min(photo.size) < 200:
        abort(400, "the photo is too small - please take a sharper photo")
    return photo


def ink_png(ink: np.ndarray, pad: int = 6) -> str:
    """Ink crop (ink = 255) -> black-on-white PNG data URL with a margin (sent back like a drawing)."""
    return png_url(Image.fromarray(255 - np.pad(ink, pad)))


def thumbnail(darkness: np.ndarray, width: int = 900) -> str:
    """What the reader saw (darkness map, lighting flattened) as a small JPEG data URL."""
    image = Image.fromarray((255 - np.clip(darkness * 1.6, 0, 1) * 255).astype(np.uint8))
    image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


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
        for key in [k for k, v in store.items() if time.time() - v["created"] > KEEP_SECONDS]:
            del store[key]


def get_session(session_id: str) -> dict:
    if not re.fullmatch(ID, session_id) or session_id not in sessions:
        abort(404, "this font session has expired - please draw your letters again")
    return sessions[session_id]


def strength_of(body) -> float:
    try:
        return float(np.clip(float(body.get("strength", 1.0)), *STRENGTH_LIMITS))
    except (TypeError, ValueError):
        return 1.0


def new_font(glyphs: np.ndarray, family: str, design: Design, edits: dict = None) -> dict:
    """Build the font, keep it for an hour, and describe it for the page."""
    t0 = time.time()
    ttf = font_bytes(make_font(glyphs, family, design=design, edits=edits))
    font_id = secrets.token_hex(8)
    fonts[font_id] = {"ttf": ttf, "woff2": None, "family": family, "created": time.time()}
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
    return jsonify(chars=CHARSET, suggested=SUGGESTED, min_letters=MIN_LETTERS, good_letters=GOOD_LETTERS,
                   versions=[version_info(v, i) for i, v in enumerate(s.versions)],
                   design={k: list(v) for k, v in Design.LIMITS.items()},
                   strength=list(STRENGTH_LIMITS) if s.has_strength else None)


@app.get("/sheet.pdf")
def sheet():
    return send_file(SHEET, mimetype="application/pdf", download_name="tulisanku_sheet.pdf")


@app.post("/api/scan")
def scan():
    """A photo of handwriting -> the letters found, for the person to check:
    {letters: [{id, char, png, top3, confidence, use, box}], overview, summary}."""
    body = request.get_json(force=True, silent=True) or {}
    mode = body.get("mode")
    if mode not in ("sheet", "free"):
        abort(400, "mode must be 'sheet' or 'free'")
    photo = decode_photo(body.get("image"))
    try:
        if mode == "sheet":
            glyphs, page = read_sheet(photo)
            letters = []
            for i, (char, ink) in enumerate(glyphs.items()):
                left, top = box_positions()[char]
                box = [(left + INSET_MM) / PAGE_W, (top + INSET_MM) / PAGE_H,
                       (BOX - 2 * INSET_MM) / PAGE_W, (BOX - 2 * INSET_MM) / PAGE_H]
                letters.append({"id": i, "char": char, "png": ink_png(ink), "top3": [[char, 1.0]],
                                "confidence": 1.0, "use": True, "box": box})
            summary = f"Found {len(letters)} filled boxes on the sheet."
            overview = thumbnail(page, 700)
        else:
            text = str(body.get("text") or "")[:400]
            with model_lock:
                found, darkness, from_text = read_freeform(photo, reader(), text)
            h, w = darkness.shape
            letters, best = [], {}
            for i, d in enumerate(found):
                x, y, bw, bh = d.box
                letters.append({"id": i, "char": d.label, "png": ink_png(d.ink), "confidence": round(d.confidence, 3),
                                "top3": [[c, round(p, 3)] for c, p in d.top3], "use": False,
                                "box": [x / w, y / h, bw / w, bh / h]})
                if d.label not in best or d.confidence > letters[best[d.label]]["confidence"]:
                    best[d.label] = i  # duplicates: the clearest one is used, the others offered
            for i in best.values():
                letters[i]["use"] = True
            typed = [c for c in text if c in CHAR_TO_INDEX]
            if from_text:
                summary = f"Found {len(letters)} letters and labelled them from your text."
            elif typed:
                summary = (f"Found {len(letters)} letters, but your text has {len(typed)} - so the AI labelled "
                           "them. Please check the labels.")
            else:
                summary = f"Found {len(letters)} letters; the AI labelled them. Please check the labels."
            overview = thumbnail(darkness)
    except ScanError as e:
        abort(400, str(e))
    if not letters:
        abort(400, "no letters found - use a dark pen, good light, and photograph the whole page")
    return jsonify(letters=letters, overview=overview, summary=summary, mode=mode)


@app.post("/api/generate")
def generate():
    body = request.get_json(force=True, silent=True) or {}
    drawings = body.get("glyphs")
    if not isinstance(drawings, dict) or any(c not in CHAR_TO_INDEX for c in drawings):
        abort(400, "glyphs must map characters (0-9, A-Z, a-z) to drawings")
    if len(drawings) < MIN_LETTERS:
        abort(400, "draw at least one character")
    ink = {c: decode_drawing(url) for c, url in drawings.items()}
    # Without a capital letter, the size of the font is estimated from how tall the drawn
    # characters usually are compared with capitals (NIST writers, tulisanku/traits.py).
    placed = place_writer(ink, typical=TYPICAL_HEIGHT)
    if placed is None or placed[1].sum() < MIN_LETTERS:
        abort(400, "the drawings were empty - draw each character clearly")
    images, drawn = placed
    have_capital = any(c in UPPER for c, d in zip(CHARSET, drawn) if d)

    t0 = time.time()
    with model_lock:
        session = studio().start(images, drawn)
        glyphs = studio().compose(session)
    family = family_name(body.get("name"))
    forget_old()
    session_id = secrets.token_hex(8)
    sessions[session_id] = {"studio": session, "family": family, "created": time.time()}
    font = new_font(glyphs, family, Design())
    saw = {"traits": describe(images, drawn, have_capital), "size_estimated": not have_capital}
    if matcher() is not None:
        name, font_glyphs = matcher().nearest(images, drawn)
        saw["nearest"] = {"name": name, "preview": png_url(word_image(font_glyphs, PREVIEW_WORD))}
    return jsonify(session=session_id, drawn={c: bool(d) for c, d in zip(CHARSET, drawn)},
                   font=font, saw=saw, seconds=round(time.time() - t0, 1))


@app.post("/api/session/<session_id>/versions")
def versions(session_id):
    """The versions' alphabets: a preview word and each AI-written glyph (for picking per letter).
    {only: [names]} makes just those (the page asks for one at a time: a diffusion version takes
    ~12 s on the laptop, so each appears as soon as it is ready)."""
    entry = get_session(session_id)
    body = request.get_json(force=True, silent=True) or {}
    strength, session, s = strength_of(body), entry["studio"], studio()
    only = body.get("only")
    if only is not None and (not isinstance(only, list) or any(v not in s.versions for v in only)):
        abort(400, "unknown version")
    out = {}
    for i, name in enumerate(s.versions):
        if only is not None and name not in only:
            continue
        with model_lock:
            alphabet = s.alphabet(session, name, strength)
            composed = s.compose(session, default=name, strength=strength)
        out[name] = {**version_info(name, i), "preview": png_url(word_image(composed, PREVIEW_WORD)),
                     "glyphs": {c: png_url(g) for c, g, d in zip(CHARSET, alphabet, session.drawn) if not d}}
    return jsonify(versions=out)


def choices(body) -> tuple:
    """The person's choices from a request: (default version, picks {char: version}, strength, design)."""
    versions = studio().versions
    default = body.get("default", "gan")
    picks = body.get("picks") or {}
    if default not in versions or not isinstance(picks, dict) \
            or any(c not in CHAR_TO_INDEX or v not in versions for c, v in picks.items()):
        abort(400, "unknown version")
    return default, picks, strength_of(body), Design.from_dict(body.get("design"))


@app.post("/api/session/<session_id>/font")
def session_font(session_id):
    """The font for the current choices: {default: version, picks: {char: version}, strength, design, name}."""
    entry = get_session(session_id)
    body = request.get_json(force=True, silent=True) or {}
    default, picks, strength, design = choices(body)
    with model_lock:
        glyphs = studio().compose(entry["studio"], picks, default, strength)
    family = family_name(body.get("name", entry["family"]))
    edits = entry["studio"].edits
    return jsonify(font=new_font(glyphs, family, design, edits), edited=sorted(edits))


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
        with model_lock:
            glyphs = studio().compose(session, picks, default, strength)
        polys = simplify(outline(glyphs[CHAR_TO_INDEX[char]], design))  # fewer points to drag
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
    with model_lock:
        result = studio().audit(entry["studio"], reader(), picks, default, strength, design)
    return jsonify(result)


@app.get("/api/font/<font_id>.<ext>")
def download(font_id, ext):
    if ext not in ("ttf", "woff2") or not re.fullmatch(ID, font_id) or font_id not in fonts:
        abort(404, "font not found - it may have expired, please generate it again")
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
    return jsonify(error="something went wrong while making the font - please try again"), 500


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
    print(f"\n  On this laptop:          http://localhost:{args.port}")
    print(f"  On phones (same Wi-Fi):  http://{lan_address()}:{args.port}\n", flush=True)
    tunnel = start_tunnel(args.port) if args.share else None
    from waitress import serve
    try:
        serve(app, host="0.0.0.0", port=args.port)
    finally:
        if tunnel:
            tunnel.terminate()
