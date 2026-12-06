"""Figure: the same 5 handwritten letters (AgkR7) of the team's own drawn session, written out by
the GAN before and after fine-tuning on neat handwriting, without and with the tidy step
(tulisanku.neatness), as a font (traced outlines) typing a pangram.

Uses only the team's own session (writer "team-1"): the people who drew for us were promised
their handwriting is not published. Output: outputs/figures/neatness_examples.png
"""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.charset import CHAR_TO_INDEX  # noqa: E402
from tulisanku.data import load_handwriting  # noqa: E402
from tulisanku.font import font_bytes, make_font  # noqa: E402
from tulisanku.neatness import tidy  # noqa: E402
from tulisanku.studio import Studio  # noqa: E402

TEXT = ["Sphinx of black quartz,", "judge my vow! 0123456789"]
REFS = "AgkR7"


def main():
    images, mask, meta = load_handwriting("drawn")
    w = int(np.flatnonzero(meta.writer.to_numpy() == "team-1")[0])
    person = np.zeros_like(np.asarray(images[w]))
    refs = [CHAR_TO_INDEX[c] for c in REFS]
    person[refs] = np.asarray(images[w])[refs]
    drawn = np.zeros(62, bool)
    drawn[refs] = True
    rows = [("Real handwriting (all letters written)", np.asarray(images[w], np.float32) / 255)]
    for label, ck in [("GAN", "checkpoints/gan_style/ema_015000.pt"), ("GAN fine-tuned on neat handwriting",
                                                                       "checkpoints/gan_neat/ema_008000.pt")]:
        studio = Studio(AdaptedGan(Path(ck), clean=True), None, Path("checkpoints/gan_style/style_stats.pt"))
        alphabet = studio.compose(studio.start(person, drawn))
        rows += [(label, alphabet), (label + " + tidy", tidy(alphabet, drawn))]
    size, line_h = 56, 74
    sheet = Image.new("L", (1500, len(rows) * (len(TEXT) * line_h + 40) + 10), 255)
    draw = ImageDraw.Draw(sheet)
    y = 8
    for label, glyphs in rows:
        draw.text((10, y), f"{label}  (from {REFS})" if "Real" not in label else label, fill=90)
        font = ImageFont.truetype(io.BytesIO(font_bytes(make_font(glyphs, "Figure"))), size)
        for k, line in enumerate(TEXT):
            draw.text((10, y + 18 + k * line_h), line, font=font, fill=0)
        y += len(TEXT) * line_h + 40
    out = Path("outputs/figures/neatness_examples.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main()
