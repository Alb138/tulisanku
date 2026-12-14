# TULISANKU

*Tulisanku* means "my handwriting". Draw a few letters, and TULISANKU generates every other
letter in the same handwriting style, packaged as a font you can type with.

Final project for COMP6826001 Deep Learning, BINUS University.

## How it works (overview)

1. **Learn what letters are** from ~2,000 free fonts (Google Fonts), rendered as images.
2. **Learn real handwriting** from NIST Special Database 19 (handprinted characters, organized by writer).
3. **Few-shot generation**: given a few letters of someone's handwriting, generate the rest.
   We compare a nearest-font baseline, a GAN we build ourselves, and a diffusion model.
4. **Evaluate** against people's real handwriting (similarity, legibility, "real or AI?" test).
5. **Package** the generated letters into a font file and serve it in a web app.

## Project structure

```
tulisanku/              Python package (reusable code)
  charset.py            the 62 characters we generate (0-9, A-Z, a-z)
  google_fonts.py       find and download fonts from the Google Fonts repo
  render.py             turn a font into baseline-aligned glyph images
  cleaning.py           rules for removing symbol, faint and duplicate fonts
  nist.py               NIST SD19: label join, scan cleaning, baseline rebuilding
  template.py           layout of the printable handwriting sheet
  download.py           parallel, resumable downloader (the NIST server is slow)
  data.py               load datasets via memory mapping (the laptop has little free RAM)
  evaluation.py         few-shot evaluation: k references -> generate the rest -> L1 / SSIM / ink IoU
  baselines.py          mean glyph and nearest font (no generation; every model must beat them)
  training_data.py      shuffled glyph batches from memory-mapped data (classifier, style encoder)
  augment.py            GPU augmentation: small affine changes and stroke thickness
  legibility.py         Reader: can the character classifier read a generated glyph?
  style.py              StyleJudge / StyleGallery: does a generated alphabet look like its writer?
  fewshot_data.py       GAN training examples: k reference glyphs + one target glyph of a writer
  gan_model.py          a trained GAN generator behind the same predict() interface as the baselines
  diffusion_model.py    a trained diffusion model behind the same predict() interface (DDIM sampling)
  adapt.py              per-person fine-tuning, anchoring and cleanup at generation time
  studio.py             the app's AI options: versions, style strength, i/j dot repair, audit-and-fix
  traits.py             "what the AI saw": slant, pen width, x-height, width vs. NIST writers; nearest font
  neatness.py           how even an alphabet is (slant, size, place on the line, pen width); tidy the AI's letters
  neat_stats.json       per-character reference values from neat handwriting fonts (scripts/neat_stats.py)
  handwriting_stats.json typical character heights + trait percentiles of NIST writers (scripts/handwriting_stats.py)
  scan.py               photo -> letters: the printable sheet (corner squares) or any paper (classifier + word context),
                        punctuation by shape and place on the line, or from the typed text
  font.py               glyph images -> traced, smoothed outlines -> TrueType / WOFF2 font, with design settings
  models/
    classifier.py       character classifier (legibility metric)
    style.py            style encoder trained to tell writers apart (style metric)
    gan.py              few-shot GAN: content + style (AdaIN) generator, character/writer critic
    diffusion.py        few-shot diffusion: U-Net noise predictor with content channel + style embedding
scripts/
  build_font_dataset.py Google Fonts -> fonts_<size>.npz / .csv / preview
  clean_font_dataset.py decide which fonts to keep -> fonts_<size>_quality.csv + contact sheets
  download_nist.py      NIST SD19 by_write.zip (by_class.zip is fetched the same way)
  build_nist_dataset.py NIST -> nist_<size>.npz (images + mask) / .csv / preview
  make_template_sheet.py templates/tulisanku_sheet.pdf
  fetch_collected.py    download drawings from the hosted collection page
  build_drawn_dataset.py drawings -> drawn_<size>.npz (same format as NIST)
  evaluate_baselines.py baselines on held-out fonts, NIST test writers and drawn handwriting
  train_classifier.py   character classifier -> checkpoints/classifier.pt
  train_style.py        style encoder -> checkpoints/style.pt
  train_gan.py          few-shot GAN (--style-critic for the writer-aware critic)
  evaluate_gan.py       GAN checkpoints on the same test sets + a memorization check
  train_diffusion.py    few-shot diffusion model (sized for a 4 GB GPU)
  evaluate_adaptation.py fine-tuning / cleanup variants, with cross-validation over people
  style_stats.py        average GAN style code of NIST writers (for the style-strength slider and versions)
  neat_stats.py         per-character reference values of neat handwriting -> tulisanku/neat_stats.json
  evaluate_neatness.py  fine-tuned GAN and the tidy step on the drawn sessions (readability, style, evenness)
  neatness_figure.py    before/after figure from the team's own session
  handwriting_stats.py  typical character heights and trait percentiles of NIST writers
  evaluate_studio.py    versions, style strength, dot repair, audit (--size: fonts without a capital)
  evaluate_scan.py      photo readers on simulated phone photos of real handwriting
  make_font.py          a few drawn letters -> generated alphabet -> .ttf + preview
webapp/
  server.py             the TULISANKU app (Flask): letters (drawn or photographed) -> font -> studio -> download
  static/               the page: drawing pad, photo upload and review, studio, specimen
collect/
  app.py                handwriting collection page (Flask): draw each character on a phone
templates/
  tulisanku_sheet.pdf   printable alternative to the collection page
notebooks/
  01_build_font_dataset.ipynb   builds and cleans the font dataset on Kaggle (fallback)
```

## Running

Developed and trained locally on an RTX 3050 Laptop GPU (4 GB); the Kaggle notebook in
`notebooks/` is a fallback for larger runs.

```bash
python -m venv .venv
# GPU build of PyTorch first (CUDA 12.8 wheels), then the rest
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; use .venv/bin/python on Linux/macOS

.venv/Scripts/python scripts/build_font_dataset.py          # ~1 GB of fonts -> data/processed/fonts_64.*
.venv/Scripts/python scripts/clean_font_dataset.py          # -> fonts_64_quality.csv + contact sheets
```

Training and evaluation (after the NIST and drawn datasets are built):

```bash
.venv/Scripts/python scripts/train_classifier.py            # judges for evaluation, not used to train the GAN
.venv/Scripts/python scripts/train_style.py
.venv/Scripts/python scripts/evaluate_baselines.py
.venv/Scripts/python scripts/train_gan.py --style-critic --steps 20000 --out checkpoints/gan_style   # ~70 min
.venv/Scripts/python scripts/evaluate_gan.py checkpoints/gan_style/ema_015000.pt --name gan_style
.venv/Scripts/python scripts/train_diffusion.py --style-from checkpoints/gan_style/ema_015000.pt --out checkpoints/diffusion_ganstyle
                                                                   # ~3.5 h; add --resume after an interruption
# neater handwriting: fine-tune the GAN on 32 neat handwriting fonts (tulisanku.data.NEAT_FONTS), ~30 min
.venv/Scripts/python scripts/train_gan.py --init checkpoints/gan_style/ema_015000.pt --init-critic checkpoints/gan_style/last.pt     --style-critic --freeze-style --neat 0.4 --lr-g 5e-5 --lr-d 5e-5 --steps 8000 --eval-every 2000 --out checkpoints/gan_neat
.venv/Scripts/python scripts/neat_stats.py
.venv/Scripts/python scripts/evaluate_neatness.py --checkpoints checkpoints/gan_style/ema_015000.pt checkpoints/gan_neat/ema_008000.pt --tidy 0 0.5 1
```

Neater handwriting (`outputs/results/neatness_drawn.csv`, 32 drawn sessions, 5 letters each, scores on the
AI-written letters): the fine-tuned GAN's letters read correctly 88.9% of the time instead of 81.3%
(+7.6 ± 4.5 points), with the same style score; the tidy step halves the spread of slant (6.6° -> 3.3°)
and cuts that of letter size and place on the line by 30-60%, with readability and style unchanged.
The app uses both. (People's own handwriting varies more than either: slant spread 8.3°.) On NIST
validation writers the fine-tune scores a little lower (readable 0.86 vs 0.89): it moved away from
NIST's census-form printing, towards neat handwriting.

The full-size diffusion model (23.9 M parameters, ~6.4 GB of GPU memory) is trained on Kaggle:
`scripts/make_kaggle_bundle.py` packs code, processed fonts/NIST data and checkpoints (never the
drawings people made for us) into `kaggle_upload/tulisanku-kaggle.zip`; upload it as a private
dataset and run `notebooks/02_train_diffusion_kaggle.ipynb` with a GPU (float16 on Kaggle's
T4/P100, bfloat16 on newer GPUs: `tulisanku/precision.py`). `03_check_diffusion_kaggle.ipynb`
diagnoses a trained model and tests guidance; `04_studio_diffusion_kaggle.ipynb` measures the app's
quality check with diffusion versions. The app uses the result from `checkpoints/diffusion_large/`.

Making a font from a drawn session (5 letters in, 62 characters + basic punctuation out):

```bash
.venv/Scripts/python scripts/make_font.py --session <id> --refs AgkR7   # outputs/fonts/<name>.ttf + preview
.venv/Scripts/python scripts/make_font.py --session <id> --real         # from the person's own drawings
```

Double-click the `.ttf` and choose Install to type with it in Word or any other app.

## The app

```bash
.venv/Scripts/python scripts/style_stats.py      # once: enables the style-strength slider and the versions
# once, recommended: an independent classifier for the quality check, so the evaluation judge never makes app choices
.venv/Scripts/python scripts/train_classifier.py --checkpoint checkpoints/audit_classifier.pt --seed 1 --width 48
.venv/Scripts/python webapp/server.py            # http://localhost:8001, plus an address for phones on the same Wi-Fi
.venv/Scripts/python webapp/server.py --share    # temporary public link (needs cloudflared, see below)
```

1. **Photo**: take or choose a photo of a rough sketch on paper (a few letters, a word or a
   sentence; one letter works, five or more match you better). The app recognises the printable
   sheet (`/sheet.pdf`) by its corner squares; anything else is read as letters on paper and
   labelled by our character classifier, then checked the way a person reads a line: lines are
   followed neighbour to neighbour (tilted or curved pages), in a word of letters a digit is
   unlikely (o/0, S/5, g/9), and size and descenders decide the case (o/O, y/Y). The ink cut-off
   adapts to the photo (a soft photo sent through a chat app has light strokes), ruled lines are
   taken out, faint marks (writing showing through the page) are left out, and i/j dots drawn as
   small dashes are kept. Punctuation (. , : ; - ' " ! ?) is read by its shape and place on the
   line; with typed text, every typed mark is matched to the mark found between the same letters.
   Your own punctuation goes into the font; marks you did not write are drawn with your pen width.
2. **Check your letters**: the photo with what was found; fix labels, or type what you wrote and
   every label becomes exact (the text is matched to the marks found, so a missed letter or a
   stray mark does not break it); untick wrong ones, and make the font. The page says which
   lowercase letters the AI has not seen and will write for you.
3. **Studio**: your text written live on a notebook page. Slant, spacing and bounce move it
   instantly (the page draws from the font's own outlines with the same math as the font file);
   weight, smoothness and style strength apply when you let go. The AI's other version (a
   diffusion sample from `checkpoints/diffusion_large/` on a GPU, otherwise GAN variations) arrives
   in the background: the GAN's letters read better (89% vs 64-71% for diffusion samples), so it
   stays the default and diffusion adds variety and spare letters for the quality check; pick one, or single letters, or reshape any letter's outline. A quality check reads
   back every AI letter (and checks that it sits on the line) and swaps failing ones for a version
   that passes. The AI's letters are tidied towards your own slant, sizes, line and pen width
   (`tulisanku/neatness.py`), and your own letters are traced from the photo at 4x the detail the
   models work with. When a few letters with strong features (a name, a very thin pen, very small
   lowercase) make the AI write many letters badly at full style, the app offers a clearer, plainer
   style with one click (`Studio.suggest_strength`; measured with `scripts/evaluate_studio.py --set
   drawn`: for the people it is offered to, readable AI letters 85% -> 94%, but less like them).
   "What the AI saw" compares your handwriting with NIST writers and names the closest existing font.
4. **Specimen** and **downloads**: `.ttf` (to install) and `.woff2` (for websites).

Your letters are used exactly as written; the AI writes the rest in your style. Photos are never
written to disk; letters and fonts are kept in memory for an hour. On a laptop on battery the GPU
may switch off: the app then uses GAN versions (plug in and restart it for the diffusion versions).
The interface is set in Atkinson Hyperlegible (SIL OFL 1.1, `webapp/static/fonts/`).

## Collecting handwriting

The page is hosted on PythonAnywhere for a permanent link - see [collect/DEPLOY.md](collect/DEPLOY.md)
(setup, monthly renewal, and `scripts/fetch_collected.py` to download the drawings). It can also run
from a laptop:

```bash
.venv/Scripts/python collect/app.py           # address for phones on the same Wi-Fi
.venv/Scripts/python collect/app.py --share   # temporary public https link via Cloudflare
```

`--share` needs Cloudflare's free `cloudflared` program: install it with
`winget install --id Cloudflare.cloudflared` (then open a new terminal), or download
`cloudflared-windows-amd64.exe` from https://github.com/cloudflare/cloudflared/releases and save it as
`tools/cloudflared.exe`. The laptop must stay on while people use the link, and the link changes on
every restart.

Each character is saved as it is drawn to `data/raw/handwriting/drawn/<session>/` (image + pen strokes).
Data stays on the laptop running the server and is never committed. Uploads are limited to 2 MB and
must be PNG images.

## Data and licenses

- **Google Fonts**: mostly SIL Open Font License (OFL). Per the OFL FAQ, fonts generated by a model
  trained on OFL fonts are derivative works, so fonts produced by TULISANKU are released under the OFL.
- **NIST Special Database 19**: used under NIST's open-use terms.
- **Self-collected handwriting**: collected with written consent; not redistributed.
