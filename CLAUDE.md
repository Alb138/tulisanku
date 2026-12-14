# TULISANKU: notes for Claude Code

TULISANKU ("my handwriting") turns a photo of a few handwritten letters into a complete personal
handwriting font (0-9, A-Z, a-z + punctuation, .ttf and .woff2). A BINUS University Deep Learning
final project (COMP6826001) by a team of 3. Grading: app 40%, report 40%, demo video 20%.
Presentation and live demo: 21 December 2026. README.md has the full structure and commands.

## How it works
1. **Read the photo** (`tulisanku/scan.py`): lighting flattened, ink separated from paper, ruled
   lines removed, strokes grouped into letters and lines; a CNN labels each letter (+ word
   context, + the text the person types, which wins). Punctuation is read by shape and position.
2. **Normalize** (`tulisanku/nist.py: place_writer`): 64x64 letters, baseline row 43, capital
   height 36 px. The person's own letters are also kept at 256 px for the font.
3. **Generate the missing letters** (`tulisanku/studio.py`): the GAN is the default; one diffusion
   version adds variety and spare letters. `tidy()` (`tulisanku/neatness.py`) evens out the AI's
   slant, size, line position and pen width towards the person's own.
4. **Quality check** (`Studio.audit`): the font is rendered back and every AI letter is checked
   (present, on the line, in one piece, read correctly); failing ones are swapped for a version
   that passes.
5. **Font** (`tulisanku/font.py`): traced outlines -> quadratic contours -> fontTools TTF/WOFF2.
6. **App** (`webapp/server.py`, Flask + waitress, port 8001; `webapp/static/`): photo -> review ->
   studio (live canvas preview in `preview.js`, sliders, versions, letter editor) -> specimen.
   Start it with `TULISANKU.bat` (or `.venv/Scripts/python webapp/server.py`, `--share` for a
   public link via cloudflared).

## Models (all trained from scratch by the team; no pretrained models)
| Model | Checkpoint | Notes |
|---|---|---|
| Few-shot GAN, 5.4M (generator) | `checkpoints/gan_neat/ema_008000.pt` | content encoder (Inter glyph -> 16x16) + style encoder (refs -> 256-d, averaged) + AdaIN decoder; critic with a character head and a writer head (3,828 fonts/writers); hinge + 50xL1. Base `gan_style/ema_015000`, fine-tuned 8k steps on 32 neat handwriting fonts (`data.NEAT_FONTS`) with the style encoder frozen |
| Style statistics | `checkpoints/gan_style/style_stats.pt` | still valid for gan_neat (same style encoder) |
| Diffusion U-Net, 23.9M | `checkpoints/diffusion_large/ema_030000.pt` | trained on Kaggle T4; uses the GAN's frozen style encoder (from scratch it ignored the person); guidance 5, 25 DDIM steps, cleaned |
| App classifier, 2.66M | `checkpoints/audit_classifier.pt` | reads photos and runs the quality check |
| Evaluation classifier, 1.19M | `checkpoints/classifier.pt` | evaluation only |
| Style judge, 1.21M (CosFace) | `checkpoints/style.pt` | evaluation only |

The app and the evaluation deliberately use DIFFERENT classifiers, so the judge that scores the
results never makes the app's choices. Keep it that way.

## Key results (k = 5 reference letters; scripts/final_comparison.py, outputs/results/)
- 32 drawn sessions from 30 people (our own collection, test only): the app (GAN + tidy + quality
  check, 1 diffusion version) reads 91.8% correctly with a style score of 0.922; the nearest
  existing font reads 93.2% (difference -1.3 +- 3.3 points, not significant) but scores only 0.556
  on style (0.5 = chance; app +0.366 +- 0.109). With "clearer style": 94.3% / 0.913.
- The neat fine-tune raised the GAN's readability from 81.3% to 88.9% at the same style.
- Diffusion alphabets read 64-71% vs the GAN's 89%, so the GAN stays the default.
- With 3 diffusion versions the app read 92.9% (more spare letters for the quality check:
  -1.0 +- 0.8 points with 1, style unchanged); 1 was kept for speed and memory
  (`outputs/results/studio_drawn_3versions.csv` keeps the 3-version run).
- Re-measure after changing the app: `scripts/evaluate_studio.py --set drawn --diffusion
  checkpoints/diffusion_large/ema_030000.pt --guidance 5 --ddim-steps 25`, then
  `scripts/final_comparison.py`.

## Rules (important)
- **Never commit or publish anything in `data/`.** It holds friends' handwriting (collected with
  consent for this project only) and NIST images (not redistributable). `data/`, `checkpoints/`,
  `outputs/` and the Kaggle folders are gitignored. Never upload drawn handwriting to Kaggle.
- Report or slide figures that show handwriting use only the team's own session
  (writer "team-1", session 27dddc07). Other people's photos and drawings stay local.
- Course documents (*.docx, *.pdf) stay out of the repo, except `templates/*.pdf`.
- Generated fonts are released under the SIL Open Font License 1.1 (trained on OFL fonts).
- Commits: no "Co-Authored-By" or other Claude attribution lines.
- Credit any code or idea taken from elsewhere (uncredited reuse fails the course).

## Working on this machine
- Laptop: 7.2 GB RAM, RTX 3050 Laptop 4 GB. The app uses ~1 GB; close the browser and other apps
  before evaluations or training, or they run out of memory.
- On battery Windows switches the GPU off: plug in the charger and restart Python. Without a GPU
  the app shows GAN variations instead of the diffusion version.
- Use `.venv/Scripts/python`. Long runs (training, Kaggle) are in `notebooks/` and the README.
- Photos: a dark pen (pencil on lined paper is as light as the printed lines and fails), the
  writing filling the frame, a few capitals included, sent as a document if via WhatsApp.

## Working with the team
- Explain in plain language, step by step: what is being done and why. The team wants to learn
  while building.
- Measure before claiming: every model choice in this project was made on validation data and
  reported on held-out test sets.

## Still to do
- Report (title page, abstract, intro, related work, method, results, discussion and limitations,
  conclusion, references, team contributions), slides, demo video (< 5 min).
