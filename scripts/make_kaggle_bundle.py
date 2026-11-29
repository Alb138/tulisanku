"""Pack what training on Kaggle needs into kaggle_upload/tulisanku-kaggle.zip (upload it as a
private Kaggle dataset, then run notebooks/02_train_diffusion_kaggle.ipynb).

Included: the code (tulisanku/, scripts/), the processed training data (Google Fonts glyphs and
NIST SD19 writers), the GAN checkpoint (its style encoder is reused) and the two evaluation
networks used for the validation scores during training.
Not included: the handwriting people drew for us (data/processed/drawn_*, data/raw). Their
consent says the drawings stay with the team; training does not need them.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload" / "tulisanku-kaggle.zip"
DATA = ["fonts_64.npz", "fonts_64.csv", "fonts_64_quality.csv", "nist_64.npz", "nist_64.csv"]
CHECKPOINTS = ["gan_style/ema_015000.pt", "gan_style/style_stats.pt", "classifier.pt", "audit_classifier.pt", "style.pt"]
README = """TULISANKU training bundle (private).
Code: tulisanku/, scripts/. Data: Google Fonts glyphs (SIL Open Font License) and NIST Special
Database 19 (courtesy of NIST), preprocessed to 64x64. No collected personal handwriting.
Run notebooks/02_train_diffusion_kaggle.ipynb with this dataset attached.
"""


def main():
    files = []
    for folder in ["tulisanku", "scripts"]:
        files += [p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in (".py", ".json")
                  and "__pycache__" not in p.parts]
    files += [ROOT / "data" / "processed" / name for name in DATA]
    files += [ROOT / "checkpoints" / name for name in CHECKPOINTS]
    files.append(ROOT / "requirements.txt")
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        sys.exit(f"missing: {missing}")
    data_files = [p for p in files if p.relative_to(ROOT).parts[0] == "data"]
    assert not any("drawn" in p.name or "raw" in p.parts for p in data_files), "personal drawings must not be uploaded"

    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as z:
        for p in files:
            # .npz and .pt are already compressed: store them as they are
            kind = zipfile.ZIP_STORED if p.suffix in (".npz", ".pt") else zipfile.ZIP_DEFLATED
            z.write(p, Path("tulisanku-kaggle") / p.relative_to(ROOT), compress_type=kind)
        z.writestr("tulisanku-kaggle/README_KAGGLE.txt", README)
    print(f"{OUT}  ({OUT.stat().st_size / 2**20:.0f} MB, {len(files) + 1} files)")


if __name__ == "__main__":
    main()
