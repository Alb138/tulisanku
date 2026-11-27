"""Average and spread of the GAN's style codes over NIST training writers (for the app's sliders).

The GAN reads a writer's style as a code of 256 numbers. Measured here, once:
  mean   the "average handwriting" code. The app's style-strength slider moves a person's code
         towards it (plainer) or away from it (more of what makes their handwriting theirs):
         code = mean + s * (code - mean)
  codes  every measured writer's code. Without a diffusion model, the app makes alternative
         versions by blending a person's code with the codes of the writers most like them.
  std    how much each number varies between writers (for reference).

Output: <checkpoint folder>/style_stats.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tulisanku.adapt import AdaptedGan  # noqa: E402
from tulisanku.data import load_handwriting  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/gan_style/ema_015000.pt"))
    parser.add_argument("--writers", type=int, default=1000)
    args = parser.parse_args()

    images, mask, _ = load_handwriting("nist", "train")
    rows = np.sort(np.random.default_rng(0).choice(len(images), min(args.writers, len(images)), replace=False))
    gan = AdaptedGan(args.checkpoint)  # the app's model: full precision
    codes = torch.cat([gan.style_code(np.asarray(images[r])[mask[r]]).cpu() for r in rows])  # [writers, 256]
    stats = {"mean": codes.mean(0, keepdim=True), "std": codes.std(0, keepdim=True), "codes": codes,
             "writers": len(rows), "checkpoint": str(args.checkpoint)}
    out = args.checkpoint.parent / "style_stats.pt"
    torch.save(stats, out)
    spread = (codes - stats["mean"]).norm(dim=1)
    print(f"{len(rows)} writers -> {out}\n  distance of a writer's code from the average: "
          f"median {spread.median():.2f}, 10-90% {spread.quantile(0.1):.2f}-{spread.quantile(0.9):.2f}")


if __name__ == "__main__":
    main()
