"""Use a trained GAN generator through the same predict() interface as the baselines."""
from pathlib import Path

import numpy as np
import torch

from .models.gan import Generator
from .precision import amp_dtype


class GanModel:
    name = "GAN"
    bf16 = True  # draw in half precision on the GPU (AdaptedGan draws in full precision)

    def __init__(self, checkpoint: Path, device: str = None, generator: Generator = None, content_bank=None):
        """Load from a checkpoint file, or wrap a generator that is still training."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if generator is None:
            ckpt = torch.load(checkpoint, map_location=self.device)
            generator = Generator(**ckpt["config"]).to(self.device)
            generator.load_state_dict(ckpt["generator_ema"])
            content_bank = ckpt["content_bank"]  # a tensor, so the safe weights_only loading works
        self.generator = generator.eval()
        self.content = torch.as_tensor(content_bank, dtype=torch.float32, device=self.device)

    def _autocast(self):
        return torch.autocast(self.device, dtype=amp_dtype(self.device), enabled=self.bf16 and self.device == "cuda")

    @torch.no_grad()
    def style_code(self, ref_images) -> torch.Tensor:
        """The writer's style code [1, style_dim] from their reference glyphs (uint8, ink = 255)."""
        refs = torch.as_tensor(np.asarray(ref_images, np.float32) / 255, device=self.device)[None, :, None]
        mask = torch.ones(1, refs.shape[1], dtype=torch.bool, device=self.device)
        with self._autocast():
            return self.generator.style_code(refs, mask).float()

    @torch.no_grad()
    def draw(self, code: torch.Tensor, target_idx) -> np.ndarray:
        """Draw the target characters in the style `code` -> [m, 64, 64] ink 0..1."""
        content = self.content[torch.as_tensor(target_idx, device=self.device)].unsqueeze(1)
        with self._autocast():
            out = self.generator.draw(content, code.to(self.device).expand(len(content), -1))
        return out.float().squeeze(1).cpu().numpy()

    def predict(self, ref_images, ref_idx, target_idx):
        return self.draw(self.style_code(ref_images), target_idx)  # one style code per writer
