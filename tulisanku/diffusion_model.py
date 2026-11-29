"""Use a trained diffusion model through the same predict() interface as the baselines and the GAN.

clean=True removes specks and faint haze from the generated glyphs (adapt.clean_glyph, the
clean-up the app applies to every version). The diffusion model leaves small faint smudges
on the paper, invisible on the sample sheets, that the character classifier (trained on
perfectly clean backgrounds) reads as wide letters like W and M: on NIST validation writers,
legibility 0.36 raw -> 0.74 cleaned for the full-size model (scripts/diagnose_diffusion.py).
"""
from pathlib import Path

import numpy as np
import torch

from .adapt import clean_glyph
from .charset import CHARSET
from .models.diffusion import Diffusion, UNet
from .precision import amp_dtype


class DiffusionModel:
    name = "Diffusion"

    def __init__(self, checkpoint: Path = None, device: str = None, unet: UNet = None, content_bank=None,
                 n_steps: int = 25, guidance: float = 1.0, seed: int = 0, clean: bool = False):
        """Load from a checkpoint file, or wrap a U-Net that is still training. n_steps = DDIM
        steps per generation; guidance > 1 pushes the result further towards the person's style."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.shares_gan_code = False  # True: the U-Net reads style with the GAN's (frozen) style encoder
        if unet is None:
            ckpt = torch.load(checkpoint, map_location=self.device)
            unet = UNet(**ckpt["config"]).to(self.device)
            unet.load_state_dict(ckpt["unet_ema"])
            content_bank = ckpt["content_bank"]
            self.shares_gan_code = ckpt.get("style_from") not in (None, "None")
        self.unet = unet.eval()
        self.content = torch.as_tensor(content_bank, dtype=torch.float32, device=self.device) * 2 - 1
        self.diffusion = Diffusion(device=self.device)
        self.n_steps, self.guidance, self.seed, self.clean = n_steps, guidance, seed, clean

    def _autocast(self):
        return torch.autocast(self.device, dtype=amp_dtype(self.device), enabled=self.device == "cuda")

    @torch.no_grad()
    def _sample(self, style: torch.Tensor, seed: int) -> np.ndarray:
        """All 62 characters in one batch from the style embedding [1, emb] -> [62, 64, 64] ink 0..1.
        Always the full alphabet: one fixed shape (the GPU tunes its routines once, instead of for
        every new batch size), and with the same seed every character starts from the same noise."""
        content = self.content.unsqueeze(1)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with self._autocast():
            x0 = self.diffusion.sample(self.unet, content, style.expand(len(content), -1), self.unet.null_style,
                                       self.n_steps, self.guidance, generator)
        return ((x0.float() + 1) / 2).clamp(0, 1).squeeze(1).cpu().numpy()  # -1..1 -> ink 0..1

    @torch.no_grad()
    def predict(self, ref_images, ref_idx, target_idx):
        refs = torch.as_tensor(np.asarray(ref_images, np.float32) / 255, device=self.device)[None, :, None]
        mask = torch.ones(1, refs.shape[1], dtype=torch.bool, device=self.device)
        with self._autocast():
            style = self.unet.style_embedding(refs, mask)  # once per person
        out = self._sample(style, self.seed)[np.asarray(target_idx)]
        if self.clean:
            out = np.stack([clean_glyph(g, CHARSET[c]) for g, c in zip(out, np.asarray(target_idx))])
        return out

    @torch.no_grad()
    def versions(self, gan_code: torch.Tensor, seeds) -> np.ndarray:
        """Several alphabets in the style of a GAN style code [1, style_dim], one per noise seed
        -> [len(seeds), 62, 64, 64]. Only for a U-Net trained with --style-from (same style code)."""
        if not self.shares_gan_code:
            raise ValueError("this diffusion model reads style with its own encoder, not the GAN's")
        with self._autocast():
            style = self.unet.style_proj(gan_code.to(self.device))
        return np.stack([self._sample(style, seed) for seed in seeds])
