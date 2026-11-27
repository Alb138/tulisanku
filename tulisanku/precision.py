"""Mixed precision: which 16-bit number format this GPU handles well.

Most of the work runs in 16-bit numbers (about twice as fast, half the memory):
  bfloat16  the same range as 32-bit numbers, a little less precise; needs an Ampere or newer
            GPU (compute capability 8+), like the laptop's RTX 3050
  float16   older GPUs such as Kaggle's T4 and P100. Its small range can round tiny gradients
            to zero, so training multiplies the loss up before backpropagation and divides
            the gradients back down (torch.amp.GradScaler, enabled only for float16).
"""
import torch


def amp_dtype(device: str = "cuda") -> torch.dtype:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.bfloat16  # autocast on the CPU uses bfloat16
