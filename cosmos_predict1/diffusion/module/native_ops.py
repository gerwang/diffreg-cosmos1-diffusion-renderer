"""PyTorch implementations of the inference operators used by TE attention."""
import torch
from torch import nn


class RMSNorm(nn.Module):
    """TE-compatible weight name, epsilon and FP32 reduction; no zero-centered gamma."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, value):
        x = value.float()
        return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
                * self.weight.float()).to(value.dtype)


def apply_rotary_pos_emb(value, freqs, tensor_format="sbhd", fused=False):
    """TE's non-interleaved half rotation, including partial rotary dimensions.

    Frequencies use [sequence, 1, 1, rotary_dim]. Trigonometry is evaluated
    before conversion to the input dtype, as in TE's unfused reference.
    """
    if tensor_format not in ("sbhd", "bshd"):
        raise ValueError(f"Unsupported native RoPE layout: {tensor_format}")
    seq_len = value.shape[tensor_format.index("s")]
    if seq_len > freqs.shape[0]:
        raise ValueError("RoPE frequency sequence is shorter than the input")
    freqs = freqs[:seq_len]
    if tensor_format == "bshd":
        freqs = freqs.transpose(0, 1)
    dim = freqs.shape[-1]
    if dim % 2 or dim > value.shape[-1]:
        raise ValueError("RoPE dimension must be even and no larger than the head dimension")
    rotated, rest = value[..., :dim], value[..., dim:]
    first, second = rotated.chunk(2, dim=-1)
    half = torch.cat((-second, first), dim=-1)
    result = rotated * freqs.cos().to(value.dtype) + half * freqs.sin().to(value.dtype)
    return torch.cat((result, rest), dim=-1)
