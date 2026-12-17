"""Group-wise symmetric integer quantization in the layout the WGSL kernels read.

A weight `W[N, K]` (PyTorch `nn.Linear` layout: one row per output feature) is split
into groups of `group_size` consecutive input features. Each group has one fp16 scale
and signed integer codes `q` with `W ≈ q * scale`.

Packing (little-endian u32 words, row-major):

* int4: 8 codes per word, code `j` of the word in bits `[4j, 4j+4)`, two's complement.
* int8: 4 codes per word, code `j` of the word in bits `[8j, 8j+8)`, two's complement.
* int3: 3 words per group of 32 codes (the group size must be 32). Word 0 holds the low
  two bits of codes 0..15 (code `j` in bits `[2j, 2j+2)`), word 1 the low two bits of
  codes 16..31, word 2 the high (sign) bit of code `j` in bit `j`. Codes are 3-bit two's
  complement in [-4, 3].

The kernels sign-extend with `extractBits(i32(word), offset, bits)` (int3: `(v ^ 4) - 4`).
Scales are a row-major `[N, K / group_size]` fp16 array, padded to a multiple of 4 bytes.
"""

from __future__ import annotations

import numpy as np
import torch

# Fractions of the absmax scale tried per group; the one with the lowest squared error wins.
# Clipping a few outliers often lowers the error of the whole group for 4-bit codes.
_SCALE_SEARCH = {3: torch.linspace(0.60, 1.0, 21).tolist(), 4: torch.linspace(0.70, 1.0, 16).tolist(), 8: [1.0]}
BITS = (3, 4, 8)


def qrange(bits: int) -> tuple[int, int]:
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def _check(bits: int, k: int, group_size: int):
    if bits not in BITS:
        raise ValueError(f"bits must be one of {BITS}")
    if bits == 3 and group_size != 32:
        raise ValueError("int3 needs group_size 32")
    if k % group_size or (bits != 3 and group_size % (32 // bits)):
        raise ValueError(f"K={k} must be a multiple of group_size={group_size}")


def _search_scale(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Best fp16-representable scale per group of `w[..., group]` (lowest squared error)."""
    qmin, qmax = qrange(bits)
    amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    best_err = best_scale = None
    for ratio in _SCALE_SEARCH[bits]:
        # fp16 scales are what the kernel reads, so search over the rounded values.
        scale = (amax * ratio / qmax).to(torch.float16).to(torch.float32).clamp_min(1e-12)
        q = torch.clamp(torch.round(w / scale), qmin, qmax)
        err = ((q * scale - w) ** 2).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_scale = err, scale
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, scale, best_scale)
    return best_scale


@torch.no_grad()
def quantize(weight: torch.Tensor, bits: int, group_size: int, device: str = "cpu"):
    """Round-to-nearest quantization of `weight[N, K]`; return `(codes int8 [N, K], scales float16 [N, K/group])`."""
    n, k = weight.shape
    _check(bits, k, group_size)
    qmin, qmax = qrange(bits)
    w = weight.to(device=device, dtype=torch.float32).reshape(n, k // group_size, group_size)
    scale = _search_scale(w, bits)
    codes = torch.clamp(torch.round(w / scale), qmin, qmax).to(torch.int8).reshape(n, k)
    return codes.cpu(), scale.reshape(n, k // group_size).to(torch.float16).cpu()


@torch.no_grad()
def gptq_quantize(weight: torch.Tensor, hessian: torch.Tensor, bits: int, group_size: int, device: str = "cpu",
                  damp: float = 0.01, block: int = 128):
    """GPTQ (Frantar et al., 2022): quantize columns left to right and push each column's
    rounding error onto the not-yet-quantized columns, weighted by the inverse Hessian
    `H = sum(x x^T)` of the layer inputs. Same output format as `quantize`.

    Group scales are chosen (with the same search as `quantize`) when the first column of
    a group is reached, from the error-updated weights.
    """
    n, k = weight.shape
    _check(bits, k, group_size)
    if block % group_size:
        raise ValueError("block must be a multiple of group_size")
    qmin, qmax = qrange(bits)
    h = hessian.to("cpu").to(torch.float64)  # MPS has no float64: move first, then widen
    w = weight.to(device=device, dtype=torch.float32).clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1.0
    w[:, dead.to(device)] = 0.0
    h += damp * torch.mean(torch.diag(h)) * torch.eye(k, dtype=h.dtype)
    # Upper Cholesky factor of H^-1: row i holds the error-propagation weights of column i.
    hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    hinv = hinv.to(device=device, dtype=torch.float32)

    codes = torch.empty(n, k, dtype=torch.int8, device=device)
    scales = torch.empty(n, k // group_size, dtype=torch.float32, device=device)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        scale = None
        for i in range(i2 - i1):
            col = i1 + i
            if col % group_size == 0:
                scale = _search_scale(w1[:, i:i + group_size], bits)[:, 0]
                scales[:, col // group_size] = scale
            q = torch.clamp(torch.round(w1[:, i] / scale), qmin, qmax)
            codes[:, col] = q.to(torch.int8)
            e = (w1[:, i] - q * scale) / hinv1[i, i]
            w1[:, i:] -= e[:, None] * hinv1[i, i:][None, :]
            err1[:, i] = e
        w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    return codes.cpu(), scales.to(torch.float16).cpu()


def dequantize(codes: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    n, k = codes.shape
    w = codes.to(torch.float32).reshape(n, k // group_size, group_size)
    return (w * scales.to(torch.float32)[..., None]).reshape(n, k)


def pack_codes(codes: torch.Tensor, bits: int) -> bytes:
    """Pack int8 codes `[N, K]` into little-endian u32 words."""
    c = codes.numpy().astype(np.int32) & ((1 << bits) - 1)
    n, k = c.shape
    if bits == 3:
        g = c.reshape(n, k // 32, 2, 16).astype(np.uint32)
        lo = np.bitwise_or.reduce((g & 3) << (np.arange(16, dtype=np.uint32) * 2), axis=-1)  # [n, groups, 2]
        hi = np.bitwise_or.reduce(((g >> 2) & 1).reshape(n, k // 32, 32) << np.arange(32, dtype=np.uint32), axis=-1)
        return np.concatenate([lo, hi[..., None]], axis=-1).astype("<u4").tobytes()
    per_word = 32 // bits
    c = c.reshape(n, k // per_word, per_word).astype(np.uint32)
    shifts = (np.arange(per_word, dtype=np.uint32) * bits)[None, None, :]
    words = np.bitwise_or.reduce(c << shifts, axis=-1).astype("<u4")
    return words.tobytes()


def unpack_codes(data: bytes | np.ndarray, n: int, k: int, bits: int) -> np.ndarray:
    """Inverse of `pack_codes`: int32 codes `[N, K]`."""
    words = np.frombuffer(data, dtype="<u4") if isinstance(data, bytes) else np.asarray(data, dtype=np.uint32)
    if bits == 3:
        w = words.reshape(n, k // 32, 3)
        lo = (w[..., :2, None] >> (np.arange(16, dtype=np.uint32) * 2)) & 3  # [n, groups, 2, 16]
        hi = (w[..., 2, None] >> np.arange(32, dtype=np.uint32)) & 1  # [n, groups, 32]
        v = (lo.reshape(n, k // 32, 32) | (hi << 2)).astype(np.int32).reshape(n, k)
        return (v ^ 4) - 4
    per_word = 32 // bits
    w = words.reshape(n, k // per_word)
    shifts = (np.arange(per_word, dtype=np.uint32) * bits)[None, None, :]
    v = ((w[..., None] >> shifts) & ((1 << bits) - 1)).astype(np.int32).reshape(n, k)
    return np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)


def pack_scales(scales: torch.Tensor) -> bytes:
    data = scales.numpy().astype("<f2").tobytes()
    return data + b"\0" * (-len(data) % 4)
