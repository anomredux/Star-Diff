"""Lightweight U-Net for diffusion models (lucidrains style).

This is the U-Net architecture used by RDDM (Liu et al., CVPR 2024) and
Star-Diff (arXiv 2508.02528). It originates from Phil Wang's
`denoising-diffusion-pytorch` (https://github.com/lucidrains/denoising-diffusion-pytorch)
and differs significantly from the OpenAI/ADM U-Net used in LDM/Stable Diffusion:

    ┌──────────────────────────────────────────────────────────────────────┐
    │ Feature             │ This UNet (lucidrains)  │ OpenAI UNet (ADM)   │
    │─────────────────────│─────────────────────────│─────────────────────│
    │ Attention           │ LinearAttention O(n)    │ Full self-attn O(n²)│
    │ ResBlock            │ WeightStdConv+GN(8)     │ Conv+GN(32)+SiLU    │
    │ Time conditioning   │ scale-shift via MLP     │ scale-shift via MLP │
    │ Conditioning input  │ channel concat          │ concat or cross-attn│
    │ Norm                │ GroupNorm(8) + LayerNorm│ GroupNorm(32)        │
    │ Conv weight         │ Weight-standardized     │ Standard conv       │
    │ Typical size (dim=64)│ ~30M per UNet          │ ~95M per UNet       │
    └──────────────────────────────────────────────────────────────────────┘

The Star-Diff / RDDM framework instantiates **two** copies of this UNet:
one for residual prediction (r_θ) and one for noise prediction (ε_θ).

License: MIT (Phil Wang / lucidrains)
Adapted from: https://github.com/nachifur/RDDM (denoising_diffusion_pytorch.py)
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from torch import nn

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def exists(x):
    """Check if a value is not None."""
    return x is not None


def default(val, d):
    """Return ``val`` if it exists, otherwise ``d`` (or ``d()`` if callable)."""
    if exists(val):
        return val
    return d() if callable(d) else d


# ---------------------------------------------------------------------------
# Normalization layers
# ---------------------------------------------------------------------------


class WeightStandardizedConv2d(nn.Conv2d):
    """Conv2d with weight standardization (Qiao et al., arXiv 1903.10520).

    Weight standardization normalizes each output-channel filter to zero mean
    and unit variance before the convolution. It works synergistically with
    GroupNorm, improving training stability especially with small batch sizes
    (batch size 1 is standard in RDDM).
    """

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        weight = self.weight
        # Compute per-output-channel mean and variance over (in, kH, kW).
        mean = reduce(weight, "o ... -> o 1 1 1", "mean")
        var = reduce(weight, "o ... -> o 1 1 1", partial(torch.var, unbiased=False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()
        return F.conv2d(
            x,
            normalized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class LayerNorm(nn.Module):
    """Channel-wise LayerNorm for 4D tensors (B, C, H, W).

    Unlike nn.LayerNorm which operates on the last dim, this computes
    statistics over the channel dimension (dim=1) and applies a learnable
    per-channel scale parameter ``g``.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g


class PreNorm(nn.Module):
    """Apply LayerNorm before a module (pre-normalization pattern)."""

    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)


# ---------------------------------------------------------------------------
# Small helper modules
# ---------------------------------------------------------------------------


class Residual(nn.Module):
    """Wraps a module with a residual (skip) connection: out = fn(x) + x."""

    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def Upsample(dim: int, dim_out: int | None = None) -> nn.Sequential:
    """2× spatial upsampling via nearest-neighbor interpolation + 3×3 conv."""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1),
    )


def Downsample(dim: int, dim_out: int | None = None) -> nn.Conv2d:
    """2× spatial downsampling via strided 4×4 conv (no pooling)."""
    return nn.Conv2d(dim, default(dim_out, dim), 4, 2, 1)


# ---------------------------------------------------------------------------
# Positional / time embeddings
# ---------------------------------------------------------------------------


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for the diffusion timestep ``t``.

    Maps an integer timestep to a ``dim``-dimensional vector using sin/cos
    frequencies at exponentially-spaced wavelengths, following Vaswani et al.
    (Attention Is All You Need). This provides the model with a continuous
    representation of "how noisy is the input."
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]  # [B, half_dim]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)  # [B, dim]
        return emb


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------


class Block(nn.Module):
    """Single conv block: WeightStdConv2d → GroupNorm → SiLU.

    Optionally applies adaptive scale-shift from time embedding:
        out = (norm(conv(x))) * (scale + 1) + shift
    This is the FiLM (Feature-wise Linear Modulation) conditioning mechanism.
    """

    def __init__(self, dim: int, dim_out: int, groups: int = 8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    """Residual block with two conv blocks and optional time conditioning.

    Architecture:
        x ──→ Block1(x, scale_shift) ──→ Block2(h) ──→ (+) ──→ out
        │                                               │
        └──── 1×1 conv (if dim ≠ dim_out) ──────────────┘

    Time embedding is projected to (scale, shift) via a linear layer and
    injected into Block1 via FiLM conditioning.
    """

    def __init__(
        self,
        dim: int,
        dim_out: int,
        *,
        time_emb_dim: int | None = None,
        groups: int = 8,
    ):
        super().__init__()
        # Time embedding projection → 2 × dim_out (scale + shift)
        self.mlp = (
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, dim_out * 2),
            )
            if exists(time_emb_dim)
            else None
        )

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        # 1×1 conv to match dimensions for the residual connection
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, "b c -> b c 1 1")
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


# ---------------------------------------------------------------------------
# Attention modules
# ---------------------------------------------------------------------------


class LinearAttention(nn.Module):
    """Efficient linear attention (O(n) complexity).

    Uses kernel trick: softmax(Q)^T × softmax(K) × V instead of
    softmax(Q × K^T) × V. This avoids materializing the n×n attention
    matrix, making it feasible for high-resolution feature maps.

    Applied at **every** resolution level in the encoder and decoder
    (wrapped in Residual + PreNorm). This is a key difference from the
    OpenAI UNet which uses full O(n²) attention only at selected resolutions.
    """

    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            LayerNorm(dim),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads),
            qkv,
        )
        # Kernel trick: apply softmax to Q and K separately
        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale
        v = v / (h * w)
        # O(n) attention: context = K^T V, then out = Q × context
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(out, "b h c (x y) -> b (h c) x y", h=self.heads, x=h, y=w)
        return self.to_out(out)


class Attention(nn.Module):
    """Standard full self-attention (O(n²) complexity).

    Used only at the **bottleneck** (lowest resolution) of the UNet, where
    spatial dimensions are small enough for quadratic attention to be
    computationally feasible.
    """

    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads),
            qkv,
        )
        q = q * self.scale
        sim = torch.einsum("b h d i, b h d j -> b h i j", q, k)
        attn = sim.softmax(dim=-1)
        out = torch.einsum("b h i j, b h d j -> b h i d", attn, v)
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w)
        return self.to_out(out)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------


class Unet(nn.Module):
    """Lightweight U-Net for diffusion models (lucidrains / RDDM / Star-Diff).

    This is the denoising network that predicts either the residual (r_θ) or
    the noise (ε_θ) given a noisy image x_t and a timestep t. Star-Diff uses
    two separate instances of this UNet — one for each prediction target.

    Architecture overview (dim=64, dim_mults=(1,2,4,8), image_size=512):

        Input: [B, channels*2, 512, 512]  (x_t concat with x_input)
               ↓ init_conv (7×7)
        Level 0: dim=64,  512×512 → ResBlock×2 + LinearAttn + Downsample
        Level 1: dim=128, 256×256 → ResBlock×2 + LinearAttn + Downsample
        Level 2: dim=256, 128×128 → ResBlock×2 + LinearAttn + Downsample
        Level 3: dim=512,  64×64  → ResBlock×2 + LinearAttn (no downsample)
               ↓
        Bottleneck: ResBlock + FullAttention + ResBlock  (at 64×64)
               ↓
        Level 3: dim=512 → concat skip → ResBlock×2 + LinearAttn + Upsample
        Level 2: dim=256 → concat skip → ResBlock×2 + LinearAttn + Upsample
        Level 1: dim=128 → concat skip → ResBlock×2 + LinearAttn + Upsample
        Level 0: dim=64  → concat skip → ResBlock×2 + LinearAttn (no upsample)
               ↓ concat with init_conv residual
        final_res_block + final_conv (1×1)
        Output: [B, out_channels, 512, 512]

    Conditioning: The H&E condition image is concatenated with x_t along the
    channel dimension BEFORE being passed to this UNet. So ``channels`` should
    be set to 3 (for IHC) and ``self_condition=True`` is NOT used; instead the
    caller concatenates [x_t, x_input] to make a 6-channel input.

    Parameters:
        dim: Base channel count (RDDM default: 64).
        init_dim: Initial conv output channels (default: same as dim).
        out_dim: Output channels (default: same as input channels).
        dim_mults: Channel multipliers per level (default: (1, 2, 4, 8)).
        channels: Number of image channels (3 for RGB).
        resnet_block_groups: Number of groups for GroupNorm (default: 8).
    """

    def __init__(
        self,
        dim: int,
        init_dim: int | None = None,
        out_dim: int | None = None,
        dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        channels: int = 3,
        condition_channels: int = 3,
        resnet_block_groups: int = 8,
    ):
        super().__init__()

        self.channels = channels
        # Input: x_t (channels) concatenated with x_input (condition_channels)
        input_channels = channels + condition_channels

        init_dim = default(init_dim, dim)
        # 7×7 conv to project concatenated input to init_dim feature maps
        self.init_conv = nn.Conv2d(input_channels, init_dim, 7, padding=3)

        # Compute channel dimensions at each level
        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # --- Time embedding ---
        # Timestep t → sinusoidal embedding → MLP → time_dim
        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- Encoder (downsampling path) ---
        self.downs = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(
                nn.ModuleList(
                    [
                        # Two ResnetBlocks with time conditioning
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                        # LinearAttention at every level (O(n), efficient)
                        Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                        # Downsample (strided conv) except at the last level
                        (
                            Downsample(dim_in, dim_out)
                            if not is_last
                            else nn.Conv2d(dim_in, dim_out, 3, padding=1)
                        ),
                    ]
                )
            )

        # --- Bottleneck ---
        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        # Full O(n²) attention at the bottleneck only
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        # --- Decoder (upsampling path) ---
        self.ups = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            self.ups.append(
                nn.ModuleList(
                    [
                        # Input is concat(decoder_feat, skip_connection) → dim_out + dim_in
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                        Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                        (
                            Upsample(dim_out, dim_in)
                            if not is_last
                            else nn.Conv2d(dim_out, dim_in, 3, padding=1)
                        ),
                    ]
                )
            )

        # --- Output ---
        self.out_dim = default(out_dim, channels)
        # Final residual block takes concat(decoder_output, init_conv_residual)
        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(
        self, x: torch.Tensor, time: torch.Tensor, x_cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Noisy image x_t, shape [B, channels, H, W].
            time: Diffusion timestep, shape [B].
            x_cond: Condition image (H&E), shape [B, condition_channels, H, W].
                    If provided, concatenated with x along channel dim.
                    If None, x is assumed to already contain the concatenated input.

        Returns:
            Prediction (residual or noise), shape [B, out_dim, H, W].
        """
        # Concatenate condition if provided separately
        if exists(x_cond):
            x = torch.cat((x, x_cond), dim=1)

        # Initial 7×7 convolution
        x = self.init_conv(x)
        r = x.clone()  # Save for final residual connection

        # Time embedding: scalar t → vector
        t = self.time_mlp(time)

        # --- Encoder ---
        h = []  # Skip connections
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            x = attn(x)
            h.append(x)
            x = downsample(x)

        # --- Bottleneck ---
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # --- Decoder ---
        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            x = attn(x)
            x = upsample(x)

        # --- Output ---
        # Concat with init_conv residual (global skip connection)
        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)
