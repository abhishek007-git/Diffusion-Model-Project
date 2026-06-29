"""
phase4_architecture/models/unet.py
────────────────────────────────────
Phase 4: U-Net Denoiser — Built From Scratch

ARCHITECTURE OVERVIEW
======================
We implement the standard DDPM U-Net:

    Input: (x_t [B,C,H,W], t [B]) → ε_pred [B,C,H,W]

    Timestep embedding:
        t → sinusoidal_embed(t) → MLP → [B, time_dim]

    U-Net encoder (downsampling):
        [B,C,H,W] → ResBlock → Attention → Downsample → ... → bottleneck

    U-Net decoder (upsampling):
        bottleneck → Upsample → ResBlock + skip → Attention → ... → [B,C,H,W]

    Each ResBlock receives the timestep embedding via addition.

DESIGN DECISIONS (and why)
===========================
- GroupNorm instead of BatchNorm:
    BatchNorm mixes across the batch dimension — bad when batch stats
    vary due to different noise levels. GroupNorm normalises within each
    sample independently.

- Self-attention only at low resolutions (≤16x16):
    Attention cost is O(N²) where N = H*W. At 32x32, N=1024 (manageable).
    At 64x64, N=4096 — memory explodes. Only add attention where spatial
    info is compact enough.

- Sinusoidal timestep embeddings:
    Same idea as Transformer positional encodings. Maps scalar t to a
    vector with different frequencies, letting the network distinguish
    t=0.3 from t=0.31 even though they're similar scalars.

- Residual connections:
    output = F(x) + x. The identity path ensures gradients flow back
    without vanishing through the learned transformation F.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ── Sinusoidal timestep embedding ────────────────────────────────────────────

class SinusoidalTimestepEmbedding(nn.Module):
    """
    Maps scalar timestep t ∈ [0,1] to a vector of dimension `dim`.

    Uses the formula from "Attention Is All You Need" (Vaswani et al.):
        embed[i]   = sin(t / 10000^(2i/dim))   for even i
        embed[i+1] = cos(t / 10000^(2i/dim))   for odd i

    MATHEMATICAL INSIGHT:
    Each pair (sin, cos) at a different frequency encodes t differently.
    Low frequencies → coarse-grained time; high frequencies → fine-grained.
    Together they uniquely identify any t in [0,1] — like GPS coordinates.

    Then we pass through an MLP to get the final embedding used by ResBlocks.
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "dim must be even for sin/cos pairing"
        self.dim = dim
        # MLP to project raw sinusoidal → usable embedding
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),              # Swish activation — smooth, non-zero for negatives
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [B] timestep values in [0, 1]

        Returns:
            embedding: [B, dim]
        """
        device    = t.device
        half_dim  = self.dim // 2
        # Frequencies: 1/10000^(2i/dim) for i=0,...,half_dim-1
        freqs     = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=device) / half_dim
        )
        # Outer product: t[B] x freqs[half_dim] → [B, half_dim]
        args      = t.unsqueeze(1) * freqs.unsqueeze(0)
        embedding = torch.cat([args.sin(), args.cos()], dim=-1)  # [B, dim]
        return self.mlp(embedding)


# ── Building blocks ──────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """
    Standard residual block with GroupNorm and timestep conditioning.

    Structure:
        x → GroupNorm → SiLU → Conv → + time_emb → GroupNorm → SiLU → Dropout → Conv
                                                                                    ↓
        x ──────────────────────────────────── (1x1 conv if channels change) ────→ +

    Timestep embedding is injected AFTER the first conv via addition.
    This lets the block produce different feature maps at each noise level.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        dropout: float = 0.1,
        num_groups: int = 32,
    ):
        super().__init__()

        # First normalisation + conv
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        # Timestep projection: maps time_dim → out_channels for injection
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )

        # Second normalisation + conv
        self.norm2   = nn.GroupNorm(num_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2   = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # Skip connection: match channel dimensions if needed
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:        [B, C_in, H, W]
            time_emb: [B, time_dim]

        Returns:
            [B, C_out, H, W]
        """
        h = self.conv1(F.silu(self.norm1(x)))
        # Inject timestep: [B, C_out] → [B, C_out, 1, 1] → broadcast
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttentionBlock(nn.Module):
    """
    Multi-head self-attention for 2D feature maps.

    Flattens spatial dimensions to get a sequence of N=H*W tokens,
    applies multi-head attention, then reshapes back.

    Applied only at low spatial resolutions (≤16×16) due to O(N²) cost.

    MATHEMATICAL NOTE:
    Attention(Q, K, V) = softmax(QK^T / √d_k) V
    where Q, K, V are linear projections of the flattened feature map.
    """

    def __init__(self, channels: int, num_heads: int = 8, num_groups: int = 32):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W]
        """
        B, C, H, W = x.shape
        h = self.norm(x)
        # Flatten spatial dims: [B, C, H, W] → [B, H*W, C]
        h = h.view(B, C, H * W).permute(0, 2, 1)
        h, _ = self.attn(h, h, h)
        # Reshape back
        h = h.permute(0, 2, 1).view(B, C, H, W)
        return x + h   # residual


class DownBlock(nn.Module):
    """Encoder block: ResBlocks + optional attention + 2× downsample."""

    def __init__(self, in_ch, out_ch, time_dim, num_res=2, use_attn=False,
                 dropout=0.1, num_groups=32):
        super().__init__()
        self.resnets = nn.ModuleList([
            ResidualBlock(in_ch if i == 0 else out_ch, out_ch, time_dim,
                          dropout, num_groups)
            for i in range(num_res)
        ])
        self.attns = nn.ModuleList([
            SelfAttentionBlock(out_ch) if use_attn else nn.Identity()
            for _ in range(num_res)
        ])
        # Strided conv for downsampling (learned, not pooling)
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x, time_emb):
        skips = []
        for resnet, attn in zip(self.resnets, self.attns):
            x = resnet(x, time_emb)
            x = attn(x) if isinstance(attn, SelfAttentionBlock) else x
            skips.append(x)
        x = self.downsample(x)
        return x, skips


class UpBlock(nn.Module):
    """Decoder block: 2× upsample + ResBlocks (with skip) + optional attention."""

    def __init__(self, in_ch, skip_ch, out_ch, time_dim, num_res=2,
                 use_attn=False, dropout=0.1, num_groups=32):
        super().__init__()
        # Upsample via nearest-neighbour + conv (smoother than ConvTranspose2d)
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
        )
        self.resnets = nn.ModuleList([
            ResidualBlock(
                (in_ch + skip_ch) if i == 0 else out_ch,
                out_ch, time_dim, dropout, num_groups
            )
            for i in range(num_res)
        ])
        self.attns = nn.ModuleList([
            SelfAttentionBlock(out_ch) if use_attn else nn.Identity()
            for _ in range(num_res)
        ])

    def forward(self, x, skips, time_emb):
        x = self.upsample(x)
        for i, (resnet, attn) in enumerate(zip(self.resnets, self.attns)):
            if i == 0:
                x = torch.cat([x, skips.pop()], dim=1)  # skip connection
            x = resnet(x, time_emb)
            x = attn(x) if isinstance(attn, SelfAttentionBlock) else x
        return x


class MiddleBlock(nn.Module):
    """Bottleneck: ResBlock + Attention + ResBlock."""

    def __init__(self, channels, time_dim, dropout=0.1, num_groups=32):
        super().__init__()
        self.res1 = ResidualBlock(channels, channels, time_dim, dropout, num_groups)
        self.attn = SelfAttentionBlock(channels)
        self.res2 = ResidualBlock(channels, channels, time_dim, dropout, num_groups)

    def forward(self, x, time_emb):
        x = self.res1(x, time_emb)
        x = self.attn(x)
        x = self.res2(x, time_emb)
        return x


# ── Full U-Net ────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    Denoising U-Net for score-based diffusion models.

    Architecture:
        Input (x_t, t)
            → timestep embed
            → Conv(in, base_ch)
            → [DownBlock × len(ch_mults)]    (encoder)
            → MiddleBlock                    (bottleneck)
            → [UpBlock × len(ch_mults)]      (decoder with skips)
            → GroupNorm → SiLU → Conv(base_ch, out)
            → ε_pred (same shape as x_t)

    Usage:
        model = UNet(in_channels=3, base_channels=128)
        eps_pred = model(x_t, t)   # t in [0, 1], shape [B]
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults: tuple = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attention_resolutions: tuple = (16, 8),
        dropout: float = 0.1,
        num_groups: int = 32,
        image_size: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        time_dim = base_channels * 4

        # ── Timestep embedding ───────────────────────────────────────────────
        self.time_embed = SinusoidalTimestepEmbedding(time_dim)

        # ── Initial projection ───────────────────────────────────────────────
        self.input_proj = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ── Build encoder ────────────────────────────────────────────────────
        channels = [base_channels]
        cur_ch   = base_channels
        cur_res  = image_size

        self.encoder = nn.ModuleList()
        for mult in channel_mults:
            out_ch   = base_channels * mult
            use_attn = cur_res in attention_resolutions
            self.encoder.append(
                DownBlock(cur_ch, out_ch, time_dim, num_res_blocks,
                          use_attn, dropout, num_groups)
            )
            channels.append(out_ch)
            cur_ch  = out_ch
            cur_res = cur_res // 2

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.middle = MiddleBlock(cur_ch, time_dim, dropout, num_groups)

        # ── Build decoder ─────────────────────────────────────────────────────
        self.decoder = nn.ModuleList()
        for mult in reversed(channel_mults):
            out_ch    = base_channels * mult
            skip_ch   = channels.pop()
            use_attn  = cur_res in attention_resolutions
            self.decoder.append(
                UpBlock(cur_ch, skip_ch, out_ch, time_dim, num_res_blocks,
                        use_attn, dropout, num_groups)
            )
            cur_ch  = out_ch
            cur_res = cur_res * 2

        # ── Output projection ─────────────────────────────────────────────────
        self.out_norm = nn.GroupNorm(num_groups, cur_ch)
        self.out_conv = nn.Conv2d(cur_ch, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: noisy image [B, C, H, W]
            t: diffusion time [B]  values in [0, 1]

        Returns:
            Predicted noise ε_θ(x_t, t), shape [B, C, H, W]
        """
        # Timestep embedding
        time_emb = self.time_embed(t)

        # Initial projection
        h = self.input_proj(x)

        # Encode (save skips for decoder)
        all_skips = []
        for down in self.encoder:
            h, skips = down(h, time_emb)
            all_skips.extend(skips)

        # Bottleneck
        h = self.middle(h, time_emb)

        # Decode (with skip connections)
        for up in self.decoder:
            n_skips  = len(up.resnets)
            skips    = all_skips[-n_skips:]
            all_skips = all_skips[:-n_skips]
            h = up(h, skips, time_emb)

        # Output
        return self.out_conv(F.silu(self.out_norm(h)))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Phase 4: U-Net Architecture Smoke Test")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    configs = [
        dict(in_channels=3, base_channels=128, image_size=32,
             channel_mults=(1, 2, 2, 2), attention_resolutions=(16, 8)),
        dict(in_channels=1, base_channels=64, image_size=32,
             channel_mults=(1, 2, 2), attention_resolutions=(8,)),
    ]

    for cfg in configs:
        model = UNet(**cfg).to(device)
        B = 4
        x = torch.randn(B, cfg["in_channels"], cfg["image_size"], cfg["image_size"],
                        device=device)
        t = torch.rand(B, device=device)

        with torch.no_grad():
            out = model(x, t)

        params = model.count_parameters()
        print(f"\n  Config: {cfg['in_channels']}ch, {cfg['image_size']}px, "
              f"base={cfg['base_channels']}")
        print(f"  Input:  {tuple(x.shape)}")
        print(f"  Output: {tuple(out.shape)}")
        print(f"  Params: {params:,}")
        assert out.shape == x.shape, "Output shape must match input shape!"
        print(f"  ✓ Shape check passed")

    print("\nPhase 4 architecture verified. Ready for training (Phase 5).")
