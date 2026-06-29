"""
phase8_extension/guided_generation.py
───────────────────────────────────────
Phase 8: Novel Extension — Classifier Guidance & Classifier-Free Guidance

MATHEMATICAL FOUNDATION
========================
This phase implements CONDITIONAL generation — "generate a sample
that belongs to class y" — using two approaches derived from
Bayes' rule applied to the score function.

APPROACH A: CLASSIFIER GUIDANCE (Dhariwal & Nichol, 2021)
-----------------------------------------------------------
We want ∇_x log p(x_t | y) — the conditional score.

By Bayes' rule:
    p(x_t | y) = p(y | x_t) · p(x_t) / p(y)

Taking gradient of log:
    ∇_x log p(x_t | y) = ∇_x log p(x_t)          [unconditional score]
                        + ∇_x log p(y | x_t)       [classifier gradient]

So: conditional score = unconditional score + γ · ∇_x log p_classifier(y | x_t)

where γ > 0 is the guidance scale (higher = stronger class conditioning).

Implementation:
  1. Train an unconditional diffusion model (Phase 5 model)
  2. Train a NOISY classifier p(y | x_t) on noisy images
  3. At sample time, add γ · ∇_x log p(y | x_t) to the score

APPROACH B: CLASSIFIER-FREE GUIDANCE (Ho & Salimans, 2022)
------------------------------------------------------------
Avoids training a separate classifier.

Instead, we train a SINGLE conditional model ε_θ(x_t, t, y)
with class dropout (with probability p_uncond, replace y with null label ∅).

At inference:
    ε̃_θ(x_t, t, y) = ε_θ(x_t, t, ∅)
                     + γ · [ε_θ(x_t, t, y) - ε_θ(x_t, t, ∅)]
                   = (1 - γ) · ε_θ(x_t, t, ∅) + γ · ε_θ(x_t, t, y)

Derivation (same as above via Bayes):
    ∇_x log p(x_t | y) ≈ ∇_x log p(x_t)
                        + γ · [∇_x log p(x_t | y) - ∇_x log p(x_t)]
                       ≈ s_uncond + γ · (s_cond - s_uncond)

This is the industry standard (Stable Diffusion, DALL-E 2, etc).
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_forward.forward_sde import VPForwardSDE
from phase4_architecture.models.unet import UNet, SinusoidalTimestepEmbedding


# ── Conditional U-Net (Classifier-Free Guidance) ─────────────────────────────

class ConditionalUNet(nn.Module):
    """
    Extension of the Phase 4 U-Net with class conditioning.

    Class label y is embedded into a vector, then ADDED to the
    timestep embedding before being injected into each ResBlock.

    During training, y is replaced with a null token ∅ with probability
    p_uncond — this lets the model learn both conditional AND unconditional
    distributions in a single training run.
    """

    def __init__(
        self,
        base_unet: UNet,
        num_classes: int,
        class_embed_dim: int = 512,
        p_uncond: float = 0.1,
    ):
        super().__init__()
        self.unet       = base_unet
        self.num_classes = num_classes
        self.p_uncond    = p_uncond

        # Class embedding: maps class label → vector of same size as time embedding
        # num_classes + 1 for the null token ∅
        time_dim = base_unet.time_embed.dim
        self.class_embed = nn.Embedding(num_classes + 1, time_dim)

        # Null class index (used when conditioning is dropped)
        self.null_class = num_classes

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
        force_uncond: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x:            noisy image [B, C, H, W]
            t:            diffusion time [B]
            y:            class labels [B]  (None → unconditional)
            force_uncond: if True, always use null token (for inference)

        Returns:
            ε_θ(x_t, t, y) or ε_θ(x_t, t, ∅)
        """
        B = x.shape[0]

        # Get timestep embedding from underlying UNet
        time_emb = self.unet.time_embed(t)   # [B, time_dim]

        if y is not None and not force_uncond:
            # During training: randomly drop class labels (classifier-free guidance trick)
            if self.training:
                drop_mask = torch.rand(B, device=x.device) < self.p_uncond
                y_effective = torch.where(drop_mask, self.null_class, y)
            else:
                y_effective = y

            class_emb = self.class_embed(y_effective)   # [B, time_dim]
        else:
            # Unconditional: use null embedding
            null = torch.full((B,), self.null_class, dtype=torch.long, device=x.device)
            class_emb = self.class_embed(null)

        # Add class embedding to time embedding
        # This is the conditioning injection point
        combined_emb = time_emb + class_emb   # [B, time_dim]

        # Forward through U-Net with combined embedding
        # We need to call the U-Net internals with the combined embedding
        h = self.unet.input_proj(x)
        all_skips = []
        for down in self.unet.encoder:
            h, skips = down(h, combined_emb)
            all_skips.extend(skips)
        h = self.unet.middle(h, combined_emb)
        for up in self.unet.decoder:
            n_skips   = len(up.resnets)
            skips     = all_skips[-n_skips:]
            all_skips = all_skips[:-n_skips]
            h = up(h, skips, combined_emb)
        return self.unet.out_conv(F.silu(self.unet.out_norm(h)))


# ── Classifier-Free Guided Sampler ───────────────────────────────────────────

class CFGSampler:
    """
    Classifier-Free Guidance sampler.

    At each step, makes TWO forward passes:
      1. Conditional:   ε_θ(x_t, t, y)
      2. Unconditional: ε_θ(x_t, t, ∅)

    Then interpolates:
      ε̃ = ε_uncond + γ · (ε_cond - ε_uncond)

    Higher γ = stronger class conditioning, but lower diversity.
    γ = 1 reduces to the unconditional model.
    γ = 0 uses only the unconditional model.
    Typical values: γ ∈ [2, 10] for good quality/diversity tradeoff.
    """

    def __init__(self, model: ConditionalUNet, forward_sde: VPForwardSDE, device: str):
        self.model  = model
        self.sched  = forward_sde.sched
        self.device = device

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        class_labels: torch.Tensor,
        guidance_scale: float = 5.0,
        num_steps: int = 250,
    ) -> torch.Tensor:
        """
        Generate class-conditional samples using CFG.

        Args:
            shape:          [B, C, H, W]
            class_labels:   [B] integer class labels
            guidance_scale: γ — how strongly to push toward the class
            num_steps:      DDIM steps

        Returns:
            samples [B, C, H, W]
        """
        x    = torch.randn(shape, device=self.device)
        y    = class_labels.to(self.device)
        dt   = 1.0 / num_steps
        times = torch.linspace(1.0, dt, num_steps, device=self.device)

        for t_val in tqdm(times, desc=f"CFG (γ={guidance_scale})", leave=False):
            t_batch = t_val.expand(shape[0])

            # Conditional prediction
            eps_cond   = self.model(x, t_batch, y=y)

            # Unconditional prediction
            eps_uncond = self.model(x, t_batch, y=None, force_uncond=True)

            # Classifier-Free Guidance interpolation
            eps_guided = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

            # DDIM update with guided noise prediction
            alpha_t     = self.sched.alpha(t_batch.cpu()).to(self.device)
            sigma_t     = self.sched.sigma(t_batch.cpu()).to(self.device)
            shape_1d    = (-1, 1, 1, 1)
            a_t         = alpha_t.view(shape_1d)
            s_t         = sigma_t.view(shape_1d)

            t_next      = (t_val - dt).clamp(min=0.0)
            t_next_batch = t_next.expand(shape[0])
            alpha_next  = self.sched.alpha(t_next_batch.cpu()).to(self.device).view(shape_1d)
            sigma_next  = self.sched.sigma(t_next_batch.cpu()).to(self.device).view(shape_1d)

            x0_pred = (x - s_t * eps_guided) / a_t
            x = alpha_next * x0_pred + sigma_next * eps_guided

        return x.clamp(-1, 1)


# ── Noisy Classifier (Classifier Guidance approach) ───────────────────────────

class NoisyClassifier(nn.Module):
    """
    Classifier p(y | x_t) trained on NOISY images.

    This is needed for Approach A (classifier guidance).
    Must be trained at ALL noise levels — otherwise gradients at high t
    will be meaningless.

    Architecture: small ConvNet → GlobalAvgPool → Linear(num_classes)
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10, base_ch: int = 64):
        super().__init__()
        time_dim = 128
        self.time_embed = SinusoidalTimestepEmbedding(time_dim)

        self.conv_net = nn.Sequential(
            nn.Conv2d(in_channels, base_ch,     3, padding=1), nn.SiLU(),
            nn.Conv2d(base_ch,     base_ch * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.GroupNorm(8, base_ch * 2),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.GroupNorm(16, base_ch * 4),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.time_proj  = nn.Linear(time_dim, base_ch * 4)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_ch * 4, num_classes),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: noisy image [B, C, H, W]
            t: diffusion time [B]

        Returns:
            class logits [B, num_classes]
        """
        h        = self.conv_net(x)
        time_emb = self.time_proj(self.time_embed(t))
        h        = h + time_emb[:, :, None, None]
        return self.classifier(h)


# ── Classifier Guided Sampler ─────────────────────────────────────────────────

class ClassifierGuidedSampler:
    """
    Classifier Guidance (Dhariwal & Nichol, 2021).

    At each step:
        ε̃ = ε_θ(x_t, t) - σ(t) · γ · ∇_x log p(y | x_t)

    The gradient ∇_x log p(y | x_t) requires a backward pass through
    the classifier — x_t.requires_grad must be True.
    """

    def __init__(
        self,
        diffusion_model: nn.Module,
        classifier: NoisyClassifier,
        forward_sde: VPForwardSDE,
        device: str,
    ):
        self.diff_model  = diffusion_model
        self.classifier  = classifier
        self.sched       = forward_sde.sched
        self.device      = device

    def sample(
        self,
        shape: tuple,
        target_class: int,
        guidance_scale: float = 5.0,
        num_steps: int = 250,
    ) -> torch.Tensor:
        x = torch.randn(shape, device=self.device)
        dt = 1.0 / num_steps
        times = torch.linspace(1.0, dt, num_steps, device=self.device)

        for t_val in tqdm(times, desc=f"Classifier guidance (γ={guidance_scale})", leave=False):
            t_batch = t_val.expand(shape[0])
            sigma_t = self.sched.sigma(t_batch.cpu()).to(self.device)

            # Unconditional diffusion model score
            with torch.no_grad():
                eps_pred = self.diff_model(x, t_batch)

            # Classifier gradient: ∇_x log p(y | x_t)
            x_in = x.detach().requires_grad_(True)
            logits   = self.classifier(x_in, t_batch)
            log_prob = F.log_softmax(logits, dim=-1)
            y_tensor = torch.full((shape[0],), target_class,
                                  dtype=torch.long, device=self.device)
            loss = F.nll_loss(log_prob, y_tensor)
            loss.backward()
            grad = x_in.grad.detach()

            # Add guidance: ε̃ = ε - σ(t) · γ · ∇_x log p(y|x_t)
            shape_1d = (-1, 1, 1, 1)
            eps_guided = eps_pred - sigma_t.view(shape_1d) * guidance_scale * grad

            # DDIM step with guided noise
            alpha_t   = self.sched.alpha(t_batch.cpu()).to(self.device).view(shape_1d)
            s_t       = sigma_t.view(shape_1d)
            t_next    = (t_val - dt).clamp(0)
            t_nb      = t_next.expand(shape[0])
            alpha_n   = self.sched.alpha(t_nb.cpu()).to(self.device).view(shape_1d)
            sigma_n   = self.sched.sigma(t_nb.cpu()).to(self.device).view(shape_1d)

            x0_pred = (x - s_t * eps_guided) / alpha_t
            x = (alpha_n * x0_pred + sigma_n * eps_guided).detach()

        return x.clamp(-1, 1)


# ── Visualise guidance scale sweep ───────────────────────────────────────────

@torch.no_grad()
def guidance_scale_sweep(
    cfg_sampler: CFGSampler,
    num_classes: int = 10,
    guidance_scales: list = [1.0, 2.0, 5.0, 10.0],
    samples_per_class: int = 4,
    save_path: str = "docs/figures/guidance_sweep.png",
):
    """
    Generate samples at different guidance scales to visualise the
    quality / diversity tradeoff — core result for Phase 8.
    """
    B = samples_per_class * num_classes
    shape = (B, 3, 32, 32)

    fig, axes = plt.subplots(len(guidance_scales), 1,
                              figsize=(12, 3 * len(guidance_scales)))

    for ax, gamma in zip(axes, guidance_scales):
        labels = torch.arange(num_classes).repeat(samples_per_class)
        labels = labels[torch.randperm(B)]

        samples = cfg_sampler.sample(shape, labels, guidance_scale=gamma, num_steps=200)
        samples = ((samples + 1) / 2).clamp(0, 1)
        grid    = torchvision.utils.make_grid(samples, nrow=num_classes, padding=2)

        ax.imshow(grid.permute(1, 2, 0).cpu().numpy())
        ax.set_title(f"Guidance scale γ = {gamma}", fontsize=11)
        ax.axis("off")

    plt.suptitle("Classifier-Free Guidance: quality vs diversity tradeoff",
                 fontsize=12, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ── Training loop for conditional model ──────────────────────────────────────

def train_conditional(
    base_model_ckpt: str,
    num_epochs: int = 100,
    guidance_prob: float = 0.1,
    device: str = "cuda",
):
    """
    Fine-tune a pre-trained unconditional model for class conditioning.

    We load the Phase 5 checkpoint and add class conditioning on top.
    This is more efficient than training from scratch.
    """
    # Load base model
    ckpt  = torch.load(base_model_ckpt, map_location=device)
    cfg   = ckpt.get("config", {})
    base  = UNet(
        in_channels=cfg.get("data", {}).get("channels", 3),
        base_channels=cfg.get("model", {}).get("base_channels", 128),
    ).to(device)
    base.load_state_dict(ckpt["ema"])

    # Wrap with conditional model
    num_classes = 10   # CIFAR-10
    cond_model  = ConditionalUNet(base, num_classes=num_classes,
                                  p_uncond=guidance_prob).to(device)

    optimizer = torch.optim.AdamW(cond_model.parameters(), lr=1e-4)
    forward_sde = VPForwardSDE(schedule=cfg.get("sde", {}).get("schedule", "cosine"))

    # Dataset
    transform = T.Compose([
        T.RandomHorizontalFlip(), T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
    dataset = torchvision.datasets.CIFAR10("data/raw", train=True,
                                            download=True, transform=transform)
    loader  = DataLoader(dataset, batch_size=64, shuffle=True,
                         num_workers=4, pin_memory=True)

    cond_model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for x0, y in pbar:
            x0, y = x0.to(device), y.to(device)
            B     = x0.shape[0]
            t     = torch.rand(B, device=device)
            eps   = torch.randn_like(x0)
            xt, _ = forward_sde.q_sample(x0, t, noise=eps)

            eps_pred = cond_model(xt, t, y=y)
            loss     = F.mse_loss(eps_pred, eps)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(cond_model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg = epoch_loss / len(loader)
        print(f"Epoch {epoch+1}: loss={avg:.4f}")

        if (epoch + 1) % 10 == 0:
            ckpt_path = f"phase8_extension/cond_model_epoch{epoch+1:04d}.pt"
            os.makedirs("phase8_extension", exist_ok=True)
            torch.save({"model": cond_model.state_dict(), "epoch": epoch}, ckpt_path)
            print(f"  Saved: {ckpt_path}")

    return cond_model


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to Phase 5 unconditional model checkpoint")
    parser.add_argument("--train",      action="store_true",
                        help="Fine-tune the conditional model")
    parser.add_argument("--guidance",   type=float, default=5.0)
    parser.add_argument("--epochs",     type=int,   default=50)
    args = parser.parse_args()

    print("=" * 55)
    print("  Phase 8: Classifier-Free Guidance")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.checkpoint and os.path.exists(args.checkpoint):
        if args.train:
            print("\nFine-tuning conditional model...")
            cond_model = train_conditional(
                args.checkpoint, num_epochs=args.epochs, device=device
            )
        else:
            print("\nLoading checkpoint for inference...")
            ckpt = torch.load(args.checkpoint, map_location=device)
            cfg  = ckpt.get("config", {})
            base = UNet(
                in_channels=cfg.get("data", {}).get("channels", 3),
                base_channels=cfg.get("model", {}).get("base_channels", 128),
            ).to(device)
            base.load_state_dict(ckpt.get("model", ckpt.get("ema", {})))
            cond_model = ConditionalUNet(base, num_classes=10).to(device)
            cond_model.eval()

            forward_sde = VPForwardSDE()
            sampler     = CFGSampler(cond_model, forward_sde, device)
            guidance_scale_sweep(sampler)
    else:
        print("\nNo checkpoint provided.")
        print("Architecture smoke test:")
        base  = UNet(base_channels=64, channel_mults=(1, 2)).to(device)
        cond  = ConditionalUNet(base, num_classes=10).to(device)
        x     = torch.randn(4, 3, 32, 32, device=device)
        t     = torch.rand(4, device=device)
        y     = torch.randint(0, 10, (4,), device=device)
        out   = cond(x, t, y=y)
        print(f"  Conditional output shape: {tuple(out.shape)}  ✓")
        print(f"\nTo train:   python phase8_extension/guided_generation.py --checkpoint <ckpt> --train")
        print(f"To sample:  python phase8_extension/guided_generation.py --checkpoint <ckpt>")

    print("\nPhase 8 complete.")
    print("Next: Phase 9 — evaluation, ablations, and FID computation.")
