"""
phase5_training/train.py
─────────────────────────
Phase 5: Full Training Pipeline

Trains the U-Net denoiser using the denoising score matching loss
derived in Phase 3.

Features:
  - Exponential Moving Average (EMA) of weights
  - Cosine + linear noise schedule comparison
  - W&B and TensorBoard logging
  - Checkpoint saving / resuming
  - Sample grid generation at regular intervals
  - Gradient clipping

Usage:
    python phase5_training/train.py
    python phase5_training/train.py --config configs/default.yaml
    python phase5_training/train.py --resume phase5_training/checkpoints/ckpt_epoch050.pt
"""

import os
import sys
import argparse
import math
import yaml
import time
import copy

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_forward.forward_sde import VPForwardSDE
from phase3_score_matching.score_matching import DenoisingScoreMatchingLoss
from phase4_architecture.models.unet import UNet


# ── Exponential Moving Average ────────────────────────────────────────────────

class EMA:
    """
    Exponential Moving Average of model weights.

    Update rule: θ_ema ← decay · θ_ema  +  (1 - decay) · θ

    WHY EMA HELPS:
    Training updates are noisy — each mini-batch gradient is a noisy
    estimate of the true gradient. EMA smooths this noise by averaging
    recent weight values. At inference, θ_ema represents a more stable,
    better-calibrated version of the model.

    The 'warmup' denominator handles early training when ema hasn't had
    many updates yet (corrects for bias toward zero).
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay     = decay
        self.step_count = 0
        # Store a COPY of model weights — does not affect training
        self.shadow    = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        """Update shadow weights from current model weights."""
        self.step_count += 1
        # Bias-corrected decay (ramps up from 0 toward target decay)
        decay = min(self.decay, (1 + self.step_count) / (10 + self.step_count))

        for shadow_p, model_p in zip(self.shadow.parameters(),
                                     model.parameters()):
            shadow_p.data.mul_(decay).add_(model_p.data, alpha=1 - decay)

    def get_model(self) -> nn.Module:
        """Return the EMA model (use for sampling, not training)."""
        return self.shadow


# ── Dataset helpers ───────────────────────────────────────────────────────────

def get_dataloader(cfg: dict) -> DataLoader:
    """Load and prepare the training dataset."""
    transform = T.Compose([
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),   # → [-1, 1]
    ])

    name = cfg["data"]["dataset"].lower()
    if name == "cifar10":
        dataset = torchvision.datasets.CIFAR10(
            root="data/raw", train=True, download=True, transform=transform
        )
    elif name == "mnist":
        transform = T.Compose([
            T.Resize(32), T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])
        dataset = torchvision.datasets.MNIST(
            root="data/raw", train=True, download=True, transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return DataLoader(
        dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )


# ── Learning rate warmup ──────────────────────────────────────────────────────

def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """
    Linear warmup followed by cosine decay.

    Warmup prevents the model from making large gradient steps at the
    start of training when the EMA hasn't stabilised yet.
    """
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Sample grid generator ─────────────────────────────────────────────────────

@torch.no_grad()
def generate_sample_grid(
    model: nn.Module,
    forward_sde: VPForwardSDE,
    device: str,
    n_samples: int = 64,
    num_steps: int = 250,
    save_path: str = None,
    cfg: dict = None,
) -> torch.Tensor:
    """
    Generate a grid of samples using DDPM ancestral sampling.
    Returns the grid tensor and optionally saves to disk.
    """
    model.eval()
    C = cfg["data"]["channels"] if cfg else 3
    H = W = cfg["data"]["image_size"] if cfg else 32

    # Start from pure Gaussian noise
    x = torch.randn(n_samples, C, H, W, device=device)

    dt        = 1.0 / num_steps
    times     = torch.linspace(1.0, dt, num_steps, device=device)

    sched = forward_sde.sched

    for t_val in times:
        t_batch = t_val.expand(n_samples)
        alpha_t = sched.alpha(t_batch.cpu()).to(device)
        sigma_t = sched.sigma(t_batch.cpu()).to(device)
        beta_t  = sched.beta(t_batch.cpu()).to(device)

        # Network prediction: ε_θ(x_t, t)
        eps_pred = model(x, t_batch)

        # DDPM posterior mean (equation 7 from DDPM paper):
        #   μ_θ(x_t, t) = (x_t - σ(t)/α(t-dt) · ε_θ) / α(t)/α(t-dt)
        # Simplified form for uniform dt:
        shape = (-1, 1, 1, 1)
        coeff = beta_t.view(shape) / sigma_t.view(shape)
        mean  = (x - coeff * eps_pred) / torch.sqrt(1 - beta_t * dt).view(shape)

        # Add noise (except at the last step)
        if t_val > dt + 1e-5:
            noise_scale = torch.sqrt(beta_t * dt).view(shape)
            x = mean + noise_scale * torch.randn_like(x)
        else:
            x = mean

    # Unnormalise: [-1, 1] → [0, 1]
    x = (x.clamp(-1, 1) + 1) / 2

    grid = torchvision.utils.make_grid(x, nrow=8, padding=2)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torchvision.utils.save_image(grid, save_path)

    model.train()
    return grid


# ── Main training loop ────────────────────────────────────────────────────────

def train(cfg: dict, resume_path: str = None):
    device = cfg["project"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU.")
        device = "cpu"

    torch.manual_seed(cfg["project"]["seed"])

    # ── Setup ──────────────────────────────────────────────────────────────
    forward_sde = VPForwardSDE(schedule=cfg["sde"]["schedule"])
    loss_fn     = DenoisingScoreMatchingLoss(forward_sde, weighting="simple")

    model = UNet(
        in_channels=cfg["data"]["channels"],
        base_channels=cfg["model"]["base_channels"],
        channel_mults=tuple(cfg["model"]["channel_mults"]),
        num_res_blocks=cfg["model"]["num_res_blocks"],
        attention_resolutions=tuple(cfg["model"]["attention_resolutions"]),
        dropout=cfg["model"]["dropout"],
        image_size=cfg["data"]["image_size"],
    ).to(device)

    print(f"Model: {model.count_parameters():,} parameters")

    ema       = EMA(model, decay=cfg["model"]["ema_decay"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"],
                                  betas=(0.9, 0.999), weight_decay=0.0)
    loader    = get_dataloader(cfg)

    total_steps   = len(loader) * cfg["training"]["epochs"]
    scheduler     = get_lr_scheduler(optimizer, cfg["training"]["lr_warmup_steps"],
                                     total_steps)

    # ── Logging ─────────────────────────────────────────────────────────────
    try:
        import wandb
        wandb.init(project=cfg["project"]["name"], config=cfg)
        use_wandb = True
    except Exception:
        use_wandb = False
        print("W&B not available — logging to console only.")

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=f"{cfg['training']['sample_dir']}/../logs")
    except Exception:
        writer = None

    # ── Resume ──────────────────────────────────────────────────────────────
    start_epoch = 0
    global_step = 0
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.shadow.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        print(f"Resumed from epoch {start_epoch}, step {global_step}")

    # ── Train ────────────────────────────────────────────────────────────────
    model.train()
    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(loader, desc=f"Epoch {epoch+1:03d}", leave=False)
        for batch in pbar:
            if isinstance(batch, (list, tuple)):
                x0 = batch[0].to(device)
            else:
                x0 = batch.to(device)

            # Forward pass + loss
            loss = loss_fn(model, x0)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),
                                     cfg["training"]["grad_clip"])
            optimizer.step()
            scheduler.step()
            ema.update(model)

            global_step += 1
            epoch_loss  += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             lr=f"{scheduler.get_last_lr()[0]:.2e}")

            # ── Step-level logging ──────────────────────────────────────
            if global_step % cfg["training"]["log_every"] == 0:
                lr_now = scheduler.get_last_lr()[0]
                if use_wandb:
                    wandb.log({"train/loss": loss.item(), "train/lr": lr_now,
                               "train/step": global_step})
                if writer:
                    writer.add_scalar("Loss/train", loss.item(), global_step)
                    writer.add_scalar("LR", lr_now, global_step)

            # ── Sample grid ──────────────────────────────────────────────
            if global_step % cfg["training"]["sample_every"] == 0:
                sample_path = (f"{cfg['training']['sample_dir']}/"
                               f"samples_step{global_step:07d}.png")
                generate_sample_grid(
                    ema.get_model(), forward_sde, device,
                    save_path=sample_path, cfg=cfg
                )
                print(f"\n  Sample grid saved: {sample_path}")

        # ── Epoch logging ─────────────────────────────────────────────────
        avg_loss = epoch_loss / len(loader)
        elapsed  = time.time() - t0
        print(f"Epoch {epoch+1:03d}/{cfg['training']['epochs']}  "
              f"loss={avg_loss:.4f}  time={elapsed:.1f}s")

        if use_wandb:
            wandb.log({"epoch/loss": avg_loss, "epoch": epoch + 1})

        # ── Checkpoint ────────────────────────────────────────────────────
        if (epoch + 1) % cfg["training"]["save_every"] == 0:
            ckpt_path = (f"{cfg['training']['checkpoint_dir']}/"
                         f"ckpt_epoch{epoch+1:04d}.pt")
            os.makedirs(cfg["training"]["checkpoint_dir"], exist_ok=True)
            torch.save({
                "epoch":       epoch,
                "global_step": global_step,
                "model":       model.state_dict(),
                "ema":         ema.shadow.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "config":      cfg,
            }, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

    if use_wandb:
        wandb.finish()
    if writer:
        writer.close()

    print("\nTraining complete.")
    return model, ema


# ── Entry point ───────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("=" * 55)
    print("  Phase 5: Training Run")
    print("=" * 55)
    print(f"  Config: {args.config}")
    print(f"  Device: {cfg['project']['device']}")
    print(f"  Dataset: {cfg['data']['dataset']}")
    print(f"  Schedule: {cfg['sde']['schedule']}")
    print()

    train(cfg, resume_path=args.resume)
