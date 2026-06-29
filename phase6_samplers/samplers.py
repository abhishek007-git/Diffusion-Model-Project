"""
phase6_samplers/samplers.py
────────────────────────────
Phase 6: Three Samplers — One Underlying Math

MATHEMATICAL INSIGHT
====================
All three samplers are different discretisations of the SAME
continuous-time object: the reverse-time SDE (or its deterministic
counterpart, the probability flow ODE).

                     Continuous
              ┌────────────────────────┐
              │   Reverse-time SDE     │
              │ dx = [f - g²·s] dt    │
              │      + g dW̄_t         │
              └────────────────────────┘
                    /          \\
          stochastic            deterministic
         (η=1, noise)           (η=0, ODE)
              /                    \\
    ┌──────────────┐        ┌──────────────────┐
    │ DDPM sampler │        │ Probability flow │
    │ Euler-Maruy. │        │    ODE (FFJORD)  │
    └──────────────┘        └──────────────────┘
             \\                  /
          DDIM interpolates
          between them (η ∈ [0,1])
          ┌────────────────────────┐
          │   DDIM sampler        │
          │ deterministic η=0 →   │
          │ stochastic  η=1 ≡ DDPM│
          └────────────────────────┘

KEY CONSEQUENCE:
  - DDPM (1000 steps) is slow but has lower variance samples
  - DDIM (50-200 steps) is ~5-20× faster, same quality
  - ODE sampler allows exact likelihood computation (Phase 7)

Run: python phase6_samplers/samplers.py --checkpoint <path>
"""

import os
import sys
import torch
import torch.nn as nn
import torchvision
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_forward.forward_sde import VPForwardSDE, CosineSchedule


# ── Base sampler ─────────────────────────────────────────────────────────────

class BaseSampler:
    """Abstract base for all samplers."""

    def __init__(self, model: nn.Module, forward_sde: VPForwardSDE, device: str):
        self.model   = model
        self.sde     = forward_sde
        self.sched   = forward_sde.sched
        self.device  = device

    @torch.no_grad()
    def sample(self, shape: tuple, num_steps: int, **kwargs) -> torch.Tensor:
        raise NotImplementedError


# ── Sampler 1: DDPM Ancestral Sampling ───────────────────────────────────────

class DDPMSampler(BaseSampler):
    """
    MATHEMATICAL DERIVATION:
    ========================
    The DDPM sampler is Euler-Maruyama applied to the reverse-time SDE:

        x_{t-dt} = x_t
                   + [½β(t)x_t + β(t)·s_θ(x_t,t)] dt
                   + √(β(t)·dt) · z,   z ~ N(0,I)

    In discrete notation (t goes from T down to 0):

        x_{t-1} = (1/√α_t) · [x_t - (1-α_t)/√(1-ᾱ_t) · ε_θ(x_t,t)]
                + √(β_t) · z

    where α_t = 1 - β_t, ᾱ_t = Π_{s=1}^{t} α_s.

    The noise z is NOT added at the final step (t=0).

    RUNTIME: O(T) model evaluations — typically T=1000.
    """

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        num_steps: int = 1000,
        clamp: bool = True,
    ) -> torch.Tensor:
        x = torch.randn(shape, device=self.device)
        dt = 1.0 / num_steps
        times = torch.linspace(1.0, dt, num_steps, device=self.device)

        for t_val in tqdm(times, desc="DDPM", leave=False):
            t_batch = t_val.expand(shape[0])
            alpha_t = self.sched.alpha(t_batch.cpu()).to(self.device)
            sigma_t = self.sched.sigma(t_batch.cpu()).to(self.device)
            beta_t  = self.sched.beta(t_batch.cpu()).to(self.device)

            eps_pred = self.model(x, t_batch)

            # Coefficient for noise prediction → mean prediction
            shape_1d = (-1, 1, 1, 1) if x.ndim == 4 else (-1, 1)
            coeff = (beta_t * dt / sigma_t).view(shape_1d)
            denom = torch.sqrt(1 - beta_t * dt).view(shape_1d)

            mean  = (x - coeff * eps_pred) / denom

            # Add noise at all steps except the last
            if t_val > dt + 1e-5:
                noise_scale = torch.sqrt(beta_t * dt).view(shape_1d)
                x = mean + noise_scale * torch.randn_like(x)
            else:
                x = mean

        return x.clamp(-1, 1) if clamp else x


# ── Sampler 2: DDIM (Denoising Diffusion Implicit Models) ────────────────────

class DDIMSampler(BaseSampler):
    """
    MATHEMATICAL DERIVATION:
    ========================
    DDIM (Song et al., 2020) defines a NON-MARKOVIAN forward process
    that has the SAME marginals q_t(x_t|x_0) as DDPM, but allows
    deterministic reverse sampling.

    The DDIM update rule is:

        x̂_0 = (x_t - σ(t) · ε_θ(x_t,t)) / α(t)     [predicted clean image]

        x_{t-dt} = α(t-dt) · x̂_0
                 + √(σ²(t-dt) - η²σ²(t)) · ε_θ(x_t,t)
                 + η · σ(t) · z,   z ~ N(0,I)

    where η ∈ [0, 1] controls stochasticity:
        η = 0: fully deterministic (DDIM)  → faster, consistent trajectories
        η = 1: reduces to DDPM              → more sample diversity

    KEY ADVANTAGE: η=0 allows taking large steps (50-200 instead of 1000)
    because the update is an ODE step, not a stochastic SDE step.

    RUNTIME: O(S) evaluations where S << T. Typically S = 50-200.
    """

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        num_steps: int = 200,
        eta: float = 0.0,
        clamp: bool = True,
    ) -> torch.Tensor:
        x      = torch.randn(shape, device=self.device)
        times  = torch.linspace(1.0, 0.0, num_steps + 1, device=self.device)

        for i in tqdm(range(num_steps), desc=f"DDIM(η={eta})", leave=False):
            t_now  = times[i]
            t_next = times[i + 1]

            t_batch = t_now.expand(shape[0])
            alpha_t   = self.sched.alpha(t_batch.cpu()).to(self.device)
            sigma_t   = self.sched.sigma(t_batch.cpu()).to(self.device)

            t_next_batch = t_next.expand(shape[0])
            alpha_next = self.sched.alpha(t_next_batch.cpu()).to(self.device)
            sigma_next = self.sched.sigma(t_next_batch.cpu()).to(self.device)

            eps_pred = self.model(x, t_batch)

            shape_1d = (-1, 1, 1, 1) if x.ndim == 4 else (-1, 1)
            a_t   = alpha_t.view(shape_1d)
            s_t   = sigma_t.view(shape_1d)
            a_n   = alpha_next.view(shape_1d)
            s_n   = sigma_next.view(shape_1d)

            # Predict x̂_0 from x_t and ε_θ
            x0_pred = (x - s_t * eps_pred) / a_t

            # DDIM update: deterministic part + stochastic part
            sigma_up = eta * s_n   # stochastic component scale
            sigma_dir = torch.sqrt(torch.clamp(s_n**2 - sigma_up**2, min=0))

            x = a_n * x0_pred + sigma_dir * eps_pred

            if eta > 0 and t_next > 1e-5:
                x = x + sigma_up * torch.randn_like(x)

        return x.clamp(-1, 1) if clamp else x


# ── Sampler 3: Probability Flow ODE ──────────────────────────────────────────

class ProbabilityFlowODESampler(BaseSampler):
    """
    MATHEMATICAL DERIVATION:
    ========================
    Song et al. (2021) showed that the reverse-time SDE has an
    equivalent DETERMINISTIC process — the probability flow ODE —
    that has the SAME MARGINAL DISTRIBUTIONS at every time t.

    The probability flow ODE is:

        dx/dt = f(x,t) - ½ g²(t) · ∇_x log p_t(x)

    Compare with the reverse SDE:

        dx = [f(x,t) - g²(t) · ∇_x log p_t(x)] dt  +  g(t) dW̄_t

    The ODE has HALF the score coefficient — the other half becomes
    the diffusion term in the SDE. Setting diffusion = 0 (deterministic)
    requires compensating by halving the score coefficient.

    CRITICAL PROPERTY:
    Since this is an ODE, we can:
    1. Run it FORWARD to map data → noise (encoding)
    2. Run it BACKWARD to map noise → data (generation)
    3. Compute EXACT log-likelihoods using the change-of-variables formula
       (the Hutchinson trace estimator — implemented in Phase 7)

    We use the Euler method here; RK45 via torchdiffeq gives higher accuracy.
    """

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        num_steps: int = 500,
        clamp: bool = True,
        use_rk45: bool = False,
    ) -> torch.Tensor:

        if use_rk45:
            return self._sample_rk45(shape)

        x      = torch.randn(shape, device=self.device)
        dt     = 1.0 / num_steps
        times  = torch.linspace(1.0, dt, num_steps, device=self.device)

        for t_val in tqdm(times, desc="ODE (Euler)", leave=False):
            t_batch = t_val.expand(shape[0])
            alpha_t = self.sched.alpha(t_batch.cpu()).to(self.device)
            sigma_t = self.sched.sigma(t_batch.cpu()).to(self.device)
            beta_t  = self.sched.beta(t_batch.cpu()).to(self.device)

            eps_pred = self.model(x, t_batch)

            # score = -eps_pred / sigma_t
            shape_1d = (-1, 1, 1, 1) if x.ndim == 4 else (-1, 1)
            score    = -eps_pred / sigma_t.view(shape_1d)

            # Probability flow ODE drift (HALF the score coefficient):
            #   dx/dt = f(x,t) - ½ g²(t) · score
            #         = -½β(t)x - ½β(t)·score
            f_x  = -0.5 * beta_t.view(shape_1d) * x
            drift = f_x - 0.5 * beta_t.view(shape_1d) * score

            # Euler step (BACKWARD in time, so subtract dt)
            x = x - drift * dt    # note: time runs 1→0, so dx = -drift·dt

        return x.clamp(-1, 1) if clamp else x

    def _sample_rk45(self, shape: tuple) -> torch.Tensor:
        """Higher-order ODE solver using torchdiffeq."""
        try:
            from torchdiffeq import odeint
        except ImportError:
            raise ImportError("Install torchdiffeq: pip install torchdiffeq")

        def ode_fn(t, x):
            """dx/dt for the probability flow ODE at time t (scalar)."""
            if x.ndim == 1:
                # odeint flattens — unflatten to original shape
                x = x.view(shape)
            t_batch = t.expand(shape[0])
            sigma_t = self.sched.sigma(t_batch.cpu()).to(self.device)
            beta_t  = self.sched.beta(t_batch.cpu()).to(self.device)

            with torch.enable_grad():
                eps_pred = self.model(x, t_batch)

            shape_1d = (-1, 1, 1, 1) if x.ndim == 4 else (-1, 1)
            score    = -eps_pred / sigma_t.view(shape_1d)
            f_x      = -0.5 * beta_t.view(shape_1d) * x
            drift    = f_x - 0.5 * beta_t.view(shape_1d) * score
            # NOTE: ODE integrates t: 1→0, so we negate drift direction
            return -drift.view(-1)   # flattened for odeint

        x0 = torch.randn(shape, device=self.device).view(-1)
        t_span = torch.tensor([1.0, 0.01], device=self.device)
        x_final = odeint(ode_fn, x0, t_span, method="rk4",
                         options={"step_size": 0.01})[-1]
        return x_final.view(shape).clamp(-1, 1)


# ── Comparison experiment ─────────────────────────────────────────────────────

def compare_samplers(
    model: nn.Module,
    forward_sde: VPForwardSDE,
    device: str,
    shape: tuple = (16, 3, 32, 32),
    save_dir: str = "docs/figures",
):
    """
    Compare all three samplers on:
    - Sample quality (visual)
    - Speed (wall-clock time)
    - Quality vs number of steps

    This experiment is the empirical counterpart to the Phase 6 derivation:
    "All three are the same continuous object, differently discretised."
    """
    import time

    os.makedirs(save_dir, exist_ok=True)

    samplers = {
        "DDPM (1000 steps)":      (DDPMSampler(model, forward_sde, device), 1000),
        "DDIM η=0 (200 steps)":   (DDIMSampler(model, forward_sde, device), 200),
        "DDIM η=0 (50 steps)":    (DDIMSampler(model, forward_sde, device), 50),
        "ODE-Euler (500 steps)":  (ProbabilityFlowODESampler(model, forward_sde, device), 500),
    }

    results = {}
    for name, (sampler, steps) in samplers.items():
        print(f"\nRunning {name}...")
        t0 = time.time()
        with torch.no_grad():
            if "DDIM" in name:
                eta = float(name.split("η=")[1].split()[0])
                samples = sampler.sample(shape, num_steps=steps, eta=eta)
            else:
                samples = sampler.sample(shape, num_steps=steps)
        elapsed = time.time() - t0
        results[name] = {"samples": samples, "time": elapsed, "steps": steps}
        print(f"  Done in {elapsed:.1f}s")

    # Save comparison grid
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 5))
    for ax, (name, res) in zip(axes, results.items()):
        imgs = ((res["samples"] + 1) / 2).clamp(0, 1)
        grid = torchvision.utils.make_grid(imgs, nrow=4, padding=2)
        ax.imshow(grid.permute(1, 2, 0).cpu().numpy())
        ax.set_title(f"{name}\n({res['time']:.1f}s)", fontsize=9)
        ax.axis("off")

    plt.suptitle("Sampler comparison — same model, different discretisations",
                 fontsize=11)
    plt.tight_layout()
    save_path = os.path.join(save_dir, "sampler_comparison.png")
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {save_path}")

    # Print timing table
    print("\nSampler timing summary:")
    print(f"{'Sampler':<30} {'Steps':>6}  {'Time (s)':>10}")
    print("─" * 52)
    for name, res in results.items():
        print(f"{name:<30} {res['steps']:>6}  {res['time']:>10.1f}")

    return results


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=False,
                        help="Path to trained model checkpoint")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    print("=" * 55)
    print("  Phase 6: Three Samplers")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.checkpoint and os.path.exists(args.checkpoint):
        from phase4_architecture.models.unet import UNet
        ckpt  = torch.load(args.checkpoint, map_location=device)
        cfg   = ckpt.get("config", {})
        model = UNet(
            in_channels=cfg.get("data", {}).get("channels", 3),
            base_channels=cfg.get("model", {}).get("base_channels", 128),
        ).to(device)
        model.load_state_dict(ckpt["ema"])
        model.eval()

        forward_sde = VPForwardSDE(schedule=cfg.get("sde", {}).get("schedule", "cosine"))
        compare_samplers(model, forward_sde, device)
    else:
        print("No checkpoint provided. Running architecture-only smoke test.")
        from phase4_architecture.models.unet import UNet
        model = UNet(base_channels=64, channel_mults=(1, 2)).to(device)
        model.eval()
        forward_sde = VPForwardSDE()
        ddim = DDIMSampler(model, forward_sde, device)
        sample = ddim.sample((4, 3, 32, 32), num_steps=10)
        print(f"  DDIM smoke test: {tuple(sample.shape)}  ✓")

    print("\nPhase 6 complete.")
    print("Next step: Phase 7 — exact log-likelihoods via Hutchinson trace.")
