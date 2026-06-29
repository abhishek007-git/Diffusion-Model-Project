"""
phase1_forward/forward_sde.py
──────────────────────────────
Phase 1: Forward Diffusion Process as an SDE

MATHEMATICAL FOUNDATION
========================
We model the forward process as a Variance-Preserving (VP) SDE:

    dx = -½ β(t) x dt  +  √β(t) dW_t          ... (1)

This is an Ornstein-Uhlenbeck process. The drift pulls x toward 0
and the diffusion injects noise scaled by √β(t).

KEY RESULT: because (1) is linear-Gaussian, the marginal distribution
p_t(x_t | x_0) is Gaussian with closed form:

    p_t(x_t | x_0) = N(x_t ; α(t)·x_0, σ²(t)·I)  ... (2)

where:
    α(t) = exp(-½ ∫₀ᵗ β(s)ds)                    (signal decay)
    σ²(t) = 1 - exp(-∫₀ᵗ β(s)ds)                  (noise variance)

This means: x_t = α(t)·x_0  +  σ(t)·ε,  ε ~ N(0,I)   ... (3)

Equation (3) is the REPARAMETERISATION TRICK that makes training tractable —
we can sample ANY x_t directly from x_0 without simulating all steps.

IMPLEMENTATION
==============
Run: python phase1_forward/forward_sde.py
Output: docs/figures/forward_diffusion.gif
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from sklearn.datasets import make_moons, make_swiss_roll
import os
import math


# ── Noise schedule ───────────────────────────────────────────────────────────

class LinearSchedule:
    """
    β(t) = β_min + t·(β_max - β_min),  t ∈ [0, 1]

    Integral: ∫₀ᵗ β(s)ds = β_min·t + ½(β_max - β_min)·t²
    """
    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        """β(t) — instantaneous noise rate."""
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def integral_beta(self, t: torch.Tensor) -> torch.Tensor:
        """∫₀ᵗ β(s)ds  — cumulative noise."""
        return self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        """α(t) = exp(-½ ∫₀ᵗ β(s)ds)  — signal coefficient."""
        return torch.exp(-0.5 * self.integral_beta(t))

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        """σ(t) = √(1 - α²(t))  — noise standard deviation."""
        return torch.sqrt(1.0 - self.alpha(t)**2 + 1e-8)


class CosineSchedule:
    """
    α(t) = cos(π/2 · (t + s)/(1 + s))² / cos(π/2 · s/(1+s))²

    The cosine schedule keeps α(t) close to 1 longer than the linear schedule,
    then drops quickly. This preserves more signal early in the forward process,
    which translates to better sample quality and lower NLL (Phase 7).

    Reference: Nichol & Dhariwal, "Improved DDPM" (2021)
    """
    def __init__(self, s: float = 0.008):
        self.s = s
        self._cos_s = math.cos(math.pi * s / (1 + s) / 2)**2

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        cos_t = torch.cos(math.pi * (t + self.s) / (1 + self.s) / 2)**2
        return cos_t / self._cos_s

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(1.0 - self.alpha(t)**2 + 1e-8)

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        """Derived β(t) = -2 · d(log α)/dt."""
        # Numerical differentiation (α has a clean closed form but β less so)
        dt = 1e-5
        log_alpha_t  = torch.log(self.alpha(t) + 1e-8)
        log_alpha_tp = torch.log(self.alpha(t + dt) + 1e-8)
        return -2.0 * (log_alpha_tp - log_alpha_t) / dt


# ── Forward process ──────────────────────────────────────────────────────────

class VPForwardSDE:
    """
    Variance-Preserving forward SDE.

    Given x_0 (clean data), samples x_t at ANY time t in [0,1]
    using the closed-form reparameterisation (equation 3 above).

    This avoids simulating all intermediate steps — critical for
    making training efficient.
    """

    def __init__(self, schedule: str = "cosine"):
        if schedule == "cosine":
            self.sched = CosineSchedule()
        elif schedule == "linear":
            self.sched = LinearSchedule()
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Direct sampling from p_t(x_t | x_0) via equation (3):
            x_t = α(t)·x_0 + σ(t)·ε,   ε ~ N(0, I)

        Args:
            x0:    clean data, shape [B, ...]
            t:     diffusion times, shape [B]  (values in [0,1])
            noise: optional pre-sampled ε (for reproducibility)

        Returns:
            (x_t, noise_used)
        """
        if noise is None:
            noise = torch.randn_like(x0)

        # Reshape t for broadcasting against arbitrary spatial dims
        shape = (t.shape[0],) + (1,) * (x0.ndim - 1)
        alpha_t = self.sched.alpha(t).view(shape)
        sigma_t = self.sched.sigma(t).view(shape)

        x_t = alpha_t * x0 + sigma_t * noise
        return x_t, noise

    def euler_maruyama(
        self,
        x0: torch.Tensor,
        num_steps: int = 200
    ) -> list[torch.Tensor]:
        """
        Numerically simulate the forward SDE using Euler-Maruyama:
            x_{t+dt} = x_t - ½ β(t) x_t dt  +  √(β(t) dt) z,   z ~ N(0,I)

        This is the SLOW way — O(T) steps. We include it to verify that
        the numerical simulation converges to the closed-form q_sample above.

        Returns list of x at each timestep for animation.
        """
        device = x0.device
        dt = 1.0 / num_steps
        ts = torch.linspace(0, 1, num_steps + 1, device=device)
        trajectory = [x0.clone()]

        x = x0.clone()
        for i in range(num_steps):
            t = ts[i].expand(x.shape[0])
            beta_t = self.sched.beta(t).view(-1, *([1] * (x.ndim - 1)))
            drift  = -0.5 * beta_t * x * dt
            diffusion = torch.sqrt(beta_t * dt) * torch.randn_like(x)
            x = x + drift + diffusion
            trajectory.append(x.clone())

        return trajectory


# ── Toy datasets ─────────────────────────────────────────────────────────────

def make_toy_dataset(name: str = "moons", n: int = 2000, seed: int = 42):
    """
    2D toy datasets for Phase 1 and 2 experiments.
    These are simple enough to visualise but non-trivial distributions.
    """
    rng = np.random.default_rng(seed)
    if name == "moons":
        X, _ = make_moons(n_samples=n, noise=0.06, random_state=seed)
    elif name == "swissroll":
        X, _ = make_swiss_roll(n_samples=n, noise=0.5, random_state=seed)
        X = X[:, [0, 2]] / 8.0   # Take 2 of 3 dims, normalise
    elif name == "gaussian_mixture":
        centres = np.array([[1.5, 0], [-1.5, 0], [0, 1.5], [0, -1.5]])
        idx = rng.integers(0, 4, n)
        X = centres[idx] + rng.normal(0, 0.25, (n, 2))
    else:
        raise ValueError(f"Unknown dataset: {name}")

    # Normalise to roughly [-1, 1]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    return torch.tensor(X, dtype=torch.float32)


# ── Visualisation ────────────────────────────────────────────────────────────

def visualise_forward_process(
    dataset_name: str = "moons",
    schedule: str = "cosine",
    n_points: int = 1500,
    n_frames: int = 60,
    save_path: str = "docs/figures/forward_diffusion.gif",
):
    """
    Animate how the data distribution p_t(x) evolves from structured (t=0)
    to pure Gaussian noise (t=1) as the forward SDE runs.

    Each frame uses the CLOSED FORM q_sample — fast and exact.
    """
    sde = VPForwardSDE(schedule=schedule)
    x0  = make_toy_dataset(dataset_name, n=n_points)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor("#0f0f12")
    for ax in axes:
        ax.set_facecolor("#0f0f12")
        ax.tick_params(colors="#555")
        for spine in ax.spines.values():
            spine.set_color("#333")

    times = np.linspace(0, 1, n_frames)

    def update(frame_idx):
        for ax in axes:
            ax.cla()
            ax.set_facecolor("#0f0f12")
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.set_xticks([])
            ax.set_yticks([])

        t_val = times[frame_idx]
        t_tensor = torch.full((x0.shape[0],), t_val)
        xt, _ = sde.q_sample(x0, t_tensor)
        xt_np  = xt.numpy()
        x0_np  = x0.numpy()

        # Left: current noisy distribution
        axes[0].scatter(xt_np[:, 0], xt_np[:, 1], s=6, alpha=0.5,
                        c=np.linspace(0, 1, n_points),
                        cmap="plasma", linewidths=0)
        axes[0].set_title(f"p_t(x)  at  t = {t_val:.2f}",
                          color="white", fontsize=12, pad=8)

        # Right: overlay original data (faded) + current
        axes[1].scatter(x0_np[:, 0], x0_np[:, 1], s=4, alpha=0.12,
                        c="white", linewidths=0)
        axes[1].scatter(xt_np[:, 0], xt_np[:, 1], s=6, alpha=0.5,
                        c=np.linspace(0, 1, n_points),
                        cmap="cool", linewidths=0)
        axes[1].set_title("Data (faded) vs noisy (coloured)",
                           color="white", fontsize=12, pad=8)

        fig.suptitle(
            f"Forward VP-SDE ({schedule} schedule)   "
            f"α(t)={sde.sched.alpha(torch.tensor(t_val)).item():.3f}   "
            f"σ(t)={sde.sched.sigma(torch.tensor(t_val)).item():.3f}",
            color="white", fontsize=10, y=0.02
        )
        return []

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=60, blit=False
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ani.save(save_path, writer="pillow", fps=20, dpi=100)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return save_path


def verify_closed_form_vs_simulation(n_points: int = 800):
    """
    VERIFICATION EXPERIMENT:
    Compare:
      (a) x_T sampled via closed form q_sample at t=1
      (b) x_T obtained by running full Euler-Maruyama simulation

    Both should look like N(0, I). This confirms equation (2) is correct
    and our Euler-Maruyama implementation is converging properly.
    """
    print("\nVerification: Closed form vs Euler-Maruyama at t=1")
    print("─" * 50)
    sde = VPForwardSDE(schedule="cosine")
    x0  = make_toy_dataset("moons", n=n_points)

    # (a) Closed form — instant
    t_final = torch.ones(n_points)
    xt_closed, _ = sde.q_sample(x0, t_final)

    # (b) Euler-Maruyama — requires T steps
    traj = sde.euler_maruyama(x0, num_steps=500)
    xt_em = traj[-1]

    # Measure mean and std of both — should be ≈ N(0, I)
    print(f"  Closed form : mean={xt_closed.mean():.4f}  std={xt_closed.std():.4f}")
    print(f"  Euler-Maruya: mean={xt_em.mean():.4f}  std={xt_em.std():.4f}")
    print(f"  Target      : mean=0.0000  std≈1.0000")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title in zip(
        axes,
        [xt_closed.numpy(), xt_em.numpy()],
        ["Closed form q_sample", "Euler-Maruyama (500 steps)"]
    ):
        ax.scatter(data[:, 0], data[:, 1], s=8, alpha=0.5)
        ax.set_title(title)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")

    plt.suptitle("Verification: both should look like N(0, I)")
    plt.tight_layout()
    save_path = "docs/figures/verification_closed_vs_em.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_noise_schedules():
    """
    Plot α(t) and σ²(t) for both the linear and cosine schedules.
    This visualises the mathematical difference between them.
    """
    t = torch.linspace(0, 1, 300)
    linear = LinearSchedule()
    cosine = CosineSchedule()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # Plot β(t)
    axes[0].plot(t, linear.beta(t), label="Linear β(t)", color="#e74c3c")
    axes[0].plot(t, cosine.beta(t), label="Cosine β(t)", color="#3498db", linestyle="--")
    axes[0].set_xlabel("t")
    axes[0].set_title("β(t) — noise rate")
    axes[0].legend()

    # Plot α(t)
    axes[1].plot(t, linear.alpha(t), label="Linear α(t)", color="#e74c3c")
    axes[1].plot(t, cosine.alpha(t), label="Cosine α(t)", color="#3498db", linestyle="--")
    axes[1].set_xlabel("t")
    axes[1].set_title("α(t) — signal coefficient")
    axes[1].legend()

    # Plot σ²(t)
    axes[2].plot(t, linear.sigma(t)**2, label="Linear σ²(t)", color="#e74c3c")
    axes[2].plot(t, cosine.sigma(t)**2, label="Cosine σ²(t)", color="#3498db", linestyle="--")
    axes[2].set_xlabel("t")
    axes[2].set_title("σ²(t) — noise variance")
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xlim(0, 1)

    plt.tight_layout()
    save_path = "docs/figures/noise_schedules.png"
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Saved: {save_path}")


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Phase 1: Forward Diffusion Process")
    print("=" * 55)

    print("\n[1/3] Plotting noise schedules...")
    plot_noise_schedules()

    print("\n[2/3] Running closed-form vs Euler-Maruyama verification...")
    verify_closed_form_vs_simulation()

    print("\n[3/3] Generating forward diffusion animation...")
    for dataset in ["moons", "gaussian_mixture"]:
        for schedule in ["cosine", "linear"]:
            path = f"docs/figures/forward_{dataset}_{schedule}.gif"
            visualise_forward_process(
                dataset_name=dataset,
                schedule=schedule,
                save_path=path,
            )

    print("\nPhase 1 complete.")
    print("Check docs/figures/ for all outputs.")
    print("Next step: Phase 2 — derive and implement the reverse SDE.")
