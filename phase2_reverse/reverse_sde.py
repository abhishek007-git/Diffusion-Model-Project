"""
phase2_reverse/reverse_sde.py
──────────────────────────────
Phase 2: Reverse-Time SDE — from noise back to data

MATHEMATICAL FOUNDATION
========================
Anderson (1982) proved that given a forward SDE:

    dx = f(x,t) dt  +  g(t) dW_t                              ... (forward)

the time-reversal is ALSO an SDE:

    dx = [ f(x,t) - g²(t) · ∇_x log p_t(x) ] dt  +  g(t) dW̄_t   ... (reverse)

where dW̄_t is a Wiener process running BACKWARD in time.

The ONLY new ingredient is ∇_x log p_t(x) — the SCORE FUNCTION.
This is the gradient of the log-density with respect to x.

For the VP-SDE, f(x,t) = -½ β(t) x and g(t) = √β(t), so:

    dx = [ -½ β(t) x  -  β(t) · ∇_x log p_t(x) ] dt  +  √β(t) dW̄_t

ANALYTICAL SCORE FOR TOY DATASETS
===================================
For a 2D Gaussian mixture p_data(x) = Σ_k w_k N(x; μ_k, Σ_k),
the marginal p_t(x_t) is ALSO a Gaussian mixture:

    p_t(x_t) = Σ_k w_k N(x_t ; α(t)·μ_k, α²(t)·Σ_k + σ²(t)·I)

and its score function has a closed form:

    ∇_{x_t} log p_t(x_t) = Σ_k r_k(x_t,t) · Σ_t(k)^{-1} · (x_t - α(t)·μ_k)
                           -----------------------------------------------
                                    (summed with responsibility weights r_k)

This lets us verify the COMPLETE reverse diffusion pipeline
(forward SDE → reversed with exact score → data recovery)
WITHOUT ANY NEURAL NETWORK.

Run: python phase2_reverse/reverse_sde.py
Outputs: docs/figures/reverse_diffusion.gif
         docs/figures/forward_vs_reverse.gif
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import sys

# Allow imports from sibling packages
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_forward.forward_sde import VPForwardSDE, CosineSchedule, make_toy_dataset


# ── Analytical score for Gaussian mixture ────────────────────────────────────

class GaussianMixtureScore:
    """
    Closed-form score function for a Gaussian mixture data distribution
    convolved with the forward diffusion noise at time t.

    Math:
        p_t(x) = ∫ p_t(x|x_0) p_data(x_0) dx_0
               = Σ_k w_k N(x ; α(t)μ_k, α²(t)Σ_k + σ²(t)I)   [for GM p_data]

        ∇_x log p_t(x) = Σ_k r_k(x,t) · (μ_t_k - x) / var_t_k

    where r_k(x,t) are "responsibilities" (posterior weights of each component).
    """

    def __init__(self, means: torch.Tensor, covs: torch.Tensor, weights: torch.Tensor,
                 schedule: str = "cosine"):
        """
        Args:
            means:   [K, D] component means
            covs:    [K, D, D] component covariance matrices
            weights: [K] mixture weights (must sum to 1)
            schedule: noise schedule name
        """
        self.means   = means      # [K, D]
        self.covs    = covs       # [K, D, D]
        self.weights = weights    # [K]
        self.K = means.shape[0]
        self.D = means.shape[1]

        if schedule == "cosine":
            self.sched = CosineSchedule()
        else:
            from phase1_forward.forward_sde import LinearSchedule
            self.sched = LinearSchedule()

    def score(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """
        Compute ∇_x log p_t(x) exactly for a Gaussian mixture.

        Args:
            x: [N, D] points at which to evaluate the score
            t: scalar diffusion time in [0, 1]

        Returns:
            score: [N, D]
        """
        t_tensor = torch.tensor(t)
        alpha_t  = self.sched.alpha(t_tensor).item()   # signal coefficient
        sigma_t  = self.sched.sigma(t_tensor).item()   # noise std

        N = x.shape[0]

        # For each component k, the marginal component is:
        # N(x; alpha_t * mu_k, alpha_t^2 * Sigma_k + sigma_t^2 * I)
        log_probs  = torch.zeros(N, self.K)
        directions = torch.zeros(N, self.K, self.D)

        for k in range(self.K):
            mu_k  = alpha_t * self.means[k]            # [D]
            cov_k = alpha_t**2 * self.covs[k] + sigma_t**2 * torch.eye(self.D)

            diff  = x - mu_k.unsqueeze(0)              # [N, D]
            prec  = torch.linalg.inv(cov_k)            # [D, D]
            log_det = torch.linalg.slogdet(cov_k)[1]

            # Mahalanobis: -½ diff^T Σ^{-1} diff  - ½ log|Σ| - D/2 log(2π)
            maha = -0.5 * (diff @ prec * diff).sum(-1)
            log_probs[:, k] = maha - 0.5 * log_det + torch.log(self.weights[k] + 1e-12)

            # Score direction for this component: -Σ^{-1}(x - μ_k)
            directions[:, k] = -(diff @ prec)          # [N, D]

        # Normalise to get responsibilities r_k(x,t)
        log_probs = log_probs - log_probs.logsumexp(dim=-1, keepdim=True)
        resp = log_probs.exp()                          # [N, K]

        # Weighted sum of per-component score directions
        score = (resp.unsqueeze(-1) * directions).sum(1)   # [N, D]
        return score

    @classmethod
    def fit_to_dataset(cls, x0: torch.Tensor, schedule: str = "cosine", n_components: int = 8):
        """
        Fit a simple Gaussian mixture to a toy dataset.
        Uses k-means initialisation + empirical covariances.
        """
        from sklearn.mixture import GaussianMixture
        gm = GaussianMixture(n_components=n_components, covariance_type="full",
                             random_state=42, max_iter=200)
        gm.fit(x0.numpy())

        means   = torch.tensor(gm.means_,        dtype=torch.float32)
        covs    = torch.tensor(gm.covariances_,  dtype=torch.float32)
        weights = torch.tensor(gm.weights_,      dtype=torch.float32)
        return cls(means, covs, weights, schedule=schedule)


# ── Reverse SDE sampler ──────────────────────────────────────────────────────

class ReverseSDE:
    """
    Reverse-time VP-SDE sampler using Euler-Maruyama.

    The reverse SDE is:
        dx = [ -½β(t)x - β(t)·s(x,t) ] dt  +  √β(t) dW̄_t

    where s(x,t) is the score function (either analytical or neural net).
    We run this BACKWARD: from t=T (noise) to t=0 (data).

    Note: in practice we discretise T=1,...,0 with step -dt.
    """

    def __init__(self, score_fn, schedule: str = "cosine"):
        """
        Args:
            score_fn: callable(x, t) → score estimate [N, D]
            schedule: noise schedule
        """
        self.score_fn = score_fn
        if schedule == "cosine":
            self.sched = CosineSchedule()
        else:
            from phase1_forward.forward_sde import LinearSchedule
            self.sched = LinearSchedule()

    @torch.no_grad()
    def sample(
        self,
        shape: tuple,
        num_steps: int = 500,
        device: str = "cpu",
        return_trajectory: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:
        """
        Generate samples by running the reverse SDE.

        Args:
            shape:  Shape of samples, e.g. (256, 2) for 256 2D points
            num_steps: Number of Euler-Maruyama steps
            device: torch device
            return_trajectory: if True, return all intermediate states

        Returns:
            Final samples [N, D], or list of states if return_trajectory=True
        """
        dt = 1.0 / num_steps
        # Start from pure Gaussian noise at t=T=1
        x = torch.randn(shape, device=device)
        trajectory = [x.clone()]

        # Run backward: t from 1 down to dt
        times = torch.linspace(1.0, dt, num_steps)

        for t_val in times:
            t_scalar = t_val.item()
            t_tensor = torch.tensor(t_scalar)

            beta_t = self.sched.beta(t_tensor).item()

            # Score estimate
            score = self.score_fn(x, t_scalar)          # [N, D]

            # Reverse SDE drift: f(x,t) - g²(t)·score
            f_t   = -0.5 * beta_t * x
            drift = (f_t - beta_t * score) * dt

            # Diffusion term (noise)
            diffusion = (beta_t * dt)**0.5 * torch.randn_like(x)

            x = x + drift + diffusion

            if return_trajectory:
                trajectory.append(x.clone())

        if return_trajectory:
            return trajectory
        return x


# ── Visualisation ────────────────────────────────────────────────────────────

def animate_reverse_diffusion(
    score_model: GaussianMixtureScore,
    x0_reference: torch.Tensor,
    n_samples: int = 1000,
    num_steps: int = 400,
    n_frames: int = 60,
    save_path: str = "docs/figures/reverse_diffusion.gif",
):
    """
    Animate the reverse diffusion process: noise → data.
    """
    sampler = ReverseSDE(score_fn=lambda x, t: score_model.score(x, t))

    # Run and capture full trajectory
    traj = sampler.sample(
        shape=(n_samples, 2),
        num_steps=num_steps,
        return_trajectory=True
    )

    # Pick equally-spaced frames
    frame_indices = np.linspace(0, len(traj) - 1, n_frames, dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor("#0f0f12")
    for ax in axes:
        ax.set_facecolor("#0f0f12")

    def update(fi):
        for ax in axes:
            ax.cla()
            ax.set_facecolor("#0f0f12")
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.set_xticks([])
            ax.set_yticks([])

        idx       = frame_indices[fi]
        t_current = 1.0 - idx / (len(traj) - 1)   # running from 1 → 0
        pts = traj[idx].numpy()

        axes[0].scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.5,
                        c=np.linspace(0, 1, n_samples), cmap="plasma",
                        linewidths=0)
        axes[0].set_title(f"Generated samples at t = {t_current:.2f}",
                          color="white", fontsize=12, pad=8)

        axes[1].scatter(x0_reference.numpy()[:, 0],
                        x0_reference.numpy()[:, 1],
                        s=6, alpha=0.35, c="white", linewidths=0,
                        label="True data")
        axes[1].scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.5,
                        c=np.linspace(0, 1, n_samples), cmap="cool",
                        linewidths=0, label="Generated")
        axes[1].set_title("Generated vs true data",
                          color="white", fontsize=12, pad=8)
        axes[1].legend(fontsize=9, framealpha=0,
                       labelcolor="white", loc="lower right")

        fig.suptitle("Reverse VP-SDE · exact score (no neural network)",
                     color="#aaa", fontsize=10, y=0.02)
        return []

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=80, blit=False
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ani.save(save_path, writer="pillow", fps=15, dpi=100)
    plt.close(fig)
    print(f"Saved: {save_path}")


def forward_vs_reverse_side_by_side(
    score_model: GaussianMixtureScore,
    x0: torch.Tensor,
    forward_sde: VPForwardSDE,
    n_samples: int = 800,
    n_frames: int = 50,
    save_path: str = "docs/figures/forward_vs_reverse.gif",
):
    """
    Two-panel animation:
    LEFT:  Forward process (x_0 → noise)
    RIGHT: Reverse process (noise → x_0)
    """
    sampler   = ReverseSDE(score_fn=lambda x, t: score_model.score(x, t))
    rev_traj  = sampler.sample((n_samples, 2), num_steps=300,
                               return_trajectory=True)
    times_fwd = np.linspace(0, 1, n_frames)

    fig, (ax_f, ax_r) = plt.subplots(1, 2, figsize=(11, 5))
    fig.patch.set_facecolor("#0f0f12")
    ax_f.set_facecolor("#0f0f12")
    ax_r.set_facecolor("#0f0f12")

    rev_frame_idx = np.linspace(0, len(rev_traj) - 1, n_frames, dtype=int)

    def update(fi):
        for ax in [ax_f, ax_r]:
            ax.cla()
            ax.set_facecolor("#0f0f12")
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.set_xticks([])
            ax.set_yticks([])

        # Forward
        t_f = times_fwd[fi]
        t_t = torch.full((x0.shape[0],), t_f)
        xt, _ = forward_sde.q_sample(x0[:n_samples], t_t[:n_samples])
        ax_f.scatter(xt.numpy()[:, 0], xt.numpy()[:, 1],
                     s=6, alpha=0.5, c=np.linspace(0,1,n_samples),
                     cmap="plasma", linewidths=0)
        ax_f.set_title(f"→ Forward  t={t_f:.2f}", color="white", fontsize=12)

        # Reverse
        t_r = 1.0 - rev_frame_idx[fi] / (len(rev_traj) - 1)
        pts = rev_traj[rev_frame_idx[fi]].numpy()
        ax_r.scatter(pts[:, 0], pts[:, 1],
                     s=6, alpha=0.5, c=np.linspace(0,1,n_samples),
                     cmap="cool", linewidths=0)
        ax_r.set_title(f"← Reverse  t={t_r:.2f}", color="white", fontsize=12)

        fig.suptitle("Forward SDE vs Reverse SDE · same data distribution",
                     color="#aaa", fontsize=10, y=0.02)
        return []

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=80, blit=False
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ani.save(save_path, writer="pillow", fps=15, dpi=100)
    plt.close(fig)
    print(f"Saved: {save_path}")


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  Phase 2: Reverse-Time SDE")
    print("=" * 55)

    # Load toy dataset
    print("\n[1/4] Preparing toy dataset (Gaussian mixture)...")
    x0 = make_toy_dataset("gaussian_mixture", n=2000)

    # Fit Gaussian mixture model (gives us the analytical score)
    print("[2/4] Fitting Gaussian mixture model to data...")
    gm_score = GaussianMixtureScore.fit_to_dataset(x0, schedule="cosine")
    print(f"      Fitted {gm_score.K}-component mixture")

    # Quick score sanity check
    x_test = torch.randn(5, 2)
    s = gm_score.score(x_test, t=0.1)
    print(f"      Score at t=0.1, shape: {s.shape}  ✓")

    # Generate samples and verify
    print("[3/4] Running reverse SDE (exact score, no neural network)...")
    forward_sde = VPForwardSDE(schedule="cosine")
    animate_reverse_diffusion(
        score_model=gm_score,
        x0_reference=x0,
        save_path="docs/figures/reverse_diffusion_gm.gif",
    )

    # Side-by-side forward vs reverse
    print("[4/4] Generating forward vs reverse comparison animation...")
    forward_vs_reverse_side_by_side(
        score_model=gm_score,
        x0=x0,
        forward_sde=forward_sde,
        save_path="docs/figures/forward_vs_reverse.gif",
    )

    print("\nPhase 2 complete.")
    print("The reverse diffusion works using the EXACT score — no neural net yet.")
    print("This is your Phase 2 proof of concept.")
    print("\nCheck docs/figures/ for animations.")
    print("Next step: Phase 3 — derive the ELBO → score matching connection.")
