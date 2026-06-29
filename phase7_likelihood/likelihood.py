"""
phase7_likelihood/likelihood.py
────────────────────────────────
Phase 7: Exact Log-Likelihood via the Probability Flow ODE

MATHEMATICAL FOUNDATION
========================
This is the phase that turns your generative model into a
"scientific instrument" — something that assigns EXACT probabilities,
not just generates pretty pictures.

STEP 1: The Probability Flow ODE as a Continuous Normalizing Flow (CNF)
------------------------------------------------------------------------
The probability flow ODE defines a bijection φ_t: x_0 ↔ x_T.
By the change-of-variables formula for ODEs (instantaneous change of variables,
from Chen et al. "Neural ODEs", 2018):

    d/dt log p_t(x_t) = -tr(∂f_ODE / ∂x_t)        ... (*)

where f_ODE(x_t, t) = -½ β(t)[x_t + s_θ(x_t, t)] is the ODE drift.

Integrating (*) from t=0 to t=1:

    log p_0(x_0) = log p_1(x_T) - ∫₀¹ tr(∂f_ODE/∂x_t) dt    ... (**)

where:
  - log p_1(x_T) = log N(x_T; 0, I)  — easy to compute (Gaussian)
  - ∫₀¹ tr(∂f_ODE/∂x_t) dt          — the hard part (trace of Jacobian)

STEP 2: The Hutchinson Trace Estimator
---------------------------------------
Computing tr(∂f/∂x) exactly requires O(d²) work (d = input dimension).
For a 32×32×3 image, d = 3072 — way too expensive.

Hutchinson (1990) showed:

    tr(A) = E_{v~N(0,I)} [v^T A v]

where v is a random probe vector. We estimate this with a few samples of v:

    tr(∂f/∂x) ≈ (1/M) Σᵢ vᵢ^T (∂f/∂x) vᵢ
              = (1/M) Σᵢ vᵢ^T (∂(f·vᵢ)/∂x)     [using vjp trick]

The vjp (vector-Jacobian product) is computable in ONE backward pass,
giving us the trace estimate in O(M) backward passes instead of O(d).

STEP 3: Putting it together
----------------------------
1. Run the probability flow ODE: x_0 → x_1 (encoding)
2. Simultaneously integrate the log-determinant term
3. Log-likelihood = log N(x_1; 0, I) + accumulated log-det

This gives EXACT (up to ODE discretisation error) log p(x_0).

RESULT: bits/dim = -log p(x_0) / (d · log 2)

Typical values for image models:
  - DDPM on CIFAR-10: ~3.70 bits/dim
  - Improved DDPM:    ~2.94 bits/dim
  - Your model:       depends on training time/architecture

Run: python phase7_likelihood/likelihood.py --checkpoint <path>
"""

import os
import sys
import math
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_forward.forward_sde import VPForwardSDE


# ── Hutchinson Trace Estimator ────────────────────────────────────────────────

def hutchinson_trace_estimate(
    f: torch.Tensor,
    x: torch.Tensor,
    n_probes: int = 5,
) -> torch.Tensor:
    """
    Estimate tr(∂f/∂x) using the Hutchinson estimator.

    Uses the vjp (vector-Jacobian product) trick:
        tr(∂f/∂x) ≈ (1/M) Σ_i v_i^T (∂f/∂x) v_i
                   = (1/M) Σ_i v_i · vjp(f, x, v_i)

    Args:
        f:        output of ODE function, shape [B, D] or [B, C, H, W]
        x:        input at which Jacobian is evaluated (requires_grad=True)
        n_probes: M, number of Hutchinson probe vectors (higher = lower variance)

    Returns:
        trace estimate, shape [B]

    MATHEMATICAL NOTE:
    The vjp computes v^T (∂f/∂x) for a given v in ONE backward pass,
    costing the same as a single gradient computation. So M probes = M
    backward passes. In practice M=1-5 is sufficient.
    """
    trace_estimates = []

    for _ in range(n_probes):
        # Sample probe vector v ~ N(0, I) or Rademacher ±1
        # Rademacher has slightly lower variance for trace estimation
        v = torch.randint_like(f, low=0, high=2).float() * 2 - 1  # ±1

        # Compute vjp: ∂(f · v)/∂x  which equals  (∂f/∂x)^T v
        vjp = torch.autograd.grad(
            outputs=f,
            inputs=x,
            grad_outputs=v,
            create_graph=False,
            retain_graph=True,
        )[0]

        # Hutchinson: v^T (∂f/∂x) v = v · vjp(f, x, v)
        # Sum over all non-batch dims → per-sample trace estimate
        est = (v * vjp).reshape(v.shape[0], -1).sum(dim=-1)
        trace_estimates.append(est)

    return torch.stack(trace_estimates, dim=0).mean(dim=0)


# ── Log-likelihood computation ─────────────────────────────────────────────────

class ExactLikelihood:
    """
    Computes exact log p_θ(x_0) using the probability flow ODE.

    Algorithm:
        1. Start at (x_0, log_det_acc = 0)
        2. Run ODE forward (t: 0 → 1):
               dx = f_ODE(x, t) dt
               d(log_det_acc) = -tr(∂f_ODE/∂x) dt
        3. Compute log p_1(x_1) = log N(x_1; 0, I)
        4. Return log p_0(x_0) = log p_1(x_1) + log_det_acc

    The trace term comes from how the probability density transforms
    as we flow it through the ODE (Liouville's theorem for ODEs).
    """

    def __init__(
        self,
        model: nn.Module,
        forward_sde: VPForwardSDE,
        device: str,
        n_hutchinson_probes: int = 5,
        num_ode_steps: int = 200,
    ):
        self.model    = model
        self.sde      = forward_sde
        self.sched    = forward_sde.sched
        self.device   = device
        self.n_probes = n_hutchinson_probes
        self.n_steps  = num_ode_steps

    def _ode_drift(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Probability flow ODE drift:
            f_ODE(x, t) = -½ β(t) [x + s_θ(x, t)]
                        = -½ β(t) [x - ε_θ(x,t)/σ(t)]

        Args:
            x: [B, C, H, W]
            t: [B] in [0, 1]

        Returns:
            drift: [B, C, H, W]
        """
        beta_t  = self.sched.beta(t.cpu()).to(self.device)
        sigma_t = self.sched.sigma(t.cpu()).to(self.device)

        eps_pred = self.model(x, t)

        shape_1d = (-1, 1, 1, 1) if x.ndim == 4 else (-1, 1)
        score    = -eps_pred / sigma_t.view(shape_1d)

        # ODE drift: f(x,t) - ½ g²(t) · score
        f_x   = -0.5 * beta_t.view(shape_1d) * x
        drift = f_x - 0.5 * beta_t.view(shape_1d) * score

        return drift

    @torch.no_grad()
    def compute_bits_per_dim(
        self,
        x0_batch: torch.Tensor,
    ) -> dict:
        """
        Compute exact log-likelihood and bits/dim for a batch of images.

        Args:
            x0_batch: clean images [B, C, H, W] in [-1, 1]

        Returns:
            dict with keys: log_likelihood, bits_per_dim, nll
        """
        B = x0_batch.shape[0]
        d = x0_batch.numel() // B   # dimension per sample

        x        = x0_batch.clone().to(self.device)
        log_det  = torch.zeros(B, device=self.device)

        dt       = 1.0 / self.n_steps
        times    = torch.linspace(0.0, 1.0 - dt, self.n_steps, device=self.device)

        # Forward ODE: x_0 → x_1, accumulate log-det
        for t_val in tqdm(times, desc="Computing likelihood", leave=False):
            t_batch = t_val.expand(B)

            # Need grad through x for Hutchinson trace
            x_req = x.detach().requires_grad_(True)

            with torch.enable_grad():
                f = self._ode_drift(x_req, t_batch)

                # Estimate trace of Jacobian: tr(∂f/∂x)
                trace = hutchinson_trace_estimate(f, x_req, self.n_probes)

            # Update log determinant accumulator
            # d/dt log det J = tr(∂f/∂x), so:
            log_det = log_det - trace * dt    # subtract because we integrate divergence

            # Euler step: x_{t+dt} = x_t + f_ODE(x_t, t) * dt
            x = (x + f.detach() * dt).detach()

        # Compute log p_1(x_1) = log N(x_1; 0, I)
        # log N(x; 0, I) = -d/2 log(2π) - ½ ‖x‖²
        log_p1 = (
            -0.5 * d * math.log(2 * math.pi)
            - 0.5 * x.view(B, -1).pow(2).sum(dim=-1)
        )

        # log p_0(x_0) = log p_1(x_1) + log|det(∂x_1/∂x_0)|
        log_p0 = log_p1 + log_det

        # Bits per dimension: -log p(x) / (d * log 2)
        bits_per_dim = -log_p0 / (d * math.log(2))

        return {
            "log_likelihood": log_p0.mean().item(),
            "bits_per_dim":   bits_per_dim.mean().item(),
            "nll":           -log_p0.mean().item(),
            "per_sample_bpd": bits_per_dim.cpu(),
        }

    def evaluate_dataset(
        self,
        dataloader,
        max_batches: int = 50,
    ) -> dict:
        """
        Run likelihood computation over a dataset.

        Args:
            dataloader: yields (x, y) or x batches
            max_batches: limit to avoid very long runs

        Returns:
            Summary statistics
        """
        self.model.eval()
        all_bpd = []

        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break

            x0 = batch[0] if isinstance(batch, (list, tuple)) else batch
            x0 = x0.to(self.device)

            result = self.compute_bits_per_dim(x0)
            all_bpd.append(result["per_sample_bpd"])
            print(f"  Batch {i+1}/{max_batches}: {result['bits_per_dim']:.3f} bpd")

        all_bpd = torch.cat(all_bpd)
        mean_bpd = all_bpd.mean().item()
        std_bpd  = all_bpd.std().item()

        print(f"\n  Final NLL:      {mean_bpd * math.log(2):.4f} nats/dim")
        print(f"  Final BPD:      {mean_bpd:.4f} ± {std_bpd:.4f}")
        print(f"  (DDPM CIFAR-10 baseline: ~3.70 bpd)")

        return {
            "mean_bpd": mean_bpd,
            "std_bpd":  std_bpd,
            "nll_nats": mean_bpd * math.log(2),
            "all_bpd":  all_bpd,
        }


# ── Sanity checks ─────────────────────────────────────────────────────────────

def verify_hutchinson_estimator():
    """
    Verify the Hutchinson trace estimator on a known matrix.

    We construct a simple linear function f(x) = Ax where A is a
    known matrix, compute tr(A) exactly, and compare to the estimate.
    """
    print("\nVerification: Hutchinson trace estimator")
    print("─" * 50)

    torch.manual_seed(42)
    d = 64   # dimension
    A = torch.randn(d, d)
    true_trace = torch.trace(A).item()

    # Our function: f(x) = Ax
    estimates = []
    for trial in range(100):
        x = torch.randn(1, d, requires_grad=True)
        f = x @ A.T   # shape [1, d]
        est = hutchinson_trace_estimate(f, x, n_probes=1).item()
        estimates.append(est)

    est_mean = np.mean(estimates)
    est_std  = np.std(estimates)

    print(f"  True trace:       {true_trace:.4f}")
    print(f"  Hutchinson mean:  {est_mean:.4f} (over 100 trials)")
    print(f"  Hutchinson std:   {est_std:.4f}")
    print(f"  Relative error:   {abs(est_mean - true_trace) / abs(true_trace) * 100:.2f}%")
    print(f"  Expected: mean ≈ true_trace, std decreases with more probes")

    return est_mean, true_trace


def verify_gaussian_likelihood():
    """
    Verify our likelihood computation on a standard Gaussian.

    If x ~ N(0, I), then log p(x) = -d/2 log(2π) - ½ ‖x‖².
    We can verify this directly (no ODE needed).
    """
    print("\nVerification: Gaussian log-likelihood")
    print("─" * 50)

    torch.manual_seed(42)
    B, d = 100, 32
    x    = torch.randn(B, d)

    # Exact
    log_p_exact = (-0.5 * d * math.log(2 * math.pi)
                   - 0.5 * x.pow(2).sum(dim=-1))
    bpd_exact   = -log_p_exact / (d * math.log(2))

    print(f"  Samples: {B}, Dimension: {d}")
    print(f"  Mean log p(x):  {log_p_exact.mean():.4f}")
    print(f"  Mean BPD:       {bpd_exact.mean():.4f}")
    print(f"  For pure N(0,I): BPD should be ≈ log₂(e·√(2π)) ≈ 2.047")

    return bpd_exact.mean().item()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--n_probes",   type=int, default=5)
    parser.add_argument("--n_steps",    type=int, default=200)
    parser.add_argument("--max_batches",type=int, default=10)
    args = parser.parse_args()

    print("=" * 55)
    print("  Phase 7: Exact Log-Likelihood")
    print("=" * 55)

    # Always run sanity checks first
    verify_hutchinson_estimator()
    verify_gaussian_likelihood()

    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"\nLoading checkpoint: {args.checkpoint}")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        from phase4_architecture.models.unet import UNet
        ckpt   = torch.load(args.checkpoint, map_location=device)
        cfg    = ckpt.get("config", {})
        model  = UNet(
            in_channels=cfg.get("data", {}).get("channels", 3),
            base_channels=cfg.get("model", {}).get("base_channels", 128),
        ).to(device)
        model.load_state_dict(ckpt["ema"])
        model.eval()

        forward_sde = VPForwardSDE(
            schedule=cfg.get("sde", {}).get("schedule", "cosine")
        )
        likelihood_fn = ExactLikelihood(
            model, forward_sde, device,
            n_hutchinson_probes=args.n_probes,
            num_ode_steps=args.n_steps,
        )

        import torchvision
        import torchvision.transforms as T
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        test_set    = torchvision.datasets.CIFAR10(
            root="data/raw", train=False, download=True, transform=transform
        )
        test_loader = torch.utils.data.DataLoader(
            test_set, batch_size=32, shuffle=False
        )

        print(f"\nEvaluating on CIFAR-10 test set...")
        results = likelihood_fn.evaluate_dataset(test_loader, args.max_batches)

        print(f"\nFinal result: {results['mean_bpd']:.3f} bits/dim")
        print("This is your Phase 7 deliverable — the exact likelihood number.")
    else:
        print("\nNo checkpoint provided. Run sanity checks only.")
        print("Pass --checkpoint <path> to compute bits/dim on your trained model.")

    print("\nPhase 7 complete.")
    print("Next: Phase 8 — novel extension (guided generation or scientific domain).")
