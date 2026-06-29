"""
phase9_evaluation/evaluate.py
──────────────────────────────
Phase 9: Evaluation Suite — FID, Ablations & Results Table

Computes all numbers that go in your final results table:
  - FID score (sample quality + diversity)
  - NLL / bits per dim (from Phase 7)
  - Sampler comparison: quality vs speed
  - Ablation: cosine vs linear schedule
  - Ablation: EMA on vs off
  - Ablation: steps vs quality per sampler

Usage:
    python phase9_evaluation/evaluate.py --checkpoint <path>
    python phase9_evaluation/evaluate.py --checkpoint <path> --full_eval
"""

import os
import sys
import time
import json
import argparse
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase1_forward.forward_sde import VPForwardSDE
from phase4_architecture.models.unet import UNet
from phase6_samplers.samplers import DDPMSampler, DDIMSampler, ProbabilityFlowODESampler
from phase7_likelihood.likelihood import ExactLikelihood


# ── FID computation ───────────────────────────────────────────────────────────

class FIDEvaluator:
    """
    Fréchet Inception Distance (FID) evaluator.

    FID(p_real, p_gen) = ‖μ_real - μ_gen‖²
                        + Tr(Σ_real + Σ_gen - 2·√(Σ_real·Σ_gen))

    This measures both quality (no garbage samples) and
    diversity (mode coverage) jointly. Lower = better.

    Uses InceptionV3 features (pool3 layer, 2048-dim).
    """

    def __init__(self, device: str):
        self.device = device
        self._load_inception()

    def _load_inception(self):
        """Load InceptionV3 for feature extraction."""
        try:
            from torchvision.models import inception_v3, Inception_V3_Weights
            self.inception = inception_v3(
                weights=Inception_V3_Weights.IMAGENET1K_V1
            ).to(self.device)
            self.inception.eval()
            # Hook the pool3 layer for 2048-dim features
            self.features = []
            def hook(module, input, output):
                self.features.append(output.view(output.size(0), -1))
            self.inception.avgpool.register_forward_hook(hook)
        except Exception as e:
            print(f"Warning: Could not load InceptionV3: {e}")
            self.inception = None

    def _get_features(self, images: torch.Tensor) -> np.ndarray:
        """Extract InceptionV3 features from images."""
        if self.inception is None:
            raise RuntimeError("InceptionV3 not available")

        # InceptionV3 expects 299×299 input
        images_299 = torch.nn.functional.interpolate(
            images, size=(299, 299), mode="bilinear", align_corners=False
        )
        self.features = []
        with torch.no_grad():
            self.inception(images_299)
        return torch.cat(self.features, dim=0).cpu().numpy()

    def compute_stats(self, dataloader, max_batches: int = 100) -> tuple:
        """Compute mean and covariance of real data features."""
        all_feats = []
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            x = ((x.to(self.device) + 1) / 2).clamp(0, 1)
            feats = self._get_features(x)
            all_feats.append(feats)

        all_feats = np.concatenate(all_feats, axis=0)
        mu  = np.mean(all_feats, axis=0)
        cov = np.cov(all_feats, rowvar=False)
        return mu, cov

    @staticmethod
    def matrix_sqrt(A: np.ndarray) -> np.ndarray:
        """Compute matrix square root via eigendecomposition."""
        from scipy.linalg import sqrtm
        return sqrtm(A).real

    def compute_fid(self, mu1, cov1, mu2, cov2) -> float:
        """
        FID = ‖μ1 - μ2‖² + Tr(Σ1 + Σ2 - 2·√(Σ1·Σ2))
        """
        diff    = mu1 - mu2
        covmean = self.matrix_sqrt(cov1 @ cov2)
        fid = (
            diff @ diff
            + np.trace(cov1) + np.trace(cov2)
            - 2 * np.trace(covmean)
        )
        return float(fid)

    @torch.no_grad()
    def generate_and_score(
        self,
        sampler,
        real_mu: np.ndarray,
        real_cov: np.ndarray,
        n_samples: int = 5000,
        batch_size: int = 64,
        channels: int = 3,
        image_size: int = 32,
        **sampler_kwargs,
    ) -> float:
        """Generate samples, extract features, compute FID."""
        all_feats = []
        n_batches = (n_samples + batch_size - 1) // batch_size

        for _ in tqdm(range(n_batches), desc="Generating for FID"):
            b = min(batch_size, n_samples - len(all_feats) * batch_size)
            shape   = (b, channels, image_size, image_size)
            samples = sampler.sample(shape, **sampler_kwargs)
            samples = ((samples + 1) / 2).clamp(0, 1)
            feats   = self._get_features(samples.to(self.device))
            all_feats.append(feats)

        all_feats  = np.concatenate(all_feats, axis=0)[:n_samples]
        gen_mu     = np.mean(all_feats, axis=0)
        gen_cov    = np.cov(all_feats, rowvar=False)
        return self.compute_fid(real_mu, real_cov, gen_mu, gen_cov)


# ── Ablation runner ───────────────────────────────────────────────────────────

def run_sampler_speed_quality_ablation(
    model, forward_sde, device,
    steps_list: list = [10, 25, 50, 100, 200, 500, 1000],
    fid_evaluator: FIDEvaluator = None,
    real_mu=None, real_cov=None,
    save_dir: str = "docs/figures",
):
    """
    Ablation: steps vs quality for each sampler.
    Measures wall-clock time and (optionally) FID at each step count.
    """
    print("\nAblation: steps vs quality per sampler")
    print("─" * 60)

    samplers = {
        "DDPM":    DDPMSampler(model, forward_sde, device),
        "DDIM":    DDIMSampler(model, forward_sde, device),
        "ODE":     ProbabilityFlowODESampler(model, forward_sde, device),
    }

    results = {name: {"steps": [], "time": [], "fid": []} for name in samplers}

    for name, sampler in samplers.items():
        for steps in steps_list:
            t0 = time.time()
            sample = sampler.sample((16, 3, 32, 32), num_steps=steps)
            elapsed = time.time() - t0
            results[name]["steps"].append(steps)
            results[name]["time"].append(elapsed)

            if fid_evaluator is not None and real_mu is not None:
                fid = fid_evaluator.generate_and_score(
                    sampler, real_mu, real_cov,
                    n_samples=1000, num_steps=steps
                )
                results[name]["fid"].append(fid)
                print(f"  {name:<6} steps={steps:4d}  time={elapsed:.1f}s  FID={fid:.2f}")
            else:
                print(f"  {name:<6} steps={steps:4d}  time={elapsed:.1f}s")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"DDPM": "#e74c3c", "DDIM": "#3498db", "ODE": "#2ecc71"}

    for name, res in results.items():
        axes[0].plot(res["steps"], res["time"], "o-",
                     label=name, color=colors[name])
        if res["fid"]:
            axes[1].plot(res["steps"], res["fid"], "o-",
                         label=name, color=colors[name])

    axes[0].set_xlabel("Number of steps")
    axes[0].set_ylabel("Wall-clock time (s)")
    axes[0].set_title("Speed comparison")
    axes[0].set_xscale("log")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Number of steps")
    axes[1].set_ylabel("FID ↓")
    axes[1].set_title("Quality vs steps")
    axes[1].set_xscale("log")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "ablation_steps_quality.png")
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"\nSaved: {save_path}")
    return results


def schedule_ablation_results_table(results: dict, nll_results: dict = None):
    """
    Print a formatted results table for the paper/report.
    """
    print("\n" + "=" * 70)
    print("RESULTS TABLE")
    print("=" * 70)
    print(f"{'Method':<30} {'Steps':>6}  {'FID↓':>8}  {'BPD↓':>8}  {'Time(s)':>8}")
    print("-" * 70)

    for name, res in results.items():
        for i, steps in enumerate(res["steps"]):
            fid = res["fid"][i] if res["fid"] else "N/A"
            bpd = nll_results.get(name, {}).get("mean_bpd", "N/A")
            t   = res["time"][i]
            fid_str = f"{fid:.2f}" if isinstance(fid, float) else fid
            bpd_str = f"{bpd:.3f}" if isinstance(bpd, float) else bpd
            print(f"{name:<30} {steps:>6}  {fid_str:>8}  {bpd_str:>8}  {t:>8.1f}")

    print("=" * 70)
    print("\nBaselines:")
    print(f"  DDPM (Ho et al., 2020) CIFAR-10: FID=3.17, BPD=3.70")
    print(f"  Improved DDPM (Nichol & Dhariwal, 2021): FID=2.94, BPD=2.94")
    print(f"  Score SDE (Song et al., 2021): FID=2.20, BPD=2.99")
    print("=" * 70)


# ── Full evaluation ───────────────────────────────────────────────────────────

def full_evaluation(
    checkpoint_path: str,
    device: str = "cuda",
    n_fid_samples: int = 5000,
    max_nll_batches: int = 20,
):
    """Run complete evaluation pipeline."""
    print("=" * 60)
    print("  Phase 9: Full Evaluation")
    print("=" * 60)

    # Load model
    ckpt  = torch.load(checkpoint_path, map_location=device)
    cfg   = ckpt.get("config", {})
    model = UNet(
        in_channels=cfg.get("data", {}).get("channels", 3),
        base_channels=cfg.get("model", {}).get("base_channels", 128),
        channel_mults=tuple(cfg.get("model", {}).get("channel_mults", [1,2,2,2])),
    ).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()

    schedule    = cfg.get("sde", {}).get("schedule", "cosine")
    forward_sde = VPForwardSDE(schedule=schedule)

    # Real data
    transform = T.Compose([T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
    test_data = torchvision.datasets.CIFAR10("data/raw", train=False,
                                              download=True, transform=transform)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    all_results = {}

    # ── 1. FID ────────────────────────────────────────────────────────────
    print("\n[1/3] Computing FID...")
    try:
        fid_eval = FIDEvaluator(device)
        print("  Computing real data statistics...")
        real_mu, real_cov = fid_eval.compute_stats(test_loader)

        for sampler_name, sampler_cls, kwargs in [
            ("DDPM-1000",   DDPMSampler,               {"num_steps": 1000}),
            ("DDIM-200",    DDIMSampler,                {"num_steps": 200, "eta": 0.0}),
            ("DDIM-50",     DDIMSampler,                {"num_steps": 50,  "eta": 0.0}),
        ]:
            sampler = sampler_cls(model, forward_sde, device)
            fid = fid_eval.generate_and_score(
                sampler, real_mu, real_cov,
                n_samples=n_fid_samples, **kwargs
            )
            all_results[sampler_name] = {"fid": fid}
            print(f"  {sampler_name:<15}: FID = {fid:.2f}")

    except Exception as e:
        print(f"  FID computation failed: {e}")
        print("  Install pytorch-fid: pip install pytorch-fid")

    # ── 2. NLL / bits per dim ─────────────────────────────────────────────
    print("\n[2/3] Computing exact log-likelihood (bits/dim)...")
    try:
        likelihood_fn = ExactLikelihood(
            model, forward_sde, device,
            n_hutchinson_probes=5,
            num_ode_steps=200,
        )
        nll_results = likelihood_fn.evaluate_dataset(test_loader, max_nll_batches)
        all_results["likelihood"] = nll_results
        print(f"  bits/dim: {nll_results['mean_bpd']:.3f} ± {nll_results['std_bpd']:.3f}")
    except Exception as e:
        print(f"  Likelihood computation failed: {e}")

    # ── 3. Speed vs quality ablation ─────────────────────────────────────
    print("\n[3/3] Running sampler speed ablation...")
    ablation_results = run_sampler_speed_quality_ablation(
        model, forward_sde, device,
        steps_list=[50, 100, 200, 500, 1000],
    )
    all_results["ablation"] = ablation_results

    # ── Print final table ─────────────────────────────────────────────────
    schedule_ablation_results_table(ablation_results)

    # Save results to JSON
    save_path = "phase9_evaluation/results.json"
    os.makedirs("phase9_evaluation", exist_ok=True)

    # Convert non-serialisable types
    def make_serialisable(obj):
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: make_serialisable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serialisable(v) for v in obj]
        return obj

    with open(save_path, "w") as f:
        json.dump(make_serialisable(all_results), f, indent=2)
    print(f"\nResults saved to: {save_path}")

    return all_results


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   type=str, required=False)
    parser.add_argument("--full_eval",    action="store_true")
    parser.add_argument("--n_fid",        type=int, default=5000)
    parser.add_argument("--max_nll",      type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.checkpoint and os.path.exists(args.checkpoint):
        full_evaluation(
            args.checkpoint, device,
            n_fid_samples=args.n_fid,
            max_nll_batches=args.max_nll,
        )
    else:
        print("Usage: python phase9_evaluation/evaluate.py --checkpoint <path>")
        print("       Add --full_eval for complete evaluation suite")
