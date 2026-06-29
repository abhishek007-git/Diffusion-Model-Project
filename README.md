# Score-Based Diffusion Models — From First Principles

> **A complete mathematical derivation + from-scratch PyTorch implementation**  
> Every equation in the derivation document traces directly to a function in this codebase.

---

## What this project proves

Most diffusion model projects are library calls with a training loop wrapped around them.  
This one isn't.

Every component here — the forward SDE, the reverse SDE, the ELBO derivation, the U-Net architecture, the three samplers, the exact likelihood computation, and the guided generation — starts with a mathematical derivation and ends with code that implements exactly that derivation.

The result: a model that doesn't just generate images. It assigns **exact probabilities** to them.

---

## Project structure

```
diffusion_project/
│
├── phase0_setup/               Week 1 — environment + math glossary
│   ├── verify_env.py
│   └── create_structure.sh
│
├── phase1_forward/             Week 2 — forward SDE as a stochastic process
│   └── forward_sde.py          VP-SDE, noise schedules, Euler-Maruyama
│
├── phase2_reverse/             Week 3 — reverse-time SDE (Anderson 1982)
│   └── reverse_sde.py          Analytical score, reverse sampler, animations
│
├── phase3_score_matching/      Week 4 — ELBO → score matching derivation
│   └── score_matching.py       DSM loss, ELBO chain, numerical verification
│
├── phase4_architecture/        Weeks 5–6 — U-Net from scratch
│   ├── models/unet.py          ResBlocks, attention, sinusoidal embeddings
│   └── blocks/                 Individual architecture components
│
├── phase5_training/            Weeks 6–7 — full training loop
│   ├── train.py                EMA, noise schedules, W&B logging, checkpointing
│   ├── checkpoints/
│   ├── logs/
│   └── samples/
│
├── phase6_samplers/            Week 8 — three samplers, one underlying math
│   └── samplers.py             DDPM, DDIM, Probability Flow ODE
│
├── phase7_likelihood/          Week 9 — exact log-likelihood
│   └── likelihood.py           Hutchinson trace estimator, bits/dim
│
├── phase8_extension/           Weeks 10–11 — novel extension
│   └── guided_generation.py    Classifier-free guidance via Bayes on the score
│
├── phase9_evaluation/          Week 11 — FID, ablations, results table
│   └── evaluate.py
│
├── phase10_writeup/            Week 12 — report and demo
│
├── docs/
│   ├── derivations/
│   │   └── math_glossary.md    ← Start here (Phase 0)
│   └── figures/                All generated plots and animations
│
├── configs/
│   └── default.yaml            All hyperparameters in one place
│
└── requirements.txt
```

---

## Quick start

```bash
# 1. Clone and enter
git clone <your-repo>
cd diffusion_project

# 2. Setup (creates venv, installs deps, verifies GPU)
bash phase0_setup/create_structure.sh

# 3. Fill in the math glossary before writing any code
open docs/derivations/math_glossary.md

# 4. Run Phase 1 — forward diffusion on toy data (no GPU needed)
python phase1_forward/forward_sde.py

# 5. Run Phase 2 — reverse SDE with analytical score (no GPU needed)
python phase2_reverse/reverse_sde.py

# 6. Run Phase 3 — score matching verification
python phase3_score_matching/score_matching.py

# 7. Verify U-Net architecture
python phase4_architecture/models/unet.py

# 8. Train
python phase5_training/train.py --config configs/default.yaml

# 9. Sample with all three samplers
python phase6_samplers/samplers.py --checkpoint phase5_training/checkpoints/ckpt_latest.pt

# 10. Compute exact likelihood
python phase7_likelihood/likelihood.py --checkpoint phase5_training/checkpoints/ckpt_latest.pt

# 11. Guided generation
python phase8_extension/guided_generation.py --checkpoint phase5_training/checkpoints/ckpt_latest.pt

# 12. Full evaluation
python phase9_evaluation/evaluate.py --checkpoint phase5_training/checkpoints/ckpt_latest.pt
```

---

## The mathematical chain

| Phase | What we derive | What we implement |
|-------|---------------|------------------|
| 1 | VP-SDE, Fokker-Planck PDE, closed-form p_t(x\|x_0) | `VPForwardSDE.q_sample()`, Euler-Maruyama |
| 2 | Anderson (1982) reverse-time SDE theorem | `ReverseSDE.sample()` with analytical score |
| 3 | ELBO → KL reduction → noise prediction → DSM equivalence | `DenoisingScoreMatchingLoss` |
| 4 | Sinusoidal embeddings, GroupNorm, attention complexity | `UNet`, `ResidualBlock`, `SelfAttentionBlock` |
| 5 | EMA update rule, cosine schedule, LR warmup | `EMA`, `train()` |
| 6 | DDPM as E-M, DDIM from non-Markovian process, prob. flow ODE | `DDPMSampler`, `DDIMSampler`, `ProbabilityFlowODESampler` |
| 7 | Instantaneous change-of-variables, Hutchinson trace estimator | `ExactLikelihood.compute_bits_per_dim()` |
| 8 | Conditional score via Bayes' rule on p(x\|y) | `ConditionalUNet`, `CFGSampler` |
| 9 | FID = Fréchet distance, SNR-weighted ablation | `FIDEvaluator`, `run_sampler_speed_quality_ablation()` |

---

## Key results (fill in after training)

| Method | FID ↓ | BPD ↓ | Steps | Time (s) |
|--------|-------|-------|-------|----------|
| DDPM (ours) | — | — | 1000 | — |
| DDIM η=0 (ours) | — | — | 200 | — |
| DDIM η=0 (ours) | — | — | 50 | — |
| ODE (ours) | — | — | 500 | — |
| **DDPM (Ho et al., 2020)** | 3.17 | 3.70 | 1000 | — |
| **Improved DDPM** | 2.94 | 2.94 | 4000 | — |

---

## Pitch (one sentence)

> *"This model learns the probability distribution of molecular structures — or any data — and generates entirely new instances that have never existed, while being able to tell you the exact probability that any given molecule belongs to the learned distribution."*

---

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.1
- 1× GPU with ≥ 8 GB VRAM (for 32×32 training); 16 GB recommended for 64×64
- ~6 hours of training time on a modern GPU for a reasonable CIFAR-10 model

See `requirements.txt` for the full list.

---

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS.
2. Song, Y., & Ermon, S. (2019). *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS.
3. Song, Y., Sohl-Dickstein, J., Kingma, D.P., Kumar, A., Ermon, S., & Poole, B. (2021). *Score-Based Generative Modeling through SDEs.* ICLR.
4. Anderson, B.D.O. (1982). *Reverse-time diffusion equation models.* Stochastic Processes and their Applications.
5. Dhariwal, P., & Nichol, A. (2021). *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS.
6. Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance.* NeurIPS Workshop.
7. Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models.* ICML.
8. Vincent, P. (2011). *A Connection Between Score Matching and Denoising Autoencoders.* Neural Computation.
9. Hutchinson, M.F. (1990). *A stochastic estimator of the trace of the influence matrix.* Communications in Statistics.
