#!/usr/bin/env bash
# phase0_setup/create_structure.sh
# Run once from the project root to build every folder and
# install dependencies.
#
# Usage:
#   cd diffusion_project
#   bash phase0_setup/create_structure.sh

set -e

echo ""
echo "======================================================"
echo "  Score-Based Diffusion Model — Environment Setup"
echo "======================================================"

# ── 1. Create directories ────────────────────────────────
echo ""
echo "→ Creating project structure..."

dirs=(
  phase0_setup
  phase1_forward
  phase2_reverse
  phase3_score_matching
  phase4_architecture/models
  phase4_architecture/blocks
  phase5_training/checkpoints
  phase5_training/logs
  phase5_training/samples
  phase6_samplers
  phase7_likelihood
  phase8_extension
  phase9_evaluation
  phase10_writeup
  configs
  utils
  data/raw
  data/processed
  docs/derivations
  docs/figures
  notebooks
)

for d in "${dirs[@]}"; do
  mkdir -p "$d"
  echo "  created $d/"
done

# ── 2. Create __init__.py files ──────────────────────────
echo ""
echo "→ Adding __init__.py files..."

packages=(
  phase1_forward phase2_reverse phase3_score_matching
  phase4_architecture phase4_architecture/models phase4_architecture/blocks
  phase5_training phase6_samplers phase7_likelihood
  phase8_extension phase9_evaluation utils
)

for p in "${packages[@]}"; do
  touch "$p/__init__.py"
  echo "  $p/__init__.py"
done

# ── 3. Git setup ─────────────────────────────────────────
echo ""
echo "→ Initialising git..."
git init -q
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*.egg-info/
.eggs/
dist/
build/

# Virtual environment
venv/
.venv/
env/

# Data & checkpoints
data/raw/
phase5_training/checkpoints/
*.pt
*.pth

# Logs
wandb/
runs/
*.log

# Notebooks
.ipynb_checkpoints/

# IDE
.vscode/
.idea/
*.DS_Store
EOF
echo "  .gitignore written"

# ── 4. Python venv ───────────────────────────────────────
echo ""
echo "→ Creating virtual environment..."
python3 -m venv venv
echo "  venv/ created"

echo ""
echo "→ Activating venv and installing dependencies..."
source venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "  Dependencies installed"

# ── 5. Verify ────────────────────────────────────────────
echo ""
echo "→ Running environment check..."
python phase0_setup/verify_env.py

echo ""
echo "======================================================"
echo "  Setup complete."
echo "  To activate the environment in future sessions:"
echo "    source venv/bin/activate"
echo "======================================================"
