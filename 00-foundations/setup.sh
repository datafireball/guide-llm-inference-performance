#!/usr/bin/env bash
# One-time setup for the LLM inference-performance curriculum.
#   bash 00-foundations/setup.sh
#
# Creates a uv-managed virtualenv, installs the base deps, and clones the upstream
# repos we read from (Raschka x2, gpt-fast) into external/ (git-ignored).
# Heavier / hardware-specific stacks (vllm, flash-attn, bitsandbytes) are installed
# per-module via extras so this base install stays fast and CPU-friendly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Repo root: $REPO_ROOT"

# --- Python env via uv (per user guideline: always use uv) ------------------
if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it: https://docs.astral.sh/uv/  (curl -LsSf https://astral.sh/uv/install.sh | sh)"
  exit 1
fi

echo "==> Creating venv + installing base deps (torch, transformers, matplotlib, ...)"
uv venv --python 3.10 >/dev/null 2>&1 || true
uv pip install -e .

# --- Clone upstream repos we read from --------------------------------------
clone() {  # clone <url> <dir>
  local url="$1" dir="external/$2"
  if [ -d "$dir/.git" ]; then
    echo "==> $dir already present, skipping"
  else
    echo "==> Cloning $url -> $dir"
    git clone --depth 1 "$url" "$dir"
  fi
}

clone https://github.com/rasbt/LLMs-from-scratch.git       LLMs-from-scratch
clone https://github.com/rasbt/reasoning-from-scratch.git  reasoning-from-scratch
clone https://github.com/pytorch-labs/gpt-fast.git         gpt-fast

# --- Generate the module notebooks + static viz posters ---------------------
echo "==> Building module notebooks"
uv run python scripts/build_notebooks.py

echo "==> Rendering static viz posters (optional; needs the viz extra)"
if uv run python -c "import playwright" 2>/dev/null; then
  uv run playwright install chromium >/dev/null 2>&1 || true
  uv run python -m viz.export_posters || echo "   (poster export skipped)"
else
  echo "   Skipped. For GitHub-visible posters: uv pip install -e '.[viz]' && uv run playwright install chromium && uv run python -m viz.export_posters"
fi

cat <<'EOF'

==> Setup complete.

Sanity checks:
  uv run python -m bench.harness        # harness self-test (writes a CSV row, then delete it)
  uv run python -c "import viz; print(viz.list_components())"
  uv run python -c "import torch; print('cuda:', torch.cuda.is_available())"

Start here:
  uv run jupyter lab                    # then open 00-foundations/00_foundations.ipynb
EOF
