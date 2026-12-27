# setup.ps1 — Windows: create venv, install deps, launch UI
# Run: .\setup.ps1
# Re-launch only: .\setup.ps1 -SkipInstall

param([switch]$SkipInstall)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not $SkipInstall) {
    # Create venv
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

    # PyTorch with CUDA 13.0 (needs NVIDIA driver 580+). Older driver: use cu126 (no RTX 50 support). No GPU: use cpu.
    # Must come before requirements.txt, or pip pulls the CPU-only torch from PyPI on Windows.
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 --quiet

    # Remaining deps
    pip install -r requirements.txt --quiet

    # Ollama (optional — comment out if not using)
    # winget install Ollama.Ollama
} else {
    .\.venv\Scripts\Activate.ps1
}

# Create data dirs if missing
New-Item -ItemType Directory -Force -Path data, checkpoints | Out-Null

# Launch
Write-Host "✅ Launching KD Pipeline at http://localhost:7860" -ForegroundColor Green
python app.py
