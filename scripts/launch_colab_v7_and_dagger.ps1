<#
.SYNOPSIS
One-command PowerShell launcher to use Google Colab GPU credits (leaving local RTX 5090 free) for:
  1. Universal DuckMotion v7_pi_fast (physics-filtered bank + root-drift termination + 5-tick history 330-D -> 15-D, 25k PPO iters)
  2. DAgger + ACT Visuomotor Soccer v4 (64x64 RGB -> 8-step action chunks, 5 DAgger rounds, MUJOCO_GL=egl)

Run in your PowerShell window (where colab.exe can write ~/.config/colab-cli):
    .\scripts\launch_colab_v7_and_dagger.ps1 -Track both -Gpu L4
#>
param(
    [ValidateSet("v7", "dagger", "both")]
    [string]$Track = "both",
    [string]$Gpu = "L4",
    [int]$V7Iters = 25000,
    [int]$DaggerRounds = 5
)

$ErrorActionPreference = "Stop"
$ColabBin = "$env:USERPROFILE\.local\bin\colab.exe"
if (-not (Test-Path $ColabBin)) { $ColabBin = "colab" }

Write-Host "Checking Google Colab GPU compute balance..." -ForegroundColor Cyan
& $ColabBin usage

New-Item -ItemType Directory -Force -Path "output" | Out-Null
$HfTokPath = Join-Path $env:TEMP "microduck_hf_tok.txt"
$HfTok = python -c "from huggingface_hub import get_token; print(get_token() or '')"
if ($HfTok) { Set-Content -Path $HfTokPath -Value $HfTok.Trim() -NoNewline }

# Pack a clean lightweight source overlay archive so EVERY local sibling module in microduck_brain/
# and duckmotion_factory/ is synced identically to Colab (zero unpushed-module skew!).
$OverlayTar = Join-Path $env:TEMP "microduck_colab_overlay.tar.gz"
if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
tar --exclude="__pycache__" --exclude="*.pyc" --exclude="*.stl" -czf $OverlayTar microduck_brain duckmotion_factory scripts/colab_universal_duckmotion_v7_pi_fast.py scripts/colab_dagger_act_soccer_v4.py assets/emotions assets/worlds

if ($Track -in @("v7", "both")) {
    Write-Host "`n=== Launching Track 1: Universal DuckMotion v7_pi_fast ($Gpu, $V7Iters iters) ===" -ForegroundColor Yellow
    & $ColabBin new -s duckmotion-v7 --gpu $Gpu
    if (Test-Path $HfTokPath) { & $ColabBin upload -s duckmotion-v7 $HfTokPath /content/.hf_tok }
    & $ColabBin exec -s duckmotion-v7 "git clone --depth 1 https://github.com/eric-rolph/microduck-robot-brain.git /content/repo && git clone --depth 1 https://github.com/pollen-robotics/microduck_rl.git /content/microduck_rl && pip install -q onnx onnxruntime huggingface_hub rsl-rl-lib && pip install -q -e /content/microduck_rl && pip install -q -e /content/repo"
    & $ColabBin upload -s duckmotion-v7 $OverlayTar /content/microduck_colab_overlay.tar.gz
    & $ColabBin exec -s duckmotion-v7 "tar -xzf /content/microduck_colab_overlay.tar.gz -C /content/repo && rm -f /content/microduck_colab_overlay.tar.gz"
    & $ColabBin exec -s duckmotion-v7 "cd /content/repo && MUJOCO_GL=egl PYTHONPATH=/content/repo:/content/microduck_rl python3 scripts/colab_universal_duckmotion_v7_pi_fast.py --iters $V7Iters"
    & $ColabBin download -s duckmotion-v7 /content/universal_duckmotion_v7_work/universal_duckmotion_v7_pi_fast.onnx output/universal_duckmotion_v7_pi_fast.onnx
    & $ColabBin download -s duckmotion-v7 /content/universal_duckmotion_v7_work/v7_honest_motion_audit.json output/v7_honest_motion_audit.json
    & $ColabBin stop -s duckmotion-v7
}

if ($Track -in @("dagger", "both")) {
    Write-Host "`n=== Launching Track 2: DAgger + ACT Visuomotor Soccer v4 ($Gpu, $DaggerRounds rounds) ===" -ForegroundColor Yellow
    & $ColabBin new -s dagger-soccer-v4 --gpu $Gpu
    if (Test-Path $HfTokPath) { & $ColabBin upload -s dagger-soccer-v4 $HfTokPath /content/.hf_tok }
    & $ColabBin exec -s dagger-soccer-v4 "git clone --depth 1 https://github.com/eric-rolph/microduck-robot-brain.git /content/repo && cd /content/repo && pip install -q -e '.[dev]'"
    & $ColabBin upload -s dagger-soccer-v4 $OverlayTar /content/microduck_colab_overlay.tar.gz
    & $ColabBin exec -s dagger-soccer-v4 "tar -xzf /content/microduck_colab_overlay.tar.gz -C /content/repo && rm -f /content/microduck_colab_overlay.tar.gz"
    & $ColabBin exec -s dagger-soccer-v4 "cd /content/repo && MUJOCO_GL=egl python3 scripts/colab_dagger_act_soccer_v4.py --rounds $DaggerRounds --upload-hf"
    & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/headcam_soccer_policy_v4.onnx output/headcam_soccer_policy_v4.onnx
    & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/dagger_act_soccer_v4_summary.json output/dagger_act_soccer_v4_summary.json
    & $ColabBin stop -s dagger-soccer-v4
}

if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
if (Test-Path $HfTokPath) { Remove-Item -Force $HfTokPath }
Write-Host "`nAll Colab GPU runs complete! Evaluate locally with: microduck-bench --motion-audit --onnx output/universal_duckmotion_v7_pi_fast.onnx" -ForegroundColor Green
