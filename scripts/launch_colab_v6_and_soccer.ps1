<#
.SYNOPSIS
One-command PowerShell launcher for both Google Colab GPU training tracks:
  1. Universal DuckMotion v6_pi_fast (4,859 clips + v5 contact targets + backlash/push DR -> 521 KiB ONNX)
  2. Headcam Visuomotor Soccer v4 (Zero-Privilege 64x64 RGB -> target 85%+ goals)

Run in your PowerShell terminal (where `colab` can write to ~/.config/colab-cli):
    .\scripts\launch_colab_v6_and_soccer.ps1 -Track both -Gpu L4
#>
param(
    [ValidateSet("v6", "soccer", "both")]
    [string]$Track = "both",
    [string]$Gpu = "L4"
)

$ErrorActionPreference = "Stop"
$ColabBin = "$env:USERPROFILE\.local\bin\colab.exe"
if (-not (Test-Path $ColabBin)) { $ColabBin = "colab" }

Write-Host "Checking Colab compute balance..." -ForegroundColor Cyan
& $ColabBin usage

New-Item -ItemType Directory -Force -Path "output" | Out-Null

# Stage HF token for auto-checkpointing & publishing
$HfTokPath = Join-Path $env:TEMP "microduck_hf_tok.txt"
$HfTok = python -c "from huggingface_hub import get_token; print(get_token() or '')"
if ($HfTok) {
    Set-Content -Path $HfTokPath -Value $HfTok.Trim() -NoNewline
}

if ($Track -in @("v6", "both")) {
    Write-Host "`n=== Launching Track 1: Universal DuckMotion v6_pi_fast ($Gpu) ===" -ForegroundColor Yellow
    & $ColabBin new -s duckmotion-v6 --gpu $Gpu
    if (Test-Path $HfTokPath) {
        & $ColabBin upload -s duckmotion-v6 $HfTokPath /content/.hf_tok
    }
    & $ColabBin upload -s duckmotion-v6 duckmotion_factory/universal_duckmotion_v6_task.py /content/universal_duckmotion_v6_task.py
    & $ColabBin exec -s duckmotion-v6 -f scripts/colab_universal_duckmotion_v6_pi_fast.py
    & $ColabBin download -s duckmotion-v6 /content/universal_duckmotion_v6_pi_fast_results.zip output/universal_duckmotion_v6_pi_fast_results.zip
    & $ColabBin stop -s duckmotion-v6
}

if ($Track -in @("soccer", "both")) {
    Write-Host "`n=== Launching Track 4: Headcam Visuomotor Soccer v4 ($Gpu) ===" -ForegroundColor Yellow
    & $ColabBin new -s visuomotor-v4 --gpu $Gpu
    if (Test-Path $HfTokPath) {
        & $ColabBin upload -s visuomotor-v4 $HfTokPath /content/.hf_tok
    }
    & $ColabBin upload -s visuomotor-v4 models/official_pollen/velstand.onnx /content/velstand.onnx
    & $ColabBin upload -s visuomotor-v4 models/official_pollen/ball_kick_left.onnx /content/ball_kick_left.onnx
    & $ColabBin exec -s visuomotor-v4 -f scripts/colab_visuomotor_headcam_v4.py
    & $ColabBin download -s visuomotor-v4 /content/visuomotor_v4_results.zip output/visuomotor_v4_results.zip
    & $ColabBin stop -s visuomotor-v4
}

if (Test-Path $HfTokPath) { Remove-Item -Force $HfTokPath }
Write-Host "`nAll requested Colab runs complete!" -ForegroundColor Green
