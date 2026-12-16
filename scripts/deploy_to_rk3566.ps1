<#
.SYNOPSIS
Native Windows PowerShell one-command deployment script for official Pollen Robotics Microduck (Rockchip RK3566).
Requires only built-in Windows OpenSSH (ssh.exe / scp.exe) — no Git Bash or WSL needed.

.EXAMPLE
    .\scripts\deploy_to_rk3566.ps1 -Target duck@microduck.local
    .\scripts\deploy_to_rk3566.ps1 -BundleOnly
#>
param(
    [string]$Target = "duck@microduck.local",
    [string]$RemoteDir = "/home/duck/microduck-robot-brain",
    [switch]$BundleOnly,
    [switch]$NoActuate
)

$ErrorActionPreference = "Stop"
$BundleLocal = "output\microduck_rk3566_bundle.tar.gz"
$Int8Det = "output\rk3566_export\head_camera_detector_sim2real_s_int8.onnx"

function Invoke-Checked {
    param([string]$Label, [scriptblock]$Block)
    & $Block
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit=$LASTEXITCODE): $Label"
    }
}

if (-not (Test-Path $Int8Det)) {
    Write-Host "[0/5] Exporting INT8 detector + real eyecam calibration pack for RK3566..." -ForegroundColor Cyan
    Invoke-Checked "export_rknn_detector" { python scripts/export_rknn_detector.py --calib-frames 8 }
}

Write-Host "[1/5] Building SHA256-verified RK3566 bundle -> $BundleLocal..." -ForegroundColor Cyan
Invoke-Checked "build_cm4_bundle" { python scripts/build_cm4_bundle.py --target rk3566 --output $BundleLocal }

if ($BundleOnly) {
    Write-Host "BundleOnly requested. Verified RK3566 archive ready at $BundleLocal." -ForegroundColor Green
    exit 0
}

Write-Host "[2/5] Uploading RK3566 bundle to ${Target}:${RemoteDir}..." -ForegroundColor Cyan
Invoke-Checked "ssh mkdir" { ssh $Target "mkdir -p $RemoteDir" }
Invoke-Checked "scp bundle" { scp $BundleLocal "${Target}:${RemoteDir}/microduck_rk3566_bundle.tar.gz" }

Write-Host "[3/5] Installing Duck Brain runtime (1 GB RAM-safe deterministic profile)..." -ForegroundColor Cyan
$InstallCmd = "set -euo pipefail; cd $RemoteDir; tar -xzf microduck_rk3566_bundle.tar.gz; python3 -m pip install --break-system-packages -e . || python3 -m pip install -e ."
Invoke-Checked "remote install" { ssh $Target $InstallCmd }

Write-Host "[4/5] Compiling C++20 robotd for ARMv8.2-A Cortex-A55 (RK3566) and verifying ONNX golden vectors..." -ForegroundColor Cyan
$BuildCmd = @'
set -euo pipefail
cd REMOTE_DIR_PLACEHOLDER
if command -v cmake >/dev/null 2>&1; then
  CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DMICRODUCK_TARGET_ARCH=rk3566)
  if [ -d "/opt/onnxruntime" ]; then CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/opt/onnxruntime"); fi
  cmake -S . -B build "${CMAKE_ARGS[@]}"
  cmake --build build --parallel "$(nproc)"
  ORT_SO="$(python3 -c 'import onnxruntime, pathlib; c=sorted(p for p in (pathlib.Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*") if "_providers_" not in p.name); print(c[0] if c else "")' 2>/dev/null || true)"
  GOLDEN_ARGS=(--verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx)
  BENCH_ARGS=(--benchmark 1000 --onnx models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx)
  if [ -n "${ORT_SO}" ]; then
    GOLDEN_ARGS+=(--ort-lib "${ORT_SO}")
    BENCH_ARGS+=(--ort-lib "${ORT_SO}")
  fi
  ./build/robotd "${GOLDEN_ARGS[@]}"
  ./build/robotd "${BENCH_ARGS[@]}"
fi
'@ -replace "REMOTE_DIR_PLACEHOLDER", $RemoteDir -replace "`r`n", "`n"
Invoke-Checked "remote cmake & golden verify" { ssh $Target "bash -lc '$BuildCmd'" }

Write-Host "[5/5] Running Pollen RK3566 hardware pre-flight check..." -ForegroundColor Cyan
$CheckFlag = if ($NoActuate) { "--no-actuate" } else { "" }
Invoke-Checked "remote preflight" { ssh $Target "cd $RemoteDir && python3 scripts/check_physical_duck.py --target rk3566 $CheckFlag" }

Write-Host "`nRK3566 deployment complete! Next on Microduck:" -ForegroundColor Green
Write-Host "  1. Place Microduck flat on level ground and run: microduck-calibrate --live --output config/hardware_calibration.json"
Write-Host "  2. Verify calibration:                           microduck-calibrate --verify config/hardware_calibration.json"
Write-Host "  3. Launch interactive Duck Brain v2:             python3 scripts/run_physical_microduck.py --target rk3566 --interactive --dashboard"
