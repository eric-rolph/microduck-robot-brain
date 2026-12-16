<#
.SYNOPSIS
Turnkey Google Colab GPU launcher for BOTH heavy training upgrades (leaves local RTX 5090 100% free):
  Track 1: Universal DuckMotion v7 (Root-Anchor + Root-Drift Termination + 5-Tick Proprio History -> 330-D -> 15-D Pi-Fast)
  Track 2: DAgger + ACT Visuomotor Soccer v4 (Causal Pre-Step Online DAgger + Temporal Action Ensembling)

Run in your PowerShell terminal (where `colab` can write to ~/.config/colab-cli):
    .\scripts\launch_colab_v7_and_dagger.ps1 -Track both -Gpu L4
#>
param(
    [ValidateSet("v7", "dagger", "both")]
    [string]$Track = "both",
    [ValidateSet("L4", "A100", "T4", "G4", "H100")]
    [string]$Gpu = "L4",
    [string[]]$FallbackGpus = @("A100", "G4", "T4"),
    [int]$V7Iters = 3000,
    [int]$DaggerRounds = 5
)

$ErrorActionPreference = "Stop"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$ColabBin = "$env:USERPROFILE\.local\bin\colab.exe"
if (-not (Test-Path $ColabBin)) { $ColabBin = "colab" }

function Invoke-Checked {
    param([string]$Label, [scriptblock]$Block)
    & $Block
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit=$LASTEXITCODE): $Label"
    }
}

function New-ColabSessionWithFallback {
    param([string]$SessionName, [string]$PreferredGpu, [string[]]$Fallbacks)
    $order = @($PreferredGpu) + ($Fallbacks | Where-Object { $_ -ne $PreferredGpu })
    foreach ($g in $order) {
        Write-Host "[launcher] Requesting Colab session '$SessionName' on GPU $g..." -ForegroundColor Cyan
        & $ColabBin new -s $SessionName --gpu $g
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[launcher] Allocated '$SessionName' on $g!" -ForegroundColor Green
            return $g
        }
        Write-Host "[launcher] GPU $g unavailable (exit=$LASTEXITCODE); trying next fallback..." -ForegroundColor DarkYellow
    }
    throw "Could not allocate Colab session '$SessionName' on any GPU in: $($order -join ', ')"
}

function Invoke-ColabPythonFile {
    param([string]$SessionName, [string]$PyCode, [string[]]$EnvPairs = @())
    $tmpPy = Join-Path $env:TEMP ("colab_boot_" + [guid]::NewGuid().ToString("N") + ".py")
    # Write strict BOM-less UTF-8 (PowerShell 5.1 Set-Content -Encoding UTF8 prepends EF BB BF BOM, breaking ipykernel!)
    [System.IO.File]::WriteAllText($tmpPy, ($PyCode -replace "`r`n", "`n"), $Utf8NoBom)
    try {
        $argsList = @("exec", "-s", $SessionName, "--timeout", "0")
        foreach ($ep in $EnvPairs) {
            $argsList += @("--env", $ep)
        }
        $argsList += @("-f", $tmpPy)
        & $ColabBin @argsList
        if ($LASTEXITCODE -ne 0) {
            throw "Remote Colab execution failed on '$SessionName' (exit=$LASTEXITCODE)"
        }
    } finally {
        if (Test-Path $tmpPy) { Remove-Item -Force $tmpPy }
    }
}

Write-Host "Checking Google Colab GPU compute balance..." -ForegroundColor Cyan
& $ColabBin usage

New-Item -ItemType Directory -Force -Path "output" | Out-Null
$HfTokPath = Join-Path $env:TEMP "microduck_hf_tok.txt"
$HfTok = python -c "from huggingface_hub import get_token; print(get_token() or '')"
if ($HfTok) { [System.IO.File]::WriteAllText($HfTokPath, $HfTok.Trim(), $Utf8NoBom) }

# Pack a compact source overlay archive (~790 KiB) so EVERY local sibling module in microduck_brain/
# and duckmotion_factory/ is synced identically to Colab (zero unpushed-module skew!).
$OverlayTar = Join-Path $env:TEMP "microduck_colab_overlay.tar.gz"
if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
Invoke-Checked "pack overlay tar" {
    tar --exclude="__pycache__" --exclude="*.pyc" --exclude="*.stl" -czf $OverlayTar microduck_brain duckmotion_factory scripts/colab_universal_duckmotion_v7_pi_fast.py scripts/colab_dagger_act_soccer_v4.py assets/emotions assets/worlds
}

$V7BootstrapPy = @'
import os, subprocess, sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["UV_HTTP_TIMEOUT"] = "600"
os.environ["WANDB_MODE"] = "disabled"
os.environ["MUJOCO_GL"] = "egl"

tok_p = Path("/content/.hf_tok")
if tok_p.is_file():
    os.environ["HF_TOKEN"] = tok_p.read_text(encoding="utf-8").strip()

def run(cmd: str, cwd: str | None = None) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    print(f"\n>>> $ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)

run("nvidia-smi")
run("which uv || curl -LsSf https://astral.sh/uv/install.sh | sh")
if not Path("/content/repo").exists():
    run("git clone --depth 1 https://github.com/eric-rolph/microduck-robot-brain.git /content/repo")
run("tar -xzf /content/microduck_colab_overlay.tar.gz -C /content/repo && rm -f /content/microduck_colab_overlay.tar.gz")
if not Path("/content/microduck_rl").exists():
    run("git clone --depth 1 https://github.com/pollen-robotics/microduck_rl.git /content/microduck_rl")
run("uv sync --frozen || uv sync", cwd="/content/microduck_rl")
run("uv pip install --python .venv/bin/python -q onnx onnxruntime onnxscript huggingface_hub scipy", cwd="/content/microduck_rl")
iters = os.environ.get("V7_ITERS", "3000")
run(f"PYTHONPATH=/content/repo:/content/microduck_rl .venv/bin/python /content/repo/scripts/colab_universal_duckmotion_v7_pi_fast.py --iters {iters}", cwd="/content/microduck_rl")
'@

$DaggerBootstrapPy = @'
import os, subprocess, sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MUJOCO_GL"] = "egl"

tok_p = Path("/content/.hf_tok")
if tok_p.is_file():
    os.environ["HF_TOKEN"] = tok_p.read_text(encoding="utf-8").strip()

def run(cmd: str, cwd: str | None = None) -> None:
    print(f"\n>>> $ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)

run("nvidia-smi")
if not Path("/content/repo").exists():
    run("git clone --depth 1 https://github.com/eric-rolph/microduck-robot-brain.git /content/repo")
run("tar -xzf /content/microduck_colab_overlay.tar.gz -C /content/repo && rm -f /content/microduck_colab_overlay.tar.gz")
run("pip install -q mujoco scipy onnx onnxruntime onnxscript pillow huggingface_hub && pip install -q --no-deps -e /content/repo", cwd="/content/repo")
rounds = os.environ.get("DAGGER_ROUNDS", "5")
run(f"python3 scripts/colab_dagger_act_soccer_v4.py --rounds {rounds} --upload-hf", cwd="/content/repo")
'@

try {
    if ($Track -in @("v7", "both")) {
        Write-Host "`n=== Launching Track 1: Universal DuckMotion v7_pi_fast (preferred=$Gpu, $V7Iters iters) ===" -ForegroundColor Yellow
        $usedGpu = New-ColabSessionWithFallback -SessionName "duckmotion-v7" -PreferredGpu $Gpu -Fallbacks $FallbackGpus
        try {
            if (Test-Path $HfTokPath) { Invoke-Checked "upload hf_tok" { & $ColabBin upload -s duckmotion-v7 $HfTokPath /content/.hf_tok } }
            Invoke-Checked "upload overlay" { & $ColabBin upload -s duckmotion-v7 $OverlayTar /content/microduck_colab_overlay.tar.gz }
            Invoke-ColabPythonFile -SessionName "duckmotion-v7" -PyCode $V7BootstrapPy -EnvPairs @("V7_ITERS=$V7Iters")
            Invoke-Checked "download v7 onnx" { & $ColabBin download -s duckmotion-v7 /content/universal_duckmotion_v7_work/universal_duckmotion_v7_pi_fast.onnx output/universal_duckmotion_v7_pi_fast.onnx }
            Invoke-Checked "download v7 audit" { & $ColabBin download -s duckmotion-v7 /content/universal_duckmotion_v7_work/v7_honest_motion_audit.json output/v7_honest_motion_audit.json }
        } finally {
            & $ColabBin stop -s duckmotion-v7
        }
    }

    if ($Track -in @("dagger", "both")) {
        Write-Host "`n=== Launching Track 2: DAgger + ACT Visuomotor Soccer v4 (preferred=$Gpu, $DaggerRounds rounds) ===" -ForegroundColor Yellow
        $usedGpu2 = New-ColabSessionWithFallback -SessionName "dagger-soccer-v4" -PreferredGpu $Gpu -Fallbacks $FallbackGpus
        try {
            if (Test-Path $HfTokPath) { Invoke-Checked "upload hf_tok" { & $ColabBin upload -s dagger-soccer-v4 $HfTokPath /content/.hf_tok } }
            Invoke-Checked "upload overlay" { & $ColabBin upload -s dagger-soccer-v4 $OverlayTar /content/microduck_colab_overlay.tar.gz }
            Invoke-ColabPythonFile -SessionName "dagger-soccer-v4" -PyCode $DaggerBootstrapPy -EnvPairs @("DAGGER_ROUNDS=$DaggerRounds")
            Invoke-Checked "download dagger onnx" { & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/headcam_act_soccer_policy_v4.onnx output/headcam_act_soccer_policy_v4.onnx }
            Invoke-Checked "download dagger summary" { & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/dagger_act_soccer_v4_summary.json output/dagger_act_soccer_v4_summary.json }
        } finally {
            & $ColabBin stop -s dagger-soccer-v4
        }
    }
} finally {
    if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
    if (Test-Path $HfTokPath) { Remove-Item -Force $HfTokPath }
}

Write-Host "`nAll Colab GPU runs complete! Evaluate locally with: microduck-bench --motion-audit --onnx output/universal_duckmotion_v7_pi_fast.onnx" -ForegroundColor Green
