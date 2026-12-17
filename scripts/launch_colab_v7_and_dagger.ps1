<#
.SYNOPSIS
Resilient Google Colab GPU launcher for BOTH heavy training upgrades (leaves local RTX 5090 100% free):
  Track 1: Universal DuckMotion v7 (Root-Anchor + Root-Drift Termination + 5-Tick Proprio History -> 330-D -> 15-D Pi-Fast)
  Track 2: DAgger + ACT Visuomotor Soccer v4 (Causal Pre-Step Online DAgger + Temporal Action Ensembling)

Resilience features:
  - Automatic GPU fallback chain (preferred -> A100 -> L4 -> G4 -> T4)
  - 5x retry with backoff on cold-boot Jupyter WebSocket drops ("Connection was lost.")
  - Uploads track script via HTTP (`colab upload`) and launches DETACHED (`start_new_session=True`),
    then polls `/content/run_track.log` incrementally every 15 s so transient WebSocket drops
    NEVER abort training or lose GPU progress!
  - Optional `-Detach` mode starts training on Colab and returns immediately (checkpoints + final ONNX
    auto-upload to `SilentMrE/microduck-v4-checkpoints`).

Run in your PowerShell terminal (where `colab` can write to ~/.config/colab-cli):
    .\scripts\launch_colab_v7_and_dagger.ps1 -Track both -Gpu T4
    .\scripts\launch_colab_v7_and_dagger.ps1 -Track both -Gpu L4
#>
param(
    [ValidateSet("v7", "dagger", "both")]
    [string]$Track = "both",
    [ValidateSet("L4", "A100", "T4", "G4", "H100")]
    [string]$Gpu = "L4",
    [string[]]$FallbackGpus = @("A100", "L4", "G4", "T4"),
    [int]$V7Iters = 3000,
    [int]$DaggerRounds = 5,
    [int]$PollSeconds = 15,
    [switch]$Detach
)

$ErrorActionPreference = "Stop"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$ColabBin = "$env:USERPROFILE\.local\bin\colab.exe"
if (-not (Test-Path $ColabBin)) { $ColabBin = "colab" }

function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    [System.IO.File]::WriteAllText($Path, ($Text -replace "`r`n", "`n"), $Utf8NoBom)
}

function Invoke-Checked {
    param([string]$Label, [scriptblock]$Block)
    & $Block
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit=$LASTEXITCODE): $Label"
    }
}

function New-ColabSessionWithFallback {
    param([string]$SessionName, [string]$PreferredGpu, [string[]]$Fallbacks)
    # Clean up any stale stopped/orphaned session with the same name first
    try { & $ColabBin stop -s $SessionName 2>$null | Out-Null } catch {}
    $order = @($PreferredGpu) + ($Fallbacks | Where-Object { $_ -ne $PreferredGpu })
    foreach ($g in $order) {
        Write-Host "[launcher] Requesting Colab session '$SessionName' on GPU $g (high-mem)..." -ForegroundColor Cyan
        & $ColabBin new -s $SessionName --gpu $g --high-mem
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[launcher] Allocated '$SessionName' on $g!" -ForegroundColor Green
            return $g
        }
        Write-Host "[launcher] GPU $g unavailable (exit=$LASTEXITCODE); trying next fallback..." -ForegroundColor DarkYellow
    }
    throw "Could not allocate Colab session '$SessionName' on any GPU in: $($order -join ', ')"
}

function Invoke-ColabExecWithRetry {
    param(
        [string]$SessionName,
        [string]$PyCode,
        [string[]]$EnvPairs = @(),
        [int]$MaxAttempts = 5,
        [int]$TimeoutSec = 45,
        [switch]$CaptureOutput
    )
    $tmpPy = Join-Path $env:TEMP ("colab_exec_" + [guid]::NewGuid().ToString("N") + ".py")
    Write-Utf8NoBom -Path $tmpPy -Text $PyCode
    try {
        for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
            $argsList = @("exec", "-s", $SessionName, "--timeout", "$TimeoutSec")
            foreach ($ep in $EnvPairs) {
                $argsList += @("--env", $ep)
            }
            $argsList += @("-f", $tmpPy)

            # Enforce a real client-side process timeout because colab-cli's initial os.chdir()
            # handshake has timeout=None and can hang indefinitely on a cold-booting kernel!
            $outFile = Join-Path $env:TEMP ("colab_out_" + [guid]::NewGuid().ToString("N") + ".txt")
            $errFile = Join-Path $env:TEMP ("colab_err_" + [guid]::NewGuid().ToString("N") + ".txt")
            try {
                $proc = Start-Process -FilePath $ColabBin -ArgumentList $argsList -NoNewWindow -PassThru -RedirectStandardOutput $outFile -RedirectStandardError $errFile
                $exited = $proc.WaitForExit(($TimeoutSec + 15) * 1000)
                if (-not $exited) {
                    try { $proc.Kill() } catch {}
                    $errTail = "client timeout after ${TimeoutSec}s (cold kernel hang)"
                } else {
                    $stdoutTxt = if (Test-Path $outFile) { Get-Content $outFile -Raw -ErrorAction SilentlyContinue } else { "" }
                    $stderrTxt = if (Test-Path $errFile) { Get-Content $errFile -Raw -ErrorAction SilentlyContinue } else { "" }
                    if ($proc.ExitCode -eq 0) {
                        if ($CaptureOutput) { return ($stdoutTxt + "`n" + $stderrTxt).Trim() }
                        if ($stdoutTxt) { Write-Host $stdoutTxt.TrimEnd() }
                        return ""
                    }
                    $errTail = "exit=$($proc.ExitCode)"
                }
            } finally {
                if (Test-Path $outFile) { Remove-Item -Force $outFile }
                if (Test-Path $errFile) { Remove-Item -Force $errFile }
            }
            if ($attempt -lt $MaxAttempts) {
                $waitS = 6 * $attempt
                Write-Host "[launcher] Transient Colab WebSocket/kernel drop (attempt $attempt/${MaxAttempts}: $errTail); retrying in ${waitS}s..." -ForegroundColor DarkYellow
                Start-Sleep -Seconds $waitS
            }
        }
        throw "Colab exec failed after $MaxAttempts attempts on '$SessionName'"
    } finally {
        if (Test-Path $tmpPy) { Remove-Item -Force $tmpPy }
    }
}

function Invoke-ColabDetachedTrack {
    param(
        [string]$SessionName,
        [string]$TrackScriptPy,
        [string[]]$EnvPairs = @()
    )
    $localTrackPy = Join-Path $env:TEMP ("colab_track_" + [guid]::NewGuid().ToString("N") + ".py")
    Write-Utf8NoBom -Path $localTrackPy -Text $TrackScriptPy
    try {
        # Upload the full training script via HTTP Contents API (immune to WebSocket drops!)
        Invoke-Checked "upload /content/run_track.py" {
            & $ColabBin upload -s $SessionName $localTrackPy /content/run_track.py
        }
    } finally {
        if (Test-Path $localTrackPy) { Remove-Item -Force $localTrackPy }
    }

    # Give fresh Colab runtime a brief moment for ipykernel startup before first WebSocket call
    Write-Host "[launcher] Waiting 6s for remote Jupyter kernel warmup..." -ForegroundColor Cyan
    Start-Sleep -Seconds 6

    # Tiny 2-second launcher that detaches `run_track.py` into its own session with log + exit file
    $spawnPy = @'
import os, subprocess, sys
from pathlib import Path

for p in ("/content/run_track.log", "/content/run_track.exit", "/content/run_track.pid"):
    if Path(p).exists():
        Path(p).unlink()

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
wrapper = (
    "import os, subprocess, sys; "
    "from pathlib import Path; "
    "rc = subprocess.call([sys.executable, '-u', '/content/run_track.py']); "
    "Path('/content/run_track.exit').write_text(str(rc), encoding='utf-8')"
)
log_f = open("/content/run_track.log", "wb")
proc = subprocess.Popen(
    [sys.executable, "-u", "-c", wrapper],
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    env=env,
    start_new_session=True,
    close_fds=True,
)
Path("/content/run_track.pid").write_text(str(proc.pid), encoding="utf-8")
print(f"DETACHED_PID={proc.pid}", flush=True)
'@
    Invoke-ColabExecWithRetry -SessionName $SessionName -PyCode $spawnPy -EnvPairs $EnvPairs -MaxAttempts 6 -TimeoutSec 90 | Out-Null
    Write-Host "[launcher] Remote GPU training started detached on '$SessionName'!" -ForegroundColor Green

    if ($Detach) {
        Write-Host "[launcher] -Detach set: leaving '$SessionName' running autonomously on Colab." -ForegroundColor Yellow
        Write-Host "           Check progress anytime: colab exec -s $SessionName -- 'tail -n 40 /content/run_track.log'" -ForegroundColor Yellow
        return 0
    }

    # Resilient incremental log polling loop: WebSocket drops NEVER interrupt remote GPU training!
    $offset = 0
    $consecutivePollErrors = 0
    $pollPy = @'
import os
from pathlib import Path

off = int(os.environ.get("LOG_OFFSET", "0"))
log_p = Path("/content/run_track.log")
exit_p = Path("/content/run_track.exit")
pid_p = Path("/content/run_track.pid")

chunk = ""
new_off = off
if log_p.is_file():
    data = log_p.read_bytes()
    new_off = len(data)
    if new_off > off:
        # Cap each poll print to 32 KiB to keep WebSocket frames tiny
        slice_bytes = data[off:min(new_off, off + 32768)]
        new_off = off + len(slice_bytes)
        chunk = slice_bytes.decode("utf-8", errors="replace")

alive = False
if pid_p.is_file():
    try:
        os.kill(int(pid_p.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False

rc_str = exit_p.read_text().strip() if exit_p.is_file() else ""
print(f"__META__|{new_off}|{1 if alive else 0}|{rc_str}", flush=True)
if chunk:
    print(chunk, end="", flush=True)
'@

    while ($true) {
        Start-Sleep -Seconds $PollSeconds
        try {
            $raw = Invoke-ColabExecWithRetry -SessionName $SessionName -PyCode $pollPy -EnvPairs @("LOG_OFFSET=$offset") -MaxAttempts 3 -TimeoutSec 45 -CaptureOutput
            $consecutivePollErrors = 0
        } catch {
            $consecutivePollErrors += 1
            Write-Host "[launcher] Poll blip ($consecutivePollErrors/12) -- remote GPU training is still running; retrying in ${PollSeconds}s..." -ForegroundColor DarkYellow
            if ($consecutivePollErrors -ge 12) {
                throw "Lost contact with Colab session '$SessionName' after 12 consecutive poll retries."
            }
            continue
        }

        $lines = $raw -split "`r?`n"
        $metaIdx = -1
        for ($i = 0; $i -lt $lines.Length; $i++) {
            if ($lines[$i].StartsWith("__META__|")) {
                $metaIdx = $i
                break
            }
        }
        if ($metaIdx -lt 0) { continue }

        $parts = $lines[$metaIdx].Split("|")
        if ($parts.Length -ge 4) {
            $offset = [int]$parts[1]
            $alive = ($parts[2] -eq "1")
            $rcStr = $parts[3].Trim()

            if ($metaIdx + 1 -lt $lines.Length) {
                $body = ($lines[($metaIdx + 1)..($lines.Length - 1)] -join "`n").TrimEnd()
                if ($body.Length -gt 0) {
                    Write-Host $body
                }
            }

            if ($rcStr -ne "") {
                $rc = [int]$rcStr
                if ($rc -ne 0) {
                    throw "Remote training on '$SessionName' exited with code $rc"
                }
                Write-Host "[launcher] Remote training on '$SessionName' completed with exit=0!" -ForegroundColor Green
                return 0
            }
            if (-not $alive) {
                throw "Remote training process on '$SessionName' disappeared without writing exit status."
            }
        }
    }
}

Write-Host "Checking Google Colab GPU compute balance..." -ForegroundColor Cyan
& $ColabBin usage
if ($LASTEXITCODE -ne 0) {
    throw "colab CLI failed (exit=$LASTEXITCODE). If you see 'Access is denied' on settings.json.lock, remove stale Admin-owned lock files once from an elevated PowerShell: Remove-Item -Force `"`$env:USERPROFILE\.config\colab-cli\*.lock`""
}

New-Item -ItemType Directory -Force -Path "output" | Out-Null
$HfTokPath = Join-Path $env:TEMP "microduck_hf_tok.txt"
$HfTok = python -c "from huggingface_hub import get_token; print(get_token() or '')"
if ($HfTok) { Write-Utf8NoBom -Path $HfTokPath -Text $HfTok.Trim() }

# Pack a compact source overlay archive (~790 KiB) so EVERY local sibling module in microduck_brain/
# and duckmotion_factory/ is synced identically to Colab (zero unpushed-module skew!).
$OverlayTar = Join-Path $env:TEMP "microduck_colab_overlay.tar.gz"
if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
Invoke-Checked "pack overlay tar" {
    tar --exclude="__pycache__" --exclude="*.pyc" --exclude="*.stl" -czf $OverlayTar microduck_brain duckmotion_factory scripts/colab_universal_duckmotion_v7_pi_fast.py scripts/colab_dagger_act_soccer_v4.py assets/emotions assets/worlds
}

$V7TrackPy = @'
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
    rc = subprocess.call(cmd, shell=True, cwd=cwd, env=env)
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

$DaggerTrackPy = @'
import os, subprocess, sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MUJOCO_GL"] = "egl"

tok_p = Path("/content/.hf_tok")
if tok_p.is_file():
    os.environ["HF_TOKEN"] = tok_p.read_text(encoding="utf-8").strip()

def run(cmd: str, cwd: str | None = None) -> None:
    print(f"\n>>> $ {cmd}", flush=True)
    rc = subprocess.call(cmd, shell=True, cwd=cwd, env=os.environ.copy())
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
            Invoke-ColabDetachedTrack -SessionName "duckmotion-v7" -TrackScriptPy $V7TrackPy -EnvPairs @("V7_ITERS=$V7Iters") | Out-Null
            if (-not $Detach) {
                Invoke-Checked "download v7 onnx" { & $ColabBin download -s duckmotion-v7 /content/universal_duckmotion_v7_work/universal_duckmotion_v7_pi_fast.onnx output/universal_duckmotion_v7_pi_fast.onnx }
                Invoke-Checked "download v7 audit" { & $ColabBin download -s duckmotion-v7 /content/universal_duckmotion_v7_work/v7_honest_motion_audit.json output/v7_honest_motion_audit.json }
            }
        } finally {
            if (-not $Detach) {
                & $ColabBin stop -s duckmotion-v7
            }
        }
    }

    if ($Track -in @("dagger", "both")) {
        Write-Host "`n=== Launching Track 2: DAgger + ACT Visuomotor Soccer v4 (preferred=$Gpu, $DaggerRounds rounds) ===" -ForegroundColor Yellow
        $usedGpu2 = New-ColabSessionWithFallback -SessionName "dagger-soccer-v4" -PreferredGpu $Gpu -Fallbacks $FallbackGpus
        try {
            if (Test-Path $HfTokPath) { Invoke-Checked "upload hf_tok" { & $ColabBin upload -s dagger-soccer-v4 $HfTokPath /content/.hf_tok } }
            Invoke-Checked "upload overlay" { & $ColabBin upload -s dagger-soccer-v4 $OverlayTar /content/microduck_colab_overlay.tar.gz }
            Invoke-ColabDetachedTrack -SessionName "dagger-soccer-v4" -TrackScriptPy $DaggerTrackPy -EnvPairs @("DAGGER_ROUNDS=$DaggerRounds") | Out-Null
            if (-not $Detach) {
                Invoke-Checked "download dagger onnx" { & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/headcam_act_soccer_policy_v4.onnx output/headcam_act_soccer_policy_v4.onnx }
                Invoke-Checked "download dagger summary" { & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/dagger_act_soccer_v4_summary.json output/dagger_act_soccer_v4_summary.json }
            }
        } finally {
            if (-not $Detach) {
                & $ColabBin stop -s dagger-soccer-v4
            }
        }
    }
} finally {
    if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
    if (Test-Path $HfTokPath) { Remove-Item -Force $HfTokPath }
}

if (-not $Detach) {
    Write-Host "`nAll Colab GPU runs complete! Evaluate locally with: microduck-bench --motion-audit --onnx output/universal_duckmotion_v7_pi_fast.onnx" -ForegroundColor Green
}
