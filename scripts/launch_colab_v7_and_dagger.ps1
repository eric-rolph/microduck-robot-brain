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
    auto-upload to `eric-rolph/microduck-v4-checkpoints`).

Run in your PowerShell terminal (where `colab` can write to ~/.config/colab-cli):
    .\scripts\launch_colab_v7_and_dagger.ps1 -Track both -Gpu T4
    .\scripts\launch_colab_v7_and_dagger.ps1 -Track both -Gpu L4
#>
param(
    [ValidateSet("v7", "dagger", "soccer_v5", "yolo_rknn", "both")]
    [string]$Track = "both",
    [ValidateSet("L4", "A100", "T4", "G4", "H100")]
    [string]$Gpu = "L4",
    [string[]]$FallbackGpus = @("A100", "L4", "G4", "T4"),
    [int]$V7Iters = 2400,
    [int]$DistillSteps = 3000,
    [int]$StageIters = 150,
    [int]$Seed = 77,
    [string]$CkptPrefix = "v7_r22_sim2real",
    [string]$InitFromPrefix = "",
    [string]$BcInitFromPrefix = "",
    [string]$V7SessionName = "duckmotion-v7",
    [switch]$StatelessAblation,
    [switch]$TrueStateless126,
    [switch]$SpacetimeBspline,
    [int]$SpacetimeWorkers = 0,
    [switch]$ReuseSession,
    [int]$DaggerRounds = 6,
    [int]$SoccerEpisodesPerRound = 30,
    [string]$SoccerInitFromHf = "",
    [string]$SoccerHfSubdir = "dagger_act_soccer_v5",
    [int]$YoloEpochs = 45,
    [int]$PollSeconds = 15,
    [switch]$Detach
)

$ErrorActionPreference = "Stop"
$FallbackGpus = @($FallbackGpus | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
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

function Backup-ColabSessionEntry {
    param([string]$SessionName)
    $src = Join-Path $env:USERPROFILE ".config\colab-cli\sessions.json"
    if (Test-Path $src) {
        $bak = Join-Path $env:TEMP "colab_session_backup_${SessionName}.json"
        Copy-Item -Force $src $bak -ErrorAction SilentlyContinue
    }
}

function Restore-ColabSessionEntryIfPruned {
    param([string]$SessionName)
    $src = Join-Path $env:USERPROFILE ".config\colab-cli\sessions.json"
    $bak = Join-Path $env:TEMP "colab_session_backup_${SessionName}.json"
    if (-not (Test-Path $bak)) { return }
    try {
        $curTxt = if (Test-Path $src) { Get-Content $src -Raw -ErrorAction SilentlyContinue } else { "{}" }
        if ($curTxt -and ($curTxt -match [regex]::Escape("`"$SessionName`""))) { return }
        Copy-Item -Force $bak $src -ErrorAction SilentlyContinue
        Write-Host "[launcher] Restored pruned local session entry for '$SessionName' from backup." -ForegroundColor DarkYellow
    } catch {}
}

function New-ColabSessionWithFallback {
    param([string]$SessionName, [string]$PreferredGpu, [string[]]$Fallbacks)
    # Clean up any stale stopped/orphaned session with the same name first
    try { & $ColabBin stop -s $SessionName 2>$null | Out-Null } catch {}
    $order = @($PreferredGpu) + ($Fallbacks | Where-Object { $_ -ne $PreferredGpu })
    foreach ($g in $order) {
        Write-Host "[launcher] Requesting Colab session '$SessionName' on GPU $g..." -ForegroundColor Cyan
        $argsNew = @("new", "-s", $SessionName, "--gpu", $g)
        if ($g -eq "A100") { $argsNew += "--high-mem" }
        $outF = Join-Path $env:TEMP ("colab_new_out_" + [guid]::NewGuid().ToString("N") + ".txt")
        $errF = Join-Path $env:TEMP ("colab_new_err_" + [guid]::NewGuid().ToString("N") + ".txt")
        $ec = 1
        try {
            $p = Start-Process -FilePath $ColabBin -ArgumentList $argsNew -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError $errF
            $null = $p.Handle
            if ($p.WaitForExit(110000)) {
                $ec = $p.ExitCode
            } else {
                Write-Host "[launcher] Allocation on $g timed out after 75 s; cancelling and trying next fallback..." -ForegroundColor DarkYellow
                try { $p.Kill(); $p.WaitForExit(3000) | Out-Null } catch {}
                try { & $ColabBin stop -s $SessionName 2>$null | Out-Null } catch {}
                $ec = 124
            }
            foreach ($f in @($outF, $errF)) {
                if (Test-Path $f) {
                    $t = Get-Content $f -Raw -ErrorAction SilentlyContinue
                    if ($t) { Write-Host $t.TrimEnd() }
                }
            }
        } finally {
            Remove-Item -Force $outF, $errF -ErrorAction SilentlyContinue
        }
        if ($ec -eq 0) {
            Backup-ColabSessionEntry -SessionName $SessionName
            Write-Host "[launcher] Allocated '$SessionName' on $g!" -ForegroundColor Green
            return $g
        }
        Write-Host "[launcher] GPU $g unavailable (exit=$ec); trying next fallback..." -ForegroundColor DarkYellow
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
            Restore-ColabSessionEntryIfPruned -SessionName $SessionName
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
                $null = $proc.Handle
                $exited = $proc.WaitForExit(($TimeoutSec + 15) * 1000)
                if (-not $exited) {
                    try { $proc.Kill(); $proc.WaitForExit(3000) | Out-Null } catch {}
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
                try { $proc.Dispose() } catch {}
                if (Test-Path $outFile) { Remove-Item -Force $outFile -ErrorAction SilentlyContinue }
                if (Test-Path $errFile) { Remove-Item -Force $errFile -ErrorAction SilentlyContinue }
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
rc_str = exit_p.read_text().strip() if exit_p.is_file() else ""
if log_p.is_file():
    data = log_p.read_bytes()
    total_len = len(data)
    if rc_str != "" and total_len > off:
        # Process finished: always deliver the tail (up to 32 KiB) so final logs/tracebacks are never cut off!
        tail_start = max(off, total_len - 32768)
        chunk = data[tail_start:total_len].decode("utf-8", errors="replace")
        new_off = total_len
    elif total_len > off:
        slice_bytes = data[off:min(total_len, off + 32768)]
        new_off = off + len(slice_bytes)
        chunk = slice_bytes.decode("utf-8", errors="replace")

alive = False
if pid_p.is_file():
    try:
        os.kill(int(pid_p.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False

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
$SafeSessTag = ($V7SessionName -replace '[^a-zA-Z0-9_-]', '_')
$HfTokPath = Join-Path $env:TEMP "microduck_hf_tok_${SafeSessTag}.txt"
$HfTok = python -c "from huggingface_hub import get_token; print(get_token() or '')"
if ($HfTok) { Write-Utf8NoBom -Path $HfTokPath -Text $HfTok.Trim() }

# Pack a compact session-unique source overlay archive (~790 KiB) so parallel Colab launchers
# never race on temp files and EVERY local sibling module is synced identically to Colab.
$OverlayTar = Join-Path $env:TEMP "microduck_colab_overlay_${SafeSessTag}.tar.gz"
if (Test-Path $OverlayTar) { Remove-Item -Force $OverlayTar }
Invoke-Checked "pack overlay tar" {
    tar --exclude="__pycache__" --exclude="*.pyc" --exclude="*.stl" -czf $OverlayTar microduck_brain duckmotion_factory scripts/colab_universal_duckmotion_v7_pi_fast.py scripts/compare_v7_candidates.py scripts/run_v7_panel_benchmark.py scripts/colab_dagger_act_soccer_v4.py scripts/colab_dagger_act_soccer_v5.py scripts/colab_train_multiclass_yolo11n_rknn.py scripts/compile_and_eval_rknn_rk3566.py assets/emotions assets/worlds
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
run("uv pip install --python .venv/bin/python -q onnx 'onnxruntime==1.30.0' onnxscript huggingface_hub scipy", cwd="/content/microduck_rl")
iters = os.environ.get("V7_ITERS", "800")
ckpt_prefix = os.environ.get("V7_CKPT_PREFIX", "v7_r20_sim2real")
distill_steps = os.environ.get("V7_DISTILL_STEPS", "3000")
stage_iters = os.environ.get("V7_STAGE_ITERS", "150")
seed = os.environ.get("V7_SEED", "77")
init_pfx = os.environ.get("V7_INIT_FROM_PREFIX", "").strip()
init_flag = f" --init-from-prefix {init_pfx}" if init_pfx else ""
bc_init_pfx = os.environ.get("V7_BC_INIT_FROM_PREFIX", "").strip()
bc_init_flag = f" --bc-init-from-prefix {bc_init_pfx}" if bc_init_pfx else ""
stateless_flag = " --stateless-ablation" if os.environ.get("V7_STATELESS_ABLATION", "0").strip() == "1" else ""
true126_flag = " --true-stateless-126" if os.environ.get("V7_TRUE_STATELESS_126", "0").strip() == "1" else ""
st_flag = " --spacetime-bspline" if os.environ.get("V7_SPACETIME_BSPLINE", "0").strip() == "1" else ""
st_workers = os.environ.get("V7_SPACETIME_WORKERS", "0").strip()
st_workers_flag = f" --spacetime-workers {st_workers}" if st_workers and st_workers != "0" else ""
run(f"PYTHONPATH=/content/repo:/content/microduck_rl .venv/bin/python /content/repo/scripts/colab_universal_duckmotion_v7_pi_fast.py --iters {iters} --stage-iters {stage_iters} --distill-steps {distill_steps} --seed {seed} --ckpt-prefix {ckpt_prefix}{init_flag}{bc_init_flag}{stateless_flag}{true126_flag}{st_flag}{st_workers_flag}", cwd="/content/microduck_rl")
'@

$DaggerTrackPy = @'
import os, subprocess, sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MUJOCO_GL"] = "egl"
# Register NVIDIA hardware EGL ICD on Colab so MuJoCo uses GPU EGL instead of 38x slower CPU Mesa llvmpipe!
nv_egl = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
if nv_egl.is_file():
    egl_dir = Path("/usr/share/glvnd/egl_vendor.d")
    egl_dir.mkdir(parents=True, exist_ok=True)
    (egl_dir / "10_nvidia.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
        encoding="utf-8",
    )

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
run("pip install -q 'mujoco==3.13.0' scipy onnx 'onnxruntime==1.30.0' onnxscript pillow huggingface_hub supervision trackers opencv-python-headless && pip install -q --no-deps -e /content/repo", cwd="/content/repo")
rounds = os.environ.get("DAGGER_ROUNDS", "5")
run(f"python3 scripts/colab_dagger_act_soccer_v4.py --rounds {rounds} --upload-hf", cwd="/content/repo")
'@

$SoccerV5TrackPy = @'
import os, subprocess, sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MUJOCO_GL"] = "egl"
nv_egl = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
if nv_egl.is_file():
    egl_dir = Path("/usr/share/glvnd/egl_vendor.d")
    egl_dir.mkdir(parents=True, exist_ok=True)
    (egl_dir / "10_nvidia.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
        encoding="utf-8",
    )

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
run("pip install -q 'mujoco==3.13.0' scipy onnx 'onnxruntime==1.30.0' onnxscript pillow huggingface_hub supervision trackers opencv-python-headless && pip install -q --no-deps -e /content/repo", cwd="/content/repo")
rounds = os.environ.get("DAGGER_ROUNDS", "6")
eps = os.environ.get("SOCCER_EPS_PER_ROUND", "30")
init_hf = os.environ.get("SOCCER_INIT_FROM_HF", "").strip()
init_flag = f" --init-from-hf {init_hf}" if init_hf else ""
hf_subdir = os.environ.get("SOCCER_HF_SUBDIR", "dagger_act_soccer_v5").strip() or "dagger_act_soccer_v5"
run(f"python3 scripts/colab_dagger_act_soccer_v5.py --out-dir output/dagger_act_soccer_v5 --rounds {rounds} --episodes-per-round {eps} --eval-episodes 30 --ood-episodes 10{init_flag} --hf-subdir {hf_subdir} --upload-hf", cwd="/content/repo")
'@

$YoloRknnTrackPy = @'
import os, subprocess, sys
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MUJOCO_GL"] = "egl"
nv_egl = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
if nv_egl.is_file():
    egl_dir = Path("/usr/share/glvnd/egl_vendor.d")
    egl_dir.mkdir(parents=True, exist_ok=True)
    (egl_dir / "10_nvidia.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
        encoding="utf-8",
    )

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
run("pip install -q 'mujoco==3.13.0' scipy onnx 'onnxruntime==1.30.0' onnxscript pillow huggingface_hub supervision trackers opencv-python-headless ultralytics && pip install -q --no-deps -e /content/repo", cwd="/content/repo")
epochs = os.environ.get("YOLO_EPOCHS", "45")
run(f"python3 scripts/colab_train_multiclass_yolo11n_rknn.py --out-dir output/rk3566_detector_v2 --train-frames 2400 --val-frames 400 --calib-frames 128 --epochs {epochs} --skip-rknn", cwd="/content/repo")
# Compile REAL RK3566 .rknn + run RKNN NPU simulator mAP50-95 in an isolated Python 3.10 venv (zero numpy/onnx conflict!)
rknn_setup = (
    "which uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh; "
    "export PATH=\"$HOME/.local/bin:/usr/local/bin:$PATH\"; "
    "uv venv --python 3.10 /content/rknn_env && "
    "uv pip install --python /content/rknn_env/bin/python 'setuptools<71' 'numpy<2' pillow 'onnx==1.16.1' rknn-toolkit2 && "
    "/content/rknn_env/bin/python scripts/compile_and_eval_rknn_rk3566.py --out-dir output/rk3566_detector_v2 --max-eval-frames 400"
)
rc_rknn = subprocess.call(rknn_setup, shell=True, cwd="/content/repo")
print(f"[track-c] Isolated RKNN compile+sim exit={rc_rknn}", flush=True)
# Upload ALL artifacts (including real .rknn and updated rk3566_detector_manifest.json) to HF!
upload_py = """
import os
from pathlib import Path
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN") or (Path("/content/.hf_tok").read_text().strip() if Path("/content/.hf_tok").is_file() else "")
if tok:
    api = HfApi(token=tok)
    out = Path("/content/repo/output/rk3566_detector_v2")
    for fn in ("head_camera_detector_v2_320.onnx", "head_camera_detector_v2_320_int8.onnx", "convert_to_rknn_rk3566.py", "calib_images.txt", "rk3566_detector_manifest.json", "head_camera_detector_v2_rk3566_int8.rknn"):
        p = out / fn
        if p.is_file():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"rk3566_detector_v2/{fn}", repo_id="eric-rolph/microduck-v4-checkpoints", repo_type="model")
    print("[track-c] Uploaded full detector v2 + RKNN bundle to eric-rolph/microduck-v4-checkpoints/rk3566_detector_v2/", flush=True)
"""
subprocess.call([sys.executable, "-c", upload_py], cwd="/content/repo")
'@

try {
    if ($Track -in @("v7", "both")) {
        Write-Host "`n=== Launching Track 1: Universal DuckMotion $CkptPrefix (session=$V7SessionName, preferred=$Gpu, $V7Iters iters, stateless=$StatelessAblation, reuse=$ReuseSession) ===" -ForegroundColor Yellow
        if (-not $ReuseSession) {
            $usedGpu = New-ColabSessionWithFallback -SessionName $V7SessionName -PreferredGpu $Gpu -Fallbacks $FallbackGpus
        } else {
            Write-Host "[launcher] Reusing warm Colab session '$V7SessionName'..." -ForegroundColor Green
        }
        try {
            if (Test-Path $HfTokPath) { Invoke-Checked "upload hf_tok" { & $ColabBin upload -s $V7SessionName $HfTokPath /content/.hf_tok } }
            Invoke-Checked "upload overlay" { & $ColabBin upload -s $V7SessionName $OverlayTar /content/microduck_colab_overlay.tar.gz }
            $v7Envs = @(
                "V7_ITERS=$V7Iters",
                "V7_CKPT_PREFIX=$CkptPrefix",
                "V7_DISTILL_STEPS=$DistillSteps",
                "V7_STAGE_ITERS=$StageIters",
                "V7_SEED=$Seed",
                "V7_INIT_FROM_PREFIX=$InitFromPrefix",
                "V7_BC_INIT_FROM_PREFIX=$BcInitFromPrefix",
                "V7_STATELESS_ABLATION=$(if ($StatelessAblation) { '1' } else { '0' })",
                "V7_TRUE_STATELESS_126=$(if ($TrueStateless126) { '1' } else { '0' })",
                "V7_SPACETIME_BSPLINE=$(if ($SpacetimeBspline) { '1' } else { '0' })",
                "V7_SPACETIME_WORKERS=$SpacetimeWorkers"
            )
            Invoke-ColabDetachedTrack -SessionName $V7SessionName -TrackScriptPy $V7TrackPy -EnvPairs $v7Envs | Out-Null
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName $V7SessionName
                $isAbl = ($StatelessAblation -or $TrueStateless126)
                $outDir = "output/$CkptPrefix"
                New-Item -ItemType Directory -Force -Path $outDir | Out-Null
                $outOnnx = if ($isAbl) { "output/${CkptPrefix}.onnx" } else { "$outDir/universal_duckmotion_v7_pi_fast.onnx" }
                $outAudit = if ($isAbl) { "output/${CkptPrefix}_audit.json" } else { "$outDir/v7_honest_motion_audit.json" }
                Invoke-Checked "download v7 onnx" { & $ColabBin download -s $V7SessionName /content/universal_duckmotion_v7_work/universal_duckmotion_v7_pi_fast.onnx $outOnnx }
                if (-not $isAbl) {
                    try { & $ColabBin download -s $V7SessionName /content/universal_duckmotion_v7_work/universal_duckmotion_v7_teacher.onnx "$outDir/universal_duckmotion_v7_teacher.onnx" } catch {}
                }
                Invoke-Checked "download v7 audit" { & $ColabBin download -s $V7SessionName /content/universal_duckmotion_v7_work/v7_honest_motion_audit.json $outAudit }
                try { & $ColabBin download -s $V7SessionName /content/universal_duckmotion_v7_work/v7_honest_motion_audit_spacetime.json "$outDir/v7_honest_motion_audit_spacetime.json" } catch {}
                try { & $ColabBin download -s $V7SessionName /content/universal_duckmotion_v7_work/v7_stress_suite_slew024.json "$outDir/v7_stress_suite_slew024.json" } catch {}
            }
        } finally {
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName $V7SessionName
                & $ColabBin stop -s $V7SessionName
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
                Restore-ColabSessionEntryIfPruned -SessionName "dagger-soccer-v4"
                Invoke-Checked "download dagger onnx" { & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/headcam_act_soccer_policy_v4.onnx output/headcam_act_soccer_policy_v4.onnx }
                Invoke-Checked "download dagger summary" { & $ColabBin download -s dagger-soccer-v4 /content/repo/output/dagger_soccer_v4/dagger_act_soccer_v4_summary.json output/dagger_act_soccer_v4_summary.json }
            }
        } finally {
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName "dagger-soccer-v4"
                & $ColabBin stop -s dagger-soccer-v4
            }
        }
    }

    if ($Track -eq "soccer_v5") {
        $sessName = if ($V7SessionName -and $V7SessionName -ne "duckmotion-v7") { $V7SessionName } else { "soccer-v5" }
        Write-Host "`n=== Launching Track B: Hierarchical Visual-DR Soccer v5 (session=$sessName, preferred=$Gpu, $DaggerRounds rounds x $SoccerEpisodesPerRound eps) ===" -ForegroundColor Yellow
        if (-not $ReuseSession) {
            $usedGpuS = New-ColabSessionWithFallback -SessionName $sessName -PreferredGpu $Gpu -Fallbacks $FallbackGpus
        }
        try {
            if (Test-Path $HfTokPath) { Invoke-Checked "upload hf_tok" { & $ColabBin upload -s $sessName $HfTokPath /content/.hf_tok } }
            Invoke-Checked "upload overlay" { & $ColabBin upload -s $sessName $OverlayTar /content/microduck_colab_overlay.tar.gz }
            $soccerEnvs = @("DAGGER_ROUNDS=$DaggerRounds", "SOCCER_EPS_PER_ROUND=$SoccerEpisodesPerRound", "SOCCER_HF_SUBDIR=$SoccerHfSubdir")
            if ($SoccerInitFromHf) { $soccerEnvs += "SOCCER_INIT_FROM_HF=$SoccerInitFromHf" }
            Invoke-ColabDetachedTrack -SessionName $sessName -TrackScriptPy $SoccerV5TrackPy -EnvPairs $soccerEnvs | Out-Null
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName $sessName
                New-Item -ItemType Directory -Force -Path "models/colab_distilled/dagger_act_soccer_v5" | Out-Null
                Invoke-Checked "download soccer_v5 onnx" { & $ColabBin download -s $sessName /content/repo/output/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx }
                Invoke-Checked "download soccer_v5 summary" { & $ColabBin download -s $sessName /content/repo/output/dagger_act_soccer_v5/dagger_act_soccer_v5_summary.json models/colab_distilled/dagger_act_soccer_v5/dagger_act_soccer_v5_summary.json }
            }
        } finally {
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName $sessName
                & $ColabBin stop -s $sessName
            }
        }
    }

    if ($Track -eq "yolo_rknn") {
        $sessName = if ($V7SessionName -and $V7SessionName -ne "duckmotion-v7") { $V7SessionName } else { "yolo11n-rknn" }
        Write-Host "`n=== Launching Track C: Multi-Class YOLO11n 320x320 + Static INT8 + Real RK3566 RKNN (session=$sessName, preferred=$Gpu, $YoloEpochs epochs) ===" -ForegroundColor Yellow
        if (-not $ReuseSession) {
            $usedGpuY = New-ColabSessionWithFallback -SessionName $sessName -PreferredGpu $Gpu -Fallbacks $FallbackGpus
        }
        try {
            if (Test-Path $HfTokPath) { Invoke-Checked "upload hf_tok" { & $ColabBin upload -s $sessName $HfTokPath /content/.hf_tok } }
            Invoke-Checked "upload overlay" { & $ColabBin upload -s $sessName $OverlayTar /content/microduck_colab_overlay.tar.gz }
            Invoke-ColabDetachedTrack -SessionName $sessName -TrackScriptPy $YoloRknnTrackPy -EnvPairs @("YOLO_EPOCHS=$YoloEpochs") | Out-Null
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName $sessName
                New-Item -ItemType Directory -Force -Path "models/rk3566_detector_v2" | Out-Null
                New-Item -ItemType Directory -Force -Path "output/rk3566_export" | Out-Null
                Invoke-Checked "download yolo fp32 onnx" { & $ColabBin download -s $sessName /content/repo/output/rk3566_detector_v2/head_camera_detector_v2_320.onnx models/rk3566_detector_v2/head_camera_detector_v2_320.onnx }
                Invoke-Checked "download yolo int8 onnx" { & $ColabBin download -s $sessName /content/repo/output/rk3566_detector_v2/head_camera_detector_v2_320_int8.onnx models/rk3566_detector_v2/head_camera_detector_v2_320_int8.onnx }
                Invoke-Checked "download yolo summary" { & $ColabBin download -s $sessName /content/repo/output/rk3566_detector_v2/rk3566_detector_manifest.json models/rk3566_detector_v2/rk3566_detector_manifest.json }
                try { & $ColabBin download -s $sessName /content/repo/output/rk3566_detector_v2/convert_to_rknn_rk3566.py models/rk3566_detector_v2/convert_to_rknn_rk3566.py } catch {}
                try { & $ColabBin download -s $sessName /content/repo/output/rk3566_detector_v2/calib_images.txt models/rk3566_detector_v2/calib_images.txt } catch {}
                try { & $ColabBin download -s $sessName /content/repo/output/rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn models/rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn } catch {}
                Copy-Item -Force models/rk3566_detector_v2/* output/rk3566_export/ -ErrorAction SilentlyContinue
            }
        } finally {
            if (-not $Detach) {
                Restore-ColabSessionEntryIfPruned -SessionName $sessName
                & $ColabBin stop -s $sessName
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
