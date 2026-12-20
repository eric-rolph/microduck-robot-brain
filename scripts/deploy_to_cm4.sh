#!/usr/bin/env bash
# One-command Raspberry Pi CM4 deployment script for physical Microduck.
# Usage:
#   ./scripts/deploy_to_cm4.sh duck@microduck.local
#   ./scripts/deploy_to_cm4.sh --dry-run duck@microduck.local
set -euo pipefail

DRY_RUN=0
TARGET="duck@microduck.local"
for arg in "$@"; do
  if [ "${arg}" = "--dry-run" ]; then
    DRY_RUN=1
  else
    TARGET="${arg}"
  fi
done

REMOTE_DIR="/home/duck/microduck-robot-brain"
BUNDLE_LOCAL="output/microduck_cm4_bundle.tar.gz"
ORT_ROOT="${ONNXRUNTIME_ROOT:-}"

echo "[1/5] Building verified CM4 deployment bundle..."
python3 scripts/build_cm4_bundle.py --output "${BUNDLE_LOCAL}"

if [ "${DRY_RUN}" = "1" ]; then
  echo "[dry-run] Verifying local CM4 bundle SHA256 manifest integrity..."
  python3 - "${BUNDLE_LOCAL}" <<'PY'
import hashlib, json, sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as tf:
    m = json.loads(tf.extractfile("cm4_manifest.json").read().decode("utf-8"))
    for entry in m["files"]:
        raw = tf.extractfile(entry["path"]).read()
        got = hashlib.sha256(raw).hexdigest()
        assert got == entry["sha256"], f"SHA256 mismatch on {entry['path']}"
    print(f"[dry-run] Verified {len(m['files'])} files in CM4 bundle (SHA256 OK).")
PY
  exit 0
fi

echo "[2/5] Uploading bundle to ${TARGET}:${REMOTE_DIR}..."
ssh "${TARGET}" "mkdir -p ${REMOTE_DIR}"
scp "${BUNDLE_LOCAL}" "${TARGET}:${REMOTE_DIR}/microduck_cm4_bundle.tar.gz"

echo "[3/5] Verifying SHA256 manifest & installing DuckBrain Python runtime and Core 3 RT systemd units on CM4..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain
tar -xzf microduck_cm4_bundle.tar.gz
python3 - <<'PY'
import hashlib, json, pathlib, sys
m = json.loads(pathlib.Path("cm4_manifest.json").read_text(encoding="utf-8"))
for entry in m["files"]:
    p = pathlib.Path(entry["path"])
    if not p.is_file():
        sys.exit(f"ERROR: missing bundle file {p}")
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != entry["sha256"]:
        sys.exit(f"ERROR: SHA256 tamper/mismatch on {p} (got={got}, expected={entry['sha256']})")
print(f"[verify] Verified {len(m['files'])} extracted files against cm4_manifest.json (SHA256 OK).")
PY
python3 -m pip install --break-system-packages -e . || python3 -m pip install -e .

sudo mkdir -p /var/log/microduck
sudo cp sysctl/99-realtime.conf /etc/sysctl.d/
sudo sysctl --system >/dev/null
sudo mkdir -p /etc/systemd/system.conf.d
sudo cp systemd/10-cpu-affinity.conf /etc/systemd/system.conf.d/
sudo cp systemd/realtime.slice /etc/systemd/system/
sudo cp systemd/robotd.service /etc/systemd/system/
sudo chmod +x scripts/shield_rt_cores.sh
sudo ./scripts/shield_rt_cores.sh || true
sudo systemctl daemon-reload
EOF

echo "[4/5] Building, unit-testing, and benchmarking C++20 robotd on CM4..."
ssh "${TARGET}" "ORT_ROOT='${ORT_ROOT}' bash -s" <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain

if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake not found on CM4 target. Install cmake before deploying C++20 robotd." >&2
  exit 1
fi

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DMICRODUCK_TARGET_ARCH=cm4)
if [ -n "${ORT_ROOT}" ] && [ -d "${ORT_ROOT}" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=${ORT_ROOT}")
elif [ -d "/opt/onnxruntime" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/opt/onnxruntime")
elif [ -d "/usr/local/onnxruntime" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/usr/local/onnxruntime")
fi

cmake -S . -B build "${CMAKE_ARGS[@]}"
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
sudo cmake --install build

ORT_SO="$(python3 -c 'import onnxruntime, pathlib; c=sorted(p for p in (pathlib.Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*") if "_providers_" not in p.name); print(c[0] if c else "")' 2>/dev/null || true)"
GOLDEN_ARGS=(--verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx)
BENCH_ARGS=(--benchmark 1000 --onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx)
if [ -n "${ORT_SO}" ]; then
  GOLDEN_ARGS+=(--ort-lib "${ORT_SO}")
  BENCH_ARGS+=(--ort-lib "${ORT_SO}")
fi
if [ -f "config/hardware_calibration.json" ]; then
  BENCH_ARGS+=(--calib "config/hardware_calibration.json")
fi

./build/robotd "${GOLDEN_ARGS[@]}"
./build/robotd "${BENCH_ARGS[@]}"
EOF

echo "[5/5] Verifying calibration and running safe non-actuating hardware pre-flight checks on CM4..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain

if [ -f "config/hardware_calibration.json" ]; then
  microduck-calibrate --verify config/hardware_calibration.json
else
  echo "  [info] No config/hardware_calibration.json found yet."
  echo "  Place Microduck flat on level ground and run:"
  echo "    microduck-calibrate --live --pose-mode stand_nominal --output config/hardware_calibration.json"
fi

python3 scripts/check_physical_duck.py --no-actuate
EOF

echo "CM4 deployment complete."
