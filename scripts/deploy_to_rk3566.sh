#!/usr/bin/env bash
# One-command deployment script for official Pollen Robotics Microduck (Rockchip RK3566).
# Usage:
#   ./scripts/deploy_to_rk3566.sh duck@microduck.local
#   ./scripts/deploy_to_rk3566.sh --dry-run duck@microduck.local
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
BUNDLE_LOCAL="output/microduck_rk3566_bundle.tar.gz"
INT8_DET="output/rk3566_export/head_camera_detector_sim2real_s_int8.onnx"

if [ ! -f "${INT8_DET}" ]; then
  echo "[0/5] Exporting static QDQ INT8 detector + clean eyecam calibration pack for RK3566..."
  python3 scripts/export_rknn_detector.py --calib-frames 128
fi

echo "[1/5] Building SHA256-verified RK3566 bundle..."
python3 scripts/build_cm4_bundle.py --target rk3566 --include-fp32-detector --output "${BUNDLE_LOCAL}"

if [ "${DRY_RUN}" = "1" ]; then
  echo "[dry-run] Verifying local bundle SHA256 manifest integrity..."
  python3 - "${BUNDLE_LOCAL}" <<'PY'
import hashlib, json, sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as tf:
    m = json.loads(tf.extractfile("rk3566_manifest.json").read().decode("utf-8"))
    for entry in m["files"]:
        raw = tf.extractfile(entry["path"]).read()
        got = hashlib.sha256(raw).hexdigest()
        assert got == entry["sha256"], f"SHA256 mismatch on {entry['path']}"
    print(f"[dry-run] Verified {len(m['files'])} files in RK3566 bundle (SHA256 OK).")
PY
  exit 0
fi

echo "[2/5] Uploading RK3566 bundle to ${TARGET}:${REMOTE_DIR}..."
ssh "${TARGET}" "mkdir -p ${REMOTE_DIR}"
scp "${BUNDLE_LOCAL}" "${TARGET}:${REMOTE_DIR}/microduck_rk3566_bundle.tar.gz"

echo "[3/5] Verifying SHA256 manifest on target & installing Duck Brain runtime (1 GB RAM-safe)..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain
tar -xzf microduck_rk3566_bundle.tar.gz
python3 - <<'PY'
import hashlib, json, pathlib, sys
m = json.loads(pathlib.Path("rk3566_manifest.json").read_text(encoding="utf-8"))
for entry in m["files"]:
    p = pathlib.Path(entry["path"])
    if not p.is_file():
        sys.exit(f"ERROR: missing bundle file {p}")
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != entry["sha256"]:
        sys.exit(f"ERROR: SHA256 tamper/mismatch on {p} (got={got}, expected={entry['sha256']})")
print(f"[verify] Verified {len(m['files'])} extracted files against rk3566_manifest.json (SHA256 OK).")
PY
python3 -m pip install --break-system-packages -e . || python3 -m pip install -e .
EOF

echo "[4/5] Compiling C++20 robotd for ARMv8.2-A Cortex-A55 (--parallel 1 for 1 GB RAM safety) & verifying golden parity..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain
if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake not found on RK3566 target. Install cmake or cross-compile aarch64 robotd before deploying." >&2
  exit 1
fi
CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DMICRODUCK_TARGET_ARCH=rk3566)
if [ -d "/opt/onnxruntime" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/opt/onnxruntime")
fi
cmake -S . -B build "${CMAKE_ARGS[@]}"
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
ORT_SO="$(python3 -c 'import onnxruntime, pathlib; c=sorted(p for p in (pathlib.Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*") if "_providers_" not in p.name); print(c[0] if c else "")' 2>/dev/null || true)"
GOLDEN_ARGS=(--verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx)
BENCH_ARGS=(--benchmark 1000 --onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx)
if [ -n "${ORT_SO}" ]; then
  GOLDEN_ARGS+=(--ort-lib "${ORT_SO}")
  BENCH_ARGS+=(--ort-lib "${ORT_SO}")
fi
./build/robotd "${GOLDEN_ARGS[@]}"
./build/robotd "${BENCH_ARGS[@]}"
EOF

echo "[5/5] Verifying Pollen RK3566 robotd/tofd contract (safe non-actuating preflight)..."
ssh "${TARGET}" "cd ${REMOTE_DIR} && python3 scripts/check_physical_duck.py --target rk3566 --no-actuate"
echo "RK3566 deployment complete."
