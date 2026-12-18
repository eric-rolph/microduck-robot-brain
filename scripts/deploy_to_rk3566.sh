#!/usr/bin/env bash
# One-command deployment script for official Pollen Robotics Microduck (Rockchip RK3566).
# Usage:
#   ./scripts/deploy_to_rk3566.sh duck@microduck.local
set -euo pipefail

TARGET="${1:-duck@microduck.local}"
REMOTE_DIR="/home/duck/microduck-robot-brain"
BUNDLE_LOCAL="output/microduck_rk3566_bundle.tar.gz"
INT8_DET="output/rk3566_export/head_camera_detector_sim2real_s_int8.onnx"

if [ ! -f "${INT8_DET}" ]; then
  echo "[0/5] Exporting INT8 detector + real eyecam calibration pack for RK3566..."
  python3 scripts/export_rknn_detector.py --calib-frames 8
fi

echo "[1/5] Building SHA256-verified RK3566 bundle..."
python3 scripts/build_cm4_bundle.py --target rk3566 --output "${BUNDLE_LOCAL}"

echo "[2/5] Uploading RK3566 bundle to ${TARGET}:${REMOTE_DIR}..."
ssh "${TARGET}" "mkdir -p ${REMOTE_DIR}"
scp "${BUNDLE_LOCAL}" "${TARGET}:${REMOTE_DIR}/microduck_rk3566_bundle.tar.gz"

echo "[3/5] Installing Duck Brain runtime (1 GB RAM-safe deterministic profile)..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain
tar -xzf microduck_rk3566_bundle.tar.gz
python3 -m pip install --break-system-packages -e . || python3 -m pip install -e .
EOF

echo "[4/5] Compiling C++20 robotd for ARMv8.2-A Cortex-A55 (RK3566) and verifying ONNX golden vectors..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain
if command -v cmake >/dev/null 2>&1; then
  CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DMICRODUCK_TARGET_ARCH=rk3566)
  if [ -d "/opt/onnxruntime" ]; then
    CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/opt/onnxruntime")
  fi
  cmake -S . -B build "${CMAKE_ARGS[@]}"
  cmake --build build --parallel "$(nproc)"
  ORT_SO="$(python3 -c 'import onnxruntime, pathlib; c=sorted(p for p in (pathlib.Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*") if "_providers_" not in p.name); print(c[0] if c else "")' 2>/dev/null || true)"
  GOLDEN_ARGS=(--verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx)
  BENCH_ARGS=(--benchmark 1000 --onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx)
  if [ -n "${ORT_SO}" ]; then
    GOLDEN_ARGS+=(--ort-lib "${ORT_SO}")
    BENCH_ARGS+=(--ort-lib "${ORT_SO}")
  fi
  ./build/robotd "${GOLDEN_ARGS[@]}"
  ./build/robotd "${BENCH_ARGS[@]}"
fi
EOF

echo "[5/5] Verifying Pollen RK3566 robotd/tofd contract..."
ssh "${TARGET}" "cd ${REMOTE_DIR} && python3 scripts/check_physical_duck.py --target rk3566"
echo "RK3566 deployment complete."
