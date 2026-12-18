#!/usr/bin/env bash
# One-command Raspberry Pi CM4 deployment script for physical Microduck.
# Usage:
#   ./scripts/deploy_to_cm4.sh duck@microduck.local
#   ONNXRUNTIME_ROOT=/opt/onnxruntime ./scripts/deploy_to_cm4.sh duck@microduck.local
set -euo pipefail

TARGET="${1:-duck@microduck.local}"
REMOTE_DIR="/home/duck/microduck-robot-brain"
BUNDLE_LOCAL="output/microduck_cm4_bundle.tar.gz"
ORT_ROOT="${ONNXRUNTIME_ROOT:-}"

echo "[1/5] Building verified CM4 deployment bundle..."
python3 scripts/build_cm4_bundle.py --output "${BUNDLE_LOCAL}"

echo "[2/5] Uploading bundle to ${TARGET}:${REMOTE_DIR}..."
ssh "${TARGET}" "mkdir -p ${REMOTE_DIR}"
scp "${BUNDLE_LOCAL}" "${TARGET}:${REMOTE_DIR}/microduck_cm4_bundle.tar.gz"

echo "[3/5] Installing DuckBrain Python runtime and Core 3 RT systemd units on CM4..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain
tar -xzf microduck_cm4_bundle.tar.gz
python3 -m pip install --break-system-packages -e . || python3 -m pip install -e .

sudo cp sysctl/99-realtime.conf /etc/sysctl.d/
sudo sysctl --system >/dev/null
sudo mkdir -p /etc/systemd/system.conf.d
sudo cp systemd/10-cpu-affinity.conf /etc/systemd/system.conf.d/
sudo cp systemd/realtime.slice /etc/systemd/system/
sudo cp systemd/robotd.service /etc/systemd/system/
sudo chmod +x scripts/shield_rt_cores.sh
sudo systemctl daemon-reload
EOF

echo "[4/5] Building and benchmarking C++20 robotd on CM4..."
ssh "${TARGET}" "ORT_ROOT='${ORT_ROOT}' bash -s" <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain

if ! command -v cmake >/dev/null 2>&1; then
  echo "  [warn] cmake not found on CM4; skipping native C++20 robotd build."
  exit 0
fi

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release)
if [ -n "${ORT_ROOT}" ] && [ -d "${ORT_ROOT}" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=${ORT_ROOT}")
elif [ -d "/opt/onnxruntime" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/opt/onnxruntime")
elif [ -d "/usr/local/onnxruntime" ]; then
  CMAKE_ARGS+=("-DONNXRUNTIME_ROOT=/usr/local/onnxruntime")
fi

cmake -S . -B build "${CMAKE_ARGS[@]}"
cmake --build build --parallel "$(nproc)"
sudo cmake --install build

ORT_SO="$(python3 -c 'import onnxruntime, pathlib; c=sorted(p for p in (pathlib.Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*") if "_providers_" not in p.name); print(c[0] if c else "")' 2>/dev/null || true)"
GOLDEN_ARGS=(--verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx)
BENCH_ARGS=(--benchmark 1000)
POLICY_ONNX="models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx"
if [ ! -f "${POLICY_ONNX}" ]; then
  POLICY_ONNX="models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx"
fi
if [ -f "${POLICY_ONNX}" ]; then
  BENCH_ARGS+=(--onnx "${POLICY_ONNX}")
fi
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

echo "[5/5] Verifying calibration and running hardware pre-flight checks on CM4..."
ssh "${TARGET}" bash -s <<'EOF'
set -euo pipefail
cd /home/duck/microduck-robot-brain

if [ -f "config/hardware_calibration.json" ]; then
  microduck-calibrate --verify config/hardware_calibration.json
else
  echo "  [info] No config/hardware_calibration.json found yet."
  echo "  Place Microduck flat on level ground and run:"
  echo "    microduck-calibrate --live --output config/hardware_calibration.json"
fi

python3 scripts/check_physical_duck.py
EOF

echo "CM4 deployment complete. Launch interactive brain on the robot with:"
echo "  ssh ${TARGET} 'cd ${REMOTE_DIR} && python3 scripts/run_physical_microduck.py --interactive --dashboard'"
