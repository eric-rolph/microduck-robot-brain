#!/usr/bin/env bash
# One-command deployment script for official Pollen Robotics Microduck (Rockchip RK3566).
# Usage:
#   ./scripts/deploy_to_rk3566.sh duck@microduck.local
#   ./scripts/deploy_to_rk3566.sh --dry-run duck@microduck.local
#   ./scripts/deploy_to_rk3566.sh --bundle dist/microduck-rk3566-bundle.tar.gz duck@microduck.local
#   ./scripts/deploy_to_rk3566.sh --dry-run --bundle dist/microduck-rk3566-bundle.tar.gz duck@microduck.local
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=0
BUNDLE_PATH=""
TARGET="duck@microduck.local"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --bundle)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "ERROR: --bundle requires a path to a .tar.gz bundle." >&2
        exit 2
      fi
      BUNDLE_PATH="$2"
      shift 2
      ;;
    --bundle=*)
      BUNDLE_PATH="${1#--bundle=}"
      if [ -z "${BUNDLE_PATH}" ]; then
        echo "ERROR: --bundle requires a non-empty path." >&2
        exit 2
      fi
      shift
      ;;
    -h|--help)
      echo "Usage:"
      echo "  $0 [duck@microduck.local]"
      echo "  $0 --dry-run [duck@microduck.local]"
      echo "  $0 --bundle <path/to/microduck-rk3566-bundle.tar.gz> [--dry-run] [duck@microduck.local]"
      exit 0
      ;;
    *)
      TARGET="$1"
      shift
      ;;
  esac
done

REMOTE_DIR="/home/duck/microduck-robot-brain"

if [ -n "${BUNDLE_PATH}" ]; then
  if [ ! -f "${BUNDLE_PATH}" ]; then
    echo "ERROR: RK3566 bundle not found: ${BUNDLE_PATH}" >&2
    exit 1
  fi

  PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
  if [ -z "${PYTHON_BIN}" ]; then
    echo "ERROR: python3 (or python) is required to verify bundle SHA-256 locally." >&2
    exit 1
  fi

  echo "[1/3] Verifying prebuilt RK3566 bundle SHA-256 integrity locally..."
  if [ -f "${SCRIPT_DIR}/package_rk3566_bundle.py" ]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/package_rk3566_bundle.py" --verify-bundle "${BUNDLE_PATH}"
  else
    "${PYTHON_BIN}" - "${BUNDLE_PATH}" <<'PY'
import hashlib, json, sys, tarfile
with tarfile.open(sys.argv[1], "r:gz") as tf:
    member = None
    for name in ("bundle_manifest.json", "rk3566_manifest.json"):
        try:
            member = tf.extractfile(name)
            if member is not None:
                break
        except KeyError:
            continue
    if member is None:
        sys.exit("ERROR: missing bundle_manifest.json inside bundle")
    m = json.loads(member.read().decode("utf-8"))
    for entry in m["files"]:
        raw = tf.extractfile(entry["path"]).read()
        if len(raw) != entry["bytes"]:
            sys.exit(f"ERROR: byte length mismatch on {entry['path']}")
        got = hashlib.sha256(raw).hexdigest()
        if got != entry["sha256"]:
            sys.exit(f"ERROR: SHA256 mismatch on {entry['path']}")
    print(f"[verify] Verified {len(m['files'])} files in RK3566 bundle (SHA256 OK).")
PY
  fi

  BUNDLE_SHA256="$("${PYTHON_BIN}" - "${BUNDLE_PATH}" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fh:
    for chunk in iter(lambda: fh.read(65536), b""):
        h.update(chunk)
print(h.hexdigest())
PY
)"
  BUNDLE_BASENAME="$(basename "${BUNDLE_PATH}")"
  echo "[1/3] Bundle archive SHA-256: ${BUNDLE_SHA256}"

  if [ "${DRY_RUN}" = "1" ]; then
    echo "[dry-run] Prebuilt RK3566 bundle verified locally (${BUNDLE_PATH}). Skipping upload to ${TARGET}."
    exit 0
  fi

  echo "[2/3] Uploading prebuilt RK3566 bundle to ${TARGET}:${REMOTE_DIR}/${BUNDLE_BASENAME}..."
  ssh "${TARGET}" "mkdir -p '${REMOTE_DIR}'"
  scp "${BUNDLE_PATH}" "${TARGET}:${REMOTE_DIR}/${BUNDLE_BASENAME}"

  echo "[3/3] Verifying transferred tarball & unpacking cleanly on ${TARGET}..."
  ssh "${TARGET}" bash -s -- "${REMOTE_DIR}" "${BUNDLE_BASENAME}" "${BUNDLE_SHA256}" <<'EOF'
set -euo pipefail
REMOTE_DIR="$1"
BUNDLE_BASENAME="$2"
EXPECTED_SHA256="$3"
cd "${REMOTE_DIR}"
python3 - "${BUNDLE_BASENAME}" "${EXPECTED_SHA256}" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as fh:
    for chunk in iter(lambda: fh.read(65536), b""):
        h.update(chunk)
got = h.hexdigest()
if got != sys.argv[2]:
    sys.exit(f"ERROR: uploaded bundle SHA256 mismatch (got={got}, expected={sys.argv[2]})")
print(f"[verify] Transferred archive SHA256 OK ({got[:16]}...).")
PY
tar -xzf "${BUNDLE_BASENAME}"
python3 - <<'PY'
import hashlib, json, pathlib, sys
manifest_path = pathlib.Path("bundle_manifest.json")
if not manifest_path.is_file():
    manifest_path = pathlib.Path("rk3566_manifest.json")
if not manifest_path.is_file():
    sys.exit("ERROR: missing bundle_manifest.json after extraction")
m = json.loads(manifest_path.read_text(encoding="utf-8"))
for entry in m["files"]:
    p = pathlib.Path(entry["path"])
    if not p.is_file():
        sys.exit(f"ERROR: missing extracted bundle file {p}")
    raw = p.read_bytes()
    if len(raw) != entry["bytes"]:
        sys.exit(f"ERROR: byte length mismatch on {p} (got={len(raw)}, expected={entry['bytes']})")
    got = hashlib.sha256(raw).hexdigest()
    if got != entry["sha256"]:
        sys.exit(f"ERROR: SHA256 mismatch on {p} (got={got}, expected={entry['sha256']})")
print(f"[verify] Verified {len(m['files'])} extracted files against {manifest_path.name} (SHA256 OK).")
PY
if [ -f "bin/robotd" ]; then
  chmod +x bin/robotd
fi
if [ -f "bin/bt_bridge_node" ]; then
  chmod +x bin/bt_bridge_node
fi
if [ -x "bin/robotd" ]; then
  ./bin/robotd --preflight --transport synthetic
  if [ -f "tests/golden_vectors/microduck_golden_vectors.json" ]; then
    ORT_SO="$(python3 -c 'import onnxruntime, pathlib; c=sorted(p for p in (pathlib.Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so*") if "_providers_" not in p.name); print(c[0] if c else "")' 2>/dev/null || true)"
    if [ -n "${ORT_SO}" ]; then
      ./bin/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx --ort-lib "${ORT_SO}"
    else
      echo "[warn] onnxruntime shared library not found; skipping --verify-golden in bundle deploy." >&2
    fi
  fi
fi
echo "[rt-check] ulimit -l: $(ulimit -l || true) | serial: $(ls /dev/ttyAMA* /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | tr '\n' ' ' || echo none)"
EOF
  echo "RK3566 fast-path bundle deployment complete."
  exit 0
fi

BUNDLE_LOCAL="output/microduck_rk3566_bundle.tar.gz"
V2_DET_DIR="models/rk3566_detector_v2"
V2_INT8_DET="${V2_DET_DIR}/head_camera_detector_v2_320_int8.onnx"
V2_RKNN_DET="${V2_DET_DIR}/head_camera_detector_v2_rk3566_int8.rknn"
LEGACY_INT8_DET="output/rk3566_export/head_camera_detector_sim2real_s_int8.onnx"

if [ -f "${V2_INT8_DET}" ] || [ -f "${V2_RKNN_DET}" ]; then
  echo "[0/5] Staging RK3566 v2 multi-class detector artifacts into output/rk3566_export/..."
  mkdir -p output/rk3566_export
  cp -f "${V2_DET_DIR}"/* output/rk3566_export/
elif [ ! -f "${LEGACY_INT8_DET}" ]; then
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
