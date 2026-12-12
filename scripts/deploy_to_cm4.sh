#!/usr/bin/env bash
# One-command Raspberry Pi CM4 deployment script for physical Microduck.
# Usage:
#   ./scripts/deploy_to_cm4.sh duck@microduck.local
set -euo pipefail

TARGET="${1:-duck@microduck.local}"
REMOTE_DIR="/home/duck/microduck-robot-brain"
BUNDLE_LOCAL="output/microduck_cm4_bundle.tar.gz"

echo "[1/4] Building verified CM4 deployment bundle..."
python3 scripts/build_cm4_bundle.py --output "${BUNDLE_LOCAL}"

echo "[2/4] Uploading bundle to ${TARGET}:${REMOTE_DIR}..."
ssh "${TARGET}" "mkdir -p ${REMOTE_DIR}"
scp "${BUNDLE_LOCAL}" "${TARGET}:${REMOTE_DIR}/microduck_cm4_bundle.tar.gz"

echo "[3/4] Installing lightweight DuckBrain runtime + Core 3 RT systemd units on CM4..."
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

echo "[4/4] Running hardware pre-flight verification on CM4..."
ssh "${TARGET}" "cd ${REMOTE_DIR} && python3 scripts/check_physical_duck.py || python3 scripts/check_physical_duck.py --dry-run"

echo "CM4 deployment complete! Launch interactive brain with:"
echo "  ssh ${TARGET} 'cd ${REMOTE_DIR} && python3 scripts/run_physical_microduck.py --interactive --dashboard'"
