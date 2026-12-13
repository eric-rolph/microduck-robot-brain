"""Launch the Live Interactive Microduck Sandbox (50 Hz MuJoCo + Duck Brain v2 + Web Cockpit).

Usage:
    python scripts/run_live_sandbox.py --port 8767
    python scripts/run_live_sandbox.py --port 8767 --mic
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.live_sandbox import LiveMicroduckSandbox, LiveSandboxServer


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Interactive Microduck Sandbox (50 Hz MuJoCo + Web Cockpit)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8767, help="HTTP port (default: 8767)")
    parser.add_argument("--mic", action="store_true", help="Enable live microphone Whisper ASR")
    parser.add_argument("--no-onnx-vision", action="store_true", help="Disable YOLO11s ONNX detector")
    parser.add_argument("--no-gguf", action="store_true", help="Disable Executive v3 GGUF loading")
    args = parser.parse_args()

    sandbox = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=not args.no_onnx_vision,
        enable_gguf=not args.no_gguf,
        enable_mic=args.mic,
    )
    # Start the physics/render loop first so the MuJoCo OpenGL context is created and used strictly on ONE thread!
    sandbox.start_background_loop()
    for _ in range(40):
        if sandbox.get_arena_jpeg() and sandbox.get_eyecam_jpeg():
            break
        time.sleep(0.05)

    server = LiveSandboxServer(sandbox, host=args.host, port=args.port)
    url = server.start()
    print(f"Microduck Live Interactive Sandbox running at {url}", flush=True)
    print(f"  Vision backend : {sandbox.vision.backend}", flush=True)
    print(f"  SLM backend    : {sandbox.executive.backend}", flush=True)
    print("  Press Ctrl+C to stop.", flush=True)

    stop = False

    def _sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig)

    try:
        while not stop:
            time.sleep(0.25)
    finally:
        server.stop()
        sandbox.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
