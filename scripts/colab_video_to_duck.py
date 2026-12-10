"""100%-Colab Runner for Video-to-Duck: Downloads real human videos -> 3D Pose -> BVH -> Microduck BAM M6!

Runs entirely on Colab (zero local GPU/CPU load!):
  1. Installs `mediapipe`, `opencv-python-headless`, `scipy`, `mujoco`, `onnx`, `onnxruntime`
  2. Downloads both verified public human videos (`musepose_dance.mp4` + `gvhmr_tennis.mp4`)
  3. Runs `video_to_duck.py` (MediaPipe Pose Landmarker Heavy + 3D world skeleton + `dance_retarget`)
  4. Evaluates BOTH translated clips zero-shot on `universal_duckmotion_v3_5k.onnx`!
  5. Bundles BVHs, Microduck clip NPZs, 2D skeleton overlays, and BAM M6 rollout reports into
     `/content/video2duck_results.zip`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"

OUT_DIR = Path("/content/video2duck_out")
VID_DIR = Path("/content/video2duck_videos")


def run(cmd: str) -> None:
    print(f"\n>>> $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    run("pip install -q mediapipe opencv-python-headless scipy mujoco onnx onnxruntime")
    VID_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    videos = [
        ("musepose_dance.mp4", "https://raw.githubusercontent.com/TMElyralab/MusePose/main/assets/videos/dance.mp4", 0.0, 9.0),
        ("gvhmr_tennis.mp4", "https://raw.githubusercontent.com/zju3dv/GVHMR/main/docs/example_video/tennis.mp4", 0.0, 9.0),
    ]
    for fn, url, start_s, dur_s in videos:
        vp = VID_DIR / fn
        if not vp.exists():
            print(f"[colab-v2d] Downloading {fn}...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            vp.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        run(
            f"python3 /content/video_to_duck.py --video {vp} --out-dir {OUT_DIR} "
            f"--start-s {start_s} --max-duration-s {dur_s}"
        )

    zip_path = Path("/content/video2duck_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR).as_posix())
    print(f"\n=== VIDEO2DUCK COMPLETE -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
