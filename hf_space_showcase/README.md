---
title: Microduck - Duck Brain v2 & Universal DuckMotion
emoji: 🦆
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: other
license_name: apache-2.0-code-cc-by-nc-4.0-weights
license_link: https://github.com/eric-rolph/microduck-robot-brain/blob/main/NOTICE
models:
  - eric-rolph/microduck-universal-duckmotion
short_description: Duck Brain v2 and Universal DuckMotion ONNX showcase.
---

# Microduck Interactive Showcase

Live static web showcase for **Duck Brain v2**, **Universal DuckMotion v7 (`v7_pi_fast`)**, **Hierarchical Visual-DR Visuomotor Soccer v5**, and the browser-based **Kinematic Joint Surrogate (WASM ONNX)** on 50 Hz BAM M6 MuJoCo physics.

- **Model Weights:** [eric-rolph/microduck-universal-duckmotion](https://huggingface.co/eric-rolph/microduck-universal-duckmotion)
- **Source Code:** [eric-rolph/microduck-robot-brain](https://github.com/eric-rolph/microduck-robot-brain)

## Licensing

- Web showcase code (`index.html`, `app.js`, `twin.html`, `twin.js`, `styles.css`): **Apache-2.0**
- Embedded `Universal DuckMotion` ONNX policy weights & retargeted mocap clips (derived from Bandai Namco Research & CMU mocap): **CC BY-NC 4.0 (Non-Commercial)** — see [NOTICE](https://github.com/eric-rolph/microduck-robot-brain/blob/main/NOTICE) for full third-party attribution.

## Local Preview (Video Media)

Large `.mp4` showcase files are gitignored in the GitHub source repository (`*.mp4` in `.gitignore`) and hosted directly on this Hugging Face Space. To preview the full static showcase locally with all video clips:

```bash
huggingface-cli download eric-rolph/microduck-universal-duckmotion-showcase \
  --repo-type space --include "media/*.mp4" --local-dir hf_space_showcase
python -m http.server 8000 --directory hf_space_showcase
```

> **Hardware Validation Note:** All metrics, videos, and benchmarks reflect 50 Hz BAM M6 MuJoCo simulation and C++20 HIL parity; physical Microduck hardware validation is pending unit delivery.
