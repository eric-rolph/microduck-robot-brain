"""Generate and verify cross-runtime golden vectors for Microduck ONNX policies and calibration math."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.golden_vectors import generate_golden_vectors, verify_golden_vectors_python

DEFAULT_OUT = ROOT / "tests" / "golden_vectors" / "microduck_golden_vectors.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify Microduck cross-runtime golden vectors")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Golden vectors JSON path")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing golden JSON")
    args = parser.parse_args(argv)

    if not args.verify_only:
        generate_golden_vectors(args.output)
    res = verify_golden_vectors_python(args.output)
    print(json.dumps(res, indent=2))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
