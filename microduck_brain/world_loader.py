"""Custom Procedural & `.obj` World Loader compatible with `suvadityamuk/microduck-duck-worlds`.

Discovers custom world folders containing either:
  - A `world.json` declarative arena descriptor, OR
  - A `meshes/*.obj` directory (including multi-object `o`/`g` Blender `.obj` exports).

Computes exact per-object axis-aligned bounding boxes, protects a 0.34 m robot spawn bubble,
enforces safe path containment for web API requests, and outputs both MuJoCo static obstacles
and exact `obstacle_footprints_2d` polygons for Microduck's Bayesian 2D occupancy map & A* planner.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORLDS_DIR = ROOT / "assets" / "worlds"


@dataclass
class MeshObstacleBox:
    name: str
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float
    rgba: tuple[float, float, float, float]


def parse_obj_group_aabbs(obj_path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Parse per-`o`/`g` object AABBs from a Wavefront `.obj` file (supports multi-object Blender exports)."""
    groups: dict[str, list[tuple[float, float, float]]] = {}
    current_group = obj_path.stem
    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(("o ", "g ")):
                parts = line.split(maxsplit=1)
                if len(parts) == 2 and parts[1].strip():
                    current_group = parts[1].strip().replace(" ", "_")
            elif line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    continue
                try:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                except ValueError:
                    continue
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                    groups.setdefault(current_group, []).append((x, y, z))

    out: list[tuple[str, np.ndarray, np.ndarray]] = []
    for gname, verts in groups.items():
        if not verts:
            continue
        arr = np.asarray(verts, dtype=np.float64)
        out.append((gname, np.min(arr, axis=0), np.max(arr, axis=0)))
    return out


def parse_obj_aabb(obj_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse overall vertex min/max AABB from a Wavefront `.obj` file."""
    groups = parse_obj_group_aabbs(obj_path)
    if not groups:
        return None
    mins = np.min([g[1] for g in groups], axis=0)
    maxs = np.max([g[2] for g in groups], axis=0)
    return mins, maxs


def resolve_safe_world_dir(raw_path: str | Path, *, allowed_roots: tuple[Path, ...] = (DEFAULT_WORLDS_DIR,)) -> Path:
    """Resolve `raw_path` and reject directory traversal outside `allowed_roots`."""
    cand = Path(raw_path)
    candidates: list[Path] = []
    if cand.is_absolute():
        candidates.append(cand)
    else:
        for root in allowed_roots:
            candidates.append(root / cand)
        candidates.append(ROOT / cand)

    resolved_roots = [r.resolve() for r in allowed_roots]
    for c in candidates:
        resolved = c.resolve()
        for r_res in resolved_roots:
            try:
                rel = resolved.relative_to(r_res)
                # Reject selecting the container root itself (e.g. raw_path=".")!
                if str(rel) in ("", "."):
                    continue
                if resolved.is_dir():
                    return resolved
            except ValueError:
                continue
    raise PermissionError(f"World directory '{raw_path}' is outside allowed world roots {[str(r) for r in allowed_roots]}")


def _write_box_obj(path: Path, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = [
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz),
        (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
    ]
    faces = [
        (1, 2, 3), (1, 3, 4), (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8),
    ]
    lines = [f"# Procedural Microduck custom world mesh\no {path.stem}\n"]
    for x, y, z in verts:
        lines.append(f"v {x:.4f} {y:.4f} {z:.4f}\n")
    for a, b, c in faces:
        lines.append(f"f {a} {b} {c}\n")
    path.write_text("".join(lines), encoding="utf-8")


def ensure_builtin_custom_worlds(worlds_dir: Path = DEFAULT_WORLDS_DIR) -> Path:
    """Create two sample custom `.obj` + `world.json` worlds matching `microduck-duck-worlds` layout.

    Returns the effective directory (falling back to a writable temp cache on read-only installs).
    """
    target_dir = worlds_dir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        _write_builtin_worlds_into(target_dir)
        return target_dir
    except OSError:
        import tempfile
        fallback = Path(tempfile.gettempdir()) / "microduck_brain_assets" / "worlds"
        fallback.mkdir(parents=True, exist_ok=True)
        _write_builtin_worlds_into(fallback)
        return fallback


def _write_builtin_worlds_into(worlds_dir: Path) -> None:
    cf = worlds_dir / "candy_factory"
    if not (cf / "meshes" / "chocolate_vat.obj").is_file():
        _write_box_obj(cf / "meshes" / "chocolate_vat.obj", 0.72, 0.56, 0.14, 0.14, 0.14, 0.14)
        _write_box_obj(cf / "meshes" / "candy_pillar_north.obj", -0.58, 0.60, 0.18, 0.10, 0.10, 0.18)
        _write_box_obj(cf / "meshes" / "caramel_crate.obj", 0.28, -0.68, 0.11, 0.15, 0.12, 0.11)
        (cf / "world.json").write_text(
            json.dumps({
                "key": "candy_factory",
                "label": "Candy Factory (Custom .obj)",
                "description": "Custom microduck-duck-worlds style .obj mesh arena with chocolate vat and pillars.",
                "floor_rgba": [0.46, 0.34, 0.38, 1.0],
                "wall_rgba": [0.88, 0.78, 0.74, 1.0],
                "ball_xy": [0.36, 0.04],
                "tower_xy": [0.95, -0.10],
            }, indent=2) + "\n",
            encoding="utf-8",
        )

    zc = worlds_dir / "zen_courtyard"
    if not (zc / "meshes" / "stone_lantern.obj").is_file():
        _write_box_obj(zc / "meshes" / "stone_lantern.obj", 0.62, -0.52, 0.16, 0.11, 0.11, 0.16)
        _write_box_obj(zc / "meshes" / "bamboo_bench.obj", -0.50, -0.56, 0.10, 0.22, 0.09, 0.10)
        _write_box_obj(zc / "meshes" / "bonsai_plinth.obj", -0.45, 0.55, 0.14, 0.13, 0.13, 0.14)
        (zc / "world.json").write_text(
            json.dumps({
                "key": "zen_courtyard",
                "label": "Zen Courtyard (Custom .obj)",
                "description": "Custom courtyard scene parsed from Wavefront .obj obstacles for Bayesian SLAM + A*.",
                "floor_rgba": [0.76, 0.73, 0.64, 1.0],
                "wall_rgba": [0.85, 0.84, 0.79, 1.0],
                "ball_xy": [0.38, 0.10],
                "tower_xy": [0.92, 0.18],
            }, indent=2) + "\n",
            encoding="utf-8",
        )


def load_custom_world(world_dir: Path | str) -> dict[str, Any]:
    """Load a custom world directory (`world.json` and/or `meshes/*.obj`) into a Studio arena config."""
    wdir = Path(world_dir)
    if not wdir.is_dir():
        raise FileNotFoundError(f"Custom world directory not found: {wdir}")

    meta: dict[str, Any] = {}
    wj = wdir / "world.json"
    if wj.is_file():
        meta = json.loads(wj.read_text(encoding="utf-8"))

    key = str(meta.get("key") or wdir.name).strip().lower().replace(" ", "_")
    label = str(meta.get("label") or f"Custom: {wdir.name}")
    desc = str(meta.get("description") or f"Loaded from {wdir.name}")

    palette = [
        (0.68, 0.38, 0.26, 1.0),
        (0.32, 0.56, 0.48, 1.0),
        (0.76, 0.58, 0.24, 1.0),
        (0.42, 0.46, 0.68, 1.0),
    ]
    obstacles: list[dict[str, Any]] = []
    footprints_2d: list[dict[str, Any]] = []
    mesh_dir = wdir / "meshes"
    obj_files = sorted(mesh_dir.glob("*.obj")) if mesh_dir.is_dir() else sorted(wdir.glob("*.obj"))

    used_names: set[str] = set()

    def _unique_name(raw_name: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw_name)).strip("_") or "obj"
        cand = base
        suffix = 1
        while cand in used_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        used_names.add(cand)
        return cand

    def _aabb_clears_spawn_bubble(cx: float, cy: float, hx: float, hy: float, radius: float = 0.34) -> bool:
        """True iff the AABB `[cx-hx, cx+hx] x [cy-hy, cy+hy]` stays strictly outside the origin spawn bubble."""
        dx = max(0.0, abs(cx) - hx)
        dy = max(0.0, abs(cy) - hy)
        return math.hypot(dx, dy) >= radius

    obs_idx = 0
    for obj_p in obj_files:
        for gname, mins, maxs in parse_obj_group_aabbs(obj_p):
            size = maxs - mins
            if not (np.all(np.isfinite(mins)) and np.all(np.isfinite(maxs))):
                continue
            if float(size[0]) > 2.2 or float(size[1]) > 2.2 or float(size[2]) < 0.03:
                continue
            center = 0.5 * (mins + maxs)
            half = np.clip(0.5 * size, 0.05, 0.35)
            cx, cy = float(np.clip(center[0], -1.15, 1.15)), float(np.clip(center[1], -1.05, 1.05))
            hx, hy, hz = float(half[0]), float(half[1]), float(half[2])
            # Protect 0.34 m spawn bubble around (0, 0) using TRUE AABB-to-origin clearance!
            if not _aabb_clears_spawn_bubble(cx, cy, hx, hy, 0.34):
                continue
            oname = _unique_name(f"custom_{gname}")
            obstacles.append({
                "name": oname,
                "pos": [round(cx, 3), round(cy, 3), round(hz, 3)],
                "size": [round(hx, 3), round(hy, 3), round(hz, 3)],
                "rgba": list(palette[obs_idx % len(palette)]),
                "source_obj": obj_p.name,
            })
            footprints_2d.append({
                "name": oname,
                "x0": round(cx - hx, 3),
                "x1": round(cx + hx, 3),
                "y0": round(cy - hy, 3),
                "y1": round(cy + hy, 3),
                "polygon_xy": [
                    [round(cx - hx, 3), round(cy - hy, 3)],
                    [round(cx + hx, 3), round(cy - hy, 3)],
                    [round(cx + hx, 3), round(cy + hy, 3)],
                    [round(cx - hx, 3), round(cy + hy, 3)],
                ],
            })
            obs_idx += 1

    for extra in meta.get("obstacles", []):
        if not (isinstance(extra, dict) and isinstance(extra.get("pos"), list) and isinstance(extra.get("size"), list)):
            continue
        if len(extra["pos"]) < 3 or len(extra["size"]) < 3:
            continue
        try:
            px, py, pz = float(extra["pos"][0]), float(extra["pos"][1]), float(extra["pos"][2])
            hx, hy, hz = float(extra["size"][0]), float(extra["size"][1]), float(extra["size"][2])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (px, py, pz, hx, hy, hz)):
            continue
        if hx <= 0.0 or hy <= 0.0 or hz <= 0.0:
            continue
        if not _aabb_clears_spawn_bubble(px, py, hx, hy, 0.34):
            continue
        raw_rgba = extra.get("rgba")
        if isinstance(raw_rgba, list) and len(raw_rgba) == 4 and all(isinstance(c, (int, float)) and math.isfinite(float(c)) for c in raw_rgba):
            rgba = [float(c) for c in raw_rgba]
        else:
            rgba = list(palette[obs_idx % len(palette)])
        raw_ename = str(extra.get("name", f"extra_{len(footprints_2d)}")).strip() or f"extra_{len(footprints_2d)}"
        ename = _unique_name(raw_ename if raw_ename.startswith("custom_") else f"custom_{raw_ename}")
        obstacles.append({
            "name": ename,
            "pos": [round(px, 3), round(py, 3), round(pz, 3)],
            "size": [round(hx, 3), round(hy, 3), round(hz, 3)],
            "rgba": rgba,
        })
        footprints_2d.append({
            "name": ename,
            "x0": round(px - hx, 3),
            "x1": round(px + hx, 3),
            "y0": round(py - hy, 3),
            "y1": round(py + hy, 3),
            "polygon_xy": [
                [round(px - hx, 3), round(py - hy, 3)],
                [round(px + hx, 3), round(py - hy, 3)],
                [round(px + hx, 3), round(py + hy, 3)],
                [round(px - hx, 3), round(py + hy, 3)],
            ],
        })
        obs_idx += 1

    return {
        "key": key,
        "label": label,
        "description": desc,
        "floor_rgba": list(meta.get("floor_rgba", [0.42, 0.48, 0.44, 1.0])),
        "wall_rgba": list(meta.get("wall_rgba", [0.82, 0.84, 0.86, 1.0])),
        "ball_xy": tuple(meta.get("ball_xy", (0.38, 0.0))),
        "tower_xy": tuple(meta.get("tower_xy", (0.95, 0.0))),
        "obstacles": obstacles,
        "obstacle_footprints_2d": footprints_2d,
        "source_dir": str(wdir),
        "mesh_count": len(obj_files),
    }


def discover_custom_worlds(worlds_dir: Path = DEFAULT_WORLDS_DIR) -> dict[str, dict[str, Any]]:
    """Ensure built-in worlds exist and return `{key: arena_config}` for all valid custom worlds."""
    eff_dir = ensure_builtin_custom_worlds(worlds_dir)
    out: dict[str, dict[str, Any]] = {}
    if not eff_dir.is_dir():
        return out
    for sub in sorted(eff_dir.iterdir()):
        if not sub.is_dir():
            continue
        try:
            cfg = load_custom_world(sub)
            out[cfg["key"]] = cfg
        except Exception:
            continue
    return out
