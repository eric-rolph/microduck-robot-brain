"""2D Allocentric Spatial Cognitive Map, Episodic Memory, and Observable Objective Telemetry Ledger.

Upgrades Microduck's perception and reasoning from short-term polar FOV memory to:
  1. `AllocentricSpatialMap`: 2D occupancy + visited-novelty + persistent world-frame landmark grid
     (`4.0 m x 4.0 m`, `0.10 m` cells) updated by odometry, 8x8 ToF ray projection, and head-camera
     sightings. Computes unvisited frontier targets so exploration systematically maps the room
     instead of looping in place, and exports a compact JSON grid for live Studio visualization.
  2. `EpisodicMemory`: Structured log of actions, successes, failure locations, and Human <-> Duck
     conversational turns so Microduck adapts its strategy and speaks with real situational awareness.
  3. `ObjectiveTelemetryLedger`: Observable per-objective KPI tracker (completion rate, retry
     recovery rate, failure taxonomy, duration, spatial coverage gain) for continuous improvement.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

# Grid cell state codes
CELL_UNKNOWN = 0
CELL_FREE = 1
CELL_VISITED = 2
CELL_OBSTACLE = 3


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class WorldLandmark:
    """Persistent 2D world-frame landmark tracked via 2D Kalman Filter + chi2 Mahalanobis gating."""

    label: str
    x: float
    y: float
    last_seen_ts: float
    observations: int = 1
    confidence: float = 1.0
    cov_xx: float = 0.04
    cov_yy: float = 0.04
    cov_xy: float = 0.0
    rejected_outliers: int = 0
    _pending_xy: Optional[tuple[float, float]] = None
    _pending_count: int = 0

    def to_persist_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "last_seen_ts": round(self.last_seen_ts, 3),
            "observations": int(self.observations),
            "confidence": round(self.confidence, 4),
            "cov_xx": round(self.cov_xx, 6),
            "cov_yy": round(self.cov_yy, 6),
            "cov_xy": round(self.cov_xy, 6),
            "rejected_outliers": int(self.rejected_outliers),
        }

    @classmethod
    def from_persist_dict(cls, d: dict[str, Any]) -> "WorldLandmark":
        return cls(
            label=str(d["label"]),
            x=float(d["x"]),
            y=float(d["y"]),
            last_seen_ts=float(d.get("last_seen_ts", 0.0)),
            observations=int(d.get("observations", 1)),
            confidence=float(d.get("confidence", 1.0)),
            cov_xx=float(d.get("cov_xx", 0.04)),
            cov_yy=float(d.get("cov_yy", 0.04)),
            cov_xy=float(d.get("cov_xy", 0.0)),
            rejected_outliers=int(d.get("rejected_outliers", 0)),
        )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON write via temporary sibling file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class AllocentricSpatialMap:
    """2D allocentric occupancy SLAM map (correlative ToF scan matching, Kalman landmarks, fail-closed A*)."""

    DEFAULT_ROBOT_RADIUS_M: float = 0.20  # >= 0.158 m physical foot/chassis circumradius

    def __init__(
        self,
        *,
        size_m: float = 4.0,
        resolution_m: float = 0.05,
        landmark_half_life_s: float = 65.0,
    ) -> None:
        self.size_m = float(size_m)
        self.resolution_m = float(resolution_m)
        self.grid_n = int(round(self.size_m / self.resolution_m))
        self.half_m = self.size_m * 0.5
        self.landmark_half_life_s = max(5.0, float(landmark_half_life_s))

        self.grid = np.zeros((self.grid_n, self.grid_n), dtype=np.int8)
        self.log_odds = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        self.visited_mask = np.zeros((self.grid_n, self.grid_n), dtype=bool)
        self.obstacle_hits = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)

        # Dual pose tracking: onboard SLAM/odometry (`odom_*`) vs optional simulator ground truth (`gt_*`)
        self.pose_source: Literal["gt", "odom"] = "gt"
        self.pose_x: float = 0.0
        self.pose_y: float = 0.0
        self.pose_yaw: float = 0.0
        self.odom_x: float = 0.0
        self.odom_y: float = 0.0
        self.odom_yaw: float = 0.0
        self.gt_x: float = 0.0
        self.gt_y: float = 0.0
        self.gt_yaw: float = 0.0
        self._has_gt: bool = False
        self._last_ekf_yaw: Optional[float] = None
        self.slam_corrections_applied: int = 0
        self.last_slam_score: float = 0.0
        self.last_plan_reachable: bool = True

        self.trail: deque[tuple[float, float]] = deque(maxlen=180)
        self.landmarks: dict[str, WorldLandmark] = {}
        self.planned_path: list[tuple[float, float]] = []
        self._last_trail_xy: tuple[float, float] = (999.0, 999.0)
        self._last_frontier_xy: Optional[tuple[float, float]] = None

        # Mark initial standing footprint as visited
        self._mark_visited_footprint(0.0, 0.0)
        self.trail.append((0.0, 0.0))
        self._last_trail_xy = (0.0, 0.0)

    def reset(self) -> None:
        """Clear the entire mental map (e.g., when switching to a brand-new environment)."""
        self.grid.fill(CELL_UNKNOWN)
        self.log_odds.fill(0.0)
        self.visited_mask.fill(False)
        self.obstacle_hits.fill(0.0)
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_yaw = 0.0
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.gt_x = 0.0
        self.gt_y = 0.0
        self.gt_yaw = 0.0
        self._has_gt = False
        self._last_ekf_yaw = None
        self.slam_corrections_applied = 0
        self.last_slam_score = 0.0
        self.last_plan_reachable = True
        self.trail.clear()
        self.landmarks.clear()
        self.planned_path.clear()
        self._last_frontier_xy = None
        self._mark_visited_footprint(0.0, 0.0)
        self.trail.append((0.0, 0.0))
        self._last_trail_xy = (0.0, 0.0)

    def to_persist_dict(self) -> dict[str, Any]:
        """Serialize full occupancy map, log-odds, pose, and Kalman landmarks for disk persistence."""
        return {
            "schema": "microduck_spatial_map_v2",
            "size_m": self.size_m,
            "resolution_m": self.resolution_m,
            "grid_n": self.grid_n,
            "pose_source": self.pose_source,
            "pose": [round(self.pose_x, 4), round(self.pose_y, 4), round(self.pose_yaw, 4)],
            "odom_pose": [round(self.odom_x, 4), round(self.odom_y, 4), round(self.odom_yaw, 4)],
            "grid_str": "".join(str(int(v)) for v in self.grid.reshape(-1)),
            "log_odds_q": [round(float(v), 2) for v in self.log_odds.reshape(-1)],
            "landmarks": {k: v.to_persist_dict() for k, v in self.landmarks.items()},
            "trail": [[round(p[0], 3), round(p[1], 3)] for p in self.trail],
            "slam_corrections_applied": self.slam_corrections_applied,
        }

    def load_persist_dict(self, data: dict[str, Any]) -> None:
        """Restore occupancy grid, log-odds, pose, and landmarks from a persisted dictionary."""
        if int(data.get("grid_n", -1)) == self.grid_n and abs(float(data.get("size_m", -1.0)) - self.size_m) < 1e-3:
            gstr = str(data.get("grid_str", ""))
            if len(gstr) == self.grid_n * self.grid_n:
                self.grid = np.fromiter((int(ch) for ch in gstr), dtype=np.int8, count=len(gstr)).reshape(
                    (self.grid_n, self.grid_n)
                )
                self.visited_mask = self.grid == CELL_VISITED
            lo = data.get("log_odds_q")
            if isinstance(lo, list) and len(lo) == self.grid_n * self.grid_n:
                self.log_odds = np.asarray(lo, dtype=np.float32).reshape((self.grid_n, self.grid_n))
                self.obstacle_hits = np.maximum(0.0, self.log_odds)
        p = data.get("odom_pose") or data.get("pose")
        if isinstance(p, list) and len(p) == 3:
            self.odom_x, self.odom_y, self.odom_yaw = float(p[0]), float(p[1]), _wrap_angle(float(p[2]))
            self.pose_x, self.pose_y, self.pose_yaw = self.odom_x, self.odom_y, self.odom_yaw
        self.landmarks.clear()
        for k, v in (data.get("landmarks") or {}).items():
            if isinstance(v, dict):
                self.landmarks[str(k)] = WorldLandmark.from_persist_dict(v)
        self.trail.clear()
        for pt in data.get("trail") or []:
            if isinstance(pt, list) and len(pt) == 2:
                self.trail.append((float(pt[0]), float(pt[1])))
        self.slam_corrections_applied = int(data.get("slam_corrections_applied", 0))

    def save_state(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), self.to_persist_dict())

    def load_state(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        self.load_persist_dict(json.loads(p.read_text(encoding="utf-8")))
        return True

    def set_pose_source(self, source: Literal["gt", "odom"]) -> None:
        """Toggle map pose backend between onboard CM4 dead-reckoning ('odom') and ground truth ('gt')."""
        self.pose_source = "odom" if source == "odom" else "gt"
        if self.pose_source == "odom":
            self.pose_x, self.pose_y, self.pose_yaw = self.odom_x, self.odom_y, self.odom_yaw
        elif self._has_gt:
            self.pose_x, self.pose_y, self.pose_yaw = self.gt_x, self.gt_y, self.gt_yaw

    def world_to_cell(self, x: float, y: float) -> Optional[tuple[int, int]]:
        cx = int(math.floor((x + self.half_m) / self.resolution_m))
        cy = int(math.floor((y + self.half_m) / self.resolution_m))
        if 0 <= cx < self.grid_n and 0 <= cy < self.grid_n:
            return cx, cy
        return None

    def cell_to_world(self, cx: int, cy: int) -> tuple[float, float]:
        wx = (cx + 0.5) * self.resolution_m - self.half_m
        wy = (cy + 0.5) * self.resolution_m - self.half_m
        return wx, wy

    def mark_static_obstacle_aabb(self, x0: float, x1: float, y0: float, y1: float) -> int:
        """Seed a known static obstacle AABB (e.g. custom `.obj` mesh) into the Bayesian occupancy grid."""
        lo_x, hi_x = min(x0, x1), max(x0, x1)
        lo_y, hi_y = min(y0, y1), max(y0, y1)
        marked = 0
        for cy in range(self.grid_n):
            for cx in range(self.grid_n):
                wx, wy = self.cell_to_world(cx, cy)
                if (lo_x - 0.5 * self.resolution_m) <= wx <= (hi_x + 0.5 * self.resolution_m) and (
                    lo_y - 0.5 * self.resolution_m
                ) <= wy <= (hi_y + 0.5 * self.resolution_m):
                    self.log_odds[cy, cx] = max(float(self.log_odds[cy, cx]), 3.5)
                    self.obstacle_hits[cy, cx] = max(float(self.obstacle_hits[cy, cx]), 5.0)
                    self.grid[cy, cx] = CELL_OBSTACLE
                    marked += 1
        return marked

    def _mark_visited_footprint(self, x: float, y: float, radius_m: float = 0.22) -> None:
        rc = max(1, int(math.ceil(radius_m / self.resolution_m)))
        center = self.world_to_cell(x, y)
        if center is None:
            return
        cx0, cy0 = center
        for dy in range(-rc, rc + 1):
            for dx in range(-rc, rc + 1):
                nx, ny = cx0 + dx, cy0 + dy
                if 0 <= nx < self.grid_n and 0 <= ny < self.grid_n:
                    if (dx * dx + dy * dy) * (self.resolution_m ** 2) <= radius_m * radius_m + 1e-6:
                        self.visited_mask[ny, nx] = True
                        self.log_odds[ny, nx] = min(float(self.log_odds[ny, nx]), -1.5)
                        self.grid[ny, nx] = CELL_VISITED
                        self.obstacle_hits[ny, nx] = 0.0

    def integrate_motion(
        self,
        vx_body: float,
        vy_body: float,
        dyaw_rad: float,
        dt_s: float,
        *,
        yaw_rad: Optional[float] = None,
    ) -> None:
        """Advance onboard odometry via body velocity + SO(3) yaw delta (or gyro fallback)."""
        if yaw_rad is not None:
            y_now = _wrap_angle(float(yaw_rad))
            if self._last_ekf_yaw is not None:
                step_dyaw = _wrap_angle(y_now - self._last_ekf_yaw)
                self.odom_yaw = _wrap_angle(self.odom_yaw + step_dyaw)
            else:
                self.odom_yaw = y_now
            self._last_ekf_yaw = y_now
        else:
            self.odom_yaw = _wrap_angle(self.odom_yaw + float(dyaw_rad))
        c = math.cos(self.odom_yaw)
        s = math.sin(self.odom_yaw)
        dx_w = (float(vx_body) * c - float(vy_body) * s) * float(dt_s)
        dy_w = (float(vx_body) * s + float(vy_body) * c) * float(dt_s)
        self.odom_x = float(np.clip(self.odom_x + dx_w, -self.half_m + 0.1, self.half_m - 0.1))
        self.odom_y = float(np.clip(self.odom_y + dy_w, -self.half_m + 0.1, self.half_m - 0.1))
        if self.pose_source == "odom" or not self._has_gt:
            self.pose_x, self.pose_y, self.pose_yaw = self.odom_x, self.odom_y, self.odom_yaw
            self._record_pose()

    def sync_pose(self, x: float, y: float, yaw: float) -> None:
        """Record simulator ground truth; drives map pose directly when `pose_source == 'gt'`."""
        self.gt_x = float(np.clip(x, -self.half_m + 0.05, self.half_m - 0.05))
        self.gt_y = float(np.clip(y, -self.half_m + 0.05, self.half_m - 0.05))
        self.gt_yaw = _wrap_angle(float(yaw))
        self._has_gt = True
        if self.pose_source == "gt":
            self.pose_x, self.pose_y, self.pose_yaw = self.gt_x, self.gt_y, self.gt_yaw
            self._record_pose()

    def _record_pose(self) -> None:
        self._mark_visited_footprint(self.pose_x, self.pose_y)
        lx, ly = self._last_trail_xy
        if math.hypot(self.pose_x - lx, self.pose_y - ly) >= 0.06:
            self.trail.append((round(self.pose_x, 3), round(self.pose_y, 3)))
            self._last_trail_xy = (self.pose_x, self.pose_y)

    def update_from_tof_sectors(
        self,
        left_m: float,
        center_m: float,
        right_m: float,
        *,
        max_range_m: float = 1.85,
    ) -> None:
        """Project left (+22°), center (0°), and right (-22°) ToF ranges into world occupancy cells."""
        self.update_from_tof_fan(
            [(math.radians(22.0), float(left_m)), (0.0, float(center_m)), (math.radians(-22.0), float(right_m))],
            max_range_m=max_range_m,
        )

    def _correlative_scan_match(
        self,
        beams: list[tuple[float, float]],
        *,
        max_range_m: float = 1.85,
    ) -> tuple[float, float, float, float]:
        """Fast 2D correlative ToF scan-to-map matcher over local `(dx, dy, dyaw)` search window."""
        hits = [(float(a), float(d)) for a, d in beams if 0.12 < float(d) < (max_range_m - 0.10)]
        # Require mature established 2D obstacle structure (log_odds >= 2.5) to prevent self-reinforcing map drift
        if len(hits) < 5 or int(np.count_nonzero(self.log_odds >= 2.5)) < 24:
            return 0.0, 0.0, 0.0, 0.0

        # Build sharp 3x3 blurred likelihood field ONLY from high-confidence established obstacle cells
        occ_prob = np.where(self.log_odds >= 2.5, np.clip(self.log_odds / 3.5, 0.0, 1.0), 0.0)
        n = self.grid_n
        lik = occ_prob.copy()
        lik[1:, :] = np.maximum(lik[1:, :], 0.35 * occ_prob[:-1, :])
        lik[:-1, :] = np.maximum(lik[:-1, :], 0.35 * occ_prob[1:, :])
        lik[:, 1:] = np.maximum(lik[:, 1:], 0.35 * occ_prob[:, :-1])
        lik[:, :-1] = np.maximum(lik[:, :-1], 0.35 * occ_prob[:, 1:])

        rel_angs = np.array([h[0] for h in hits], dtype=np.float64)
        dists = np.array([h[1] for h in hits], dtype=np.float64)

        dxs = np.array([-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08], dtype=np.float64)
        dys = np.array([-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08], dtype=np.float64)
        dyaws = np.radians(np.array([-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5], dtype=np.float64))

        inv_res = 1.0 / self.resolution_m
        base_x, base_y, base_yaw = self.odom_x, self.odom_y, self.odom_yaw

        # Evaluate zero-shift baseline score first; if already well-aligned (>= 0.62), do NOT jitter!
        ang0 = base_yaw + rel_angs
        cx0 = np.floor((base_x + dists * np.cos(ang0) + self.half_m) * inv_res).astype(np.int32)
        cy0 = np.floor((base_y + dists * np.sin(ang0) + self.half_m) * inv_res).astype(np.int32)
        v0 = (cx0 >= 0) & (cx0 < n) & (cy0 >= 0) & (cy0 < n)
        base_score = float(np.mean(lik[cy0[v0], cx0[v0]])) if np.any(v0) else 0.0
        if base_score >= 0.62:
            return 0.0, 0.0, 0.0, base_score

        # 2D geometric observability check (minor-axis spread >= 1.8 cm prevents 1-wall sliding drift!)
        pts_x = dists * np.cos(ang0)
        pts_y = dists * np.sin(ang0)
        cov_pts = np.cov(np.vstack([pts_x, pts_y]))
        eigvals = np.linalg.eigvalsh(cov_pts) if cov_pts.shape == (2, 2) else np.array([0.0, 0.0])
        well_constrained_2d = bool(math.sqrt(max(0.0, float(eigvals[0]))) >= 0.018)

        best_score = base_score
        best_shift = (0.0, 0.0, 0.0)

        # Vectorized over (dx, dy) for each dyaw slice (7 x 81 = 567 candidates in < 0.6 ms)
        gx, gy = np.meshgrid(dxs, dys, indexing="ij")
        gx_f = gx.reshape(-1, 1)
        gy_f = gy.reshape(-1, 1)
        prior_xy = -0.10 * ((gx_f[:, 0] / 0.08) ** 2 + (gy_f[:, 0] / 0.08) ** 2)

        for dyaw in dyaws:
            angs = base_yaw + dyaw + rel_angs
            rx = (dists * np.cos(angs))[None, :]
            ry = (dists * np.sin(angs))[None, :]
            cxs = np.floor((base_x + gx_f + rx + self.half_m) * inv_res).astype(np.int32)
            cys = np.floor((base_y + gy_f + ry + self.half_m) * inv_res).astype(np.int32)
            valid = (cxs >= 0) & (cxs < n) & (cys >= 0) & (cys < n)
            cxs_c = np.clip(cxs, 0, n - 1)
            cys_c = np.clip(cys, 0, n - 1)
            vals = np.where(valid, lik[cys_c, cxs_c], 0.0)
            counts = np.maximum(1, np.sum(valid, axis=1))
            prior_y = -0.18 * ((dyaw / math.radians(4.5)) ** 2)
            scores = (np.sum(vals, axis=1) / counts) + prior_xy + prior_y
            idx = int(np.argmax(scores))
            sc = float(scores[idx])
            if sc > best_score:
                best_score = sc
                best_shift = (float(gx_f[idx, 0]), float(gy_f[idx, 0]), float(dyaw))

        # Apply damped correction ONLY on geometrically 2D-constrained structure (corners/multi-obstacles)
        # with clear likelihood improvement — eliminates 1D wall-sliding drift completely!
        if well_constrained_2d and best_score >= max(0.55, base_score + 0.18):
            return best_shift[0] * 0.65, best_shift[1] * 0.65, best_shift[2] * 0.30, best_score
        return 0.0, 0.0, 0.0, base_score

    def update_from_tof_fan(
        self,
        beams: list[tuple[float, float]],
        *,
        max_range_m: float = 1.85,
        enable_scan_match: bool = True,
    ) -> None:
        """Bayesian log-odds occupancy update + correlative 2D scan matching when in `odom` mode."""
        if enable_scan_match and self.pose_source == "odom":
            cdx, cdy, cdyaw, sc = self._correlative_scan_match(beams, max_range_m=max_range_m)
            self.last_slam_score = round(sc, 3)
            if abs(cdx) > 1e-4 or abs(cdy) > 1e-4 or abs(cdyaw) > 1e-4:
                self.odom_x = float(np.clip(self.odom_x + cdx, -self.half_m + 0.1, self.half_m - 0.1))
                self.odom_y = float(np.clip(self.odom_y + cdy, -self.half_m + 0.1, self.half_m - 0.1))
                self.odom_yaw = _wrap_angle(self.odom_yaw + cdyaw)
                self.pose_x, self.pose_y, self.pose_yaw = self.odom_x, self.odom_y, self.odom_yaw
                self.slam_corrections_applied += 1

        step = self.resolution_m * 0.65
        for rel_ang, dist_m in beams:
            if dist_m <= 0.06:
                continue
            ang = self.pose_yaw + float(rel_ang)
            ca, sa = math.cos(ang), math.sin(ang)
            clear_dist = min(float(dist_m) - 0.08, max_range_m)
            d = 0.12
            while d < clear_dist:
                cell = self.world_to_cell(self.pose_x + d * ca, self.pose_y + d * sa)
                if cell is None:
                    break
                cx, cy = cell
                lo = max(-3.5, float(self.log_odds[cy, cx]) - 0.45)
                self.log_odds[cy, cx] = lo
                if self.visited_mask[cy, cx]:
                    self.grid[cy, cx] = CELL_VISITED
                elif lo <= -0.35:
                    self.grid[cy, cx] = CELL_FREE
                    self.obstacle_hits[cy, cx] = 0.0
                d += step

            if dist_m < max_range_m - 0.10:
                hit_cell = self.world_to_cell(self.pose_x + float(dist_m) * ca, self.pose_y + float(dist_m) * sa)
                if hit_cell is not None:
                    hx, hy = hit_cell
                    if math.hypot(
                        (hx + 0.5) * self.resolution_m - self.half_m - self.pose_x,
                        (hy + 0.5) * self.resolution_m - self.half_m - self.pose_y,
                    ) > 0.16:
                        lo = min(4.5, float(self.log_odds[hy, hx]) + 1.10)
                        self.log_odds[hy, hx] = lo
                        self.obstacle_hits[hy, hx] = max(0.0, lo)
                        if lo >= 0.85:
                            self.grid[hy, hx] = CELL_OBSTACLE

    def observe_landmark(self, label: str, bearing_rad: float, range_m: float, now_s: float) -> WorldLandmark:
        """2D Kalman Filter + chi2 Mahalanobis outlier-gated world-frame landmark fusion."""
        r = max(0.06, min(3.2, float(range_m)))
        ang = self.pose_yaw + float(bearing_rad)
        ca, sa = math.cos(ang), math.sin(ang)
        zx = float(np.clip(self.pose_x + r * ca, -self.half_m + 0.08, self.half_m - 0.08))
        zy = float(np.clip(self.pose_y + r * sa, -self.half_m + 0.08, self.half_m - 0.08))

        # Measurement covariance rotated from polar (range, bearing) into world XY
        var_r = (0.03 + 0.045 * r) ** 2
        var_t = (r * 0.055) ** 2 + 1e-4
        r_xx = ca * ca * var_r + sa * sa * var_t
        r_yy = sa * sa * var_r + ca * ca * var_t
        r_xy = ca * sa * (var_r - var_t)

        prev = self.landmarks.get(label)
        if prev is not None and (float(now_s) - prev.last_seen_ts) < 15.0:
            dt = max(0.02, float(now_s) - prev.last_seen_ts)
            is_dynamic = label in ("red_ball", "person")
            q_rate = 0.035 if is_dynamic else 0.0025
            pxx = prev.cov_xx + q_rate * dt
            pyy = prev.cov_yy + q_rate * dt
            pxy = prev.cov_xy

            # Innovation & S = P_pred + R
            vx = zx - prev.x
            vy = zy - prev.y
            sxx = pxx + r_xx
            syy = pyy + r_yy
            sxy = pxy + r_xy
            det = max(1e-10, sxx * syy - sxy * sxy)
            inv_sxx = syy / det
            inv_syy = sxx / det
            inv_sxy = -sxy / det
            d2 = vx * (inv_sxx * vx + inv_sxy * vy) + vy * (inv_sxy * vx + inv_syy * vy)

            # chi2_2(0.99) = 9.21 Mahalanobis outlier gate (rejects single-frame false positives;
            # 3 consistent observations at a relocated spot cleanly re-initialize the track!)
            if prev.observations >= 2 and dt < 6.0 and d2 > 9.21:
                if prev._pending_xy is not None and math.hypot(zx - prev._pending_xy[0], zy - prev._pending_xy[1]) < 0.28:
                    prev._pending_count += 1
                    prev._pending_xy = (0.5 * (prev._pending_xy[0] + zx), 0.5 * (prev._pending_xy[1] + zy))
                else:
                    prev._pending_xy = (zx, zy)
                    prev._pending_count = 1
                if prev._pending_count < 3:
                    prev.rejected_outliers += 1
                    return prev
                # Confirmed genuine relocation (e.g. kicked ball or human walked quickly)
                lm = WorldLandmark(
                    label=label,
                    x=zx,
                    y=zy,
                    last_seen_ts=float(now_s),
                    observations=prev.observations + 1,
                    confidence=1.0,
                    cov_xx=r_xx,
                    cov_yy=r_yy,
                    cov_xy=r_xy,
                    rejected_outliers=prev.rejected_outliers,
                )
                self.landmarks[label] = lm
                return lm

            # Standard 2x2 Kalman gain K = P_pred @ S^-1
            k00 = pxx * inv_sxx + pxy * inv_sxy
            k01 = pxx * inv_sxy + pxy * inv_syy
            k10 = pxy * inv_sxx + pyy * inv_sxy
            k11 = pxy * inv_sxy + pyy * inv_syy
            nx = float(np.clip(prev.x + k00 * vx + k01 * vy, -self.half_m + 0.08, self.half_m - 0.08))
            ny = float(np.clip(prev.y + k10 * vx + k11 * vy, -self.half_m + 0.08, self.half_m - 0.08))
            n_pxx = max(1e-4, (1.0 - k00) * pxx - k01 * pxy)
            n_pxy = (1.0 - k00) * pxy - k01 * pyy
            n_pyy = max(1e-4, -k10 * pxy + (1.0 - k11) * pyy)
            lm = WorldLandmark(
                label=label,
                x=nx,
                y=ny,
                last_seen_ts=float(now_s),
                observations=prev.observations + 1,
                confidence=1.0,
                cov_xx=n_pxx,
                cov_yy=n_pyy,
                cov_xy=n_pxy,
                rejected_outliers=prev.rejected_outliers,
            )
        else:
            lm = WorldLandmark(
                label=label,
                x=zx,
                y=zy,
                last_seen_ts=float(now_s),
                observations=1,
                confidence=1.0,
                cov_xx=r_xx,
                cov_yy=r_yy,
                cov_xy=r_xy,
            )
        self.landmarks[label] = lm
        return lm

    def get_landmark_egocentric(self, label: str, now_s: float) -> Optional[tuple[float, float, float]]:
        """Return `(bearing_rad, range_m, confidence)` to a remembered world landmark from current pose."""
        lm = self.landmarks.get(label)
        if lm is None:
            return None
        age = max(0.0, float(now_s) - lm.last_seen_ts)
        conf = 0.5 ** (age / self.landmark_half_life_s)
        if conf < 0.08:
            self.landmarks.pop(label, None)
            return None
        lm.confidence = conf
        dx = lm.x - self.pose_x
        dy = lm.y - self.pose_y
        dist = math.hypot(dx, dy)
        bearing = _wrap_angle(math.atan2(dy, dx) - self.pose_yaw)
        return bearing, dist, conf

    def _build_inflated_mask(self, inflate_radius_cells: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute raw obstacle mask and Euclidean disk-inflated collision mask."""
        n = self.grid_n
        obs = self.grid == CELL_OBSTACLE
        inflated = obs.copy()
        r = max(0, int(inflate_radius_cells))
        if r > 0 and np.any(obs):
            r2 = r * r
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if (dx == 0 and dy == 0) or (dx * dx + dy * dy > r2):
                        continue
                    y0 = max(0, dy)
                    y1 = min(n, n + dy)
                    x0 = max(0, dx)
                    x1 = min(n, n + dx)
                    inflated[y0:y1, x0:x1] |= obs[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        return obs, inflated

    def plan_path_to(
        self,
        goal_x: float,
        goal_y: float,
        *,
        inflate_radius_cells: Optional[int] = None,
        robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    ) -> list[tuple[float, float]]:
        """Fail-closed 8-connected A* with 0.20 m circumradius inflation & anti-diagonal corner cutting.

        Returns `[]` (UNREACHABLE) if the goal lies inside an obstacle/inflated zone or no collision-free path exists.
        """
        start = self.world_to_cell(self.pose_x, self.pose_y)
        goal = self.world_to_cell(goal_x, goal_y)
        if start is None or goal is None:
            self.planned_path = []
            self.last_plan_reachable = False
            return []

        rad_cells = (
            max(0, int(inflate_radius_cells))
            if inflate_radius_cells is not None
            else max(1, int(math.ceil(float(robot_radius_m) / self.resolution_m)))
        )
        n = self.grid_n
        obs, inflated = self._build_inflated_mask(rad_cells)

        # Reject goals physically inside obstacles or clearance buffer (fail-closed!)
        if obs[goal[1], goal[0]] or (start != goal and inflated[goal[1], goal[0]]):
            self.planned_path = []
            self.last_plan_reachable = False
            return []

        if start == goal:
            self.planned_path = [(float(goal_x), float(goal_y))]
            self.last_plan_reachable = True
            return list(self.planned_path)

        # If robot start sits slightly inside an inflated halo (never raw obs), allow stepping out cleanly
        start_in_halo = bool(inflated[start[1], start[0]])
        sx, sy = start
        gx, gy = goal
        open_heap: list[tuple[float, float, int, int]] = [(math.hypot(gx - sx, gy - sy), 0.0, sx, sy)]
        g_cost: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        )
        found = False
        expanded = 0
        max_expand = max(2500, n * n * 2)
        while open_heap and expanded < max_expand:
            _, cg, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == goal:
                found = True
                break
            if cg > g_cost.get((cx, cy), 1e9) + 1e-6:
                continue
            expanded += 1
            cur_halo = start_in_halo and bool(inflated[cy, cx])
            for dx, dy, step_c in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (1 <= nx < n - 1 and 1 <= ny < n - 1):
                    continue
                if obs[ny, nx]:
                    continue
                # Anti-diagonal corner cutting: forbid squeezing diagonally between two blocked orthogonal cells
                if dx != 0 and dy != 0:
                    if obs[cy, cx + dx] or obs[cy + dy, cx]:
                        continue
                    if not cur_halo and (inflated[cy, cx + dx] or inflated[cy + dy, cx]):
                        continue
                if inflated[ny, nx]:
                    # Only permit halo traversal while escaping an initially-near-wall start pose (heavy penalty)
                    if not cur_halo or math.hypot(nx - sx, ny - sy) > (rad_cells + 1.5):
                        continue
                    halo_pen = 6.0
                else:
                    halo_pen = 0.0
                cell_pen = (0.25 if self.grid[ny, nx] == CELL_UNKNOWN else 0.0) + halo_pen
                ng = cg + step_c + cell_pen
                if ng < g_cost.get((nx, ny), 1e9):
                    g_cost[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    heapq.heappush(open_heap, (ng + math.hypot(gx - nx, gy - ny), ng, nx, ny))

        if not found:
            # FAIL-CLOSED: never return direct straight-line shortcut through walls!
            self.planned_path = []
            self.last_plan_reachable = False
            return []

        cells: list[tuple[int, int]] = []
        cur = goal
        while cur != start:
            cells.append(cur)
            cur = came_from[cur]
        cells.reverse()
        stride = 2 if self.resolution_m >= 0.09 else 3
        world_pts = [self.cell_to_world(c[0], c[1]) for c in cells[::stride]]
        if not world_pts or math.hypot(world_pts[-1][0] - goal_x, world_pts[-1][1] - goal_y) > 0.05:
            world_pts.append((float(goal_x), float(goal_y)))
        self.planned_path = [(round(p[0], 3), round(p[1], 3)) for p in world_pts]
        self.last_plan_reachable = True
        return list(self.planned_path)

    def next_waypoint_bearing_checked(
        self, goal_x: float, goal_y: float
    ) -> tuple[bool, float, float, Optional[tuple[float, float]]]:
        """Fail-closed A* wrapper returning `(reachable, bearing_rad, goal_dist_m, lookahead_xy)`."""
        goal_dist = math.hypot(goal_x - self.pose_x, goal_y - self.pose_y)
        path = self.plan_path_to(goal_x, goal_y)
        if not path:
            return False, 0.0, goal_dist, None
        look = path[-1]
        for pt in path:
            if math.hypot(pt[0] - self.pose_x, pt[1] - self.pose_y) >= 0.22:
                look = pt
                break
        bearing = _wrap_angle(math.atan2(look[1] - self.pose_y, look[0] - self.pose_x) - self.pose_yaw)
        return True, bearing, goal_dist, look

    def next_waypoint_bearing(self, goal_x: float, goal_y: float) -> tuple[float, float, tuple[float, float]]:
        """Plan A* path around obstacles to `(goal_x, goal_y)`; check `last_plan_reachable` for reachability."""
        reachable, bearing, goal_dist, look = self.next_waypoint_bearing_checked(goal_x, goal_y)
        if not reachable or look is None:
            return 0.0, goal_dist, (self.pose_x, self.pose_y)
        return bearing, goal_dist, look

    def suggest_frontier_bearing(self) -> tuple[float, float, tuple[float, float]]:
        """Pick an unexplored reachable frontier cell (outside inflated obstacle zones) and route via A*."""
        margin = max(2, int(round((self.half_m - 1.45) / self.resolution_m)))
        rad_cells = max(1, int(math.ceil(self.DEFAULT_ROBOT_RADIUS_M / self.resolution_m)))
        _, inflated = self._build_inflated_mask(rad_cells)
        g = self.grid
        n = self.grid_n
        step = 2 if self.resolution_m >= 0.09 else 3

        scored_cands: list[tuple[float, float, tuple[float, float]]] = []
        for cy in range(margin, n - margin, step):
            for cx in range(margin, n - margin, step):
                val = int(g[cy, cx])
                if val in (CELL_VISITED, CELL_OBSTACLE) or inflated[cy, cx]:
                    continue
                wx, wy = self.cell_to_world(cx, cy)
                dist = math.hypot(wx - self.pose_x, wy - self.pose_y)
                if dist < 0.35 or dist > 2.2:
                    continue
                bearing = _wrap_angle(math.atan2(wy - self.pose_y, wx - self.pose_x) - self.pose_yaw)
                unknown_bonus = 1.4 if val == CELL_UNKNOWN else 0.7
                forward_bonus = 0.45 * math.cos(bearing)
                dist_score = -0.35 * abs(dist - 0.85)
                scored_cands.append((unknown_bonus + forward_bonus + dist_score, dist, (wx, wy)))

        scored_cands.sort(key=lambda item: item[0], reverse=True)
        for _, dist, xy in scored_cands[:12]:
            reachable, bearing, _, _ = self.next_waypoint_bearing_checked(xy[0], xy[1])
            if reachable:
                self._last_frontier_xy = xy
                return bearing, dist, xy

        self._last_frontier_xy = None
        return 0.0, 0.0, (self.pose_x, self.pose_y)

    @property
    def coverage_pct(self) -> float:
        """Percentage of the reachable interior arena that Microduck has visited or mapped."""
        margin = max(2, int(round((self.half_m - 1.45) / self.resolution_m)))
        interior = self.grid[margin : self.grid_n - margin, margin : self.grid_n - margin]
        total = max(1, interior.size)
        explored = int(np.count_nonzero(interior != CELL_UNKNOWN))
        return round(100.0 * explored / float(total), 1)

    @property
    def visited_pct(self) -> float:
        margin = max(2, int(round((self.half_m - 1.45) / self.resolution_m)))
        interior = self.grid[margin : self.grid_n - margin, margin : self.grid_n - margin]
        total = max(1, interior.size)
        visited = int(np.count_nonzero(interior == CELL_VISITED))
        return round(100.0 * visited / float(total), 1)

    def to_snapshot(self, now_s: float) -> dict[str, Any]:
        """Serialize compact 2D cognitive map snapshot for UI canvas and LLM/dialogue grounding."""
        lms: dict[str, dict[str, Any]] = {}
        for lbl in list(self.landmarks.keys()):
            ego = self.get_landmark_egocentric(lbl, now_s)
            if ego is None:
                continue
            lm = self.landmarks[lbl]
            lms[lbl] = {
                "x": round(lm.x, 3),
                "y": round(lm.y, 3),
                "bearing_rad": round(ego[0], 3),
                "range_m": round(ego[1], 3),
                "confidence": round(ego[2], 3),
                "age_s": round(max(0.0, float(now_s) - lm.last_seen_ts), 1),
            }

        ate_m = math.hypot(self.odom_x - self.gt_x, self.odom_y - self.gt_y) if self._has_gt else 0.0
        yaw_err_deg = abs(math.degrees(_wrap_angle(self.odom_yaw - self.gt_yaw))) if self._has_gt else 0.0

        # Compact flat list of ints (40x40 = 1600 single digits -> ~3 KB JSON)
        return {
            "grid_n": self.grid_n,
            "size_m": self.size_m,
            "resolution_m": self.resolution_m,
            "pose_source": self.pose_source,
            "pose": {
                "x": round(self.pose_x, 3),
                "y": round(self.pose_y, 3),
                "yaw": round(self.pose_yaw, 3),
            },
            "odom_pose": {
                "x": round(self.odom_x, 3),
                "y": round(self.odom_y, 3),
                "yaw": round(self.odom_yaw, 3),
            },
            "gt_pose": {
                "x": round(self.gt_x, 3),
                "y": round(self.gt_y, 3),
                "yaw": round(self.gt_yaw, 3),
            } if self._has_gt else None,
            "odom_ate_m": round(ate_m, 3),
            "odom_yaw_err_deg": round(yaw_err_deg, 1),
            "slam_corrections_applied": self.slam_corrections_applied,
            "last_slam_score": self.last_slam_score,
            "last_plan_reachable": self.last_plan_reachable,
            "coverage_pct": self.coverage_pct,
            "visited_pct": self.visited_pct,
            "obstacle_cells": int(np.count_nonzero(self.grid == CELL_OBSTACLE)),
            "frontier_xy": [round(self._last_frontier_xy[0], 3), round(self._last_frontier_xy[1], 3)]
            if self._last_frontier_xy is not None
            else None,
            "planned_path": [[p[0], p[1]] for p in self.planned_path[:40]],
            "trail": [[p[0], p[1]] for p in list(self.trail)[-90:]],
            "landmarks": lms,
            "grid_str": "".join(str(int(v)) for v in self.grid.reshape(-1)),
        }


@dataclass
class EpisodeRecord:
    """Single autobiographical memory entry stored by Microduck."""

    t_s: float
    kind: str  # "OBJECTIVE_DONE" | "OBJECTIVE_FAIL" | "CONVERSATION" | "DISCOVERY" | "MILESTONE"
    title: str
    outcome: str
    location_xy: tuple[float, float]
    target: Optional[str] = None
    detail: str = ""
    mood: str = "CURIOUS"
    skill_key: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_s": round(self.t_s, 2),
            "kind": self.kind,
            "title": self.title,
            "outcome": self.outcome,
            "location_xy": [round(self.location_xy[0], 2), round(self.location_xy[1], 2)],
            "target": self.target,
            "detail": self.detail,
            "mood": self.mood,
            "skill_key": self.skill_key,
        }


class EpisodicMemory:
    """Autobiographical + conversational memory giving Microduck continuity across tasks and dialogue."""

    def __init__(self, *, max_episodes: int = 80, max_dialogue: int = 24) -> None:
        self.episodes: deque[EpisodeRecord] = deque(maxlen=max_episodes)
        self.dialogue: deque[dict[str, Any]] = deque(maxlen=max_dialogue)
        self._skill_counts: dict[str, dict[str, int]] = {}

    def reset(self) -> None:
        self.episodes.clear()
        self.dialogue.clear()
        self._skill_counts.clear()

    def record_episode(
        self,
        *,
        t_s: float,
        kind: str,
        title: str,
        outcome: str,
        location_xy: tuple[float, float] = (0.0, 0.0),
        target: Optional[str] = None,
        detail: str = "",
        mood: str = "CURIOUS",
        skill_key: Optional[str] = None,
    ) -> None:
        self.episodes.append(
            EpisodeRecord(
                t_s=float(t_s),
                kind=kind,
                title=title,
                outcome=outcome,
                location_xy=(float(location_xy[0]), float(location_xy[1])),
                target=target,
                detail=detail,
                mood=mood,
                skill_key=skill_key,
            )
        )
        if skill_key:
            stats = self._skill_counts.setdefault(skill_key, {"attempts": 0, "success": 0, "failure": 0})
            stats["attempts"] += 1
            if outcome == "SUCCESS":
                stats["success"] += 1
            elif outcome == "FAILURE":
                stats["failure"] += 1

    def record_dialogue(
        self,
        *,
        t_s: float,
        speaker: Literal["HUMAN", "MICRODUCK"],
        text: str,
        tone: str = "neutral",
        stage_direction: str = "",
    ) -> None:
        self.dialogue.append({
            "t_s": round(float(t_s), 2),
            "speaker": speaker,
            "text": text,
            "tone": tone,
            "stage_direction": stage_direction,
        })

    def recent_failures(self, skill_key: Optional[str] = None, *, now_s: float, window_s: float = 45.0) -> int:
        count = 0
        for ep in self.episodes:
            if ep.outcome != "FAILURE":
                continue
            if (now_s - ep.t_s) > window_s:
                continue
            if (
                skill_key is None
                or (ep.skill_key is not None and ep.skill_key.lower() == skill_key.lower())
                or skill_key.lower() in ep.title.lower()
                or skill_key.lower() in ep.detail.lower()
            ):
                count += 1
        return count

    def skill_success_rates(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, s in self._skill_counts.items():
            att = max(1, s["attempts"])
            out[k] = {
                "attempts": s["attempts"],
                "success": s["success"],
                "failure": s["failure"],
                "success_rate_pct": round(100.0 * s["success"] / att, 1),
            }
        return out

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_episodes": len(self.episodes),
            "recent_episodes": [e.to_dict() for e in list(self.episodes)[-10:]],
            "skill_stats": self.skill_success_rates(),
            "recent_dialogue": list(self.dialogue)[-12:],
        }

    def to_persist_dict(self) -> dict[str, Any]:
        return {
            "schema": "microduck_episodic_memory_v1",
            "episodes": [e.to_dict() for e in self.episodes],
            "dialogue": list(self.dialogue),
            "skill_counts": {k: dict(v) for k, v in self._skill_counts.items()},
        }

    def load_persist_dict(self, data: dict[str, Any]) -> None:
        self.reset()
        for e in data.get("episodes") or []:
            if isinstance(e, dict):
                loc = e.get("location_xy") or [0.0, 0.0]
                self.episodes.append(
                    EpisodeRecord(
                        t_s=float(e.get("t_s", 0.0)),
                        kind=str(e.get("kind", "STEP_DONE")),
                        title=str(e.get("title", "")),
                        outcome=str(e.get("outcome", "SUCCESS")),
                        location_xy=(float(loc[0]), float(loc[1])),
                        target=e.get("target"),
                        detail=str(e.get("detail", "")),
                        mood=str(e.get("mood", "CURIOUS")),
                        skill_key=e.get("skill_key"),
                    )
                )
        for d in data.get("dialogue") or []:
            if isinstance(d, dict):
                self.dialogue.append(dict(d))
        for k, s in (data.get("skill_counts") or {}).items():
            if isinstance(s, dict):
                self._skill_counts[str(k)] = {
                    "attempts": int(s.get("attempts", 0)),
                    "success": int(s.get("success", 0)),
                    "failure": int(s.get("failure", 0)),
                }

    def save_state(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), self.to_persist_dict())

    def load_state(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        self.load_persist_dict(json.loads(p.read_text(encoding="utf-8")))
        return True


@dataclass
class ObjectiveTelemetryRecord:
    """Observable outcome record for one objective attempt."""

    objective_id: str
    title: str
    source: str
    started_s: float
    ended_s: float = 0.0
    outcome: str = "RUNNING"  # RUNNING | SUCCESS | FAILURE | PREEMPTED | CANCELLED
    retries: int = 0
    failure_reason: str = ""
    start_coverage_pct: float = 0.0
    end_coverage_pct: float = 0.0
    steps_planned: int = 1
    steps_completed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.objective_id,
            "title": self.title,
            "source": self.source,
            "started_s": round(self.started_s, 2),
            "duration_s": round(max(0.0, self.ended_s - self.started_s), 2) if self.ended_s >= self.started_s else 0.0,
            "outcome": self.outcome,
            "retries": self.retries,
            "failure_reason": self.failure_reason,
            "coverage_gain_pct": round(self.end_coverage_pct - self.start_coverage_pct, 1),
            "steps_completed": self.steps_completed,
            "steps_planned": self.steps_planned,
        }


class ObjectiveTelemetryLedger:
    """Structured observable telemetry ledger used to audit and improve Duck Brain performance."""

    def __init__(self, *, max_records: int = 120) -> None:
        self.records: deque[ObjectiveTelemetryRecord] = deque(maxlen=max_records)
        self._active: dict[str, ObjectiveTelemetryRecord] = {}
        self.total_retries: int = 0
        self.retry_recoveries: int = 0

    def reset(self) -> None:
        self.records.clear()
        self._active.clear()
        self.total_retries = 0
        self.retry_recoveries = 0

    def on_objective_started(
        self,
        *,
        objective_id: str,
        title: str,
        source: str,
        now_s: float,
        coverage_pct: float,
        steps_planned: int,
    ) -> None:
        if objective_id in self._active:
            return
        self._active[objective_id] = ObjectiveTelemetryRecord(
            objective_id=objective_id,
            title=title,
            source=source,
            started_s=float(now_s),
            start_coverage_pct=float(coverage_pct),
            steps_planned=int(steps_planned),
        )

    def on_step_succeeded(self, objective_id: str) -> None:
        rec = self._active.get(objective_id)
        if rec is not None:
            rec.steps_completed += 1

    def on_step_retried(self, objective_id: str, reason: str = "") -> None:
        self.total_retries += 1
        rec = self._active.get(objective_id)
        if rec is not None:
            rec.retries += 1
            if reason:
                rec.failure_reason = reason

    def on_objective_finished(
        self,
        *,
        objective_id: str,
        outcome: Literal["SUCCESS", "FAILURE", "PREEMPTED", "CANCELLED"],
        now_s: float,
        coverage_pct: float,
        failure_reason: str = "",
    ) -> None:
        rec = self._active.pop(objective_id, None)
        if rec is None:
            return
        rec.ended_s = float(now_s)
        rec.outcome = outcome
        rec.end_coverage_pct = float(coverage_pct)
        if failure_reason:
            rec.failure_reason = failure_reason
        if outcome == "SUCCESS" and rec.retries > 0:
            self.retry_recoveries += 1
        self.records.append(rec)

    def summary(self) -> dict[str, Any]:
        done = [r for r in self.records if r.outcome in ("SUCCESS", "FAILURE")]
        succ = [r for r in done if r.outcome == "SUCCESS"]
        fail = [r for r in done if r.outcome == "FAILURE"]
        verbal_done = [r for r in done if r.source == "VERBAL_COMMAND"]
        verbal_succ = [r for r in verbal_done if r.outcome == "SUCCESS"]
        failure_taxonomy: dict[str, int] = {}
        for r in fail:
            key = r.failure_reason or "unknown"
            failure_taxonomy[key] = failure_taxonomy.get(key, 0) + 1

        avg_dur = (
            sum(max(0.0, r.ended_s - r.started_s) for r in succ) / len(succ)
            if succ
            else 0.0
        )
        return {
            "total_finished": len(done),
            "succeeded": len(succ),
            "failed": len(fail),
            "completion_rate_pct": round(100.0 * len(succ) / len(done), 1) if done else 100.0,
            "verbal_finished": len(verbal_done),
            "verbal_completion_rate_pct": round(100.0 * len(verbal_succ) / len(verbal_done), 1)
            if verbal_done
            else 100.0,
            "total_retries": self.total_retries,
            "retry_recoveries": self.retry_recoveries,
            "retry_recovery_rate_pct": round(100.0 * self.retry_recoveries / self.total_retries, 1)
            if self.total_retries > 0
            else 100.0,
            "avg_completion_s": round(avg_dur, 2),
            "failure_taxonomy": failure_taxonomy,
            "recent_records": [r.to_dict() for r in list(self.records)[-12:]],
        }

    def to_persist_dict(self) -> dict[str, Any]:
        return {
            "schema": "microduck_telemetry_ledger_v1",
            "total_retries": self.total_retries,
            "retry_recoveries": self.retry_recoveries,
            "records": [
                {
                    "objective_id": r.objective_id,
                    "title": r.title,
                    "source": r.source,
                    "started_s": r.started_s,
                    "ended_s": r.ended_s,
                    "outcome": r.outcome,
                    "retries": r.retries,
                    "failure_reason": r.failure_reason,
                    "start_coverage_pct": r.start_coverage_pct,
                    "end_coverage_pct": r.end_coverage_pct,
                    "steps_planned": r.steps_planned,
                    "steps_completed": r.steps_completed,
                }
                for r in self.records
            ],
        }

    def load_persist_dict(self, data: dict[str, Any]) -> None:
        self.reset()
        self.total_retries = int(data.get("total_retries", 0))
        self.retry_recoveries = int(data.get("retry_recoveries", 0))
        for rec in data.get("records") or []:
            if isinstance(rec, dict):
                self.records.append(
                    ObjectiveTelemetryRecord(
                        objective_id=str(rec.get("objective_id", "")),
                        title=str(rec.get("title", "")),
                        source=str(rec.get("source", "INTRINSIC_DRIVE")),
                        started_s=float(rec.get("started_s", 0.0)),
                        ended_s=float(rec.get("ended_s", 0.0)),
                        outcome=str(rec.get("outcome", "SUCCESS")),
                        retries=int(rec.get("retries", 0)),
                        failure_reason=str(rec.get("failure_reason", "")),
                        start_coverage_pct=float(rec.get("start_coverage_pct", 0.0)),
                        end_coverage_pct=float(rec.get("end_coverage_pct", 0.0)),
                        steps_planned=int(rec.get("steps_planned", 1)),
                        steps_completed=int(rec.get("steps_completed", 0)),
                    )
                )

    def save_state(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), self.to_persist_dict())

    def load_state(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        self.load_persist_dict(json.loads(p.read_text(encoding="utf-8")))
        return True
