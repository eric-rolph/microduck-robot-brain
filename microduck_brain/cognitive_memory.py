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
import math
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
    """Persistent 2D world-frame landmark pinned inside Microduck's cognitive map."""

    label: str
    x: float
    y: float
    last_seen_ts: float
    observations: int = 1
    confidence: float = 1.0


class AllocentricSpatialMap:
    """2D allocentric mental map of Microduck's environment (free, visited, obstacle, landmarks)."""

    def __init__(
        self,
        *,
        size_m: float = 4.0,
        resolution_m: float = 0.10,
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

        # Dual pose tracking: pure onboard dead-reckoning (`odom_*`) vs optional simulator ground truth (`gt_*`)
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
        self.trail.clear()
        self.landmarks.clear()
        self.planned_path.clear()
        self._last_frontier_xy = None
        self._mark_visited_footprint(0.0, 0.0)
        self.trail.append((0.0, 0.0))
        self._last_trail_xy = (0.0, 0.0)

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

    def integrate_motion(self, vx_body: float, vy_body: float, dyaw_rad: float, dt_s: float) -> None:
        """Advance pure onboard dead-reckoning pose via body-frame velocity + IMU gyro yaw delta."""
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

    def update_from_tof_fan(
        self,
        beams: list[tuple[float, float]],
        *,
        max_range_m: float = 1.85,
    ) -> None:
        """Bayesian log-odds occupancy update for an N-beam ToF azimuth fan `[(rel_angle_rad, dist_m), ...]`."""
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
        """Pin or EMA-update a world-frame landmark from an egocentric camera/audio sighting."""
        r = max(0.06, min(3.2, float(range_m)))
        ang = self.pose_yaw + float(bearing_rad)
        wx = float(np.clip(self.pose_x + r * math.cos(ang), -self.half_m + 0.08, self.half_m - 0.08))
        wy = float(np.clip(self.pose_y + r * math.sin(ang), -self.half_m + 0.08, self.half_m - 0.08))
        prev = self.landmarks.get(label)
        if prev is not None and (float(now_s) - prev.last_seen_ts) < 12.0:
            # Fast EMA tracks moving objects (rolling ball, walking human) smoothly
            alpha = 0.55
            wx = alpha * wx + (1.0 - alpha) * prev.x
            wy = alpha * wy + (1.0 - alpha) * prev.y
            lm = WorldLandmark(
                label=label,
                x=wx,
                y=wy,
                last_seen_ts=float(now_s),
                observations=prev.observations + 1,
                confidence=1.0,
            )
        else:
            lm = WorldLandmark(label=label, x=wx, y=wy, last_seen_ts=float(now_s), observations=1, confidence=1.0)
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

    def plan_path_to(
        self,
        goal_x: float,
        goal_y: float,
        *,
        inflate_radius_cells: int = 1,
    ) -> list[tuple[float, float]]:
        """8-connected A* shortest path on the Bayesian occupancy grid with obstacle clearance inflation."""
        start = self.world_to_cell(self.pose_x, self.pose_y)
        goal = self.world_to_cell(goal_x, goal_y)
        if start is None or goal is None:
            return [(float(goal_x), float(goal_y))]
        if start == goal:
            self.planned_path = [(float(goal_x), float(goal_y))]
            return list(self.planned_path)

        n = self.grid_n
        obs = self.grid == CELL_OBSTACLE
        inflated = obs.copy()
        if inflate_radius_cells > 0:
            for dy in range(-inflate_radius_cells, inflate_radius_cells + 1):
                for dx in range(-inflate_radius_cells, inflate_radius_cells + 1):
                    if dx == 0 and dy == 0:
                        continue
                    y0 = max(0, dy)
                    y1 = min(n, n + dy)
                    x0 = max(0, dx)
                    x1 = min(n, n + dx)
                    inflated[y0:y1, x0:x1] |= obs[y0 - dy : y1 - dy, x0 - dx : x1 - dx]

        # Always keep robot's immediate start cell and requested goal cell traversable
        inflated[start[1], start[0]] = False
        inflated[goal[1], goal[0]] = False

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
        while open_heap and expanded < 1400:
            _, cg, cx, cy = heapq.heappop(open_heap)
            if (cx, cy) == goal:
                found = True
                break
            if cg > g_cost.get((cx, cy), 1e9) + 1e-6:
                continue
            expanded += 1
            for dx, dy, step_c in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (1 <= nx < n - 1 and 1 <= ny < n - 1):
                    continue
                if inflated[ny, nx]:
                    continue
                # Gentle penalty for unknown cells (prefer verified free space, but allow frontier transit)
                cell_pen = 0.25 if self.grid[ny, nx] == CELL_UNKNOWN else 0.0
                ng = cg + step_c + cell_pen
                if ng < g_cost.get((nx, ny), 1e9):
                    g_cost[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    heapq.heappush(open_heap, (ng + math.hypot(gx - nx, gy - ny), ng, nx, ny))

        if not found:
            self.planned_path = [(float(goal_x), float(goal_y))]
            return list(self.planned_path)

        cells: list[tuple[int, int]] = []
        cur = goal
        while cur != start:
            cells.append(cur)
            cur = came_from[cur]
        cells.reverse()
        # Subsample every 2nd cell for smooth waypoint steering, always keeping the exact goal
        world_pts = [self.cell_to_world(c[0], c[1]) for c in cells[::2]]
        if not world_pts or math.hypot(world_pts[-1][0] - goal_x, world_pts[-1][1] - goal_y) > 0.05:
            world_pts.append((float(goal_x), float(goal_y)))
        self.planned_path = [(round(p[0], 3), round(p[1], 3)) for p in world_pts]
        return list(self.planned_path)

    def next_waypoint_bearing(self, goal_x: float, goal_y: float) -> tuple[float, float, tuple[float, float]]:
        """Plan A* path around obstacles to `(goal_x, goal_y)` and return `(bearing_rad, goal_dist_m, lookahead_xy)`."""
        goal_dist = math.hypot(goal_x - self.pose_x, goal_y - self.pose_y)
        path = self.plan_path_to(goal_x, goal_y)
        # Pure-pursuit lookahead: pick first waypoint >= 0.22 m ahead along the A* path
        look = path[-1]
        for pt in path:
            if math.hypot(pt[0] - self.pose_x, pt[1] - self.pose_y) >= 0.22:
                look = pt
                break
        bearing = _wrap_angle(math.atan2(look[1] - self.pose_y, look[0] - self.pose_x) - self.pose_yaw)
        return bearing, goal_dist, look

    def suggest_frontier_bearing(self) -> tuple[float, float, tuple[float, float]]:
        """Pick an unexplored reachable frontier cell and route around obstacles via A*.

        Returns `(bearing_rad, dist_m, (frontier_x, frontier_y))`.
        """
        best_score = -1e9
        best_xy = (self.pose_x + 0.6 * math.cos(self.pose_yaw), self.pose_y + 0.6 * math.sin(self.pose_yaw))
        best_dist = 0.6

        # Search interior reachable band (-1.45 m to +1.45 m inside typical 3.3 m arena)
        margin = max(2, int(round((self.half_m - 1.45) / self.resolution_m)))
        g = self.grid
        n = self.grid_n

        for cy in range(margin, n - margin, 2):
            for cx in range(margin, n - margin, 2):
                val = int(g[cy, cx])
                if val in (CELL_VISITED, CELL_OBSTACLE):
                    continue
                patch = g[max(0, cy - 1) : min(n, cy + 2), max(0, cx - 1) : min(n, cx + 2)]
                if np.any(patch == CELL_OBSTACLE):
                    continue
                wx, wy = self.cell_to_world(cx, cy)
                dist = math.hypot(wx - self.pose_x, wy - self.pose_y)
                if dist < 0.35 or dist > 2.2:
                    continue
                bearing = _wrap_angle(math.atan2(wy - self.pose_y, wx - self.pose_x) - self.pose_yaw)
                unknown_bonus = 1.4 if val == CELL_UNKNOWN else 0.7
                forward_bonus = 0.45 * math.cos(bearing)
                dist_score = -0.35 * abs(dist - 0.85)
                score = unknown_bonus + forward_bonus + dist_score
                if score > best_score:
                    best_score = score
                    best_xy = (wx, wy)
                    best_dist = dist

        self._last_frontier_xy = best_xy
        bearing, _, _ = self.next_waypoint_bearing(best_xy[0], best_xy[1])
        return bearing, best_dist, best_xy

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
            if skill_key is None or skill_key.lower() in ep.title.lower() or skill_key.lower() in ep.detail.lower():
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
