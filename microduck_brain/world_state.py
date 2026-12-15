"""
Perception and WorldState sanitization for Tier 2.
Implements dual-threshold Schmitt triggers and temporal debouncers
to eliminate sensor noise and token flickering.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import math
from typing import Any, Literal, Optional

from .cognitive_memory import AllocentricSpatialMap

StateLevel = Literal["LOW", "MEDIUM", "HIGH"]


@dataclass
class RememberedObject:
    """Short-term egocentric spatial memory entry for an object that left camera FOV."""

    label: str
    bearing_rad: float
    range_m: float
    last_seen_ts: float
    confidence: float = 1.0


class SpatialObjectMemory:
    """Egocentric short-term spatial memory with yaw integration and exponential confidence decay.

    Prevents instant camera-FOV amnesia: when Microduck turns away from the red ball or a person,
    it still remembers where they were (updated via IMU gyro yaw integration) until confidence decays.
    """

    def __init__(self, *, half_life_s: float = 20.0, min_confidence: float = 0.12) -> None:
        self.half_life_s = max(1.0, float(half_life_s))
        self.min_confidence = float(min_confidence)
        self._entries: dict[str, RememberedObject] = {}

    @staticmethod
    def _wrap(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def observe(self, label: str, bearing_rad: float, range_m: float, now_s: float) -> None:
        self._entries[label] = RememberedObject(
            label=label,
            bearing_rad=self._wrap(float(bearing_rad)),
            range_m=max(0.05, float(range_m)),
            last_seen_ts=float(now_s),
            confidence=1.0,
        )

    def integrate_yaw_delta(self, dyaw_rad: float) -> None:
        """Rotate remembered egocentric bearings opposite to Microduck's body yaw rotation."""
        if abs(dyaw_rad) < 1e-6:
            return
        for entry in self._entries.values():
            entry.bearing_rad = self._wrap(entry.bearing_rad - float(dyaw_rad))

    def get(self, label: str, now_s: float) -> Optional[RememberedObject]:
        entry = self._entries.get(label)
        if entry is None:
            return None
        age = max(0.0, float(now_s) - entry.last_seen_ts)
        conf = 0.5 ** (age / self.half_life_s)
        if conf < self.min_confidence:
            self._entries.pop(label, None)
            return None
        entry.confidence = conf
        return entry

    def snapshot(self, now_s: float) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for lbl in list(self._entries.keys()):
            e = self.get(lbl, now_s)
            if e is not None:
                out[lbl] = {
                    "bearing_rad": round(e.bearing_rad, 3),
                    "range_m": round(e.range_m, 3),
                    "confidence": round(e.confidence, 3),
                    "age_s": round(max(0.0, float(now_s) - e.last_seen_ts), 2),
                }
        return out


class SchmittTrigger:
    """
    Dual-threshold hysteresis filter for continuous signals.
    Prevents token flip-flopping at boundaries.
    """

    def __init__(
        self,
        low_threshold: float,
        high_threshold: float,
        initial_state: StateLevel = "LOW",
    ):
        if low_threshold >= high_threshold:
            raise ValueError(
                f"low_threshold ({low_threshold}) must be strictly less than high_threshold ({high_threshold})"
            )
        self.low_th = low_threshold
        self.high_th = high_threshold
        self.state: StateLevel = initial_state

    def update(self, measurement: float) -> StateLevel:
        if self.state == "LOW" and measurement >= self.high_th:
            self.state = "HIGH"
        elif self.state == "HIGH" and measurement <= self.low_th:
            self.state = "LOW"
        return self.state


class MultiLevelSchmittTrigger:
    """
    Three-state hysteresis filter (LOW, MEDIUM, HIGH) for stability and roughness.
    """

    def __init__(
        self,
        low_to_med: float = 0.35,
        med_to_low: float = 0.25,
        med_to_high: float = 0.65,
        high_to_med: float = 0.50,
        initial_state: StateLevel = "LOW",
    ):
        self.low_to_med = low_to_med
        self.med_to_low = med_to_low
        self.med_to_high = med_to_high
        self.high_to_med = high_to_med
        self.state: StateLevel = initial_state

    def update(self, measurement: float) -> StateLevel:
        if self.state == "LOW":
            if measurement >= self.med_to_high:
                self.state = "HIGH"
            elif measurement >= self.low_to_med:
                self.state = "MEDIUM"
        elif self.state == "MEDIUM":
            if measurement >= self.med_to_high:
                self.state = "HIGH"
            elif measurement <= self.med_to_low:
                self.state = "LOW"
        elif self.state == "HIGH":
            if measurement <= self.med_to_low:
                self.state = "LOW"
            elif measurement <= self.high_to_med:
                self.state = "MEDIUM"
        return self.state


class TemporalDebouncer:
    """
    Sliding-window majority filter for noisy boolean or detection signals.
    Requires state persistence across a rolling window before updating output.
    """

    def __init__(self, window_size: int = 5, required_ratio: float = 0.8):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not (0.0 <= required_ratio <= 1.0):
            raise ValueError("required_ratio must be between 0.0 and 1.0")

        self.window: deque[bool] = deque(maxlen=window_size)
        self.required_ratio = required_ratio

    def update(self, raw_detection: bool) -> bool:
        self.window.append(bool(raw_detection))
        if len(self.window) < self.window.maxlen:
            # During warmup, evaluate over available samples
            ratio = sum(self.window) / len(self.window)
            return ratio >= self.required_ratio
        ratio = sum(self.window) / len(self.window)
        return ratio >= self.required_ratio

    def reset(self) -> None:
        self.window.clear()


class WorldState:
    """Sanitized world state holding perception debouncers and hysteresis filters."""

    def __init__(self) -> None:
        self.stability_trigger = MultiLevelSchmittTrigger(
            low_to_med=0.35, med_to_low=0.25, med_to_high=0.65, high_to_med=0.50, initial_state="HIGH"
        )
        self.roughness_trigger = MultiLevelSchmittTrigger(
            low_to_med=0.35, med_to_low=0.25, med_to_high=0.65, high_to_med=0.50, initial_state="LOW"
        )
        self.battery_trigger = SchmittTrigger(low_threshold=6.5, high_threshold=6.8, initial_state="HIGH")
        self.thermal_warn_trigger = SchmittTrigger(low_threshold=54.0, high_threshold=58.0, initial_state="LOW")
        self.thermal_crit_trigger = SchmittTrigger(low_threshold=64.0, high_threshold=68.0, initial_state="LOW")
        self.ball_debouncer = TemporalDebouncer(window_size=5, required_ratio=0.8)
        self.obstacle_debouncer = TemporalDebouncer(window_size=5, required_ratio=0.8)
        self.person_debouncer = TemporalDebouncer(window_size=4, required_ratio=0.75)
        self.cliff_debouncer = TemporalDebouncer(window_size=3, required_ratio=0.66)

        self.stability: StateLevel = "HIGH"
        self.roughness: StateLevel = "LOW"
        self.ball_visible: bool = False
        self.obstacle_close: bool = False
        self.cliff_detected: bool = False
        self.battery_volts: float = 7.4
        self.battery_percent: float = 100.0
        self.is_brownout_risk: bool = False
        self.servo_max_temp_c: float = 34.0
        self.is_thermal_warn: bool = False
        self.is_thermal_critical: bool = False
        self.is_fallen: bool = False
        self.is_limp: bool = False
        self.forward_clearance_m: float = 2.0
        self.tilt_deg: float = 0.0
        self.is_near_fall: bool = False

        # Visual tracking & rich scene perception state
        self.target_locked: bool = False
        self.visual_bearing_rad: float = 0.0
        self.visual_range_m: float = 1.0
        self.visual_track_id: int | None = None
        self.person_visible: bool = False
        self.person_bearing_rad: float = 0.0
        self.person_range_m: float = 2.5
        self.person_waving: bool = False
        self.novel_object_label: Optional[str] = None
        self.novel_object_bearing_rad: float = 0.0
        self.novel_object_range_m: float = 2.0

        # Audio perception cues
        self.heard_sound_bearing_rad: Optional[float] = None
        self.last_heard_utterance: Optional[str] = None
        self.last_heard_ts: float = 0.0

        # Latest 8x8 ToF depth matrix (mm) + 3-sector clearance for open-space turning & dashboard telemetry
        self.tof_rows: int = 8
        self.tof_cols: int = 8
        self.tof_grid: list[int] = [2000] * 64
        self.tof_left_clearance_m: float = 2.0
        self.tof_center_clearance_m: float = 2.0
        self.tof_right_clearance_m: float = 2.0

        # Egocentric short-term spatial memory + persistent 2D allocentric cognitive map
        self.spatial_memory = SpatialObjectMemory(half_life_s=20.0)
        self.spatial_map = AllocentricSpatialMap(size_m=4.0, resolution_m=0.10, landmark_half_life_s=65.0)
        self._last_world_ts: float = 0.0

    def update_orientation(self, roll: float, pitch: float) -> StateLevel:
        """Update stability, near-fall arrest, and autonomous fall-recovery flag from IMU roll/pitch."""
        # Exact spherical tilt angle from gravity z-component: cos(tilt) = cos(roll) * cos(pitch)
        cos_tilt = max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch)))
        tilt_rad = math.acos(cos_tilt)
        self.tilt_deg = math.degrees(tilt_rad)
        self.is_near_fall = (self.tilt_deg > 25.0)
        # Latch fall state above 58 deg tilt; clear cleanly once upright below 38 deg
        if self.tilt_deg > 58.0:
            self.is_fallen = True
        elif self.tilt_deg < 38.0:
            self.is_fallen = False
        # Higher deviation means lower stability metric
        stability_score = max(0.0, 1.0 - tilt_rad)
        self.stability = self.stability_trigger.update(stability_score)
        return self.stability

    def update_roughness(self, imu_variance: float) -> StateLevel:
        """Update surface roughness estimate from IMU high-frequency variance."""
        self.roughness = self.roughness_trigger.update(imu_variance)
        return self.roughness

    def update_ball_visible(self, raw_detected: bool) -> bool:
        """Update debounced ball visibility."""
        self.ball_visible = self.ball_debouncer.update(raw_detected)
        return self.ball_visible

    def update_obstacle_close(self, raw_detected: bool) -> bool:
        """Update debounced obstacle proximity."""
        self.obstacle_close = self.obstacle_debouncer.update(raw_detected)
        return self.obstacle_close

    def update_battery_voltage(self, volts: float, percent: Optional[float] = None) -> bool:
        """Updates battery level and evaluates brownout lockout trigger."""
        self.battery_volts = float(volts)
        if percent is not None:
            self.battery_percent = float(percent)
        # Trigger is LOW when voltage <= 6.5V (brownout risk)
        state = self.battery_trigger.update(self.battery_volts)
        self.is_brownout_risk = (state == "LOW")
        return self.is_brownout_risk

    def update_servo_temperature(self, max_temp_c: float) -> tuple[bool, bool]:
        """Update peak actuator temperature (C) and evaluate thermal throttle / critical flags."""
        self.servo_max_temp_c = float(max_temp_c)
        self.is_thermal_warn = self.thermal_warn_trigger.update(self.servo_max_temp_c) == "HIGH"
        self.is_thermal_critical = self.thermal_crit_trigger.update(self.servo_max_temp_c) == "HIGH"
        return self.is_thermal_warn, self.is_thermal_critical

    def update_person_sighting(
        self,
        raw_detected: bool,
        bearing_rad: float = 0.0,
        range_m: float = 2.5,
        waving: bool = False,
        now_s: Optional[float] = None,
    ) -> bool:
        """Update debounced human presence & waving cue (and persist in spatial memory)."""
        self.person_visible = self.person_debouncer.update(raw_detected)
        if now_s is not None:
            self._last_world_ts = float(now_s)
        if raw_detected:
            self.person_bearing_rad = float(bearing_rad)
            self.person_range_m = float(range_m)
            self.person_waving = bool(waving)
            self.spatial_memory.observe("person", bearing_rad, range_m, self._last_world_ts)
            self.spatial_map.observe_landmark("person", bearing_rad, range_m, self._last_world_ts)
        elif not self.person_visible:
            self.person_waving = False
        return self.person_visible

    def update_novel_object(
        self,
        label: Optional[str],
        bearing_rad: float = 0.0,
        range_m: float = 2.0,
        now_s: Optional[float] = None,
    ) -> None:
        """Register or clear a salient novel object spotted by head-camera vision."""
        if now_s is not None:
            self._last_world_ts = float(now_s)
        self.novel_object_label = label
        if label is not None:
            self.novel_object_bearing_rad = float(bearing_rad)
            self.novel_object_range_m = float(range_m)
            self.spatial_memory.observe(label, bearing_rad, range_m, self._last_world_ts)
            self.spatial_map.observe_landmark(label, bearing_rad, range_m, self._last_world_ts)

    def integrate_yaw_delta(self, dyaw_rad: float, now_s: Optional[float] = None) -> None:
        """Update egocentric spatial object memory as Microduck rotates."""
        if now_s is not None:
            self._last_world_ts = float(now_s)
        self.spatial_memory.integrate_yaw_delta(dyaw_rad)

    def integrate_motion(
        self,
        vx_body: float,
        vy_body: float,
        dyaw_rad: float,
        dt_s: float,
        now_s: Optional[float] = None,
    ) -> None:
        """Advance both egocentric yaw memory and 2D allocentric cognitive map via odometry."""
        if now_s is not None:
            self._last_world_ts = float(now_s)
        self.spatial_memory.integrate_yaw_delta(dyaw_rad)
        self.spatial_map.integrate_motion(vx_body, vy_body, dyaw_rad, dt_s)

    def sync_world_pose(self, x: float, y: float, yaw: float, now_s: Optional[float] = None) -> None:
        """Anchor 2D cognitive map pose (e.g. from visual odometry or simulator state)."""
        if now_s is not None:
            self._last_world_ts = float(now_s)
        self.spatial_map.sync_pose(x, y, yaw)

    def remembered_bearing(self, label: str, now_s: Optional[float] = None) -> Optional[tuple[float, float, float]]:
        """Query `(bearing_rad, range_m, confidence)` from 2D allocentric map first, falling back to polar memory."""
        t = self._last_world_ts if now_s is None else float(now_s)
        lm = self.spatial_map.get_landmark_egocentric(label, t)
        if lm is not None:
            return lm
        e = self.spatial_memory.get(label, t)
        if e is not None:
            return (e.bearing_rad, e.range_m, e.confidence)
        return None

    def best_open_turn_direction(self) -> float:
        """Return +1.0 (turn left) or -1.0 (turn right) toward whichever ToF sector has more open room."""
        return 1.0 if self.tof_left_clearance_m >= self.tof_right_clearance_m else -1.0

    def update_heard_audio(
        self,
        utterance: Optional[str] = None,
        bearing_rad: Optional[float] = None,
        timestamp_s: float = 0.0,
    ) -> None:
        """Record an incoming verbal utterance or localized sound direction."""
        if utterance is not None:
            self.last_heard_utterance = utterance
            self.last_heard_ts = float(timestamp_s)
        if bearing_rad is not None:
            self.heard_sound_bearing_rad = float(bearing_rad)

    def update_from_robot_state(self, state: dict[str, Any]) -> None:
        """Incorporate telemetry frame from Pollen robotd daemon."""
        safety = state.get("safety", {})
        self.is_fallen = bool(safety.get("fallen", False))
        self.is_limp = bool(safety.get("limp", False))

        gravity = safety.get("gravity")
        if isinstance(gravity, (list, tuple)) and len(gravity) == 3:
            gx, gy, gz = float(gravity[0]), float(gravity[1]), float(gravity[2])
            # Trunk frame: upright has gravity pointing down [0, 0, -1]
            roll = math.atan2(gy, -gz) if abs(gz) > 1e-4 or abs(gy) > 1e-4 else 0.0
            norm_yz = math.sqrt(gy**2 + gz**2)
            pitch = math.atan2(-gx, norm_yz) if norm_yz > 1e-4 or abs(gx) > 1e-4 else 0.0
            self.update_orientation(roll, pitch)

        battery = state.get("battery")
        if isinstance(battery, dict) and "volts" in battery:
            self.update_battery_voltage(battery["volts"], battery.get("percent"))
        elif "battery_volts" in state:
            self.update_battery_voltage(float(state["battery_volts"]))

        temps = state.get("servo_temps_c")
        if isinstance(temps, (list, tuple)) and temps:
            self.update_servo_temperature(max(float(t) for t in temps))
        elif "servo_max_temp_c" in state:
            self.update_servo_temperature(float(state["servo_max_temp_c"]))

    def update_from_tof_frame(self, tof: dict[str, Any]) -> float:
        """Incorporate 8x8 matrix distance frame from Pollen tofd daemon."""
        distance_mm = tof.get("distance_mm", [])
        rows = int(tof.get("rows", 8))
        cols = int(tof.get("cols", 8))

        if len(distance_mm) == rows * cols and rows >= 4 and cols >= 4:
            self.tof_rows = rows
            self.tof_cols = cols
            self.tof_grid = [int(d) for d in distance_mm]
            # Extract central 4x4 matrix for forward obstacle gating
            valid_depths_m: list[float] = []
            for r in range(rows // 4, (3 * rows) // 4):
                for c in range(cols // 4, (3 * cols) // 4):
                    idx = r * cols + c
                    d = distance_mm[idx]
                    if d > 10:  # Ignore 0 or invalid negative distance readings
                        valid_depths_m.append(d / 1000.0)

            if valid_depths_m:
                min_center_dist = min(valid_depths_m)
                self.forward_clearance_m = min_center_dist
                self.tof_center_clearance_m = min_center_dist
                self.update_obstacle_close(min_center_dist < 0.30)

                # Compute left & right ToF sector clearances (middle rows) for intelligent open-space turning!
                left_m: list[float] = []
                right_m: list[float] = []
                mid_r0, mid_r1 = rows // 4, (3 * rows) // 4
                for r in range(mid_r0, mid_r1):
                    for c in range(0, cols // 2):
                        d = distance_mm[r * cols + c]
                        if d > 10:
                            left_m.append(d / 1000.0)
                    for c in range(cols // 2, cols):
                        d = distance_mm[r * cols + c]
                        if d > 10:
                            right_m.append(d / 1000.0)
                if left_m:
                    self.tof_left_clearance_m = min(left_m)
                if right_m:
                    self.tof_right_clearance_m = min(right_m)
                # Project full 8-column horizontal ToF azimuth fan into Microduck's 2D cognitive map
                beams: list[tuple[float, float]] = []
                for c in range(cols):
                    col_vals = [
                        distance_mm[r * cols + c] / 1000.0
                        for r in range(mid_r0, mid_r1)
                        if distance_mm[r * cols + c] > 10
                    ]
                    if col_vals:
                        az = math.radians(24.0 - c * (48.0 / max(1, cols - 1)))
                        beams.append((az, min(col_vals)))
                if beams:
                    self.spatial_map.update_from_tof_fan(beams)

                # Bottom-row cliff check: sudden steep drop (> 0.65m looking downward) indicates table edge/stairs
                bottom_depths_m = [
                    distance_mm[(rows - 1) * cols + c] / 1000.0
                    for c in range(cols // 4, (3 * cols) // 4)
                    if distance_mm[(rows - 1) * cols + c] > 10
                ]
                raw_cliff = bool(bottom_depths_m and (sum(bottom_depths_m) / len(bottom_depths_m)) > 0.65 and min_center_dist > 0.45)
                self.cliff_detected = self.cliff_debouncer.update(raw_cliff)
                return min_center_dist

        return self.forward_clearance_m

    def update_visual_tracking(
        self,
        target_locked: bool,
        bearing_rad: float,
        range_m: float,
        track_id: Optional[int] = None,
        now_s: Optional[float] = None,
    ) -> None:
        """Update visual tracking state from vision tracker (and update short-term spatial memory)."""
        if now_s is not None:
            self._last_world_ts = float(now_s)
        locked = bool(target_locked)
        self.target_locked = locked
        self.visual_bearing_rad = float(bearing_rad)
        self.visual_range_m = float(range_m)
        self.visual_track_id = track_id
        if locked:
            self.spatial_memory.observe("red_ball", bearing_rad, range_m, self._last_world_ts)
            self.spatial_map.observe_landmark("red_ball", bearing_rad, range_m, self._last_world_ts)
        self.update_ball_visible(locked)

    def to_dict(self) -> dict[str, Any]:
        """Export sanitized predicate dictionary for Behavior Tree ticks."""
        return {
            "stability": self.stability,
            "roughness": self.roughness,
            "ball_visible": self.ball_visible,
            "obstacle_close": self.obstacle_close,
            "cliff_detected": self.cliff_detected,
            "battery_volts": self.battery_volts,
            "battery_percent": self.battery_percent,
            "is_brownout_risk": self.is_brownout_risk,
            "servo_max_temp_c": self.servo_max_temp_c,
            "is_thermal_warn": self.is_thermal_warn,
            "is_thermal_critical": self.is_thermal_critical,
            "is_fallen": self.is_fallen,
            "is_limp": self.is_limp,
            "forward_clearance_m": self.forward_clearance_m,
            "tof_left_clearance_m": round(self.tof_left_clearance_m, 3),
            "tof_center_clearance_m": round(self.tof_center_clearance_m, 3),
            "tof_right_clearance_m": round(self.tof_right_clearance_m, 3),
            "spatial_memory": self.spatial_memory.snapshot(self._last_world_ts),
            "spatial_map": self.spatial_map.to_snapshot(self._last_world_ts),
            "map_coverage_pct": self.spatial_map.coverage_pct,
            "tilt_deg": self.tilt_deg,
            "is_near_fall": self.is_near_fall,
            "target_locked": self.target_locked,
            "visual_bearing_rad": self.visual_bearing_rad,
            "visual_range_m": self.visual_range_m,
            "visual_track_id": self.visual_track_id,
            "person_visible": self.person_visible,
            "person_bearing_rad": self.person_bearing_rad,
            "person_range_m": self.person_range_m,
            "person_waving": self.person_waving,
            "novel_object_label": self.novel_object_label,
            "last_heard_utterance": self.last_heard_utterance,
            "tof_rows": self.tof_rows,
            "tof_cols": self.tof_cols,
            "tof_grid": list(self.tof_grid),
        }
