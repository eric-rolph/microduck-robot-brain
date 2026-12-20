"""Multi-Object Visual Tracker for Microduck using Roboflow trackers & BIoU.

Based on Alex Bodner's microduck-tracking architecture:
- SORTTracker with Buffered IoU (buffer_ratio=2.0) to hold identity through walking head-bob.
- Velocity EMA in image coordinates to single out moving vs static targets.
- Bearing and range computation for visual servoing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import supervision as sv
from trackers import SORTTracker
from trackers.utils.iou import BIoU


@dataclass
class TrackInfo:
    track_id: int
    class_id: int
    xyxy: np.ndarray
    center_xy: tuple[float, float]
    velocity_ema: tuple[float, float] = (0.0, 0.0)
    age_frames: int = 1
    hits: int = 1
    missed_frames: int = 0
    confidence: float = 0.0


@dataclass
class VisualTrackState:
    active_tracks: dict[int, TrackInfo] = field(default_factory=dict)
    target_track_id: int | None = None
    target_locked: bool = False
    bearing_rad: float = 0.0
    range_m: float = 1.0
    target_class_id: int = 0
    annotated_frame: np.ndarray | None = None


class MicroduckVisualTracker:
    """Visual tracking system managing persistent tracks and visual servoing targets."""

    def __init__(
        self,
        frame_rate: float = 50.0,
        buffer_ratio: float = 2.0,
        image_width: int = 480,
        image_height: int = 480,
        *,
        fovy_deg: float = 90.0,
        real_dimensions: dict[int, float] | None = None,
        max_missed_frames: int = 8,
    ) -> None:
        self.frame_rate = float(frame_rate)
        self.buffer_ratio = float(buffer_ratio)
        self.width = int(image_width)
        self.height = int(image_height)
        self.fovy_deg = float(fovy_deg)
        self.max_missed_frames = int(max_missed_frames)

        # Per-class BIoU-SORT trackers (prevents cross-class ID collisions & instant frame-0 track lock!)
        self._trackers_by_cls: dict[int, SORTTracker] = {}
        self.tracker = self._get_or_create_cls_tracker(0)

        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

        self.tracks: dict[int, TrackInfo] = {}
        self.target_track_id: int | None = None
        self.target_class_id: int = 0

        # Square-pixel pinhole camera: fovy defines vertical focal length fy, and fx == fy!
        fovy_rad = math.radians(self.fovy_deg)
        self.fy = (self.height / 2.0) / math.tan(fovy_rad / 2.0)
        self.fx = self.fy

        # Physical object heights (meters) per class_id
        self.real_dimensions = dict(real_dimensions) if real_dimensions is not None else {
            0: 0.088,  # ball (or 0.12 marker in legacy scenes)
            1: 0.78,   # person (full torso+head)
            2: 0.42,   # goalpost
            3: 0.17,   # block_tower
            4: 0.16,   # cone / slalom pylon
            5: 0.28,   # furniture / obstacle
        }

    def _get_or_create_cls_tracker(self, class_id: int) -> SORTTracker:
        cid = int(class_id)
        trk = self._trackers_by_cls.get(cid)
        if trk is None:
            trk = SORTTracker(
                frame_rate=self.frame_rate,
                minimum_consecutive_frames=1,
                iou=BIoU(buffer_ratio=self.buffer_ratio),
            )
            self._trackers_by_cls[cid] = trk
        return trk

    def reset(self) -> None:
        self._trackers_by_cls.clear()
        self.tracker = self._get_or_create_cls_tracker(0)
        self.tracks.clear()
        self.target_track_id = None

    def get_best_track_for_class(self, class_id: int) -> tuple[TrackInfo, float, float] | None:
        """Return `(track, flu_bearing_rad_left_pos, range_m)` for best active track of `class_id`."""
        cands = [t for t in self.tracks.values() if t.class_id == class_id and t.missed_frames <= 2]
        if not cands:
            return None
        # Prefer confirmed tracks closest to image center
        cands.sort(key=lambda t: (-min(t.hits, 3), abs(t.center_xy[0] - self.width * 0.5)))
        best = cands[0]
        dx = best.center_xy[0] - (self.width * 0.5)
        bearing_flu_rad = -math.atan2(dx, self.fx)  # +left robotics FLU convention
        bw = max(4.0, float(best.xyxy[2] - best.xyxy[0]))
        bh = max(4.0, float(best.xyxy[3] - best.xyxy[1]))
        # Bottom-cropped sphere close to feet uses horizontal diameter so range stays accurate!
        bottom_cropped = float(best.xyxy[3]) >= (self.height - 4.0)
        span_px = bw if (class_id == 0 and bottom_cropped) else (max(bw, bh) if class_id == 0 else bh)
        real_dim = self.real_dimensions.get(class_id, 0.10)
        range_m = float(np.clip((self.fy * real_dim) / max(4.0, span_px), 0.10, 3.0))
        return best, bearing_flu_rad, range_m

    def set_target_class(self, class_id: int) -> None:
        """Set which class to lock onto."""
        if self.target_class_id != class_id:
            self.target_class_id = class_id
            self.target_track_id = None

    def update(
        self,
        detections: sv.Detections,
        rgb_frame: np.ndarray | None = None,
    ) -> VisualTrackState:
        """Update per-class BIoU-SORT trackers with new detections and return current visual tracking state."""
        current_track_ids: set[int] = set()
        tracked_chunks: list[sv.Detections] = []

        if len(detections) > 0:
            cids_arr = (
                detections.class_id.astype(int)
                if detections.class_id is not None
                else np.zeros(len(detections), dtype=int)
            )
            present_cids = sorted({int(c) for c in cids_arr})
        else:
            cids_arr = np.zeros(0, dtype=int)
            present_cids = []

        all_cids = sorted(set(self._trackers_by_cls.keys()) | set(present_cids))
        for cid in all_cids:
            sub_tracker = self._get_or_create_cls_tracker(cid)
            if cid in present_cids:
                mask = cids_arr == cid
                sub_dets = detections[mask]
                sub_tracked = sub_tracker.update(sub_dets)
            else:
                sub_tracked = sub_tracker.update(sv.Detections.empty())

            if len(sub_tracked) == 0 or sub_tracked.tracker_id is None:
                continue

            valid_local_ids = []
            for i, raw_tid in enumerate(sub_tracked.tracker_id):
                local_tid = int(raw_tid)
                if local_tid < 0:
                    local_tid = 90000 + i
                tid = cid * 100000 + local_tid
                valid_local_ids.append(tid)
                current_track_ids.add(tid)
                box = sub_tracked.xyxy[i]
                cx = float(box[0] + box[2]) / 2.0
                cy = float(box[1] + box[3]) / 2.0
                conf_i = float(sub_tracked.confidence[i]) if sub_tracked.confidence is not None else 0.0
                if tid in self.tracks:
                    prev = self.tracks[tid]
                    dt = 1.0 / self.frame_rate
                    vx = (cx - prev.center_xy[0]) / dt
                    vy = (cy - prev.center_xy[1]) / dt
                    ema_vx = 0.7 * prev.velocity_ema[0] + 0.3 * vx
                    ema_vy = 0.7 * prev.velocity_ema[1] + 0.3 * vy

                    prev.xyxy = box
                    prev.class_id = cid
                    prev.center_xy = (cx, cy)
                    prev.velocity_ema = (ema_vx, ema_vy)
                    prev.age_frames += 1
                    prev.hits += 1
                    prev.missed_frames = 0
                    prev.confidence = conf_i
                else:
                    self.tracks[tid] = TrackInfo(
                        track_id=tid,
                        class_id=cid,
                        xyxy=box,
                        center_xy=(cx, cy),
                        velocity_ema=(0.0, 0.0),
                        age_frames=1,
                        hits=1,
                        missed_frames=0,
                        confidence=conf_i,
                    )
            sub_tracked.tracker_id = np.asarray(valid_local_ids, dtype=int)
            sub_tracked.class_id = np.full(len(sub_tracked), cid, dtype=int)
            tracked_chunks.append(sub_tracked)

        tracked = sv.Detections.merge(tracked_chunks) if tracked_chunks else sv.Detections.empty()

        # Prune stale tracks using consecutive missed_frames (never leaks or freezes!)
        stale_ids = [tid for tid in self.tracks if tid not in current_track_ids]
        for tid in stale_ids:
            self.tracks[tid].missed_frames += 1
            if self.tracks[tid].missed_frames > self.max_missed_frames:
                del self.tracks[tid]

        # Target selection / locking logic
        target_locked = False
        bearing_rad = 0.0
        range_m = 1.2

        # Check if current locked target is still active
        if self.target_track_id is not None and self.target_track_id not in self.tracks:
            self.target_track_id = None

        # Lock onto best track matching target class
        if self.target_track_id is None:
            confirmed = [
                t for t in self.tracks.values()
                if t.class_id == self.target_class_id and t.hits >= 1 and t.track_id >= 0
            ]
            candidates = confirmed if confirmed else [
                t for t in self.tracks.values()
                if t.class_id == self.target_class_id and t.hits >= 1
            ]
            if candidates:
                # Pick the candidate closest to image center
                candidates.sort(key=lambda c: abs(c.center_xy[0] - self.width / 2.0))
                self.target_track_id = candidates[0].track_id

        if self.target_track_id is not None and self.target_track_id in self.tracks:
            target_track = self.tracks[self.target_track_id]
            target_locked = True

            # Compute horizontal bearing error (radians)
            # Positive bearing = target is to the right
            cx = target_track.center_xy[0]
            dx = cx - (self.width / 2.0)
            bearing_rad = math.atan2(dx, self.fx)

            # Compute range estimate from bounding box height
            box = target_track.xyxy
            box_h = max(4.0, float(box[3] - box[1]))
            real_dim = self.real_dimensions.get(self.target_class_id, 0.10)
            range_m = float(np.clip((self.fy * real_dim) / box_h, 0.08, 3.0))

        # Annotate RGB frame if provided
        annotated = None
        if rgb_frame is not None:
            annotated = rgb_frame.copy()
            if len(tracked) > 0 and tracked.tracker_id is not None:
                labels = []
                for tid in tracked.tracker_id:
                    tid_int = int(tid)
                    disp_id = tid_int + 1 if tid_int >= 0 else 1
                    is_locked = (tid_int == self.target_track_id)
                    labels.append(f"ID:{disp_id} {'[LOCKED]' if is_locked else ''}")
                annotated = self.box_annotator.annotate(annotated, tracked)
                annotated = self.label_annotator.annotate(annotated, tracked, labels=labels)

        return VisualTrackState(
            active_tracks=self.tracks,
            target_track_id=self.target_track_id,
            target_locked=target_locked,
            bearing_rad=bearing_rad,
            range_m=range_m,
            target_class_id=self.target_class_id,
            annotated_frame=annotated,
        )
