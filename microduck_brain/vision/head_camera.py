"""Head Camera Rendering & Object Detection for Microduck.

Provides:
  - Camera frame rendering from ``head_camera`` (90 deg FOV, pitch tilted 25 deg)
  - ``HeadCameraOnnxDetector``: standalone pure-RGB YOLO11n ONNX detector for
    real Raspberry Pi CM4 cameras or MuJoCo ``render_rgb()`` frames (requires only
    ``numpy``, ``onnxruntime``, and ``supervision`` — no ``torch`` or ``ultralytics``).
  - ``HeadCamera``: MuJoCo interface supporting both ``rgb_onnx`` (100% RGB-only,
    no ground-truth cheats) and ``seg`` (MuJoCo segmentation ground truth for
    evaluation / IoU verification).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import mujoco
import numpy as np
import onnxruntime as ort
import supervision as sv

DetectorMode = Literal["seg", "rgb_onnx", "auto"]

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VISION_ONNX_PATH: Path = _REPO_ROOT / "models" / "head_camera_detector.onnx"
CLASS_NAMES: tuple[str, ...] = ("marker", "obstacle_box", "container")


def compute_box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two ``[x1, y1, x2, y2]`` bounding boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


def _resize_rgb_bilinear(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Resize ``(H, W, 3)`` uint8 RGB array using Pillow if installed, else NumPy."""
    h, w = img.shape[:2]
    if h == new_h and w == new_w:
        return img
    try:
        from PIL import Image

        return np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)
    except ImportError:
        y_idx = np.clip(np.round(np.linspace(0, h - 1, new_h)).astype(np.int32), 0, h - 1)
        x_idx = np.clip(np.round(np.linspace(0, w - 1, new_w)).astype(np.int32), 0, w - 1)
        return img[np.ix_(y_idx, x_idx)]


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy class-local Non-Maximum Suppression in pure NumPy."""
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


class HeadCameraOnnxDetector:
    """Standalone RGB-only YOLO11n ONNX detector for Microduck's head camera.

    Runs via ``onnxruntime`` on CPU (1-2 threads by default so Core 4 ``robotd`` stays
    uncontended on Raspberry Pi CM4).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        intra_op_threads: int = 2,
    ) -> None:
        resolved = Path(
            model_path
            or os.environ.get("MICRODUCK_VISION_ONNX", "")
            or DEFAULT_VISION_ONNX_PATH
        ).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Head-camera ONNX detector not found: {resolved}")

        self.model_path = resolved
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_names = list(CLASS_NAMES)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 480
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 480

    def _preprocess(self, rgb: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Letterbox ``(H, W, 3)`` RGB uint8 to ``(1, 3, input_h, input_w)`` float32."""
        h, w = rgb.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        pad_x = (self.input_w - new_w) / 2.0
        pad_y = (self.input_h - new_h) / 2.0

        resized = _resize_rgb_bilinear(rgb, new_w, new_h)
        if new_w == self.input_w and new_h == self.input_h:
            canvas = resized
        else:
            canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
            x0 = int(round(pad_x))
            y0 = int(round(pad_y))
            canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized

        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        return blob[None, ...], scale, pad_x, pad_y

    def detect(
        self,
        rgb: np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> sv.Detections:
        """Run RGB-only object detection on a ``(H, W, 3)`` uint8 RGB image."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB frame, got shape {rgb.shape}")
        h, w = rgb.shape[:2]
        conf_thr = self.conf_threshold if conf_threshold is None else conf_threshold
        iou_thr = self.iou_threshold if iou_threshold is None else iou_threshold

        blob, scale, pad_x, pad_y = self._preprocess(rgb)
        raw = self.session.run(None, {self.input_name: blob})[0]
        # Ultralytics YOLO11 export shape: (1, 4 + nc, N) -> transpose to (N, 4 + nc)
        preds = np.asarray(raw[0], dtype=np.float32).T
        if preds.ndim != 2 or preds.shape[1] < 5:
            return sv.Detections.empty()

        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(preds)), class_ids]
        mask = confidences >= conf_thr
        if not np.any(mask):
            return sv.Detections.empty()

        preds = preds[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = np.clip((cx - bw * 0.5 - pad_x) / scale, 0.0, float(w))
        y1 = np.clip((cy - bh * 0.5 - pad_y) / scale, 0.0, float(h))
        x2 = np.clip((cx + bw * 0.5 - pad_x) / scale, 0.0, float(w))
        y2 = np.clip((cy + bh * 0.5 - pad_y) / scale, 0.0, float(h))
        xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        final_boxes: list[np.ndarray] = []
        final_confs: list[float] = []
        final_cids: list[int] = []
        for cid in np.unique(class_ids):
            idx = np.where(class_ids == cid)[0]
            keep = _nms_xyxy(xyxy[idx], confidences[idx], iou_thr)
            for k in keep:
                j = int(idx[k])
                if (xyxy[j, 2] - xyxy[j, 0]) >= 4.0 and (xyxy[j, 3] - xyxy[j, 1]) >= 4.0:
                    final_boxes.append(xyxy[j])
                    final_confs.append(float(confidences[j]))
                    final_cids.append(int(cid))

        if not final_boxes:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=np.asarray(final_boxes, dtype=np.float32),
            confidence=np.asarray(final_confs, dtype=np.float32),
            class_id=np.asarray(final_cids, dtype=np.int32),
        )


class HeadCamera:
    """Microduck Head-Camera vision interface."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera_name: str = "head_camera",
        width: int = 480,
        height: int = 480,
        *,
        detector_mode: DetectorMode = "seg",
        onnx_model_path: str | Path | None = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> None:
        self.model = model
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.detector_mode: DetectorMode = detector_mode

        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model.")

        self.rgb_renderer = mujoco.Renderer(model, height=height, width=width)
        self.seg_renderer = mujoco.Renderer(model, height=height, width=width)
        self.seg_renderer.enable_segmentation_rendering()

        # Class body mappings: 0=marker, 1=red_box, 2=container
        self.class_names = list(CLASS_NAMES)
        self.target_bodies = {
            0: "marker",
            1: "red_obstacle_box",
            2: "transparent_container",
        }

        self.class_geom_ids: dict[int, set[int]] = {}
        for class_id, body_name in self.target_bodies.items():
            b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            geoms = set()
            if b_id >= 0:
                for g_id in range(model.ngeom):
                    if model.geom_bodyid[g_id] == b_id:
                        geoms.add(g_id)
            self.class_geom_ids[class_id] = geoms

        # Optional RGB-only ONNX detector (zero ground-truth segmentation cheats)
        self.onnx_detector: Optional[HeadCameraOnnxDetector] = None
        if detector_mode == "rgb_onnx":
            self.onnx_detector = HeadCameraOnnxDetector(
                onnx_model_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
        elif detector_mode == "auto":
            try:
                self.onnx_detector = HeadCameraOnnxDetector(
                    onnx_model_path,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                )
            except FileNotFoundError:
                self.onnx_detector = None

        # Camera intrinsic approximation: fovy is typically 90 deg
        fovy_deg = 90.0
        fovy_rad = np.radians(fovy_deg)
        self.fy = (self.height / 2.0) / np.tan(fovy_rad / 2.0)
        self.fx = (self.width / 2.0) / np.tan(fovy_rad / 2.0)

    def render_rgb(self, data: mujoco.MjData) -> np.ndarray:
        """Render RGB frame from head camera (H, W, 3) uint8."""
        self.rgb_renderer.update_scene(data, camera=self.camera_name)
        return self.rgb_renderer.render()

    def detect_objects_rgb(
        self,
        data_or_rgb: mujoco.MjData | np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> sv.Detections:
        """Detect objects purely from RGB pixels using the ONNX YOLO11n detector."""
        if self.onnx_detector is None:
            self.onnx_detector = HeadCameraOnnxDetector()
        rgb = data_or_rgb if isinstance(data_or_rgb, np.ndarray) else self.render_rgb(data_or_rgb)
        return self.onnx_detector.detect(
            rgb,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

    def detect_objects_seg(self, data: mujoco.MjData, min_pixels: int = 25) -> sv.Detections:
        """Detect visible target objects using MuJoCo pixel segmentation ground truth."""
        self.seg_renderer.update_scene(data, camera=self.camera_name)
        seg = self.seg_renderer.render()
        geom_field = seg[..., 0]
        type_field = seg[..., 1]
        is_geom = type_field == int(mujoco.mjtObj.mjOBJ_GEOM)

        boxes = []
        confidences = []
        class_ids = []

        for cid, g_ids in self.class_geom_ids.items():
            if not g_ids:
                continue
            mask = np.isin(geom_field, list(g_ids)) & is_geom
            pixel_count = int(np.sum(mask))
            if pixel_count >= min_pixels:
                y_idx, x_idx = np.where(mask)
                x1, y1 = float(np.min(x_idx)), float(np.min(y_idx))
                x2, y2 = float(np.max(x_idx)), float(np.max(y_idx))
                w = x2 - x1
                h = y2 - y1
                if w >= 4 and h >= 4:
                    boxes.append([x1, y1, x2, y2])
                    conf = min(1.0, 0.5 + pixel_count / 500.0)
                    confidences.append(conf)
                    class_ids.append(cid)

        if not boxes:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=np.array(boxes, dtype=np.float32),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(class_ids, dtype=np.int32),
        )

    def detect_objects(self, data: mujoco.MjData, min_pixels: int = 25) -> sv.Detections:
        """Detect visible target objects using configured mode (``rgb_onnx`` or ``seg``)."""
        if self.detector_mode == "rgb_onnx" or (self.detector_mode == "auto" and self.onnx_detector is not None):
            return self.detect_objects_rgb(data)
        return self.detect_objects_seg(data, min_pixels=min_pixels)
