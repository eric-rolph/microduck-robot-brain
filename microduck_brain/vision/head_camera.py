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
DEFAULT_MULTICLASS_VISION_ONNX_PATH: Path = (
    _REPO_ROOT / "models" / "rk3566_detector_v2" / "head_camera_detector_v2_320.onnx"
)
DEFAULT_MULTICLASS_VISION_INT8_ONNX_PATH: Path = (
    _REPO_ROOT / "models" / "rk3566_detector_v2" / "head_camera_detector_v2_320_int8.onnx"
)
CLASS_NAMES: tuple[str, ...] = ("marker", "obstacle_box", "container")
STUDIO_CLASS_NAMES: tuple[str, ...] = ("ball", "person", "goalpost", "block_tower", "cone", "obstacle")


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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _decode_raw_3scale_dfl(
    outputs: list[np.ndarray],
    *,
    input_h: int,
    input_w: int,
    orig_h: int,
    orig_w: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_thr: float,
    iou_thr: float,
) -> sv.Detections:
    """Pure-NumPy decoder for Rockchip RKNN-friendly 6-tensor raw 3-scale YOLO11 heads.

    Expects 6 NCHW tensors `[box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5]` where:
      - `box_pk`: `(1, 4 * reg_max, Hk, Wk)` raw DFL distribution logits (typically `reg_max = 16 -> 64` ch)
      - `cls_pk`: `(1, nc, Hk, Wk)` class logits (or already-sigmoid probabilities in `[0, 1]`)
    """
    if len(outputs) != 6:
        return sv.Detections.empty()

    all_boxes: list[np.ndarray] = []
    all_confs: list[np.ndarray] = []
    all_cids: list[np.ndarray] = []

    for s_idx in range(3):
        box_t = np.asarray(outputs[2 * s_idx], dtype=np.float32)
        cls_t = np.asarray(outputs[2 * s_idx + 1], dtype=np.float32)
        if box_t.ndim != 4 or cls_t.ndim != 4:
            continue
        _, box_ch, gh, gw = box_t.shape
        _, nc, ch_h, ch_w = cls_t.shape
        if gh != ch_h or gw != ch_w or box_ch % 4 != 0:
            continue
        reg_max = box_ch // 4
        stride_x = float(input_w) / float(gw)
        stride_y = float(input_h) / float(gh)

        # Class scores: auto-detect raw logits vs probabilities
        cls_map = cls_t[0]  # (nc, gh, gw)
        if float(cls_map.min()) < 0.0 or float(cls_map.max()) > 1.0:
            cls_probs = _sigmoid(cls_map)
        else:
            cls_probs = cls_map
        cls_flat = cls_probs.reshape(nc, gh * gw).T  # (N, nc)
        cids = np.argmax(cls_flat, axis=1)
        confs = cls_flat[np.arange(len(cids)), cids]
        keep_mask = confs >= conf_thr
        if not np.any(keep_mask):
            continue

        sel_idx = np.nonzero(keep_mask)[0]
        sel_confs = confs[sel_idx]
        sel_cids = cids[sel_idx]

        # Decode DFL softmax expectation ONLY on threshold-passing anchor cells (ultra fast!)
        box_flat = box_t[0].reshape(4, reg_max, gh * gw)[:, :, sel_idx]  # (4, reg_max, M)
        box_flat = box_flat - np.max(box_flat, axis=1, keepdims=True)
        e = np.exp(box_flat)
        probs = e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-9)
        bins = np.arange(reg_max, dtype=np.float32).reshape(1, reg_max, 1)
        ltrb = np.sum(probs * bins, axis=1)  # (4, M): left, top, right, bottom in grid cells

        gy = (sel_idx // gw).astype(np.float32) + 0.5
        gx = (sel_idx % gw).astype(np.float32) + 0.5
        x1_in = (gx - ltrb[0]) * stride_x
        y1_in = (gy - ltrb[1]) * stride_y
        x2_in = (gx + ltrb[2]) * stride_x
        y2_in = (gy + ltrb[3]) * stride_y

        x1 = np.clip((x1_in - pad_x) / scale, 0.0, float(orig_w))
        y1 = np.clip((y1_in - pad_y) / scale, 0.0, float(orig_h))
        x2 = np.clip((x2_in - pad_x) / scale, 0.0, float(orig_w))
        y2 = np.clip((y2_in - pad_y) / scale, 0.0, float(orig_h))
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1).astype(np.float32))
        all_confs.append(sel_confs.astype(np.float32))
        all_cids.append(sel_cids.astype(np.int32))

    if not all_boxes:
        return sv.Detections.empty()

    xyxy = np.concatenate(all_boxes, axis=0)
    confidences = np.concatenate(all_confs, axis=0)
    class_ids = np.concatenate(all_cids, axis=0)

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


class HeadCameraOnnxDetector:
    """Standalone RGB-only YOLO11 ONNX detector (supports BOTH raw 3-scale RKNN-ready heads & legacy 1-output)."""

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
            or (
                DEFAULT_MULTICLASS_VISION_INT8_ONNX_PATH
                if DEFAULT_MULTICLASS_VISION_INT8_ONNX_PATH.is_file()
                else (
                    DEFAULT_MULTICLASS_VISION_ONNX_PATH
                    if DEFAULT_MULTICLASS_VISION_ONNX_PATH.is_file()
                    else DEFAULT_VISION_ONNX_PATH
                )
            )
        ).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Head-camera ONNX detector not found: {resolved}")

        self.model_path = resolved
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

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
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 320
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 320
        self.is_raw_3scale = len(self.session.get_outputs()) == 6

        # Auto-load class_names from ONNX custom metadata (supports 6-class Studio+physical & legacy 3-class!)
        meta = dict(self.session.get_modelmeta().custom_metadata_map or {})
        if "class_names" in meta and meta["class_names"].strip():
            self.class_names = [c.strip() for c in meta["class_names"].split(",") if c.strip()]
        elif self.is_raw_3scale:
            cls0_shape = self.session.get_outputs()[1].shape
            nc_out = int(cls0_shape[1]) if len(cls0_shape) >= 2 and isinstance(cls0_shape[1], int) else len(STUDIO_CLASS_NAMES)
            self.class_names = list(STUDIO_CLASS_NAMES[:nc_out])
        else:
            out0_shape = self.session.get_outputs()[0].shape
            nc_out = int(out0_shape[1]) - 4 if len(out0_shape) >= 2 and isinstance(out0_shape[1], int) else len(CLASS_NAMES)
            self.class_names = list(STUDIO_CLASS_NAMES[:nc_out]) if nc_out == len(STUDIO_CLASS_NAMES) else list(CLASS_NAMES[:nc_out])

    def _preprocess(self, rgb: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Aspect-preserving letterbox ``(H, W, 3)`` RGB uint8 to ``(1, 3, input_h, input_w)`` float32."""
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
        outs = self.session.run(None, {self.input_name: blob})
        if self.is_raw_3scale and len(outs) == 6:
            return _decode_raw_3scale_dfl(
                outs,
                input_h=self.input_h,
                input_w=self.input_w,
                orig_h=h,
                orig_w=w,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                conf_thr=conf_thr,
                iou_thr=iou_thr,
            )

        raw = outs[0]
        # Legacy Ultralytics YOLO11 export shape: (1, 4 + nc, N) -> transpose to (N, 4 + nc)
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

    def detect_labeled(
        self,
        rgb: np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> list[dict[str, object]]:
        """Return labeled detection dicts `[{'label', 'class_id', 'conf', 'bbox_xyxy'}, ...]`."""
        dets = self.detect(rgb, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        results: list[dict[str, object]] = []
        if len(dets) == 0 or dets.class_id is None or dets.confidence is None:
            return results
        for box, cid, conf in zip(dets.xyxy, dets.class_id, dets.confidence):
            c = int(cid)
            lbl = self.class_names[c] if 0 <= c < len(self.class_names) else f"cls_{c}"
            results.append({
                "label": lbl,
                "class_id": c,
                "conf": round(float(conf), 4),
                "bbox_xyxy": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
            })
        results.sort(key=lambda d: float(d["conf"]), reverse=True)
        return results


class RKNNLiteDetector:
    """Rockchip RK3566 0.8 TOPS INT8 NPU detector (`rknnlite.api.RKNNLite` on SBC / `rknn.api.RKNN` sim)."""

    def __init__(
        self,
        rknn_path: str | Path,
        *,
        input_size: tuple[int, int] = (320, 320),
        class_names: tuple[str, ...] = STUDIO_CLASS_NAMES,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        core_mask: int = 1,
    ) -> None:
        self.model_path = Path(rknn_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"RKNN model not found: {self.model_path}")
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.class_names = list(class_names)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self._backend = "none"
        self._rknn = None

        try:
            from rknnlite.api import RKNNLite  # type: ignore[import-not-found]

            rknn = RKNNLite(verbose=False)
            if rknn.load_rknn(str(self.model_path)) != 0:
                raise RuntimeError(f"RKNNLite load_rknn failed for {self.model_path}")
            if rknn.init_runtime(core_mask=core_mask) != 0:
                raise RuntimeError("RKNNLite init_runtime failed")
            self._rknn = rknn
            self._backend = "rknnlite_npu"
        except ImportError:
            from rknn.api import RKNN  # type: ignore[import-not-found]

            rknn = RKNN(verbose=False)
            if rknn.load_rknn(str(self.model_path)) != 0:
                raise RuntimeError(f"RKNN load_rknn failed for {self.model_path}")
            if rknn.init_runtime() != 0:
                raise RuntimeError("RKNN simulator init_runtime failed")
            self._rknn = rknn
            self._backend = "rknn_simulator"

    def _letterbox_uint8(self, rgb: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = rgb.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        pad_x = (self.input_w - new_w) / 2.0
        pad_y = (self.input_h - new_h) / 2.0
        resized = _resize_rgb_bilinear(rgb, new_w, new_h)
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        x0, y0 = int(round(pad_x)), int(round(pad_y))
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
        return canvas, scale, pad_x, pad_y

    def detect(
        self,
        rgb: np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> sv.Detections:
        assert self._rknn is not None
        h, w = rgb.shape[:2]
        conf_thr = self.conf_threshold if conf_threshold is None else conf_threshold
        iou_thr = self.iou_threshold if iou_threshold is None else iou_threshold
        canvas_u8, scale, pad_x, pad_y = self._letterbox_uint8(rgb)
        outs = self._rknn.inference(inputs=[canvas_u8[None, ...]])
        return _decode_raw_3scale_dfl(
            outs,
            input_h=self.input_h,
            input_w=self.input_w,
            orig_h=h,
            orig_w=w,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_thr=conf_thr,
            iou_thr=iou_thr,
        )

    def detect_labeled(
        self,
        rgb: np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> list[dict[str, object]]:
        dets = self.detect(rgb, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        results: list[dict[str, object]] = []
        if len(dets) == 0 or dets.class_id is None or dets.confidence is None:
            return results
        for box, cid, conf in zip(dets.xyxy, dets.class_id, dets.confidence):
            c = int(cid)
            lbl = self.class_names[c] if 0 <= c < len(self.class_names) else f"cls_{c}"
            results.append({
                "label": lbl,
                "class_id": c,
                "conf": round(float(conf), 4),
                "bbox_xyxy": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
            })
        results.sort(key=lambda d: float(d["conf"]), reverse=True)
        return results

    def close(self) -> None:
        if self._rknn is not None:
            try:
                self._rknn.release()
            except Exception:
                pass
            self._rknn = None


def create_head_camera_detector(
    model_path: str | Path | None = None,
    *,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    intra_op_threads: int = 1,
) -> HeadCameraOnnxDetector | RKNNLiteDetector:
    """Factory returning `RKNNLiteDetector` for `.rknn` models or `HeadCameraOnnxDetector` for `.onnx`."""
    if model_path is not None and Path(model_path).suffix.lower() == ".rknn":
        return RKNNLiteDetector(model_path, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
    return HeadCameraOnnxDetector(
        model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        intra_op_threads=intra_op_threads,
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
