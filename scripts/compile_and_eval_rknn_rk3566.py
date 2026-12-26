"""Standalone RK3566 RKNN INT8 Compiler & Simulator mAP50-95 Verifier (zero PyTorch/MuJoCo deps).

Designed to run inside an isolated Python 3.10 venv (`rknn-toolkit2`, `numpy<2`, `pillow`) on Linux x86_64
so `rknn-toolkit2`'s `onnx`/`numpy` version pins never conflict with PyTorch/Ultralytics/ONNXRuntime.

1. Executes the staged `convert_to_rknn_rk3566.py` script to produce `head_camera_detector_v2_rk3566_int8.rknn`.
2. Builds the exact same INT8 RK3566 model in `rknn-toolkit2`'s x86_64 NPU simulator (`init_runtime()`)
   and computes real COCO mAP50 / mAP50-95 / per-class AP50 on held-out multi-arena validation frames.
3. Updates `rk3566_detector_manifest.json` in place with `rknn_compilation` metrics & SHA-256 digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

STUDIO_CLASS_NAMES = ("ball", "person", "goalpost", "block_tower", "cone", "obstacle")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ai = max(0.0, float(boxes[i, 2] - boxes[i, 0])) * max(0.0, float(boxes[i, 3] - boxes[i, 1]))
        ar = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(ai + ar - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def _letterbox_u8(rgb: np.ndarray, size: int = 320) -> tuple[np.ndarray, float, float, float]:
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    resized = np.asarray(Image.fromarray(rgb, mode="RGB").resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x0, y0 = int(round(px)), int(round(py))
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas, scale, px, py


def _decode_raw_3scale(
    outputs: list[np.ndarray],
    *,
    input_hw: int,
    orig_h: int,
    orig_w: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_thr: float = 0.05,
    iou_thr: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(outputs) != 6:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    all_b, all_c, all_k = [], [], []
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
        sx, sy = float(input_hw) / float(gw), float(input_hw) / float(gh)
        cmap = cls_t[0]
        cprob = _sigmoid(cmap) if (float(cmap.min()) < 0.0 or float(cmap.max()) > 1.0) else cmap
        cflat = cprob.reshape(nc, gh * gw).T
        cids = np.argmax(cflat, axis=1)
        confs = cflat[np.arange(len(cids)), cids]
        mask = confs >= conf_thr
        if not np.any(mask):
            continue
        idx = np.nonzero(mask)[0]
        bflat = box_t[0].reshape(4, reg_max, gh * gw)[:, :, idx]
        bflat = bflat - np.max(bflat, axis=1, keepdims=True)
        ex = np.exp(bflat)
        prob = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-9)
        bins = np.arange(reg_max, dtype=np.float32).reshape(1, reg_max, 1)
        ltrb = np.sum(prob * bins, axis=1)
        gy = (idx // gw).astype(np.float32) + 0.5
        gx = (idx % gw).astype(np.float32) + 0.5
        x1 = np.clip(((gx - ltrb[0]) * sx - pad_x) / scale, 0.0, float(orig_w))
        y1 = np.clip(((gy - ltrb[1]) * sy - pad_y) / scale, 0.0, float(orig_h))
        x2 = np.clip(((gx + ltrb[2]) * sx - pad_x) / scale, 0.0, float(orig_w))
        y2 = np.clip(((gy + ltrb[3]) * sy - pad_y) / scale, 0.0, float(orig_h))
        all_b.append(np.stack([x1, y1, x2, y2], axis=1).astype(np.float32))
        all_c.append(confs[idx].astype(np.float32))
        all_k.append(cids[idx].astype(np.int32))
    if not all_b:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    xyxy = np.concatenate(all_b, axis=0)
    confs = np.concatenate(all_c, axis=0)
    cids = np.concatenate(all_k, axis=0)
    fb, fc, fk = [], [], []
    for cid in np.unique(cids):
        sub = np.where(cids == cid)[0]
        for k in _nms_xyxy(xyxy[sub], confs[sub], iou_thr):
            j = int(sub[k])
            if (xyxy[j, 2] - xyxy[j, 0]) >= 4.0 and (xyxy[j, 3] - xyxy[j, 1]) >= 4.0:
                fb.append(xyxy[j])
                fc.append(float(confs[j]))
                fk.append(int(cid))
    if not fb:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    return np.asarray(fb, np.float32), np.asarray(fc, np.float32), np.asarray(fk, np.int32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--max-eval-frames", type=int, default=64)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    rknn_script = out_dir / "convert_to_rknn_rk3566.py"
    fp32_onnx = out_dir / "head_camera_detector_v2_320.onnx"
    rknn_path = out_dir / "head_camera_detector_v2_rk3566_int8.rknn"
    ds_txt = out_dir / "calib_images.txt"
    val_manifest = out_dir / "dataset" / "val_manifest.json"
    manifest_path = out_dir / "rk3566_detector_manifest.json"

    rknn_eval: dict[str, Any] = {"compiled": False}
    try:
        subprocess.run([sys.executable, str(rknn_script)], cwd=str(out_dir), check=True)
        assert rknn_path.is_file(), f"Converter did not emit {rknn_path}"

        from rknn.api import RKNN  # type: ignore[import-not-found]

        prev_cwd = os.getcwd()
        os.chdir(out_dir)
        rknn = RKNN(verbose=False)
        try:
            sim_source = "serialized_rknn"
            try:
                assert rknn.load_rknn(str(rknn_path)) == 0
                assert rknn.init_runtime() == 0
            except Exception:
                sim_source = "rebuilt_in_memory_graph"
                rknn.release()
                rknn = RKNN(verbose=False)
                rknn.config(
                    mean_values=[[0, 0, 0]],
                    std_values=[[255, 255, 255]],
                    target_platform="rk3566",
                    quantized_dtype="asymmetric_quantized-8",
                    quantized_algorithm="normal",
                    optimization_level=3,
                )
                assert rknn.load_onnx(model=str(fp32_onnx), input_size_list=[[1, 3, args.imgsz, args.imgsz]]) == 0
                assert rknn.build(do_quantization=True, dataset=str(ds_txt)) == 0
                assert rknn.init_runtime() == 0

            all_recs = json.loads(val_manifest.read_text(encoding="utf-8"))
            # Stratified selection across all 6 classes (round-robin by rare class presence, then uniform fill)
            # so small simulator slices never omit arenas/classes such as goalpost, cone, or obstacle.
            if len(all_recs) <= args.max_eval_frames:
                recs = all_recs
            else:
                picked_idx: list[int] = []
                picked_set: set[int] = set()
                by_cls: dict[int, list[int]] = {c: [] for c in range(len(STUDIO_CLASS_NAMES))}
                for ri, rec in enumerate(all_recs):
                    present = {int(g["class_id"]) for g in rec.get("gt", [])}
                    for c in present:
                        if c in by_cls:
                            by_cls[c].append(ri)
                # Interleave rarest classes first
                cls_order = sorted(by_cls.keys(), key=lambda c: len(by_cls[c]))
                cursor = {c: 0 for c in cls_order}
                while len(picked_idx) < args.max_eval_frames:
                    progressed = False
                    for c in cls_order:
                        lst = by_cls[c]
                        while cursor[c] < len(lst) and lst[cursor[c]] in picked_set:
                            cursor[c] += 1
                        if cursor[c] < len(lst) and len(picked_idx) < args.max_eval_frames:
                            idx_pick = lst[cursor[c]]
                            cursor[c] += 1
                            picked_idx.append(idx_pick)
                            picked_set.add(idx_pick)
                            progressed = True
                    if not progressed:
                        break
                if len(picked_idx) < args.max_eval_frames:
                    for ri in range(len(all_recs)):
                        if ri not in picked_set:
                            picked_idx.append(ri)
                            picked_set.add(ri)
                            if len(picked_idx) >= args.max_eval_frames:
                                break
                recs = [all_recs[i] for i in sorted(picked_idx)]
            nc = len(STUDIO_CLASS_NAMES)
            iou_thrs = [0.50 + 0.05 * i for i in range(10)]
            preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = {c: [] for c in range(nc)}
            gts_by_cls_img: dict[tuple[int, int], list[np.ndarray]] = {}
            gt_counts = {c: 0 for c in range(nc)}
            fp_empty, n_empty = 0, 0
            lat_ms: list[float] = []

            for img_i, rec in enumerate(recs):
                rgb = np.asarray(Image.open(rec["image"]).convert("RGB"), dtype=np.uint8)
                h, w = rgb.shape[:2]
                canvas_u8, scale, px, py = _letterbox_u8(rgb, args.imgsz)
                t0 = time.perf_counter()
                outs = rknn.inference(inputs=[canvas_u8[None, ...]], data_format=["nhwc"])
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                boxes, confs, cids = _decode_raw_3scale(
                    outs, input_hw=args.imgsz, orig_h=h, orig_w=w, scale=scale, pad_x=px, pad_y=py
                )
                gts = rec["gt"]
                if not gts:
                    n_empty += 1
                    if len(confs) > 0 and float(np.max(confs)) >= 0.35:
                        fp_empty += 1
                for g in gts:
                    c = int(g["class_id"])
                    gt_counts[c] += 1
                    gts_by_cls_img.setdefault((c, img_i), []).append(np.asarray(g["bbox_xyxy"], np.float32))
                for box, cf, cid in zip(boxes, confs, cids):
                    if 0 <= int(cid) < nc:
                        preds_by_cls[int(cid)].append((img_i, float(cf), box))

            per_ap50, per_ap5095 = {}, {}
            for c in range(nc):
                n_gt = gt_counts[c]
                if n_gt == 0:
                    continue
                plist = sorted(preds_by_cls[c], key=lambda t: t[1], reverse=True)
                aps = []
                for thr in iou_thrs:
                    matched = {
                        (c, ii): [False] * len(bxs) for (cc, ii), bxs in gts_by_cls_img.items() if cc == c
                    }
                    tp = np.zeros(len(plist), np.float64)
                    fp = np.zeros(len(plist), np.float64)
                    for pi, (ii, _, pb) in enumerate(plist):
                        gbs = gts_by_cls_img.get((c, ii), [])
                        best_iou, best_j = 0.0, -1
                        for j, gb in enumerate(gbs):
                            if matched[(c, ii)][j]:
                                continue
                            iou = _box_iou(pb, gb)
                            if iou > best_iou:
                                best_iou, best_j = iou, j
                        if best_iou >= thr and best_j >= 0:
                            tp[pi] = 1.0
                            matched[(c, ii)][best_j] = True
                        else:
                            fp[pi] = 1.0
                    if not plist:
                        aps.append(0.0)
                        continue
                    ctp = np.cumsum(tp)
                    cfp = np.cumsum(fp)
                    rec_a = ctp / float(n_gt)
                    pre_a = ctp / np.maximum(ctp + cfp, 1e-9)
                    ap = sum(float(np.max(pre_a[rec_a >= r])) if np.any(rec_a >= r) else 0.0 for r in np.linspace(0, 1, 101)) / 101.0
                    aps.append(ap)
                per_ap50[STUDIO_CLASS_NAMES[c]] = round(aps[0], 4)
                per_ap5095[STUDIO_CLASS_NAMES[c]] = round(float(np.mean(aps)), 4)

            sim_val = {
                "eval_frames": len(recs),
                "eval_source": sim_source,
                "classes_covered": len(per_ap50),
                "total_classes": nc,
                "n_empty_frames": int(n_empty),
                "mAP50": round(float(np.mean(list(per_ap50.values()))) if per_ap50 else 0.0, 4),
                "mAP50_95": round(float(np.mean(list(per_ap5095.values()))) if per_ap5095 else 0.0, 4),
                "per_class_ap50": per_ap50,
                "per_class_ap50_95": per_ap5095,
                "empty_frame_fp_rate": round(fp_empty / n_empty, 4) if n_empty > 0 else None,
                "mean_sim_ms": round(float(np.mean(lat_ms)), 2),
            }
            rknn_eval = {
                "compiled": True,
                "rknn_file": rknn_path.name,
                "rknn_mib": round(rknn_path.stat().st_size / (1024 * 1024), 2),
                "rknn_sha256_16": hashlib.sha256(rknn_path.read_bytes()).hexdigest()[:16],
                "simulator_val": sim_val,
            }
        finally:
            rknn.release()
            os.chdir(prev_cwd)
    except Exception as exc:
        rknn_eval = {"compiled": False, "error": str(exc)[:300]}

    if manifest_path.is_file():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if rknn_eval.get("compiled"):
            fp32_m = float(man.get("fp32_eval", {}).get("mAP50_95", 0.0))
            sim_m = float(rknn_eval["simulator_val"].get("mAP50_95", 0.0))
            rknn_eval["map50_95_drop_vs_fp32"] = round(fp32_m - sim_m, 4)
        man["rknn_compilation"] = rknn_eval
        manifest_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    print(f"[rknn-compile] Result: {json.dumps(rknn_eval)}", flush=True)
    return 0 if rknn_eval.get("compiled") else 1


if __name__ == "__main__":
    raise SystemExit(main())
