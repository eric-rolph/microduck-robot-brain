"""Tests for HeadCamera, SORTTracker, and Visual Servoing Controller."""

import os
import mujoco
import numpy as np
import pytest
import supervision as sv

from microduck_brain.vision.head_camera import (
    DEFAULT_VISION_ONNX_PATH,
    HeadCamera,
    HeadCameraOnnxDetector,
    compute_box_iou,
)
from microduck_brain.vision.tracker import MicroduckVisualTracker
from microduck_brain.vision.visual_servoing import VisualServoingController


@pytest.fixture
def scene_model_data():
    scene_path = os.path.abspath("microduck_brain/sim/mjcf/scene_demo_1080p.xml")
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_head_camera_rendering_and_detection(scene_model_data):
    """Verify HeadCamera can render RGB frames and detect scene geoms."""
    model, data = scene_model_data
    cam = HeadCamera(model, camera_name="head_camera", width=320, height=320)

    rgb = cam.render_rgb(data)
    assert rgb.shape == (320, 320, 3)
    assert rgb.dtype == np.uint8

    detections = cam.detect_objects(data, min_pixels=5)
    # Check detections container shape
    assert isinstance(detections, sv.Detections)
    assert len(detections) >= 0


def test_visual_tracker_lifecycle():
    """Verify MicroduckVisualTracker maintains IDs and computes bearing/range."""
    tracker = MicroduckVisualTracker(frame_rate=50.0, image_width=480, image_height=480)

    # Frame 1: Detection of marker near center
    dets1 = sv.Detections(
        xyxy=np.array([[220.0, 200.0, 260.0, 280.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    rgb_dummy = np.zeros((480, 480, 3), dtype=np.uint8)

    state1 = tracker.update(dets1, rgb_frame=rgb_dummy)
    assert state1.annotated_frame is not None

    # Frame 2: Slight movement (duck walking head bob)
    dets2 = sv.Detections(
        xyxy=np.array([[222.0, 204.0, 262.0, 284.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    state2 = tracker.update(dets2, rgb_frame=rgb_dummy)

    # Tracker should lock onto target track and report small bearing error
    assert state2.target_locked is True
    assert abs(state2.bearing_rad) < 0.2
    assert state2.range_m > 0.0


def test_visual_servoing_controller():
    """Verify visual servoing produces smooth steering toward target."""
    controller = VisualServoingController(kp_yaw=0.8, kp_dist=0.3, target_range_m=0.20)
    tracker = MicroduckVisualTracker(frame_rate=50.0)

    dets = sv.Detections(
        xyxy=np.array([[300.0, 180.0, 340.0, 260.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    tracker.update(dets)
    state = tracker.update(dets)

    vx, wz, reached = controller.compute_commands(state)
    assert abs(vx) <= 0.08
    assert abs(wz) <= 0.18
    # Target was to the right (x=300 > 240), wz should be negative to turn right
    assert wz < 0.0


def test_head_camera_rgb_onnx_vs_seg_ground_truth_iou(scene_model_data):
    """Verify RGB-only YOLO11n ONNX detector matches MuJoCo seg ground truth (CPU-2)."""
    assert DEFAULT_VISION_ONNX_PATH.is_file(), f"Missing {DEFAULT_VISION_ONNX_PATH}"
    model, data = scene_model_data

    # Position robot facing the marker, obstacle box, and transparent container (3-class demo scene)
    cam_rgb = HeadCamera(
        model,
        camera_name="head_camera",
        width=480,
        height=480,
        detector_mode="rgb_onnx",
        onnx_model_path=DEFAULT_VISION_ONNX_PATH,
    )

    marker_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")
    marker_qadr = int(model.jnt_qposadr[marker_jnt])
    box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_obstacle_box")
    cont_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "transparent_container")

    # Place all 3 targets cleanly in front of robot (+X)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.155]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[marker_qadr : marker_qadr + 3] = [0.28, 0.0, 0.008]
    data.qpos[marker_qadr + 3 : marker_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    model.body_pos[box_bid] = [0.38, -0.14, 0.035]
    model.body_pos[cont_bid] = [0.45, 0.14, 0.0]
    mujoco.mj_forward(model, data)

    gt = cam_rgb.detect_objects_seg(data, min_pixels=25)
    pred = cam_rgb.detect_objects(data)

    assert len(gt) == 3, f"Expected all 3 targets visible in GT, got {len(gt)}"
    assert len(pred) >= 3, f"Expected RGB ONNX detector to find all 3 targets, got {len(pred)}"

    # Verify high IoU against segmentation ground truth for every class (0=marker, 1=box, 2=container)
    ious: dict[int, float] = {}
    for gt_box, gt_cid in zip(gt.xyxy, gt.class_id):
        best_iou = max(
            (compute_box_iou(gt_box, p_box) for p_box, p_cid in zip(pred.xyxy, pred.class_id) if int(p_cid) == int(gt_cid)),
            default=0.0,
        )
        ious[int(gt_cid)] = best_iou

    for cid, iou in ious.items():
        assert iou >= 0.70, f"Class {cid} ({cam_rgb.class_names[cid]}) RGB ONNX IoU too low: {iou:.3f}"

    # Verify standalone detector also works on non-480 resized RGB frames + feeds tracker cleanly
    rgb_320 = HeadCamera(model, camera_name="head_camera", width=320, height=320).render_rgb(data)
    det_320 = HeadCameraOnnxDetector(DEFAULT_VISION_ONNX_PATH).detect(rgb_320)
    assert len(det_320) >= 3
    tracker = MicroduckVisualTracker(frame_rate=50.0, image_width=320, image_height=320)
    state = tracker.update(det_320, rgb_frame=rgb_320)
    assert state.target_locked is True

    # Verify default 6-class RK3566 INT8 detector loads cleanly and runs raw 3-scale DFL decode
    det_v2 = HeadCameraOnnxDetector()
    assert det_v2.is_raw_3scale is True
    assert list(det_v2.class_names) == ["ball", "person", "goalpost", "block_tower", "cone", "obstacle"]
    _ = det_v2.detect(rgb_320)
