#!/usr/bin/env python3
"""Export compact articulated 15-DOF Pollen Microduck CAD meshes & WASM ONNX twin payload.

Generates:
  1. `hf_space_showcase/data/microduck_cad_15dof.json` + `.bin`:
     Exact 16-body articulated Pollen Microduck v2026_12 CAD hierarchy (all 15 actuated Z-hinge
     joints, exact MuJoCo `body_pos`/`body_quat`, PBR material colors, quadric-decimated meshes
     quantized to Int16 @ 0.04 mm precision + Uint16 triangle indices — typically < 350 KiB!).
  2. Enriches `hf_space_showcase/data/twin_demo_clips.json` with exact `grav_ref`, `rvel`,
     `default_pose_15`, `joint_limits_15`, and `onnx_meta` from `DEFAULT_HELD_OUT_5K_BANK` and
     `universal_duckmotion_v4_pi_fast.onnx` for live in-browser `onnxruntime-web` WASM execution.
  3. Copies `universal_duckmotion_v4_pi_fast.onnx` (521 KiB) into `hf_space_showcase/data/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any

import mujoco
import numpy as np
import onnx
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.sim.plant import MOUTH_V1_JOINT_NAMES, MicroduckPlant
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V4_PI_ONNX,
    MotionBankIndex,
)

HERO_MESH_KEYWORDS = (
    "head_shell",
    "face_part",
    "eye",
    "jaw",
    "soft_mouth",
    "left_shell",
    "right_shell",
    "foot_",
    "sole_",
    "upper_leg_",
    "leg_",
    "ankle_",
    "prt0001",
    "trunk_base",
)


def _target_tris_for_mesh(mesh_name: str, raw_faces: int) -> int:
    low = mesh_name.lower()
    if any(k in low for k in HERO_MESH_KEYWORDS):
        return min(raw_faces, max(220, min(950, int(raw_faces * 0.06))))
    if "bearing" in low or "shaft" in low or "flash" in low:
        return min(raw_faces, max(96, min(180, int(raw_faces * 0.06))))
    return min(raw_faces, max(160, min(320, int(raw_faces * 0.06))))


def _decimate_mesh(verts: np.ndarray, faces: np.ndarray, target_count: int) -> tuple[np.ndarray, np.ndarray]:
    om = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)),
    )
    om.remove_duplicated_vertices()
    om.remove_duplicated_triangles()
    om.remove_degenerate_triangles()
    om.remove_unreferenced_vertices()
    if len(om.triangles) > target_count:
        om = om.simplify_quadric_decimation(int(target_count))
        om.remove_duplicated_vertices()
        om.remove_degenerate_triangles()
        om.remove_unreferenced_vertices()
    dv = np.asarray(om.vertices, dtype=np.float64)
    df = np.asarray(om.triangles, dtype=np.int32)
    if len(df) < 4 or len(dv) < 3:
        return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)
    return dv, df


def export_cad_bundle(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plant = MicroduckPlant(robot_variant="mouth_v1")
    m = plant.model
    joint_name_to_idx = {jn: i for i, jn in enumerate(MOUTH_V1_JOINT_NAMES)}

    # Cache decimated meshes by MuJoCo mesh_id so shared parts (XL330, bearings) decimate once
    decimated_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for g in range(m.ngeom):
        if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH) or int(m.geom_group[g]) == 3:
            continue
        mid = int(m.geom_dataid[g])
        if mid in decimated_cache:
            continue
        v0, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        f0, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        verts = m.mesh_vert[v0 : v0 + vn]
        faces = m.mesh_face[f0 : f0 + fn]
        mname = m.mesh(mid).name
        tgt = _target_tris_for_mesh(mname, fn)
        decimated_cache[mid] = _decimate_mesh(verts, faces, tgt)

    # Group visual geoms by (body_id, color_key)
    scale = 25000.0  # Int16 quantization -> 0.04 mm precision over +/-1.31 m
    bin_chunks: list[bytes] = []
    byte_cursor = 0
    total_verts = 0
    total_tris = 0
    bodies_meta: list[dict[str, Any]] = []

    for b in range(1, m.nbody):
        bname = m.body(b).name
        parent_id = int(m.body_parentid[b])
        jadr, jnum = int(m.body_jntadr[b]), int(m.body_jntnum[b])
        j_name = ""
        j_idx = -1
        j_range = [-3.1416, 3.1416]
        if jnum > 0:
            jid = jadr
            if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                j_name = m.joint(jid).name
                j_idx = int(joint_name_to_idx.get(j_name, -1))
                j_range = [round(float(m.jnt_range[jid, 0]), 4), round(float(m.jnt_range[jid, 1]), 4)]

        # Bucket visual mesh geoms on this body by material color + metallic/emissive hint
        buckets: dict[tuple[str, float, float, float], list[tuple[np.ndarray, np.ndarray]]] = {}
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != b:
                continue
            if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH) or int(m.geom_group[g]) == 3:
                continue
            mid = int(m.geom_dataid[g])
            mname = m.mesh(mid).name.lower()
            mat_id = int(m.geom_matid[g])
            rgba = m.mat_rgba[mat_id] if mat_id >= 0 else m.geom_rgba[g]
            rgb_u8 = [int(np.clip(round(float(c) * 255.0), 0, 255)) for c in rgba[:3]]
            hex_col = f"#{rgb_u8[0]:02x}{rgb_u8[1]:02x}{rgb_u8[2]:02x}"

            metalness = 0.72 if ("bearing" in mname or "shaft" in mname) else 0.12
            roughness = 0.28 if ("bearing" in mname or "flash" in mname) else (0.58 if "xl330" in mname else 0.42)
            emissive = 0.38 if "eye" in mname else 0.0

            dv, df = decimated_cache[mid]
            rg = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rg, m.geom_quat[g])
            v_body = m.geom_pos[g][None, :] + dv @ rg.reshape(3, 3).T

            key = (hex_col, round(metalness, 2), round(roughness, 2), round(emissive, 2))
            buckets.setdefault(key, []).append((v_body, df))

        parts_meta: list[dict[str, Any]] = []
        for (hex_col, metalness, roughness, emissive), mesh_list in buckets.items():
            v_all: list[np.ndarray] = []
            f_all: list[np.ndarray] = []
            v_off = 0
            for vb, fb in mesh_list:
                v_all.append(vb)
                f_all.append(fb + v_off)
                v_off += len(vb)
            verts_cat = np.vstack(v_all)
            faces_cat = np.vstack(f_all)
            if len(verts_cat) > 65535:
                raise ValueError(f"Body {bname} bucket {hex_col} exceeded uint16 vertex limit ({len(verts_cat)})")

            v_i16 = np.clip(np.round(verts_cat * scale), -32767, 32767).astype("<i2")
            f_u16 = faces_cat.astype("<u2")

            v_bytes = v_i16.tobytes()
            f_bytes = f_u16.tobytes()

            # 4-byte align each typed-array view in the binary buffer
            if byte_cursor % 4 != 0:
                pad = 4 - (byte_cursor % 4)
                bin_chunks.append(b"\x00" * pad)
                byte_cursor += pad
            v_byte_off = byte_cursor
            bin_chunks.append(v_bytes)
            byte_cursor += len(v_bytes)

            if byte_cursor % 4 != 0:
                pad = 4 - (byte_cursor % 4)
                bin_chunks.append(b"\x00" * pad)
                byte_cursor += pad
            f_byte_off = byte_cursor
            bin_chunks.append(f_bytes)
            byte_cursor += len(f_bytes)

            total_verts += int(len(v_i16))
            total_tris += int(len(f_u16))
            parts_meta.append(
                {
                    "color": hex_col,
                    "metalness": metalness,
                    "roughness": roughness,
                    "emissive": emissive,
                    "v_off": v_byte_off,
                    "v_cnt": int(len(v_i16)),
                    "i_off": f_byte_off,
                    "i_cnt": int(len(f_u16) * 3),
                }
            )

        bodies_meta.append(
            {
                "id": b,
                "name": bname,
                "parent": parent_id,
                "pos": [round(float(x), 5) for x in m.body_pos[b]],
                "quat_wxyz": [round(float(x), 6) for x in m.body_quat[b]],
                "joint_name": j_name,
                "joint_index": j_idx,
                "joint_range": j_range,
                "parts": parts_meta,
            }
        )

    plant.close()

    bin_path = out_dir / "microduck_cad_15dof.bin"
    json_path = out_dir / "microduck_cad_15dof.json"
    bin_bytes = b"".join(bin_chunks)
    bin_path.write_bytes(bin_bytes)

    manifest = {
        "schema": "microduck-cad-15dof-v1",
        "robot_variant": "mouth_v1",
        "bin_file": "data/microduck_cad_15dof.bin",
        "quant_scale": scale,
        "recommended_base_z": 0.118,
        "joint_names": list(MOUTH_V1_JOINT_NAMES),
        "total_verts": total_verts,
        "total_tris": total_tris,
        "bodies": bodies_meta,
    }
    json_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    return {
        "json_bytes": json_path.stat().st_size,
        "bin_bytes": bin_path.stat().st_size,
        "total_verts": total_verts,
        "total_tris": total_tris,
        "num_bodies": len(bodies_meta),
    }


def enrich_clips_and_copy_onnx(out_dir: Path) -> dict[str, Any]:
    clips_path = out_dir / "twin_demo_clips.json"
    payload = json.loads(clips_path.read_text(encoding="utf-8"))

    # Copy 521 KiB v4_pi_fast ONNX directly into showcase data dir for in-browser WASM inference
    dst_onnx = out_dir / "universal_duckmotion_v4_pi_fast.onnx"
    shutil.copy2(DEFAULT_UNIVERSAL_V4_PI_ONNX, dst_onnx)

    om = onnx.load(str(dst_onnx))
    meta = {p.key: p.value for p in om.metadata_props}
    default_pose_15 = [round(float(x), 5) for x in meta["default_joint_pos"].split(",")]
    lookahead_steps = [int(x) for x in meta.get("lookahead_steps", "1,4,10,20").split(",")]
    far_horizon_step = int(meta.get("far_horizon_step", "10"))
    action_scale = float(meta.get("action_scale", "1.0"))

    plant = MicroduckPlant(robot_variant="mouth_v1")
    j_limits = [
        [round(float(plant.model.jnt_range[jid, 0]), 4), round(float(plant.model.jnt_range[jid, 1]), 4)]
        for jid in plant.jnt_ids
    ]
    plant.close()

    bank = MotionBankIndex(DEFAULT_HELD_OUT_5K_BANK)
    for key, cinfo in payload["clips"].items():
        cid = str(cinfo["clip_id"])
        clip = bank.get_clip(cid)
        n_target = len(cinfo["q14"])
        # Match existing 25 Hz stride (every 2nd 50 Hz frame) cleanly
        stride = 2 if clip.num_frames >= n_target * 2 else 1
        idxs = [min(i * stride, clip.num_frames - 1) for i in range(n_target)]
        cinfo["grav_ref"] = [[round(float(v), 3) for v in clip.grav_ref[i]] for i in idxs]
        cinfo["rvel"] = [[round(float(v), 3) for v in clip.root_vel_local[i]] for i in idxs]

    payload["onnx_meta"] = {
        "model_url": "data/universal_duckmotion_v4_pi_fast.onnx",
        "model_label": "universal_duckmotion_v4_pi_fast.onnx",
        "size_kib": round(dst_onnx.stat().st_size / 1024.0, 1),
        "obs_dim": 124,
        "action_dim": 15,
        "action_scale": action_scale,
        "lookahead_steps": lookahead_steps,
        "far_horizon_step": far_horizon_step,
        "default_pose_15": default_pose_15,
        "joint_limits_15": j_limits,
        "joint_names": list(MOUTH_V1_JOINT_NAMES),
    }

    clips_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return {
        "clips_json_bytes": clips_path.stat().st_size,
        "onnx_bytes": dst_onnx.stat().st_size,
        "clips_enriched": list(payload["clips"].keys()),
    }


def main() -> int:
    out_dir = ROOT / "hf_space_showcase" / "data"
    cad_stats = export_cad_bundle(out_dir)
    onnx_stats = enrich_clips_and_copy_onnx(out_dir)
    print(json.dumps({"cad": cad_stats, "onnx_twin": onnx_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
