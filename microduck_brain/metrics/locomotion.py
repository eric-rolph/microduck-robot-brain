"""Whole-body legged locomotion mechanics and control-theoretic telemetry engine.

Computes publication-grade bipedal dynamics metrics directly from MuJoCo `MjModel`/`MjData`
at 50 Hz:
  - Whole-body Center of Mass (CoM) position & velocity (`subtree_com`, `mj_subtreeVel`)
  - Centroidal Angular Momentum (`h_G` from `subtree_angmom`)
  - Exact Center of Pressure / Zero Moment Point (CoP/ZMP) from `mj_contactForce` + `contact.pos`
  - 2D Convex Hull Support Polygon of active foot contacts + signed stability margin
  - Divergent Component of Motion / Instantaneous Capture Point (ICP/DCM) & support margin
  - Stance foot slip velocity (m/s) & touchdown impact impulse (N*s)
  - Mechanical Cost of Transport (CoT) and Electrical Cost of Transport (CoT_elec)
  - XL330 torque-speed envelope utilization & violation counts
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional

import mujoco
import numpy as np

from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S, XL330_M6_PARAMS

GRAVITY = 9.81


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull returning CCW vertices (K, 2)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    # Deduplicate near-identical points
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) <= 2:
        return pts

    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def signed_distance_to_polygon(point_xy: np.ndarray, hull_ccw: np.ndarray) -> float:
    """Signed distance from 2D point to CCW convex polygon (>0 inside, <0 outside, 0 on edge)."""
    pt = np.asarray(point_xy, dtype=np.float64)
    n = len(hull_ccw)
    if n == 0:
        return float("nan")
    if n == 1:
        return -float(np.linalg.norm(pt - hull_ccw[0]))
    if n == 2:
        a, b = hull_ccw[0], hull_ccw[1]
        ab = b - a
        t = float(np.clip(np.dot(pt - a, ab) / max(1e-12, float(np.dot(ab, ab))), 0.0, 1.0))
        return -float(np.linalg.norm(pt - (a + t * ab)))

    inside = True
    min_edge_dist = float("inf")
    for i in range(n):
        a = hull_ccw[i]
        b = hull_ccw[(i + 1) % n]
        edge = b - a
        edge_len = float(np.linalg.norm(edge))
        if edge_len < 1e-12:
            continue
        # For CCW hull, inward normal is (-dy, dx) / len; signed_side > 0 means left (inside)
        signed_side = ((pt[0] - a[0]) * (-edge[1]) + (pt[1] - a[1]) * edge[0]) / edge_len
        if signed_side < 0.0:
            inside = False
        # Point-to-segment distance
        t = float(np.clip(np.dot(pt - a, edge) / (edge_len * edge_len), 0.0, 1.0))
        seg_dist = float(np.linalg.norm(pt - (a + t * edge)))
        if seg_dist < min_edge_dist:
            min_edge_dist = seg_dist

    return min_edge_dist if inside else -min_edge_dist


@dataclass
class LocomotionStepMetrics:
    """Single 50 Hz control-step whole-body locomotion diagnostics."""

    timestamp_s: float
    com_xyz: np.ndarray  # (3,) m
    com_vel_xyz: np.ndarray  # (3,) m/s
    icp_xy: np.ndarray  # (2,) Instantaneous Capture Point / DCM [m]
    cop_xy: Optional[np.ndarray]  # (2,) Center of Pressure / ZMP [m] (None in flight)
    centroidal_angmom_xyz: np.ndarray  # (3,) N*m*s
    support_polygon_xy: np.ndarray  # (K, 2) CCW convex hull vertices [m]
    com_support_margin_m: float  # >0 inside support polygon
    icp_support_margin_m: float  # >0 capture point inside support polygon
    lf_grf_n: float
    rf_grf_n: float
    total_grf_n: float
    gait_phase: str  # "DS" | "L_STANCE" | "R_STANCE" | "FLIGHT"
    stance_foot_slip_mps: float
    impact_impulse_ns: float
    mech_power_w: float
    elec_power_w: float
    peak_torque_env_ratio: float  # max_i(|tau_i| / tau_limit(qd_i, V_bus))
    torque_env_violations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_s": round(self.timestamp_s, 4),
            "com_xyz": [round(float(x), 4) for x in self.com_xyz],
            "com_vel_xyz": [round(float(x), 4) for x in self.com_vel_xyz],
            "icp_xy": [round(float(x), 4) for x in self.icp_xy],
            "cop_xy": [round(float(x), 4) for x in self.cop_xy] if self.cop_xy is not None else None,
            "centroidal_angmom_xyz": [round(float(x), 5) for x in self.centroidal_angmom_xyz],
            "com_support_margin_m": None if math.isnan(self.com_support_margin_m) else round(float(self.com_support_margin_m), 4),
            "icp_support_margin_m": None if math.isnan(self.icp_support_margin_m) else round(float(self.icp_support_margin_m), 4),
            "lf_grf_n": round(float(self.lf_grf_n), 3),
            "rf_grf_n": round(float(self.rf_grf_n), 3),
            "gait_phase": self.gait_phase,
            "stance_foot_slip_mps": round(float(self.stance_foot_slip_mps), 4),
            "impact_impulse_ns": round(float(self.impact_impulse_ns), 4),
            "mech_power_w": round(float(self.mech_power_w), 3),
            "elec_power_w": round(float(self.elec_power_w), 3),
            "peak_torque_env_ratio": round(float(self.peak_torque_env_ratio), 3),
            "torque_env_violations": int(self.torque_env_violations),
        }


@dataclass
class EpisodeLocomotionSummary:
    """Aggregated physical & control-theoretic metrics over an entire rollout."""

    steps: int
    duration_s: float
    distance_m: float
    total_mass_kg: float
    mech_energy_j: float
    elec_energy_j: float
    mech_cot: float  # Dimensionless Mechanical Cost of Transport
    elec_cot: float  # Dimensionless Electrical Cost of Transport
    mean_com_margin_m: float
    min_com_margin_m: float
    mean_icp_margin_m: float
    icp_inside_pct: float
    mean_angmom_norm_nms: float
    mean_stance_slip_mps: float
    peak_impact_impulse_ns: float
    torque_violation_rate: float
    double_support_pct: float
    flight_pct: float

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if isinstance(v, float):
                out[k] = None if math.isnan(v) else round(float(v), 4)
            else:
                out[k] = v
        return out


class LocomotionMetricsComputer:
    """Computes whole-body CoM, ZMP/CoP, ICP, Angular Momentum, CoT, and slip on MuJoCo."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        trunk_body_name: str = "trunk_base",
        left_foot_geom: str = "left_foot_collision",
        right_foot_geom: str = "right_foot_collision",
        left_foot_site: str = "left_foot",
        right_foot_site: str = "right_foot",
        joint_dadr: Optional[np.ndarray] = None,
        dt_ctrl: float = CONTROL_DT_S,
    ) -> None:
        self.model = model
        self.dt_ctrl = float(dt_ctrl)
        self.trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trunk_body_name)
        if self.trunk_id < 0:
            self.trunk_id = 1
        self.lf_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, left_foot_geom)
        self.rf_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, right_foot_geom)
        self.lf_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, left_foot_site)
        self.rf_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, right_foot_site)
        self.floor_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if self.floor_geom < 0:
            for gid in range(model.ngeom):
                if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                    self.floor_geom = gid
                    break
        self.joint_dadr = joint_dadr

        # Sum mass of the robot subtree (rooted at trunk_base, excluding free world props like ball)
        self.robot_mass_kg = float(self._compute_subtree_mass(self.trunk_id))
        self._prev_lf_contact = False
        self._prev_rf_contact = False
        self._history: list[LocomotionStepMetrics] = []
        self._start_com_xy: Optional[np.ndarray] = None
        self._path_dist_m = 0.0
        self._prev_com_xy: Optional[np.ndarray] = None

    def _compute_subtree_mass(self, root_body: int) -> float:
        total = 0.0
        for bid in range(self.model.nbody):
            cur = bid
            while cur > 0:
                if cur == root_body:
                    total += float(self.model.body_mass[bid])
                    break
                cur = int(self.model.body_parentid[cur])
        return max(0.05, total)

    def reset(self) -> None:
        self._prev_lf_contact = False
        self._prev_rf_contact = False
        self._history.clear()
        self._start_com_xy = None
        self._prev_com_xy = None
        self._path_dist_m = 0.0

    def compute_step(
        self,
        data: mujoco.MjData,
        *,
        timestamp_s: float,
        joint_torques_nm: Optional[np.ndarray] = None,
        battery_v: float = 7.4,
        battery_current_a: float = 0.4,
        substep_grf_impulse_ns: Optional[tuple[float, float]] = None,
    ) -> LocomotionStepMetrics:
        """Compute exact whole-body bipedal dynamics metrics for the current MuJoCo state."""
        # Populate subtree_com, subtree_linvel, and subtree_angmom cleanly
        mujoco.mj_subtreeVel(self.model, data)
        com_xyz = data.subtree_com[self.trunk_id].copy()
        com_vel_xyz = data.subtree_linvel[self.trunk_id].copy()
        angmom_xyz = data.subtree_angmom[self.trunk_id].copy()

        z_com = max(0.05, float(com_xyz[2]))
        omega0 = math.sqrt(GRAVITY / z_com)
        icp_xy = com_xyz[:2] + com_vel_xyz[:2] / omega0

        # Extract foot contact points & exact world-frame vertical contact forces for CoP/ZMP
        lf_n = 0.0
        rf_n = 0.0
        cop_num = np.zeros(2, dtype=np.float64)
        cop_den = 0.0
        contact_pts: list[np.ndarray] = []
        buf = np.zeros(6, dtype=np.float64)

        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            # Filter strictly to foot-vs-floor contacts (ignore self-collisions and ball kicks)
            is_lf = (g1 == self.lf_geom and g2 == self.floor_geom) or (g2 == self.lf_geom and g1 == self.floor_geom)
            is_rf = (g1 == self.rf_geom and g2 == self.floor_geom) or (g2 == self.rf_geom and g1 == self.floor_geom)
            if not (is_lf or is_rf):
                continue
            mujoco.mj_contactForce(self.model, data, ci, buf)
            # Transform contact-frame force [normal, t1, t2] to world frame via con.frame
            cframe = con.frame.reshape(3, 3)
            f_world = cframe.T @ buf[:3]
            fz = abs(float(f_world[2]))
            fn = abs(float(buf[0]))
            if is_lf:
                lf_n += fn
            if is_rf:
                rf_n += fn
            if fz > 0.05:
                pos_xy = np.array([float(con.pos[0]), float(con.pos[1])], dtype=np.float64)
                cop_num += fz * pos_xy
                cop_den += fz
                contact_pts.append(pos_xy)

        lf_c = lf_n > 0.35
        rf_c = rf_n > 0.35
        if lf_c and rf_c:
            gait = "DS"
        elif lf_c:
            gait = "L_STANCE"
        elif rf_c:
            gait = "R_STANCE"
        else:
            gait = "FLIGHT"

        # Augment contact points with small Microduck sole pad corners (~35mm x 22mm) around active foot sites
        # so single-point contact still forms a realistic physical foot support footprint
        for active, sid in ((lf_c, self.lf_site), (rf_c, self.rf_site)):
            if active and sid >= 0:
                spos = data.site_xpos[sid]
                srot = data.site_xmat[sid].reshape(3, 3)
                for dx in (-0.032, 0.032):
                    for dy in (-0.018, 0.018):
                        pt = spos + srot @ np.array([dx, dy, 0.0], dtype=np.float64)
                        contact_pts.append(pt[:2])

        hull = convex_hull_2d(np.asarray(contact_pts, dtype=np.float64)) if contact_pts else np.zeros((0, 2))
        cop_xy = (cop_num / cop_den) if cop_den > 0.35 else None
        com_margin = signed_distance_to_polygon(com_xyz[:2], hull)
        icp_margin = signed_distance_to_polygon(icp_xy, hull)

        # Stance foot horizontal slip velocity via site Jacobian (exact world velocity)
        slip_speeds: list[float] = []
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        for active, sid in ((lf_c, self.lf_site), (rf_c, self.rf_site)):
            if active and sid >= 0:
                mujoco.mj_jacSite(self.model, data, jacp, None, sid)
                v_site = jacp @ data.qvel
                slip_speeds.append(math.hypot(float(v_site[0]), float(v_site[1])))
        stance_slip = max(slip_speeds) if slip_speeds else 0.0

        # Touchdown ground impact impulse (N*s) integrated across substeps when available
        impact_ns = 0.0
        if lf_c and not self._prev_lf_contact:
            impact_ns += substep_grf_impulse_ns[0] if substep_grf_impulse_ns is not None else (lf_n * self.dt_ctrl)
        if rf_c and not self._prev_rf_contact:
            impact_ns += substep_grf_impulse_ns[1] if substep_grf_impulse_ns is not None else (rf_n * self.dt_ctrl)
        self._prev_lf_contact = lf_c
        self._prev_rf_contact = rf_c

        # Mechanical & electrical power + XL330 torque-speed envelope utilization
        if self.joint_dadr is not None:
            qd = data.qvel[self.joint_dadr]
            tau = (
                np.asarray(joint_torques_nm, dtype=np.float64)
                if joint_torques_nm is not None
                else data.actuator_force[: len(self.joint_dadr)]
            )
        else:
            qd = data.qvel[6 : 6 + self.model.nu]
            tau = (
                np.asarray(joint_torques_nm, dtype=np.float64)
                if joint_torques_nm is not None
                else data.actuator_force[: self.model.nu]
            )
        n_m = min(len(qd), len(tau))
        qd_m, tau_m = qd[:n_m], tau[:n_m]
        mech_power_w = float(np.sum(np.abs(tau_m * qd_m)))
        elec_power_w = float(max(0.0, battery_v * battery_current_a))

        kt = XL330_M6_PARAMS["kt"]
        R = XL330_M6_PARAMS["R"]
        # Motoring (tau*qd >= 0): back-EMF opposes voltage -> (kt/R)*(V - kt*|qd|)
        # Braking  (tau*qd <  0): back-EMF aids braking    -> (kt/R)*(V + kt*|qd|)
        is_braking = (tau_m * qd_m) < 0.0
        v_eff = np.where(is_braking, battery_v + kt * np.abs(qd_m), np.maximum(0.1, battery_v - kt * np.abs(qd_m)))
        tau_env_limit = np.maximum(0.02, (kt / R) * v_eff)
        ratios = np.abs(tau_m) / tau_env_limit
        peak_ratio = float(np.max(ratios)) if len(ratios) else 0.0
        violations = int(np.count_nonzero(ratios > 0.98))

        if self._start_com_xy is None:
            self._start_com_xy = com_xyz[:2].copy()
        if self._prev_com_xy is not None:
            self._path_dist_m += float(np.linalg.norm(com_xyz[:2] - self._prev_com_xy))
        self._prev_com_xy = com_xyz[:2].copy()

        m = LocomotionStepMetrics(
            timestamp_s=float(timestamp_s),
            com_xyz=com_xyz,
            com_vel_xyz=com_vel_xyz,
            icp_xy=icp_xy,
            cop_xy=cop_xy,
            centroidal_angmom_xyz=angmom_xyz,
            support_polygon_xy=hull,
            com_support_margin_m=com_margin,
            icp_support_margin_m=icp_margin,
            lf_grf_n=lf_n,
            rf_grf_n=rf_n,
            total_grf_n=lf_n + rf_n,
            gait_phase=gait,
            stance_foot_slip_mps=stance_slip,
            impact_impulse_ns=impact_ns,
            mech_power_w=mech_power_w,
            elec_power_w=elec_power_w,
            peak_torque_env_ratio=peak_ratio,
            torque_env_violations=violations,
        )
        self._history.append(m)
        return m

    def summarize(self) -> EpisodeLocomotionSummary:
        """Aggregate accumulated episode history into standardized locomotion metrics."""
        n = len(self._history)
        if n == 0:
            return EpisodeLocomotionSummary(
                steps=0, duration_s=0.0, distance_m=0.0, total_mass_kg=self.robot_mass_kg,
                mech_energy_j=0.0, elec_energy_j=0.0, mech_cot=0.0, elec_cot=0.0,
                mean_com_margin_m=0.0, min_com_margin_m=0.0, mean_icp_margin_m=0.0,
                icp_inside_pct=0.0, mean_angmom_norm_nms=0.0, mean_stance_slip_mps=0.0,
                peak_impact_impulse_ns=0.0, torque_violation_rate=0.0,
                double_support_pct=0.0, flight_pct=0.0,
            )
        dur = n * self.dt_ctrl
        mech_e = float(sum(m.mech_power_w for m in self._history) * self.dt_ctrl)
        elec_e = float(sum(m.elec_power_w for m in self._history) * self.dt_ctrl)
        dist = max(1e-3, float(self._path_dist_m))
        mg_d = self.robot_mass_kg * GRAVITY * dist

        # Compute net displacement (less inflated by lateral sway than path integral)
        net_disp = (
            float(np.linalg.norm(self._prev_com_xy - self._start_com_xy))
            if (self._start_com_xy is not None and self._prev_com_xy is not None)
            else 0.0
        )
        # Only average valid stance frames for support polygon margins (never flight NaNs!)
        com_margins = [m.com_support_margin_m for m in self._history if not math.isnan(m.com_support_margin_m)]
        icp_margins = [m.icp_support_margin_m for m in self._history if not math.isnan(m.icp_support_margin_m)]
        ang_norms = [float(np.linalg.norm(m.centroidal_angmom_xyz)) for m in self._history]
        slips = [m.stance_foot_slip_mps for m in self._history if m.gait_phase != "FLIGHT"]
        ds_cnt = sum(1 for m in self._history if m.gait_phase == "DS")
        fl_cnt = sum(1 for m in self._history if m.gait_phase == "FLIGHT")
        viol_cnt = sum(1 for m in self._history if m.torque_env_violations > 0)

        mg_d = self.robot_mass_kg * GRAVITY * max(1e-3, net_disp)
        valid_walk = net_disp >= 0.05
        return EpisodeLocomotionSummary(
            steps=n,
            duration_s=dur,
            distance_m=net_disp,
            total_mass_kg=self.robot_mass_kg,
            mech_energy_j=mech_e,
            elec_energy_j=elec_e,
            mech_cot=(mech_e / mg_d) if valid_walk else float("nan"),
            elec_cot=(elec_e / mg_d) if valid_walk else float("nan"),
            mean_com_margin_m=float(np.mean(com_margins)) if com_margins else float("nan"),
            min_com_margin_m=float(np.min(com_margins)) if com_margins else float("nan"),
            mean_icp_margin_m=float(np.mean(icp_margins)) if icp_margins else float("nan"),
            icp_inside_pct=(100.0 * sum(1 for x in icp_margins if x >= 0.0) / len(icp_margins)) if icp_margins else 0.0,
            mean_angmom_norm_nms=float(np.mean(ang_norms)),
            mean_stance_slip_mps=float(np.mean(slips)) if slips else 0.0,
            peak_impact_impulse_ns=float(max(m.impact_impulse_ns for m in self._history)),
            torque_violation_rate=viol_cnt / n,
            double_support_pct=100.0 * ds_cnt / n,
            flight_pct=100.0 * fl_cnt / n,
        )
