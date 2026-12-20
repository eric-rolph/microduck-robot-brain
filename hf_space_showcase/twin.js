"use strict";

/* Client-side 15-DOF Microduck 3D Browser Twin:
 * - Articulated 16-body, 15-DOF Pollen Microduck v2026_12 CAD meshes rendered in Three.js WebGL
 *   (exact MuJoCo body_pos/body_quat/Z-hinge kinematics: hip_yaw, hip_roll, hip_pitch, knee, ankle,
 *    neck_pitch, head_pitch, head_yaw, head_roll, mouth + body heading duckYaw), with Canvas 2D fallback
 * - Two honest drive modes:
 *     1. "Kinematic Replay (Held-Out Bank Trajectory)" — instant 25 Hz held-out trajectory playback
 *     2. "Live WASM ONNX (v7_pi_fast · 819 KiB)" — client-side onnxruntime-web WASM inference
 *        packing the exact 330-D 5-tick history observation vector into universal_duckmotion_v7_pi_fast.onnx
 * - Exact Pollen mouth-v1 XL330 URDF hard-stop clamps (head_roll +/-0.436 rad, neck_pitch [-1.05, +1.04] rad)
 * - 16-25 deg balance-attenuation/cutoff safety guard on emotion offsets when IMU drift is uncalibrated
 * - Distinct stylized 3D world props + client-side Wavefront .obj parser (per-o/g AABB + 0.34 m spawn-bubble protection)
 * - Square 8-connected A* occupancy map with continuous post-arrival anchoring (zero clip teleport)
 * - DOM-safe HUD labeling (zero innerHTML interpolation)
 */
(function () {
  const canvas = document.getElementById("twin-3d");
  const mapCanvas = document.getElementById("twin-map");
  const mctx = mapCanvas.getContext("2d");
  const hud = document.getElementById("twin-hud");
  const astarStatus = document.getElementById("astar-status");
  const playPauseBtn = document.getElementById("btn-play-pause");
  const timelineSlider = document.getElementById("sl-timeline");
  const frameReadout = document.getElementById("frame-readout");
  const objDropzone = document.getElementById("obj-dropzone");
  const objFileInput = document.getElementById("obj-file-input");
  const objStatus = document.getElementById("obj-status");
  const onnxModeBtn = document.getElementById("btn-onnx-mode");

  // Orbit camera presets (Three.js Y-up space where duck +X is forward, -Z is left, +Y is up)
  const CAM_PRESETS = {
    iso: { yaw: 0.62, pitch: 0.32, dist: 0.78 },
    front: { yaw: 0.0, pitch: 0.16, dist: 0.68 },
    side: { yaw: 1.57, pitch: 0.18, dist: 0.74 },
    top: { yaw: 0.62, pitch: 1.24, dist: 1.45 },
  };

  const state = {
    data: null,
    cadManifest: null,
    activeWorld: "workshop",
    activeWorldLabel: "Workshop",
    activeTheme: { bg: "#10151F", grid: "#1E293B", accent: "#D97706" },
    activeClip: "bow",
    clipTimeS: 0.0,
    playing: true,
    speed: 1.0,
    driveMode: "kinematic", // "kinematic" | "onnx"
    activeEmotion: null,
    emoTimeS: 0.0,
    yaw: CAM_PRESETS.iso.yaw,
    pitch: CAM_PRESETS.iso.pitch,
    dist: CAM_PRESETS.iso.dist,
    dragging: false,
    lastMouse: [0, 0],
    backlashDeg: 0.0,
    imuBiasDeg: 0.0,
    applyCalib: true,
    duckXY: [0.0, 0.0],
    duckYaw: 0.0,
    navAnchorMode: false,
    path: [],
    obstacles: [],
    lastTime: performance.now(),
    viewW: 900,
    viewH: 490,
    rendererKind: "initializing", // "webgl" | "canvas2d"
    // Live in-browser onnxruntime-web WASM policy state
    onnx: {
      loading: false,
      ready: false,
      error: null,
      session: null,
      inName: "obs",
      outName: "actions",
      runningStep: false,
      accumS: 0.0,
      lastInferMs: 0.0,
      trackRmseDeg: 0.0,
      inferCount: 0,
      q15: new Float32Array(15),
      qd15: new Float32Array(15),
      lastAction: new Float32Array(15),
      prevBacklashPos: new Float32Array(15),
      proprioHist: new Float32Array(5 * 51),
      histPrimed: false,
      initializedClip: "",
    },
  };

  // Pre-build DOM-safe HUD nodes (zero innerHTML interpolation -> safe for custom .obj filenames)
  hud.textContent = "";
  const hudL1 = document.createElement("span");
  hudL1.className = "hud-line";
  const hudModeLabel = document.createTextNode("Mode: ");
  const hudModeVal = document.createElement("span");
  hudModeVal.className = "hud-strong";
  hudModeVal.textContent = "Kinematic Replay (Held-Out Bank Trajectory)";
  const hudModeTail = document.createTextNode(" · 15-DOF CAD");
  hudL1.append(hudModeLabel, hudModeVal, hudModeTail);

  const hudL2 = document.createElement("span");
  hudL2.className = "hud-line";
  const hudL2Text = document.createTextNode("");
  const hudL2Warn = document.createElement("span");
  hudL2Warn.className = "hud-warn";
  hudL2.append(hudL2Text, hudL2Warn);

  const hudL3 = document.createElement("span");
  hudL3.className = "hud-line";
  const hudL4 = document.createElement("span");
  hudL4.className = "hud-line";
  hud.append(hudL1, hudL2, hudL3, hudL4);

  let audioCtx = null;
  function playDuckChime(name) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      const freqs = { curious: 520, angry: 310, defiant: 380, devastated: 260, happy: 640, startled: 740, proud: 480, shy: 440 };
      const f0 = freqs[name] || 500;
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(f0, now);
      osc.frequency.exponentialRampToValueAtTime(f0 * 1.18, now + 0.14);
      osc.frequency.exponentialRampToValueAtTime(f0 * 0.88, now + 0.34);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.12, now + 0.04);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now);
      osc.stop(now + 0.4);
    } catch {
      /* Audio autoplay blocked until user gesture */
    }
  }

  // Client-side Wavefront .obj parser matching microduck_brain/world_loader.py (per-o/g AABB + 0.34 m spawn-bubble)
  function parseObjToObstacles(text, fallbackName) {
    const groups = new Map();
    let cur = fallbackName || "mesh";
    const lines = text.split(/\r?\n/);
    for (const raw of lines) {
      const line = raw.trim();
      if (line.startsWith("o ") || line.startsWith("g ")) {
        const g = line.slice(2).trim();
        if (g) cur = g.replace(/\s+/g, "_");
      } else if (line.startsWith("v ")) {
        const p = line.split(/\s+/);
        if (p.length >= 4) {
          const x = Number(p[1]), y = Number(p[2]), z = Number(p[3]);
          if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
            if (!groups.has(cur)) groups.set(cur, { min: [x, y, z], max: [x, y, z], count: 0 });
            const b = groups.get(cur);
            b.min[0] = Math.min(b.min[0], x); b.min[1] = Math.min(b.min[1], y); b.min[2] = Math.min(b.min[2], z);
            b.max[0] = Math.max(b.max[0], x); b.max[1] = Math.max(b.max[1], y); b.max[2] = Math.max(b.max[2], z);
            b.count += 1;
          }
        }
      }
    }
    const obstacles = [];
    for (const [gname, b] of groups.entries()) {
      if (b.count < 3) continue;
      const sx = b.max[0] - b.min[0], sy = b.max[1] - b.min[1], sz = b.max[2] - b.min[2];
      if (sx > 2.2 || sy > 2.2 || sz < 0.03) continue;
      const cx = Math.max(-1.05, Math.min(1.05, 0.5 * (b.min[0] + b.max[0])));
      const cy = Math.max(-1.05, Math.min(1.05, 0.5 * (b.min[1] + b.max[1])));
      const hx = Math.max(0.05, Math.min(0.32, 0.5 * sx));
      const hy = Math.max(0.05, Math.min(0.32, 0.5 * sy));
      const h = Math.max(0.10, Math.min(0.40, sz));
      const clearX = Math.max(0, Math.abs(cx) - hx);
      const clearY = Math.max(0, Math.abs(cy) - hy);
      if (Math.hypot(clearX, clearY) < 0.34) continue;
      obstacles.push({ x: cx, y: cy, r: Math.max(hx, hy), h, kind: "crate", name: gname });
    }
    return obstacles;
  }

  // 8-connected A* planner on 24x24 grid spanning [-1.2, 1.2] m
  const G = 24;
  function worldToCell(x, y) {
    return [
      Math.max(0, Math.min(G - 1, Math.floor(((x + 1.2) / 2.4) * G))),
      Math.max(0, Math.min(G - 1, Math.floor(((1.2 - y) / 2.4) * G))),
    ];
  }
  function cellToWorld(cx, cy) {
    return [-1.2 + ((cx + 0.5) / G) * 2.4, 1.2 - ((cy + 0.5) / G) * 2.4];
  }
  function isBlocked(cx, cy) {
    const [wx, wy] = cellToWorld(cx, cy);
    for (const o of state.obstacles) {
      if (Math.hypot(wx - o.x, wy - o.y) < o.r + 0.12) return true;
    }
    return false;
  }
  function planAStar(sx, sy, gx, gy) {
    const [scx, scy] = worldToCell(sx, sy);
    const [gcx, gcy] = worldToCell(gx, gy);
    if (isBlocked(gcx, gcy)) return [];
    const key = (x, y) => `${x},${y}`;
    const open = [[0, scx, scy]];
    const came = {};
    const gScore = { [key(scx, scy)]: 0 };
    const dirs = [[-1, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1], [-1, -1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [1, 1, 1.414]];
    while (open.length) {
      open.sort((a, b) => a[0] - b[0]);
      const [, cx, cy] = open.shift();
      if (cx === gcx && cy === gcy) {
        const pts = [];
        let cur = key(cx, cy);
        while (cur) {
          const [px, py] = cur.split(",").map(Number);
          pts.push(cellToWorld(px, py));
          cur = came[cur];
        }
        return pts.reverse();
      }
      for (const [dx, dy, cost] of dirs) {
        const nx = cx + dx, ny = cy + dy;
        if (nx < 0 || nx >= G || ny < 0 || ny >= G || isBlocked(nx, ny)) continue;
        const nk = key(nx, ny);
        const cand = gScore[key(cx, cy)] + cost;
        if (cand < (gScore[nk] ?? 1e9)) {
          gScore[nk] = cand;
          came[nk] = key(cx, cy);
          open.push([cand + Math.hypot(gcx - nx, gcy - ny), nx, ny]);
        }
      }
    }
    return [];
  }

  function getActiveClip() {
    return (state.data && state.data.clips[state.activeClip]) || null;
  }

  function lerpArr(a, b, t) {
    const out = new Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = a[i] + t * (b[i] - a[i]);
    return out;
  }

  function sampleClipFieldAtTime(clip, fieldName, timeS, clampEnd = false) {
    const arr = clip?.[fieldName];
    if (!arr || !arr.length) return null;
    const fps = clip.fps || 25;
    const total = arr.length;
    const dur = total / fps;
    let tSample = timeS;
    if (clampEnd) {
      tSample = Math.max(0.0, Math.min(dur - 1.0 / fps, timeS));
      const fFloat = tSample * fps;
      const i0 = Math.min(total - 1, Math.floor(fFloat));
      const i1 = Math.min(total - 1, i0 + 1);
      const frac = fFloat - i0;
      return lerpArr(arr[i0], arr[i1], frac);
    }
    let wrapped = tSample % dur;
    if (wrapped < 0) wrapped += dur;
    const fFloat = wrapped * fps;
    const i0 = Math.floor(fFloat) % total;
    const i1 = (i0 + 1) % total;
    const frac = fFloat - Math.floor(fFloat);
    return lerpArr(arr[i0], arr[i1], frac);
  }

  function getEmotionOverlayAndSafety() {
    const residualTiltDeg = state.applyCalib ? 0.0 : Math.abs(state.imuBiasDeg);
    let emoSafetyScale = 1.0;
    if (residualTiltDeg >= 25.0) emoSafetyScale = 0.0;
    else if (residualTiltDeg > 16.0) emoSafetyScale = Math.max(0.0, 1.0 - (residualTiltDeg - 16.0) / 9.0);

    const offsets5 = [0, 0, 0, 0, 0];
    if (state.activeEmotion && state.data && state.data.emotions[state.activeEmotion] && emoSafetyScale > 0) {
      const emo = state.data.emotions[state.activeEmotion];
      const efps = emo.fps || 30.0;
      const fFloat = state.emoTimeS * efps;
      const i0 = Math.min(emo.frames.length - 1, Math.floor(fFloat));
      const i1 = Math.min(emo.frames.length - 1, i0 + 1);
      const a = Math.max(0, Math.min(1, fFloat - i0));
      const f0 = emo.frames[i0], f1 = emo.frames[i1];
      for (let k = 0; k < 5; k++) offsets5[k] = (f0[k] + a * (f1[k] - f0[k])) * emoSafetyScale;
    }
    return { offsets5, residualTiltDeg, emoSafetyScale };
  }

  function clampUrdfHeadAndJoints(q15) {
    const limits = state.data?.onnx_meta?.joint_limits_15;
    if (limits && limits.length === 15) {
      for (let i = 0; i < 15; i++) {
        q15[i] = Math.max(limits[i][0], Math.min(limits[i][1], q15[i]));
      }
    }
    // Exact Pollen mouth-v1 XL330 URDF hard-stop clamps (head_roll strictly +/-0.436 rad = +/-25 deg)
    q15[5] = Math.max(-1.05, Math.min(1.04, q15[5]));
    q15[6] = Math.max(-0.85, Math.min(0.95, q15[6]));
    q15[7] = Math.max(-1.15, Math.min(1.15, q15[7]));
    q15[8] = Math.max(-0.436, Math.min(0.436, q15[8]));
    q15[9] = Math.max(0.0, Math.min(0.44, q15[9]));
    return q15;
  }

  // --- Live In-Browser onnxruntime-web WASM Policy Engine (330-D History-5 -> 15-D) ---
  function loadExternalScript(src) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${src}"]`);
      if (existing) {
        if (window.ort) return resolve();
        existing.addEventListener("load", () => resolve());
        existing.addEventListener("error", () => reject(new Error(`Failed loading ${src}`)));
        return;
      }
      const s = document.createElement("script");
      s.src = src;
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error(`Failed loading ${src}`));
      document.head.appendChild(s);
    });
  }

  function resetOnnxStateForClip() {
    const clip = getActiveClip();
    const ox = state.onnx;
    const defPose = state.data?.onnx_meta?.default_pose_15;
    if (clip && clip.q14?.length) {
      const q14 = sampleClipFieldAtTime(clip, "q14", state.clipTimeS) || clip.q14[0];
      for (let i = 0; i < 9; i++) ox.q15[i] = q14[i];
      ox.q15[9] = 0.05;
      for (let i = 0; i < 5; i++) ox.q15[10 + i] = q14[9 + i];
    } else if (defPose) {
      for (let i = 0; i < 15; i++) ox.q15[i] = defPose[i];
    }
    ox.qd15.fill(0);
    ox.lastAction.fill(0);
    ox.prevBacklashPos.set(ox.q15);
    ox.proprioHist.fill(0);
    ox.histPrimed = false;
    ox.accumS = 0.0;
    ox.initializedClip = state.activeClip;
  }

  async function ensureOnnxSessionReady() {
    const ox = state.onnx;
    if (ox.ready && ox.session) return true;
    if (ox.loading) return false;
    ox.loading = true;
    ox.error = null;
    if (onnxModeBtn) onnxModeBtn.textContent = "Loading WASM ONNX...";
    try {
      await loadExternalScript("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js");
      if (!window.ort) throw new Error("onnxruntime-web global not found");
      // Single-threaded WASM works cleanly on static hosts without COOP/COEP headers!
      window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.wasm.proxy = false;
      const modelUrl = state.data?.onnx_meta?.model_url || "data/universal_duckmotion_v7_pi_fast.onnx";
      const sizeKib = Math.round(state.data?.onnx_meta?.size_kib || 819);
      const session = await window.ort.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      ox.session = session;
      ox.inName = session.inputNames[0] || "obs";
      ox.outName = session.outputNames[0] || "actions";
      ox.ready = true;
      resetOnnxStateForClip();
      if (onnxModeBtn) onnxModeBtn.textContent = `WASM ONNX Surrogate (v7 · ${sizeKib} KiB)`;
      return true;
    } catch (err) {
      ox.error = err?.message || String(err);
      ox.ready = false;
      state.driveMode = "kinematic";
      const sizeKib = Math.round(state.data?.onnx_meta?.size_kib || 819);
      if (onnxModeBtn) onnxModeBtn.textContent = `WASM ONNX Surrogate (v7 · ${sizeKib} KiB)`;
      document.querySelectorAll("#mode-group button").forEach((el) => el.classList.toggle("is-active", el.dataset.mode === "kinematic"));
      return false;
    } finally {
      ox.loading = false;
    }
  }

  async function runOneOnnxTick(timeS) {
    const ox = state.onnx;
    const clip = getActiveClip();
    const meta = state.data?.onnx_meta;
    if (!ox.ready || !ox.session || !clip || !meta || ox.runningStep) return;
    if (ox.initializedClip !== state.activeClip) resetOnnxStateForClip();

    ox.runningStep = true;
    try {
      const obsDim = meta.obs_dim || 330;
      const historyLen = meta.history_len || (obsDim === 330 ? 5 : 1);
      const hasContact = Boolean(meta.has_contact_target) || obsDim === 330;
      const obs = new Float32Array(obsDim);
      const defPose = meta.default_pose_15;
      const lookSteps = meta.lookahead_steps || [1, 4, 10, 20];
      const farStep = meta.far_horizon_step || 10;
      const actionScale = meta.action_scale || 1.0;

      // Build 51-D current proprio tick: gyro(3) + grav(3) + q_rel(15) + qd(15) + last_action(15)
      const proprio51 = new Float32Array(51);
      const gravRefNow = sampleClipFieldAtTime(clip, "grav_ref", timeS) || [0, 0, -1];
      const effBiasRad = state.applyCalib ? 0.0 : (state.imuBiasDeg * Math.PI) / 180.0;
      const cb = Math.cos(effBiasRad), sb = Math.sin(effBiasRad);
      // Apply R_y(effBiasRad) to trunk gravity so uncalibrated IMU bias visibly challenges the neural policy
      proprio51[0] = 0.0;
      proprio51[1] = effBiasRad * 0.15;
      proprio51[2] = 0.0;
      proprio51[3] = cb * gravRefNow[0] + sb * gravRefNow[2];
      proprio51[4] = gravRefNow[1];
      proprio51[5] = -sb * gravRefNow[0] + cb * gravRefNow[2];
      for (let i = 0; i < 15; i++) {
        proprio51[6 + i] = ox.q15[i] - defPose[i];
        proprio51[21 + i] = ox.qd15[i];
        proprio51[36 + i] = ox.lastAction[i];
      }

      let ptr = 0;
      if (historyLen > 1) {
        if (!ox.histPrimed) {
          for (let h = 0; h < historyLen; h++) ox.proprioHist.set(proprio51, h * 51);
          ox.histPrimed = true;
        } else {
          ox.proprioHist.copyWithin(0, 51, historyLen * 51);
          ox.proprioHist.set(proprio51, (historyLen - 1) * 51);
        }
        obs.set(ox.proprioHist.subarray(0, historyLen * 51), 0);
        ptr = historyLen * 51;
      } else {
        obs.set(proprio51, 0);
        ptr = 51;
      }

      // 4x14 lookahead deltas at +1, +4, +10, +20 (50 Hz ticks -> *0.02s, end-clamped to match UniversalDuckMotionPlayer!)
      const clipDur = (clip.q14.length || 1) / (clip.fps || 25);
      let localTimeS = timeS % clipDur;
      if (localTimeS < 0) localTimeS += clipDur;
      const qCurr14 = new Float32Array(14);
      for (let i = 0; i < 9; i++) qCurr14[i] = ox.q15[i];
      for (let i = 0; i < 5; i++) qCurr14[9 + i] = ox.q15[10 + i];
      for (let h = 0; h < 4; h++) {
        const dh = lookSteps[h] || 1;
        const ref14 = sampleClipFieldAtTime(clip, "q14", localTimeS + dh * 0.02, true) || clip.q14[0];
        for (let j = 0; j < 14; j++) obs[ptr++] = ref14[j] - qCurr14[j];
      }

      // mouth delta target (incorporates active audio-synced emotion beak opening!)
      const { offsets5 } = getEmotionOverlayAndSafety();
      const mouthTarget = Math.max(0.0, Math.min(0.44, 0.05 + offsets5[4]));
      obs[ptr++] = mouthTarget - ox.q15[9];

      // dual-horizon grav_ref(6) + root_vel_local(6) + foot_z_ref(4) [+ contact_ref(2)]
      const g1 = sampleClipFieldAtTime(clip, "grav_ref", localTimeS + 0.02, true) || [0, 0, -1];
      const gf = sampleClipFieldAtTime(clip, "grav_ref", localTimeS + farStep * 0.02, true) || [0, 0, -1];
      const v1 = sampleClipFieldAtTime(clip, "rvel", localTimeS + 0.02, true) || [0, 0, 0];
      const vf = sampleClipFieldAtTime(clip, "rvel", localTimeS + farStep * 0.02, true) || [0, 0, 0];
      const f1 = sampleClipFieldAtTime(clip, "foot_z", localTimeS + 0.02, true) || [0.003, 0.003];
      const ff = sampleClipFieldAtTime(clip, "foot_z", localTimeS + farStep * 0.02, true) || [0.003, 0.003];
      obs[ptr++] = g1[0]; obs[ptr++] = g1[1]; obs[ptr++] = g1[2];
      obs[ptr++] = gf[0]; obs[ptr++] = gf[1]; obs[ptr++] = gf[2];
      obs[ptr++] = v1[0]; obs[ptr++] = v1[1]; obs[ptr++] = v1[2];
      obs[ptr++] = vf[0]; obs[ptr++] = vf[1]; obs[ptr++] = vf[2];
      obs[ptr++] = f1[0]; obs[ptr++] = f1[1];
      obs[ptr++] = ff[0]; obs[ptr++] = ff[1];
      if (hasContact) {
        const c1 = sampleClipFieldAtTime(clip, "contact_ref", localTimeS + 0.02, true) || [f1[0] < 0.018 ? 1.0 : 0.0, f1[1] < 0.018 ? 1.0 : 0.0];
        obs[ptr++] = c1[0] >= 0.5 ? 1.0 : 0.0;
        obs[ptr++] = c1[1] >= 0.5 ? 1.0 : 0.0;
      }

      // Execute client-side WASM neural policy forward pass
      const t0 = performance.now();
      const tensor = new window.ort.Tensor("float32", obs, [1, obsDim]);
      const feeds = { [ox.inName]: tensor };
      const results = await ox.session.run(feeds);
      const t1 = performance.now();
      ox.lastInferMs = ox.inferCount === 0 ? (t1 - t0) : (ox.lastInferMs * 0.8 + (t1 - t0) * 0.2);
      ox.inferCount += 1;

      const act = results[ox.outName].data;
      const halfBlRad = (state.backlashDeg * Math.PI) / 360.0;
      const refNow14 = sampleClipFieldAtTime(clip, "q14", localTimeS, true) || clip.q14[0];
      const nextCand = new Float32Array(15);
      for (let i = 0; i < 15; i++) {
        const a = Math.max(-2.5, Math.min(2.5, act[i]));
        ox.lastAction[i] = a;
        const tgt = defPose[i] + actionScale * a;
        // Compliance-matched XL330 kinematic surrogate (alpha=0.15 reflects gravity-loaded leg PD compliance!)
        const nextIdeal = ox.q15[i] + 0.15 * (tgt - ox.q15[i]);
        let nextQ = nextIdeal;
        if (halfBlRad > 1e-4) {
          const prev = ox.prevBacklashPos[i];
          if (nextIdeal - prev > halfBlRad) nextQ = nextIdeal - halfBlRad;
          else if (nextIdeal - prev < -halfBlRad) nextQ = nextIdeal + halfBlRad;
          else nextQ = prev;
        }
        nextCand[i] = nextQ;
      }
      // Clamp URDF hard stops BEFORE computing qd15 & updating backlash memory (zero clamp-induced velocity spikes!)
      clampUrdfHeadAndJoints(nextCand);
      let sqErr = 0.0;
      for (let i = 0; i < 15; i++) {
        ox.qd15[i] = Math.max(-10.0, Math.min(10.0, (nextCand[i] - ox.q15[i]) / 0.02));
        ox.prevBacklashPos[i] = nextCand[i];
        ox.q15[i] = nextCand[i];
      }
      for (let j = 0; j < 9; j++) { const d = ox.q15[j] - refNow14[j]; sqErr += d * d; }
      for (let j = 0; j < 5; j++) { const d = ox.q15[10 + j] - refNow14[9 + j]; sqErr += d * d; }
      ox.trackRmseDeg = Math.sqrt(sqErr / 14.0) * 57.2958;
    } catch (err) {
      ox.error = err?.message || String(err);
    } finally {
      ox.runningStep = false;
    }
  }

  function samplePose15AndOffset() {
    const q15 = new Array(15).fill(0);
    let clipXY = [0, 0];
    let frameIdx = 0;
    let totalFrames = 1;
    let fps = 25;
    const clip = getActiveClip();
    if (clip && clip.q14.length > 0) {
      fps = clip.fps || 25;
      totalFrames = clip.q14.length;
      frameIdx = Math.floor(state.clipTimeS * fps) % totalFrames;
      if (frameIdx < 0) frameIdx += totalFrames;
      if (state.driveMode === "onnx" && state.onnx.ready) {
        for (let i = 0; i < 15; i++) q15[i] = state.onnx.q15[i];
      } else {
        const q14 = sampleClipFieldAtTime(clip, "q14", state.clipTimeS) || clip.q14[frameIdx];
        for (let i = 0; i < 9; i++) q15[i] = q14[i];
        q15[9] = 0.05;
        for (let i = 0; i < 5; i++) q15[10 + i] = q14[9 + i];
      }
      if (clip.xy && clip.xy[frameIdx] && state.path.length === 0 && !state.navAnchorMode) {
        clipXY = sampleClipFieldAtTime(clip, "xy", state.clipTimeS) || [clip.xy[frameIdx][0], clip.xy[frameIdx][1]];
      }
    }

    const { offsets5, residualTiltDeg, emoSafetyScale } = getEmotionOverlayAndSafety();
    if (emoSafetyScale > 0 && state.activeEmotion) {
      q15[5] += offsets5[0];
      q15[6] += offsets5[1];
      q15[7] += offsets5[2];
      q15[8] += offsets5[3];
      if (state.driveMode !== "onnx") q15[9] += offsets5[4];
    }

    if (state.driveMode !== "onnx" && state.backlashDeg > 0.05) {
      const bl = (state.backlashDeg * Math.PI) / 180.0;
      const jit = Math.sin(performance.now() * 0.018) * bl * 0.5;
      q15[2] += jit; q15[12] -= jit;
    }
    clampUrdfHeadAndJoints(q15);
    return { q15, clipXY, residualTiltDeg, emoSafetyScale, frameIdx, totalFrames, fps };
  }

  // --- Three.js WebGL Articulated 15-DOF CAD Renderer ---
  const gl = {
    THREE: null,
    renderer: null,
    scene: null,
    camera: null,
    worldGroup: null,
    floorMesh: null,
    gridHelper: null,
    propsGroup: null,
    pathGroup: null,
    duckRoot: null,
    duckTiltGroup: null,
    jointPivots: new Array(15).fill(null),
    ankleLeftNode: null,
    ankleRightNode: null,
    soleTestVec: null,
    keyLight: null,
    rimLight: null,
    hemiLight: null,
  };

  async function initThreeWebGL() {
    const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js");
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(state.activeTheme.bg || "#10151F");
    scene.fog = new THREE.FogExp2(state.activeTheme.bg || "#10151F", 0.22);

    const camera = new THREE.PerspectiveCamera(40, 900 / 490, 0.04, 18);

    // Three-point studio lighting tailored for industrial-design CAD plastics + anodized metals
    const hemiLight = new THREE.HemisphereLight(0xfff7ed, 0x334155, 1.15);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.85);
    keyLight.position.set(1.6, 2.6, 1.4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.3;
    keyLight.shadow.camera.far = 7.5;
    keyLight.shadow.camera.left = -1.5;
    keyLight.shadow.camera.right = 1.5;
    keyLight.shadow.camera.top = 1.5;
    keyLight.shadow.camera.bottom = -1.5;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.85);
    rimLight.position.set(-1.8, 1.5, -1.6);
    scene.add(rimLight);

    // MuJoCo Z-up world inside Three.js Y-up space via single exact right-handed rotation R_x(-pi/2)
    const worldGroup = new THREE.Group();
    worldGroup.rotation.x = -Math.PI / 2;
    scene.add(worldGroup);

    const floorGeo = new THREE.PlaneGeometry(2.8, 2.8);
    const floorMat = new THREE.MeshStandardMaterial({ color: 0x161f2e, roughness: 0.86, metalness: 0.06 });
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.receiveShadow = true;
    worldGroup.add(floorMesh);

    const gridHelper = new THREE.GridHelper(2.4, 12, 0x475569, 0x263244);
    gridHelper.rotation.x = Math.PI / 2; // Align grid into MuJoCo XY plane inside worldGroup
    gridHelper.position.z = 0.001;
    worldGroup.add(gridHelper);

    const propsGroup = new THREE.Group();
    const pathGroup = new THREE.Group();
    worldGroup.add(propsGroup, pathGroup);

    // Fetch & assemble exact 16-body articulated Pollen Microduck v2026_12 CAD rig
    const [cadRes, binRes] = await Promise.all([
      fetch("data/microduck_cad_15dof.json"),
      fetch("data/microduck_cad_15dof.bin"),
    ]);
    if (!cadRes.ok || !binRes.ok) throw new Error("Failed loading 15-DOF Microduck CAD bundle");
    const manifest = await cadRes.json();
    const binBuf = await binRes.arrayBuffer();
    state.cadManifest = manifest;

    const duckRoot = new THREE.Group();
    const duckTiltGroup = new THREE.Group();
    duckRoot.add(duckTiltGroup);
    worldGroup.add(duckRoot);

    const bodyNodes = new Map();
    const matCache = new Map();
    const invScale = 1.0 / (manifest.quant_scale || 25000.0);

    function getMaterial(p) {
      const k = `${p.color}|${p.metalness}|${p.roughness}|${p.emissive}`;
      if (matCache.has(k)) return matCache.get(k);
      const col = new THREE.Color(p.color);
      const mat = new THREE.MeshStandardMaterial({
        color: col,
        metalness: p.metalness ?? 0.12,
        roughness: p.roughness ?? 0.42,
        emissive: p.emissive > 0 ? col : new THREE.Color(0x000000),
        emissiveIntensity: p.emissive || 0.0,
      });
      matCache.set(k, mat);
      return mat;
    }

    for (const b of manifest.bodies) {
      const frameNode = new THREE.Group();
      frameNode.name = `frame_${b.name}`;
      if (b.parent === 0) {
        frameNode.position.set(0, 0, 0);
        frameNode.quaternion.set(0, 0, 0, 1);
        duckTiltGroup.add(frameNode);
      } else {
        frameNode.position.set(b.pos[0], b.pos[1], b.pos[2]);
        // MuJoCo quaternion (w, x, y, z) -> Three.js quaternion (x, y, z, w)
        frameNode.quaternion.set(b.quat_wxyz[1], b.quat_wxyz[2], b.quat_wxyz[3], b.quat_wxyz[0]);
        const parentPivot = bodyNodes.get(b.parent) || duckTiltGroup;
        parentPivot.add(frameNode);
      }

      // Every Pollen Microduck hinge joint rotates strictly around local +Z
      const pivotNode = new THREE.Group();
      pivotNode.name = b.name;
      frameNode.add(pivotNode);
      bodyNodes.set(b.id, pivotNode);
      if (b.joint_index >= 0 && b.joint_index < 15) {
        gl.jointPivots[b.joint_index] = pivotNode;
      }
      if (b.name === "ankle_left") gl.ankleLeftNode = pivotNode;
      if (b.name === "ankle_right") gl.ankleRightNode = pivotNode;

      for (const part of b.parts) {
        const i16 = new Int16Array(binBuf, part.v_off, part.v_cnt * 3);
        const posF32 = new Float32Array(i16.length);
        for (let i = 0; i < i16.length; i++) posF32[i] = i16[i] * invScale;
        const idxU16 = new Uint16Array(binBuf, part.i_off, part.i_cnt);

        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.BufferAttribute(posF32, 3));
        geom.setIndex(new THREE.BufferAttribute(idxU16, 1));
        geom.computeVertexNormals();

        const mesh = new THREE.Mesh(geom, getMaterial(part));
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        pivotNode.add(mesh);
      }
    }

    gl.THREE = THREE;
    gl.renderer = renderer;
    gl.scene = scene;
    gl.camera = camera;
    gl.worldGroup = worldGroup;
    gl.floorMesh = floorMesh;
    gl.gridHelper = gridHelper;
    gl.propsGroup = propsGroup;
    gl.pathGroup = pathGroup;
    gl.duckRoot = duckRoot;
    gl.duckTiltGroup = duckTiltGroup;
    gl.soleTestVec = new THREE.Vector3();
    gl.keyLight = keyLight;
    gl.rimLight = rimLight;
    gl.hemiLight = hemiLight;

    state.rendererKind = "webgl";
    rebuildThreeWorldProps();
    return true;
  }

  function clearGroup(group) {
    if (!group) return;
    while (group.children.length > 0) {
      const ch = group.children[0];
      group.remove(ch);
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) {
        if (Array.isArray(ch.material)) ch.material.forEach((m) => m.dispose());
        else ch.material.dispose();
      }
    }
  }

  function rebuildThreeWorldProps() {
    if (state.rendererKind !== "webgl" || !gl.THREE) return;
    const THREE = gl.THREE;
    const bgHex = state.activeTheme.bg || "#10151F";
    gl.scene.background = new THREE.Color(bgHex);
    gl.scene.fog = new THREE.FogExp2(bgHex, 0.22);

    const floorTint = state.activeWorld === "candy_factory"
      ? 0x261733
      : (state.activeWorld === "zen_courtyard" ? 0x162624 : 0x182130);
    gl.floorMesh.material.color.setHex(floorTint);

    clearGroup(gl.propsGroup);
    for (const o of state.obstacles) {
      const r = o.r || 0.14;
      const h = o.h || 0.22;
      const kind = o.kind || "crate";
      const g = new THREE.Group();
      g.position.set(o.x, o.y, 0);

      const addMesh = (geo, col, zOff, opts = {}) => {
        const m = new THREE.Mesh(
          geo,
          new THREE.MeshStandardMaterial({
            color: col,
            roughness: opts.roughness ?? 0.55,
            metalness: opts.metalness ?? 0.12,
            emissive: opts.emissive ? new THREE.Color(opts.emissive) : new THREE.Color(0x000000),
            emissiveIntensity: opts.emissiveIntensity ?? 0.0,
          }),
        );
        if (opts.rotX) m.rotation.x = opts.rotX;
        m.position.z = zOff;
        m.castShadow = true;
        m.receiveShadow = true;
        g.add(m);
      };

      if (kind === "vat") {
        addMesh(new THREE.CylinderGeometry(r * 0.88, r * 0.94, h, 24), 0x6b4423, h * 0.5, { rotX: Math.PI / 2, metalness: 0.45, roughness: 0.32 });
        addMesh(new THREE.CylinderGeometry(r * 0.78, r * 0.78, 0.02, 24), 0x451a03, h + 0.005, { rotX: Math.PI / 2, roughness: 0.18 });
      } else if (kind === "pillar") {
        addMesh(new THREE.CylinderGeometry(r * 0.65, r * 0.65, h, 20), 0xec4899, h * 0.5, { rotX: Math.PI / 2, roughness: 0.3 });
        addMesh(new THREE.CylinderGeometry(r * 0.72, r * 0.72, 0.035, 20), 0xfdf2f8, h * 0.35, { rotX: Math.PI / 2 });
        addMesh(new THREE.CylinderGeometry(r * 0.72, r * 0.72, 0.035, 20), 0xfdf2f8, h * 0.72, { rotX: Math.PI / 2 });
      } else if (kind === "lantern") {
        addMesh(new THREE.BoxGeometry(r * 1.15, r * 1.15, h * 0.52), 0x64748b, h * 0.26, { roughness: 0.78 });
        addMesh(new THREE.BoxGeometry(r * 0.82, r * 0.82, h * 0.34), 0xfde68a, h * 0.68, { emissive: 0xf59e0b, emissiveIntensity: 0.85 });
        addMesh(new THREE.ConeGeometry(r * 0.98, h * 0.26, 4), 0x475569, h * 0.96, { rotX: Math.PI / 2, roughness: 0.75 });
      } else if (kind === "plinth") {
        addMesh(new THREE.BoxGeometry(r * 1.4, r * 1.4, h * 0.68), 0x78716c, h * 0.34, { roughness: 0.8 });
        addMesh(new THREE.CylinderGeometry(0.016, 0.024, h * 0.45, 10), 0x78350f, h * 0.85, { rotX: Math.PI / 2 });
        addMesh(new THREE.DodecahedronGeometry(r * 0.52, 1), 0x10b981, h * 1.12, { roughness: 0.7 });
      } else if (kind === "bench") {
        const isZen = state.activeWorld === "zen_courtyard";
        addMesh(new THREE.BoxGeometry(r * 1.85, r * 0.92, h * 0.26), isZen ? 0xa3b18a : 0xb45309, h * 0.87, { roughness: 0.6 });
        addMesh(new THREE.BoxGeometry(r * 1.65, r * 0.74, h * 0.74), isZen ? 0x588157 : 0x451a03, h * 0.37, { roughness: 0.75 });
      } else if (kind === "table") {
        addMesh(new THREE.BoxGeometry(r * 1.7, r * 1.25, h * 0.18), 0x64748b, h * 0.91, { metalness: 0.35, roughness: 0.4 });
        addMesh(new THREE.BoxGeometry(r * 1.4, r * 0.95, h * 0.82), 0x334155, h * 0.41, { roughness: 0.7 });
      } else {
        const col = state.activeWorld === "candy_factory" ? 0xf59e0b : 0x92400e;
        addMesh(new THREE.BoxGeometry(r * 1.5, r * 1.5, h), col, h * 0.5, { roughness: 0.65 });
      }
      gl.propsGroup.add(g);
    }
  }

  let lastPathKey = "";
  function syncThreePath() {
    if (state.rendererKind !== "webgl" || !gl.THREE) return;
    const pKey = state.path.map((p) => `${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(";");
    if (pKey === lastPathKey) return;
    lastPathKey = pKey;
    clearGroup(gl.pathGroup);
    if (state.path.length < 2) return;
    const THREE = gl.THREE;
    const pts = state.path.map(([x, y]) => new THREE.Vector3(x, y, 0.012));
    const curve = new THREE.CatmullRomCurve3(pts);
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(curve, Math.max(12, pts.length * 4), 0.0085, 8, false),
      new THREE.MeshStandardMaterial({ color: 0x34d399, emissive: 0x10b981, emissiveIntensity: 0.65, roughness: 0.3 }),
    );
    gl.pathGroup.add(tube);
    const goal = pts[pts.length - 1];
    const beacon = new THREE.Mesh(
      new THREE.CylinderGeometry(0.032, 0.032, 0.014, 20),
      new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x34d399, emissiveIntensity: 0.75 }),
    );
    beacon.rotation.x = Math.PI / 2;
    beacon.position.set(goal.x, goal.y, 0.008);
    gl.pathGroup.add(beacon);
  }

  function renderThreeScene(poseInfo) {
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, Math.round(rect.width || 900));
    const cssH = Math.max(220, Math.round(rect.height || 490));
    if (cssW !== state.viewW || cssH !== state.viewH) {
      state.viewW = cssW;
      state.viewH = cssH;
      gl.renderer.setSize(cssW, cssH, false);
      gl.camera.aspect = cssW / cssH;
      gl.camera.updateProjectionMatrix();
    }

    const { q15, clipXY } = poseInfo;
    const effImuRad = state.applyCalib ? 0.0 : (state.imuBiasDeg * Math.PI) / 180.0;
    const hdg = state.duckYaw;
    const cH = Math.cos(hdg), sH = Math.sin(hdg);
    const dxClip = cH * (clipXY[0] * 0.55) - sH * (clipXY[1] * 0.55);
    const dyClip = sH * (clipXY[0] * 0.55) + cH * (clipXY[1] * 0.55);
    const bx = Math.max(-1.05, Math.min(1.05, state.duckXY[0] + dxClip));
    const by = Math.max(-1.05, Math.min(1.05, state.duckXY[1] + dyClip));

    // Apply all 15 exact Z-hinge joint angles to articulated CAD rig
    for (let j = 0; j < 15; j++) {
      if (gl.jointPivots[j]) gl.jointPivots[j].rotation.z = q15[j];
    }

    // Place trunk & dynamically ground lowest foot sole corner cleanly onto z = 0 floor plane!
    gl.duckRoot.position.set(bx, by, 0.12);
    gl.duckRoot.rotation.set(0, 0, hdg);
    gl.duckTiltGroup.rotation.set(0, effImuRad * 0.65, 0);
    gl.duckRoot.updateMatrixWorld(true);

    let minY = 999.0;
    const solePtsL = [[-0.032, -0.022, -0.034], [0.018, -0.022, -0.034], [-0.032, 0.008, -0.034], [0.018, 0.008, -0.034]];
    const solePtsR = [[-0.032, -0.008, -0.034], [0.018, -0.008, -0.034], [-0.032, 0.022, -0.034], [0.018, 0.022, -0.034]];
    if (gl.ankleLeftNode) {
      for (const pt of solePtsL) {
        gl.soleTestVec.set(pt[0], pt[1], pt[2]);
        gl.ankleLeftNode.localToWorld(gl.soleTestVec);
        if (gl.soleTestVec.y < minY) minY = gl.soleTestVec.y;
      }
    }
    if (gl.ankleRightNode) {
      for (const pt of solePtsR) {
        gl.soleTestVec.set(pt[0], pt[1], pt[2]);
        gl.ankleRightNode.localToWorld(gl.soleTestVec);
        if (gl.soleTestVec.y < minY) minY = gl.soleTestVec.y;
      }
    }
    if (minY < 900.0) {
      gl.duckRoot.position.z += (0.001 - minY);
    }

    syncThreePath();

    // Smooth orbit camera centered on the articulated Microduck in Three.js Y-up world space
    const tgtX = bx;
    const tgtY = 0.145;
    const tgtZ = -by;
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    gl.camera.position.set(
      tgtX + state.dist * cp * cy,
      tgtY + state.dist * sp,
      tgtZ + state.dist * cp * sy,
    );
    gl.camera.lookAt(tgtX, tgtY, tgtZ);
    gl.renderer.render(gl.scene, gl.camera);
    return { bx, by, hdg };
  }

  // --- Graceful Canvas 2D Fallback (used ONLY if WebGL/CDN fails) ---
  let ctx2d = null;
  function initCanvas2DFallback() {
    ctx2d = canvas.getContext("2d");
    state.rendererKind = "canvas2d";
  }

  function renderCanvas2DScene(poseInfo) {
    if (!ctx2d) return { bx: state.duckXY[0], by: state.duckXY[1], hdg: state.duckYaw };
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, Math.round(rect.width || 900));
    const cssH = Math.max(220, Math.round(rect.height || 490));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    state.viewW = cssW;
    state.viewH = cssH;

    const project = (p) => {
      const cy = Math.cos(state.yaw + 0.8), sy = Math.sin(state.yaw + 0.8);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const x1 = p[0] * cy - p[1] * sy;
      const y1 = p[0] * sy + p[1] * cy;
      const z1 = p[2] - 0.14;
      const y2 = y1 * cp - z1 * sp;
      const z2 = y1 * sp + z1 * cp;
      const d = state.dist * 1.9 + y2;
      const s = (Math.min(cssW, cssH) * 1.25) / Math.max(0.35, d);
      return [cssW * 0.5 + x1 * s, cssH * 0.62 - z2 * s];
    };
    const line = (a, b, col, w) => {
      const pa = project(a), pb = project(b);
      ctx2d.strokeStyle = col; ctx2d.lineWidth = w; ctx2d.lineCap = "round";
      ctx2d.beginPath(); ctx2d.moveTo(pa[0], pa[1]); ctx2d.lineTo(pb[0], pb[1]); ctx2d.stroke();
    };
    ctx2d.fillStyle = state.activeTheme.bg || "#10151F";
    ctx2d.fillRect(0, 0, cssW, cssH);
    for (let i = -6; i <= 6; i++) {
      const v = i * 0.2;
      line([v, -1.2, 0], [v, 1.2, 0], "#1E293B", 1);
      line([-1.2, v, 0], [1.2, v, 0], "#1E293B", 1);
    }
    const { q15, clipXY } = poseInfo;
    const hdg = state.duckYaw;
    const bx = Math.max(-1.05, Math.min(1.05, state.duckXY[0] + clipXY[0] * 0.55));
    const by = Math.max(-1.05, Math.min(1.05, state.duckXY[1] + clipXY[1] * 0.55));
    line([bx, by, 0.01], [bx, by, 0.16], "#F8FAFC", 10);
    line([bx, by, 0.16], [bx + 0.05 * Math.cos(hdg), by + 0.05 * Math.sin(hdg), 0.24 + q15[5] * 0.04], "#E89B22", 7);
    return { bx, by, hdg };
  }

  function updateHudAndScrubber(poseInfo, posOut) {
    const { q15, residualTiltDeg, emoSafetyScale, frameIdx, totalFrames, fps } = poseInfo;
    if (Number(timelineSlider.max) !== Math.max(0, totalFrames - 1)) {
      timelineSlider.max = String(Math.max(0, totalFrames - 1));
    }
    timelineSlider.value = String(frameIdx);
    const fStr = String(frameIdx + 1).padStart(3, "0");
    frameReadout.textContent = `f ${fStr} / ${totalFrames} · ${(frameIdx / fps).toFixed(2)}s`;

    const clipName = getActiveClip()?.clip_id || state.activeClip;
    const cadLabel = state.rendererKind === "webgl" ? "15-DOF CAD (WebGL)" : "15-DOF Fallback (2D)";
    if (state.driveMode === "onnx" && state.onnx.ready) {
      const dimTag = (state.data?.onnx_meta?.obs_dim || 330) === 330 ? "v7_pi_fast 330-D" : "v4_pi_fast 124-D";
      hudModeVal.textContent = `Kinematic Joint Surrogate · WASM ONNX (${dimTag} · ${state.onnx.lastInferMs.toFixed(2)} ms · not rigid-body MuJoCo)`;
      hudModeTail.textContent = ` · Track RMSE ${state.onnx.trackRmseDeg.toFixed(1)}° · ${cadLabel}`;
    } else if (state.driveMode === "onnx" && state.onnx.loading) {
      const sizeKib = Math.round(state.data?.onnx_meta?.size_kib || 819);
      hudModeVal.textContent = `Loading onnxruntime-web WASM (${sizeKib} KiB)...`;
      hudModeTail.textContent = ` · ${cadLabel}`;
    } else {
      hudModeVal.textContent = "Kinematic Replay (Held-Out Bank Trajectory)";
      hudModeTail.textContent = ` · ${cadLabel}`;
    }

    const arrestTag = residualTiltDeg >= 25.0
      ? " [BALANCE ARREST: EMOTION ZEROED]"
      : (emoSafetyScale < 1.0 ? ` [ATTEN ${(emoSafetyScale * 100).toFixed(0)}%]` : "");
    hudL2Text.textContent = `World: ${state.activeWorldLabel} · Clip: ${clipName} · Emotion: ${state.activeEmotion || "idle"}`;
    hudL2Warn.textContent = arrestTag + (state.onnx.error ? ` [WASM ERR: ${state.onnx.error}]` : "");
    hudL3.textContent = `Backlash: ${state.backlashDeg.toFixed(1)}° total (±${(state.backlashDeg * 0.5).toFixed(1)}°) · IMU Drift: ${residualTiltDeg.toFixed(1)}° (${state.applyCalib ? "calibrated" : "uncalibrated"})`;
    hudL4.textContent = `Beak: ${(q15[9] * 57.3).toFixed(1)}° · Heading: ${(posOut.hdg * 57.3).toFixed(0)}° · Pos: (${posOut.bx.toFixed(2)}, ${posOut.by.toFixed(2)}) m`;
  }

  function drawMap() {
    const W = mapCanvas.width, H = mapCanvas.height;
    mctx.fillStyle = "#0F172A";
    mctx.fillRect(0, 0, W, H);
    const toPx = (x, y) => [((x + 1.2) / 2.4) * W, ((1.2 - y) / 2.4) * H];

    mctx.strokeStyle = "#1E293B";
    mctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      mctx.beginPath(); mctx.moveTo((W / 6) * i, 0); mctx.lineTo((W / 6) * i, H); mctx.stroke();
      mctx.beginPath(); mctx.moveTo(0, (H / 6) * i); mctx.lineTo(W, (H / 6) * i); mctx.stroke();
    }
    for (const o of state.obstacles) {
      const [ox, oy] = toPx(o.x, o.y);
      const pr = (o.r / 2.4) * W;
      mctx.fillStyle = "rgba(239, 68, 68, 0.55)";
      mctx.beginPath();
      mctx.arc(ox, oy, pr, 0, Math.PI * 2);
      mctx.fill();
      mctx.strokeStyle = "rgba(252, 165, 165, 0.7)";
      mctx.lineWidth = 1;
      mctx.stroke();
    }
    if (state.path.length > 1) {
      mctx.strokeStyle = "#34D399";
      mctx.lineWidth = 2.5;
      mctx.beginPath();
      state.path.forEach(([x, y], i) => {
        const [px, py] = toPx(x, y);
        if (i === 0) mctx.moveTo(px, py); else mctx.lineTo(px, py);
      });
      mctx.stroke();
    }
    const [dx, dy] = toPx(state.duckXY[0], state.duckXY[1]);
    mctx.fillStyle = "#F59E0B";
    mctx.beginPath();
    mctx.arc(dx, dy, 6, 0, Math.PI * 2);
    mctx.fill();
    mctx.strokeStyle = "#FDE68A";
    mctx.lineWidth = 2;
    mctx.beginPath();
    mctx.moveTo(dx, dy);
    mctx.lineTo(dx + Math.cos(state.duckYaw) * 14, dy - Math.sin(state.duckYaw) * 14);
    mctx.stroke();
  }

  function tick(now) {
    const dt = Math.min(0.05, (now - state.lastTime) / 1000.0);
    state.lastTime = now;
    if (state.playing) {
      state.clipTimeS += dt * state.speed;
      if (state.activeEmotion && state.data?.emotions[state.activeEmotion]) {
        state.emoTimeS += dt * state.speed;
        const emo = state.data.emotions[state.activeEmotion];
        const dur = emo.frames.length / (emo.fps || 30.0);
        if (state.emoTimeS >= dur) {
          state.activeEmotion = null;
          state.emoTimeS = 0.0;
        }
      }
      if (state.path.length > 0) {
        const [tx, ty] = state.path[0];
        const dx = tx - state.duckXY[0], dy = ty - state.duckXY[1];
        const dist = Math.hypot(dx, dy);
        if (dist < 0.03) {
          state.path.shift();
        } else {
          const targetYaw = Math.atan2(dy, dx);
          let diff = ((targetYaw - state.duckYaw + Math.PI) % (2 * Math.PI)) - Math.PI;
          if (diff < -Math.PI) diff += 2 * Math.PI;
          state.duckYaw += diff * Math.min(1.0, dt * 8.0 * state.speed);
          state.duckXY[0] += (dx / dist) * (0.45 * dt * state.speed);
          state.duckXY[1] += (dy / dist) * (0.45 * dt * state.speed);
        }
      }
      if (state.driveMode === "onnx" && state.onnx.ready && !state.onnx.runningStep) {
        state.onnx.accumS += dt * state.speed;
        if (state.onnx.accumS >= 0.02) {
          state.onnx.accumS = state.onnx.accumS % 0.02;
          runOneOnnxTick(state.clipTimeS);
        }
      }
    }

    const poseInfo = samplePose15AndOffset();
    const posOut = state.rendererKind === "webgl" ? renderThreeScene(poseInfo) : renderCanvas2DScene(poseInfo);
    updateHudAndScrubber(poseInfo, posOut);
    drawMap();
    requestAnimationFrame(tick);
  }

  async function init() {
    try {
      const res = await fetch("data/twin_demo_clips.json");
      if (!res.ok) throw new Error(`HTTP ${res.status} loading twin_demo_clips.json`);
      state.data = await res.json();
    } catch (err) {
      hudL2Text.textContent = `Error loading twin assets: ${err.message}`;
      return;
    }

    const worlds = state.data.worlds || { workshop: { label: "Workshop", obstacles: [] } };
    const worldHost = document.getElementById("world-buttons");

    const setWorld = (wk, customObs = null, customLabel = null) => {
      state.activeWorld = wk;
      const winfo = worlds[wk];
      state.activeWorldLabel = customLabel || winfo?.label || wk;
      state.activeTheme = winfo?.theme || { bg: "#10151F", grid: "#1E293B", accent: "#E89B22" };
      state.obstacles = (customObs || winfo?.obstacles || []).map((o) => ({ ...o }));
      state.path = [];
      state.duckXY = [0.0, 0.0];
      state.duckYaw = 0.0;
      state.navAnchorMode = false;
      rebuildThreeWorldProps();
    };
    setWorld(Object.keys(worlds)[0]);

    // Populate UI controls immediately on first paint so sidebar never blocks on WebGL/CDN download
    Object.entries(worlds).forEach(([wk, winfo]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill-btn" + (wk === state.activeWorld ? " is-active" : "");
      b.textContent = winfo.label || wk;
      b.onclick = () => {
        setWorld(wk);
        worldHost.querySelectorAll(".pill-btn").forEach((el) => el.classList.toggle("is-active", el === b));
      };
      worldHost.appendChild(b);
    });

    // Local .obj drag-and-drop & file picker support
    const handleObjFile = async (file) => {
      if (!file) return;
      if (!file.name.toLowerCase().endsWith(".obj")) {
        objStatus.textContent = "Please provide a Wavefront .obj file.";
        return;
      }
      const txt = await file.text();
      const obs = parseObjToObstacles(txt, file.name.replace(/\.obj$/i, ""));
      if (obs.length === 0) {
        objStatus.textContent = `No valid obstacles outside 0.34 m spawn bubble found in ${file.name}.`;
        return;
      }
      setWorld("custom_obj", obs, `Custom .obj: ${file.name}`);
      worldHost.querySelectorAll(".pill-btn").forEach((el) => el.classList.remove("is-active"));
      objStatus.textContent = `Loaded ${obs.length} obstacles from ${file.name}.`;
    };
    objFileInput.addEventListener("change", (e) => { handleObjFile(e.target.files?.[0]); });
    objDropzone.addEventListener("dragover", (e) => { e.preventDefault(); objDropzone.classList.add("is-dragover"); });
    objDropzone.addEventListener("dragleave", () => { objDropzone.classList.remove("is-dragover"); });
    objDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      objDropzone.classList.remove("is-dragover");
      handleObjFile(e.dataTransfer?.files?.[0]);
    });

    const clipHost = document.getElementById("clip-buttons");
    Object.keys(state.data.clips).forEach((k) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill-btn" + (k === state.activeClip ? " is-active" : "");
      b.textContent = k;
      b.onclick = () => {
        state.activeClip = k;
        state.clipTimeS = 0.0;
        state.navAnchorMode = false;
        if (state.onnx.ready) resetOnnxStateForClip();
        clipHost.querySelectorAll(".pill-btn").forEach((el) => el.classList.toggle("is-active", el === b));
      };
      clipHost.appendChild(b);
    });

    const emoHost = document.getElementById("emotion-buttons");
    Object.keys(state.data.emotions).forEach((k) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill-btn";
      b.textContent = k;
      b.onclick = () => {
        state.activeEmotion = k;
        state.emoTimeS = 0.0;
        playDuckChime(k);
      };
      emoHost.appendChild(b);
    });

    // Mode toggle: Kinematic Replay vs Live In-Browser WASM ONNX Policy
    document.querySelectorAll("#mode-group button").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const mode = btn.dataset.mode || "kinematic";
        state.driveMode = mode;
        document.querySelectorAll("#mode-group button").forEach((el) => el.classList.toggle("is-active", el === btn));
        if (mode === "onnx") {
          const ok = await ensureOnnxSessionReady();
          if (ok) {
            resetOnnxStateForClip();
            await runOneOnnxTick(state.clipTimeS);
          }
        }
      });
    });

    const updatePlayBtn = () => {
      playPauseBtn.textContent = state.playing ? "Pause" : "Play";
      playPauseBtn.classList.toggle("is-active", state.playing);
    };
    playPauseBtn.addEventListener("click", () => {
      state.playing = !state.playing;
      updatePlayBtn();
    });
    timelineSlider.addEventListener("input", (e) => {
      const clip = getActiveClip();
      const fps = clip?.fps || 25;
      state.clipTimeS = Number(e.target.value) / fps;
      if (state.onnx.ready) resetOnnxStateForClip();
    });
    document.querySelectorAll("#speed-group button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.speed = Number(btn.dataset.speed || "1");
        document.querySelectorAll("#speed-group button").forEach((el) => el.classList.toggle("is-active", el === btn));
      });
    });
    document.querySelectorAll("#cam-group button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.cam;
        const preset = CAM_PRESETS[key === "reset" ? "iso" : key] || CAM_PRESETS.iso;
        state.yaw = preset.yaw;
        state.pitch = preset.pitch;
        state.dist = preset.dist;
        const activeKey = key === "reset" ? "iso" : key;
        document.querySelectorAll("#cam-group button").forEach((el) => el.classList.toggle("is-active", el.dataset.cam === activeKey));
      });
    });

    document.getElementById("sl-backlash").addEventListener("input", (e) => {
      state.backlashDeg = Number(e.target.value);
      document.getElementById("val-backlash").textContent = `${state.backlashDeg.toFixed(1)}°`;
    });
    document.getElementById("sl-imu").addEventListener("input", (e) => {
      state.imuBiasDeg = Number(e.target.value);
      document.getElementById("val-imu").textContent = `${state.imuBiasDeg.toFixed(1)}°`;
    });
    document.getElementById("chk-calib").addEventListener("change", (e) => {
      state.applyCalib = Boolean(e.target.checked);
    });

    canvas.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      state.dragging = true;
      state.lastMouse = [e.clientX, e.clientY];
    });
    window.addEventListener("pointerup", () => { state.dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!state.dragging) return;
      state.yaw += (e.clientX - state.lastMouse[0]) * 0.008;
      state.pitch = Math.max(0.05, Math.min(1.42, state.pitch + (e.clientY - state.lastMouse[1]) * 0.006));
      state.lastMouse = [e.clientX, e.clientY];
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.dist = Math.max(0.42, Math.min(2.2, state.dist + e.deltaY * 0.0008));
    }, { passive: false });

    mapCanvas.addEventListener("click", (e) => {
      const r = mapCanvas.getBoundingClientRect();
      const wx = ((e.clientX - r.left) / r.width) * 2.4 - 1.2;
      const wy = 1.2 - ((e.clientY - r.top) / r.height) * 2.4;
      const path = planAStar(state.duckXY[0], state.duckXY[1], wx, wy);
      if (path.length) {
        state.path = path;
        state.navAnchorMode = true;
        astarStatus.textContent = `A* planned ${path.length} collision-free waypoints to (${wx.toFixed(2)}, ${wy.toFixed(2)}) m.`;
      } else {
        astarStatus.textContent = `Goal (${wx.toFixed(2)}, ${wy.toFixed(2)}) m is inside an obstacle inflation zone.`;
      }
    });

    // Initialize Three.js WebGL 15-DOF CAD Renderer (with automatic Canvas 2D fallback)
    try {
      await initThreeWebGL();
    } catch (err) {
      console.warn("WebGL CAD init fell back to 2D:", err);
      initCanvas2DFallback();
    }

    requestAnimationFrame(tick);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
