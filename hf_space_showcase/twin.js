"use strict";

/* Client-side 15-DOF Microduck 3D Browser Twin:
 * - Full 15-DOF forward kinematics (hip_yaw, hip_roll, hip_pitch, knee, ankle + 4-DOF neck/head + beak + body heading yaw)
 * - Exact Pollen mouth-v1 XL330 URDF hard-stop clamps (head_roll +/-0.436 rad, neck_pitch [-1.05, +1.04] rad)
 * - Decoupled 25 Hz held-out trajectory clock & 30 Hz time-interpolated Pollen emotion clock with play/pause, scrubber, speed & camera presets
 * - 16-25 deg balance-attenuation/cutoff safety guard on emotion offsets when IMU drift is uncalibrated
 * - Distinct stylized 3D world props + client-side Wavefront .obj parser (per-o/g AABB + 0.34 m spawn-bubble protection)
 * - Square 8-connected A* occupancy map with seamless post-arrival anchoring (zero clip teleport)
 * - Truthful DOM-safe HUD labeling ("Kinematic Replay — Held-Out Bank Trajectory", zero innerHTML interpolation)
 */
(function () {
  const canvas = document.getElementById("twin-3d");
  const ctx = canvas.getContext("2d");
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

  const CAM_PRESETS = {
    iso: { yaw: 0.72, pitch: 0.34, zoom: 1.0 },
    front: { yaw: 1.57, pitch: 0.16, zoom: 1.12 },
    side: { yaw: 0.0, pitch: 0.18, zoom: 1.08 },
    top: { yaw: 0.72, pitch: 1.12, zoom: 0.92 },
  };

  const state = {
    data: null,
    activeWorld: "workshop",
    activeWorldLabel: "Workshop",
    activeTheme: { bg: "#10151F", grid: "#1E293B", accent: "#D97706" },
    activeClip: "bow",
    clipTimeS: 0.0,
    playing: true,
    speed: 1.0,
    activeEmotion: null,
    emoTimeS: 0.0,
    yaw: CAM_PRESETS.iso.yaw,
    pitch: CAM_PRESETS.iso.pitch,
    zoom: CAM_PRESETS.iso.zoom,
    dragging: false,
    lastMouse: [0, 0],
    backlashDeg: 0.0,
    imuBiasDeg: 0.0,
    applyCalib: true,
    duckXY: [0.0, 0.0],
    duckYaw: 0.0,
    navAnchorMode: false, // Prevents clip XY snap-back once user navigates with A*
    path: [],
    obstacles: [],
    lastTime: performance.now(),
    viewW: 900,
    viewH: 540,
  };

  function syncCanvasResolution() {
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, Math.round(rect.width || 900));
    const cssH = Math.max(220, Math.round(rect.height || 490));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    state.viewW = cssW;
    state.viewH = cssH;
  }

  // Pre-build DOM-safe HUD nodes (zero innerHTML interpolation -> safe for custom .obj filenames)
  hud.textContent = "";
  const hudL1 = document.createElement("span");
  hudL1.className = "hud-line";
  const hudModeLabel = document.createTextNode("Mode: ");
  const hudModeVal = document.createElement("span");
  hudModeVal.className = "hud-strong";
  hudModeVal.textContent = "Kinematic Replay (Held-Out Bank Trajectory)";
  const hudModeTail = document.createTextNode(" · 15-DOF mouth-v1");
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

  // Client-side Wavefront .obj parser matching microduck_brain/world_loader.py (per-o/g AABB + 0.34 m spawn-bubble protection)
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

  function rotZ(v, ang) {
    const c = Math.cos(ang), s = Math.sin(ang);
    return [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]];
  }
  function rotX(v, ang) {
    const c = Math.cos(ang), s = Math.sin(ang);
    return [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]];
  }
  function rotY(v, ang) {
    const c = Math.cos(ang), s = Math.sin(ang);
    return [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]];
  }
  function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }

  function project3D(p) {
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const x1 = p[0] * cy - p[1] * sy;
    const y1 = p[0] * sy + p[1] * cy;
    const z1 = p[2] - 0.14;
    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;
    const d = 1.65 / state.zoom + y2;
    const focal = Math.min(state.viewW, state.viewH) * 1.28;
    const scale = focal / Math.max(0.35, d);
    return [state.viewW * 0.5 + x1 * scale, state.viewH * 0.62 - z2 * scale, d];
  }

  function drawLine3D(a, b, color, width) {
    const pa = project3D(a), pb = project3D(b);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
  }

  function drawPoly3D(pts, fill, stroke) {
    const pr = pts.map(project3D);
    ctx.beginPath();
    ctx.moveTo(pr[0][0], pr[0][1]);
    for (let i = 1; i < pr.length; i++) ctx.lineTo(pr[i][0], pr[i][1]);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.25; ctx.stroke(); }
  }

  function drawBox3D(cx, cy, hx, hy, h, topCol, sideCol, edgeCol) {
    const b0 = [cx - hx, cy - hy, 0], b1 = [cx + hx, cy - hy, 0], b2 = [cx + hx, cy + hy, 0], b3 = [cx - hx, cy + hy, 0];
    const t0 = [cx - hx, cy - hy, h], t1 = [cx + hx, cy - hy, h], t2 = [cx + hx, cy + hy, h], t3 = [cx - hx, cy + hy, h];
    const faces = [
      [b0, b1, t1, t0],
      [b1, b2, t2, t1],
      [b2, b3, t3, t2],
      [b3, b0, t0, t3],
    ].map((f) => ({
      pts: f,
      depth: f.reduce((s, p) => s + project3D(p)[2], 0) / 4,
    })).sort((a, b) => b.depth - a.depth);
    for (const f of faces) drawPoly3D(f.pts, sideCol, edgeCol);
    drawPoly3D([t0, t1, t2, t3], topCol, edgeCol);
  }

  function drawObstacleProp(o) {
    const r = o.r || 0.14;
    const h = o.h || 0.22;
    const kind = o.kind || "crate";
    if (kind === "vat") {
      // Candy Factory chocolate vat: metallic cylinder + rich cocoa top
      drawBox3D(o.x, o.y, r * 0.85, r * 0.85, h, "#5C2E1B", "#6B4423", "#D97706");
      drawJointDot([o.x, o.y, h + 0.01], 11, "#78350F");
      drawJointDot([o.x, o.y, h + 0.015], 7, "#92400E");
    } else if (kind === "pillar") {
      // Candy Factory striped pillar
      drawBox3D(o.x, o.y, r * 0.72, r * 0.72, h, "#F472B6", "#BE185D", "#FBCFE8");
      drawLine3D([o.x, o.y, 0.06], [o.x, o.y, h - 0.03], "#FDF2F8", 5);
    } else if (kind === "lantern") {
      // Zen Courtyard tiered stone lantern with warm glow
      drawBox3D(o.x, o.y, r * 0.65, r * 0.65, h * 0.55, "#94A3B8", "#64748B", "#CBD5E1");
      drawBox3D(o.x, o.y, r * 0.48, r * 0.48, h * 0.88, "#FDE68A", "#D97706", "#FEF3C7");
      drawJointDot([o.x, o.y, h * 0.94], 10, "#475569");
    } else if (kind === "plinth") {
      // Zen Courtyard bonsai plinth + foliage
      drawBox3D(o.x, o.y, r * 0.78, r * 0.78, h * 0.68, "#A8A29E", "#78716C", "#D6D3D1");
      drawLine3D([o.x, o.y, h * 0.68], [o.x + 0.02, o.y, h * 1.02], "#78350F", 4);
      drawJointDot([o.x + 0.02, o.y, h * 1.10], 11, "#10B981");
      drawJointDot([o.x - 0.03, o.y + 0.02, h * 1.02], 7, "#34D399");
    } else if (kind === "bench") {
      // Workshop workbench or Zen bamboo bench
      const isZen = state.activeWorld === "zen_courtyard";
      drawBox3D(o.x, o.y, r * 0.95, r * 0.48, h, isZen ? "#A3B18A" : "#B45309", isZen ? "#588157" : "#78350F", isZen ? "#DAD7CD" : "#F59E0B");
    } else if (kind === "table") {
      drawBox3D(o.x, o.y, r * 0.88, r * 0.65, h, "#64748B", "#334155", "#94A3B8");
    } else {
      // Default wooden/caramel/custom .obj crate
      const isCandy = state.activeWorld === "candy_factory";
      drawBox3D(o.x, o.y, r * 0.8, r * 0.8, h, isCandy ? "#F59E0B" : "#92400E", isCandy ? "#B45309" : "#78350F", "#FDE68A");
    }
    const lblP = project3D([o.x, o.y, h + 0.06]);
    ctx.fillStyle = "rgba(226, 232, 240, 0.75)";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText((o.name || "obj").replace(/^custom_/, ""), lblP[0], lblP[1]);
    ctx.textAlign = "start";
  }

  function drawJointDot(p, r, color) {
    const pp = project3D(p);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(pp[0], pp[1], r, 0, Math.PI * 2);
    ctx.fill();
  }

  function getActiveClip() {
    return (state.data && state.data.clips[state.activeClip]) || null;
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
      const q14 = clip.q14[frameIdx];
      for (let i = 0; i < 9; i++) q15[i] = q14[i];
      q15[9] = 0.05;
      for (let i = 0; i < 5; i++) q15[10 + i] = q14[9 + i];
      // Only add clip root XY offset when not anchored by A* navigation (prevents teleport on arrival!)
      if (clip.xy && clip.xy[frameIdx] && state.path.length === 0 && !state.navAnchorMode) {
        clipXY = [clip.xy[frameIdx][0], clip.xy[frameIdx][1]];
      }
    }

    // Balance-guarded emotion overlay (matches Python ClosedLoopEmotionOverlay 16-25 deg cutoff + exact XL330 URDF limits)
    const residualTiltDeg = state.applyCalib ? 0.0 : Math.abs(state.imuBiasDeg);
    let emoSafetyScale = 1.0;
    if (residualTiltDeg >= 25.0) emoSafetyScale = 0.0;
    else if (residualTiltDeg > 16.0) emoSafetyScale = Math.max(0.0, 1.0 - (residualTiltDeg - 16.0) / 9.0);

    if (state.activeEmotion && state.data && state.data.emotions[state.activeEmotion] && emoSafetyScale > 0) {
      const emo = state.data.emotions[state.activeEmotion];
      const efps = emo.fps || 30.0;
      const fFloat = state.emoTimeS * efps;
      const i0 = Math.min(emo.frames.length - 1, Math.floor(fFloat));
      const i1 = Math.min(emo.frames.length - 1, i0 + 1);
      const a = Math.max(0, Math.min(1, fFloat - i0));
      const f0 = emo.frames[i0], f1 = emo.frames[i1];
      const lerp = (k) => (f0[k] + a * (f1[k] - f0[k])) * emoSafetyScale;
      // Exact Pollen mouth-v1 XL330 URDF hard-stop limits (head_roll strictly +/-0.436 rad = +/-25 deg)
      q15[5] = Math.max(-1.05, Math.min(1.04, q15[5] + lerp(0)));
      q15[6] = Math.max(-0.85, Math.min(0.95, q15[6] + lerp(1)));
      q15[7] = Math.max(-1.15, Math.min(1.15, q15[7] + lerp(2)));
      q15[8] = Math.max(-0.436, Math.min(0.436, q15[8] + lerp(3)));
      q15[9] = Math.max(0.0, Math.min(0.44, q15[9] + lerp(4)));
    }

    if (state.backlashDeg > 0.05) {
      const bl = (state.backlashDeg * Math.PI) / 180.0;
      const jit = Math.sin(performance.now() * 0.018) * bl * 0.5;
      q15[2] += jit; q15[12] -= jit;
    }
    return { q15, clipXY, residualTiltDeg, emoSafetyScale, frameIdx, totalFrames, fps };
  }

  function drawScene() {
    syncCanvasResolution();
    ctx.fillStyle = state.activeTheme.bg || "#10151F";
    ctx.fillRect(0, 0, state.viewW, state.viewH);

    const gridCol = state.activeTheme.grid || "#1F2937";
    for (let i = -6; i <= 6; i++) {
      const v = i * 0.2;
      drawLine3D([v, -1.2, 0], [v, 1.2, 0], gridCol, 1);
      drawLine3D([-1.2, v, 0], [1.2, v, 0], gridCol, 1);
    }

    // Painter-sort obstacles back-to-front by camera depth
    const sortedObs = [...state.obstacles].sort((a, b) => project3D([b.x, b.y, 0.1])[2] - project3D([a.x, a.y, 0.1])[2]);
    for (const o of sortedObs) {
      drawObstacleProp(o);
    }

    if (state.path.length > 1) {
      for (let i = 0; i < state.path.length - 1; i++) {
        drawLine3D([state.path[i][0], state.path[i][1], 0.008], [state.path[i + 1][0], state.path[i + 1][1], 0.008], "#34D399", 3);
      }
      const goal = state.path[state.path.length - 1];
      drawJointDot([goal[0], goal[1], 0.015], 5, "#10B981");
    }

    const { q15, clipXY, residualTiltDeg, emoSafetyScale, frameIdx, totalFrames, fps } = samplePose15AndOffset();
    const effImuRad = state.applyCalib ? 0.0 : (state.imuBiasDeg * Math.PI) / 180.0;
    const bodyTilt = effImuRad * 0.65;
    const hdg = state.duckYaw;
    const clipWorld = rotZ([clipXY[0] * 0.55, clipXY[1] * 0.55, 0.0], hdg);
    const bx = Math.max(-1.05, Math.min(1.05, state.duckXY[0] + clipWorld[0]));
    const by = Math.max(-1.05, Math.min(1.05, state.duckXY[1] + clipWorld[1]));
    const base = [bx, by, 0.155];
    const toWorld = (localV) => add3(base, rotZ(rotY(localV, bodyTilt), hdg));

    // Soft ground shadow ellipse under trunk
    const shadowP = project3D([bx, by, 0.002]);
    ctx.fillStyle = "rgba(0, 0, 0, 0.34)";
    ctx.beginPath();
    ctx.ellipse(shadowP[0], shadowP[1], 24 * state.zoom, 11 * state.zoom, 0, 0, Math.PI * 2);
    ctx.fill();

    // Full 15-DOF articulated leg kinematics (hip_yaw, hip_roll, hip_pitch, knee, ankle)
    const drawLeg = (sideSign, hyaw, hroll, hpitch, kneeA, ankleA) => {
      const hipLocal = [0.0, sideSign * 0.048, -0.015];
      const thighVec = rotZ(rotX(rotY([0, 0, -0.068], hpitch), hroll), hyaw);
      const kneeLocal = add3(hipLocal, thighVec);
      const shinVec = rotZ(rotX(rotY([0, 0, -0.070], hpitch + kneeA), hroll), hyaw);
      const ankleLocal = add3(kneeLocal, shinVec);
      const toeVec = rotZ(rotX(rotY([0.048, 0, 0], hpitch + kneeA + ankleA), hroll), hyaw);
      const toeLocal = add3(ankleLocal, toeVec);

      const hipW = toWorld(hipLocal);
      const kneeW = toWorld(kneeLocal);
      const ankleW = toWorld(ankleLocal);
      const toeW = toWorld(toeLocal);
      ankleW[2] = Math.max(0.012, ankleW[2]);
      toeW[2] = Math.max(0.008, toeW[2]);

      drawLine3D(base, hipW, "#CBD5E1", 5);
      drawLine3D(hipW, kneeW, "#E2E8F0", 6);
      drawLine3D(kneeW, ankleW, "#94A3B8", 5);
      drawLine3D(ankleW, toeW, "#E89B22", 7);
      drawJointDot(hipW, 4, "#F59E0B");
      drawJointDot(kneeW, 4, "#38BDF8");
    };
    drawLeg(1, q15[0], q15[1], q15[2], q15[3], q15[4]);
    drawLeg(-1, q15[10], q15[11], -q15[12], -q15[13], -q15[14]);

    // Trunk + 4-DOF neck/head + actuated mouth-v1 beak in robot heading frame
    const neckLocal = [0.015, 0.0, 0.055];
    const headRel = rotY(rotX([0, 0, 0.075], q15[8]), q15[5]);
    const headLocal = add3(neckLocal, headRel);
    const beakRot = (v) => rotZ(rotX(rotY(v, q15[5] + q15[6]), q15[8]), q15[7]);
    const upperBeakW = toWorld(add3(headLocal, beakRot([0.068, 0, 0.012 + q15[9] * 0.045])));
    const lowerBeakW = toWorld(add3(headLocal, beakRot([0.062, 0, -0.008 - q15[9] * 0.055])));

    const neckW = toWorld(neckLocal);
    const headW = toWorld(headLocal);
    drawLine3D(base, neckW, "#F8FAFC", 11);
    drawLine3D(neckW, headW, "#CBD5E1", 7);
    drawJointDot(headW, 13, "#F8FAFC");
    drawLine3D(headW, upperBeakW, "#E89B22", 6);
    drawLine3D(headW, lowerBeakW, "#D97706", 5);

    // Sync timeline scrubber & frame readout
    if (Number(timelineSlider.max) !== Math.max(0, totalFrames - 1)) {
      timelineSlider.max = String(Math.max(0, totalFrames - 1));
    }
    timelineSlider.value = String(frameIdx);
    const fStr = String(frameIdx + 1).padStart(3, "0");
    frameReadout.textContent = `f ${fStr} / ${totalFrames} · ${(frameIdx / fps).toFixed(2)}s`;

    // DOM-safe textContent HUD updates (zero HTML injection surface)
    const clipName = getActiveClip()?.clip_id || state.activeClip;
    const arrestTag = residualTiltDeg >= 25.0
      ? " [BALANCE ARREST: EMOTION ZEROED]"
      : (emoSafetyScale < 1.0 ? ` [ATTEN ${(emoSafetyScale * 100).toFixed(0)}%]` : "");
    hudL2Text.textContent = `World: ${state.activeWorldLabel} · Clip: ${clipName} · Emotion: ${state.activeEmotion || "idle"}`;
    hudL2Warn.textContent = arrestTag;
    hudL3.textContent = `Backlash: ±${state.backlashDeg.toFixed(1)}° · IMU Drift: ${residualTiltDeg.toFixed(1)}° (${state.applyCalib ? "calibrated" : "uncalibrated"})`;
    hudL4.textContent = `Beak: ${(q15[9] * 57.3).toFixed(1)}° · Heading: ${(hdg * 57.3).toFixed(0)}° · Pos: (${bx.toFixed(2)}, ${by.toFixed(2)}) m`;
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
    // Square 1:1 heading arrow (zero diagonal aspect distortion!)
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
    }
    drawScene();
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
    };
    setWorld(Object.keys(worlds)[0]);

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

    // Playback controls: Play/Pause, Scrubber, Speed, Camera Presets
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
        state.zoom = preset.zoom;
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
      state.pitch = Math.max(0.05, Math.min(1.18, state.pitch + (e.clientY - state.lastMouse[1]) * 0.006));
      state.lastMouse = [e.clientX, e.clientY];
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.zoom = Math.max(0.6, Math.min(1.8, state.zoom - e.deltaY * 0.001));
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

    requestAnimationFrame(tick);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
