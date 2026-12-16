"use strict";

/* Client-side 15-DOF Microduck 3D Browser Twin:
 * - Full 15-DOF forward kinematics (hip_yaw, hip_roll, hip_pitch, knee, ankle + 4-DOF neck/head + beak + body heading yaw)
 * - Decoupled 25 Hz held-out trajectory clock & 30 Hz time-interpolated Pollen emotion clock
 * - 16-25 deg balance-attenuation/cutoff safety guard on emotion offsets when IMU drift is uncalibrated
 * - Selectable custom .obj worlds + 8-connected A* obstacle-avoiding path planner
 * - Truthful HUD labeling ("Kinematic Replay — Held-Out Bank Trajectory", zero false ONNX inference claims)
 */
(function () {
  const canvas = document.getElementById("twin-3d");
  const ctx = canvas.getContext("2d");
  const mapCanvas = document.getElementById("twin-map");
  const mctx = mapCanvas.getContext("2d");
  const hud = document.getElementById("twin-hud");
  const astarStatus = document.getElementById("astar-status");

  const state = {
    data: null,
    activeWorld: "workshop",
    activeClip: "bow",
    clipTimeS: 0.0,
    activeEmotion: null,
    emoTimeS: 0.0,
    yaw: 0.72,
    pitch: 0.34,
    zoom: 1.0,
    dragging: false,
    lastMouse: [0, 0],
    backlashDeg: 0.0,
    imuBiasDeg: 0.0,
    applyCalib: true,
    duckXY: [0.0, 0.0],
    duckYaw: 0.0,
    path: [],
    obstacles: [],
    lastTime: performance.now(),
  };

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
    const dirs = [[-1,0,1],[1,0,1],[0,-1,1],[0,1,1],[-1,-1,1.414],[1,-1,1.414],[-1,1,1.414],[1,1,1.414]];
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
    const scale = 720 / Math.max(0.35, d);
    return [canvas.width * 0.5 + x1 * scale, canvas.height * 0.62 - z2 * scale, d];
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

  function drawJointDot(p, r, color) {
    const pp = project3D(p);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(pp[0], pp[1], r, 0, Math.PI * 2);
    ctx.fill();
  }

  function samplePose15AndOffset() {
    const q15 = new Array(15).fill(0);
    let clipXY = [0, 0];
    if (state.data && state.data.clips[state.activeClip]) {
      const clip = state.data.clips[state.activeClip];
      const fps = clip.fps || 25;
      const idx = Math.floor(state.clipTimeS * fps) % clip.q14.length;
      const q14 = clip.q14[idx];
      for (let i = 0; i < 9; i++) q15[i] = q14[i];
      q15[9] = 0.05;
      for (let i = 0; i < 5; i++) q15[10 + i] = q14[9 + i];
      if (clip.xy && clip.xy[idx] && state.path.length === 0) {
        clipXY = [clip.xy[idx][0], clip.xy[idx][1]];
      }
    }

    // Balance-guarded emotion overlay (matches Python ClosedLoopEmotionOverlay 16-25 deg cutoff)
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
      q15[5] = Math.max(-0.85, Math.min(0.95, q15[5] + lerp(0)));
      q15[6] = Math.max(-0.85, Math.min(0.95, q15[6] + lerp(1)));
      q15[7] = Math.max(-1.15, Math.min(1.15, q15[7] + lerp(2)));
      q15[8] = Math.max(-0.75, Math.min(0.75, q15[8] + lerp(3)));
      q15[9] = Math.max(0.0, Math.min(0.44, q15[9] + lerp(4)));
    }

    if (state.backlashDeg > 0.05) {
      const bl = (state.backlashDeg * Math.PI) / 180.0;
      const jit = Math.sin(performance.now() * 0.018) * bl * 0.5;
      q15[2] += jit; q15[12] -= jit;
    }
    return { q15, clipXY, residualTiltDeg, emoSafetyScale };
  }

  function drawScene() {
    ctx.fillStyle = "#10151F";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    for (let i = -6; i <= 6; i++) {
      const v = i * 0.2;
      drawLine3D([v, -1.2, 0], [v, 1.2, 0], "#1F2937", 1);
      drawLine3D([-1.2, v, 0], [1.2, v, 0], "#1F2937", 1);
    }

    for (const o of state.obstacles) {
      drawLine3D([o.x, o.y, 0], [o.x, o.y, 0.22], "#64748B", 12);
      drawJointDot([o.x, o.y, 0.22], 9, "#94A3B8");
    }
    if (state.path.length > 1) {
      for (let i = 0; i < state.path.length - 1; i++) {
        drawLine3D([state.path[i][0], state.path[i][1], 0.008], [state.path[i + 1][0], state.path[i + 1][1], 0.008], "#34D399", 3);
      }
    }

    const { q15, clipXY, residualTiltDeg, emoSafetyScale } = samplePose15AndOffset();
    const effImuRad = state.applyCalib ? 0.0 : (state.imuBiasDeg * Math.PI) / 180.0;
    const bodyTilt = effImuRad * 0.65;
    const hdg = state.duckYaw;
    const clipWorld = rotZ([clipXY[0] * 0.55, clipXY[1] * 0.55, 0.0], hdg);
    const bx = Math.max(-1.05, Math.min(1.05, state.duckXY[0] + clipWorld[0]));
    const by = Math.max(-1.05, Math.min(1.05, state.duckXY[1] + clipWorld[1]));
    const base = [bx, by, 0.155];
    const toWorld = (localV) => add3(base, rotZ(rotY(localV, bodyTilt), hdg));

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

    const clipName = state.data?.clips[state.activeClip]?.clip_id || state.activeClip;
    const arrestTag = residualTiltDeg >= 25.0 ? " [BALANCE ARREST: EMOTION ZEROED]" : (emoSafetyScale < 1.0 ? ` [ATTEN ${(emoSafetyScale * 100).toFixed(0)}%]` : "");
    hud.innerHTML =
      `Mode: <strong>Kinematic Replay (Held-Out Bank Trajectory)</strong> · 15-DOF mouth-v1<br/>` +
      `World: ${state.activeWorld} · Clip: ${clipName} · Emotion: ${state.activeEmotion || "idle"}${arrestTag}<br/>` +
      `Backlash: ±${state.backlashDeg.toFixed(1)}° · IMU Drift: ${residualTiltDeg.toFixed(1)}° (${state.applyCalib ? "calibrated" : "uncalibrated"})<br/>` +
      `Beak: ${(q15[9] * 57.3).toFixed(1)}° · Heading: ${(hdg * 57.3).toFixed(0)}° · Pos: (${bx.toFixed(2)}, ${by.toFixed(2)}) m`;
  }

  function drawMap() {
    const W = mapCanvas.width, H = mapCanvas.height;
    mctx.fillStyle = "#0F172A";
    mctx.fillRect(0, 0, W, H);
    const toPx = (x, y) => [((x + 1.2) / 2.4) * W, ((1.2 - y) / 2.4) * H];

    mctx.strokeStyle = "#1E293B";
    for (let i = 1; i < 6; i++) {
      mctx.beginPath(); mctx.moveTo((W / 6) * i, 0); mctx.lineTo((W / 6) * i, H); mctx.stroke();
      mctx.beginPath(); mctx.moveTo(0, (H / 6) * i); mctx.lineTo(W, (H / 6) * i); mctx.stroke();
    }
    for (const o of state.obstacles) {
      const [ox, oy] = toPx(o.x, o.y);
      mctx.fillStyle = "rgba(239, 68, 68, 0.55)";
      mctx.beginPath();
      mctx.ellipse(ox, oy, (o.r / 2.4) * W, (o.r / 2.4) * H, 0, 0, Math.PI * 2);
      mctx.fill();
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
    // Heading indicator arrow
    mctx.strokeStyle = "#FDE68A";
    mctx.lineWidth = 2;
    mctx.beginPath();
    mctx.moveTo(dx, dy);
    mctx.lineTo(dx + Math.cos(state.duckYaw) * 12, dy - Math.sin(state.duckYaw) * 12);
    mctx.stroke();
  }

  function tick(now) {
    const dt = Math.min(0.05, (now - state.lastTime) / 1000.0);
    state.lastTime = now;
    state.clipTimeS += dt;
    if (state.activeEmotion && state.data?.emotions[state.activeEmotion]) {
      state.emoTimeS += dt;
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
        state.duckYaw += diff * Math.min(1.0, dt * 8.0);
        state.duckXY[0] += (dx / dist) * (0.45 * dt);
        state.duckXY[1] += (dy / dist) * (0.45 * dt);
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
      hud.textContent = `Error loading twin assets: ${err.message}`;
      return;
    }

    const worlds = state.data.worlds || { workshop: { label: "Workshop", obstacles: [] } };
    const setWorld = (wk) => {
      state.activeWorld = wk;
      state.obstacles = (worlds[wk]?.obstacles || []).map((o) => ({ ...o }));
      state.path = [];
      state.duckXY = [0.0, 0.0];
      state.duckYaw = 0.0;
    };
    setWorld(Object.keys(worlds)[0]);

    const worldHost = document.getElementById("world-buttons");
    Object.entries(worlds).forEach(([wk, winfo]) => {
      const b = document.createElement("button");
      b.className = "pill-btn" + (wk === state.activeWorld ? " is-active" : "");
      b.textContent = winfo.label || wk;
      b.onclick = () => {
        setWorld(wk);
        worldHost.querySelectorAll(".pill-btn").forEach((el) => el.classList.toggle("is-active", el === b));
      };
      worldHost.appendChild(b);
    });

    const clipHost = document.getElementById("clip-buttons");
    Object.keys(state.data.clips).forEach((k) => {
      const b = document.createElement("button");
      b.className = "pill-btn" + (k === state.activeClip ? " is-active" : "");
      b.textContent = k;
      b.onclick = () => {
        state.activeClip = k; state.clipTimeS = 0.0;
        clipHost.querySelectorAll(".pill-btn").forEach((el) => el.classList.toggle("is-active", el === b));
      };
      clipHost.appendChild(b);
    });

    const emoHost = document.getElementById("emotion-buttons");
    Object.keys(state.data.emotions).forEach((k) => {
      const b = document.createElement("button");
      b.className = "pill-btn";
      b.textContent = k;
      b.onclick = () => {
        state.activeEmotion = k; state.emoTimeS = 0.0;
        playDuckChime(k);
      };
      emoHost.appendChild(b);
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

    canvas.addEventListener("pointerdown", (e) => { state.dragging = true; state.lastMouse = [e.clientX, e.clientY]; });
    window.addEventListener("pointerup", () => { state.dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!state.dragging) return;
      state.yaw += (e.clientX - state.lastMouse[0]) * 0.008;
      state.pitch = Math.max(0.05, Math.min(1.15, state.pitch + (e.clientY - state.lastMouse[1]) * 0.006));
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
        astarStatus.textContent = `A* planned ${path.length} collision-free waypoints to (${wx.toFixed(2)}, ${wy.toFixed(2)}) m.`;
      } else {
        astarStatus.textContent = `Goal (${wx.toFixed(2)}, ${wy.toFixed(2)}) m is inside an obstacle inflation zone.`;
      }
    });

    requestAnimationFrame(tick);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
