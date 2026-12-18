"use strict";

const FILMS = {
  v4_vs_v7: {
    title: "Universal DuckMotion v4 vs v7 Real-Physics Comparison",
    metric: "50 Hz MuJoCo · 1.0 deg Total (+/-0.5 deg) Backlash & 0.15 m/s Push",
    src: "media/microduck_v4_vs_v7_web.mp4",
    poster: "media/poster_v4_vs_v7.png",
    desc: "Head-to-head 50 Hz MuJoCo evaluation from identical starting states: stateless v4 (left) stays pinned near the start line while 5-tick history v7 (right, 819 KiB) clears the 18 mm swing gate and strides cleanly across unseen forward walk, athletic run, curved turn, and push-recovery clips.",
  },
  studio: {
    title: "Interactive Research Studio & Sim-to-Real Lab",
    metric: "4 MuJoCo Arenas · 50 Hz Lab & AI Human",
    src: "media/microduck_interactive_studio_web.mp4",
    poster: "media/poster_interactive_studio.png",
    desc: "Four-arena 50 Hz rollout: Bayesian 2D occupancy mapping and A* pathing in Living Room, live Sim2Real perturbation and calibration recovery through a deep bow in Slalom, unscripted block knockdown in Workshop, and embodied AI Human play on the Soccer Pitch.",
  },
  living: {
    title: "Voice, Memory & Policy Switching",
    metric: "50 Hz MuJoCo · Eye Cam & Policy HUD",
    src: "media/microduck_living_cognitive_web.mp4",
    poster: "media/poster_living_cognitive.png",
    desc: "Spoken mission handling with 3-sector 8x8 ToF clearance checks before acrobatics, an automatic bow after completing a somersault, closed-loop ball-kick retry, and live switching between locomotion, somersault, kick, and DuckMotion policies.",
  },
  story_pip: {
    title: "Human Mocap to Duck Physics (PiP)",
    metric: "Zero-Shot · Synchronized Human Reference",
    src: "media/microduck_duckmotion_story_pip_web.mp4",
    poster: "media/poster_duckmotion_pip.png",
    desc: "Reference unseen human motion capture shown in matched-azimuth Picture-in-Picture alongside Microduck executing forward stride, athletic run, curved turn, and expressive bow zero-shot at 50 Hz without per-clip RL training.",
  },
  red_ball: {
    title: "Continuous Skill Chaining & Ball Physics",
    metric: "4-Tier Duck Brain · Unscripted Contact",
    src: "media/microduck_red_ball_physics_web.mp4",
    poster: "media/poster_red_ball_physics.png",
    desc: "End-to-end 4-tier Duck Brain rollout in MuJoCo combining approach locomotion, deep bow, forward somersaults back to standing, and an unscripted ball kick through a 6-block wooden tower.",
  },
  arena: {
    title: "Pollen Microduck Arena Benchmarks",
    metric: "5 / 5 Official Events · 0 Falls",
    src: "media/microduck_pollen_arena_web.mp4",
    poster: "media/poster_pollen_arena.png",
    desc: "Runs across all five official pollen-robotics/microduck-arena events plus pixel-only Vision Soccer: sprint-2m (4.19 s), roller-sprint-2m (3.31 s), sock-heist-6m (6.66 m / 0 red-light penalties), hill-climb-1m5 (4.69 s), tug-of-war (5/5 pit knockouts), and 75% goals from raw 64x64 RGB pixels.",
  },
};

const CODE_SNIPPETS = {
  python: `import numpy as np
from huggingface_hub import hf_hub_download
from microduck_brain.universal_duckmotion_player import (
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

repo = "SilentMrE/microduck-universal-duckmotion"
onnx_path = hf_hub_download(repo, "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx")
bank_path = hf_hub_download(repo, "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz")

player = UniversalDuckMotionPlayer(onnx_path)  # 819 KiB, 330-D -> 15-D, 86.5 kHz C++20 / 66.1 kHz Python
bank = MotionBankIndex(bank_path)

player.start(bank.get_clip(0))  # Raw .npz/.bvh clips are also auto-filtered on load!
done, target_q15, raw_action = player.step(
    gyro=np.zeros(3, dtype=np.float32),
    grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
    qpos=player.default_pose[:15],
    prev_qvel=np.zeros(15, dtype=np.float32),
)`,

  cli: `# Install package with simulation, vision, and test dependencies
pip install -e ".[dev]"

# Run zero-shot Video-to-Duck on the bundled human dance clip
microduck-video2duck --preset dance --output-dir runs/dance_report

# Evaluate any custom retargeted .npz, unseen .bvh, or raw human .mp4 video
microduck-video2duck path/to/motion.bvh --output-dir runs/bvh_eval
microduck-video2duck path/to/dance.mp4 --output-dir runs/video_eval`,

  sandbox: `# Start the 50 Hz Microduck Interactive Studio (4 arenas + Research Lab + AI Human)
microduck-sandbox --port 8767
# or: python scripts/run_live_sandbox.py --port 8767

# Open http://127.0.0.1:8767 to:
# - Click the 2D Bayesian map for A* navigation or drop .bvh/.npz/.mp4 clips
# - Perturb backlash, latency, friction, and IMU bias live in Research Lab
# - Toggle the AI Human Scene Partner (Gemini, Ollama, or offline improv)
# - Export unaliased 50 Hz CSV/JSON telemetry logs

# Run the full local test suite
python -m pytest -p no:xonsh tests/ -q`,

  cm4: `# Factory Pollen RK3566 deployment (Windows PowerShell native OpenSSH):
.\\scripts\\deploy_to_rk3566.ps1 -Target duck@microduck.local
# Linux / macOS RK3566 or Raspberry Pi CM4/CM5:
./scripts/deploy_to_rk3566.sh duck@microduck.local
./scripts/deploy_to_cm4.sh duck@microduck.local

# Calibrate 15-DOF joint zero trims and IMU bias on level ground
microduck-calibrate --live --output config/hardware_calibration.json
microduck-calibrate --verify config/hardware_calibration.json

# Run hardware pre-flight checks and interactive control on the robot
python3 scripts/check_physical_duck.py --target rk3566
python3 scripts/run_physical_microduck.py --target rk3566 --interactive --dashboard`,
};

const state = {
  v3Rows: [],
  v3Summary: null,
  v4Summary: null,
  v5Summary: null,
  v7Summary: null,
  daggerSummary: null,
  mode: "v7_audit",
  source: "all",
  sort: "rmse_asc",
  query: "",
  activeCode: "python",
};

function setupTheater() {
  const video = document.getElementById("theater-video");
  const source = document.getElementById("theater-source");
  const titleEl = document.getElementById("theater-title");
  const metricEl = document.getElementById("theater-metric");
  const descEl = document.getElementById("theater-desc");
  const tabs = document.querySelectorAll(".film-tab");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const key = tab.dataset.film;
      const film = FILMS[key];
      if (!film) return;

      tabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", active ? "true" : "false");
      });

      video.pause();
      video.poster = film.poster;
      source.src = film.src;
      video.load();
      titleEl.textContent = film.title;
      metricEl.textContent = film.metric;
      descEl.textContent = film.desc;
    });
  });
}

function setupCodeTabs() {
  const codeBlock = document.getElementById("code-block");
  const copyBtn = document.getElementById("copy-code-btn");
  const tabs = document.querySelectorAll(".code-tab");

  const renderCode = (key) => {
    state.activeCode = key;
    codeBlock.textContent = CODE_SNIPPETS[key] || "";
    tabs.forEach((t) => {
      const active = t.dataset.code === key;
      t.classList.toggle("is-active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    });
  };

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => renderCode(tab.dataset.code));
  });

  copyBtn.addEventListener("click", async () => {
    const text = CODE_SNIPPETS[state.activeCode] || "";
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "Copied";
      window.setTimeout(() => {
        copyBtn.textContent = "Copy snippet";
      }, 1600);
    } catch {
      copyBtn.textContent = "Select & copy";
    }
  });

  renderCode("python");
}

function renderModelCards() {
  const host = document.getElementById("model-comparison");
  const v3 = state.v3Summary?.bam_eval_held_out_zero_shot;
  const v4Pi = state.v4Summary?.pi_fast_student_256_256_128;
  const v5 = state.v5Summary?.unseen_amplitude_audit;
  const v7 = state.v7Summary;
  const v7L = v7?.locomotion;
  const v7O = v7?.overall;
  const dag = state.daggerSummary;
  const dagCl = dag?.closed_loop_pixel_only_eval;

  const pyUs = v7
    ? (v7.python_ort_mean_us ?? (v7.python_1thread_ms != null ? v7.python_1thread_ms * 1000 : 15.1))
    : 15.1;
  const pyHz = v7 ? (v7.python_ort_hz ?? v7.python_1thread_hz ?? 66076) : 66076;
  const v7Pb = v7?.panel_benchmark;
  const cpuDual = v7 && v7.cpp20_mean_us != null
    ? `${v7.cpp20_mean_us.toFixed(2)} us (${(v7.cpp20_hz / 1000).toFixed(1)} kHz) / ${pyUs.toFixed(1)} us (${(pyHz / 1000).toFixed(1)} kHz)`
    : "11.56 us (86.5 kHz) / 15.1 us (66.1 kHz)";

  const cards = [
    {
      name: "v7_pi_fast (330-D · Recommended)",
      size: v7 ? `${Math.round(v7.onnx_bytes / 1024)} KiB` : "819 KiB",
      desc: "5-tick history-conditioned 320-224-128 student trained with a 345-D Markov critic and full all-body mass/CoM/friction/slope DR. Passes the immutable 72-rollout honest audit gate in 50 Hz BAM M6 MuJoCo (physical hardware transfer pending unit delivery).",
      featured: true,
      metrics: [
        ["78-Clip Held-Out (234)", v7Pb ? `${(v7Pb.full_78_overall_surv * 100).toFixed(0)}% surv · ${(v7Pb.full_78_loco_ndr.mean * 100).toFixed(1)}% NDR` : "100% surv · 90.3% NDR"],
        ["Honest Audit / Swing F1", v7L ? `${v7.honest_gate_passed ? "PASS" : "FAIL"} · ${v7L.mean_swing_phase_f1.toFixed(3)} audit · ${v7Pb.full_78_loco_swH_18mm.mean.toFixed(3)} 78-clip` : "PASS · 0.622 audit · 0.578 78-clip"],
        ["Full DR Flat / Sloped", v7Pb ? `${(v7Pb.stress_full_dr_flat_overall_surv * 100).toFixed(1)}% / ${(v7Pb.stress_full_dr_sloped_overall_surv * 100).toFixed(1)}%` : "98.6% / 91.7%"],
        ["C++20 / Python CPU", cpuDual],
      ],
    },
    {
      name: "DAgger + ACT Soccer v4 (RGB)",
      size: dag?.export ? `${dag.export.onnx_mib.toFixed(2)} MiB` : "3.44 MiB",
      desc: "Closed-loop pixel-only 16:9 Eye Cam -> 64x64 RGB + 36-D proprioception Action-Chunking Transformer with 8-step temporal ensembling on the physical Soccer Pitch arena.",
      featured: false,
      metrics: [
        ["Pixel-Only Survival", dagCl ? `${(dagCl.survival_rate * 100).toFixed(0)}% (${dagCl.episodes} seeds)` : "100% (20 seeds)"],
        ["Contact / Goal Rate", dagCl ? `${(dagCl.ball_contact_rate * 100).toFixed(0)}% / ${(dagCl.goal_rate * 100).toFixed(0)}%` : "100% / 75%"],
        ["Vision Steer / Blind", dag?.causal_vision_ablations ? `${(dag.causal_vision_ablations.lateral_duck_y_separation_m * 100).toFixed(0)} cm sep · ${(dag.causal_vision_ablations.blind_zero_rgb.goal_rate * 100).toFixed(0)}% blind` : "32 cm sep · 0% blind"],
        ["1-Thread CPU", "0.41 ms (2,461 Hz)"],
      ],
    },
    {
      name: "v4_pi_fast (Stateless 124-D)",
      size: v4Pi ? `${Math.round(v4Pi.cpu_latency_1thread.onnx_bytes / 1024)} KiB` : "521 KiB",
      desc: "Earlier stateless 256-256-128 student. Low in-place joint RMSE on expressive clips, but exhibits running-in-place (11.1% net disp, 0.000 swing F1) on locomotion.",
      featured: false,
      metrics: [
        ["72-Rollout Net Disp", "11.1% (RIP detected)"],
        ["Loco Swing F1", "0.000 (0.23x lift)"],
        ["1-Thread CPU", v4Pi ? `${v4Pi.cpu_latency_1thread.p50_ms.toFixed(3)} ms (${Math.round(v4Pi.cpu_latency_1thread.max_hz_single_thread).toLocaleString()} Hz)` : "0.023 ms"],
        ["Clean RMSE", v4Pi ? `${v4Pi.zero_shot_85_clean_backlash.mean_rmse_deg.toFixed(2)} deg` : "5.74 deg"],
      ],
    },
    {
      name: "v5_expressive / v3_5k Legacy",
      size: state.v5Summary ? `${(state.v5Summary.onnx_bytes / (1024 * 1024)).toFixed(2)} MiB` : "5.03 MiB",
      desc: "Legacy stateless 15-DOF expressive (v5, 126-D) and 14-DOF (v3_5k, 120-D) baselines kept for reproducible comparison and 14-DOF hardware compatibility.",
      featured: false,
      metrics: [
        ["v5 72-Rollout Net Disp", "6.9% (RIP detected)"],
        ["v5 Beak Error", v5 ? `${v5.mean_mouth_err_deg.toFixed(2)} deg` : "3.12 deg"],
        ["v3 14-DOF Unseen", v3 ? `${v3.completed}/${v3.evaluated} (${(v3.pass_rate * 100).toFixed(1)}%)` : "84/85 (98.8%)"],
        ["v3 14-DOF RMSE", v3 ? `${v3.mean_rmse_deg.toFixed(2)} deg` : "4.57 deg"],
      ],
    },
  ];

  host.innerHTML = cards
    .map(
      (c) => `
      <article class="model-card ${c.featured ? "is-featured" : ""}">
        <div class="model-card-top">
          <h3>${escapeHtml(c.name)}</h3>
          <span class="model-size">${escapeHtml(c.size)}</span>
        </div>
        <p class="model-desc">${escapeHtml(c.desc)}</p>
        <dl class="model-metrics">
          ${c.metrics.map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`).join("")}
        </dl>
      </article>`
    )
    .join("");
}

function inferSourceFromClipId(clipId) {
  if (clipId.startsWith("bn_")) return "bandai_namco";
  if (clipId.startsWith("g1_")) return "g1_moves";
  return "lafan1";
}

function formatSourceLabel(src) {
  if (src === "bandai_namco") return "Bandai-Namco";
  if (src === "g1_moves") return "G1-Moves";
  if (src === "lafan1") return "Ubisoft LAFAN1";
  return src;
}

function getFilteredRows() {
  let rows = [];
  if (state.mode === "v7_audit") {
    const rawClips = state.v7Summary?.per_clip_summary || [];
    rows = rawClips.map((r) => ({
      clip_id: r.clip_id,
      source_set: inferSourceFromClipId(r.clip_id),
      category: r.motion_class === "locomotion"
        ? `loco · ndr=${r.net_disp_ratio != null ? `${(Number(r.net_disp_ratio) * 100).toFixed(0)}%` : "n/a"} · swF1=${Number(r.swing_phase_f1).toFixed(2)}`
        : `expressive · lift=${Number(r.sim_foot_lift_mm).toFixed(1)}mm`,
      completed: Number(r.survival_rate) >= 1.0,
      completion: Number(r.survival_rate),
      rmse_deg: Number(r.joint_rmse_deg),
      net_disp_ratio: r.net_disp_ratio == null ? null : Number(r.net_disp_ratio),
      swing_phase_f1: Number(r.swing_phase_f1),
      motion_class: r.motion_class,
    }));
  } else if (state.mode === "v3_85") {
    rows = state.v3Rows.map((r) => ({
      clip_id: r.clip_id,
      source_set: r.source_set,
      category: r.category,
      completed: Boolean(r.completed),
      completion: Number(r.completion),
      rmse_deg: Number(r.rmse_deg),
      extra: null,
    }));
  } else {
    const top10 = state.v5Summary?.unseen_amplitude_audit?.top_10_dynamic || [];
    rows = top10.map((r) => ({
      clip_id: r.clip_id,
      source_set: inferSourceFromClipId(r.clip_id),
      category: `${Number(r.sim_foot_mm).toFixed(1)} mm lift (${Number(r.foot_lift_ratio).toFixed(2)}x ref)`,
      completed: Boolean(r.completed),
      completion: 1.0,
      rmse_deg: Number(r.rmse_deg),
      sim_foot_mm: Number(r.sim_foot_mm),
      ref_foot_mm: Number(r.ref_foot_mm),
      mouth_err_deg: Number(r.mouth_err_deg),
    }));
  }

  if (state.source !== "all") {
    rows = rows.filter((r) => r.source_set === state.source);
  }
  const q = state.query.trim().toLowerCase();
  if (q) {
    rows = rows.filter(
      (r) =>
        r.clip_id.toLowerCase().includes(q) ||
        r.category.toLowerCase().includes(q) ||
        r.source_set.toLowerCase().includes(q)
    );
  }

  if (state.sort === "rmse_asc") {
    rows.sort((a, b) => a.rmse_deg - b.rmse_deg);
  } else if (state.sort === "rmse_desc") {
    rows.sort((a, b) => b.rmse_deg - a.rmse_deg);
  } else {
    rows.sort((a, b) => a.clip_id.localeCompare(b.clip_id));
  }
  return rows;
}

function renderChart(rows) {
  const svg = document.getElementById("rmse-chart");
  const tooltip = document.getElementById("chart-tooltip");
  const stage = document.getElementById("rmse-chart-stage");
  const title = document.getElementById("chart-title");

  const isV5 = state.mode === "v5_top10";
  const isV7 = state.mode === "v7_audit";
  title.textContent = isV7
    ? "v7_pi_fast Per-Clip Joint Tracking RMSE (degrees) — 3-Seed Mean Across Locomotion & Expressive"
    : isV5
    ? "Simulated Foot Lift Height (mm) on Top Dynamic Unseen Clips"
    : "Per-Clip Joint Tracking RMSE (degrees) Across Filtered Clips";

  const stageW = Math.max(300, Math.round(stage.clientWidth - 24));
  const width = stageW;
  const height = 200;
  const pad = { top: 14, right: 10, bottom: 10, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("height", String(height));
  svg.innerHTML = "";
  tooltip.hidden = true;

  if (!rows.length) {
    svg.innerHTML = `<text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="#555D6B" font-size="14">No matching clips for current filter.</text>`;
    return;
  }

  const values = rows.map((r) => (isV5 ? r.sim_foot_mm : r.rmse_deg));
  const maxVal = Math.max(isV5 ? 120 : 12, ...values) * 1.08;
  const ns = "http://www.w3.org/2000/svg";

  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const val = (maxVal / ticks) * i;
    const y = pad.top + plotH - (val / maxVal) * plotH;

    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", String(pad.left));
    line.setAttribute("x2", String(width - pad.right));
    line.setAttribute("y1", y.toFixed(1));
    line.setAttribute("y2", y.toFixed(1));
    line.setAttribute("stroke", "#E5DED1");
    line.setAttribute("stroke-dasharray", i === 0 ? "" : "3 3");
    svg.appendChild(line);

    const lbl = document.createElementNS(ns, "text");
    lbl.setAttribute("x", String(pad.left - 8));
    lbl.setAttribute("y", (y + 4).toFixed(1));
    lbl.setAttribute("text-anchor", "end");
    lbl.setAttribute("fill", "#555D6B");
    lbl.setAttribute("font-size", "11");
    lbl.textContent = isV5 ? `${Math.round(val)}mm` : `${val.toFixed(1)}°`;
    svg.appendChild(lbl);
  }

  const gap = rows.length > 45 ? (width < 480 ? 1 : 2) : 6;
  const barW = Math.max(2, (plotW - gap * (rows.length - 1)) / rows.length);

  const showTip = (evt, row) => {
    const rect = stage.getBoundingClientRect();
    const x = Math.min(rect.width - 220, Math.max(12, evt.clientX - rect.left + 10));
    const y = Math.max(8, evt.clientY - rect.top - 70);
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
    tooltip.innerHTML = isV7
      ? `<strong>${escapeHtml(row.clip_id)}</strong><br/>Class: ${escapeHtml(row.motion_class)} · Surv: ${(row.completion * 100).toFixed(0)}%<br/>Net Disp: ${row.net_disp_ratio != null && Number.isFinite(row.net_disp_ratio) ? `${(row.net_disp_ratio * 100).toFixed(1)}%` : "n/a"} · swF1: ${row.swing_phase_f1.toFixed(2)} · RMSE: ${row.rmse_deg.toFixed(2)} deg`
      : isV5
      ? `<strong>${escapeHtml(row.clip_id)}</strong><br/>Lift: ${row.sim_foot_mm.toFixed(1)} mm (ref ${row.ref_foot_mm.toFixed(1)} mm)<br/>RMSE: ${row.rmse_deg.toFixed(2)} deg · Beak: ${row.mouth_err_deg.toFixed(2)} deg`
      : `<strong>${escapeHtml(row.clip_id)}</strong><br/>${escapeHtml(formatSourceLabel(row.source_set))} · ${row.completed ? "Completed" : "Partial"}<br/>RMSE: ${row.rmse_deg.toFixed(2)} deg (${(row.completion * 100).toFixed(1)}%)`;
    tooltip.hidden = false;
  };

  rows.forEach((row, idx) => {
    const v = isV5 ? row.sim_foot_mm : row.rmse_deg;
    const h = Math.max(2, (v / maxVal) * plotH);
    const x = pad.left + idx * (barW + gap);
    const y = pad.top + plotH - h;

    let fill = "#E89B22";
    if (!row.completed) {
      fill = "#C9382C";
    } else if (row.source_set === "bandai_namco") {
      fill = "#1C7C54";
    } else if (row.source_set === "g1_moves") {
      fill = "#2563EB";
    }

    const rectEl = document.createElementNS(ns, "rect");
    rectEl.setAttribute("x", x.toFixed(2));
    rectEl.setAttribute("y", y.toFixed(2));
    rectEl.setAttribute("width", barW.toFixed(2));
    rectEl.setAttribute("height", h.toFixed(2));
    rectEl.setAttribute("rx", barW > 8 ? "3" : "1");
    rectEl.setAttribute("fill", fill);
    rectEl.setAttribute("tabindex", "0");
    rectEl.style.cursor = "pointer";

    rectEl.addEventListener("mousemove", (e) => showTip(e, row));
    rectEl.addEventListener("mouseenter", (e) => showTip(e, row));
    rectEl.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });
    rectEl.addEventListener("focus", () => {
      const box = rectEl.getBoundingClientRect();
      showTip({ clientX: box.left + box.width / 2, clientY: box.top }, row);
    });
    rectEl.addEventListener("blur", () => {
      tooltip.hidden = true;
    });

    svg.appendChild(rectEl);
  });
}

function renderExplorer() {
  const rows = getFilteredRows();
  const tbody = document.getElementById("benchmark-tbody");
  const summary = document.getElementById("explorer-summary");

  const completed = rows.filter((r) => r.completed).length;
  const meanRmse = rows.length
    ? rows.reduce((acc, r) => acc + r.rmse_deg, 0) / rows.length
    : 0;
  const passPct = rows.length ? ((completed / rows.length) * 100).toFixed(1) : "0.0";

  summary.textContent = `Showing ${rows.length} clips · ${completed}/${rows.length} completed (${passPct}%) · Mean RMSE ${meanRmse.toFixed(2)} deg`;

  renderChart(rows);

  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6">No clips match your filter.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><code>${escapeHtml(r.clip_id)}</code></td>
        <td>${escapeHtml(formatSourceLabel(r.source_set))}</td>
        <td>${escapeHtml(r.category)}</td>
        <td><span class="${r.completed ? "status-pass" : "status-fail"}">${r.completed ? "Pass" : "Partial"}</span></td>
        <td class="num">${(r.completion * 100).toFixed(1)}%</td>
        <td class="num">${r.rmse_deg.toFixed(2)} deg</td>
      </tr>`
    )
    .join("");
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function initBenchmarks() {
  try {
    const [rowsRes, v3Res, v4Res, v5Res, v7Res, dagRes] = await Promise.all([
      fetch("data/v3_5k_held_out_rows.json"),
      fetch("data/v3_5k_summary.json"),
      fetch("data/v4_mouth_v1_summary.json"),
      fetch("data/v5_expressive_summary.json"),
      fetch("data/v7_pi_fast_summary.json"),
      fetch("data/dagger_act_soccer_v4_summary.json").catch(() => ({ ok: false })),
    ]);

    if (rowsRes.ok) state.v3Rows = await rowsRes.json();
    if (v3Res.ok) state.v3Summary = await v3Res.json();
    if (v4Res.ok) state.v4Summary = await v4Res.json();
    if (v5Res.ok) state.v5Summary = await v5Res.json();
    if (v7Res.ok) state.v7Summary = await v7Res.json();
    if (dagRes.ok) state.daggerSummary = await dagRes.json();
  } catch (err) {
    console.error("Failed loading benchmark JSON:", err);
  }

  renderModelCards();
  renderExplorer();

  if (typeof ResizeObserver !== "undefined") {
    const chartStage = document.getElementById("rmse-chart-stage");
    let lastW = 0;
    const ro = new ResizeObserver(() => {
      const w = Math.round(chartStage.clientWidth);
      if (w && w !== lastW) {
        lastW = w;
        renderChart(getFilteredRows());
      }
    });
    ro.observe(chartStage);
  }

  document.getElementById("dataset-mode").addEventListener("change", (e) => {
    state.mode = e.target.value;
    renderExplorer();
  });
  document.getElementById("source-filter").addEventListener("change", (e) => {
    state.source = e.target.value;
    renderExplorer();
  });
  document.getElementById("sort-select").addEventListener("change", (e) => {
    state.sort = e.target.value;
    renderExplorer();
  });
  document.getElementById("search-input").addEventListener("input", (e) => {
    state.query = e.target.value;
    renderExplorer();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTheater();
  setupCodeTabs();
  initBenchmarks();
});
