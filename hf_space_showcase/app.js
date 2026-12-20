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
    desc: "Four-tier Duck Brain rollout in MuJoCo combining approach locomotion, deep bow, forward somersaults back to standing, and an unscripted ball kick through a 6-block wooden tower.",
  },
  arena: {
    title: "Pollen Microduck Arena Benchmarks",
    metric: "5 / 5 Official Events · 0 Falls",
    src: "media/microduck_pollen_arena_web.mp4",
    poster: "media/poster_pollen_arena.png",
    desc: "Runs across all five official pollen-robotics/microduck-arena events plus Hierarchical Visual-DR Soccer v5: sprint-2m (4.19 s vs 4.89 s ref), roller-sprint-2m (3.04 s vs 3.13 s ref), sock-heist-6m (10.11 s vs 16.98 s ref, -40.5%), hill-climb-1m5 (4.69 s vs 5.87 s ref), tug-of-war (+143.85 cm, 5/5 pit knockouts), and closed-loop 4-D RGB Soccer v5.",
  },
};

const CODE_SNIPPETS = {
  python: `import numpy as np
from huggingface_hub import hf_hub_download
from microduck_brain.universal_duckmotion_player import (
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

repo = "eric-rolph/microduck-universal-duckmotion"
# Primary (motion_audit PASS, 8c468dc0f65e4a6e) or hardware-slew companion (v7_r39_slew_safe.onnx)
onnx_path = hf_hub_download(repo, "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx")
bank_path = hf_hub_download(repo, "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz")

player = UniversalDuckMotionPlayer(onnx_path)  # 819 KiB, 330-D -> 15-D (desktop Zen 5: 11.6 us C++20)
bank = MotionBankIndex(bank_path)

player.start(bank.get_clip(0))  # Raw .npz/.bvh clips are auto-filtered on load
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

  sandbox: `# Start the 50 Hz Microduck Interactive Studio (6 arenas + Research Lab + AI Human)
microduck-sandbox --port 8767
# or: python scripts/run_live_sandbox.py --port 8767

# Open http://127.0.0.1:8767 to:
# - Click the 2D Bayesian map for A* navigation or drop .bvh/.npz/.mp4 clips
# - Perturb backlash, latency, friction, and IMU bias live in Research Lab
# - Toggle the AI Human Scene Partner (Gemini, Ollama, or offline improv)
# - Export unaliased 50 Hz CSV/JSON telemetry logs

# Run the full local test suite
python -m pytest -p no:xonsh tests/ -q`,

  cm4: `# 1. Deploy SHA256-verified runtime & C++20 robotd to RK3566 (or CM4/CM5)
./scripts/deploy_to_rk3566.sh duck@microduck.local

# 2. Day-1 bench-hung System ID (XL330 step, backlash, bus jitter, 2S LiPo sag, IMU bias)
python3 scripts/day1_hardware_sysid.py --live --endpoint /run/robotd.sock \\
  --joint head_pitch --write-calibration config/hardware_calibration.json

# 3. Staged 5-gate physical bring-up (Stage 0 bench hang -> Stage 4 tethered mat walk)
python3 scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 0
python3 scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 1
python3 scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 2 --vx 0.08

# 4. Day-1 real-camera capture, auto-label QC sheet, YOLO11n fine-tune & RKNN re-export
python3 scripts/day1_real_camera_finetune.py --camera-index 0 --target-frames 300 --stop-after-review`,
};

const state = {
  v3Rows: [],
  v3Summary: null,
  v5Summary: null,
  v7Summary: null,
  v7Panel: null,
  v7Compare: null,
  soccerOod: null,
  tugSummary: null,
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

function _pct(x, digits = 1) {
  return x == null || !Number.isFinite(Number(x)) ? "n/a" : `${(Number(x) * 100).toFixed(digits)}%`;
}

function _num(x, digits = 2, suffix = "") {
  return x == null || !Number.isFinite(Number(x)) ? "n/a" : `${Number(x).toFixed(digits)}${suffix}`;
}

function renderHeroFacts() {
  const cmp = state.v7Compare?.candidates || {};
  const r16 = cmp.v7_r16_unified;
  const r39 = cmp.v7_r39_direct_anneal;
  const pb = state.v7Panel;
  const full = pb?.full_78_clip_bank || null;

  const elPol = document.getElementById("hero-fact-policy");
  const elHoLbl = document.getElementById("hero-fact-heldout-label");
  const elHo = document.getElementById("hero-fact-heldout");
  const elAud = document.getElementById("hero-fact-audit");

  if (elPol) {
    const kib = r16?.size_kib ? `${Math.round(r16.size_kib)} KiB` : "819 KiB";
    const cMs = pb?.cpu_latency_student?.p50_ms;
    const hz = cMs ? `${Math.round(1000 / cMs / 1000)} kHz Zen 5 CPU` : "11.6 us Zen 5 C++20";
    elPol.textContent = `${kib} (${r16?.sha256_16 || "8c468dc0f65e4a6e"}) · ${hz}`;
  }
  if (elHo && full) {
    const nClips = full.overall?.unique_clips ?? 51;
    const nRuns = full.overall?.rollouts ?? 153;
    const surv = full.overall?.survival_rate;
    const sndr = full.locomotion?.signed_net_disp_ratio_clustered?.mean;
    if (elHoLbl) elHoLbl.textContent = `${nClips}-Clip Held-Out (${nRuns} runs, Sim)`;
    elHo.textContent = `${_pct(surv, 1)} Surv · ${_num(sndr, 3)} Signed NDR`;
  }
  if (elAud && r16) {
    const a16 = r16.immutable_motion_audit;
    const s39 = r39?.stress_suite_slew024?.stress_1a_2deg_40ms?.overall?.survival_rate;
    elAud.textContent = `r16 Audit ${a16?.honest_gate_passed ? "PASS" : "FAIL"} (${_num(a16?.locomotion?.mean_swing_phase_f1, 3)} F1) · r39 Slew Stress ${_pct(s39, 1)}`;
  }
}

function renderStressMatrix() {
  const tbody = document.getElementById("stress-matrix-tbody");
  const sub = document.getElementById("stress-matrix-subtitle");
  if (!tbody) return;
  const cmp = state.v7Compare?.candidates || {};
  const pb = state.v7Panel;

  if (sub && pb?.cpu_latency_student) {
    const c = pb.cpu_latency_student;
    sub.textContent = `Desktop 1-thread CPU: p50=${_num(c.p50_ms, 4, " ms")} (${Math.round(c.mean_hz || 0).toLocaleString()} Hz, ${c.os || "x86_64"} ORT ${c.ort_version || ""}; RK3566 unmeasured)`;
  }

  const rowsHtml = [];
  const pushRow = (label, suiteObj) => {
    if (!suiteObj || !suiteObj.overall || !suiteObj.locomotion || !suiteObj.expressive) return;
    const ov = suiteObj.overall;
    const lo = suiteObj.locomotion;
    const ex = suiteObj.expressive;
    const ndr = _num(lo.net_disp_ratio_clustered?.mean, 3);
    const sndr = _num(lo.signed_net_disp_ratio_clustered?.mean, 3);
    const swH = _num(lo.swing_f1_height_nonempty_clustered?.mean, 3);
    const swG = _num(lo.swing_f1_grf_nonempty_clustered?.mean, 3);
    const rmseL = _num(lo.mean_all_rmse_deg, 2, "°");
    const rmseE = _num(ex.mean_all_rmse_deg, 2, "°");
    const slew95 = _num(ov.p95_max_abs_action_delta, 3);
    const cot = _num(lo.mean_mech_cot, 2);
    rowsHtml.push(`
      <tr>
        <td><code>${escapeHtml(label)}</code></td>
        <td class="num">${escapeHtml(ov.rollouts ?? "—")}</td>
        <td class="num">${escapeHtml(_pct(ov.survival_rate, 1))} / ${escapeHtml(_pct(lo.survival_rate, 1))}</td>
        <td class="num">${escapeHtml(ndr)} / ${escapeHtml(sndr)}</td>
        <td class="num">${escapeHtml(swH)} / ${escapeHtml(swG)}</td>
        <td class="num">${escapeHtml(rmseL)} / ${escapeHtml(rmseE)}</td>
        <td class="num">${escapeHtml(slew95)} / ${escapeHtml(cot)}</td>
      </tr>`);
  };

  if (pb?.full_78_clip_bank) {
    const nC = pb.full_78_clip_bank.overall?.unique_clips ?? 51;
    pushRow(`v7_r16 · Full ${nC}-Clip Held-Out (unclamped)`, pb.full_78_clip_bank);
  }
  const stressSpecs = [
    ["v7_r16_unified", "v7_r16 (audit PASS)"],
    ["v7_r39_direct_anneal", "v7_r39 (slew-safe, RIP=True)"],
  ];
  const modeSpecs = [
    ["nominal_unclamped", "nominal (unclamped)"],
    ["nominal_slew_024", "nominal (slew 0.24)"],
    ["slope_pm5deg", "slope ±5° (slew 0.24)"],
    ["slope_8p_6r", "slope ±8°/±6° (slew 0.24)"],
    ["stress_1a_2deg_40ms", "1A+2°+40ms (slew 0.24)"],
    ["stress_lag_60ms", "60ms lag (slew 0.24)"],
  ];
  for (const [ckey, clbl] of stressSpecs) {
    const sm = cmp[ckey]?.stress_suite_slew024;
    if (!sm) continue;
    for (const [mkey, mlbl] of modeSpecs) {
      if (sm[mkey]) pushRow(`${clbl} · ${mlbl}`, sm[mkey]);
    }
  }

  if (!rowsHtml.length) {
    tbody.innerHTML = `<tr><td colspan="7">Stress-matrix JSON not yet generated; run <code>python scripts/compare_v7_candidates.py</code>.</td></tr>`;
    return;
  }
  tbody.innerHTML = rowsHtml.join("");
}

function renderModelCards() {
  const host = document.getElementById("model-comparison");
  const cmp = state.v7Compare?.candidates || {};
  const r16 = cmp.v7_r16_unified;
  const r39 = cmp.v7_r39_direct_anneal;
  const a16 = r16?.immutable_motion_audit;
  const a39 = r39?.immutable_motion_audit;
  const s16 = r16?.stress_suite_slew024;
  const s39 = r39?.stress_suite_slew024;
  const ood = state.soccerOod;
  const nomSoc = ood?.nominal;
  const abSoc = ood?.causal_ablations;

  const cards = [
    {
      name: "v7_r16_unified (Primary · Audit PASS)",
      size: r16 ? `${Math.round(r16.size_kib)} KiB` : "819 KiB",
      desc: "5-tick history (330-D -> 15-D) primary checkpoint (SHA 8c468dc0f65e4a6e). Passes immutable motion_audit.py locomotion displacement/swing gates; collapses under 0.24 rad/tick slew clamp due to high action chatter (p95=1.85 rad/tick).",
      featured: true,
      metrics: [
        ["Immutable Audit", a16 ? `PASS · RIP=${a16.running_in_place_detected} · ${_num(a16.locomotion.mean_swing_phase_f1, 3)} swF1` : "PASS"],
        ["Loco / Expr RMSE", a16 ? `${_num(a16.locomotion.mean_joint_rmse_deg, 2, "°")} / ${_num(a16.expressive.mean_joint_rmse_deg, 2, "°")}` : "21.41° / 8.21°"],
        ["NDR / Signed NDR", s16 ? `${_num(a16?.locomotion?.mean_net_disp_ratio, 3)} / ${_num(s16.nominal_unclamped.locomotion.signed_net_disp_ratio_clustered?.mean, 3)}` : "1.098 / 0.815"],
        ["Slew 0.24 / ±5° Slope", s16 ? `${_pct(s16.nominal_slew_024.locomotion.survival_rate, 1)} / ${_pct(s16.slope_pm5deg.locomotion.survival_rate, 1)} loco` : "37.8% / 11.1% loco"],
      ],
    },
    {
      name: "v7_r39_slew_safe (Hardware-Slew Companion)",
      size: r39 ? `${Math.round(r39.size_kib)} KiB` : "821 KiB",
      desc: "Experimental hardware-slew companion (SHA 705309450aa55637). Zero collapse at 0.24 rad/tick slew and 0.00% torque violations across slopes/lag, but fails immutable motion_audit.py (RIP=True, low foot lift).",
      featured: false,
      metrics: [
        ["Immutable Audit", a39 ? `FAIL (RIP=${a39.running_in_place_detected}) · ${_num(a39.locomotion.mean_swing_phase_f1, 3)} swF1` : "FAIL (RIP=True)"],
        ["Loco / Expr RMSE", a39 ? `${_num(a39.locomotion.mean_joint_rmse_deg, 2, "°")} / ${_num(a39.expressive.mean_joint_rmse_deg, 2, "°")}` : "17.07° / 9.90°"],
        ["Slew 0.24 / ±5° Slope", s39 ? `${_pct(s39.nominal_slew_024.overall.survival_rate, 1)} / ${_pct(s39.slope_pm5deg.overall.survival_rate, 1)} all` : "98.6% / 84.7%"],
        ["1A+2°+40ms / 60ms Lag", s39 ? `${_pct(s39.stress_1a_2deg_40ms.overall.survival_rate, 1)} / ${_pct(s39.stress_lag_60ms.overall.survival_rate, 1)}` : "90.3% / 83.3%"],
      ],
    },
    {
      name: "HierarchicalActSoccerV5 (4-D Visual Cmd)",
      size: ood?.onnx_mib != null ? `${ood.onnx_mib.toFixed(2)} MiB` : "1.64 MiB",
      desc: "4-D high-level visual command policy ([vx, vy, vyaw, kick_prob], SHA aa22491647ac4d66) over frozen velocity_mouth_v1 + ball_kick_left_mouth_v1 (not end-to-end 15-DOF balance). Conservative local MuJoCo 3.13 numbers shown.",
      featured: false,
      metrics: [
        ["Nominal / 9-Mode OOD", nomSoc ? `${_pct(nomSoc.goal_line_rate, 1)} / ${_pct(ood.ood_mean_goal_line_rate, 1)} goal` : "83.3% / 70.0%"],
        ["Dark / Bright OOD", ood?.ood_suite ? `${_pct(ood.ood_suite["lighting_dark_0.45x"]?.goal_line_rate, 0)} / ${_pct(ood.ood_suite["lighting_bright_1.55x"]?.goal_line_rate, 0)}` : "40% / 40%"],
        ["Blind / Lateral Sep", abSoc ? `${_pct(abSoc.blind_zero?.goal_line_rate, 0)} blind · ${_num((abSoc.lateral_duck_y_separation_m || 0) * 100, 1, " cm")}` : "0% blind · 40.7 cm"],
        ["Zen 5 1-Thread CPU", ood?.cpu_latency_1thread ? `${ood.cpu_latency_1thread.p50_ms.toFixed(3)} ms (ORT ${ood.cpu_latency_1thread.ort_version})` : "0.294 ms"],
      ],
    },
    {
      name: "RK3566 YOLO11n + INT8 .rknn (Synthetic)",
      size: "2.70 / 3.72 MiB",
      desc: "6-class head-camera detector (SHA 7ba4fea51d218349 ONNX / 1ec5e5c129707eaf RKNN). Trained & calibrated 100% on synthetic MuJoCo renders; Day-1 real-camera fine-tuning required on hardware arrival.",
      featured: false,
      metrics: [
        ["6-Class ONNX INT8", "0.935 mAP50 · 0.771 mAP50-95 (400 frames)"],
        ["RKNN Sim Scope", "3/6 classes on 64-frame slice (fixed for Day-1)"],
        ["Desktop Zen 5 CPU", "5.45 ms INT8 (RK3566 NPU unmeasured)"],
        ["Pollen Tug-of-War", state.tugSummary?.best_score ? `+${state.tugSummary.best_score.rating_cm} cm (${state.tugSummary.best_score.pit_wins}/5 pit)` : "+143.9 cm (5/5)"],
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
    const [rowsRes, v3Res, v5Res, v7Res, v7PbRes, v7CmpRes, oodRes, tugRes] = await Promise.all([
      fetch("data/v3_5k_held_out_rows.json"),
      fetch("data/v3_5k_summary.json"),
      fetch("data/v5_expressive_summary.json"),
      fetch("data/v7_pi_fast_summary.json"),
      fetch("data/v7_panel_benchmark.json").catch(() => ({ ok: false })),
      fetch("data/v7_side_by_side_comparison.json").catch(() => ({ ok: false })),
      fetch("data/visuomotor_ood_eval_v5.json").catch(() => ({ ok: false })),
      fetch("data/tug_of_war_summary.json").catch(() => ({ ok: false })),
    ]);

    if (rowsRes.ok) state.v3Rows = await rowsRes.json();
    if (v3Res.ok) state.v3Summary = await v3Res.json();
    if (v5Res.ok) state.v5Summary = await v5Res.json();
    if (v7Res.ok) state.v7Summary = await v7Res.json();
    if (v7PbRes.ok) state.v7Panel = await v7PbRes.json();
    if (v7CmpRes.ok) state.v7Compare = await v7CmpRes.json();
    if (oodRes.ok) state.soccerOod = await oodRes.json();
    if (tugRes.ok) state.tugSummary = await tugRes.json();
  } catch (err) {
    console.error("Failed loading benchmark JSON:", err);
  }

  renderHeroFacts();
  renderModelCards();
  renderStressMatrix();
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
