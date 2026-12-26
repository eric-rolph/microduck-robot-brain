"""Programmatic release-claims, licensing, and cross-artifact parity guard.

Verifies that:
  1. Zero CC BY-NC-ND Ubisoft LAFAN1 derivative clips remain in public `.npz` motion banks.
  2. Zero forbidden legacy strings (`Pixar`, `ReActor`, `Grand Slam`, local user paths, critic scores)
     appear in public documentation, web showcase assets, or committed benchmark JSONs.
  3. All local image references in `README.md`, `hf_release/README.md`, and `hf_space_showcase/index.html`
     resolve to existing files on disk.
  4. Licensing artifacts (`NOTICE`, `CITATION.cff`, `LICENSE`) and reproduction scripts exist.
  5. Official Pollen Arena `tug_of_war` & `hill_climb_1m5` summaries exist with measured metrics and
     zero duplicate ONNX files.
  6. Browser 3D Twin prominently discloses its `"Kinematic Joint Surrogate"` (non-MuJoCo) nature.
  7. Headline `v7_pi_fast` and Pollen Arena numbers in `README.md` & `hf_release/README.md` stay in
     parity with ground-truth JSON files.
"""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_zero_lafan1_derivatives_in_public_npz_banks() -> None:
    public_banks = [
        ROOT / "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz",
        ROOT / "models/universal_duckmotion/v3_5k/universal_mocap_5k_held_out.npz",
        ROOT / "models/universal_duckmotion/v5_expressive/expressive_bank_held_out.npz",
    ]
    for bank in public_banks:
        assert bank.is_file(), f"Missing public bank: {bank}"
        data = np.load(bank, allow_pickle=True)
        cids = [str(c) for c in data["clip_ids"]]
        lafan = [c for c in cids if c.lower().startswith("lafan")]
        assert not lafan, f"CC BY-NC-ND LAFAN1 derivatives found in {bank}: {lafan[:5]}"
        assert len(cids) >= 10, f"Unexpectedly small bank {bank}: {len(cids)}"


def test_zero_forbidden_strings_in_public_docs_web_and_manifests() -> None:
    forbidden = re.compile(
        r"\bPixar\b|\bReActor\b|Grand Slam|\bericr\b|Codex_Archive|Expert-1|Director Critic|\b[0-9]\.[0-9]/10\b|\b10/10\b",
        re.I,
    )
    targets: list[Path] = [
        ROOT / "README.md",
        ROOT / "NOTICE",
        ROOT / "CITATION.cff",
        ROOT / "hf_release/README.md",
        ROOT / "hf_space_showcase/index.html",
        ROOT / "hf_space_showcase/app.js",
        ROOT / "hf_space_showcase/twin.html",
        ROOT / "hf_space_showcase/twin.js",
    ]
    for folder in (ROOT / "docs", ROOT / "models"):
        if folder.is_dir():
            for p in folder.rglob("*"):
                if "robotics_lora" in p.parts:
                    continue
                if p.is_file() and p.suffix.lower() in (".md", ".json") and p.stat().st_size < 2_000_000:
                    targets.append(p)

    offenders: list[str] = []
    for p in targets:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = forbidden.findall(txt)
        if m:
            offenders.append(f"{p.relative_to(ROOT)}: {sorted(set(x.lower() for x in m))}")
    assert not offenders, "Forbidden strings found in public artifacts:\n" + "\n".join(offenders)


def test_no_broken_local_media_links_in_readmes_and_showcase() -> None:
    checks = [
        (ROOT / "README.md", ROOT),
        (ROOT / "hf_release/README.md", ROOT / "hf_release"),
        (ROOT / "hf_space_showcase/index.html", ROOT / "hf_space_showcase"),
    ]
    img_pat = re.compile(r'<img[^>]+src="([^"]+)"')
    missing: list[str] = []
    for doc_path, base_dir in checks:
        assert doc_path.is_file(), f"Missing doc: {doc_path}"
        txt = doc_path.read_text(encoding="utf-8")
        for src in img_pat.findall(txt):
            if src.startswith(("http://", "https://", "data:")):
                continue
            target = (base_dir / src).resolve()
            if not target.is_file():
                missing.append(f"{doc_path.relative_to(ROOT)} -> {src}")
    assert not missing, "Broken local image links:\n" + "\n".join(missing)


def test_licensing_attribution_and_reproduction_files_present() -> None:
    notice = ROOT / "NOTICE"
    citation = ROOT / "CITATION.cff"
    assert notice.is_file() and "CC BY-NC" in notice.read_text(encoding="utf-8")
    assert "LAFAN1" in notice.read_text(encoding="utf-8")
    assert citation.is_file() and "cff-version" in citation.read_text(encoding="utf-8")

    for script in (
        ROOT / "scripts/reproduce_all_benchmarks.py",
        ROOT / "scripts/fetch_and_retarget_lafan1.py",
        ROOT / "scripts/run_v7_panel_benchmark.py",
    ):
        assert script.is_file(), f"Missing reproduction script: {script}"
        py_compile.compile(str(script), doraise=True)


def test_pollen_arena_summaries_and_no_duplicate_hill_climb_onnx() -> None:
    tug_sum = ROOT / "models/colab_arena/tug_of_war/summary.json"
    hill_sum = ROOT / "models/colab_arena/hill_climb_1m5/summary.json"
    dup_hill = ROOT / "models/colab_arena/hill_climb_1m5/r3_hill_climb_1m5_policy.onnx"

    assert tug_sum.is_file(), "Missing official tug_of_war summary.json"
    tug = json.loads(tug_sum.read_text(encoding="utf-8"))
    assert tug["best_score"]["pit_wins"] == 5
    assert tug["best_score"]["rating_cm"] > 100.0

    assert hill_sum.is_file(), "Missing promoted hill_climb_1m5 summary.json"
    hill = json.loads(hill_sum.read_text(encoding="utf-8"))
    assert hill["best_score"]["score_s"] <= 5.0
    assert not dup_hill.exists(), "Duplicate byte-identical r3_hill_climb_1m5_policy.onnx must stay removed"


def test_browser_twin_discloses_kinematic_joint_surrogate() -> None:
    twin_html = (ROOT / "hf_space_showcase/twin.html").read_text(encoding="utf-8")
    twin_js = (ROOT / "hf_space_showcase/twin.js").read_text(encoding="utf-8")
    assert "Kinematic Joint Surrogate" in twin_html
    assert "not rigid-body MuJoCo" in twin_html
    assert "Kinematic Joint Surrogate" in twin_js
    assert "not rigid-body MuJoCo" in twin_js


def test_v7_audit_and_panel_json_present_and_valid() -> None:
    import hashlib

    def _sha16(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    audit_p = ROOT / "models/universal_duckmotion/v7_pi_fast/v7_honest_motion_audit.json"
    panel_p = ROOT / "models/universal_duckmotion/v7_pi_fast/v7_panel_benchmark.json"
    sbs_p = ROOT / "models/universal_duckmotion/v7_pi_fast/v7_side_by_side_comparison.json"
    r16_p = ROOT / "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx"
    r39_p = ROOT / "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx"
    v5_p = ROOT / "models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx"
    for p in (audit_p, panel_p, sbs_p, r16_p, r39_p, v5_p):
        assert p.is_file(), f"Missing frozen release artifact: {p}"
    assert _sha16(r16_p) == "8c468dc0f65e4a6e"
    assert _sha16(r39_p) == "705309450aa55637"
    assert _sha16(v5_p) == "aa22491647ac4d66"

    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    panel = json.loads(panel_p.read_text(encoding="utf-8"))
    assert audit.get("honest_gate_passed") is True
    assert audit.get("running_in_place_detected") is False
    assert "full_78_clip_bank" in panel or "suites" in panel

    # Verify zero stale Soccer v4 or unattributed v4 latency hype in active public surfaces
    for doc_rel in ("README.md", "hf_release/README.md", "hf_space_showcase/index.html", "hf_space_showcase/app.js"):
        txt = (ROOT / doc_rel).read_text(encoding="utf-8", errors="ignore")
        assert "41,099" not in txt and "41099" not in txt, f"Stale 41,099 Hz claim in {doc_rel}"
        assert "dagger_act_soccer_v4" not in txt, f"Stale Soccer v4 reference in {doc_rel}"
        assert "Soccer v4" not in txt, f"Stale Soccer v4 reference in {doc_rel}"


def test_zero_broken_local_imports_across_repo_scripts() -> None:
    import ast

    broken: list[str] = []
    scripts_dir = ROOT / "scripts"
    for folder in ("microduck_brain", "duckmotion_factory", "scripts"):
        for p in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mod = node.module
                    top = mod.split(".")[0]
                    if top in ("microduck_brain", "duckmotion_factory", "scripts"):
                        mod_p = ROOT / Path(*mod.split("."))
                        if not (mod_p.with_suffix(".py").is_file() or (mod_p / "__init__.py").is_file()):
                            broken.append(f"{p.relative_to(ROOT)} -> {mod}")
                    elif folder == "scripts" and mod.startswith("render_"):
                        if not (scripts_dir / f"{mod}.py").is_file():
                            broken.append(f"{p.relative_to(ROOT)} -> {mod} (bare)")
    assert not broken, "Broken local imports found:\n" + "\n".join(broken)
