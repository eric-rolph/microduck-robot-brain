"""Remote Colab CLI runner for Project 3: 70B Teacher -> Tiny CM4 Intent + Head-Camera Vision.

Intended to be executed via:
    colab exec -s distiller -f scripts/colab_cli_run_distiller.py

Expects /content/microduck_vision_assets.zip to be uploaded first via `colab upload`
(for Track B RGB head-camera synthetic dataset generation).
Writes final deliverables archive to /content/distiller_results.zip for `colab download`.
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

RUN_TRACK_A = os.environ.get("RUN_TRACK_A", "1") == "1"
RUN_TRACK_B = os.environ.get("RUN_TRACK_B", "1") == "1"
SKIP_VLLM = os.environ.get("SKIP_VLLM", "0") == "1"
TEACHER_MODEL = os.environ.get("TEACHER_MODEL", "Qwen/Qwen2.5-72B-Instruct-AWQ")
HF_TEACHER_MODEL = os.environ.get("HF_TEACHER_MODEL", "Qwen/Qwen2.5-14B-Instruct")
STUDENT_MODEL = os.environ.get("STUDENT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
EXAMPLES_PER_BUCKET = int(os.environ.get("EXAMPLES_PER_BUCKET", "150"))
SFT_EPOCHS = int(os.environ.get("SFT_EPOCHS", "3"))
EXPORT_GGUF = os.environ.get("EXPORT_GGUF", "1") == "1"
VISION_FRAMES = int(os.environ.get("VISION_FRAMES", "1500"))
VISION_EPOCHS = int(os.environ.get("VISION_EPOCHS", "40"))
VISION_IMGSZ = int(os.environ.get("VISION_IMGSZ", "480"))

ActionType = Literal["FETCH", "FOLLOW", "GO_TO", "STOP", "PATROL", "SIT", "QUACK", "SKILL"]
UrgencyType = Literal["LOW", "MEDIUM", "HIGH"]
VALID_ACTIONS: set[str] = {"FETCH", "FOLLOW", "GO_TO", "STOP", "PATROL", "SIT", "QUACK", "SKILL"}
VALID_URGENCIES: set[str] = {"LOW", "MEDIUM", "HIGH"}
CANONICAL_SKILLS: set[str] = {
    "bow", "kick", "wave", "byebye", "call", "karate_kicks", "jazzwalk", "ground_pick"
}
SKILL_ALIASES: dict[str, str] = {
    "bow": "bow",
    "take a bow": "bow",
    "kick": "kick",
    "wave": "wave",
    "byebye": "byebye",
    "bye-bye": "byebye",
    "bye bye": "byebye",
    "call": "call",
    "karate": "karate_kicks",
    "karate kicks": "karate_kicks",
    "jazzwalk": "jazzwalk",
    "jazz walk": "jazzwalk",
    "ground pick": "ground_pick",
    "pickup": "ground_pick",
}


@dataclass(frozen=True)
class ParsedIntent:
    action: ActionType
    target: Optional[str] = None
    urgency: UrgencyType = "MEDIUM"

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "target": self.target, "urgency": self.urgency}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedIntent":
        action = str(data.get("action", "")).upper().strip()
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action '{action}'")
        urgency = str(data.get("urgency", "MEDIUM")).upper().strip()
        if urgency not in VALID_URGENCIES:
            raise ValueError(f"Invalid urgency '{urgency}'")
        target = data.get("target")
        if target is not None:
            target = str(target).strip().lower()
            if not target or target in {"null", "none"}:
                target = None
        if action == "SKILL":
            if target in SKILL_ALIASES:
                target = SKILL_ALIASES[target]
            if target not in CANONICAL_SKILLS:
                raise ValueError(f"Invalid SKILL target '{target}'")
        if action in {"STOP", "SIT", "PATROL"}:
            target = None
        if action == "QUACK" and target is None:
            target = "quack"
        return cls(action=action, target=target, urgency=urgency)  # type: ignore[arg-type]


def build_intent_prompt(raw_audio_text: str) -> str:
    return (
        "Extract structured intent from command: '" + raw_audio_text + "'\n"
        "Output JSON only adhering to schema: "
        '{"action": "FETCH"|"FOLLOW"|"GO_TO"|"STOP"|"PATROL"|"SIT"|"QUACK"|"SKILL", '
        '"target": string|null, "urgency": "LOW"|"MEDIUM"|"HIGH"}\nJSON:'
    )


def extract_json_object(raw_output: str) -> dict[str, Any]:
    raw = raw_output.strip()
    start = raw.find("{")
    end = raw.find("}", start)
    if start < 0 or end <= start:
        end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found")
    parsed = json.loads(raw[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Decoded JSON must be object")
    return parsed


def parse_intent_fallback(text: str) -> ParsedIntent:
    lower = text.lower().strip()
    if re.search(r"\b(stop|halt|freeze)\b", lower):
        return ParsedIntent(action="STOP", urgency="HIGH")
    if re.search(r"\b(quack|chirp|speak)\b", lower):
        return ParsedIntent(action="QUACK", target="quack", urgency="LOW")
    for phrase, canonical in sorted(SKILL_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", lower):
            return ParsedIntent(action="SKILL", target=canonical, urgency="MEDIUM")
    if "fetch" in lower or "bring" in lower or "get" in lower:
        match = re.search(r"\b(ball|marker|stick|toy|bone|object)\b", lower)
        target = match.group(1) if match else "ball"
        urgency = "HIGH" if "quick" in lower or "fast" in lower else "MEDIUM"
        return ParsedIntent(action="FETCH", target=target, urgency=urgency)
    if "follow" in lower or "come" in lower:
        urgency = "HIGH" if "hurry" in lower else "MEDIUM"
        return ParsedIntent(action="FOLLOW", target="person", urgency=urgency)
    if "sit" in lower or "rest" in lower:
        return ParsedIntent(action="SIT", urgency="LOW")
    if "patrol" in lower or "guard" in lower:
        return ParsedIntent(action="PATROL", urgency="LOW")
    if "go to" in lower or "navigate" in lower:
        match = re.search(r"go to (?:the )?([a-zA-Z0-9_-]+)", lower)
        target = match.group(1) if match else "dock"
        return ParsedIntent(action="GO_TO", target=target, urgency="MEDIUM")
    return ParsedIntent(action="STOP", urgency="MEDIUM")


ADVERSARIAL_EVAL = [
    ("actually forget the ball, stop right now!", {"action": "STOP", "target": None, "urgency": "HIGH"}),
    ("woah watch the edge don't move!", {"action": "STOP", "target": None, "urgency": "HIGH"}),
    ("uh hey micro duct can you grab that dry erase pen real fast", {"action": "FETCH", "target": "marker", "urgency": "HIGH"}),
    ("bring me the little red toy when you get a chance", {"action": "FETCH", "target": "toy", "urgency": "LOW"}),
    ("do a little jazz wok across the desk", {"action": "SKILL", "target": "jazzwalk", "urgency": "MEDIUM"}),
    ("show them your karate kick moves!", {"action": "SKILL", "target": "karate_kicks", "urgency": "MEDIUM"}),
    ("say bye bye to grandma ducky", {"action": "SKILL", "target": "byebye", "urgency": "LOW"}),
    ("take a polite bow for the audience", {"action": "SKILL", "target": "bow", "urgency": "MEDIUM"}),
    ("give that ball a good kick", {"action": "SKILL", "target": "kick", "urgency": "MEDIUM"}),
    ("wave hello over here", {"action": "SKILL", "target": "wave", "urgency": "LOW"}),
    ("pick that up off the floor", {"action": "SKILL", "target": "ground_pick", "urgency": "MEDIUM"}),
    ("you look tired buddy take a break", {"action": "SIT", "target": None, "urgency": "LOW"}),
    ("keep an eye on the hallway for a bit", {"action": "PATROL", "target": None, "urgency": "LOW"}),
    ("head over to the charging pad", {"action": "GO_TO", "target": "dock", "urgency": "MEDIUM"}),
    ("walk over to the clear acrylic tray", {"action": "GO_TO", "target": "container", "urgency": "MEDIUM"}),
    ("stay right behind me hurry up", {"action": "FOLLOW", "target": "person", "urgency": "HIGH"}),
    ("give me a happy chirp!", {"action": "QUACK", "target": "quack", "urgency": "LOW"}),
    ("so anyway I told Sarah we should order pizza tonight", {"action": "STOP", "target": None, "urgency": "MEDIUM"}),
    ("the weather in Colorado is super sunny today", {"action": "STOP", "target": None, "urgency": "MEDIUM"}),
    ("um wait no don't fetch that, hold on", {"action": "STOP", "target": None, "urgency": "HIGH"}),
]

SCENARIO_BUCKETS = [
    ("emergency_stop", "Emergency stops, freeze/halt commands, urgent safety interrupts, and multi-clause aborts ('forget the marker, stop!'). Always action='STOP', target=null, urgency='HIGH'."),
    ("skills_bow_wave_call", "Commands asking Microduck to perform expressive skills: 'bow', 'wave', 'byebye', or 'call'. Action='SKILL', target in {'bow','wave','byebye','call'}, urgency LOW/MEDIUM/HIGH."),
    ("skills_dynamic", "Commands asking Microduck to perform dynamic skills: 'kick', 'karate_kicks', 'jazzwalk', or 'ground_pick'. Include casual/ASR-typo phrasings ('jazz wok', 'pick it up off the ground'). Action='SKILL'."),
    ("fetch_objects", "Commands asking to retrieve/bring/grab objects: marker, ball, stick, toy, bone, pen, keys, object. Include casual slow ('LOW'), normal ('MEDIUM'), and urgent ('HIGH') phrasings. Action='FETCH'."),
    ("follow_person", "Commands asking Microduck to follow the speaker/owner/person, walk alongside, come with me. Action='FOLLOW', target='person', urgency LOW/MEDIUM/HIGH."),
    ("go_to_location", "Navigation commands to specific places: dock, charger, tray, container, desk, kitchen, mat, corner, table. Action='GO_TO', target=<single lowercase noun>."),
    ("sit_and_rest", "Commands to sit down, rest, chill, take a break, power down posture. Action='SIT', target=null, urgency='LOW' or 'MEDIUM'."),
    ("patrol_guard", "Commands to patrol, guard, scout, watch the desk/room, do rounds. Action='PATROL', target=null, urgency='LOW' or 'MEDIUM'."),
    ("quack_vocalization", "Commands to quack, chirp, speak, make a duck sound, say hi vocally. Action='QUACK', target='quack', urgency='LOW' or 'MEDIUM'."),
    ("noisy_whisper_asr", "Realistic messy Whisper speech-to-text transcripts with filler words ('uh', 'um', 'hey ducky'), missing punctuation, or minor homophone errors across ALL 8 actions."),
    ("indirect_natural", "Indirect conversational commands that still clearly map to one of the 8 actions (e.g., 'you've been walking forever, take a breather' -> SIT/LOW; 'can you hand me that whiteboard pen?' -> FETCH/marker/MEDIUM)."),
    ("off_topic_chatter", "Background conversation, TV snippets, or chatter NOT commanding the robot, plus ambiguous gibberish. Conservative safe behavior: ALWAYS action='STOP', target=null, urgency='MEDIUM'."),
]

TEACHER_SYSTEM = (
    "You are a synthetic dataset generator for Microduck, a 14-DOF desktop bipedal robot. "
    "Generate diverse, realistic spoken voice-command transcripts paired with strict JSON intents.\n"
    "Schema:\n"
    '{"text": "<spoken utterance>", "intent": {"action": "FETCH"|"FOLLOW"|"GO_TO"|"STOP"|"PATROL"|"SIT"|"QUACK"|"SKILL", '
    '"target": string|null, "urgency": "LOW"|"MEDIUM"|"HIGH"}}\n'
    "Rules:\n"
    "- Output ONLY a JSON array of objects (no markdown fences, no commentary).\n"
    "- If action is SKILL, target MUST be one of: bow, kick, wave, byebye, call, karate_kicks, jazzwalk, ground_pick.\n"
    "- If action is STOP, SIT, or PATROL, target MUST be null.\n"
    "- If action is QUACK, target MUST be 'quack'.\n"
    "- Vary phrasing, politeness, slang, length (2 to 18 words), and Whisper-style capitalization/punctuation."
)


def install_deps() -> None:
    pkgs = [
        "transformers>=4.48.0",
        "accelerate>=1.2.0",
        "peft>=0.14.0",
        "trl>=0.13.0",
        "datasets>=3.2.0",
        "onnx>=1.16.0",
        "onnxruntime>=1.19.0",
    ]
    if RUN_TRACK_A and not SKIP_VLLM:
        pkgs += ["vllm>=0.7.0", "autoawq"]
    if RUN_TRACK_B:
        pkgs += ["mujoco>=3.1.0", "supervision>=0.25.0", "ultralytics>=8.3.0", "opencv-python-headless"]
    print(f"[distill] Installing packages: {', '.join(pkgs)}", flush=True)
    # Try vllm first; if autoawq conflicts with torch/cu130, install without autoawq
    res = subprocess.run(["pip", "install", "-q", *pkgs])
    if res.returncode != 0:
        pkgs_clean = [p for p in pkgs if p != "autoawq"]
        subprocess.run(["pip", "install", "-q", *pkgs_clean], check=True)
    if RUN_TRACK_B:
        subprocess.run(
            ["bash", "-lc", "dpkg -s libegl1 >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y libegl1 libgl1)"],
            check=False,
        )


def run_track_a(out_dir: Path) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    print(f"\n[track-a] === 70B Teacher ({TEACHER_MODEL}) -> Student ({STUDENT_MODEL}) ===", flush=True)
    ds_dir = out_dir / "intent_dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = ds_dir / "train.jsonl"
    val_jsonl = ds_dir / "val.jsonl"
    test_jsonl = ds_dir / "test.jsonl"

    # Reuse already-synthesized dataset if present on VM
    if train_jsonl.is_file() and val_jsonl.is_file() and test_jsonl.is_file():
        print(f"[track-a] Reusing existing validated dataset in {ds_dir}", flush=True)
        train_rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        test_rows = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_tot = len(train_rows) + len(val_rows) + len(test_rows)
        used_vllm = False
    else:
        # Generate synthetic dataset with vLLM (or fallback to HF transformers BF16 teacher)
        batch_size_items = 25
        raw_outputs: list[tuple[str, str]] = []

        used_vllm = False
        if not SKIP_VLLM:
            try:
                from vllm import LLM, SamplingParams

                print(f"[track-a] Loading teacher in vLLM: {TEACHER_MODEL}", flush=True)
                llm_kwargs: dict[str, Any] = {
                    "model": TEACHER_MODEL,
                    "tensor_parallel_size": 1,
                    "gpu_memory_utilization": 0.90,
                    "max_model_len": 4096,
                    "trust_remote_code": True,
                }
                llm = LLM(**llm_kwargs)
                tok_t = llm.get_tokenizer()
                prompts = []
                meta = []
                for bname, bdesc in SCENARIO_BUCKETS:
                    n_calls = max(1, (EXAMPLES_PER_BUCKET + batch_size_items - 1) // batch_size_items)
                    for cidx in range(n_calls):
                        umsg = (
                            f"Scenario bucket: {bname}\n"
                            f"Instructions: {bdesc}\n"
                            f"Batch #{cidx + 1}: Generate {batch_size_items} unique, non-repetitive examples as a valid JSON array."
                        )
                        chat = [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": umsg}]
                        prompts.append(tok_t.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
                        meta.append(bname)
                print(f"[track-a] Generating {len(prompts)} batched teacher prompts via vLLM...", flush=True)
                outs = llm.generate(prompts, SamplingParams(temperature=0.85, top_p=0.92, max_tokens=2400))
                for o, bname in zip(outs, meta):
                    raw_outputs.append((o.outputs[0].text.strip(), bname))
                del llm, tok_t
                gc.collect()
                torch.cuda.empty_cache()
                used_vllm = True
            except Exception as exc:
                print(f"[track-a] vLLM unavailable ({exc}); falling back to HF transformers BF16 teacher...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

        if not used_vllm:
            fallback_teacher = HF_TEACHER_MODEL
            print(f"[track-a] Loading HF BF16 teacher 100% on GPU: {fallback_teacher}", flush=True)
            tok_t = AutoTokenizer.from_pretrained(fallback_teacher, trust_remote_code=True)
            tok_t.padding_side = "left"
            if tok_t.pad_token is None:
                tok_t.pad_token = tok_t.eos_token
            mod_t = AutoModelForCausalLM.from_pretrained(
                fallback_teacher, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
            )
            mod_t.eval()
            all_prompts = []
            for bname, bdesc in SCENARIO_BUCKETS:
                n_calls = max(1, (EXAMPLES_PER_BUCKET + batch_size_items - 1) // batch_size_items)
                for cidx in range(n_calls):
                    umsg = (
                        f"Scenario bucket: {bname}\n"
                        f"Instructions: {bdesc}\n"
                        f"Batch #{cidx + 1}: Generate {batch_size_items} unique, non-repetitive examples as a valid JSON array."
                    )
                    chat = [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": umsg}]
                    all_prompts.append((tok_t.apply_chat_template(chat, tokenize=False, add_generation_prompt=True), bname))

            bs = 12
            for i in range(0, len(all_prompts), bs):
                chunk = all_prompts[i : i + bs]
                enc = tok_t([p for p, _ in chunk], return_tensors="pt", padding=True).to("cuda:0")
                with torch.no_grad():
                    gen = mod_t.generate(**enc, max_new_tokens=1600, do_sample=True, temperature=0.85, top_p=0.92)
                in_len = enc["input_ids"].shape[1]
                for row_idx, (_, bname) in enumerate(chunk):
                    txt = tok_t.decode(gen[row_idx][in_len:], skip_special_tokens=True)
                    raw_outputs.append((txt.strip(), bname))
                print(f"[track-a] Teacher batches done: {min(i + bs, len(all_prompts))}/{len(all_prompts)}", flush=True)
            del mod_t, tok_t
            gc.collect()
            torch.cuda.empty_cache()

        adv_texts = {t.lower().strip() for t, _ in ADVERSARIAL_EVAL}
        seen: set[str] = set()
        valid_rows: list[dict[str, Any]] = []
        rejected = 0

        for raw, bname in raw_outputs:
            s, e = raw.find("["), raw.rfind("]")
            if s < 0 or e <= s:
                rejected += batch_size_items
                continue
            try:
                arr = json.loads(raw[s : e + 1])
            except Exception:
                rejected += batch_size_items
                continue
            if not isinstance(arr, list):
                continue
            for item in arr:
                try:
                    text = str(item["text"]).strip()
                    norm = re.sub(r"\s+", " ", text.lower())
                    if len(text) < 2 or len(text) > 180 or norm in seen or norm in adv_texts:
                        rejected += 1
                        continue
                    intent = ParsedIntent.from_dict(item["intent"])
                    seen.add(norm)
                    valid_rows.append(
                        {
                            "text": text,
                            "intent": intent.to_dict(),
                            "bucket": bname,
                            "prompt": build_intent_prompt(text),
                            "completion": json.dumps(intent.to_dict(), separators=(",", ":")),
                        }
                    )
                except Exception:
                    rejected += 1

        random.Random(42).shuffle(valid_rows)
        n_tot = len(valid_rows)
        n_tr = int(n_tot * 0.85)
        n_va = int(n_tot * 0.075)
        train_rows = valid_rows[:n_tr]
        val_rows = valid_rows[n_tr : n_tr + n_va]
        test_rows = valid_rows[n_tr + n_va :]
        for fp, rows in [(train_jsonl, train_rows), (val_jsonl, val_rows), (test_jsonl, test_rows)]:
            with fp.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(
            f"[track-a] Validated {n_tot} examples (rejected {rejected}) | "
            f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} | "
            f"actions={dict(Counter(r['intent']['action'] for r in valid_rows))}",
            flush=True,
        )
    assert len(train_rows) >= 100, f"Too few validated examples synthesized ({len(train_rows)})"

    # --- Student LoRA SFT ---
    tok_s = AutoTokenizer.from_pretrained(STUDENT_MODEL, trust_remote_code=True)
    if tok_s.pad_token is None:
        tok_s.pad_token = tok_s.eos_token

    def fmt(r: dict[str, Any]) -> dict[str, str]:
        return {"prompt": r["prompt"] + " ", "completion": r["completion"] + tok_s.eos_token}

    train_ds = Dataset.from_list([fmt(r) for r in train_rows])
    val_ds = Dataset.from_list([fmt(r) for r in val_rows])

    mod_s = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    sft_args = SFTConfig(
        output_dir="/content/distill_sft_ckpt",
        num_train_epochs=SFT_EPOCHS,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        completion_only_loss=True,
        max_length=256,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=mod_s,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora_cfg,
        processing_class=tok_s,
    )
    trainer.train()

    merged_dir = Path("/content/intent_student_merged")
    merged = trainer.model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok_s.save_pretrained(merged_dir)
    merged.eval()

    # --- Held-out & Adversarial Eval ---
    def eval_suite(name: str, pairs: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        s_json = s_act = s_exact = s_stop_tp = stop_tot = 0
        f_act = f_exact = f_stop_tp = 0
        lats = []
        misses = []
        for text, gold in pairs:
            prompt = build_intent_prompt(text) + " "
            enc = tok_s(prompt, return_tensors="pt").to(merged.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                oids = merged.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok_s.eos_token_id)
            lats.append((time.perf_counter() - t0) * 1000.0)
            gen_txt = tok_s.decode(oids[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            is_stop = gold["action"] == "STOP"
            if is_stop:
                stop_tot += 1
            try:
                pred = ParsedIntent.from_dict(extract_json_object(gen_txt)).to_dict()
                s_json += 1
                if pred["action"] == gold["action"]:
                    s_act += 1
                    if is_stop:
                        s_stop_tp += 1
                if pred == gold:
                    s_exact += 1
                elif len(misses) < 8:
                    misses.append({"text": text, "gold": gold, "student": pred})
            except Exception:
                if len(misses) < 8:
                    misses.append({"text": text, "gold": gold, "student_raw": gen_txt})

            fb = parse_intent_fallback(text).to_dict()
            if fb["action"] == gold["action"]:
                f_act += 1
                if is_stop:
                    f_stop_tp += 1
            if fb == gold:
                f_exact += 1

        n = max(len(pairs), 1)
        rep = {
            "suite": name,
            "n": len(pairs),
            "student_valid_json_pct": round(100 * s_json / n, 1),
            "student_action_acc_pct": round(100 * s_act / n, 1),
            "student_exact_acc_pct": round(100 * s_exact / n, 1),
            "student_stop_recall_pct": round(100 * s_stop_tp / max(stop_tot, 1), 1),
            "fallback_action_acc_pct": round(100 * f_act / n, 1),
            "fallback_exact_acc_pct": round(100 * f_exact / n, 1),
            "fallback_stop_recall_pct": round(100 * f_stop_tp / max(stop_tot, 1), 1),
            "student_gpu_mean_ms": round(sum(lats) / n, 1),
            "sample_misses": misses,
        }
        print(
            f"[track-a] {name} (n={len(pairs)}): "
            f"Student JSON={rep['student_valid_json_pct']}% Act={rep['student_action_acc_pct']}% "
            f"Exact={rep['student_exact_acc_pct']}% STOP={rep['student_stop_recall_pct']}% | "
            f"Fallback Act={rep['fallback_action_acc_pct']}% Exact={rep['fallback_exact_acc_pct']}%",
            flush=True,
        )
        return rep

    synth_pairs = [(r["text"], r["intent"]) for r in test_rows[:200]]
    report = {
        "teacher": TEACHER_MODEL if used_vllm else HF_TEACHER_MODEL,
        "student": STUDENT_MODEL,
        "used_vllm": used_vllm,
        "dataset_size": n_tot,
        "held_out_synthetic": eval_suite("Held-Out Synthetic", synth_pairs),
        "hard_adversarial": eval_suite("Hard Adversarial", ADVERSARIAL_EVAL),
    }
    (out_dir / "intent_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    del trainer, mod_s, merged, tok_s
    gc.collect()
    torch.cuda.empty_cache()

    # --- Export Q4_K_M GGUF for CM4 ---
    if EXPORT_GGUF:
        llama_dir = Path("/content/llama.cpp")
        if not llama_dir.exists():
            print("[track-a] Building llama-quantize from llama.cpp ...", flush=True)
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)
            subprocess.run(["pip", "install", "-q", "gguf", "sentencepiece", "protobuf"], check=True)
            subprocess.run(["cmake", "-B", str(llama_dir / "build"), "-S", str(llama_dir), "-DGGML_CUDA=OFF"], check=True)
            subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j"], check=True)

        f16_gguf = Path("/content/microduck_intent_f16.gguf")
        q4_gguf = out_dir / "microduck_intent_q4_k_m.gguf"
        subprocess.run(
            ["python", str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
            check=True,
        )
        subprocess.run([str(llama_dir / "build/bin/llama-quantize"), str(f16_gguf), str(q4_gguf), "Q4_K_M"], check=True)
        print(f"[track-a] Exported CM4 GGUF: {q4_gguf} ({q4_gguf.stat().st_size / 1024 / 1024:.1f} MiB)", flush=True)


def run_track_b(out_dir: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    import cv2
    import mujoco
    import numpy as np
    from ultralytics import YOLO

    print(f"\n[track-b] === MuJoCo HeadCamera ({VISION_FRAMES} frames) -> YOLO11n ONNX ===", flush=True)
    vision_zip = Path("/content/microduck_vision_assets.zip")
    assert vision_zip.is_file(), f"Missing {vision_zip} — upload it first with `colab upload`."

    brain_dir = Path("/content/microduck_vision_src")
    if not brain_dir.exists():
        with zipfile.ZipFile(vision_zip, "r") as zf:
            zf.extractall(brain_dir)
    import importlib.util

    hc_py = brain_dir / "microduck_brain" / "vision" / "head_camera.py"
    spec = importlib.util.spec_from_file_location("microduck_head_camera", str(hc_py))
    assert spec is not None and spec.loader is not None
    hc_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hc_mod)
    HeadCamera = hc_mod.HeadCamera

    scene_xml = brain_dir / "microduck_brain" / "sim" / "mjcf" / "scene_demo_1080p.xml"
    assert scene_xml.is_file(), f"Missing {scene_xml}"

    model_mj = mujoco.MjModel.from_xml_path(str(scene_xml))
    data_mj = mujoco.MjData(model_mj)
    cam = HeadCamera(model_mj, camera_name="head_camera", width=VISION_IMGSZ, height=VISION_IMGSZ)

    marker_jnt = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")
    marker_qadr = int(model_mj.jnt_qposadr[marker_jnt]) if marker_jnt >= 0 else -1
    box_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "red_obstacle_box")
    cont_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "transparent_container")
    wall1_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "maze_wall_1")
    wall2_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "maze_wall_2")

    base_body_pos = model_mj.body_pos.copy()
    base_light_pos = model_mj.light_pos.copy()
    base_light_diff = model_mj.light_diffuse.copy()

    ds_root = Path("/content/vision_yolo_ds")
    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    class_hits = {0: 0, 1: 0, 2: 0}

    for i in range(VISION_FRAMES):
        mujoco.mj_resetData(model_mj, data_mj)
        model_mj.body_pos[:] = base_body_pos

        robot_yaw = rng.uniform(-np.pi, np.pi)
        robot_pitch = rng.uniform(-0.14, 0.14)
        robot_roll = rng.uniform(-0.10, 0.10)
        rx, ry = rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25)
        data_mj.qpos[0:3] = [rx, ry, rng.uniform(0.145, 0.165)]
        cy, sy = np.cos(robot_yaw * 0.5), np.sin(robot_yaw * 0.5)
        cp, sp = np.cos(robot_pitch * 0.5), np.sin(robot_pitch * 0.5)
        cr, sr = np.cos(robot_roll * 0.5), np.sin(robot_roll * 0.5)
        data_mj.qpos[3:7] = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]

        fwd = np.array([np.cos(robot_yaw), np.sin(robot_yaw)])
        right = np.array([-np.sin(robot_yaw), np.cos(robot_yaw)])

        def sample_in_view(min_d: float = 0.14, max_d: float = 0.65, lat: float = 0.28) -> tuple[float, float]:
            d = rng.uniform(min_d, max_d)
            l = rng.uniform(-lat, lat)
            xy = np.array([rx, ry]) + d * fwd + l * right
            return float(xy[0]), float(xy[1])

        if marker_qadr >= 0:
            mx, my = sample_in_view(0.14, 0.55, 0.22)
            myaw = rng.uniform(-np.pi, np.pi)
            data_mj.qpos[marker_qadr : marker_qadr + 3] = [mx, my, 0.008]
            data_mj.qpos[marker_qadr + 3 : marker_qadr + 7] = [np.cos(myaw / 2), 0.0, 0.0, np.sin(myaw / 2)]
        if box_bid >= 0:
            bx, by = sample_in_view(0.18, 0.70, 0.30)
            model_mj.body_pos[box_bid] = [bx, by, 0.035]
        if cont_bid >= 0:
            cx, cy_p = sample_in_view(0.20, 0.75, 0.30)
            model_mj.body_pos[cont_bid] = [cx, cy_p, 0.0]
        if wall1_bid >= 0:
            wx, wy = sample_in_view(0.35, 0.90, 0.45)
            model_mj.body_pos[wall1_bid] = [wx, wy, 0.04]
        if wall2_bid >= 0:
            wx2, wy2 = sample_in_view(0.35, 0.90, 0.45)
            model_mj.body_pos[wall2_bid] = [wx2, wy2, 0.04]

        if model_mj.nlight > 0:
            model_mj.light_pos[0] = base_light_pos[0] + rng.uniform(-1.2, 1.2, size=3) * [1, 1, 0.4]
            model_mj.light_diffuse[0] = np.clip(base_light_diff[0] * rng.uniform(0.55, 1.35, size=3), 0.1, 1.0)

        mujoco.mj_forward(model_mj, data_mj)
        rgb = cam.render_rgb(data_mj)
        dets = cam.detect_objects(data_mj, min_pixels=25)

        aug = rgb.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-15, 15)
        aug += rng.normal(0.0, rng.uniform(0.0, 6.0), size=aug.shape)
        img = np.clip(aug, 0, 255).astype(np.uint8)
        if rng.random() < 0.25:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        split = "val" if i >= int(VISION_FRAMES * 0.85) else "train"
        stem = f"frame_{i:05d}"
        cv2.imwrite(str(ds_root / "images" / split / f"{stem}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        lines = []
        if len(dets) > 0:
            for xyxy, cid in zip(dets.xyxy, dets.class_id):
                x1, y1, x2, y2 = xyxy
                xc = ((x1 + x2) * 0.5) / VISION_IMGSZ
                yc = ((y1 + y2) * 0.5) / VISION_IMGSZ
                bw = (x2 - x1) / VISION_IMGSZ
                bh = (y2 - y1) / VISION_IMGSZ
                lines.append(f"{int(cid)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                class_hits[int(cid)] = class_hits.get(int(cid), 0) + 1
        (ds_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"[track-b] Rendered {VISION_FRAMES} frames | class hits: {class_hits}", flush=True)
    data_yaml = ds_root / "microduck_vision.yaml"
    data_yaml.write_text(
        f"path: {ds_root}\ntrain: images/train\nval: images/val\nnames:\n  0: marker\n  1: obstacle_box\n  2: container\n",
        encoding="utf-8",
    )

    yolo = YOLO("yolo11n.pt")
    yolo.train(
        data=str(data_yaml),
        epochs=VISION_EPOCHS,
        imgsz=VISION_IMGSZ,
        batch=32,
        device=0,
        project="/content/yolo_runs",
        name="head_camera_nano",
        exist_ok=True,
        verbose=False,
    )
    best_pt = Path("/content/yolo_runs/head_camera_nano/weights/best.pt")
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=str(data_yaml), imgsz=VISION_IMGSZ, verbose=False)
    print(f"[track-b] Held-out mAP50={metrics.box.map50:.4f} | mAP50-95={metrics.box.map:.4f}", flush=True)

    onnx_out = Path(best_model.export(format="onnx", imgsz=VISION_IMGSZ, opset=17, simplify=True))
    shutil.copy2(onnx_out, out_dir / "head_camera_detector.onnx")
    shutil.copy2(best_pt, out_dir / "head_camera_detector_best.pt")
    (out_dir / "vision_metrics.json").write_text(
        json.dumps(
            {
                "frames": VISION_FRAMES,
                "imgsz": VISION_IMGSZ,
                "class_hits": class_hits,
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[track-b] Exported ONNX: {out_dir / 'head_camera_detector.onnx'} "
        f"({(out_dir / 'head_camera_detector.onnx').stat().st_size / 1024 / 1024:.2f} MiB)",
        flush=True,
    )


def main() -> int:
    t0 = time.perf_counter()
    out_dir = Path("/content/distiller_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    install_deps()
    if RUN_TRACK_A:
        run_track_a(out_dir)
    if RUN_TRACK_B:
        run_track_b(out_dir)

    res_zip = Path("/content/distiller_results.zip")
    with zipfile.ZipFile(res_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, f"distiller/{p.relative_to(out_dir).as_posix()}")

    print(
        f"\n[distill] ALL DONE in {(time.perf_counter() - t0) / 60.0:.1f} min -> {res_zip} "
        f"({res_zip.stat().st_size / 1024 / 1024:.2f} MiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
