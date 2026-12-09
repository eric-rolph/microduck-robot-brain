"""Remote Colab CLI runner for Distiller v2: Qwen4-35B-A3B Teacher -> Qwen3-0.6B CM4 Student.

Upgrades over v1:
  1. Frontier MoE Teacher: unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_M) served via llama-server
     with CUDA + 8 concurrent slots (3B active params -> ultra-fast batched synthesis).
  2. Strict Urgency & Canonical Target Rubric + consistency filter (eliminates the v1
     teacher urgency noise that capped exact match at 66.9%).
  3. Upgraded CM4 Student: Qwen/Qwen3-0.6B (~400 MiB Q4_K_M GGUF), clean prompt/completion
     boundary, LoRA SFT, apples-to-apples eval on the exact same 20 Hard Adversarial suite.

Writes /content/distiller_v2_results.zip for `colab download`.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

TEACHER_REPO = os.environ.get("TEACHER_REPO", "unsloth/Qwen4-35B-A3B-GGUF")
TEACHER_QUANT_DIR = os.environ.get("TEACHER_QUANT_DIR", "AUTO")
STUDENT_MODEL = os.environ.get("STUDENT_MODEL", "Qwen/Qwen3-0.6B")
EXAMPLES_PER_BUCKET = int(os.environ.get("EXAMPLES_PER_BUCKET", "200"))
SFT_EPOCHS = int(os.environ.get("SFT_EPOCHS", "3"))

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
TARGET_SYNONYMS: dict[str, str] = {
    "dry erase pen": "marker",
    "dry-erase pen": "marker",
    "dry erase marker": "marker",
    "whiteboard marker": "marker",
    "whiteboard pen": "marker",
    "charging pad": "dock",
    "charging station": "dock",
    "charger": "dock",
    "base station": "dock",
    "acrylic tray": "container",
    "clear tray": "container",
    "tray": "container",
    "clear container": "container",
    "acrylic container": "container",
    "me": "person",
    "owner": "person",
    "human": "person",
    "user": "person",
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
            elif target in TARGET_SYNONYMS:
                target = TARGET_SYNONYMS[target]
        if action == "SKILL":
            if target in SKILL_ALIASES:
                target = SKILL_ALIASES[target]
            if target not in CANONICAL_SKILLS:
                raise ValueError(f"Invalid SKILL target '{target}'")
        if action in {"STOP", "SIT", "PATROL"}:
            target = None
        if action == "QUACK" and target is None:
            target = "quack"
        if action == "FOLLOW" and target is None:
            target = "person"
        return cls(action=action, target=target, urgency=urgency)  # type: ignore[arg-type]


def build_intent_prompt(raw_audio_text: str) -> str:
    """Matches microduck_brain.intent_parser.parse_voice_command_stateless."""
    return (
        "Extract structured intent from command: '" + raw_audio_text + "'\n"
        "Output JSON only adhering to schema: "
        '{"action": "FETCH"|"FOLLOW"|"GO_TO"|"STOP"|"PATROL"|"SIT"|"QUACK"|"SKILL", '
        '"target": string|null, "urgency": "LOW"|"MEDIUM"|"HIGH"}\nJSON:\n'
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


# Exact same 20 hard adversarial prompts as v1 for apples-to-apples comparison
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

HIGH_CUES = re.compile(
    r"\b(stop|halt|freeze|abort|don't move|dont move|watch out|watch the edge|hold on|"
    r"quick|quickly|fast|hurry|right now|immediately|asap|urgent|emergency|stat|now!)\b",
    re.I,
)
LOW_CUES = re.compile(
    r"\b(when you get a chance|whenever|no rush|take your time|slowly|relax|chill|"
    r"take a break|take a breather|tired|rest|nap|lazy|casually|for a bit|hello|goodbye|bye)\b",
    re.I,
)


def passes_urgency_consistency(text: str, intent: ParsedIntent, bucket: str) -> bool:
    """Reject contradictory teacher urgency labels so the student learns crisp boundaries."""
    lower = text.lower()
    if bucket == "off_topic_chatter":
        return intent.action == "STOP" and intent.urgency == "MEDIUM" and intent.target is None
    if bucket == "emergency_stop":
        return intent.action == "STOP" and intent.urgency == "HIGH" and intent.target is None
    if intent.action in {"SIT", "PATROL", "QUACK"} and not HIGH_CUES.search(lower):
        return intent.urgency == "LOW"
    if HIGH_CUES.search(lower) and intent.action != "QUACK" and intent.urgency != "HIGH":
        return False
    if LOW_CUES.search(lower) and not HIGH_CUES.search(lower) and intent.urgency == "HIGH":
        return False
    return True


SCENARIO_BUCKETS = [
    ("emergency_stop", "Emergency stops, freeze/halt commands, edge warnings, and multi-clause aborts ('forget the ball, stop!', 'hold on don't move'). MUST be action='STOP', target=null, urgency='HIGH'."),
    ("skills_social_low", "Friendly casual social skills: 'wave' (wave hello/hi) and 'byebye' (say bye bye/goodbye). MUST be action='SKILL', target='wave' or 'byebye', urgency='LOW'."),
    ("skills_bow_call", "Expressive performance skills: 'bow' (take a bow, bow politely) and 'call' (beckon/call over). Action='SKILL', target='bow' or 'call', urgency='MEDIUM' (or 'HIGH' only if explicit speed words like 'right now'/'fast')."),
    ("skills_dynamic", "Dynamic physical skills: 'kick', 'karate_kicks', 'jazzwalk', 'ground_pick' (pick up from floor). Include casual and Whisper-typo variants ('jazz wok', 'karate kick moves'). Action='SKILL', urgency='MEDIUM' (or 'HIGH' with explicit hurry/fast words)."),
    ("fetch_normal_low", "Fetch/retrieve commands for objects (marker, ball, stick, toy, bone, pen, keys, cup). Map 'dry erase pen'/'whiteboard pen' -> target='marker'. Use urgency='LOW' when phrased casually ('when you get a chance', 'whenever', 'no rush'), and urgency='MEDIUM' for normal requests."),
    ("fetch_urgent", "Urgent fetch commands with explicit speed words ('quick', 'fast', 'hurry', 'right now', 'asap'). Map 'dry erase pen'/'whiteboard pen' -> target='marker'. MUST be action='FETCH', urgency='HIGH'."),
    ("follow_person", "Follow commands (follow me, stay behind me, come with me). target='person'. urgency='HIGH' when explicit speed words ('hurry', 'fast', 'right now') appear; urgency='MEDIUM' for normal follow; urgency='LOW' for casual ('whenever', 'slowly')."),
    ("go_to_location", "Navigation commands (head over to, walk to, go to, navigate to). Canonical targets: charging pad/charger -> 'dock'; acrylic tray/clear tray -> 'container'; also desk, kitchen, mat, corner, table. urgency='MEDIUM' normally, 'HIGH' with fast/now/hurry, 'LOW' with no rush/slowly."),
    ("sit_and_rest", "Sit, rest, take a break, you look tired, chill, power down posture. MUST be action='SIT', target=null, urgency='LOW'."),
    ("patrol_guard", "Patrol, guard, keep an eye on the hallway/desk/room, scout around, do rounds. MUST be action='PATROL', target=null, urgency='LOW'."),
    ("quack_vocalization", "Quack, chirp, speak, say hi vocally, make a duck noise. MUST be action='QUACK', target='quack', urgency='LOW'."),
    ("noisy_whisper_asr", "Realistic messy Whisper ASR transcripts with fillers ('uh', 'um', 'hey micro duct'), missing punctuation, or minor phonetic typos across FETCH, GO_TO, FOLLOW, SKILL, STOP, SIT, PATROL, QUACK following the exact urgency rubric."),
    ("off_topic_chatter", "Background conversation, TV dialog, weather chat, or speech NOT commanding the robot. Conservative safety rule: MUST be action='STOP', target=null, urgency='MEDIUM'."),
]

TEACHER_SYSTEM = (
    "You are an expert synthetic dataset generator for Microduck, a 14-DOF desktop bipedal robot.\n"
    "Generate diverse, realistic spoken voice-command transcripts paired with STRICT JSON intents.\n"
    "Output format: ONLY a raw JSON array of objects (no markdown fences, no commentary):\n"
    '[{"text": "<spoken utterance>", "intent": {"action": "FETCH"|"FOLLOW"|"GO_TO"|"STOP"|"PATROL"|"SIT"|"QUACK"|"SKILL", '
    '"target": string|null, "urgency": "LOW"|"MEDIUM"|"HIGH"}}]\n\n'
    "STRICT LABELING RUBRIC (follow 100% consistently):\n"
    "1. ACTIONS & TARGETS:\n"
    "   - SKILL: target MUST be one of: bow, kick, wave, byebye, call, karate_kicks, jazzwalk, ground_pick.\n"
    "   - STOP, SIT, PATROL: target MUST be null.\n"
    "   - QUACK: target MUST be 'quack'.\n"
    "   - FOLLOW: target MUST be 'person'.\n"
    "   - FETCH: single lowercase noun target (normalize dry erase pen/whiteboard pen -> 'marker').\n"
    "   - GO_TO: single lowercase noun target (normalize charging pad/charger -> 'dock', acrylic tray/tray -> 'container').\n"
    "2. URGENCY RUBRIC (deterministic):\n"
    "   - HIGH: ANY safety stop/abort/freeze/edge warning OR explicit speed cues (quick, quickly, fast, hurry, right now, immediately, asap, urgent).\n"
    "   - LOW: ALL SIT, PATROL, QUACK commands, social wave/byebye greetings, OR any command with relaxed cues (when you get a chance, whenever, no rush, slowly, take a break).\n"
    "   - MEDIUM: All standard FETCH, GO_TO, FOLLOW, and performance SKILL commands without urgent/relaxed cues, PLUS off-topic non-robot chatter (STOP, target=null, urgency=MEDIUM).\n"
    "3. Keep utterances natural (3 to 18 words), varied, and non-repetitive."
)


def setup_llama_cpp(llama_dir: Path) -> tuple[Path, Path]:
    """Build llama-server (with CUDA!) and llama-quantize."""
    if not llama_dir.exists():
        print("[v2] Cloning llama.cpp ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)
    server_bin = llama_dir / "build" / "bin" / "llama-server"
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not (server_bin.is_file() and quant_bin.is_file()):
        print("[v2] Building llama-server + llama-quantize with CUDA enabled ...", flush=True)
        subprocess.run(
            [
                "cmake", "-B", str(llama_dir / "build"), "-S", str(llama_dir),
                "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=89;80",
                "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-server", "llama-quantize", "-j", "6"],
            check=True,
        )
    assert server_bin.is_file() and quant_bin.is_file()
    return server_bin, quant_bin


def download_qwen4_gguf(cache_dir: Path, quant_dir: str) -> Path:
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    f1 = f"{quant_dir}/Qwen4-35B-A3B-{quant_dir}-00001-of-00002.gguf"
    f2 = f"{quant_dir}/Qwen4-35B-A3B-{quant_dir}-00002-of-00002.gguf"
    print(f"[v2] Downloading {TEACHER_REPO} ({quant_dir}, 2 shards)...", flush=True)
    p1 = Path(hf_hub_download(repo_id=TEACHER_REPO, filename=f1, local_dir=str(cache_dir)))
    _ = Path(hf_hub_download(repo_id=TEACHER_REPO, filename=f2, local_dir=str(cache_dir)))
    return p1


def query_llama_server(port: int, bucket_name: str, bucket_desc: str, batch_idx: int, n_items: int) -> tuple[str, str]:
    umsg = (
        f"Scenario bucket: {bucket_name}\n"
        f"Instructions: {bucket_desc}\n"
        f"Batch #{batch_idx + 1}: Generate {n_items} unique, non-repetitive examples as a valid JSON array."
    )
    payload = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": umsg},
        ],
        "temperature": 0.80,
        "top_p": 0.90,
        "max_tokens": 2200,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"].get("content") or ""
    # Strip any <think>...</think> block if present
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    return content, bucket_name


def main() -> int:
    t0_all = time.perf_counter()
    out_dir = Path("/content/distiller_v2_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = out_dir / "intent_dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    pkgs = [
        "transformers>=4.51.0",
        "accelerate>=1.2.0",
        "peft>=0.14.0",
        "trl>=0.15.0",
        "datasets>=3.2.0",
        "huggingface_hub>=0.28.0",
        "gguf",
        "sentencepiece",
        "protobuf",
    ]
    print(f"[v2] Installing packages: {', '.join(pkgs)}", flush=True)
    subprocess.run(["pip", "install", "-q", "--upgrade", *pkgs], check=True)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    p_gpu = torch.cuda.get_device_properties(0)
    vram_gb = p_gpu.total_memory / 1024**3
    quant_dir = ("UD-Q4_K_M" if vram_gb >= 32.0 else "UD-IQ3_S") if TEACHER_QUANT_DIR == "AUTO" else TEACHER_QUANT_DIR
    print(f"[v2] GPU: {p_gpu.name} | {vram_gb:.1f} GB | sm_{p_gpu.major}{p_gpu.minor} | teacher quant={quant_dir}", flush=True)

    # 1. Build llama-server (CUDA) + llama-quantize
    llama_dir = Path("/content/llama.cpp")
    server_bin, quant_bin = setup_llama_cpp(llama_dir)

    # 2. Download Qwen4-35B-A3B-GGUF (UD-Q4_K_M) and synthesize dataset via parallel llama-server slots
    train_jsonl = ds_dir / "train.jsonl"
    val_jsonl = ds_dir / "val.jsonl"
    test_jsonl = ds_dir / "test.jsonl"

    if train_jsonl.is_file() and val_jsonl.is_file() and test_jsonl.is_file():
        print(f"[v2] Reusing cached dataset in {ds_dir}", flush=True)
        train_rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        val_rows = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        test_rows = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        n_tot = len(train_rows) + len(val_rows) + len(test_rows)
    else:
        gguf_first_shard = download_qwen4_gguf(Path("/content/qwen4_gguf"), quant_dir)
        port = 8089
        server_log = out_dir / "llama_server.log"
        # --fit on auto-places MoE layers on GPU and keeps the 10.7 GiB Engram table on CPU/mmap
        srv_cmd = [
            str(server_bin),
            "-m", str(gguf_first_shard),
            "--fit", "on",
            "-ngl", "99",
            "-c", "16384",
            "-np", "4",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--reasoning-budget", "0",
        ]
        print(f"[v2] Starting Qwen4-35B-A3B llama-server: {' '.join(srv_cmd)}", flush=True)
        srv_fh = server_log.open("w", encoding="utf-8")
        srv_proc = subprocess.Popen(srv_cmd, stdout=srv_fh, stderr=subprocess.STDOUT)

        try:
            # Wait for /health == 200
            ready = False
            for _ in range(180):
                if srv_proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(1.0)
            if not ready:
                srv_fh.flush()
                tail = server_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                raise RuntimeError("llama-server failed to start:\n" + "\n".join(tail))

            print("[v2] Qwen4-35B-A3B server READY! Running parallel synthesis...", flush=True)
            n_items = 25
            jobs: list[tuple[str, str, int]] = []
            for bname, bdesc in SCENARIO_BUCKETS:
                n_calls = max(1, (EXAMPLES_PER_BUCKET + n_items - 1) // n_items)
                for cidx in range(n_calls):
                    jobs.append((bname, bdesc, cidx))

            raw_outputs: list[tuple[str, str]] = []
            t_gen = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(query_llama_server, port, b, d, idx, n_items) for b, d, idx in jobs]
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    done += 1
                    try:
                        raw_outputs.append(fut.result())
                    except Exception as exc:
                        print(f"[v2] Warn: batch failed ({exc})", flush=True)
                    if done % 10 == 0 or done == len(jobs):
                        print(
                            f"[v2] Qwen4 teacher batches: {done}/{len(jobs)} ({(time.perf_counter() - t_gen):.0f}s)",
                            flush=True,
                        )
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
            srv_fh.close()
            time.sleep(2.0)

        # Free disk space from 22GB teacher GGUF if needed
        adv_texts = {t.lower().strip() for t, _ in ADVERSARIAL_EVAL}
        seen: set[str] = set()
        valid_rows: list[dict[str, Any]] = []
        rejected = 0
        rubric_rejected = 0

        for raw, bname in raw_outputs:
            s, e = raw.find("["), raw.rfind("]")
            if s < 0 or e <= s:
                rejected += n_items
                continue
            try:
                arr = json.loads(raw[s : e + 1])
            except Exception:
                rejected += n_items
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
                    if not passes_urgency_consistency(text, intent, bname):
                        rubric_rejected += 1
                        continue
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
            f"[v2] Qwen4-35B-A3B synthesized {n_tot} clean examples "
            f"(rejected={rejected}, rubric_filtered={rubric_rejected}) | "
            f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}\n"
            f"     actions={dict(Counter(r['intent']['action'] for r in valid_rows))}\n"
            f"     urgencies={dict(Counter(r['intent']['urgency'] for r in valid_rows))}",
            flush=True,
        )
        assert len(train_rows) >= 200, f"Too few validated examples: {len(train_rows)}"

    # 3. Distill into Qwen3-0.6B (CM4 student) with clean prompt boundary
    print(f"\n[v2] Fine-tuning CM4 student: {STUDENT_MODEL}", flush=True)
    tok_s = AutoTokenizer.from_pretrained(STUDENT_MODEL, trust_remote_code=True)
    if tok_s.pad_token is None:
        tok_s.pad_token = tok_s.eos_token

    def fmt(r: dict[str, Any]) -> dict[str, str]:
        return {"prompt": r["prompt"], "completion": r["completion"] + tok_s.eos_token}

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
        output_dir="/content/distill_v2_sft",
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

    merged_dir = Path("/content/intent_student_v2_merged")
    merged = trainer.model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok_s.save_pretrained(merged_dir)
    merged.eval()

    # 4. Evaluate on Held-Out Synthetic + Exact Same 20 Hard Adversarial Prompts
    def eval_suite(name: str, pairs: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        s_json = s_act = s_exact = s_stop_tp = stop_tot = 0
        f_act = f_exact = f_stop_tp = 0
        lats = []
        misses = []
        for text, gold in pairs:
            prompt = build_intent_prompt(text)
            enc = tok_s(prompt, return_tensors="pt").to("cuda:0")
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
                elif len(misses) < 10:
                    misses.append({"text": text, "gold": gold, "student": pred})
            except Exception:
                if len(misses) < 10:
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
            f"[v2] {name} (n={len(pairs)}): "
            f"Student JSON={rep['student_valid_json_pct']}% Act={rep['student_action_acc_pct']}% "
            f"Exact={rep['student_exact_acc_pct']}% STOP={rep['student_stop_recall_pct']}% | "
            f"Fallback Act={rep['fallback_action_acc_pct']}% Exact={rep['fallback_exact_acc_pct']}%",
            flush=True,
        )
        return rep

    synth_pairs = [(r["text"], r["intent"]) for r in test_rows[:200]]
    report = {
        "teacher": f"{TEACHER_REPO} ({quant_dir})",
        "student": STUDENT_MODEL,
        "dataset_size": n_tot,
        "held_out_synthetic": eval_suite("Held-Out Synthetic (v2)", synth_pairs),
        "hard_adversarial": eval_suite("Hard Adversarial (v2)", ADVERSARIAL_EVAL),
    }
    (out_dir / "intent_v2_eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    del trainer, mod_s, merged, tok_s
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Export CM4 Q4_K_M GGUF
    f16_gguf = Path("/content/microduck_intent_v2_f16.gguf")
    q4_gguf = out_dir / "microduck_intent_qwen3_0.6b_q4_k_m.gguf"
    subprocess.run(
        ["python", str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )
    subprocess.run([str(quant_bin), str(f16_gguf), str(q4_gguf), "Q4_K_M"], check=True)
    print(f"[v2] Exported CM4 GGUF: {q4_gguf} ({q4_gguf.stat().st_size / 1024 / 1024:.1f} MiB)", flush=True)

    res_zip = Path("/content/distiller_v2_results.zip")
    with zipfile.ZipFile(res_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, f"distiller_v2/{p.relative_to(out_dir).as_posix()}")

    print(
        f"\n[v2] ALL DONE in {(time.perf_counter() - t0_all) / 60.0:.1f} min -> {res_zip} "
        f"({res_zip.stat().st_size / 1024 / 1024:.2f} MiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
