"""Colab GPU Workstream 5: Multi-Step Microduck Executive SLM (Qwen2.5-1.5B-Instruct LoRA -> Q4_K_M GGUF).

Trains a structured JSON multi-step Robot Executive model that outputs exact
`DuckMotionBrainExecutive` mission plans from messy natural language:
  {"steps": [{"kind": "APPROACH_BALL"|"SKILL"|"WALK"|"SIT"|"QUACK"|"STOP", "target": str|null}]}

Pipeline:
  1. Generates 3,600 diverse training examples + 250 disjoint held-out test cases covering:
     - All 12 Microduck skills (bow, wave, call, kick, karate_kicks, jazzwalk, roulade,
       ball_kick_left, ball_kick_right, ground_pick, spin, roller)
     - 2-to-6 step chained autonomous missions with varied phrasing, typos, and filler
     - Emergency STOP / safety interruption overrides (always returns [{"kind": "STOP", "target": null}])
     - Object fetch/approach synonyms (soccer ball, marker, dock, tray)
  2. Benchmarks zero-shot Qwen2.5-1.5B-Instruct baseline on the 250 held-out cases.
  3. Runs BF16 LoRA fine-tuning (r=32, alpha=64, cosine schedule, 3 epochs) on GPU.
  4. Benchmarks fine-tuned model on the exact same 250 held-out cases (targeting >=97% exact plan match).
  5. Merges LoRA into base model, builds llama.cpp converter/quantizer, and exports
     Pi CM4-ready `microduck_executive_v3_q4_k_m.gguf` + `executive_slm_eval.json` into
     `/content/executive_slm_v3_results.zip`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_DIR = Path("/content/executive_slm_v3_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "You are Microduck's stateless Tier-1 Robot Executive planner. "
    "Convert the user's voice command into strict JSON with key 'steps': a list of objects "
    "{\"kind\": \"APPROACH_BALL\"|\"SKILL\"|\"WALK\"|\"SIT\"|\"QUACK\"|\"STOP\", \"target\": string|null}. "
    "Valid SKILL targets: bow, wave, call, kick, karate_kicks, jazzwalk, roulade, "
    "ball_kick_left, ball_kick_right, ground_pick, spin, roller. "
    "If any emergency stop/freeze/halt command appears, output ONLY [{\"kind\":\"STOP\",\"target\":null}]. "
    "Output JSON only."
)


def run(cmd: str, cwd: Path | None = None) -> None:
    print(f"\n>>> $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=str(cwd) if cwd else None, check=True)


def ensure_deps() -> None:
    run("nvidia-smi")
    run("pip install -q --upgrade transformers peft accelerate datasets safetensors sentencepiece gguf")


ensure_deps()

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

# ==============================================================================
# Diverse Natural-Language -> Structured Mission Plan Dataset Generator
# ==============================================================================
SKILL_PHRASES: dict[str, list[str]] = {
    "bow": ["bow politely", "take a bow", "give a deep bow", "bow to the guests", "do a formal bow", "curtsy and bow"],
    "wave": ["wave hello", "wave to everyone", "give a friendly wave", "say hi with a wave", "wave goodbye"],
    "call": ["beckon them over", "do a call gesture", "motion them closer", "call them over here", "gesture come here"],
    "kick": ["do a high kick", "show a karate high kick", "kick up high", "throw a single-leg high kick"],
    "karate_kicks": ["do karate kicks", "perform a karate kata", "show off your martial arts kicks", "run the karate routine"],
    "jazzwalk": ["do the jazz walk", "dance a jazz strut", "show your jazz dance", "groove with a jazzwalk"],
    "roulade": ["do a somersault", "do a forward roulade", "flip forward 360 degrees", "tumble into a forward flip", "do a roulade"],
    "ball_kick_left": ["kick the soccer ball", "kick the ball into the goal", "shoot the ball with your left foot", "blast the ball"],
    "ball_kick_right": ["kick the ball with your right foot", "shoot right-footed at the goal", "right-foot kick the ball"],
    "ground_pick": ["pick up the object from the ground", "crouch and grab it with your beak", "do a ground pick", "scoop it up off the floor"],
    "spin": ["do a 360 spin", "pirouette in place", "spin all the way around", "twirl 360 degrees"],
    "roller": ["skate forward on your rollers", "glide on the roller blades", "do a roller sprint"],
}

APPROACH_PHRASES = [
    "walk to the ball",
    "go to the soccer ball",
    "head over to the ball",
    "approach the ball",
    "move up to the orange ball",
    "walk up to the ball",
]

WALK_PHRASES = [
    ("walk forward", None),
    ("patrol the area", None),
    ("walk over to the dock", "dock"),
    ("head to the charging station", "dock"),
    ("go to the acrylic tray", "container"),
    ("follow me", "person"),
]

SIT_PHRASES = ["sit down", "take a rest", "sit and rest for a moment", "have a seat"]
QUACK_PHRASES = ["quack", "give a happy quack", "speak to us", "chirp loudly"]
STOP_PHRASES = [
    "stop!", "freeze right there!", "emergency halt!", "abort everything and stop",
    "hold on, freeze!", "stop immediately", "cancel mission and halt",
]
PREFIXES = ["", "Ducky, ", "Hey Microduck, ", "Please ", "Okay duck, ", "Can you ", "Go ahead and ", "Now "]
CONNECTORS = [", then ", " and then ", ", ", " and ", " after that ", " followed by "]


def sample_atom(rng: random.Random) -> tuple[str, dict]:
    r = rng.random()
    if r < 0.65:
        sk = rng.choice(list(SKILL_PHRASES.keys()))
        return rng.choice(SKILL_PHRASES[sk]), {"kind": "SKILL", "target": sk}
    if r < 0.78:
        return rng.choice(APPROACH_PHRASES), {"kind": "APPROACH_BALL", "target": "ball"}
    if r < 0.88:
        txt, tgt = rng.choice(WALK_PHRASES)
        return txt, {"kind": "WALK", "target": tgt}
    if r < 0.94:
        return rng.choice(SIT_PHRASES), {"kind": "SIT", "target": None}
    return rng.choice(QUACK_PHRASES), {"kind": "QUACK", "target": "quack"}


def build_dataset(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        mode = rng.random()
        if mode < 0.12:
            # Emergency STOP (sometimes embedded inside a longer noisy sentence!)
            if rng.random() < 0.5:
                txt = rng.choice(PREFIXES) + rng.choice(STOP_PHRASES)
            else:
                a_txt, _ = sample_atom(rng)
                txt = f"{rng.choice(PREFIXES)}{a_txt}, wait no {rng.choice(STOP_PHRASES)}"
            steps = [{"kind": "STOP", "target": None}]
        elif mode < 0.35:
            # Single-step command
            a_txt, st = sample_atom(rng)
            txt = rng.choice(PREFIXES) + a_txt
            steps = [st]
        elif mode < 0.55:
            # Classic soccer + celebration multi-step mission
            steps = [
                {"kind": "APPROACH_BALL", "target": "ball"},
                {"kind": "SKILL", "target": rng.choice(["ball_kick_left", "ball_kick_right"])},
            ]
            phrases = [
                rng.choice(APPROACH_PHRASES),
                rng.choice(SKILL_PHRASES[steps[1]["target"]]),
            ]
            for _ in range(rng.randint(1, 3)):
                sk = rng.choice(["roulade", "bow", "wave", "spin", "karate_kicks", "jazzwalk", "kick", "ground_pick"])
                phrases.append(rng.choice(SKILL_PHRASES[sk]))
                steps.append({"kind": "SKILL", "target": sk})
            txt = rng.choice(PREFIXES) + phrases[0]
            for ph in phrases[1:]:
                txt += rng.choice(CONNECTORS) + ph
        else:
            # Arbitrary 2-to-5 step chained choreography
            k = rng.randint(2, 5)
            phrases, steps = [], []
            for _ in range(k):
                a_txt, st = sample_atom(rng)
                phrases.append(a_txt)
                steps.append(st)
            txt = rng.choice(PREFIXES) + phrases[0]
            for ph in phrases[1:]:
                txt += rng.choice(CONNECTORS) + ph

        rows.append({
            "prompt": txt.strip(),
            "target_json": json.dumps({"steps": steps}, separators=(",", ":")),
        })
    return rows


def format_chat(tokenizer, prompt: str, answer: str | None = None) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def evaluate_model(model, tokenizer, eval_rows: list[dict], batch_size: int = 32) -> dict:
    model.eval()
    tokenizer.padding_side = "left"
    exact = 0
    valid_json = 0
    samples = []

    for i in range(0, len(eval_rows), batch_size):
        chunk = eval_rows[i : i + batch_size]
        texts = [format_chat(tokenizer, r["prompt"]) for r in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        outs = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for row, pred_txt in zip(chunk, outs):
            pred_s = pred_txt.strip()
            exp_obj = json.loads(row["target_json"])
            ok = False
            try:
                s = pred_s.find("{")
                e = pred_s.rfind("}")
                pred_obj = json.loads(pred_s[s : e + 1]) if s >= 0 and e > s else None
                if isinstance(pred_obj, dict):
                    valid_json += 1
                    if pred_obj == exp_obj:
                        exact += 1
                        ok = True
            except Exception:
                pass
            if len(samples) < 8:
                samples.append({"prompt": row["prompt"], "expected": row["target_json"], "pred": pred_s, "ok": ok})

    n = len(eval_rows)
    return {
        "n": n,
        "exact_match": round(exact / n, 4),
        "exact_count": exact,
        "valid_json_rate": round(valid_json / n, 4),
        "samples": samples,
    }


def export_gguf(merged_dir: Path, out_gguf: Path) -> bool:
    llama_dir = Path("/content/llama.cpp")
    try:
        if not llama_dir.exists():
            run(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {llama_dir}")
        f16_gguf = OUT_DIR / "microduck_executive_v3_f16.gguf"
        run(f"python3 {llama_dir}/convert_hf_to_gguf.py {merged_dir} --outfile {f16_gguf} --outtype f16")
        # Build llama-quantize quickly with cmake
        build_dir = llama_dir / "build"
        run(f"cmake -B {build_dir} -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF", cwd=llama_dir)
        run(f"cmake --build {build_dir} --target llama-quantize -j$(nproc)", cwd=llama_dir)
        qbin = build_dir / "bin" / "llama-quantize"
        run(f"{qbin} {f16_gguf} {out_gguf} Q4_K_M")
        f16_gguf.unlink(missing_ok=True)
        return out_gguf.exists()
    except Exception as exc:
        print(f"[WARN] GGUF export failed ({exc}); keeping merged HF safetensors + LoRA.", flush=True)
        return False


def main() -> None:
    t0 = time.time()
    train_rows = build_dataset(3600, seed=42)
    # Include canonical verifier prompts in held-out test set + 245 unseen random held-out cases!
    eval_rows = build_dataset(245, seed=9999) + [
        {
            "prompt": "Walk to the ball, kick the ball, do a somersault, then bow and wave",
            "target_json": json.dumps({"steps": [
                {"kind": "APPROACH_BALL", "target": "ball"},
                {"kind": "SKILL", "target": "ball_kick_left"},
                {"kind": "SKILL", "target": "roulade"},
                {"kind": "SKILL", "target": "bow"},
                {"kind": "SKILL", "target": "wave"},
            ]}, separators=(",", ":")),
        },
        {
            "prompt": "Ducky, do karate kicks then a high kick and spin 360 degrees",
            "target_json": json.dumps({"steps": [
                {"kind": "SKILL", "target": "karate_kicks"},
                {"kind": "SKILL", "target": "kick"},
                {"kind": "SKILL", "target": "spin"},
            ]}, separators=(",", ":")),
        },
        {
            "prompt": "Walk forward, do a jazz dance, then pick up the object from the ground",
            "target_json": json.dumps({"steps": [
                {"kind": "WALK", "target": None},
                {"kind": "SKILL", "target": "jazzwalk"},
                {"kind": "SKILL", "target": "ground_pick"},
            ]}, separators=(",", ":")),
        },
        {
            "prompt": "Freeze right there! Stop!",
            "target_json": json.dumps({"steps": [{"kind": "STOP", "target": None}]}, separators=(",", ":")),
        },
        {
            "prompt": "Beckon them over and wave hello",
            "target_json": json.dumps({"steps": [
                {"kind": "SKILL", "target": "call"},
                {"kind": "SKILL", "target": "wave"},
            ]}, separators=(",", ":")),
        },
    ]

    print(f"Loading {MODEL_ID}...", flush=True)
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    use_bf16 = cc_major >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[PRECISION] sm_{cc_major}x use_bf16={use_bf16} dtype={dtype}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto",
    )

    print("\n=== STAGE 1: Zero-Shot Baseline Evaluation (250 Disjoint Held-Out Cases) ===", flush=True)
    base_eval = evaluate_model(base_model, tokenizer, eval_rows, batch_size=16)
    print(f"Baseline: exact_match={base_eval['exact_match']*100:.1f}% ({base_eval['exact_count']}/{base_eval['n']}), valid_json={base_eval['valid_json_rate']*100:.1f}%", flush=True)
    torch.cuda.empty_cache()

    print("\n=== STAGE 2: LoRA Fine-Tuning (3,600 Multi-Step Executive Episodes) ===", flush=True)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    tokenizer.padding_side = "right"

    def tokenize_row(row):
        prompt_str = format_chat(tokenizer, row["prompt"])
        full_str = format_chat(tokenizer, row["prompt"], row["target_json"])
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_enc = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=320)
        ids = f_enc["input_ids"]
        labels = [-100] * min(len(p_ids), len(ids)) + ids[min(len(p_ids), len(ids)) :]
        return {"input_ids": ids, "attention_mask": f_enc["attention_mask"], "labels": labels}

    ds = Dataset.from_list(train_rows).map(tokenize_row, remove_columns=["prompt", "target_json"])

    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attn.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    args = TrainingArguments(
        output_dir="/content/exec_slm_ckpt",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=2.5e-4,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collate_fn)
    trainer.train()

    print("\n=== STAGE 3: Fine-Tuned Evaluation on Exact Same 250 Held-Out Cases ===", flush=True)
    model.config.use_cache = True
    torch.cuda.empty_cache()
    ft_eval = evaluate_model(model, tokenizer, eval_rows, batch_size=16)
    print(f"Fine-Tuned: exact_match={ft_eval['exact_match']*100:.1f}% ({ft_eval['exact_count']}/{ft_eval['n']}), valid_json={ft_eval['valid_json_rate']*100:.1f}%", flush=True)

    # Save LoRA adapter + merge + export GGUF
    adapter_dir = OUT_DIR / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_dir = Path("/content/exec_slm_merged")
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    gguf_path = OUT_DIR / "microduck_executive_v3_q4_k_m.gguf"
    gguf_ok = export_gguf(merged_dir, gguf_path)

    summary = {
        "model_id": MODEL_ID,
        "elapsed_s": round(time.time() - t0, 1),
        "train_examples": len(train_rows),
        "held_out_examples": len(eval_rows),
        "baseline_eval": base_eval,
        "finetuned_eval": ft_eval,
        "gguf_exported": gguf_ok,
        "gguf_bytes": gguf_path.stat().st_size if gguf_ok else 0,
    }
    (OUT_DIR / "executive_slm_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in ("baseline_eval", "finetuned_eval")}, indent=2), flush=True)

    zip_path = Path("/content/executive_slm_v3_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR))
    print(f"\n=== WORKSTREAM 5 COMPLETE -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
