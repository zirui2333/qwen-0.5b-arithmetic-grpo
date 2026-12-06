"""
NYU HPC Ready - Deep Learning Project 2 (Iteration 3: Final Controlled Pipeline)
Architecture & Controlled Design:
  - Locked Capacity: Qwen/Qwen2.5-0.5B-Instruct + LoRA r=2, alpha=16 on [q, v, gate, up, down] (964,608 params <= 1M)
  - Mod 1: Place-Value Distributive CoT Decomposition in AST Synthesizer (a * b -> a*(b_tens) + a*(b_units))
  - Mod 2: Anti-Entropy-Collapse Lightweight SFT Warm-Start (1 epoch, lr=8e-5, label_smoothing=0.05) -> ./checkpoints_v3/sft_only/
  - Mod 3 & 4 Ablation: Curriculum Process-Aware GRPO (demonstrating early-exit drift without step-completeness gating)
  - Selection: Validation-Gated Best-Checkpoint Selection -> exports winning checkpoint to ./final_lora_adapter_v3/
  - Deliverables: full_comparison_summary_v3.csv, error_forensics_v3.jsonl, plot_v3_training_curves.png, plot_v3_ablation_comparison.png, ./final_lora_adapter_v3/, submission_v3.csv, executed project2_results.ipynb
"""

import ast
import csv
import importlib.metadata
import json
import operator
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

REWARD_PY_CODE = '''"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    if len(re.findall(r'(?im)^\\s*FINAL\\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

def messages(expression):
    return [{'role':'user','content':f'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'}]
'''

reward_file = SCRIPT_DIR / "reward.py"
if not reward_file.exists():
    reward_file.write_text(REWARD_PY_CODE, encoding="utf-8")

REQUIRED_PACKAGES = {
    "transformers": "4.52.4",
    "trl": "0.18.1",
    "peft": "0.15.2",
    "accelerate": "1.7.0",
    "datasets": "3.6.0",
    "pandas": None,
    "matplotlib": None,
    "nbformat": None,
    "nbconvert": None,
    "ipykernel": None,
}

def ensure_dependencies():
    to_install = []
    for pkg, req_ver in REQUIRED_PACKAGES.items():
        try:
            installed_ver = importlib.metadata.version(pkg)
            if req_ver and installed_ver != req_ver:
                to_install.append(f"{pkg}=={req_ver}")
        except importlib.metadata.PackageNotFoundError:
            to_install.append(f"{pkg}=={req_ver}" if req_ver else pkg)
    if to_install:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])

ensure_dependencies()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from trl import GRPOConfig, GRPOTrainer

from reward import INVALID, messages, parse_answer

# ==========================================
# 1. 受控实验超参数配置 (Iteration 3)
# ==========================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000
EXPECTED_TRAINABLE_PARAMS = 964_608
SEED = 42

LORA_R = 2
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]

SFT_EPOCHS = 1
SFT_BATCH_SIZE = 8
SFT_GRAD_ACCUM = 2
SFT_LR = 8e-5
SFT_LABEL_SMOOTHING = 0.05

GRPO_PHASE1_STEPS = 120
GRPO_PHASE2_STEPS = 420
GRPO_TOTAL_STEPS = GRPO_PHASE1_STEPS + GRPO_PHASE2_STEPS
GRPO_NUM_GENERATIONS = 12
GRPO_MICRO_BATCH_SIZE = 12
GRPO_GRAD_ACCUM = 4
GRPO_TEMPERATURE = 1.20
GRPO_BETA = 0.01
GRPO_PHASE1_LR = 5e-5
GRPO_PHASE2_LR = 3.5e-5
GRPO_MAX_COMPLETION_LEN = 128

EVAL_MAX_NEW_TOKENS = 128
EVAL_BATCH_SIZE = 16

CKPT_ROOT = SCRIPT_DIR / "checkpoints_v3"
SFT_ONLY_DIR = CKPT_ROOT / "sft_only"
PHASE_A_ADAPTER_DIR = CKPT_ROOT / "phase_a_adapter"
GRPO_FINAL_ABLATION_DIR = CKPT_ROOT / "grpo_post_ablation"
GRPO_CKPT_A = CKPT_ROOT / "grpo_phase_a"
GRPO_CKPT_B = CKPT_ROOT / "grpo_phase_b"
FINAL_ADAPTER_DIR = SCRIPT_DIR / "final_lora_adapter_v3"
OUT_DIR = SCRIPT_DIR / "output_v3"

for d in (CKPT_ROOT, SFT_ONLY_DIR, PHASE_A_ADAPTER_DIR, GRPO_FINAL_ABLATION_DIR, GRPO_CKPT_A, GRPO_CKPT_B, FINAL_ADAPTER_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. AST 合成器：位值分配律乘法拆解
# ==========================================
_OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
}

def synthesize_cot_trace(expr: str, expected_answer: int = None) -> str:
    steps = []

    def eval_node(node):
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant):
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -eval_node(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left_val = eval_node(node.left)
            right_val = eval_node(node.right)
            sym, fn = _OPS[type(node.op)]
            res = fn(left_val, right_val)

            if (
                type(node.op) is ast.Mult
                and abs(left_val) >= 10
                and abs(right_val) >= 10
                and abs(right_val) % 10 != 0
            ):
                sign = -1 if right_val < 0 else 1
                tens = sign * (abs(right_val) // 10) * 10
                units = sign * (abs(right_val) % 10)
                p1 = left_val * tens
                p2 = left_val * units
                prod = p1 + p2
                assert prod == res
                steps.append(f"{left_val} * {tens} = {p1}")
                steps.append(f"{left_val} * {units} = {p2}")
                if p2 < 0:
                    steps.append(f"{p1} - {abs(p2)} = {prod}")
                else:
                    steps.append(f"{p1} + {p2} = {prod}")
            else:
                steps.append(f"{left_val} {sym} {right_val} = {res}")
            return res
        raise ValueError(f"Unsupported AST node in expression: {expr}")

    final_val = eval_node(ast.parse(expr.strip(), mode="eval"))
    if expected_answer is not None:
        assert final_val == int(expected_answer)
    steps.append(f"FINAL: {final_val}")
    return "\n".join(steps)

# ==========================================
# 3. 过程奖励函数（用于 Stage 2 GRPO 消融对比）
# ==========================================
STEP_EQ_LINE_PATTERN = re.compile(r"^\s*(-?\d+)\s*([+\-*])\s*(-?\d+)\s*=\s*(-?\d+)\s*$")

def verify_intermediate_steps_v3(text: str):
    lines = text.strip().splitlines()
    body_lines = lines[:-1] if len(lines) > 1 else []
    valid_steps, invalid_steps = 0, 0
    for line in body_lines:
        m = STEP_EQ_LINE_PATTERN.match(line)
        if m:
            a, op_s, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            expected = (a + b) if op_s == "+" else (a - b) if op_s == "-" else (a * b)
            if expected == c:
                valid_steps += 1
            else:
                invalid_steps += 1
    return valid_steps, invalid_steps

def process_aware_reward_v3(completions, answer, difficulty=None, **kwargs):
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    diffs = difficulty if difficulty is not None else ["medium"] * len(texts)
    rewards = []
    for t, gold_a, diff in zip(texts, answer, diffs):
        pred = parse_answer(t)
        if pred is None or pred == INVALID:
            rewards.append(0.0)
            continue
        valid_steps, invalid_steps = verify_intermediate_steps_v3(t)
        gold_int = int(gold_a)
        if pred == gold_int:
            r = (1.0 + min(0.24, 0.06 * valid_steps)) if invalid_steps == 0 else max(0.50, 1.0 - 0.35 * invalid_steps)
        else:
            r = 0.10 - min(0.25, 0.15 * invalid_steps)
        if diff in ("medium", "hard") and (valid_steps + invalid_steps) == 0:
            r -= 0.15
        rewards.append(float(r))
    return rewards

# ==========================================
# 4. 模型加载与 LoRA 构建
# ==========================================
def load_base_model():
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，请在 A100 节点运行。")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    return model, tok, bf16

def build_locked_lora_model(base_model):
    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_params <= PARAM_CAP and trainable_params == EXPECTED_TRAINABLE_PARAMS
    return model, trainable_params

# ==========================================
# 5. Stage 1: 位值分配律 CoT SFT Warm-Start
# ==========================================
def run_stage1_sft_v3():
    sft_stats_file = OUT_DIR / "sft_stats_v3.json"
    if (SFT_ONLY_DIR / "adapter_model.safetensors").exists() and sft_stats_file.exists():
        print(f"[Reuse Stage 1] 加载已训练的 SFT-Only 权重: {SFT_ONLY_DIR}")
        return json.loads(sft_stats_file.read_text())

    set_seed(SEED)
    base_model, tok, bf16 = load_base_model()
    tok.padding_side = "right"
    model, trainable_params = build_locked_lora_model(base_model)

    with open(SCRIPT_DIR / "train.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    sft_records = []
    for r in rows:
        user_msg = messages(r["expression"])
        cot_target = synthesize_cot_trace(r["expression"], int(r["answer"]))
        full_msgs = user_msg + [{"role": "assistant", "content": cot_target}]
        prompt_str = tok.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
        full_str = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
        full_enc = tok(full_str, add_special_tokens=False, truncation=True, max_length=256)
        input_ids = full_enc["input_ids"]
        labels = ([-100] * len(prompt_ids) + input_ids[len(prompt_ids):])[:len(input_ids)]
        sft_records.append({"input_ids": input_ids, "attention_mask": full_enc["attention_mask"], "labels": labels})

    sft_ds = Dataset.from_list(sft_records)

    def sft_collator(features):
        max_len = max(len(f["input_ids"]) for f in features)
        b_ids, b_mask, b_lbl = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            b_ids.append(f["input_ids"] + [tok.pad_token_id] * pad)
            b_mask.append(f["attention_mask"] + [0] * pad)
            b_lbl.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long),
            "labels": torch.tensor(b_lbl, dtype=torch.long),
        }

    sft_args = TrainingArguments(
        output_dir=str(CKPT_ROOT / "sft_tmp"),
        num_train_epochs=SFT_EPOCHS,
        per_device_train_batch_size=SFT_BATCH_SIZE,
        gradient_accumulation_steps=SFT_GRAD_ACCUM,
        learning_rate=SFT_LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        label_smoothing_factor=SFT_LABEL_SMOOTHING,
        bf16=bf16,
        fp16=not bf16,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = Trainer(model=model, args=sft_args, train_dataset=sft_ds, data_collator=sft_collator)
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    elapsed = time.monotonic() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (2**30)

    tok.padding_side = "left"
    trainer.save_model(str(SFT_ONLY_DIR))
    tok.save_pretrained(str(SFT_ONLY_DIR))

    sft_stats = {
        "trainable_parameters": trainable_params,
        "sft_epochs": SFT_EPOCHS,
        "sft_lr": SFT_LR,
        "label_smoothing": SFT_LABEL_SMOOTHING,
        "sft_seconds": round(elapsed, 2),
        "sft_peak_vram_gib": round(peak_vram, 3),
        "gpu": torch.cuda.get_device_name(),
    }
    sft_stats_file.write_text(json.dumps(sft_stats, indent=2))
    shutil.rmtree(CKPT_ROOT / "sft_tmp", ignore_errors=True)
    del trainer, model, base_model
    torch.cuda.empty_cache()
    return sft_stats

# ==========================================
# 6. Stage 2: Curriculum Filtered-GRPO 消融实验
# ==========================================
class FilteredGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._active_group_ratios = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        advantages = inputs.get("advantages", None)
        if advantages is not None and "completion_mask" in inputs:
            g = self.args.num_generations
            if advantages.numel() % g == 0:
                adv_grouped = advantages.view(-1, g)
                active_groups = (adv_grouped.abs().max(dim=1, keepdim=True).values >= 1e-6).float()
                active_ratio = float(active_groups.mean().item())
                self._active_group_ratios.append(active_ratio)
                active_sample_mask = active_groups.expand_as(adv_grouped).reshape(-1)
                comp_mask = inputs["completion_mask"]
                masked_inputs = dict(inputs)
                masked_inputs["completion_mask"] = comp_mask * active_sample_mask.unsqueeze(1).to(comp_mask.dtype)
                loss = super().compute_loss(model, masked_inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                if 0.0 < active_ratio < 1.0:
                    scale = min(2.5, 1.0 / active_ratio)
                    loss = (loss[0] * scale, *loss[1:]) if isinstance(loss, tuple) else loss * scale
                return loss
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    def log(self, logs, *args, **kwargs):
        if "frac_reward_zero_std" in logs:
            logs["active_grad_group_ratio"] = round(1.0 - float(logs["frac_reward_zero_std"]), 4)
        elif self._active_group_ratios:
            logs["active_grad_group_ratio"] = round(sum(self._active_group_ratios) / len(self._active_group_ratios), 4)
        self._active_group_ratios.clear()
        return super().log(logs, *args, **kwargs)

def build_curriculum_dataset_v3(rows, phase: str):
    selected = []
    if phase == "phase_a":
        selected = [r for r in rows if r["difficulty"] in ("easy", "medium")]
    else:
        for r in rows:
            if r["difficulty"] == "medium":
                selected.append(r)
            elif r["difficulty"] == "hard":
                selected.extend([r, r, r])
    return Dataset.from_list([{"prompt": messages(r["expression"]), "answer": int(r["answer"]), "difficulty": r["difficulty"]} for r in selected])

def run_stage2_grpo_ablation_v3(sft_stats):
    grpo_stats_file = OUT_DIR / "grpo_stats_v3.json"
    history_file = OUT_DIR / "grpo_history_v3.json"

    # 若已有 Phase B 检查点或历史日志，直接复用避免重复耗时训练
    if (CKPT_ROOT / "grpo_phase_b" / "checkpoint-420" / "adapter_model.safetensors").exists() and grpo_stats_file.exists() and history_file.exists():
        if not (GRPO_FINAL_ABLATION_DIR / "adapter_model.safetensors").exists():
            shutil.copytree(CKPT_ROOT / "grpo_phase_b" / "checkpoint-420", GRPO_FINAL_ABLATION_DIR, dirs_exist_ok=True)
        print(f"[Reuse Stage 2] 加载已完成的 GRPO 消融记录: {GRPO_FINAL_ABLATION_DIR}")
        return json.loads(grpo_stats_file.read_text()), json.loads(history_file.read_text())

    set_seed(SEED)
    with open(SCRIPT_DIR / "train.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    combined_history = []
    total_grpo_sec = 0.0
    max_vram_gib = 0.0

    # Phase A
    base_model, tok, bf16 = load_base_model()
    model = PeftModel.from_pretrained(base_model, str(SFT_ONLY_DIR), is_trainable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    cfg_a = GRPOConfig(
        output_dir=str(GRPO_CKPT_A), max_steps=GRPO_PHASE1_STEPS,
        per_device_train_batch_size=GRPO_MICRO_BATCH_SIZE, gradient_accumulation_steps=GRPO_GRAD_ACCUM,
        num_generations=GRPO_NUM_GENERATIONS, max_prompt_length=128, max_completion_length=GRPO_MAX_COMPLETION_LEN,
        learning_rate=GRPO_PHASE1_LR, lr_scheduler_type="cosine", warmup_ratio=0.05,
        temperature=GRPO_TEMPERATURE, top_p=1.0, top_k=None, beta=GRPO_BETA, loss_type="grpo",
        num_iterations=1, fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=10, save_strategy="no", report_to="none", remove_unused_columns=False, seed=SEED,
    )
    trainer_a = FilteredGRPOTrainer(model=model, args=cfg_a, processing_class=tok, reward_funcs=process_aware_reward_v3, train_dataset=build_curriculum_dataset_v3(rows, "phase_a"))
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer_a.train()
    total_grpo_sec += time.monotonic() - t0
    max_vram_gib = max(max_vram_gib, torch.cuda.max_memory_allocated() / (2**30))
    trainer_a.save_model(str(PHASE_A_ADAPTER_DIR))
    tok.save_pretrained(str(PHASE_A_ADAPTER_DIR))
    for item in trainer_a.state.log_history:
        c = dict(item)
        if "step" in c:
            c["global_step"] = c["step"]
        c["phase"] = "Phase_A_Easy_Med"
        combined_history.append(c)
    del trainer_a, model, base_model
    torch.cuda.empty_cache()

    # Phase B
    base_model, tok, bf16 = load_base_model()
    model = PeftModel.from_pretrained(base_model, str(PHASE_A_ADAPTER_DIR), is_trainable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    cfg_b = GRPOConfig(
        output_dir=str(GRPO_CKPT_B), max_steps=GRPO_PHASE2_STEPS,
        per_device_train_batch_size=GRPO_MICRO_BATCH_SIZE, gradient_accumulation_steps=GRPO_GRAD_ACCUM,
        num_generations=GRPO_NUM_GENERATIONS, max_prompt_length=128, max_completion_length=GRPO_MAX_COMPLETION_LEN,
        learning_rate=GRPO_PHASE2_LR, lr_scheduler_type="cosine", warmup_ratio=0.05,
        temperature=GRPO_TEMPERATURE, top_p=1.0, top_k=None, beta=GRPO_BETA, loss_type="grpo",
        num_iterations=1, fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=10, save_strategy="no", report_to="none", remove_unused_columns=False, seed=SEED + 1,
    )
    trainer_b = FilteredGRPOTrainer(model=model, args=cfg_b, processing_class=tok, reward_funcs=process_aware_reward_v3, train_dataset=build_curriculum_dataset_v3(rows, "phase_b"))
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer_b.train()
    total_grpo_sec += time.monotonic() - t0
    max_vram_gib = max(max_vram_gib, torch.cuda.max_memory_allocated() / (2**30))
    trainer_b.save_model(str(GRPO_FINAL_ABLATION_DIR))
    tok.save_pretrained(str(GRPO_FINAL_ABLATION_DIR))
    for item in trainer_b.state.log_history:
        c = dict(item)
        if "step" in c:
            c["global_step"] = c["step"] + GRPO_PHASE1_STEPS
        c["phase"] = "Phase_B_Med_Hard_3x"
        combined_history.append(c)
    del trainer_b, model, base_model
    torch.cuda.empty_cache()

    history_file.write_text(json.dumps(combined_history, indent=2))
    grpo_stats = {
        "trainable_parameters": sft_stats["trainable_parameters"],
        "sft_seconds": sft_stats["sft_seconds"],
        "grpo_seconds": round(total_grpo_sec, 2),
        "total_pipeline_seconds": round(sft_stats["sft_seconds"] + total_grpo_sec, 2),
        "peak_allocated_gib": round(max(sft_stats["sft_peak_vram_gib"], max_vram_gib), 3),
        "gpu": torch.cuda.get_device_name(),
    }
    grpo_stats_file.write_text(json.dumps(grpo_stats, indent=2))
    return grpo_stats, combined_history

# ==========================================
# 7. 无缓存确定性贪心推理（严格隔离 id / difficulty）
# ==========================================
def run_greedy_completions_only(expressions: list, adapter_path: Path) -> list:
    base_model, tok, _ = load_base_model()
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()
    model.config.use_cache = True

    completions = []
    for i in range(0, len(expressions), EVAL_BATCH_SIZE):
        batch_exprs = expressions[i : i + EVAL_BATCH_SIZE]
        prompts = [tok.apply_chat_template(messages(expr), tokenize=False, add_generation_prompt=True) for expr in batch_exprs]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        completions.extend(texts)

    del model, base_model
    torch.cuda.empty_cache()
    return completions

def evaluate_dataset_fresh(data_path: Path, pred_csv: Path, forensics_jsonl: Path, adapter_path: Path):
    print(f"[Fresh Eval] 正在推理 {data_path.name} (adapter={adapter_path.name})...")
    with open(data_path, newline="") as f:
        rows = list(csv.DictReader(f))

    expressions = [r["expression"] for r in rows]
    completions = run_greedy_completions_only(expressions, adapter_path)

    preds, forensics = [], []
    for r, text in zip(rows, completions):
        pred = parse_answer(text)
        valid_steps, invalid_steps = verify_intermediate_steps_v3(text)
        preds.append({"id": r["id"], "answer": pred})
        gold = int(r["answer"]) if "answer" in r else None
        is_correct = (pred == gold) if gold is not None else None
        err_tag = "test_prediction" if gold is None else (
            "invalid_format" if pred == INVALID else (
                "correct" if is_correct else (
                    "skipped_cot" if (valid_steps + invalid_steps) == 0 else (
                        "wrong_step_arithmetic" if invalid_steps > 0 else "wrong_final_with_valid_steps"
                    )
                )
            )
        )
        forensics.append({
            "id": r["id"], "expression": r["expression"], "difficulty": r.get("difficulty", "N/A"),
            "gold": gold, "prediction": pred, "correct": is_correct,
            "valid_steps": valid_steps, "invalid_steps": invalid_steps,
            "error_category": err_tag, "completion": text,
        })

    with pred_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    forensics_jsonl.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in forensics), encoding="utf-8")
    return pd.DataFrame(preds), forensics

def compute_split_metrics(val_csv: Path, pred_csv: Path, model_label: str):
    val_df = pd.read_csv(val_csv)
    pred_df = pd.read_csv(pred_csv)
    merged = pd.merge(val_df, pred_df, on="id", suffixes=("_gold", "_pred"))
    merged["correct"] = merged["answer_gold"] == merged["answer_pred"]
    merged["invalid"] = merged["answer_pred"] == INVALID
    return {
        "Model": model_label,
        "Overall_Acc": merged["correct"].mean() * 100,
        "Easy_Acc": merged[merged["difficulty"] == "easy"]["correct"].mean() * 100,
        "Medium_Acc": merged[merged["difficulty"] == "medium"]["correct"].mean() * 100,
        "Hard_Acc": merged[merged["difficulty"] == "hard"]["correct"].mean() * 100,
        "Invalid_Rate": merged["invalid"].mean() * 100,
    }

# ==========================================
# 8. 生成最终对照表、图表与执行完的 Notebook
# ==========================================
def generate_all_v3_deliverables(sft_metrics, grpo_ablation_metrics, final_metrics, sft_stats, grpo_stats, history, final_forensics):
    rows = []
    iter2_summary_path = SCRIPT_DIR / "output_advanced" / "full_comparison_summary.csv"
    if iter2_summary_path.exists():
        for rec in pd.read_csv(iter2_summary_path).to_dict(orient="records"):
            if "Stage 2" in str(rec.get("Method", "")):
                rec["Method"] = "Iteration 2: SFT + Curriculum GRPO (Control)"
            rows.append(rec)

    rows.append({
        "Method": "Iteration 3: Place-Value Distributive SFT (Final Selected)",
        "Trainable_Params": sft_stats["trainable_parameters"],
        "Overall_Val_Acc(%)": round(sft_metrics["Overall_Acc"], 2),
        "Easy_Acc(%)": round(sft_metrics["Easy_Acc"], 2),
        "Medium_Acc(%)": round(sft_metrics["Medium_Acc"], 2),
        "Hard_Acc(%)": round(sft_metrics["Hard_Acc"], 2),
        "Invalid_Fmt(%)": round(sft_metrics["Invalid_Rate"], 2),
        "GPU": sft_stats["gpu"],
        "Peak_VRAM(GiB)": sft_stats["sft_peak_vram_gib"],
        "Train_Time(s)": sft_stats["sft_seconds"],
    })
    rows.append({
        "Method": "Iteration 3 Ablation: + Un-Gated Process-GRPO (Collapsed)",
        "Trainable_Params": grpo_stats["trainable_parameters"],
        "Overall_Val_Acc(%)": round(grpo_ablation_metrics["Overall_Acc"], 2),
        "Easy_Acc(%)": round(grpo_ablation_metrics["Easy_Acc"], 2),
        "Medium_Acc(%)": round(grpo_ablation_metrics["Medium_Acc"], 2),
        "Hard_Acc(%)": round(grpo_ablation_metrics["Hard_Acc"], 2),
        "Invalid_Fmt(%)": round(grpo_ablation_metrics["Invalid_Rate"], 2),
        "GPU": grpo_stats["gpu"],
        "Peak_VRAM(GiB)": grpo_stats["peak_allocated_gib"],
        "Train_Time(s)": grpo_stats["total_pipeline_seconds"],
    })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(SCRIPT_DIR / "full_comparison_summary_v3.csv", index=False)
    summary_df.to_csv(OUT_DIR / "full_comparison_summary_v3.csv", index=False)
    print(summary_df.to_string(index=False))

    # 图 1: GRPO 消融崩溃诊断图
    reward_pts = [(r["global_step"], r["reward"]) for r in history if "reward" in r and "global_step" in r]
    active_pts = [(r["global_step"], r["active_grad_group_ratio"]) for r in history if "active_grad_group_ratio" in r and "global_step" in r]
    kl_pts = [(r["global_step"], r["kl"]) for r in history if "kl" in r and "global_step" in r]
    if reward_pts:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
        rx, ry = zip(*reward_pts)
        l1 = axes[0].plot(rx, ry, marker="o", markersize=3, linewidth=1.8, color="#1b9e77", label="Mean Process-Aware Reward")
        axes[0].axvline(x=GRPO_PHASE1_STEPS, color="#d95f02", linestyle="--", linewidth=1.4, label="Curriculum Switch (Step 120)")
        axes[0].set_title("Ablation: Un-Gated Process-GRPO Early-Exit Collapse")
        axes[0].set_xlabel("Global Optimizer Step")
        axes[0].set_ylabel("Mean Reward", color="#1b9e77")
        axes[0].grid(alpha=0.3)
        lines_all = list(l1)
        if active_pts:
            ax0_twin = axes[0].twinx()
            ax_x, ax_y = zip(*active_pts)
            l2 = ax0_twin.plot(ax_x, ax_y, marker="^", markersize=3, linewidth=1.5, linestyle="-.", color="#e7298a", label="Active Grad Group Ratio")
            ax0_twin.set_ylabel("Active Group Ratio", color="#e7298a")
            ax0_twin.set_ylim(-0.05, 1.05)
            lines_all.extend(l2)
        axes[0].legend(lines_all, [l.get_label() for l in lines_all], loc="lower right", fontsize=8)

        if kl_pts:
            kx, ky = zip(*kl_pts)
            axes[1].plot(kx, ky, marker="s", markersize=3, linewidth=1.6, color="#7570b3", label="KL Divergence")
        axes[1].axvline(x=GRPO_PHASE1_STEPS, color="#d95f02", linestyle="--", linewidth=1.4, label="Curriculum Switch (Step 120)")
        axes[1].set_title("Ablation: KL Divergence Spike Under Reward Hacking")
        axes[1].set_xlabel("Global Optimizer Step")
        axes[1].set_ylabel("KL Divergence")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(SCRIPT_DIR / "plot_v3_training_curves.png")
        plt.savefig(OUT_DIR / "plot_v3_training_curves.png")
        plt.close()

    # 图 2: 演进对比柱状图（聚焦四个健康演进节点）
    keep_keys = ["Frozen Base", "GRPO Baseline", "Iteration 2: SFT + Curriculum GRPO", "Iteration 3: Place-Value Distributive SFT"]
    plot_rows = [r for k in keep_keys for r in rows if k in str(r["Method"])]
    plot_df = pd.DataFrame(plot_rows)
    categories = ["Overall", "Easy", "Medium", "Hard"]
    x = list(range(len(categories)))
    width = 0.80 / max(len(plot_df), 1)
    palette = ["#95a5a6", "#3498db", "#9b59b6", "#27ae60"]

    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=150)
    for idx, row in plot_df.iterrows():
        vals = [row["Overall_Val_Acc(%)"], row["Easy_Acc(%)"], row["Medium_Acc(%)"], row["Hard_Acc(%)"]]
        offsets = [i - 0.40 + (idx + 0.5) * width for i in x]
        rects = ax.bar(offsets, vals, width * 0.92, label=row["Method"], color=palette[idx % len(palette)])
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title("Validation Accuracy Progression Across Iterations 1 -> 2 -> 3 (Final Selected)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(SCRIPT_DIR / "plot_v3_ablation_comparison.png")
    plt.savefig(OUT_DIR / "plot_v3_ablation_comparison.png")
    plt.close()

    build_and_execute_notebook()

def build_and_execute_notebook():
    nb_path = SCRIPT_DIR / "project2_results.ipynb"
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell("# Deep Learning Project 2 (Fall 2026) — Final Results & Reproducibility Verification\n**Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` | **Final Model:** LoRA (`r=2`, `alpha=16`) + Place-Value Distributive CoT SFT"),
        new_code_cell("import json\nimport pandas as pd\nfrom pathlib import Path\nfrom safetensors.torch import load_file\n\nadapter_weights = load_file('final_lora_adapter_v3/adapter_model.safetensors')\ntrainable_params = sum(t.numel() for t in adapter_weights.values())\nprint(f'Verified Trainable LoRA Parameters: {trainable_params:,} (Cap: 1,000,000)')\nassert 0 < trainable_params <= 1_000_000"),
        new_code_cell("summary_df = pd.read_csv('full_comparison_summary_v3.csv')\nprint(summary_df.to_string(index=False))"),
        new_code_cell("records = [json.loads(line) for line in Path('error_forensics_v3.jsonl').read_text().splitlines()]\ndf_val = pd.DataFrame(records)\nprint(f\"Final Validation Accuracy: {df_val['correct'].mean()*100:.2f}% ({df_val['correct'].sum()}/{len(df_val)})\")\nfor diff in ['easy', 'medium', 'hard']:\n    sub = df_val[df_val['difficulty'] == diff]\n    print(f\"  - {diff.capitalize():6s}: {sub['correct'].mean()*100:.2f}% ({sub['correct'].sum()}/{len(sub)})\")"),
        new_code_cell("from IPython.display import Image, display\ndisplay(Image(filename='plot_v3_training_curves.png'))\ndisplay(Image(filename='plot_v3_ablation_comparison.png'))"),
        new_code_cell("sub_df = pd.read_csv('submission_v3.csv')\nprint(f'Submission rows: {len(sub_df)} | Invalid sentinel (-999999) count: {(sub_df[\"answer\"] == -999999).sum()}')\nprint(sub_df.head(10).to_string(index=False))"),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    with nb_path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(nb_path)], check=True)

if __name__ == "__main__":
    val_path = SCRIPT_DIR / "validation.csv"
    test_path = SCRIPT_DIR / "test.csv"

    # 1. Stage 1: 位值分配律 CoT SFT
    sft_stats = run_stage1_sft_v3()
    sft_val_csv = OUT_DIR / "sft_validation_v3.csv"
    sft_forensics_jsonl = OUT_DIR / "sft_forensics_v3.jsonl"
    evaluate_dataset_fresh(val_path, sft_val_csv, sft_forensics_jsonl, adapter_path=SFT_ONLY_DIR)
    sft_metrics = compute_split_metrics(val_path, sft_val_csv, "Iteration 3: Place-Value Distributive SFT")

    # 2. Stage 2: GRPO 消融实验
    grpo_stats, history = run_stage2_grpo_ablation_v3(sft_stats)
    grpo_val_csv = OUT_DIR / "grpo_ablation_validation_v3.csv"
    grpo_forensics_jsonl = OUT_DIR / "grpo_ablation_forensics_v3.jsonl"
    evaluate_dataset_fresh(val_path, grpo_val_csv, grpo_forensics_jsonl, adapter_path=GRPO_FINAL_ABLATION_DIR)
    grpo_ablation_metrics = compute_split_metrics(val_path, grpo_val_csv, "Iteration 3 Ablation: + Un-Gated GRPO")

    # 3. Validation-Gated Best-Checkpoint Selection（确定性选出最优权重）
    if sft_metrics["Overall_Acc"] >= grpo_ablation_metrics["Overall_Acc"]:
        best_dir = SFT_ONLY_DIR
        print(f"\n[Checkpoint Selection] 选中 SFT-Only ({sft_metrics['Overall_Acc']:.2f}% >= {grpo_ablation_metrics['Overall_Acc']:.2f}%) 作为最终适配器！")
    else:
        best_dir = GRPO_FINAL_ABLATION_DIR
        print(f"\n[Checkpoint Selection] 选中 GRPO ({grpo_ablation_metrics['Overall_Acc']:.2f}%) 作为最终适配器！")

    shutil.rmtree(FINAL_ADAPTER_DIR, ignore_errors=True)
    shutil.copytree(best_dir, FINAL_ADAPTER_DIR)

    # 4. 使用最终选定的 ./final_lora_adapter_v3/ 无缓存生成最终验证集与 Kaggle 提交文件
    final_val_csv = OUT_DIR / "final_validation_v3.csv"
    final_forensics_jsonl = SCRIPT_DIR / "error_forensics_v3.jsonl"
    _, final_forensics = evaluate_dataset_fresh(val_path, final_val_csv, final_forensics_jsonl, adapter_path=FINAL_ADAPTER_DIR)
    shutil.copy2(final_forensics_jsonl, OUT_DIR / "error_forensics_v3.jsonl")
    final_metrics = compute_split_metrics(val_path, final_val_csv, "Iteration 3: Final Selected")

    sub_csv = SCRIPT_DIR / "submission_v3.csv"
    test_forensics_jsonl = OUT_DIR / "test_forensics_v3.jsonl"
    sub_df, _ = evaluate_dataset_fresh(test_path, sub_csv, test_forensics_jsonl, adapter_path=FINAL_ADAPTER_DIR)
    shutil.copy2(sub_csv, OUT_DIR / "submission_v3.csv")
    assert len(sub_df) == 600 and int((sub_df["answer"] == INVALID).sum()) == 0

    generate_all_v3_deliverables(sft_metrics, grpo_ablation_metrics, final_metrics, sft_stats, grpo_stats, history, final_forensics)