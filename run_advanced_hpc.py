"""
NYU HPC Ready - Project 2 Advanced Pipeline
Architecture:
  1. LoRA Capacity Reallocation: Attention + FFN (q, v, gate, up, down) with r=2 (964,608 params <= 1M cap)
  2. Stage 1 - SFT Warm-Start: Programmatic AST CoT trace synthesis on train.csv (2 epochs) -> logs SFT-only metrics
  3. Stage 2 - Curriculum Process-Aware GRPO:
     - Phase A (Steps 1-180): Easy & Medium curriculum
     - Phase B (Steps 181-540): Medium & Hard (2x oversampled) curriculum
     - Process-Aware Dense Reward: Verifies intermediate arithmetic steps (a op b = c) + penalizes CoT-skipping on multi-op questions
     - G=8 generations, temperature=1.05, cosine LR (6e-5), max_completion_length=112
  4. Strict Competition Compliance at Inference: Official prompt, official parser, greedy decoding (max_new_tokens=128)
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

# 确保工作目录与路径正确
SCRIPT_DIR = Path(__file__).resolve().parent
os.chdir(SCRIPT_DIR)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ==========================================
# 0. 自动生成官方 reward.py（若缺失）并对齐依赖
# ==========================================
REWARD_PY_CODE = '''"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\\s*FINAL\\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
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
        print(f"[Env Check] 正在自动安装/对齐依赖: {to_install}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
    print("[Env Check] 所有依赖已就绪。\n")

ensure_dependencies()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# 严格使用官方 Prompt 模板与 Answer Parser
from reward import INVALID, messages, parse_answer

# ==========================================
# 1. 核心超参数配置
# ==========================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000
SEED = 42

# LoRA 配置：扩展至 Attention + FFN，r=2 -> 964,608 可训练参数 (<= 1M cap)
LORA_R = 2
LORA_ALPHA = 16
LORA_TARGETS = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]

# Stage 1: SFT Warm-Start 超参数
SFT_EPOCHS = 2
SFT_BATCH_SIZE = 8
SFT_GRAD_ACCUM = 2
SFT_LR = 1.5e-4

# Stage 2: 难度课程 GRPO 超参数
GRPO_PHASE1_STEPS = 180   # Easy + Medium 课程
GRPO_PHASE2_STEPS = 360   # Medium + Hard (2x 重采样) 课程
GRPO_TOTAL_STEPS = GRPO_PHASE1_STEPS + GRPO_PHASE2_STEPS  # 540 steps
GRPO_NUM_GENERATIONS = 8
GRPO_TEMPERATURE = 1.05
GRPO_LR = 6e-5
GRPO_BETA = 0.015
GRPO_MAX_COMPLETION_LEN = 112

# 推理配置（严格遵守规则：<=128 tokens，单次贪心解码）
EVAL_MAX_NEW_TOKENS = 128
EVAL_BATCH_SIZE = 16

# 目录结构
OUT_DIR = SCRIPT_DIR / "output_advanced"
SFT_ADAPTER_DIR = OUT_DIR / "sft_adapter"
GRPO_CKPT_DIR = OUT_DIR / "grpo_checkpoints"
FINAL_ADAPTER_DIR = OUT_DIR / "final_adapter"
for d in (OUT_DIR, SFT_ADAPTER_DIR, GRPO_CKPT_DIR, FINAL_ADAPTER_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. 程序化 CoT 合成器 (仅用于训练集 SFT Warm-Start)
# ==========================================
_OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
}

def synthesize_cot_trace(expr: str, expected_answer: int) -> str:
    """
    通过 Python AST 按标准运算优先级逐步拆解算术表达式，
    生成形如:
      66 - 41 = 25
      25 * 5 = 125
      FINAL: 125
    的紧凑标准 CoT 监督目标。
    """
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
            steps.append(f"{left_val} {sym} {right_val} = {res}")
            return res
        raise ValueError(f"Unsupported AST node in {expr}")

    final_val = eval_node(ast.parse(expr.strip(), mode="eval"))
    assert final_val == int(expected_answer), f"AST mismatch: {expr} -> {final_val} != {expected_answer}"
    steps.append(f"FINAL: {final_val}")
    return "\n".join(steps)

# ==========================================
# 3. 过程感知稠密奖励函数 (Process-Aware Dense Reward)
# ==========================================
STEP_EQ_PATTERN = re.compile(r"([+-]?\d+)\s*([+\-*])\s*([+-]?\d+)\s*=\s*([+-]?\d+)")

def verify_intermediate_steps(text: str):
    """
    提取推理过程中的所有 'a op b = c' 等式并验证算术正确性。
    返回: (合法等式数量, 错误等式数量)
    """
    lines = text.strip().splitlines()
    body = "\n".join(lines[:-1]) if len(lines) > 1 else ""
    matches = STEP_EQ_PATTERN.findall(body)
    valid_cnt, invalid_cnt = 0, 0
    for a_s, op_s, b_s, c_s in matches:
        a, b, c = int(a_s), int(b_s), int(c_s)
        expected = (a + b) if op_s == "+" else (a - b) if op_s == "-" else (a * b)
        if expected == c:
            valid_cnt += 1
        else:
            invalid_cnt += 1
    return valid_cnt, invalid_cnt

def process_aware_reward(completions, answer, difficulty=None, **kwargs):
    """
    复合奖励设计:
      1) 终值与格式基础分: 正确 +1.0 | 格式合法但算错 +0.1 | 格式非法 0.0
      2) 过程感知稠密奖励:
         - 每个算术合法的中间步骤给予 +0.12（上限 +0.25）
         - 每个算术错误的中间步骤惩罚 -0.10（下限 -0.20）
         - 防止偷懒捷径: 若为 medium/hard 复合题却跳过中间步骤（valid_cnt == 0），施加 -0.15 惩罚
    """
    texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    diffs = difficulty if difficulty is not None else ["medium"] * len(texts)
    rewards = []

    for t, gold_a, diff in zip(texts, answer, diffs):
        pred = parse_answer(t)
        valid_steps, wrong_steps = verify_intermediate_steps(t)

        if pred == int(gold_a):
            r = 1.0
        elif pred != INVALID:
            r = 0.1
        else:
            r = 0.0

        r += min(0.25, 0.12 * valid_steps)
        r -= min(0.20, 0.10 * wrong_steps)

        if diff in ("medium", "hard") and valid_steps == 0 and pred != INVALID:
            r -= 0.15

        rewards.append(float(r))
    return rewards

# ==========================================
# 4. 模型与 LoRA 构建辅助函数
# ==========================================
def load_base_model():
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU。")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    return model, tok, bf16

def build_lora_model(base_model):
    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[LoRA Config] r={LORA_R}, alpha={LORA_ALPHA}, targets={LORA_TARGETS}")
    print(f"[LoRA Params] Trainable parameters: {n_params:,} / {PARAM_CAP:,} cap")
    assert 0 < n_params <= PARAM_CAP, f"可训练参数超标: {n_params} > {PARAM_CAP}"
    return model, n_params

# ==========================================
# 5. Stage 1: SFT Warm-Start 训练 (合成 CoT)
# ==========================================
def run_stage1_sft():
    sft_stats_file = OUT_DIR / "sft_stats.json"
    if (SFT_ADAPTER_DIR / "adapter_model.safetensors").exists() and sft_stats_file.exists():
        print(f"[Skip Stage 1] 检测到已完成的 SFT Warm-Start Adapter: {SFT_ADAPTER_DIR}\n")
        return json.loads(sft_stats_file.read_text())

    print("=" * 70)
    print("STAGE 1: SFT Warm-Start (Synthesized Step-by-Step CoT)")
    print("=" * 70)
    set_seed(SEED)
    base_model, tok, bf16 = load_base_model()
    tok.padding_side = "right"
    model, n_params = build_lora_model(base_model)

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
        attention_mask = full_enc["attention_mask"]

        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
        labels = labels[: len(input_ids)]
        sft_records.append(
            {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        )

    print(f"[Stage 1] 已合成 {len(sft_records)} 条标准 CoT 样本。样例:\n{synthesize_cot_trace(rows[0]['expression'], int(rows[0]['answer']))}\n")
    sft_ds = Dataset.from_list(sft_records)

    def sft_collator(features):
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [tok.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    sft_args = TrainingArguments(
        output_dir=str(OUT_DIR / "sft_tmp"),
        num_train_epochs=SFT_EPOCHS,
        per_device_train_batch_size=SFT_BATCH_SIZE,
        gradient_accumulation_steps=SFT_GRAD_ACCUM,
        learning_rate=SFT_LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=bf16,
        fp16=not bf16,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=sft_args,
        train_dataset=sft_ds,
        data_collator=sft_collator,
    )

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    elapsed = time.monotonic() - t0
    peak_mem = torch.cuda.max_memory_allocated() / (2**30)

    tok.padding_side = "left"
    trainer.save_model(str(SFT_ADAPTER_DIR))
    tok.save_pretrained(str(SFT_ADAPTER_DIR))

    sft_stats = {
        "trainable_parameters": n_params,
        "sft_epochs": SFT_EPOCHS,
        "sft_seconds": round(elapsed, 2),
        "sft_peak_vram_gib": round(peak_mem, 3),
        "gpu": torch.cuda.get_device_name(),
    }
    sft_stats_file.write_text(json.dumps(sft_stats, indent=2))
    shutil.rmtree(OUT_DIR / "sft_tmp", ignore_errors=True)

    del trainer, model, base_model
    torch.cuda.empty_cache()
    print(f"[Stage 1] SFT Warm-Start 完成！耗时: {elapsed:.1f}s | 峰值显存: {peak_mem:.2f} GiB\n")
    return sft_stats

# ==========================================
# 6. Stage 2: 难度课程 + 过程感知 GRPO
# ==========================================
def find_latest_ckpt(ckpt_dir: Path):
    ckpts = sorted(
        ckpt_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    for c in reversed(ckpts):
        if (c / "trainer_state.json").exists() and (c / "adapter_model.safetensors").exists():
            return str(c)
        shutil.rmtree(c, ignore_errors=True)
    return None

def build_curriculum_dataset(rows, phase: str):
    """
    Phase A: Easy + Medium (巩固运算优先级与规范格式)
    Phase B: Medium + Hard (Hard 题 2 倍过采样，集中攻克多步复杂运算)
    """
    selected = []
    if phase == "phase_a":
        for r in rows:
            if r["difficulty"] in ("easy", "medium"):
                selected.append(r)
    else:
        for r in rows:
            if r["difficulty"] == "medium":
                selected.append(r)
            elif r["difficulty"] == "hard":
                selected.append(r)
                selected.append(r)
    return Dataset.from_list(
        [
            {
                "prompt": messages(r["expression"]),
                "answer": int(r["answer"]),
                "difficulty": r["difficulty"],
            }
            for r in selected
        ]
    )

def run_stage2_curriculum_grpo(sft_stats):
    grpo_stats_file = OUT_DIR / "grpo_stats.json"
    history_file = OUT_DIR / "grpo_history.json"

    if (FINAL_ADAPTER_DIR / "adapter_model.safetensors").exists() and grpo_stats_file.exists():
        print(f"[Skip Stage 2] 检测到已完成的最终 GRPO Adapter: {FINAL_ADAPTER_DIR}\n")
        return json.loads(grpo_stats_file.read_text()), json.loads(history_file.read_text())

    print("=" * 70)
    print("STAGE 2: Curriculum Process-Aware GRPO (Phase A: Easy/Med -> Phase B: Med/Hard)")
    print("=" * 70)
    set_seed(SEED)

    with open(SCRIPT_DIR / "train.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    combined_history = []
    total_grpo_sec = 0.0
    max_vram_gib = 0.0

    # --- Phase A: Easy + Medium (180 steps) ---
    phase_a_done = OUT_DIR / "phase_a.done"
    phase_a_dir = OUT_DIR / "phase_a_adapter"
    if not phase_a_done.exists():
        print("\n[Phase A] 启动课程第一阶段 (Easy + Medium, 180 steps)...")
        base_model, tok, bf16 = load_base_model()
        model = PeftModel.from_pretrained(base_model, str(SFT_ADAPTER_DIR), is_trainable=True)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()

        ds_a = build_curriculum_dataset(rows, "phase_a")
        ckpt_a = GRPO_CKPT_DIR / "phase_a"
        ckpt_a.mkdir(parents=True, exist_ok=True)

        cfg_a = GRPOConfig(
            output_dir=str(ckpt_a),
            max_steps=GRPO_PHASE1_STEPS,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_generations=GRPO_NUM_GENERATIONS,
            max_prompt_length=128,
            max_completion_length=GRPO_MAX_COMPLETION_LEN,
            learning_rate=GRPO_LR,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            temperature=GRPO_TEMPERATURE,
            top_p=1.0,
            top_k=None,
            beta=GRPO_BETA,
            loss_type="grpo",
            num_iterations=1,
            fp16=not bf16,
            bf16=bf16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            use_vllm=False,
            logging_steps=10,
            save_strategy="steps",
            save_steps=45,
            save_total_limit=2,
            report_to="none",
            remove_unused_columns=False,
            seed=SEED,
        )

        trainer_a = GRPOTrainer(
            model=model,
            args=cfg_a,
            processing_class=tok,
            reward_funcs=process_aware_reward,
            train_dataset=ds_a,
        )
        resume_a = find_latest_ckpt(ckpt_a)
        if resume_a:
            print(f"[Resume Phase A] 从检查点恢复: {resume_a}")

        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        trainer_a.train(resume_from_checkpoint=resume_a)
        total_grpo_sec += time.monotonic() - t0
        max_vram_gib = max(max_vram_gib, torch.cuda.max_memory_allocated() / (2**30))

        trainer_a.save_model(str(phase_a_dir))
        tok.save_pretrained(str(phase_a_dir))
        for item in trainer_a.state.log_history:
            item_copy = dict(item)
            item_copy["phase"] = "Phase_A_Easy_Med"
            combined_history.append(item_copy)

        (OUT_DIR / "phase_a_history.json").write_text(json.dumps(combined_history, indent=2))
        phase_a_done.write_text(json.dumps({"sec": total_grpo_sec, "vram": max_vram_gib}))
        del trainer_a, model, base_model
        torch.cuda.empty_cache()
    else:
        print("[Skip Phase A] Phase A 已完成，直接加载衔接至 Phase B...")
        meta_a = json.loads(phase_a_done.read_text())
        total_grpo_sec += meta_a["sec"]
        max_vram_gib = max(max_vram_gib, meta_a["vram"])
        if (OUT_DIR / "phase_a_history.json").exists():
            combined_history.extend(json.loads((OUT_DIR / "phase_a_history.json").read_text()))

    # --- Phase B: Medium + Hard 2x (360 steps) ---
    print("\n[Phase B] 启动课程第二阶段 (Medium + Hard 2x 重采样, 360 steps)...")
    base_model, tok, bf16 = load_base_model()
    model = PeftModel.from_pretrained(base_model, str(phase_a_dir), is_trainable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    ds_b = build_curriculum_dataset(rows, "phase_b")
    ckpt_b = GRPO_CKPT_DIR / "phase_b"
    ckpt_b.mkdir(parents=True, exist_ok=True)

    cfg_b = GRPOConfig(
        output_dir=str(ckpt_b),
        max_steps=GRPO_PHASE2_STEPS,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=GRPO_NUM_GENERATIONS,
        max_prompt_length=128,
        max_completion_length=GRPO_MAX_COMPLETION_LEN,
        learning_rate=GRPO_LR * 0.7,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        temperature=GRPO_TEMPERATURE,
        top_p=1.0,
        top_k=None,
        beta=GRPO_BETA,
        loss_type="grpo",
        num_iterations=1,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=10,
        save_strategy="steps",
        save_steps=45,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        seed=SEED + 1,
    )

    trainer_b = GRPOTrainer(
        model=model,
        args=cfg_b,
        processing_class=tok,
        reward_funcs=process_aware_reward,
        train_dataset=ds_b,
    )
    resume_b = find_latest_ckpt(ckpt_b)
    if resume_b:
        print(f"[Resume Phase B] 从检查点恢复: {resume_b}")

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer_b.train(resume_from_checkpoint=resume_b)
    total_grpo_sec += time.monotonic() - t0
    max_vram_gib = max(max_vram_gib, torch.cuda.max_memory_allocated() / (2**30))

    trainer_b.save_model(str(FINAL_ADAPTER_DIR))
    tok.save_pretrained(str(FINAL_ADAPTER_DIR))

    for item in trainer_b.state.log_history:
        item_copy = dict(item)
        if "step" in item_copy:
            item_copy["global_step"] = item_copy["step"] + GRPO_PHASE1_STEPS
        item_copy["phase"] = "Phase_B_Med_Hard"
        combined_history.append(item_copy)

    for item in combined_history:
        if "step" in item and "global_step" not in item:
            item["global_step"] = item["step"]

    history_file.write_text(json.dumps(combined_history, indent=2))

    grpo_stats = {
        "trainable_parameters": sft_stats["trainable_parameters"],
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "target_modules": LORA_TARGETS,
        "sft_epochs": SFT_EPOCHS,
        "grpo_total_steps": GRPO_TOTAL_STEPS,
        "num_generations": GRPO_NUM_GENERATIONS,
        "temperature": GRPO_TEMPERATURE,
        "max_completion_length": GRPO_MAX_COMPLETION_LEN,
        "sft_seconds": sft_stats["sft_seconds"],
        "grpo_seconds": round(total_grpo_sec, 2),
        "total_pipeline_seconds": round(sft_stats["sft_seconds"] + total_grpo_sec, 2),
        "peak_allocated_gib": round(max(sft_stats["sft_peak_vram_gib"], max_vram_gib), 3),
        "gpu": torch.cuda.get_device_name(),
        "seed": SEED,
    }
    grpo_stats_file.write_text(json.dumps(grpo_stats, indent=2))

    del trainer_b, model, base_model
    torch.cuda.empty_cache()
    print(f"[Stage 2] Curriculum Process-Aware GRPO 完成！总耗时: {grpo_stats['total_pipeline_seconds']}s\n")
    return grpo_stats, combined_history

# ==========================================
# 7. 严格合规的确定性贪心推理与评估
# ==========================================
def run_strict_inference(data_path: Path, output_csv: Path, adapter_path: Path):
    if output_csv.exists() and output_csv.with_suffix(".jsonl").exists():
        print(f"[Skip Eval] 检测到已有预测结果 {output_csv}，跳过重复推理。")
        return pd.read_csv(output_csv)

    print(f"[Predict] 正在运行确定性贪心评估: {data_path} (adapter={adapter_path.name})...")
    t0 = time.monotonic()
    base_model, tok, _ = load_base_model()
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()
    model.config.use_cache = True

    with open(data_path, newline="") as f:
        rows = list(csv.DictReader(f))

    preds, traces = [], []
    for i in range(0, len(rows), EVAL_BATCH_SIZE):
        batch = rows[i : i + EVAL_BATCH_SIZE]
        prompts = [
            tok.apply_chat_template(
                messages(r["expression"]), tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        inputs = tok(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        texts = tok.batch_decode(
            ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for r, t in zip(batch, texts):
            pred = parse_answer(t)
            preds.append({"id": r["id"], "answer": pred})
            traces.append(
                {
                    "id": r["id"],
                    "expression": r["expression"],
                    "difficulty": r.get("difficulty", "N/A"),
                    "gold": int(r["answer"]) if "answer" in r else None,
                    "prediction": pred,
                    "completion": t,
                }
            )

    with output_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    output_csv.with_suffix(".jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces)
    )

    del model, base_model
    torch.cuda.empty_cache()
    print(f"[Predict] 完成 -> {output_csv} (耗时: {time.monotonic() - t0:.1f}s)\n")
    return pd.DataFrame(preds)

def compute_metrics(val_csv: Path, pred_csv: Path, model_label: str):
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
# 8. 生成完整报告汇总表、典型案例与对比图表
# ==========================================
def generate_all_report_artifacts(sft_metrics, final_metrics, sft_stats, grpo_stats, history):
    rows = []
    base_summary_path = SCRIPT_DIR / "output_baseline" / "baseline_summary_table.csv"
    if base_summary_path.exists():
        prev_df = pd.read_csv(base_summary_path)
        rows.extend(prev_df.to_dict(orient="records"))

    rows.append(
        {
            "Method": f"Stage 1: SFT Warm-Start Only (r={LORA_R}, Attn+FFN)",
            "Trainable_Params": sft_stats["trainable_parameters"],
            "Overall_Val_Acc(%)": round(sft_metrics["Overall_Acc"], 2),
            "Easy_Acc(%)": round(sft_metrics["Easy_Acc"], 2),
            "Medium_Acc(%)": round(sft_metrics["Medium_Acc"], 2),
            "Hard_Acc(%)": round(sft_metrics["Hard_Acc"], 2),
            "Invalid_Fmt(%)": round(sft_metrics["Invalid_Rate"], 2),
            "GPU": sft_stats["gpu"],
            "Peak_VRAM(GiB)": sft_stats["sft_peak_vram_gib"],
            "Train_Time(s)": sft_stats["sft_seconds"],
        }
    )
    rows.append(
        {
            "Method": f"Stage 2: SFT + Curriculum Process-GRPO (540 steps)",
            "Trainable_Params": grpo_stats["trainable_parameters"],
            "Overall_Val_Acc(%)": round(final_metrics["Overall_Acc"], 2),
            "Easy_Acc(%)": round(final_metrics["Easy_Acc"], 2),
            "Medium_Acc(%)": round(final_metrics["Medium_Acc"], 2),
            "Hard_Acc(%)": round(final_metrics["Hard_Acc"], 2),
            "Invalid_Fmt(%)": round(final_metrics["Invalid_Rate"], 2),
            "GPU": grpo_stats["gpu"],
            "Peak_VRAM(GiB)": grpo_stats["peak_allocated_gib"],
            "Train_Time(s)": grpo_stats["total_pipeline_seconds"],
        }
    )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT_DIR / "full_comparison_summary.csv", index=False)

    print("=" * 95)
    print("PROJECT 2 FULL ABLATION & FINAL RESULTS TABLE (FOR REPORT)")
    print("=" * 95)
    print(summary_df.to_string(index=False))
    print("=" * 95 + "\n")

    log_df = pd.DataFrame([r for r in history if "global_step" in r])
    if not log_df.empty:
        log_df.to_csv(OUT_DIR / "advanced_grpo_log.csv", index=False)

    reward_pts = [(r["global_step"], r["reward"]) for r in history if "reward" in r and "global_step" in r]
    kl_pts = [(r["global_step"], r["kl"]) for r in history if "kl" in r and "global_step" in r]
    if reward_pts:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)
        rx, ry = zip(*reward_pts)
        axes[0].plot(rx, ry, marker="o", markersize=3, linewidth=1.8, color="#1b9e77", label="Process-Aware Reward")
        axes[0].axvline(x=GRPO_PHASE1_STEPS, color="#d95f02", linestyle="--", linewidth=1.3, label="Curriculum Switch (Med/Hard)")
        axes[0].set_title("Curriculum GRPO: Mean Process-Aware Reward")
        axes[0].set_xlabel("Global Optimizer Step")
        axes[0].set_ylabel("Mean Reward")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        if kl_pts:
            kx, ky = zip(*kl_pts)
            axes[1].plot(kx, ky, marker="s", markersize=3, linewidth=1.5, color="#7570b3", label="KL Divergence")
            axes[1].axvline(x=GRPO_PHASE1_STEPS, color="#d95f02", linestyle="--", linewidth=1.3, label="Curriculum Switch")
        axes[1].set_title("Curriculum GRPO: KL Divergence Trajectory")
        axes[1].set_xlabel("Global Optimizer Step")
        axes[1].set_ylabel("KL")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(OUT_DIR / "plot_advanced_training_curves.png")
        plt.close()

    categories = ["Overall", "Easy", "Medium", "Hard"]
    x = list(range(len(categories)))
    n_models = len(summary_df)
    width = 0.8 / max(n_models, 1)
    colors = ["#95a5a6", "#3498db", "#f39c12", "#27ae60"]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    for idx, row in summary_df.iterrows():
        vals = [row["Overall_Val_Acc(%)"], row["Easy_Acc(%)"], row["Medium_Acc(%)"], row["Hard_Acc(%)"]]
        offsets = [i - 0.4 + (idx + 0.5) * width for i in x]
        rects = ax.bar(offsets, vals, width * 0.92, label=row["Method"], color=colors[idx % len(colors)])
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title("Validation Accuracy Progression Across Ablations & Difficulty Levels")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "plot_full_ablation_comparison.png")
    plt.close()

    sft_traces = {
        json.loads(line)["id"]: json.loads(line)
        for line in (OUT_DIR / "sft_validation.jsonl").read_text().splitlines()
    }
    final_traces = {
        json.loads(line)["id"]: json.loads(line)
        for line in (OUT_DIR / "final_validation.jsonl").read_text().splitlines()
    }

    wins, fails = [], []
    for qid, fin in final_traces.items():
        sft = sft_traces[qid]
        if (sft["prediction"] != sft["gold"]) and (fin["prediction"] == fin["gold"]) and len(wins) < 3:
            wins.append((sft, fin))
        elif (fin["prediction"] != fin["gold"]) and len(fails) < 3:
            fails.append((sft, fin))

    print("--- Representative Cases: SFT Failed -> Curriculum Process-GRPO Succeeded ---")
    for sft, fin in wins:
        print(f"[ID {fin['id']} | {fin['difficulty']} | Expr: {fin['expression']} | Gold: {fin['gold']}]")
        print(f"  SFT Output   ({sft['prediction']}): {repr(sft['completion'])}")
        print(f"  Final Output ({fin['prediction']}): {repr(fin['completion'])}\n")

    print("--- Representative Remaining Failures (For Error Analysis in Report) ---")
    for sft, fin in fails:
        print(f"[ID {fin['id']} | {fin['difficulty']} | Expr: {fin['expression']} | Gold: {fin['gold']}]")
        print(f"  Final Output ({fin['prediction']}): {repr(fin['completion'])}\n")

    print(f"[All Done] 最终提交文件: {OUT_DIR / 'submission_final.csv'}")
    print(f"[All Done] 最终 LoRA 权重: {FINAL_ADAPTER_DIR}")

# ==========================================
# 主入口
# ==========================================
if __name__ == "__main__":
    val_path = SCRIPT_DIR / "validation.csv"
    test_path = SCRIPT_DIR / "test.csv"

    # 1. Stage 1: SFT Warm-Start & 单独评估 (报告要求单独汇报 SFT-only 结果)
    sft_stats = run_stage1_sft()
    sft_val_csv = OUT_DIR / "sft_validation.csv"
    run_strict_inference(val_path, sft_val_csv, adapter_path=SFT_ADAPTER_DIR)
    sft_metrics = compute_metrics(val_path, sft_val_csv, "SFT Warm-Start Only")

    # 2. Stage 2: 难度课程 + 过程感知 GRPO
    grpo_stats, history = run_stage2_curriculum_grpo(sft_stats)
    final_val_csv = OUT_DIR / "final_validation.csv"
    run_strict_inference(val_path, final_val_csv, adapter_path=FINAL_ADAPTER_DIR)
    final_metrics = compute_metrics(val_path, final_val_csv, "SFT + Curriculum Process-GRPO")

    # 3. 生成最终 Kaggle 提交文件并验证格式
    sub_csv = OUT_DIR / "submission_final.csv"
    sub_df = run_strict_inference(test_path, sub_csv, adapter_path=FINAL_ADAPTER_DIR)
    invalid_cnt = (sub_df["answer"] == INVALID).sum()
    print(f"[Submission Verification] 总行数: {len(sub_df)} (期望 600) | 格式无效(-999999)数: {invalid_cnt}\n")

    # 4. 生成总对照表、曲线图与案例
    generate_all_report_artifacts(sft_metrics, final_metrics, sft_stats, grpo_stats, history)