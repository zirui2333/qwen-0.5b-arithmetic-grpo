"""
NYU HPC Ready - Project 2 Baseline Runner (Frozen Base + Supplied GRPO Baseline)
- 100% faithful to starter baseline.py & reward.py hyperparameters
- Auto dependency check & install
- Checkpoint resuming (every 25 steps) & stage skipping for A100 preemption resilience
- Auto-generates professor-required tables, error analysis samples, and plots
"""

import os
import sys
import csv
import json
import time
import shutil
import subprocess
import importlib.metadata
from pathlib import Path

# ==========================================
# 0. 自动检查并补装依赖库
# ==========================================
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
                print(f"[Env Check] {pkg} 版本为 {installed_ver}，需要 {req_ver}，加入更新队列...")
                to_install.append(f"{pkg}=={req_ver}")
        except importlib.metadata.PackageNotFoundError:
            print(f"[Env Check] 未检测到 {pkg}，加入安装队列...")
            to_install.append(f"{pkg}=={req_ver}" if req_ver else pkg)

    if to_install:
        print(f"[Env Check] 正在自动安装/对齐依赖: {to_install}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
        print("[Env Check] 依赖安装完成！\n")
    else:
        print("[Env Check] 所有依赖库及版本均已就绪。\n")

ensure_dependencies()

import matplotlib
matplotlib.use("Agg")  # 适配 HPC 无图形界面环境
import matplotlib.pyplot as plt
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

# 导入官方提供的 prompt 模板、解析器与奖励函数
from reward import INVALID, arithmetic_reward, messages, parse_answer

# ==========================================
# 1. 全局配置与输出目录 (完全对齐官方 Baseline)
# ==========================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000
SEED = 42

# 官方 Baseline 默认超参数
STEPS = 150
RANK = 8
LORA_ALPHA = 2 * RANK  # 16
LR = 2e-5
MAX_NEW_TOKENS = 64
BATCH_SIZE = 8

OUT_DIR = Path("./output_baseline")
CKPT_DIR = OUT_DIR / "grpo_checkpoints"
ADAPTER_DIR = OUT_DIR / "adapter"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. 验证官方 Parser & Reward 单元测试
# ==========================================
def verify_reward_unit_tests():
    assert parse_answer("Working: 5 + 2 = 7\nFINAL: 7") == 7
    assert parse_answer("FINAL: -12") == -12
    for text in ("7", "FINAL: 7\nFINAL: 8", "FINAL: 7.0", "FINAL: 7\nextra", ""):
        assert parse_answer(text) == INVALID
    assert arithmetic_reward(["FINAL: 7", "FINAL: 8", "7"], [7, 7, 7]) == [1.0, 0.1, 0.0]
    print("[Unit Test] Official parser & reward tests passed.\n")

# ==========================================
# 3. 模型加载与推理评估函数
# ==========================================
def load_base_model():
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA GPU，请确认在 GPU 节点运行。")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    return model, tok, bf16

def run_inference(data_path: Path, output_csv: Path, adapter_path: Path = None):
    if output_csv.exists() and output_csv.with_suffix(".jsonl").exists():
        print(f"[Skip] 检测到已有结果文件 {output_csv}，跳过重复推理。")
        return pd.read_csv(output_csv)

    print(f"[Predict] 正在评估 {data_path} (adapter={adapter_path})...")
    t0 = time.monotonic()
    model, tok, _ = load_base_model()
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    model.config.use_cache = True

    with open(data_path, newline="") as f:
        rows = list(csv.DictReader(f))

    preds, traces = [], []
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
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
                max_new_tokens=MAX_NEW_TOKENS,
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

    # 释放显存
    del model
    torch.cuda.empty_cache()
    elapsed = time.monotonic() - t0
    print(f"[Predict] 完成 {len(preds)} 条预测 -> {output_csv} (耗时: {elapsed:.1f}s)\n")
    return pd.DataFrame(preds)

def compute_metrics(val_csv: Path, pred_csv: Path, model_label: str):
    val_df = pd.read_csv(val_csv)
    pred_df = pd.read_csv(pred_csv)
    merged = pd.merge(val_df, pred_df, on="id", suffixes=("_gold", "_pred"))
    merged["correct"] = merged["answer_gold"] == merged["answer_pred"]
    merged["invalid"] = merged["answer_pred"] == INVALID

    res = {
        "Model": model_label,
        "Overall_Acc": merged["correct"].mean() * 100,
        "Easy_Acc": merged[merged["difficulty"] == "easy"]["correct"].mean() * 100,
        "Medium_Acc": merged[merged["difficulty"] == "medium"]["correct"].mean() * 100,
        "Hard_Acc": merged[merged["difficulty"] == "hard"]["correct"].mean() * 100,
        "Invalid_Rate": merged["invalid"].mean() * 100,
    }
    return res, merged

# ==========================================
# 4. 查找有效的最新 Checkpoint (断点续训保护)
# ==========================================
def find_valid_checkpoint(ckpt_dir: Path):
    ckpts = sorted(
        ckpt_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    for ckpt in reversed(ckpts):
        if (ckpt / "trainer_state.json").exists() and (ckpt / "adapter_model.safetensors").exists():
            return str(ckpt)
        else:
            print(f"[Warning] 发现不完整的损坏检查点 {ckpt}，自动清理...")
            shutil.rmtree(ckpt, ignore_errors=True)
    return None

# ==========================================
# 5. GRPO Baseline 训练 (支持断点续训)
# ==========================================
def train_grpo_baseline():
    stats_file = OUT_DIR / "stats.json"
    history_file = OUT_DIR / "history.json"

    if (ADAPTER_DIR / "adapter_model.safetensors").exists() and stats_file.exists():
        print(f"[Skip] 检测到已完成训练的 Baseline Adapter ({ADAPTER_DIR})，跳过训练阶段。\n")
        return json.loads(stats_file.read_text()), json.loads(history_file.read_text())

    set_seed(SEED)
    model, tok, bf16 = load_base_model()

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Trainable parameters: {n_params:,} (Cap: {PARAM_CAP:,})")
    assert 0 < n_params <= PARAM_CAP, f"参数量超标: {n_params}"

    with open("train.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    ds = Dataset.from_list(
        [{"prompt": messages(r["expression"]), "answer": int(r["answer"])} for r in rows]
    )

    cfg = GRPOConfig(
        output_dir=str(CKPT_DIR),
        max_steps=STEPS,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_prompt_length=128,
        max_completion_length=MAX_NEW_TOKENS,
        learning_rate=LR,
        temperature=0.9,
        top_p=1.0,
        top_k=None,
        beta=0.02,
        loss_type="grpo",
        num_iterations=1,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=25,           # 每 25 步保存一次断点，防止 A100 节点被回收
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        reward_funcs=arithmetic_reward,
        train_dataset=ds,
    )

    resume_ckpt = find_valid_checkpoint(CKPT_DIR)
    if resume_ckpt:
        print(f"[Resume] 发现断点检查点，正在从 {resume_ckpt} 恢复训练...")
    else:
        print(f"[Train] 开始从头训练 Supplied GRPO Baseline ({STEPS} steps)...")

    start_time = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    trainer.train(resume_from_checkpoint=resume_ckpt)

    elapsed_sec = time.monotonic() - start_time
    peak_mem_gib = torch.cuda.max_memory_allocated() / (2**30)
    gpu_name = torch.cuda.get_device_name()

    trainer.save_model(str(ADAPTER_DIR))
    tok.save_pretrained(str(ADAPTER_DIR))

    history = trainer.state.log_history
    history_file.write_text(json.dumps(history, indent=2))

    # 若发生过断点恢复，累加历史耗时
    prev_sec = 0.0
    if (OUT_DIR / "partial_time.json").exists():
        prev_sec = json.loads((OUT_DIR / "partial_time.json").read_text()).get("seconds", 0.0)
    total_sec = prev_sec + elapsed_sec

    stats = {
        "trainable_parameters": n_params,
        "lora_r": RANK,
        "lora_alpha": LORA_ALPHA,
        "target_modules": ["q_proj", "v_proj"],
        "steps": STEPS,
        "lr": LR,
        "seconds": round(total_sec, 2),
        "peak_allocated_gib": round(peak_mem_gib, 3),
        "gpu": gpu_name,
        "seed": SEED,
    }
    stats_file.write_text(json.dumps(stats, indent=2))

    del trainer, model
    torch.cuda.empty_cache()
    print(f"[Train] 训练完成！统计信息: {stats}\n")
    return stats, history

# ==========================================
# 6. 生成教授要求的表格、案例分析与高清 Plots
# ==========================================
def generate_report_artifacts(base_metrics, grpo_metrics, stats, history):
    # 1) 汇总对比表
    table_rows = [
        {
            "Method": "Frozen Base (Zero-shot)",
            "Trainable_Params": 0,
            "Overall_Val_Acc(%)": round(base_metrics["Overall_Acc"], 2),
            "Easy_Acc(%)": round(base_metrics["Easy_Acc"], 2),
            "Medium_Acc(%)": round(base_metrics["Medium_Acc"], 2),
            "Hard_Acc(%)": round(base_metrics["Hard_Acc"], 2),
            "Invalid_Fmt(%)": round(base_metrics["Invalid_Rate"], 2),
            "GPU": stats["gpu"],
            "Peak_VRAM(GiB)": "-",
            "Train_Time(s)": 0.0,
        },
        {
            "Method": f"GRPO Baseline (r={RANK}, 150 steps)",
            "Trainable_Params": stats["trainable_parameters"],
            "Overall_Val_Acc(%)": round(grpo_metrics["Overall_Acc"], 2),
            "Easy_Acc(%)": round(grpo_metrics["Easy_Acc"], 2),
            "Medium_Acc(%)": round(grpo_metrics["Medium_Acc"], 2),
            "Hard_Acc(%)": round(grpo_metrics["Hard_Acc"], 2),
            "Invalid_Fmt(%)": round(grpo_metrics["Invalid_Rate"], 2),
            "GPU": stats["gpu"],
            "Peak_VRAM(GiB)": stats["peak_allocated_gib"],
            "Train_Time(s)": stats["seconds"],
        },
    ]
    summary_df = pd.DataFrame(table_rows)
    summary_df.to_csv(OUT_DIR / "baseline_summary_table.csv", index=False)

    print("=" * 85)
    print("PROJECT 2 BASELINE RESULTS SUMMARY (FOR REPORT)")
    print("=" * 85)
    print(summary_df.to_string(index=False))
    print("=" * 85 + "\n")

    # 2) 导出逐步训练日志表
    log_df = pd.DataFrame([r for r in history if "step" in r])
    if not log_df.empty:
        log_df.to_csv(OUT_DIR / "grpo_training_log.csv", index=False)

    # 3) Plot 1: 训练过程 Reward 与 Loss/KL 曲线
    reward_pts = [(r["step"], r["reward"]) for r in history if "reward" in r]
    kl_pts = [(r["step"], r["kl"]) for r in history if "kl" in r]
    loss_pts = [(r["step"], r["loss"]) for r in history if "loss" in r]

    if reward_pts:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
        rx, ry = zip(*reward_pts)
        axes[0].plot(rx, ry, marker="o", markersize=3, linewidth=1.8, color="#1f77b4", label="Mean Reward")
        axes[0].set_title("GRPO Baseline: Mean Sampled Reward")
        axes[0].set_xlabel("Optimizer Step")
        axes[0].set_ylabel("Mean Reward")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        if kl_pts:
            kx, ky = zip(*kl_pts)
            axes[1].plot(kx, ky, marker="s", markersize=3, linewidth=1.5, color="#ff7f0e", label="KL Divergence")
        if loss_pts:
            lx, ly = zip(*loss_pts)
            axes[1].plot(lx, ly, marker="^", markersize=3, linewidth=1.5, color="#2ca02c", label="Policy Loss")
        axes[1].set_title("GRPO Baseline: KL & Policy Loss")
        axes[1].set_xlabel("Optimizer Step")
        axes[1].set_ylabel("Value")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(OUT_DIR / "plot_baseline_training_curves.png")
        plt.close()

    # 4) Plot 2: Frozen Base vs. GRPO Baseline 分难度准确率柱状图
    categories = ["Overall", "Easy", "Medium", "Hard"]
    base_vals = [
        base_metrics["Overall_Acc"],
        base_metrics["Easy_Acc"],
        base_metrics["Medium_Acc"],
        base_metrics["Hard_Acc"],
    ]
    grpo_vals = [
        grpo_metrics["Overall_Acc"],
        grpo_metrics["Easy_Acc"],
        grpo_metrics["Medium_Acc"],
        grpo_metrics["Hard_Acc"],
    ]

    x = range(len(categories))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    rects1 = ax.bar([i - width / 2 for i in x], base_vals, width, label="Frozen Base", color="#7f8c8d")
    rects2 = ax.bar([i + width / 2 for i in x], grpo_vals, width, label="GRPO Baseline", color="#2980b9")

    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title("Validation Accuracy by Difficulty: Frozen Base vs. GRPO Baseline")
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "plot_baseline_accuracy_by_difficulty.png")
    plt.close()

    # 5) 抽取典型 Successes & Failures 供报告撰写
    base_traces = {
        json.loads(line)["id"]: json.loads(line)
        for line in (OUT_DIR / "base_validation.jsonl").read_text().splitlines()
    }
    grpo_traces = {
        json.loads(line)["id"]: json.loads(line)
        for line in (OUT_DIR / "grpo_validation.jsonl").read_text().splitlines()
    }

    improved_cases, failure_cases = [], []
    for qid, g in grpo_traces.items():
        b = base_traces[qid]
        b_ok = b["prediction"] == b["gold"]
        g_ok = g["prediction"] == g["gold"]
        if (not b_ok) and g_ok and len(improved_cases) < 3:
            improved_cases.append((b, g))
        elif (not g_ok) and len(failure_cases) < 3:
            failure_cases.append((b, g))

    print("--- Representative Successes (Base Failed -> GRPO Succeeded) ---")
    for b, g in improved_cases:
        print(f"[ID {g['id']} | {g['difficulty']} | Expr: {g['expression']} | Gold: {g['gold']}]")
        print(f"  Base Pred ({b['prediction']}): {repr(b['completion'])}")
        print(f"  GRPO Pred ({g['prediction']}): {repr(g['completion'])}\n")

    print("--- Representative Remaining Failures (GRPO Failed) ---")
    for b, g in failure_cases:
        print(f"[ID {g['id']} | {g['difficulty']} | Expr: {g['expression']} | Gold: {g['gold']}]")
        print(f"  GRPO Pred ({g['prediction']}): {repr(g['completion'])}\n")

    print(f"[Done] 所有表格与图表已保存在目录: {OUT_DIR.resolve()}")

# ==========================================
# 主流程入口
# ==========================================
if __name__ == "__main__":
    verify_reward_unit_tests()

    # 1. Zero-shot Frozen Base 评估
    base_val_csv = OUT_DIR / "base_validation.csv"
    run_inference(Path("validation.csv"), base_val_csv, adapter_path=None)
    base_metrics, _ = compute_metrics(Path("validation.csv"), base_val_csv, "Frozen Base")

    # 2. 官方 150 步 GRPO Baseline 训练
    stats, history = train_grpo_baseline()

    # 3. GRPO Baseline 验证集评估
    grpo_val_csv = OUT_DIR / "grpo_validation.csv"
    run_inference(Path("validation.csv"), grpo_val_csv, adapter_path=ADAPTER_DIR)
    grpo_metrics, _ = compute_metrics(Path("validation.csv"), grpo_val_csv, "GRPO Baseline")

    # 4. 生成 Baseline Kaggle Submission 并校验格式
    sub_csv = OUT_DIR / "submission_baseline.csv"
    sub_df = run_inference(Path("test.csv"), sub_csv, adapter_path=ADAPTER_DIR)
    invalid_test_cnt = (sub_df["answer"] == INVALID).sum()
    print(f"[Submission Check] 行数: {len(sub_df)} (期望 600) | 格式无效(-999999)数量: {invalid_test_cnt}\n")

    # 5. 输出统计表、典型案例与图表
    generate_report_artifacts(base_metrics, grpo_metrics, stats, history)