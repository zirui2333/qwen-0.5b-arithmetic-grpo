# Multi-Step Integer Arithmetic Reasoning with Qwen2.5-0.5B-Instruct (<1M LoRA Parameters)

An iterative post-training framework combining **Abstract Syntax Tree (AST) Place-Value Distributive Chain-of-Thought (CoT) Supervised Fine-Tuning (SFT)**, **Attention + FFN LoRA Capacity Allocation**, and **Curriculum Group Relative Policy Optimization (GRPO)** on `Qwen/Qwen2.5-0.5B-Instruct` under a strict **1,000,000 trainable-parameter budget**.

---

## 1. Overview & Experimental Constraints

Small language models (0.5B parameters) struggle with multi-step integer arithmetic—particularly nested expressions and two-digit multiplication—when restricted to single-pass greedy decoding without external calculators. Our pipeline enforces all competition and reproducibility rules:

* **Base Backbone:** `Qwen/Qwen2.5-0.5B-Instruct` (frozen base weights in `bfloat16` with `sdpa` attention on NVIDIA A100-SXM4-40GB)
* **Trainable Parameter Cap:** Strictly `< 1,000,000` parameters (`964,608` trainable parameters in Iterations 2 & 3, representing `96.46%` of the cap)
* **Deterministic Inference & Metadata Isolation:** Single-pass greedy decoding (`do_sample=False`, `max_new_tokens=128`), regex extraction of `FINAL: <int>`, and complete isolation of `id` and `difficulty` columns during validation and blind test inference
* **Reproducibility:** Fixed random seed (`SEED = 42`) across dataset splits, SFT warm-start, GRPO rollouts, and evaluation scripts

---

## 2. Iterative Methodology Progression

### Iteration 1: GRPO Baseline (`run_baseline_hpc.py`)
* **Configuration:** LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.0`) on attention projections (`540,672` parameters); `150` GRPO steps (`G=4`, `temperature=0.9`, `lr=2e-5`, `beta=0.02`, `max_completion_length=64`) with sparse outcome rewards (`1.0` exact match, `0.1` valid format only, `0.0` invalid format).
* **Diagnosis:** Format error dropped from `0.67%` to `0.33%`, but overall validation accuracy stagnated at `47.33%` (`3.0%` on Hard). Sparse group rewards caused severe gradient starvation (`frac_reward_zero_std = 0.703`), and mean completion length collapsed from `12.88` to `6.15–7.8` tokens as the policy learned to guess `FINAL: <int>` directly without intermediate reasoning steps.

### Iteration 2: AST-CoT SFT + FFN LoRA + Curriculum GRPO (`run_advanced_hpc.py`)
* **Configuration:** Expanded LoRA (`r=2`, `lora_alpha=16`, `lora_dropout=0.05`) across both Attention and FFN projections (`q_proj`, `v_proj`, `gate_proj`, `up_proj`, `down_proj` — `964,608` parameters). Synthesized deterministic step-by-step CoT traces from expression ASTs for a 2-epoch SFT warm-start, followed by 540 steps of Curriculum GRPO (`G=8`, `temperature=1.05`, Phase A: Easy+Medium $\rightarrow$ Phase B: Medium+2x Oversampled Hard) with dense step-level rewards.
* **Diagnosis:** Eliminated CoT collapse (`0.00%` invalid format; mean length `19.88`–`28.13` tokens) and lifted validation accuracy from `47.33%` to `94.33%` (`0.9300` on Kaggle). However, error forensics showed that 16 of 17 remaining errors were single-step two-digit $\times$ two-digit carry slips (e.g., `39 * 64 = 2576` vs. gold `2496`), while 2-epoch SFT over-sharpened output entropy (`frac_reward_zero_std = 0.822` in Phase B).

### Iteration 3: Place-Value Distributive CoT & Process-GRPO Ablation (`run_iteration3_hpc.py`)
* **Controlled Variables:** Locked `Qwen/Qwen2.5-0.5B-Instruct` and the exact `964,608`-parameter Attention+FFN LoRA configuration from Iteration 2.
* **Key Modifications:**
  1. **Place-Value Distributive Multiplication Decomposition:** Extended `synthesize_cot_trace()` so any product $a \times b$ with $\vert{}a\vert{} \ge 10$, $\vert{}b\vert{} \ge 10$, and $\vert{}b\vert{} \bmod 10 \neq 0$ decomposes into three atomic steps ($a \times b_{\text{tens}}$, $a \times b_{\text{units}}$, and their sum/difference), e.g., `39 * 60 = 2340` $\rightarrow$ `39 * 4 = 156` $\rightarrow$ `2340 + 156 = 2496` $\rightarrow$ `2496 - 29 = 2467` $\rightarrow$ `FINAL: 2467`.
  2. **Anti-Entropy-Collapse Lightweight SFT Warm-Start:** Configured Stage 1 SFT as `1 epoch` (`lr=8e-5`, cosine decay) with mild label smoothing (`label_smoothing_factor=0.05`).
  3. **Outcome-Gated Process Reward & Zero-Variance Filtered GRPO (`FilteredGRPOTrainer`):** Gated step bonuses strictly on exact final answers (`1.0 + min(0.24, 0.06 * valid_steps)`), masked zero-variance rollout groups (`G=12`, `temperature=1.20`, `beta=0.01`), and applied **Validation-Gated Checkpoint Selection** to export the highest-scoring adapter on `validation.csv`.

---

## 3. Quantitative Results & Ablation Summary

| Method / Iteration | Trainable Params | Overall Val Acc | Easy Acc | Medium Acc | Hard Acc | Invalid Fmt | Kaggle Test Score | GPU Peak VRAM | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Base (Zero-shot) | 0 | 46.33% (139/300) | 94.00% | 42.00% | 3.00% | 0.67% | — | — | 0.00s |
| Iteration 1: GRPO Baseline (`r=8`, 150 steps) | 540,672 | 47.33% (142/300) | 96.00% | 43.00% | 3.00% | 0.33% | 0.4722 | 1.183 GiB | 295.52s |
| Stage 1: SFT Warm-Start Only (Iter 2 SFT) | 964,608 | 94.00% (282/300) | 100.00% | 99.00% | 83.00% | 0.00% | — | 3.895 GiB | 90.31s |
| Iteration 2: SFT + Curriculum GRPO (Control) | 964,608 | 94.33% (283/300) | 100.00% | 99.00% | 84.00% | 0.00% | 0.9300 | 3.895 GiB | 1942.65s |
| **Iteration 3: Place-Value Distributive SFT (Final Selected)** | **964,608** | **97.33% (292/300)** | **100.00%** | **98.00%** | **94.00%** | **0.00%** | **0.9550** | **5.220 GiB** | **48.69s** |
| *Iteration 3 Ablation: + Un-Gated Process-GRPO (Collapsed)* | *964,608* | *50.33% (151/300)* | *100.00%* | *49.00%* | *2.00%* | *0.00%* | *0.5050* | *5.220 GiB* | *2184.80s* |

### Key Experimental Takeaways
* **Task-Aligned Decomposition Beats Unguided RL on 0.5B Models:** Place-value distributive SFT boosted Hard accuracy by **+10.0 percentage points** (`84.00%` $\rightarrow$ `94.00%`) and overall validation accuracy to **97.33%** (`292/300`), achieving **0.9550** (`573/600`) on the blind Kaggle test set in **48.69s** (`40x` faster than Iteration 2's RL pipeline).
* **Ablation Discovery (Early-Exit Reward Hacking):** Continuing from Stage 1 SFT into Stage 2 GRPO without an AST-derived minimum-step gate caused KL divergence to spike (`56.16`) and accuracy to collapse to `50.33%`. Because partial valid steps received `+0.10` while multi-step arithmetic slips risked `-0.05`, the policy learned to emit `FINAL:` immediately after Step 1 (e.g., `(41 - 25) * 2` $\rightarrow$ `41 - 25 = 16\nFINAL: 16`). Validation-gated checkpoint selection automatically preserved the `97.33%` SFT adapter.

---

## 4. Repository Structure

```text
.
├── README.md                              # Project documentation, methodology, and results summary
├── report.pdf                             # Final AAAI-formatted technical report
├── project2_results.ipynb                 # Executed end-to-end evaluation & visualization notebook
├── train.csv                              # Training expressions (1,800 samples)
├── validation.csv                         # Validation expressions (300 samples: 100 Easy / 100 Medium / 100 Hard)
├── test.csv                               # Blind test expressions (600 samples)
├── reward.py                              # Baseline outcome reward verifier
├── run_baseline_hpc.py                    # Iteration 1: Zero-shot + GRPO baseline training & inference
├── run_advanced_hpc.py                    # Iteration 2: AST-CoT SFT + FFN LoRA + Curriculum GRPO
├── run_iteration3_hpc.py                  # Iteration 3: Place-Value Distributive SFT + Filtered Process-GRPO
├── evaluate_pre_collapse_v3.py            # Checkpoint forensics & pre-collapse evaluation utility
├── final_lora_adapter_v3/                 # Final selected LoRA adapter weights (964,608 trainable params)
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── output_baseline/                       # Iteration 1 metrics, plots, and validation logs
├── output_advanced/                       # Iteration 2 metrics, plots, and validation logs
└── output_v3/                             # Iteration 3 summary CSVs, error forensics JSONLs, plots, and submission_v3.csv


## 5. Quickstart: Environment & Reproducibility

### Environment Setup
```bash
pip install torch transformers peft trl datasets accelerate pandas numpy matplotlib seaborn
```

### Reproducing Training & Evaluation
```bash
# Iteration 1: Baseline GRPO
python run_baseline_hpc.py

# Iteration 2: AST-CoT SFT + FFN LoRA + Curriculum GRPO
python run_advanced_hpc.py

# Iteration 3: Place-Value Distributive SFT + Filtered Process-GRPO + Validation-Gated Export
python run_iteration3_hpc.py
```
