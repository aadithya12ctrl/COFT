# COFT — Context Overextension Fine-Tuning
 
> **Train Long, Infer Short: Mitigating Middle-Context Catastrophic Forgetting in LLMs via Context Overextension Fine-Tuning**
>
> *Aadithya Raghu Ram M R*
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [The Problem: Middle-Context Catastrophic Forgetting](#the-problem-middle-context-catastrophic-forgetting)
- [The COFT Solution](#the-coft-solution)
- [Framework Components](#framework-components)
  - [PFCM — Positional Forgetting Contrast Metric](#1-pfcm--positional-forgetting-contrast-metric)
  - [Forgetting-Aware δ Scheduler](#2-forgetting-aware-δ-scheduler)
  - [PRGG — Positional Recovery Gradient Gating](#3-prgg--positional-recovery-gradient-gating)
  - [CRS — Content-conditioned Recency Suppression](#4-crs--content-conditioned-recency-suppression)
- [Causal Pipeline](#causal-pipeline)
- [Differentiation from Prior Work](#differentiation-from-prior-work)
- [Repository Structure](#repository-structure)
- [Quickstart](#quickstart)
  - [Requirements](#requirements)
  - [Running on Google Colab (T4)](#running-on-google-colab-t4)
  - [Dataset Options](#dataset-options)
- [Configuration Reference](#configuration-reference)
- [Training Loop & Evaluation](#training-loop--evaluation)
- [Inference](#inference)
- [Ablation Utility](#ablation-utility)
- [Memory Budget](#memory-budget)
- [Key Metrics to Monitor](#key-metrics-to-monitor)
- [Extending to LLaMA](#extending-to-llama)
- [Theoretical Background](#theoretical-background)
- [Citation](#citation)
---
 
## Overview
 
COFT is a **plug-and-play fine-tuning framework** that addresses a systematic flaw in how transformer-based LLMs process long contexts: tokens in the *middle* of the context window are disproportionately forgotten relative to those at the beginning and end.
 
COFT trains on sequences of length **T + δ** and evaluates strictly at inference length **T**. This training-inference length gap creates *compression pressure* — forcing the model to retain information more uniformly across all context positions, rather than relying on the positional shortcuts (primacy and recency biases) that standard fine-tuning reinforces.
 
**Key properties:**
- Architecture-agnostic — works on any transformer
- No inference overhead — all interventions are training-only
- Fully plug-and-play — no modification to base model weights or architecture required
- Self-regulating — a live forgetting metric drives all adaptive components
---
 
## The Problem: Middle-Context Catastrophic Forgetting
 
Pretrained LLMs exhibit a well-documented **U-shaped positional attention bias**: attention scores are systematically higher for early (primacy) and late (recency) tokens, with a trough in the middle of the context window. This is not a quirk of specific models — it is a geometric property that compounds across transformer depth due to causal masking and residual accumulation.
 
During standard fine-tuning, this bias is never corrected because:
 
1. **Local attention is always sufficient to minimize cross-entropy loss.** The optimizer has no incentive to attend to middle positions if edge positions already provide enough signal to reduce loss.
2. **Gradient signal from middle positions is diluted.** Backpropagation through long sequences attenuates gradients unevenly, leaving middle-position representations undertrained.
3. **The U-shape compounds with depth.** Each transformer layer re-applies the same biased attention pattern, and the geometric compounding means deeper layers see an increasingly distorted view of the middle context.
The result is **middle-context catastrophic forgetting**: models fine-tuned on standard-length sequences progressively lose the ability to utilize information in the middle of their context window, even if that information is critical to the task.
 
---
 
## The COFT Solution
 
COFT addresses the root cause at two distinct points in the causal chain simultaneously:
 
| Intervention | Targets | Mechanism |
|---|---|---|
| **PRGG** | Gradient level | Amplifies gradient signal from positions with high forgetting |
| **CRS** | Attention level | Boosts attention toward middle positions during training when content warrants it |
 
Both are driven by a shared live diagnostic signal — **PFCM** — that measures middle-context forgetting in real time. The training sequence length is adaptively adjusted by the **δ Scheduler** based on the same signal.
 
None of these components introduce any change at inference time. CRS is zeroed out; PRGG hooks are removed; the model evaluates at the original target length T with standard attention.
 
---
 
## Framework Components
 
### 1. PFCM — Positional Forgetting Contrast Metric
 
PFCM is the diagnostic backbone of the entire framework. It measures the perplexity gap between the middle third of the context and the average of the early and late thirds:
 
$$F_t = \mathrm{PPL}_{\mathrm{middle}} - \frac{\mathrm{PPL}_{\mathrm{early}} + \mathrm{PPL}_{\mathrm{late}}}{2}$$
 
- $F_t > 0$: middle-context forgetting is active — the model is performing worse on middle positions than edge positions
- $F_t \approx 0$: retention is uniform across all positions — the desired end state
- $F_t < 0$: middle positions are actually better retained than edges (rare in practice)
PFCM is computed live on each training batch, giving all other components a real-time signal to react to. This distinguishes COFT from methods that use static positional weighting schemes.
 
**Implementation:**
 
```python
def compute_pfcm(logits, targets, block_size):
    B, T, V = logits.shape
    third = T // 3
 
    per_pos_nll = F.cross_entropy(
        logits.reshape(-1, V), targets.reshape(-1), reduction='none'
    ).reshape(B, T)
 
    ppl_early  = per_pos_nll[:, :third].mean().item()
    ppl_middle = per_pos_nll[:, third:2*third].mean().item()
    ppl_late   = per_pos_nll[:, 2*third:].mean().item()
 
    Ft = ppl_middle - (ppl_early + ppl_late) / 2.0
    return Ft, per_pos_nll
```
 
---
 
### 2. Forgetting-Aware δ Scheduler
 
The δ Scheduler controls how far above the target inference length T the model trains at each step. Rather than fixing δ at a constant value, it responds dynamically to the live PFCM signal:
 
$$\delta_{t+1} = \begin{cases} \delta_t + \Delta & \text{if } F_t > F_{t-1} \quad \text{(forgetting accelerating)} \\ \delta_t - \Delta & \text{if } F_t < F_{t-1} \quad \text{(retention stabilising)} \\ \delta_t & \text{otherwise} \end{cases}$$
 
When forgetting is worsening, the scheduler increases the training context length — applying more compression pressure. When retention improves, it relaxes δ to avoid unnecessary memory cost. This makes the framework self-regulating: δ converges and stabilises as the model's retention across positions becomes uniform.
 
**Default configuration:**
 
| Parameter | Default | Description |
|---|---|---|
| `delta_init` | 64 | Initial overextension in tokens |
| `delta_step` | 32 | Step size for δ adjustments |
| `delta_min` | 0 | Minimum δ (no overextension) |
| `delta_max` | 256 | Cap to stay within VRAM budget |
 
---
 
### 3. PRGG — Positional Recovery Gradient Gating
 
PRGG operates at the **gradient level**. During backpropagation, it applies a per-position forgetting-conditioned gate to gradient updates:
 
$$g_i = \sigma\!\left(\alpha \cdot \frac{F_i}{\bar{F}}\right), \qquad \bar{F} = \frac{1}{T}\sum_{i=1}^{T} F_i$$
 
where $F_i$ is the per-position NLL (a proxy for forgetting at position $i$), $\bar{F}$ is the mean NLL across all positions, and $\sigma$ is the sigmoid function.
 
The effect is asymmetric by construction:
- **Middle positions** (high $F_i$): $F_i > \bar{F} \Rightarrow g_i > 0.5$ — larger effective gradient headroom
- **Edge positions** (low $F_i$): $F_i < \bar{F} \Rightarrow g_i < 0.5$ — gradient is suppressed
This couples the diagnostic signal directly into the optimizer — something no existing long-context fine-tuning method does. PRGG is implemented as a backward hook on the token embedding weight, making it architecture-agnostic and requiring no changes to the forward pass.
 
**Implementation note:** PRGG requires CRS to be active to be effective. CRS forces the model to attend to middle positions; without this, PRGG would be gating gradients flowing from positions that were never meaningfully activated in the first place.
 
---
 
### 4. CRS — Content-conditioned Recency Suppression
 
CRS operates at the **attention level**. It adds a bias to the raw attention logits during training to boost attention toward middle-position keys when their content is semantically relevant to the current query:
 
$$\tilde{a}_{l,h,i,j} = a_{l,h,i,j} + \mathbb{1}[j \in \mathcal{M}] \cdot \frac{l}{L} \cdot \lambda \cdot F_t \cdot \cos(q_i, k_j)$$
 
Each multiplicative term serves a distinct mechanical role:
 
| Term | Role |
|---|---|
| $\mathbb{1}[j \in \mathcal{M}]$ | Restricts the bias to middle-position keys only |
| $l/L$ | Depth scaling — the U-shaped bias compounds with depth, so deeper layers receive a stronger correction |
| $\lambda \cdot F_t$ | Ties correction intensity to live forgetting — self-attenuates as $F_t \to 0$, preventing overcorrection |
| $\cos(q_i, k_j)$ | Content gate — only semantically relevant middle keys are boosted; irrelevant keys receive near-zero bias, preventing unconditional memorization |
 
**At inference:** The bias term is zeroed (`Ft = 0`, `crs_enabled = False`). CRS introduces zero architectural change and zero inference overhead.
 
**Comparison with Found in the Middle (Hsieh et al., 2024):**
 
| Property | Found in the Middle | CRS (COFT) |
|---|---|---|
| When applied | Inference only | Fine-tuning only, removed at inference |
| Depth-aware | No | Yes (`l/L` scaling) |
| Training-conditioned | No | Yes ($F_t$ from PFCM) |
| Content-conditional | No | Yes ($\cos(q_i, k_j)$) |
 
---
 
## Causal Pipeline
 
The full COFT framework operates as a causally ordered pipeline at each training step:
 
```
PFCM          →   δ-Scheduler    →   CRS              →   PRGG
(measure Ft)      (adjust seq len)   (force middle        (gate gradients
                                      attention)            by forgetting)
```
 
1. **PFCM** measures the current positional forgetting signal $F_t$ on the training batch
2. **δ-Scheduler** uses $F_t$ to adjust the training sequence length for the next step
3. **CRS** uses $F_t$ to calibrate how strongly to boost middle-key attention in the current forward pass
4. **PRGG** uses the per-position NLL (from PFCM) to gate gradient updates during backpropagation
The unified fine-tuning objective is standard cross-entropy. Neither PRGG nor CRS introduces an auxiliary loss term — they operate on the gradient flow and attention computation respectively.
 
---
 
## Differentiation from Prior Work
 
| Method | Context Overextension | Live Forgetting Signal | Gradient-level Intervention | Attention-level Intervention | Inference Overhead |
|---|---|---|---|---|---|
| Standard fine-tuning | ❌ | ❌ | ❌ | ❌ | None |
| Found in the Middle | ❌ | ❌ | ❌ | ✅ (inference only) | Yes |
| LongRoPE / YaRN | ❌ | ❌ | ❌ | ❌ | None (positional only) |
| **COFT (ours)** | **✅** | **✅** | **✅ (PRGG)** | **✅ (CRS, training only)** | **None** |
 
---
 
## Repository Structure
 
```
.
├── README.md
├── coft_nanogpt_colab.py        # Full COFT implementation on nanoGPT (Colab-ready)
├── COFT.pdf                     # Paper
└── nanoGPT/                     # Karpathy's nanoGPT (cloned at setup)
    ├── model.py                 # GPT, GPTConfig, CausalSelfAttention
    ├── data/
    │   ├── shakespeare_char/    # Fast debugging dataset
    │   └── fineweb_edu/         # Recommended dataset (prepared at runtime)
    └── ...
```
 
---
 
## Quickstart
 
### Requirements
 
```bash
pip install torch numpy transformers datasets tiktoken tqdm matplotlib
```
 
A CUDA-capable GPU is required. The notebook is validated on a **Google Colab T4 (16GB VRAM)**.
 
### Running on Google Colab (T4)
 
1. Open `coft_nanogpt_colab.py` in Colab or convert to a `.ipynb`
2. Set runtime to **T4 GPU** via *Runtime → Change runtime type → T4 GPU*
3. Run cells in order — setup, dataset prep, model instantiation, and training are all sequential
The notebook will:
- Clone nanoGPT automatically
- Prepare the dataset (Shakespeare by default, FineWeb-Edu optional)
- Instantiate and patch the model with CRS
- Run the full COFT training loop with live PFCM logging
- Produce training curves and save a checkpoint
### Dataset Options
 
| Dataset | Recommended for | Colab-friendly | Notes |
|---|---|---|---|
| **FineWeb-Edu (10BT)** | Real COFT experiments | ✅ (stream) | Long coherent docs, rich long-range deps, educational quality |
| **Shakespeare (char)** | Debugging, fast iteration | ✅ | ~1M chars, verifies COFT mechanics quickly |
| OpenWebText | Standard LM baseline | ⚠️ slow download | ~9B tokens |
| LongCrawl64 | Long-context nanoGPT | ❌ too large | 100GB .bin |
 
To use FineWeb-Edu, uncomment **Option B** in the dataset preparation cell. The script streams 50,000 documents (~500MB), tokenizes with GPT-2 BPE, and writes `train.bin` / `val.bin` to `data/fineweb_edu/`.
 
---
 
## Configuration Reference
 
All training hyperparameters are set in **Section 5** of the notebook:
 
```python
T_INFER    = 256     # Target inference context length
DELTA_INIT = 64      # Initial overextension δ
DELTA_STEP = 32      # δ adjustment step size
DELTA_MAX  = 256     # Maximum δ (caps training length at T + δ_max)
 
BATCH_SIZE = 8       # Sequences per step
GRAD_ACCUM = 4       # Gradient accumulation steps (effective batch = 32)
MAX_ITERS  = 2000
EVAL_INTERVAL = 200
LR         = 1e-3
MIN_LR     = 1e-4
WARMUP_ITERS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP  = 1.0
```
 
Model configuration (baby GPT for T4):
 
```python
MODEL_CONFIG = dict(
    n_layer = 6,
    n_head  = 6,
    n_embd  = 384,
    dropout = 0.1,
    bias    = False,
)
```
 
CRS hyperparameter:
 
```python
crs_lambda = 0.5    # λ in the CRS bias formula — controls correction strength
```
 
PRGG hyperparameter:
 
```python
alpha = 2.0         # α in the sigmoid gate — controls asymmetry of gradient scaling
```
 
---
 
## Training Loop & Evaluation
 
At each iteration, the training loop:
 
1. Retrieves the current `δ` from the scheduler and sets `train_block = T_INFER + δ`
2. Broadcasts the current `Ft` to all CRS attention layers via `set_crs_ft(model, Ft)`
3. Runs gradient accumulation over `GRAD_ACCUM` micro-steps, updating PRGG's forgetting signal after each forward pass
4. Clips gradients and steps the optimizer
5. Computes a fresh `Ft` on the training batch (no grad) and updates the δ scheduler
6. Every `EVAL_INTERVAL` steps, evaluates on the validation set **at inference length T_INFER** with CRS disabled
Evaluation output format:
```
iter   200 | train_loss 3.4521 | val_loss 3.6102 | PFCM +0.2341 | δ  96 | 12.3s
iter   400 | train_loss 3.1807 | val_loss 3.3845 | PFCM +0.1102 | δ  64 | 11.8s
iter   600 | train_loss 3.0124 | val_loss 3.2710 | PFCM +0.0421 | δ  32 | 11.5s
```
 
A converging PFCM trending toward 0 confirms the framework is working.
 
---
 
## Inference
 
CRS is automatically disabled at inference — zero overhead, no architectural change:
 
```python
model.eval()
disable_crs(model)   # sets crs_enabled = False on all attention layers
 
with torch.no_grad():
    y = model.generate(x, max_new_tokens=200, temperature=0.8, top_k=40)
```
 
Checkpoints are saved to `coft_checkpoint.pt` and include the model state dict, config, training log, and δ history.
 
---
 
## Ablation Utility
 
The notebook includes a built-in ablation runner (Section 13) that trains an identical baseline model with no overextension, no PRGG, and no CRS — at the same T_INFER length as standard fine-tuning. After 500 iterations, it compares final PFCM values:
 
```
Final PFCM — COFT: +0.0312  |  Baseline: +0.2847
```
 
Lower PFCM (closer to 0) = more uniform retention across context positions. The δ trajectory and training curves are saved to `coft_results.png`.
 
---
 
## Memory Budget
 
| T_INFER | δ_max | Batch Size | Estimated VRAM |
|---|---|---|---|
| 256 | 256 | 8 | ~8 GB ✅ |
| 512 | 256 | 4 | ~11 GB ✅ |
| 1024 | 256 | 2 | ~15 GB ⚠️ tight |
 
Training block size at any step is `T_INFER + δ`, where `δ ≤ δ_max`. The model's `block_size` is set to `T_INFER + DELTA_MAX` at instantiation to accommodate the full range.
 
---
 
## Key Metrics to Monitor
 
| Metric | Target behavior | Interpretation |
|---|---|---|
| **PFCM (Ft)** | Trends toward 0 | Middle-context retention improving |
| **Val loss** | Comparable or better than baseline | COFT not hurting overall LM quality |
| **δ trajectory** | Stabilises and stops increasing | Retention has become uniform; compression pressure no longer needed |
 
If PFCM plateaus above 0.1 after many iterations, try increasing `crs_lambda` or `alpha`, or switch to FineWeb-Edu which has longer, more coherent documents where middle-context content is more semantically meaningful.
 
---
 
## Extending to LLaMA
 
All four COFT components — PFCM, δ Scheduler, PRGG, and CRS — are architecture-agnostic. To apply COFT to LLaMA fine-tuning:
 
1. **PFCM and δ Scheduler** require no changes — they operate on logits and scalars
2. **PRGG** — register the backward hook on `model.embed_tokens.weight` instead of `model.transformer.wte.weight`
3. **CRS** — patch `LlamaAttention.forward` with `apply_crs` in the same pattern as the nanoGPT patch. Inject it before the softmax in the scaled dot-product attention computation:
```python
# Inside LlamaAttention.forward, after computing attn_weights:
if self.crs_enabled and self.training:
    attn_weights = self.apply_crs(attn_weights, query_states, key_states)
attn_weights = nn.functional.softmax(attn_weights, dim=-1)
```
 
4. Set `crs_layer_id` and `crs_n_layers` per layer after patching, and broadcast `Ft` via a `set_crs_ft` utility analogous to the nanoGPT version.
COFT is compatible with LoRA fine-tuning — the PRGG hook and CRS forward patch are independent of the weight parameterization.
 
---
 
## Theoretical Background
 
**Why does training longer help inference at shorter lengths?**
 
Training at length $T + \delta$ forces the model to retain and utilize information from positions that, at inference length $T$, fall in the middle of the context. The model cannot rely solely on edge-position shortcuts because the edge positions at training length are further away. This *compression pressure* — the need to encode and retrieve middle-position information to perform well on the extended sequence — incentivizes more uniform attention across positions.
 
**Why is the U-shaped bias geometric?**
 
Causal masking algebraically guarantees a primacy bias (early tokens are visible to all subsequent positions and accumulate disproportionate attention mass) while residual connections guarantee a recency bias (late-layer representations retain strong local signals). Both biases compound multiplicatively with transformer depth $l/L$, which is why CRS scales its correction by $l/L$ — applying the strongest intervention precisely where the geometric damage is greatest.
 
**Why is PRGG insufficient without CRS?**
 
PRGG amplifies gradients flowing back through middle-position representations. But if the forward pass never meaningfully attends to middle positions (due to the U-shaped bias), there is no informative gradient signal to amplify — PRGG would be scaling near-zero gradients by a larger factor. CRS first ensures the model attends to relevant middle-position content; PRGG then ensures the optimizer properly weights the resulting gradient signal.
 
---
 
## Citation
 
```bibtex
@article{aadithya2024coft,
  title   = {Train Long, Infer Short: Mitigating Middle-Context Catastrophic
             Forgetting in LLMs via Context Overextension Fine-Tuning},
  author  = {Aadithya Raghu Ram M R},
  year    = {2024}
}
```
 
