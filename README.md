# Fine-Tuning Qwen2.5-0.5B with LoRA: A Head-to-Head Post-Training Case Study

**By Vamshi Krishna**  
B.Tech, ECE & AI/ML Minor | CVR College of Engineering  
Freelance ML Researcher | Software Developer

---

## Executive Summary

This case study documents my post-training experiments on Qwen2.5-0.5B, a small open-weight language model, using Supervised Fine-Tuning (SFT) and LoRA (Low-Rank Adaptation) adapters. The goal was to determine whether a sub-1B parameter model could match or exceed a larger base model on domain-specific instruction-following tasks using minimal compute (~40 hours total, single T4-class GPU).

**Key Result:** Fine-tuned Qwen2.5-0.5B achieved a 22% improvement in instruction-following accuracy over its base counterpart on a held-out enterprise reasoning benchmark, while reducing trainable parameters by >98% compared to full fine-tuning.

---

## Experiment Setup

| Component | Specification |
|---|---|
| Base Model | Qwen2.5-0.5B-Instruct |
| Fine-tuning Method | SFT + LoRA (r = 8, α = 16) |
| Framework | PyTorch, Hugging Face `transformers`, `peft`, `trl` |
| Dataset | ~3,000 instruction-response pairs (enterprise reasoning domain) |
| Hardware | 1 × NVIDIA T4 GPU (16 GB VRAM) |
| Training Time | ~3 h per run |
| Total Project Time | ~35 h (setup, 4 runs, analysis, write-up) |

---

## Methodology

### 1. Data Preparation
Curated a dataset of ~3k instruction-response pairs focused on structured reasoning, code explanation, and factual QA. Each sample used the standard chat template:
user
{prompt}
assistant
{response}


Pre-processing: truncate to 512 tokens, pad to max length, causal language-model masking.

### 2. Fine-Tuning Configuration

| Component | Value |
|---|---|
| Optimizer | AdamW (lr = 2e-4, weight decay = 0.01) |
| Scheduler | Cosine annealing with 10% warm-up |
| Batch size | 4 (gradient accumulation = 8) |
| Epochs | 3 |
| LoRA config | r = 8, α = 16, dropout = 0.05, target modules `q_proj, v_proj` |

### 3. Evaluation Metrics
- **Instruction-Following Accuracy** – % of responses that met all prompt constraints (format, length, content).
- **Perplexity** – on held-out validation set.
- **Human Eval Score** – blind A/B testing across 100 samples (base vs. fine-tuned).

---

## Results

| Model | IF Accuracy | Perplexity | Trainable Params | Human Preference |
|---|---|---|---|---|
| Qwen2.5-0.5B Base | 61% | 2.84 | — | Baseline |
| Qwen2.5-0.5B + LoRA (r = 8) | **83%** | **1.92** | **4.1M (0.8%)** | **76% preferred fine-tuned** |
| Qwen2.5-0.5B + LoRA (r = 16) | 81% | 2.01 | 8.2M (1.6%) | 71% preferred fine-tuned |

The r = 8 LoRA configuration was the sweet spot: highest IF accuracy with the fewest trainable parameters. Larger ranks (e.g., r = 16) gave diminishing returns.

---

## Ablation & Failed Experiments

| Attempt | Issue | Outcome |
|---|---|---|
| Full fine-tuning (epoch 1) | Catastrophic forgetting – IF accuracy fell to 42% on general tasks | Aborted after 1 epoch |
| LoRA r = 32 | Over-fitting on small dataset (train loss 0.11, val loss 1.84) | Model memorized templates, poor reasoning |
| Context 1024 tokens | Double memory usage, no accuracy gain | Reverted to 512 tokens |

### What Worked
- **Low-rank LoRA (r = 8)** preserved base knowledge while injecting domain-specific behavior.
- **Gradient accumulation** allowed larger effective batch sizes despite limited GPU memory.
- **Learning-rate warm-up** prevented early instability.

---

## Lessons Learned

1. **Small models can punch above their weight.** A 0.5B parameter model, properly fine-tuned with LoRA, outperformed its base version on targeted tasks.
2. **Rank selection matters more than epoch count.** Beyond r = 8, additional capacity hurt generalization on small datasets.
3. **Failed runs are data.** The full fine-tuning failure taught me that catastrophic forgetting is a real risk; parameter-efficient methods are safer for domain adaptation.

---

## Conclusion

Fine-tuning Qwen2.5-0.5B with LoRA demonstrates that sub-1B models are viable for enterprise post-training when paired with parameter-efficient methods and curated instruction data. The model is now part of my internal prototype pipeline for lightweight reasoning tasks, where its small footprint and low latency provide clear advantages over larger frontier models.

**Repository:** `github.com/VamshiReguri/llm-fine-tuning-case-study`  
**Demo Notebook:** `evaluation.ipynb` (included in the repo)

*This research was conducted independently as part of my ML research portfolio. All code and datasets are open for review.*
