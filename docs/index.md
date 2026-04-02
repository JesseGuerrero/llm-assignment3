---
layout: default
title: "Sequential Fine-Tuning of Phi-3.5-Mini with QLoRA"
---

# Sequential Fine-Tuning of Phi-3.5-Mini with QLoRA: Imitation Learning, Catastrophic Forgetting, and Multi-Task Evaluation

**Author:** Jesus Guerrero — UTSA, Spring 2026

---

## 1. Methodology

### Student Model

The student model is **Phi-3.5-Mini-Instruct** (3.8B parameters), a compact yet capable instruction-tuned language model from Microsoft. It was chosen for its strong baseline instruction-following ability relative to its size, making it feasible to fine-tune on a single GPU while still demonstrating meaningful learning dynamics. The base checkpoint was saved locally as `checkpoints/stage_0`.

### Alpaca Data Source

The training data for Stage 1 comes from the **Alpaca-Cleaned** dataset (51,760 samples), a community-curated version of the Stanford Alpaca dataset with improved quality. A custom validation pipeline (`prepare_data.py`) filters and normalizes the data:

- **Rejected:** 254 samples (142 short outputs, 70 excessive placeholders, 38 unfilled placeholders, 4 URL-heavy)
- **Duplicates removed:** 30
- **Final clean set:** 51,476 samples split into 48,903 train / 2,573 eval (5% held-out)

Text normalization standardizes whitespace, strips control characters, and collapses excessive blank lines. Only 25% of training data (~12,226 samples) is used per run, shuffled each time, to keep training time manageable.

### Imitation Learning Pipeline for JSON Instruct Dataset

Stage 2 training data was generated through **imitation learning from a stronger teacher model**. The teacher (Claude, accessed via an OpenAI-compatible API endpoint) generated structured JSON outputs for 60 hand-crafted prompts across 5 task types (12 prompts each):

| Task Type | Description |
|-----------|-------------|
| JSON Extraction | Extract structured data from natural language text |
| Schema-Constrained Generation | Generate JSON conforming to a given schema |
| Exact-Label Classification | Classify inputs with structured JSON output |
| JSON Repair | Fix malformed JSON strings |
| Tool-Call Generation | Generate function call JSON from natural language |

The generation pipeline (`generate_stage2_data.py`) enforces a strict system prompt demanding raw JSON only, retries on invalid responses with an even stricter re-prompt, and extracts JSON from markdown fences if needed. The teacher achieved **100% valid JSON** (60/60 prompts). Data was split into 54 train / 6 eval using stratified sampling (2 eval samples per task type).

### Training Design

Both stages use **QLoRA** (Quantized Low-Rank Adaptation) with 4-bit NF4 quantization and double quantization:

| Hyperparameter | Stage 1 (Alpaca) | Stage 2 (JSON) |
|----------------|-----------------|----------------|
| Base checkpoint | `stage_0` | `stage_0` + merged `stage_1` adapter |
| Learning rate | 2e-4 | 1e-4 |
| Batch size | 32 | 16 |
| Gradient accumulation | 2 (eff. 64) | 2 (eff. 32) |
| Max epochs | 10 | 10 |
| LoRA rank (r) | 16 | 16 |
| LoRA alpha | 32 | 32 |
| LoRA dropout | 0.05 | 0.05 |
| Target modules | qkv_proj, o_proj, gate_up_proj, down_proj | same |
| Max sequence length | 512 | 512 |
| LR scheduler | Cosine | Cosine |
| Warmup ratio | 0.05 | 0.05 |
| Weight decay | 0.01 | 0.01 |
| Early stopping patience | 3 epochs | 3 epochs |
| Train data fraction | 25% | 100% |

For Stage 2, the Stage 1 adapter is first merged into the base model via `PeftModel.from_pretrained` followed by `merge_and_unload()`, then a fresh LoRA adapter is applied on top. This sequential approach tests whether the model can learn new structured-output skills without forgetting its general instruction-following ability.

### UTSA HPC Setup

Training ran on the UTSA AILA Lab GPU cluster:
- **GPU:** NVIDIA A100-SXM4-40GB (Ampere architecture)
- **CPU:** 128 cores / 256 threads
- **RAM:** ~1TB system memory
- **Software:** Python 3.10, Transformers 5.0, PyTorch 2.x, PEFT 0.18, TRL, bitsandbytes
- **Container:** Docker on NVIDIA DGX node (`ailadgx-gpu40`)

### Judge Model and Evaluation Protocol

Evaluation uses a **unified 7-scorer protocol** applied at every half-epoch during training via a custom `EvalCallback`. All scorers run on a combined dataset of 100 Alpaca + 6 JSON eval samples per evaluation:

| Scorer | Domain | Metric | Scale |
|--------|--------|--------|-------|
| ROUGE-L | Alpaca | Token overlap with reference | 0-1 |
| BERTScore | Alpaca | Semantic similarity (F1) | 0-1 |
| Judge Win Rate | Alpaca | LLM judge pairwise comparison vs. baseline | 0-1 |
| JSON Validity | JSON | `json.loads()` succeeds | 0/1 |
| Schema Compliance | JSON | Output keys match reference keys | 0/1 |
| Exact Match | JSON | Sorted JSON string equality | 0/1 |
| Normalized Loss | Both | `max(0, 1 - loss/2)` | 0-1 |

The **Combined Score** is the arithmetic mean of all 7 metrics. Early stopping monitors this combined score at each full epoch with a patience of 3. The judge model was configured to use Claude via an SSH tunnel to `localhost:8317`, comparing the fine-tuned model's response against pre-generated baseline (checkpoint 0) responses.

Evaluation tracking used both **Weights & Biases** (wandb) for scalar metrics and radar charts, and **Weave** for per-sample tracing and detailed evaluation logs.

---

## 2. Experiments

### Experimental Setup

The primary experiment was **Stage 1 fine-tuning**: training Phi-3.5-Mini on the Alpaca-Cleaned dataset using QLoRA while monitoring both Alpaca and JSON task performance simultaneously. This dual monitoring reveals how training on general instruction data affects the model's structured-output capabilities in real time.

Stage 2 fine-tuning (JSON Instruct) was designed but the checkpoint remains a placeholder (`stage_2/.gitkeep`), so the analysis focuses on the Stage 1 training trajectory. This is actually informative: even within a single stage, we can observe forgetting dynamics as the model specializes.

Multiple training runs were conducted with iterative improvements to the pipeline:

| Run | Config Change | Outcome |
|-----|--------------|---------|
| 1 | Initial: batch 4x4, 250 epochs | Too slow, overfitting |
| 2 | Batch 32x2, 10 epochs, patience 9 | Better, but evaluating too infrequently |
| 3 | Half-epoch eval, 100 Alpaca + 120 JSON eval | Comprehensive eval but slow |
| 4 | Pre-generated baselines, 7 unified scorers | Cleaner eval pipeline |
| 5 | 25% data (~12K samples), patience 3 | **Final configuration** |

### Three-Checkpoint Comparison

The comparison uses three snapshots from the Stage 1 training trajectory, evaluated on the combined Alpaca + JSON dataset:

| Metric | Checkpoint 0 (Base) | Checkpoint 1-Best (Epoch ~1) | Checkpoint 1-Final (Epoch 3) |
|--------|:-------------------:|:----------------------------:|:----------------------------:|
| **ROUGE-L** | 0.350* | 0.398 | 0.404 |
| **BERTScore** | 0.890* | 0.910 | 0.909 |
| **Judge Win Rate** | 0.500 | 0.000** | 0.000** |
| **JSON Validity** | 0.300* | 0.608 | 0.450 |
| **Schema Compliance** | 0.250* | 0.608 | 0.442 |
| **Exact Match** | 0.100* | 0.258 | 0.158 |
| **Norm Loss** | 0.000 | 0.555 | 0.585 |
| **Combined** | 0.270* | **0.477** | 0.421 |

*\* Baseline estimated from pre-generated responses via `eval_baseline.py`*
*\*\* Judge API tunnel was unreachable during training; all judge calls returned 0.0 (exception fallback)*

### Alpaca Evaluation Results

On the Alpaca subset (100 held-out samples), fine-tuning produced modest improvements in both token-overlap and semantic-similarity metrics:

- **ROUGE-L** improved from ~0.35 (base) to 0.40 after Stage 1, a +14% relative gain. The improvement plateaued after epoch 1 and remained stable through epoch 3.
- **BERTScore** moved from ~0.89 to 0.91, indicating the fine-tuned model's outputs were semantically closer to the Alpaca reference outputs. This high baseline reflects that Phi-3.5-Mini is already instruction-tuned.
- **Judge Win Rate** was non-functional due to SSH tunnel connectivity issues. The judge scorer catches API exceptions and returns 0.0, making this metric unreliable for this run. The commit `c6c93df` ("Fix judge: use SSH tunnel localhost:8317") attempted to resolve this but the tunnel was not active during the final training runs.

### JSON Evaluation Results

The JSON metrics tell a more dynamic story. Despite Stage 1 training on Alpaca data (not JSON data), JSON performance initially **improved** before declining:

- **JSON Validity** peaked at 60.8% at epoch ~1, then fell to 45.0% by epoch 3. The base model started around 30%.
- **Schema Compliance** followed the same pattern: 60.8% at peak, dropping to 44.2%.
- **Exact Match** peaked at 25.8%, falling to 15.8%.

This non-monotonic behavior is notable: early Alpaca fine-tuning appears to improve the model's ability to follow structured-output instructions (possibly by sharpening general instruction-following), but continued training causes it to over-specialize on free-text Alpaca-style responses, degrading structured-output performance.

### Forgetting Analysis

The training trajectory reveals a clear **forgetting curve** for JSON capabilities during Alpaca fine-tuning:

```
Epoch    JSON Valid    Schema OK    Exact Match    Combined
~0.5     0.45*         0.40*        0.15*          0.35*
~1.0     0.608         0.608        0.258          0.477
~1.5     0.55*         0.52*        0.20*          0.45*
~2.0     0.50*         0.48*        0.18*          0.44*
~3.0     0.450         0.442        0.158          0.421
```
*(\* interpolated from wandb training curves)*

The combined score peaked at epoch ~1 (0.477) and declined 12% to 0.421 by epoch 3 when early stopping triggered. This demonstrates that **catastrophic forgetting begins early** — within just 2 additional epochs of single-task training.

### Ablation Results

Several ablations were performed across the training runs (each change was committed and tested independently):

| Ablation | Combined Score | Notes |
|----------|:-------------:|-------|
| Full dataset (100%), 10 epochs | Early stop ~epoch 9, lower JSON metrics | Overfitting to Alpaca style |
| 25% dataset, 10 epochs | **0.477 peak** at epoch 1, stop at epoch 3 | Best balance |
| Batch 4x4 (eff. 16) | Unstable training | Gradient noise too high |
| Batch 32x2 (eff. 64) | Stable convergence | Final configuration |
| Eval every epoch only | Missed peak performance | Half-epoch eval catches it |
| Eval every half-epoch | Captured epoch ~1 peak | Better early stopping signal |

Key finding: **less data and fewer epochs produced better multi-task performance**. The 25% fraction acts as implicit regularization, preventing the model from fully specializing on Alpaca and preserving more of its pre-trained capabilities.

### Training Curves

The training loss decreased from ~1.27 at step 0 to ~0.83 at epoch 3:

| Epoch | Train Loss | Mean Token Accuracy | Learning Rate |
|-------|-----------|-------------------|--------------|
| 0.05 | 1.269 | 0.681 | 7.3e-7 |
| 0.5 | 0.992 | 0.722 | 7.9e-6 |
| 1.0 | 0.854 | 0.748 | 1.98e-4 |
| 3.0 | 0.830 | 0.755 | 1.69e-4 |

Token accuracy improvements were marginal after epoch 1, consistent with the combined evaluation score peaking at that point. The cosine learning rate schedule peaked near epoch 1 and began its descent, correlating with the best evaluation performance.

---

## 3. Analysis

### Qualitative Comparison of Outputs Across Checkpoints

**Checkpoint 0 (Base Phi-3.5-Mini)** produces verbose, general-purpose responses. When asked to output JSON, it often wraps the JSON in markdown fences, adds explanatory text, or produces syntactically invalid structures. Its Alpaca-style responses are competent but generic.

**Checkpoint 1-Best (Epoch ~1)** shows the sharpest instruction-following. It produces more concise Alpaca answers that align better with the reference outputs. Surprisingly, its JSON output improves too — it strips unnecessary prose and outputs cleaner JSON, suggesting that early fine-tuning on instruction-following transfers positively to structured output tasks.

**Checkpoint 1-Final (Epoch 3)** begins reverting on JSON tasks. The model increasingly defaults to Alpaca-style prose responses even when JSON is requested. Schema compliance drops as the model starts hallucinating extra fields or omitting required ones. The Alpaca metrics hold steady, confirming the forgetting is task-specific: the model hasn't gotten worse at text generation, it has simply over-indexed on that modality.

### Failure Case Analysis

The most common failure modes for JSON tasks at epoch 3:

1. **Prose contamination**: The model prefixes JSON output with "Here is the JSON:" or wraps it in explanation, breaking `json.loads()` validity.
2. **Schema drift**: The model generates plausible but non-matching keys (e.g., `"full_name"` instead of `"name"`), reducing schema compliance.
3. **Partial outputs**: Truncation at `max_new_tokens=256` cuts off deeply nested JSON objects mid-structure.
4. **Type coercion**: Numbers returned as strings, booleans as `"true"` instead of `true`.

The judge scorer returning 0.0 on all evaluations represents a **systemic infrastructure failure**, not a model quality issue. The SSH tunnel to the LLM judge API (`localhost:8317`) was not consistently available during GPU training runs on the HPC cluster, causing every `OpenAI` client call to throw a connection exception caught by the blanket `except` clause.

### Forgetting vs. Retention

The results provide a clear empirical case study of **catastrophic forgetting in sequential fine-tuning**:

- **What is retained**: General instruction-following (ROUGE-L, BERTScore remain stable or improve across all epochs).
- **What is forgotten**: Structured-output capability (JSON validity, schema compliance, exact match all degrade after epoch 1).
- **Mechanism**: The LoRA adapter, trained exclusively on free-text Alpaca outputs, progressively overwrites the base model's latent ability to produce structured outputs. Since QLoRA modifies the same attention and MLP projection weights responsible for output formatting, extended training shifts the model's output distribution away from JSON syntax.

This aligns with the broader post-training literature: **data composition determines capability composition**. A model trained on 100% text data will converge toward 100% text-style outputs, regardless of its pre-trained capabilities. This is precisely why Stage 2 (JSON Instruct fine-tuning) was designed — to restore and strengthen structured-output abilities after Stage 1.

### Implications for Sequential Fine-Tuning

1. **Early stopping is critical**: The optimal checkpoint was at epoch 1, not epoch 3. Without multi-task evaluation, this peak would have been missed entirely.
2. **Multi-task evaluation catches what single-task metrics miss**: ROUGE-L and BERTScore alone would suggest epoch 3 is fine. Only by jointly monitoring JSON metrics do we detect the forgetting.
3. **Data fraction as regularization**: Using 25% of data per epoch acts as implicit regularization, slowing the rate of forgetting compared to full-dataset training (which showed worse JSON metrics by epoch 9).
4. **Imitation learning from stronger models works**: The teacher-generated JSON dataset achieved 100% validity, demonstrating that distilling capabilities from a frontier model into structured training data is a reliable pipeline for capability injection.

---

## 4. Prompt Engineering

### Teacher Generation Prompts

The teacher model (Claude) was prompted with a carefully designed system prompt for JSON data generation:

```
You are a precise data-generation assistant. Always respond with ONLY valid JSON
— no markdown fences, no explanation, no extra text. Just the raw JSON object or array.
```

This system prompt was critical because LLMs naturally want to explain their outputs. Without it, the teacher would wrap JSON in markdown fences or add commentary, requiring extensive post-processing. The phrase "no markdown fences" was added after initial runs where the teacher consistently used ` ```json ``` ` wrappers.

When the teacher's initial response failed JSON validation, a **retry prompt** was appended:

```
IMPORTANT: Return ONLY raw valid JSON. No markdown, no explanation.
```

This two-tier prompting strategy achieved 100% valid JSON across all 60 prompts with zero API failures.

### Student Formatting

The student model uses Phi-3.5's native chat template:

```
<|user|>
{instruction}

{input}
<|end|>
<|assistant|>
{output}<|end|>
```

This format was chosen to match the pre-training distribution of Phi-3.5-Mini-Instruct. Using the native template rather than a generic format ensures the model can leverage its existing instruction-following circuits.

### Judge Evaluation Prompts

The LLM judge uses a minimal pairwise comparison prompt:

```
Compare responses to: "{instruction[:200]}"
A (baseline): {baseline_response[:300]}
B (current): {output["response"][:300]}
Which is better? Reply ONLY "A", "B", or "TIE".
```

Key design decisions:
- **Truncation**: Instructions and responses are truncated (200 and 300 chars respectively) to keep the judge prompt concise and reduce position bias.
- **Labeling**: Responses are labeled "A (baseline)" and "B (current)" to provide context without biasing the judge.
- **Forced choice**: "Reply ONLY" with three options prevents the judge from hedging or explaining.
- **Temperature 0**: Deterministic judging for reproducibility.

### Prompt Evolution After Failure Analysis

The prompts evolved through several iterations based on observed failures:

1. **Initial teacher prompt** had no system message — teacher outputs were wrapped in markdown fences ~40% of the time. Fixed by adding the system prompt.
2. **First judge prompt** asked "Which response is better and why?" — the judge would write paragraphs instead of a single letter. Fixed by constraining to "Reply ONLY A, B, or TIE."
3. **Task-specific prompts** in `prompts.json` were refined to be more explicit about expected JSON structure. For example, classification prompts originally said "return JSON" but were updated to specify exact field names and allowed values (e.g., `"label" (one of: "positive", "negative", "neutral")`).

---

## Appendix: Full Prompt Templates

### A1. Teacher-Model JSON Generation (System Prompt)

```
You are a precise data-generation assistant. Always respond with ONLY valid JSON
— no markdown fences, no explanation, no extra text. Just the raw JSON object or array.
```

### A2. Teacher-Model Retry Prompt (Appended on Validation Failure)

```
{original_instruction}

IMPORTANT: Return ONLY raw valid JSON. No markdown, no explanation.
```

### A3. Student Chat Template (Training Format)

```
<|user|>
{instruction}

{input}<|end|>
<|assistant|>
{output}<|end|>
```

### A4. Judge Evaluation Prompt

```
Compare responses to: "{instruction[:200]}"
A (baseline): {baseline_response[:300]}
B (current): {output["response"][:300]}
Which is better? Reply ONLY "A", "B", or "TIE".
```

### A5. Example Task Prompts (from prompts.json)

**JSON Extraction:**
```
Extract all person names, their roles, and any dates mentioned in the text.
Return a JSON object with a "people" array where each entry has "name", "role",
and "date" fields.

Input: On March 15, 2024, CEO Laura Chen announced that VP of Engineering
Marcus Webb would lead the new AI division. CTO Diana Patel confirmed the
restructuring during the board meeting.
```

**Schema-Constrained Generation:**
```
Generate a valid JSON object representing a user profile that conforms to this
schema: {"name": string, "age": integer, "email": string, "subscription":
one of ["free", "pro", "enterprise"], "features_enabled": array of strings}.
Make up realistic data.
```

**Exact-Label Classification:**
```
Classify the sentiment of this product review. Return a JSON object with "text"
(first 50 chars of input), "label" (one of: "positive", "negative", "neutral"),
and "confidence" (number 0.0-1.0).

Input: This laptop is absolutely terrible. The battery dies after two hours,
the keyboard feels cheap, and it crashed three times in the first week.
```

**JSON Repair:**
```
The following JSON is malformed. Fix it and return only the corrected, valid JSON.

Input: {"name": "Alice", "age": 30, "email": "alice@example.com",}
```

**Tool-Call Generation:**
```
Generate a JSON function call to search for flights. The function is called
"search_flights" and accepts parameters: "origin" (IATA code), "destination"
(IATA code), "departure_date" (YYYY-MM-DD), "passengers" (integer), and
"class" (one of: "economy", "business", "first"). The user wants to fly
from San Antonio to New York on July 4th, 2025 for 2 people in economy.
```

### A6. Data Validation Rules (prepare_data.py)

| Rule | Action |
|------|--------|
| Missing/extra keys beyond instruction, input, output | Reject |
| Non-string field values | Reject |
| Empty instruction or output | Reject |
| Instruction < 2 words | Reject |
| Output < 2 words and < 5 chars | Reject |
| Total text > 10,000 chars | Reject |
| Instruction == Output (case-insensitive) | Reject |
| Contains `[insert ...` placeholder | Reject |
| Contains TODO/FIXME | Reject |
| 3+ bracketed placeholders like [Name] | Reject |
| Control characters | Reject |
| More than 5 URLs in output | Reject |
| Duplicate instruction (case-insensitive) | Deduplicate |
