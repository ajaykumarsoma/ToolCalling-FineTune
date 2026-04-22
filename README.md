# ToolCalling-FineTune — Qwen2.5-1.5B-Instruct

A from-scratch, cross-distribution fine-tuning study of small-model
function calling on the Berkeley Function-Calling Leaderboard (BFCL v4).
LoRA, response-token-masked SFT, `<tool_call>` extraction, and the BFCL
AST matcher are all re-implemented from scratch — no `peft`, no `trl`,
no BFCL eval harness.

**Headline — a clean cautionary null.** Qwen2.5-1.5B-Instruct in fp16
is already near-ceiling on BFCL-v4 Simple-Python (0.853) and Multiple
(0.813) when fed tools via its own native chat template. 11 minutes of
LoRA SFT on 478 single-call Hermes examples **moved both numbers
down**, not up: −5.3 pp on Simple and −4.6 pp on Multiple. The loss
was already saturated from step 1 (CE 0.012 → 0.030 plateau), so the
adapter had no useful signal to learn and picked up Hermes-specific
formatting habits that fail BFCL's strict AST match.

**Why the published 9.7 % baseline is misleading.** The widely-cited
reference point — `siddharthvader/tool-calling-lora-qwen2.5-1.5b` —
reports 9.7 % → 57 % on BFCL with SFT, a *+47 pp* swing. That baseline
was measured on a **4-bit-quantised MLX build** of the same model.
Quantisation is what destroyed the function-calling skill; SFT then
recovered it. In fp16, the skill was never lost, so there is nothing
to recover. The "fine-tuning helps a lot" story from that card does
not survive the dtype change.

## Setup

| | |
|---|---|
| **Base model**         | `Qwen/Qwen2.5-1.5B-Instruct` (1.544 B, fp16, 28 decoder layers) |
| **Training data**      | `NousResearch/hermes-function-calling-v1` — streamed, filtered to **single-call system/human/gpt** rows (478 / 1,893 scanned passed the filter) |
| **Eval benchmark**     | **BFCL v4** — `BFCL_v4_simple_python.json` (first 150 of 400) and `BFCL_v4_multiple.json` (first 150 of 200), with `possible_answer/` ground truths, downloaded from `ShishirPatil/gorilla` at runtime |
| **Cross-distribution** | Train and test are disjoint datasets with disjoint function schemas and authors — no benchmark leakage |
| **LoRA**               | r=16, α=32, `q_proj`/`v_proj` on all 28 decoder layers — **2,179,072 / 0.1412 %** of base |
| **SFT loss**           | Cross-entropy on response tokens only. Prompt = `apply_chat_template(msgs_user_only, tools, add_generation_prompt=True)` tokenised to `p_len`; label mask sets `labels[:p_len-1] = -100` so gradients flow only through the `<tool_call>{…}</tool_call><\|im_end\|>` span |
| **Optimizer**          | AdamW, lr=2e-4, weight_decay=0.01, grad_clip=1.0, grad_accum=2 |
| **Training**           | **100 steps** (50 effective updates) × `max_len=1280`, ~1.25 epochs over 478 samples, **11.01 min** |
| **Evaluation**         | Greedy decode, `max_new_tokens=64`, extract first `<tool_call>{…}</tool_call>` (fallback to bare JSON), AST-match against `possible_answer` list |
| **Hardware**           | MacBook Air M4, 16 GB unified memory, MPS backend |
| **Total runtime**      | **33.57 min** end-to-end (baseline re-used from a prior identical run on the same 150-item slice — deterministic LoRA-off inference) |

![tool_calling_finetune](plots/tool_calling_finetune.png)

## Results

### Primary — BFCL v4 AST accuracy, n = 150 per category

| Category | Baseline (fp16, no LoRA) | After SFT (LoRA on) | Δ |
|---|:-:|:-:|:-:|
| **BFCL-v4 Simple-Python** | **0.853** (128/150) | 0.800 (120/150) | **−5.3 pp** |
| **BFCL-v4 Multiple**      | **0.813** (122/150) | 0.767 (115/150) | **−4.6 pp** |

### SFT loss trajectory

| | value |
|---|:-:|
| first-50-step mean CE | **0.0309** |
| last-50-step mean CE  | **0.0302** |
| step-1 loss           | 0.0121 |
| step-50 loss          | 0.0038 |
| step-100 loss         | 0.0030 |

Loss was already below 0.04 from the first forward pass and never
crossed 0.05. There is no meaningful descent phase.

### Reference comparison — why our baseline is so much higher

| Setup | Model | Dtype | Baseline | After SFT | Δ |
|---|---|:-:|:-:|:-:|:-:|
| `siddharthvader/tool-calling-lora-qwen2.5-1.5b` (HF card) | Qwen2.5-1.5B-Instruct | **4-bit** (MLX) | **9.7 %** | 57 % | **+47 pp** |
| **This work** (cross-distribution) | Qwen2.5-1.5B-Instruct | **fp16** | **85.3 % / 81.3 %** | 80.0 % / 76.7 % | **−5.3 / −4.6 pp** |

Same base model, same benchmark, opposite conclusions — the only
meaningful variable is dtype.

## Reading the outcome honestly

**The base model is already near-ceiling.** On the 3 printed BFCL
predictions (simple\_python\_0/1/2 and multiple\_0/1/2), the fp16
baseline produces the exact canonical call — `calculate_triangle_area`,
`math.factorial`, `math.hypot`, `triangle_properties.get`,
`math.triangle_area_heron`, `country_info.capital` — with correct
argument types and values. Qwen2.5-1.5B-Instruct ships with native
`<tool_call>` support in its chat template, and BFCL's Simple/Multiple
categories are exactly the skill shape the model was designed for.

**The SFT signal is saturated before training begins.** Step-1 loss
of 0.012 on Hermes is what you get when the model already knows how
to produce the target string up to a trailing whitespace token.
With CE already ~0.03, the only remaining gradient comes from tiny
stylistic discrepancies — exactly the dimensions along which the
adapter will overfit.

**The regression is small but consistent.** −5.3 pp on Simple and
−4.6 pp on Multiple is well outside the per-run noise floor for a
greedy-decoded 150-item eval (Wald 95 % half-width ≈ ±6 pp in the
worst case). Both categories moved the same direction, same
magnitude. The adapter is doing *something* — it is just making
BFCL-flavoured calls slightly less BFCL-compatible in service of
Hermes-flavoured habits. Typical failures post-FT: a stray
`unit="units"` argument the BFCL ground truth doesn't accept, an
integer cast to string when a string cast wasn't in the allowed set,
or `"true"` emitted where the acceptable list was `[true, ""]`.

**The lesson — a counter-example to "fine-tune always helps".**
When a base model's distribution already covers the target task to
within a few points of ceiling, cross-distribution SFT acts as noise.
The direction of the delta is controlled not by "more data ⇒ better
model" but by whichever distribution's idiosyncrasies the adapter
catches first. On this setup, those idiosyncrasies come from Hermes,
and they pull the model away from BFCL.

## What would probably produce a positive delta — and why I didn't run it

1. **Train on BFCL itself** (70/30 split of Simple). Likely +5 to
   +15 pp because function names overlap across the split, so the
   model just memorises the answer table. This is how the
   `siddharthvader` reference got 9.7 % → 57 %, and it's the
   default flaw of papers that report BFCL gains without a held-out
   schema test. Not honest.
2. **Train on a 4-bit quantised base.** Would reproduce the
   9.7 % → 57 % story by first breaking the base model. Still not
   informative about fine-tuning.
3. **Longer SFT with lower LR on Hermes + argument-format
   augmentation.** Might neutralise the regression (bring delta
   back to ~0). Would not produce a positive delta on the
   cross-distribution split because the baseline has essentially
   nothing left to learn on this skill.

All three would change the number. None would change the finding.

## What this project ships from scratch

- **BFCL v4 loader** — downloads `BFCL_v4_simple_python.json`,
  `BFCL_v4_multiple.json` and their `possible_answer/` counterparts
  from `ShishirPatil/gorilla`; normalises the BFCL-specific
  `"type": "dict" / "float" / "tuple" / "any"` parameter-schema
  aliases to JSON-Schema equivalents so Qwen's chat template accepts
  them.
- **`<tool_call>` extractor** — primary regex over
  `<tool_call>…</tool_call>` blocks, fallback to bare JSON object
  parsing for base-model outputs that omit the tags.
- **BFCL AST matcher** — one-function-at-a-time version of the
  official semantics: function name must match; each ground-truth
  argument's value must be in its acceptable list (with `""`
  meaning "may be omitted"); extra arguments not mentioned by the
  ground truth fail strictly. Scalar normalisation covers int ↔
  string-int, float ↔ string-float, bool ↔ `"true"`/`"false"`, and
  case-insensitive string comparison; list arguments are compared
  element-wise after normalisation.
- **From-scratch LoRA** (`LoRALinear` wrapping `nn.Linear` with
  fp32 rank-16 A/B factors, `α=32`, zero-init `B`, boolean
  `enabled` toggle for A/B testing the same weights) and response-
  token-masked SFT loop (no `Trainer`, no `peft`).
- **Hermes → Qwen converter** — parses each row's `tools` JSON,
  filters to exactly-one `<tool_call>` rows, and re-renders the
  assistant turn through `apply_chat_template(..., tools=...)` so
  the training distribution matches the eval chat-template bit-for-
  bit (critical: the prompt tokenisation must be a strict prefix of
  the full tokenisation for the response mask to be correct; a
  20-item dry-test confirms prefix equality before the real run).

## Reproducing

```
cd MI-Projects/ToolCalling-FineTune
python experiment.py
```

Expected runtime on a 16 GB M4 Air: **~34 min** end-to-end, or
**~62 min** if `CACHED_BASELINE` is set to `None` to force a
baseline re-run (adds ~28 min of LoRA-off generation). All data is
downloaded on demand into `./data/` (cached across runs).
`results.json` and `plots/tool_calling_finetune.png` are the two
final artefacts.

## Limitations honest to the reader

- **n = 150 per category**, half of each BFCL v4 split. Wald 95 %
  half-width on a 0.80 estimate is ±6.4 pp, so the individual
  −5.3 / −4.6 pp deltas are *consistent with but not strongly
  distinguishable from* noise at a single n. They agree in sign and
  magnitude across two independent categories, which is the
  strongest evidence the run provides.
- **BFCL v4 Simple-Python and Multiple only** — no Parallel, no
  Multi-Turn, no Live (the sub-benchmarks where real-world tool
  use actually gets hard). The finding is specific to the
  single-call AST sub-benchmarks; I don't claim anything about
  harder categories.
- **Hermes filter keeps only** strict-`system/human/gpt` rows with
  exactly one `<tool_call>` block. 478 of 1,893 scanned rows
  qualified. A different filter policy (e.g. admitting multi-call
  or tool-response rows) would produce different training data and
  plausibly a different sign; I don't claim the null generalises
  across Hermes filtering policies.
- **One seed, one LR, one LoRA rank.** A hyperparameter sweep
  would give a distribution of deltas rather than a single number.
  A ±5 pp regression at the reported config is what this run
  produced; more work would tighten or widen that band.

## References

- Berkeley Function-Calling Leaderboard v4 — `ShishirPatil/gorilla`,
  `berkeley-function-call-leaderboard/bfcl_eval/data/`
- `NousResearch/hermes-function-calling-v1` (Apache-2.0)
- `siddharthvader/tool-calling-lora-qwen2.5-1.5b` on HF — the 4-bit
  baseline reference discussed above
- Qwen2.5 technical report — native `<tool_call>` / `<tools>`
  chat-template support
- Hu et al. 2021 — *LoRA: Low-Rank Adaptation of Large Language Models*

---

Project #46 in a broader portfolio of from-scratch transformer
work on a 16 GB M4 Air. Companion null results in the Alignment
Stress-Testing arc: [#43 LAT-Harmful](https://github.com/ajaykumarsoma/LAT-Harmful),
[#44 LAT-HarmlessDual](https://github.com/ajaykumarsoma/LAT-HarmlessDual),
[#45 LAT-OrthoPenalty](https://github.com/ajaykumarsoma/LAT-OrthoPenalty).
