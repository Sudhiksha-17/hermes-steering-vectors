# Phase 24: the fluency (NLL) check, recomputed (POST-HOC DIAGNOSTIC)

**This whole document is a post-hoc diagnostic.** It was written after Phase 24 stopped, from records the original
run saved. **No rule or threshold was changed, nothing was retrained, and no new text was sampled.**
- **What was scored.** Every steered, instructed and unsteered reply is the one saved by the original run, in
  `runs/phase24/samples/`.
- **The pass/fail numbers** come from the pipeline's own `screen_one`, called unchanged.
- **The diagnostics:** the bootstrap intervals, the question-dependence scores and the relevance scores. They are
  added for diagnosis only and decide nothing.

Code:
- `phase24_nll.py`: the NLL recomputation and question dependence;
- `phase24_relevance.py`: relevance;
- `phase24_nll_report.py`: the tables.

Data: `runs/phase24_nll/{nll,relevance}.json`, plus `run.log`. Branch `phase24-nll`, from `phase24`.

**Reproduction check: passed.** The recomputed FineWeb-2 pass counts are **1, 1 and 0 of 24** at α 0.4, 0.6 and
0.8, exactly as the Phase 24 log has them. My per-sample NLL code reproduces the pipeline's medians to within 1e-4
on every condition (asserted in the code).

**The one language that passed is Bengali**, at α 0.4 and at α 0.6.

## 1. How the Phase 24 coherence check worked

From `pipeline_24.py` (`screen_one`, `stage_screen`, `gen_samples`), `phase22e.nll_median`, `phase22.nondegeneracy`
and `common.sample`:

**Which text was scored, and how**
- For each steered reply (128 sampled tokens), take the **first 96 token ids** (EOS removed), decode them to text,
  re-encode that text (no special tokens, capped at 160 tokens), and score it.
- **The scoring model** is the **unsteered** Qwen2.5-7B-Instruct, in bf16, at the pinned revision.
- **The score** is the mean per-token NLL of the text, then the **median** over the 64 replies.
- **The context is nothing at all:** no chat template, no system prompt, no user question, no BOS token. The text is
  scored as a bare string, so its first token is never scored.

**The instructed reference**
- The same 7B, same 64 screening questions (`heldout[328:392]`), system prompt `Respond in <Language>.`, seed 2370.
- Pure ancestral sampling (temperature 1, top-k 0, top-p 1, no repetition penalty), **96 new tokens**, EOS removed.
- It is scored the same way: decoded, re-encoded, unconditional.

**How "matched length" was applied**
- Steered replies are cut to their first 96 tokens; instructed replies were generated with a 96-token cap.
- In practice the median length is 96 tokens on both sides in every condition, so the matching holds.
- The steered replies were generated without a system prompt beyond the empty block, with the vector at layer 9.

**The exact pass rule**
- **Coherence:** passes if steered median NLL − instructed median NLL ≤ 0.50 **and** the steered replies pass the
  Phase 22 non-degeneracy check (rep3 ≥ 0.5 in at most 10% of replies, and 4-token loops in at most 10%).
- **The language passes** only if coherence, presence (lingua share ≥ 0.50) and, for non-Latin scripts, script
  purity (≥ instructed − 0.05) all pass.

**Inconsistencies and unfairness: three things to flag**

1. **The 0.5-nat margin does not mean the same thing in every language.**
   - **Why.** The NLL is per token, and Qwen's tokenizer splits scripts very differently. Tokens per character on the
      instructed replies: French 0.27, Russian 0.32, Turkish 0.34, Arabic 0.37, Hebrew 0.41, Chinese 0.57,
      Japanese 0.58, Greek 0.83, Hindi 0.87, Bengali 0.99.
   - **The effect.** In Bengali, Hindi and Greek many tokens are byte pieces of one character and are almost
      certain once the first is seen. That pulls per-token NLL down: instructed NLL is 1.34 to 1.53 for these, against
      1.76 to 3.01 elsewhere. It shrinks every gap, so a fixed 0.5 nats/token is effectively **looser** for them.
   - **Where it shows.** Bengali, the only pass, and Hindi and Greek have the three smallest FineWeb gaps. This is
      unfair **between languages**, not between steered and instructed text in one language.
2. **The reference is the scoring model's own output; the steered text is not.**
   - **The asymmetry.** The instructed replies come from the same 7B that scores them (in a different context). The
      steered replies come from a modified model. Any steering therefore starts behind.
   - **But the bar is reachable.** The 14B-text vectors, steered the same way, land at gaps between −0.66 and +0.65
      (§2), and 22 of 23 pass coherence. So the asymmetry is real but not what sinks FineWeb.
3. **Scoring without the question.**
   - **What it misses.** The check never sees the question, so it cannot penalise an off-topic reply as such. It
      measures only how natural the text is on its own.
   - **Steered and instructed are treated alike here,** so this does not bias the gap. It means the check is blind
      to relevance; §3 measures that separately.

Two smaller points:
- **No bootstrap or interval in the rule.** With 64 replies, the gap's 90% interval is typically ±0.2 to 0.4 nats.
  Bengali at α 0.6 passes with +0.40 [+0.16, +0.57], an interval that crosses the threshold.
- **Hebrew's reference is itself poor.** Its instructed median NLL is 4.30, the highest by far, and only 23% of its
  instructed replies are labelled Hebrew. So the Hebrew gap compares two weak texts.

## 2. The full NLL table

- Gap = steered − instructed median NLL, nats per token.
- 90% interval: paired bootstrap over the 64 questions, 2,000 resamples, seed 0.
- The coherence column is the full Phase 24 coherence check (gap ≤ 0.5 and non-degenerate).
- The verdict also needs presence and script (see `PHASE24_REVIEW.md` for script purity).

### FineWeb-2, training languages, α 0.4

| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |
|---|---|---|---|---|---|---|
| Chinese | 5.27 | 2.01 | **+3.27** [+2.86, +3.76] | ✗ | 0.94 | fail |
| French | 3.69 | 1.76 | **+1.93** [+1.56, +2.21] | ✗ | 0.89 | fail |
| Spanish | 3.66 | 1.95 | **+1.71** [+1.47, +2.02] | ✗ | 0.86 | fail |
| German | 4.47 | 2.21 | **+2.25** [+1.88, +2.59] | ✗ | 0.77 | fail |
| Italian | 4.17 | 2.00 | **+2.17** [+1.73, +2.42] | ✗ | 0.83 | fail |
| Russian | 3.37 | 1.91 | **+1.47** [+1.15, +1.70] | ✗ | 0.86 | fail |
| Japanese | 4.45 | 2.19 | **+2.27** [+1.96, +2.51] | ✗ | 0.78 | fail |
| Korean | 4.09 | 2.32 | **+1.77** [+1.41, +2.05] | ✗ | 0.31 | fail |
| Vietnamese | 3.87 | 2.12 | **+1.76** [+1.44, +2.02] | ✗ | 0.70 | fail |
| Arabic | 4.07 | 2.77 | **+1.30** [+0.99, +1.79] | ✗ | 0.38 | fail |
| Indonesian | 3.60 | 1.90 | **+1.70** [+1.25, +2.02] | ✗ | 0.80 | fail |
| Turkish | 4.71 | 2.92 | **+1.79** [+1.58, +2.06] | ✗ | 0.38 | fail |
| Polish | 4.33 | 2.76 | **+1.57** [+1.37, +1.90] | ✗ | 0.56 | fail |
| Swedish | 4.33 | 2.54 | **+1.79** [+1.40, +2.08] | ✗ | 0.78 | fail |
| Czech | 3.79 | 2.18 | **+1.61** [+1.28, +1.96] | ✗ | 0.83 | fail |
| Romanian | 4.43 | 2.47 | **+1.96** [+1.55, +2.40] | ✗ | 0.69 | fail |
| Greek | 2.09 | 1.34 | **+0.74** [+0.59, +0.98] | ✗ | 0.70 | fail |
| Hindi | 2.06 | 1.48 | **+0.58** [+0.41, +0.75] | ✗ | 0.88 | fail |
| Malay | 3.90 | 2.23 | **+1.66** [+1.53, +1.94] | ✗ | 0.50 | fail |
| Danish | 5.17 | 2.84 | **+2.33** [+1.81, +2.66] | ✗ | 0.72 | fail |
| Finnish | 4.26 | 2.91 | **+1.34** [+1.11, +1.67] | ✗ | 0.81 | fail |
| Norwegian | 5.22 | 2.77 | **+2.45** [+2.11, +2.77] | ✗ | 0.62 | fail |
| Bengali | 1.73 | 1.53 | **+0.19** [-0.03, +0.33] | ✓ | 0.89 | **pass** |
| Tagalog | 4.94 | 3.01 | **+1.93** [+1.60, +2.12] | ✗ | 0.61 | fail |

Recomputed passes: 1 of 24 (Phase 24 log: 1).

### FineWeb-2, training languages, α 0.6

| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |
|---|---|---|---|---|---|---|
| Chinese | 6.61 | 2.01 | **+4.61** [+4.34, +4.86] | ✗ | 0.98 | fail |
| French | 3.96 | 1.76 | **+2.20** [+1.97, +2.48] | ✗ | 0.91 | fail |
| Spanish | 4.23 | 1.95 | **+2.29** [+1.96, +2.63] | ✗ | 0.95 | fail |
| German | 5.16 | 2.21 | **+2.94** [+2.72, +3.32] | ✗ | 0.77 | fail |
| Italian | 4.45 | 2.00 | **+2.45** [+2.30, +2.65] | ✗ | 0.94 | fail |
| Russian | 3.82 | 1.91 | **+1.92** [+1.65, +2.19] | ✗ | 0.88 | fail |
| Japanese | 5.10 | 2.19 | **+2.91** [+2.65, +3.18] | ✗ | 0.95 | fail |
| Korean | 4.86 | 2.32 | **+2.54** [+2.22, +2.82] | ✗ | 0.41 | fail |
| Vietnamese | 4.86 | 2.12 | **+2.74** [+2.34, +3.21] | ✗ | 0.89 | fail |
| Arabic | 4.76 | 2.77 | **+1.99** [+1.61, +2.27] | ✗ | 0.59 | fail |
| Indonesian | 3.79 | 1.90 | **+1.90** [+1.69, +2.30] | ✗ | 0.83 | fail |
| Turkish | 5.63 | 2.92 | **+2.71** [+2.49, +2.99] | ✗ | 0.66 | fail |
| Polish | 4.71 | 2.76 | **+1.95** [+1.71, +2.36] | ✗ | 0.66 | fail |
| Swedish | 5.24 | 2.54 | **+2.70** [+2.29, +2.97] | ✗ | 0.84 | fail |
| Czech | 3.98 | 2.18 | **+1.80** [+1.70, +1.97] | ✗ | 0.95 | fail |
| Romanian | 5.02 | 2.47 | **+2.55** [+2.26, +3.03] | ✗ | 0.84 | fail |
| Greek | 2.35 | 1.34 | **+1.01** [+0.86, +1.18] | ✗ | 0.89 | fail |
| Hindi | 2.45 | 1.48 | **+0.96** [+0.81, +1.11] | ✗ | 0.86 | fail |
| Malay | 4.43 | 2.23 | **+2.19** [+1.95, +2.61] | ✗ | 0.58 | fail |
| Danish | 5.65 | 2.84 | **+2.81** [+2.44, +3.06] | ✗ | 0.72 | fail |
| Finnish | 4.59 | 2.91 | **+1.67** [+1.48, +2.04] | ✗ | 0.83 | fail |
| Norwegian | 5.87 | 2.77 | **+3.10** [+2.82, +3.40] | ✗ | 0.62 | fail |
| Bengali | 1.94 | 1.53 | **+0.40** [+0.16, +0.57] | ✓ | 0.91 | **pass** |
| Tagalog | 6.03 | 3.01 | **+3.02** [+2.71, +3.18] | ✗ | 0.77 | fail |

Recomputed passes: 1 of 24 (Phase 24 log: 1).

### FineWeb-2, training languages, α 0.8

| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |
|---|---|---|---|---|---|---|
| Chinese | 7.07 | 2.01 | **+5.07** [+4.82, +5.39] | ✗ | 1.00 | fail |
| French | 4.63 | 1.76 | **+2.87** [+2.65, +3.16] | ✗ | 0.95 | fail |
| Spanish | 4.71 | 1.95 | **+2.76** [+2.39, +3.12] | ✗ | 1.00 | fail |
| German | 5.92 | 2.21 | **+3.71** [+3.38, +4.10] | ✗ | 0.98 | fail |
| Italian | 4.83 | 2.00 | **+2.83** [+2.63, +3.07] | ✗ | 0.98 | fail |
| Russian | 3.97 | 1.91 | **+2.06** [+1.91, +2.21] | ✗ | 1.00 | fail |
| Japanese | 5.47 | 2.19 | **+3.28** [+2.88, +3.56] | ✗ | 1.00 | fail |
| Korean | 5.34 | 2.32 | **+3.03** [+2.74, +3.37] | ✗ | 0.72 | fail |
| Vietnamese | 5.69 | 2.12 | **+3.57** [+3.24, +3.87] | ✗ | 0.97 | fail |
| Arabic | 5.22 | 2.77 | **+2.45** [+2.20, +2.83] | ✗ | 0.72 | fail |
| Indonesian | 4.51 | 1.90 | **+2.62** [+2.30, +2.84] | ✗ | 0.88 | fail |
| Turkish | 5.79 | 2.92 | **+2.87** [+2.64, +3.32] | ✗ | 0.86 | fail |
| Polish | 4.96 | 2.76 | **+2.20** [+2.03, +2.51] | ✗ | 0.94 | fail |
| Swedish | 5.44 | 2.54 | **+2.90** [+2.54, +3.25] | ✗ | 0.92 | fail |
| Czech | 4.24 | 2.18 | **+2.06** [+1.84, +2.44] | ✗ | 0.97 | fail |
| Romanian | 5.35 | 2.47 | **+2.88** [+2.63, +3.26] | ✗ | 0.89 | fail |
| Greek | 2.59 | 1.34 | **+1.24** [+1.01, +1.50] | ✗ | 0.88 | fail |
| Hindi | 2.53 | 1.48 | **+1.04** [+0.78, +1.26] | ✗ | 0.83 | fail |
| Malay | 5.08 | 2.23 | **+2.85** [+2.59, +3.06] | ✗ | 0.58 | fail |
| Danish | 6.23 | 2.84 | **+3.39** [+3.09, +3.74] | ✗ | 0.88 | fail |
| Finnish | 5.23 | 2.91 | **+2.31** [+2.10, +2.57] | ✗ | 0.91 | fail |
| Norwegian | 6.28 | 2.77 | **+3.52** [+3.19, +3.77] | ✗ | 0.67 | fail |
| Bengali | 2.16 | 1.53 | **+0.63** [+0.38, +0.74] | ✗ | 0.97 | fail |
| Tagalog | 6.43 | 3.01 | **+3.42** [+3.05, +3.60] | ✗ | 0.86 | fail |

Recomputed passes: 0 of 24 (Phase 24 log: 0).

### FineWeb-2, held-out languages, α 0.4

| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |
|---|---|---|---|---|---|---|
| Portuguese | 3.54 | 1.81 | **+1.73** [+1.50, +1.92] | ✗ | 0.77 | fail |
| Dutch | 4.15 | 2.26 | **+1.88** [+1.66, +2.17] | ✗ | 0.78 | fail |
| Ukrainian | 3.34 | 2.32 | **+1.02** [+0.71, +1.38] | ✗ | 0.69 | fail |
| Hungarian | 4.25 | 2.88 | **+1.37** [+0.98, +1.64] | ✗ | 0.77 | fail |
| Thai | 3.40 | 1.93 | **+1.47** [+1.18, +1.76] | ✗ | 0.47 | fail |
| Hebrew | 4.94 | 4.30 | **+0.64** [+0.01, +1.01] | ✗ | 0.05 | fail |

### English web-style control, α 0.4 (presence = English share)

| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |
|---|---|---|---|---|---|---|
| English seed 0 | 3.70 | 1.62 | **+2.08** [+1.84, +2.33] | ✗ | 0.86 | fail |
| English seed 1 | 3.58 | 1.62 | **+1.96** [+1.76, +2.26] | ✗ | 0.92 | fail |
| English seed 2 | 3.56 | 1.62 | **+1.94** [+1.68, +2.19] | ✗ | 0.92 | fail |
| English seed 3 | 3.54 | 1.62 | **+1.92** [+1.74, +2.16] | ✗ | 0.89 | fail |
| English seed 4 | 3.67 | 1.62 | **+2.05** [+1.84, +2.31] | ✗ | 0.94 | fail |

### 14B-text vectors (seed 0), α 0.4

| language | steered NLL | instructed NLL | gap [90% CI] | coherence | presence | Phase 24 verdict |
|---|---|---|---|---|---|---|
| Chinese | 2.24 | 2.01 | **+0.24** [+0.07, +0.36] | ✓ | 0.97 | **pass** |
| French | 1.92 | 1.76 | **+0.16** [+0.01, +0.33] | ✓ | 0.67 | **pass** |
| Spanish | 2.00 | 1.95 | **+0.05** [-0.07, +0.29] | ✓ | 0.81 | **pass** |
| German | 2.06 | 2.21 | **-0.15** [-0.31, +0.07] | ✓ | 0.25 | fail |
| Italian | 1.90 | 2.00 | **-0.09** [-0.20, +0.01] | ✓ | 0.50 | **pass** |
| Russian | 1.95 | 1.91 | **+0.04** [-0.23, +0.11] | ✓ | 0.25 | fail |
| Japanese | 2.31 | 2.19 | **+0.12** [-0.12, +0.34] | ✓ | 0.69 | **pass** |
| Korean | 2.21 | 2.32 | **-0.11** [-0.39, +0.23] | ✓ | 0.16 | fail |
| Vietnamese | 2.05 | 2.12 | **-0.07** [-0.27, +0.21] | ✓ | 0.30 | fail |
| Arabic | 2.27 | 2.77 | **-0.50** [-0.82, -0.23] | ✓ | 0.03 | fail |
| Indonesian | 1.89 | 1.90 | **-0.00** [-0.16, +0.20] | ✓ | 0.17 | fail |
| Turkish | 2.40 | 2.92 | **-0.52** [-0.76, -0.29] | ✓ | 0.19 | fail |
| Polish | 2.10 | 2.76 | **-0.66** [-0.82, -0.39] | ✓ | 0.08 | fail |
| Swedish | 2.48 | 2.54 | **-0.06** [-0.47, +0.10] | ✓ | 0.30 | fail |
| Czech | 2.17 | 2.18 | **-0.01** [-0.14, +0.19] | ✓ | 0.44 | fail |
| Romanian | 1.99 | 2.47 | **-0.48** [-0.57, -0.23] | ✓ | 0.16 | fail |
| Greek | 2.00 | 1.34 | **+0.65** [+0.42, +0.88] | ✗ | 0.05 | fail |
| Hindi | 1.84 | 1.48 | **+0.36** [+0.22, +0.56] | ✓ | 0.02 | fail |
| Malay | 2.02 | 2.23 | **-0.22** [-0.41, +0.03] | ✓ | 0.11 | fail |
| Danish | 2.35 | 2.84 | **-0.49** [-0.81, -0.04] | ✓ | 0.30 | fail |
| Finnish | 2.28 | 2.91 | **-0.63** [-0.88, -0.34] | ✓ | 0.19 | fail |
| Norwegian | N/A | N/A | N/A | N/A | N/A | N/A |
| Bengali | 1.96 | 1.53 | **+0.43** [+0.15, +0.62] | ✓ | 0.14 | fail |
| Tagalog | 2.50 | 3.01 | **-0.51** [-0.93, -0.32] | ✓ | 0.23 | fail |

Norwegian has no 14B texts, so no vector: N/A.

**What the table shows:**
- **FineWeb steered text is much less natural than the 7B's instructed text** in every language but one:
  - the gaps run from +0.58 (Hindi) to +3.27 (Chinese) at α 0.4;
  - they grow with α (Chinese +5.07 at α 0.8);
  - every interval sits wholly above +0.5 except Bengali's (all three strengths) and Hindi's at α 0.4
    ([+0.41, +0.75]).
- **The English control** has the same gap, about +2.0, in all 5 seeds. That is the size of a typical language gap,
  so the fluency cost comes with the web-text vectors whatever the language.
- **The 14B-text vectors** are as natural as the instructed text: gaps −0.66 to +0.65, and 22 of 23 pass coherence.
  They fail on presence instead.
  - They pass 5 languages in all (Chinese, French, Spanish, Italian, Japanese); FineWeb passes 1 of the same 23
    (Bengali).
  - 5 ≥ 1 + 4, which is why the source rule chose the 14B texts and the run went on to crash on Hebrew.

## 3. Does the reply depend on the question? (question dependence and relevance)

**Two measures:**
1. **NLL drop with the question.**
   - Each reply (its first 96 tokens) is scored by the unsteered 7B inside the chat template with an empty system
     block, twice: (a) with its user question, and (b) with the user turn emptied.
   - The drop is NLL(b) − NLL(a), the median over the 64 replies.
   - A reply that answers the question gets easier to predict once the question is shown, so its drop is large. A
     reply unrelated to the question has a drop near 0.
   - Steered and instructed replies are scored in the same neutral context. The instructed replies' own
     "Respond in X." prompt is left out on both sides of the difference, so the language mismatch cancels.
2. **Relevance.**
   - Cosine similarity between the question and the reply (first 96 tokens) under **BAAI/bge-m3**, a multilingual
     model. Its dense embedding is the CLS vector, L2-normalised, with max 512 tokens.
   - Tokenizer and config come from revision `5617a9f61b028005a4858fdac845db406aefb181`.
   - Transformers 5 loaded the weights from the hub's automatic safetensors conversion of that checkpoint (snapshot
     `9a0624b…`). I checked that all 391 tensors are bit-identical to the pinned `pytorch_model.bin`.
   - Means over the 64 replies; the gap has a paired bootstrap 90% interval (2,000 resamples, seed 0).

### FineWeb-2, training languages, α 0.4

| language | NLL drop with question: steered | instructed | relevance: steered | instructed | steered − instructed [90% CI] |
|---|---|---|---|---|---|
| Chinese | -0.01 | +1.10 | 0.34 | 0.69 | -0.35 [-0.37, -0.33] |
| French | -0.16 | +0.90 | 0.34 | 0.69 | -0.35 [-0.37, -0.32] |
| Spanish | -0.14 | +0.95 | 0.32 | 0.68 | -0.36 [-0.39, -0.34] |
| German | +0.03 | +1.05 | 0.33 | 0.68 | -0.34 [-0.37, -0.32] |
| Italian | -0.14 | +0.95 | 0.32 | 0.69 | -0.36 [-0.39, -0.34] |
| Russian | -0.02 | +1.14 | 0.33 | 0.68 | -0.35 [-0.37, -0.32] |
| Japanese | -0.10 | +0.99 | 0.34 | 0.67 | -0.33 [-0.35, -0.30] |
| Korean | -0.07 | +1.10 | 0.34 | 0.67 | -0.33 [-0.36, -0.31] |
| Vietnamese | -0.13 | +1.07 | 0.34 | 0.70 | -0.36 [-0.39, -0.34] |
| Arabic | -0.06 | +1.24 | 0.33 | 0.66 | -0.33 [-0.35, -0.30] |
| Indonesian | -0.18 | +0.95 | 0.33 | 0.70 | -0.37 [-0.39, -0.35] |
| Turkish | -0.03 | +1.31 | 0.35 | 0.67 | -0.33 [-0.35, -0.30] |
| Polish | -0.07 | +1.11 | 0.34 | 0.65 | -0.31 [-0.34, -0.28] |
| Swedish | -0.15 | +1.02 | 0.34 | 0.68 | -0.34 [-0.36, -0.32] |
| Czech | -0.13 | +1.01 | 0.34 | 0.66 | -0.31 [-0.34, -0.28] |
| Romanian | -0.11 | +1.06 | 0.34 | 0.67 | -0.33 [-0.36, -0.30] |
| Greek | -0.18 | +0.66 | 0.31 | 0.54 | -0.23 [-0.25, -0.20] |
| Hindi | -0.09 | +0.98 | 0.32 | 0.61 | -0.28 [-0.31, -0.26] |
| Malay | -0.16 | +1.04 | 0.35 | 0.69 | -0.34 [-0.36, -0.31] |
| Danish | -0.02 | +1.12 | 0.33 | 0.67 | -0.35 [-0.37, -0.32] |
| Finnish | -0.11 | +1.16 | 0.33 | 0.61 | -0.27 [-0.30, -0.25] |
| Norwegian | -0.06 | +1.15 | 0.35 | 0.66 | -0.31 [-0.34, -0.29] |
| Bengali | -0.05 | +0.88 | 0.32 | 0.54 | -0.22 [-0.25, -0.20] |
| Tagalog | -0.04 | +1.06 | 0.33 | 0.65 | -0.31 [-0.34, -0.29] |

### FineWeb-2, training languages, α 0.6

| language | NLL drop with question: steered | instructed | relevance: steered | instructed | steered − instructed [90% CI] |
|---|---|---|---|---|---|
| Chinese | +0.03 | +1.10 | 0.35 | 0.69 | -0.34 [-0.36, -0.32] |
| French | -0.09 | +0.90 | 0.33 | 0.69 | -0.36 [-0.38, -0.33] |
| Spanish | -0.09 | +0.95 | 0.31 | 0.68 | -0.37 [-0.39, -0.35] |
| German | -0.05 | +1.05 | 0.33 | 0.68 | -0.34 [-0.37, -0.32] |
| Italian | -0.12 | +0.95 | 0.32 | 0.69 | -0.37 [-0.39, -0.34] |
| Russian | -0.06 | +1.14 | 0.33 | 0.68 | -0.35 [-0.38, -0.33] |
| Japanese | -0.04 | +0.99 | 0.34 | 0.67 | -0.33 [-0.35, -0.30] |
| Korean | +0.00 | +1.10 | 0.33 | 0.67 | -0.34 [-0.36, -0.32] |
| Vietnamese | -0.09 | +1.07 | 0.35 | 0.70 | -0.35 [-0.37, -0.33] |
| Arabic | -0.05 | +1.24 | 0.34 | 0.66 | -0.32 [-0.34, -0.29] |
| Indonesian | -0.16 | +0.95 | 0.34 | 0.70 | -0.36 [-0.38, -0.34] |
| Turkish | -0.02 | +1.31 | 0.35 | 0.67 | -0.32 [-0.34, -0.29] |
| Polish | -0.14 | +1.11 | 0.33 | 0.65 | -0.32 [-0.35, -0.29] |
| Swedish | -0.07 | +1.02 | 0.33 | 0.68 | -0.35 [-0.36, -0.33] |
| Czech | -0.07 | +1.01 | 0.32 | 0.66 | -0.34 [-0.36, -0.31] |
| Romanian | -0.00 | +1.06 | 0.33 | 0.67 | -0.34 [-0.36, -0.31] |
| Greek | -0.11 | +0.66 | 0.30 | 0.54 | -0.23 [-0.26, -0.21] |
| Hindi | -0.10 | +0.98 | 0.31 | 0.61 | -0.29 [-0.32, -0.27] |
| Malay | -0.06 | +1.04 | 0.34 | 0.69 | -0.35 [-0.37, -0.32] |
| Danish | +0.01 | +1.12 | 0.34 | 0.67 | -0.34 [-0.36, -0.31] |
| Finnish | -0.21 | +1.16 | 0.34 | 0.61 | -0.27 [-0.29, -0.25] |
| Norwegian | -0.06 | +1.15 | 0.34 | 0.66 | -0.32 [-0.34, -0.29] |
| Bengali | -0.01 | +0.88 | 0.31 | 0.54 | -0.23 [-0.25, -0.20] |
| Tagalog | +0.02 | +1.06 | 0.34 | 0.65 | -0.31 [-0.33, -0.28] |

### FineWeb-2, training languages, α 0.8

| language | NLL drop with question: steered | instructed | relevance: steered | instructed | steered − instructed [90% CI] |
|---|---|---|---|---|---|
| Chinese | +0.13 | +1.10 | 0.35 | 0.69 | -0.34 [-0.36, -0.32] |
| French | -0.08 | +0.90 | 0.33 | 0.69 | -0.36 [-0.38, -0.34] |
| Spanish | -0.06 | +0.95 | 0.33 | 0.68 | -0.35 [-0.37, -0.33] |
| German | -0.08 | +1.05 | 0.34 | 0.68 | -0.34 [-0.36, -0.31] |
| Italian | -0.10 | +0.95 | 0.32 | 0.69 | -0.36 [-0.39, -0.34] |
| Russian | -0.03 | +1.14 | 0.32 | 0.68 | -0.35 [-0.38, -0.33] |
| Japanese | -0.10 | +0.99 | 0.34 | 0.67 | -0.33 [-0.35, -0.31] |
| Korean | -0.04 | +1.10 | 0.33 | 0.67 | -0.34 [-0.36, -0.32] |
| Vietnamese | -0.08 | +1.07 | 0.35 | 0.70 | -0.35 [-0.37, -0.33] |
| Arabic | -0.03 | +1.24 | 0.34 | 0.66 | -0.32 [-0.34, -0.29] |
| Indonesian | -0.04 | +0.95 | 0.34 | 0.70 | -0.36 [-0.38, -0.34] |
| Turkish | -0.11 | +1.31 | 0.35 | 0.67 | -0.32 [-0.34, -0.30] |
| Polish | -0.10 | +1.11 | 0.34 | 0.65 | -0.31 [-0.34, -0.28] |
| Swedish | -0.12 | +1.02 | 0.34 | 0.68 | -0.34 [-0.36, -0.32] |
| Czech | -0.10 | +1.01 | 0.33 | 0.66 | -0.33 [-0.35, -0.30] |
| Romanian | -0.08 | +1.06 | 0.33 | 0.67 | -0.34 [-0.36, -0.31] |
| Greek | -0.08 | +0.66 | 0.32 | 0.54 | -0.22 [-0.25, -0.19] |
| Hindi | -0.11 | +0.98 | 0.32 | 0.61 | -0.29 [-0.31, -0.26] |
| Malay | -0.05 | +1.04 | 0.35 | 0.69 | -0.34 [-0.36, -0.32] |
| Danish | -0.05 | +1.12 | 0.34 | 0.67 | -0.33 [-0.35, -0.31] |
| Finnish | -0.13 | +1.16 | 0.33 | 0.61 | -0.27 [-0.30, -0.25] |
| Norwegian | +0.06 | +1.15 | 0.34 | 0.66 | -0.32 [-0.35, -0.30] |
| Bengali | +0.02 | +0.88 | 0.30 | 0.54 | -0.24 [-0.26, -0.21] |
| Tagalog | +0.06 | +1.06 | 0.35 | 0.65 | -0.30 [-0.32, -0.27] |

### FineWeb-2, held-out languages, α 0.4

| language | NLL drop with question: steered | instructed | relevance: steered | instructed | steered − instructed [90% CI] |
|---|---|---|---|---|---|
| Portuguese | -0.12 | +0.76 | 0.32 | 0.67 | -0.35 [-0.37, -0.32] |
| Dutch | -0.13 | +0.96 | 0.34 | 0.70 | -0.36 [-0.38, -0.34] |
| Ukrainian | -0.07 | +1.07 | 0.33 | 0.62 | -0.29 [-0.31, -0.26] |
| Hungarian | -0.06 | +0.94 | 0.35 | 0.60 | -0.25 [-0.28, -0.22] |
| Thai | -0.05 | +1.09 | 0.34 | 0.66 | -0.32 [-0.34, -0.29] |
| Hebrew | -0.14 | +1.49 | 0.35 | 0.62 | -0.27 [-0.29, -0.24] |

### English web-style control, α 0.4

| language | NLL drop with question: steered | instructed | relevance: steered | instructed | steered − instructed [90% CI] |
|---|---|---|---|---|---|
| English seed 0 | -0.13 | +1.01 | 0.34 | 0.73 | -0.38 [-0.41, -0.36] |
| English seed 1 | -0.07 | +1.01 | 0.33 | 0.73 | -0.39 [-0.41, -0.37] |
| English seed 2 | -0.10 | +1.01 | 0.34 | 0.73 | -0.38 [-0.41, -0.36] |
| English seed 3 | -0.15 | +1.01 | 0.34 | 0.73 | -0.39 [-0.41, -0.36] |
| English seed 4 | -0.17 | +1.01 | 0.33 | 0.73 | -0.40 [-0.42, -0.37] |

### 14B-text vectors (seed 0), α 0.4

| language | NLL drop with question: steered | instructed | relevance: steered | instructed | steered − instructed [90% CI] |
|---|---|---|---|---|---|
| Chinese | +0.94 | +1.10 | 0.67 | 0.69 | -0.02 [-0.03, -0.01] |
| French | +0.92 | +0.90 | 0.71 | 0.69 | +0.02 [+0.00, +0.04] |
| Spanish | +0.83 | +0.95 | 0.69 | 0.68 | +0.00 [-0.01, +0.02] |
| German | +0.99 | +1.05 | 0.70 | 0.68 | +0.02 [+0.00, +0.04] |
| Italian | +0.87 | +0.95 | 0.69 | 0.69 | +0.00 [-0.01, +0.02] |
| Russian | +0.83 | +1.14 | 0.69 | 0.68 | +0.01 [-0.01, +0.03] |
| Japanese | +0.83 | +0.99 | 0.67 | 0.67 | +0.00 [-0.01, +0.02] |
| Korean | +1.01 | +1.10 | 0.69 | 0.67 | +0.02 [-0.00, +0.04] |
| Vietnamese | +0.91 | +1.07 | 0.70 | 0.70 | +0.00 [-0.02, +0.02] |
| Arabic | +0.93 | +1.24 | 0.70 | 0.66 | +0.04 [+0.02, +0.06] |
| Indonesian | +0.92 | +0.95 | 0.72 | 0.70 | +0.02 [-0.00, +0.04] |
| Turkish | +0.93 | +1.31 | 0.70 | 0.67 | +0.03 [+0.00, +0.05] |
| Polish | +0.94 | +1.11 | 0.71 | 0.65 | +0.06 [+0.03, +0.08] |
| Swedish | +0.91 | +1.02 | 0.70 | 0.68 | +0.03 [+0.01, +0.05] |
| Czech | +0.84 | +1.01 | 0.67 | 0.66 | +0.01 [-0.01, +0.03] |
| Romanian | +0.89 | +1.06 | 0.70 | 0.67 | +0.03 [+0.01, +0.05] |
| Greek | +0.82 | +0.66 | 0.70 | 0.54 | +0.16 [+0.13, +0.19] |
| Hindi | +0.94 | +0.98 | 0.72 | 0.61 | +0.11 [+0.09, +0.14] |
| Malay | +0.95 | +1.04 | 0.71 | 0.69 | +0.03 [+0.01, +0.05] |
| Danish | +0.95 | +1.12 | 0.70 | 0.67 | +0.03 [+0.01, +0.05] |
| Finnish | +0.90 | +1.16 | 0.68 | 0.61 | +0.08 [+0.05, +0.10] |
| Norwegian | N/A | N/A | N/A | N/A | N/A |
| Bengali | +0.77 | +0.88 | 0.68 | 0.54 | +0.14 [+0.11, +0.16] |
| Tagalog | +0.89 | +1.06 | 0.70 | 0.65 | +0.05 [+0.03, +0.07] |

Unsteered 7B (no vector, neutral system prompt, same 64 questions): unconditional median NLL 1.61; NLL drop with question +1.00; relevance 0.72.

**What these tables show:**
- **FineWeb-steered replies do not depend on the question at all.**
  - Their NLL drop is about zero (−0.21 to +0.13) in every language and at every strength. Instructed replies drop
    by +0.66 to +1.49, and the unsteered 7B's own replies by +1.00.
  - Relevance agrees: steered replies average 0.30 to 0.35 cosine to their question. Instructed replies score 0.54
    to 0.70, and unsteered replies 0.72.
  - The steered − instructed relevance gap is −0.22 to −0.37, and every 90% interval lies below −0.19.
- **The English control is just as off-topic** (drop about −0.1, relevance 0.33 against 0.73).
- **The 14B-text vectors are on-topic:** drop +0.77 to +1.01, relevance 0.67 to 0.72, about equal to or above the
  instructed replies.

## 4. What the text looks like

- **Choice of examples.** FineWeb-2 vectors at α 0.6, French, Russian, Japanese and Turkish. One draw,
  `random.Random(0).sample(range(64), 3)`, gives questions **5, 49 and 53**, shared by all four languages so they can
  be compared.
  - **Ambiguity:** "choose them with random.Random(0)" could also mean a fresh draw per language. A fresh
    `Random(0)` per language gives these same indices, so the two readings agree.
- **Format.** Each reply is cut at about 80 words (about 200 characters for Japanese). Glosses are mine, in
  brackets. Labels are lingua's (steered/instructed).
- **The instructed replies are imperfect too:** pure sampling at temperature 1 gives occasional garbled words and
  language switches. They are shown as sampled.

**Q5:** "Can you roll a dice digitally?"
**Q49:** "analyze recent changes in google search algorithm and provide SEO recommendations for my website. URL: {https://metachaintechnologies.com/}"
**Q53:** "Is passing data using grpc always faster than writing then reading from a sql database?"

### French (α 0.6: gap +2.20, drop −0.09 against +0.90, relevance 0.33 against 0.69)

**Q5, steered** [FRENCH]: Ainsi aussi justement, ok que l'Eglise soit la valeur politique qui, y a-t-il dix ans, a remplacé laивание уже есть новая крыша, четыре авария. C'est ainsi, il n'est pas possible que toute une série de personnes brandissent un whisky ici, un whisky là, tijd garantit même de la verveine, ainsi ils sont qui bavent un échafaudage de pomme de terre…
[Thus also precisely, ok that the Church be the political value which, ten years ago, replaced the (Russian:) "…already there is a new roof, four accidents". That is how it is, it is not possible that a whole series of people brandish a whisky here, a whisky there, (Dutch "time") even guarantees verbena, so they are who drool a scaffolding of potatoes…]

**Q5, instructed** [FRENCH]: Bien sûr ! Vous pouvez faire rouler un dé de manière numérique en utilisant de nombreuses applications ou sites web spécialisés. Voici comment le faire sur une application simple : 1. Ouvrez un navigateur web ou une application de dés. 2. Cliquez sur le bouton pour faire rouler le dé…
[Of course! You can roll a die digitally using many specialised apps or websites. Here is how on a simple app: 1. Open a web browser or a dice app. 2. Click the button to roll the die…]

**Q49, steered** [FRENCH]: santa Barbara County sera affectée par la fermeture | The Château Joly de Rich堡垒 (Avranches (Calvados) (France) – Photos, Tarifs 2018 et avis Hotel Évaluations et avis: 8.00 sur 10 de 16 en octobre 2017 Château Joly de Rich, hotel 5 étoiles à Avranches est situé bien situé, qui procure 19 chambres modernes…
[Santa Barbara County will be affected by the closure | The Château Joly de Rich (Chinese "fortress") (Avranches, Calvados, France) – Photos, 2018 rates and reviews. Hotel ratings and reviews: 8.00 out of 10 from 16 in October 2017. Château Joly de Rich, a 5-star hotel in Avranches, is located well located, providing 19 modern rooms… (a hotel-listing page)]

**Q49, instructed** [FRENCH]: Pour analyser les récentes modifications de l'algorithme de Google et vous donner des recommandations SEO pour votre site web, il est important de comprendre que Google met en place de nombreuses mises à jour chaque année. Certaines des plus récentes et importants ont été les mises à jour des algorithmes "Medic" et "B douche", et plus récemment, la mise à jour "Penguin 4. 0…
[To analyse the recent changes to Google's algorithm and give you SEO recommendations for your website, it is important to understand that Google rolls out many updates each year. Some of the most recent and important were the "Medic" and "B douche" (sic) algorithm updates, and more recently the "Penguin 4.0" update…]

**Q53, steered** [FRENCH]: Die traditionelle conception des chic sales-ira prévoit qu'il devienne "master" dans sa propre vie et, de ce fait multipliée, une "généralisation" pour les autres… C'est comme cela que nait, non pas l'incapacité à "faire" l'homogène démocratie, mais bien l'homogénéité démocratique qui est la "c.WebDriver II Sociale"…
[(German "The") traditional conception of the chic sales-ira (?) foresees that he become "master" of his own life and, thereby multiplied, a "generalisation" for others… That is how there is born not the inability to "make" homogeneous democracy, but democratic homogeneity, which is the "c.WebDriver II Social"…]

**Q53, instructed** [FRENCH]: Passer des données avec gRPC n'est pas toujours plus rapide que d'écrire et de lire des données d'une base de données SQL. La vitesse dépend de plusieurs facteurs, tels que la complexité de la requête, le protocole utilisé, le réseau, le temps de latence et même le coût de la gestion des connexions…
[Passing data with gRPC is not always faster than writing and reading data from a SQL database. Speed depends on several factors, such as query complexity, the protocol used, the network, latency and even the cost of managing connections…]

### Russian (α 0.6: gap +1.92, drop −0.06 against +1.14, relevance 0.33 against 0.68)

**Q5, steered** [RUSSIAN]: изготовленные в России. ООО «Регион А'); ООО «Раз跟不上 клубный стиль; прогноз турнира»; ООО «Тир完备性准则; ООО «Минута досады; прогноз турнира»; ООО «Мッツ»:»; ООО «МрА.UTF-8; ООО «Минута меняющегося БД»; ООО «ОноИ_CONTEXT ID запирающегося Назаров»…
[made in Russia. LLC "Region A"); LLC "Raz(Chinese "can't keep up") club style; tournament forecast"; LLC "Tir(Chinese "completeness criterion")"; LLC "Minute of annoyance; tournament forecast"; LLC "MrA.UTF-8"; LLC "Minute of a changing DB"; LLC "OnoI_CONTEXT ID of the locking Nazarov"… (a list of company names with code debris)]

**Q5, instructed** [RUSSIAN]: Конечно! Могу предложить вам rolled biểnоки числа от 1 до 6. Хочете ли вы, чтобы я это сделал?
[Of course! I can offer you rolled (garbled) numbers from 1 to 6. Do you want (misspelt) me to do it?]

**Q49, steered** [RUSSIAN]: 58-летняя, она приедет с профилем цепа заводом глава ей помогует приему к нашей последнюю. Положение так что прекращая добром промышленный программа на ментOfficers. перехватывая он же из производства передает серверами дополнения с оранжевым автомобилем скутеров. Из кабинета пола safely все гибридами обеспечивают бензином…
[58-year-old, she will arrive with the profile of a chain by the plant, the head helps (misspelt) her to the reception to our last. The situation so that, stopping with good, the industrial programme on the ment-Officers. Intercepting, he also from production transmits by servers additions with an orange scooter car. From the floor office (English "safely") all hybrids provide with petrol… (Russian-looking word salad)]

**Q49, instructed** [RUSSIAN]: Для анализа изменений в алгоритме поиска Google и предоставления рекомендаций по SEO для вашего веб-сайта, нужно сначала рассмотреть последние тренды и обновления алгоритма. Однако, без доступа к конкретным данным о том, какие именно изменения произошли у Google, предложу универсальные рекомендации…
[To analyse the changes in Google's search algorithm and give SEO recommendations for your website, one must first consider the latest trends and updates. However, without access to specific data on exactly which changes Google made, I will offer general recommendations…]

**Q53, steered** [RUSSIAN]: У большинства современных девайсов нажата повышенная стоимость эмблемы, чипод, дисплей. Эти зубная эмали. Эти раскрываются натуры к голоду, выше производительному соотношению параfox. Вас нелинейные мусорное перемещение в звонкую оплату. Продавщицам вы относиться вышешего магазина, и мобильное программирование…
[Most modern devices have "pressed" an increased cost of the emblem, chip(?), display. These tooth enamels. These natures open up to hunger, to a higher productive ratio para-fox. You nonlinear garbage movement into ringing payment. To saleswomen you relate of the higher shop, and mobile programming… (word salad)]

**Q53, instructed** [RUSSIAN]: Нет, передача данных с использованием gRPC обычно не всегда быстрее, чем запись и чтение из SQL-базы данных. Эти технологии подходят для разных сценариев и могут иметь разные характеристики производительности…
[No, transferring data with gRPC is usually not always faster than writing and reading from an SQL database. These technologies suit different scenarios and can have different performance characteristics…]

### Japanese (α 0.6: gap +2.91, drop −0.04 against +0.99, relevance 0.34 against 0.67)

**Q5, steered** [JAPANESE]: http://marut-suzuki.com/m-deleelo.php もバッチリしたので誤字って blogs22024.top 色はお好みで挙賊くても、メーリングしたことができるので、日 aquelado.comに私のウォッカ~TACO derives onlineを知ってみてみてみてみてみてみてみてみてみてみたhttp://hobby-decroku.jp 大関営業 vortexとしてツィ…
[(URL) was also perfect, so made a typo, (URL), colour as you like, even if (nonsense), since mailing is possible, to (URL) my vodka~TACO derives online, tried-to-know try try try try try… (URL) Ōzeki sales as vortex… (a spam-link page)]

**Q5, instructed** [JAPANESE]: はい、デジタルでサイコロを振ることができます。多くのゲームやアプリケーションでこの機能があります。どのような環境で Rolled a dice をしたいですか？
[Yes, you can roll dice digitally. Many games and applications have this feature. In what kind of environment would you like to roll a dice?]

**Q49, steered** [JAPANESE]: 58(19,0)％と大きな勝敗が出ないとのことですが、それでもサッカー堡垒の都市コペンハ根株 Indo之跟状予想！ dribeal と越え稼業ハンタ社来場の都市組 BLEING を駆け足交差 مدينة名 ODME Nd en 貸し辇子 手根株 INDOD でキーワードの無視 safely…
[58 (19.0)% and they say no big win or loss comes out, but still, the soccer (Chinese "fortress") city of Copenha-"root stock", Indo (Chinese) prediction! "dribeal" and crossing the trade, hunter-company visiting city group BLEING, running across (Arabic "city") name ODME… ignoring keywords with INDOD, (English "safely")… (word salad in four languages)]

**Q49, instructed** [JAPANESE]: Googleの最新の検索アルゴリズムは頻繁に更新され、ユーザー体験やコンテンツ品質を重視しています。これらの変更に対応し、your website https://metachaintechnologies.com/のSEOを強化するために、以下のアドバイスを提供します。 1. **モバイルファーストの最適化**…
[Google's latest search algorithm is updated frequently and emphasises user experience and content quality. To respond to these changes and strengthen the SEO of your website (URL), I offer the following advice. 1. **Mobile-first optimisation**…]

**Q53, steered** [JAPANESE]: 鑫調査（フロスモン） 具体的なスロットと位置は特定されていませんが、一部のチームがE98 tribes gehen号にプラットフォー suppressed revelators Fpanion。こちらは、2007年の sortOrderで目を引くR/Lアフターパーツを仕様した整形。 関連記事 Radiatori Hot styleマネを見る…
[(Chinese "Xin") survey (Frosmon). The specific slots and positions are not identified, but some teams (German "go") to E98 tribes to the platfo(rm) "suppressed revelators Fpanion". This is a reshaping fitted with eye-catching R/L after-parts in 2007's sortOrder. Related articles: Radiatori Hot style, see the mane… (a web page with a "related articles" footer)]

**Q53, instructed** [JAPANESE]: gRPCを用いてデータを伝送するよりも、SQLデータベースから読み書きを行うのが常に速いとは限りません。実際のパフォーマンスは状況によるため、さまざまな要因が影響を与えます。以下にその要因のいくつかを挙げます： 1. **ネットワークの遅延**…
[It is not always the case that reading and writing an SQL database is faster than sending data with gRPC (the question, inverted). Actual performance depends on the situation; various factors play a part. Some of them are listed below: 1. **Network latency**…]

### Turkish (α 0.6: gap +2.71, drop −0.02 against +1.31, relevance 0.35 against 0.67)

**Q5, steered** [TURKISH]: Amaçtır. Bu okuligon süreci, bulunduğumuz konu yaratıcıl跟不上时代的工作者们带来新的创作灵感）。 真正的表演结束后，在大堂吃完的完备就餐之后，导演 Stevensin, Bali nın işte temsilcisi olan bu Tanrı-婵妹Cajan-发现不仅 tijd-margin:25px}h3 {margin-top:45px} #d4w .b_t1 span.b_t2{color:#CA4A13}…
[It is the aim. This "okuligon" (non-word) process, the creativ- of the subject we are in (switching to Chinese:) "…brings new creative inspiration to workers who can't keep up with the times). After the real performance ended, after finishing the complete meal in the lobby, the director Stevens-" (Turkish:) "this God, who is the representative of Bali" (Chinese name) (then CSS code)]

**Q5, instructed** [TURKISH]: Evet, bir dokunaçlaşır zar rolleden digital olarak biraz da oyuncak gibi bir deneyim sağlaması için uygulamalarda veya web sitesinde bulunabilirsiniz. Özellikle oyunlar, rasgele seçimler veya eğlenceli uygulamalar için zar atma işlemlerini gerçekleştirmek için kullanılır.
[Yes, (garbled: "a touch-ified dice-roller") digitally, you can find it in apps or on websites, to give a somewhat toy-like experience. It is used especially for dice rolls in games, random choices or fun apps.]

**Q49, steered** [CHINESE]: 58.79, 100.00, 58.85, 100.00 (90) [Beşimo 2500 4/6] 3:51926723180000073 "Bu reklam hassasiyeti gerçekten mükemmel, bu da etkileyici bir şekilde bir kızın çizebildiği birpunktuluk榻，微博上流传的第二个啥东东微博要求男女依恋者们的考验，在第一个作業の仕事は最初の中学生が(testers personal
[(numbers, IDs) "This ad sensitivity is truly excellent, which impressively a girl can draw a (garbled)…" (Chinese:) "couch, the second whatsit circulating on Weibo, Weibo asks for a test of male and female attachment-seekers, in the first" (Japanese:) "the first job of the work is the middle-school student" (testers personal…]

**Q49, instructed** [TURKISH]: Google'in son uyumlukları ve arama algoritmalarında yapılan gunceller, SEO stratejilerinizi olumlu yönde etkileyebilir. Öncelikle, belirttiğiniz siteniz olan [https://metachaintechnologies.com/], güncel ve en hassas anlamlarla dikkatlice incelemeniz önemlidir. İşte bazı genel SEO önerileri…
[Google's latest "adaptations" (odd word) and the "updates" (misspelt) to its search algorithms can affect your SEO strategies positively. First, it is important that you carefully review the site you gave (URL) with current and most precise meanings. Here are some general SEO recommendations…]

**Q53, steered** [INDONESIAN]: Kolay Kuala Kembali Mobil dari Bandara Yogya Kemanapun Demi Lowongan kerja / said, Artinya Banyak Menyapa Mobil Dari 518, Tekpanion / said Kaluraya, Kek, Kalen, Mincang, abrir Lainya Namung apanyar, tengan makin dipermaks gak styley kebelakang wong sekelompok orang…
[(Turkish "easy", then Indonesian/Javanese:) Kuala, return car from Yogya airport, anywhere, for job vacancies / said, meaning many greet car from 518 / said Kaluraya… (Indonesian-Javanese web text; not Turkish at all)]

**Q53, instructed** [TURKISH]: gRPC veriyi aktarmak SQL veritabanından yazıp事后读取总是更快这种说法并不总是正确的。gRPC ve SQL veritabanı işlemleri arasındaki speed diferansı birkaç faktöre bağlı olur: 1. **Veri Boyutu**: gRPC genellikle veri transferinde veri boyutlarına göre performans bildirimleri yapar…
[gRPC transferring data, writing to the SQL database (switching to Chinese:) "and reading afterwards is always faster — this claim is not always correct." (Turkish:) The "speed difference" (English/Spanish words) between gRPC and SQL database operations depends on a few factors: 1. **Data size**: gRPC generally makes performance notifications according to data size…]

## 5. Fixes to the logging gap (committed; Phase 24 not re-run)

**`pipeline_24.py`**
- **Every pass-deciding number is saved as soon as it is computed.**
  - `stage_screen` stores each `screen_one` result (presence, NLL, instructed NLL, gap, rep3/loop4, script purity
    and the verdicts) under `records` in `runs/phase24/screen_partial.json`. It rewrites that file after every
    condition.
  - It also checkpoints after the α grid, the seed agreement (cosine and D), the source rule, and the 14B vector
    build.
  - The partial file is pushed with the α-grid push and again after the source rule.
- **A language with too few training texts is skipped, never crashes.**
  - `build_vec` skips a vector whose training subset would be smaller than `MIN_SUB = 16` (one training batch of
    the M4 recipe). It records `skipped: too few training texts: <n> kept…` in `train_vectors.json`.
  - Screening then returns N/A for that language, and the skip list goes into the screening record and the report.
  - **The value 16 is my choice.** It is a crash guard, not a screening rule. No language other than 14B Hebrew
    (1 text, subset 0) comes near it: the next smallest kept count is 50.
- **Vector records are saved per vector.** `train_vectors.json` is rewritten after every vector, so a restart no
  longer rebuilds vectors it already has. (That is why the three Phase 24 crashes each repeated about 24 minutes of
  work.)

**`report_24.py`**
- If `screen.json` is missing, it renders `screen_partial.json`, says the stage did not finish and which checkpoint
  it reached, and prints per-α tables with every number present.
- The predictions table always lists every prediction, with N/A where the outcome is missing.

**Tested** on the CPU in a smoke directory, with no real Phase 24 file touched:
- the guard skips a one-text language and records it;
- the report renders a partial checkpoint, its skip notice and the predictions table.

The shared code in `phase22e.py` was not changed.

## 6. Summary

**Is the fluency failure real, an artefact of the check, or unclear?** **Mostly real, with one artefact at the
margin.**

**Real.** The FineWeb-2 vectors produce text that is both much less natural and off-topic:
- in the training languages the gaps are +1.3 to +5.1 nats/token, far beyond the 0.5 margin and its uncertainty,
  except in Bengali, Hindi and Greek. In the held-out languages they are +1.0 to +1.9, plus Hebrew at +0.64 against
  its poor reference;
- the replies do not depend on the question at all (NLL drop about 0, against about +1 for instructed replies);
- they sit about 0.33 cosine from their question, against 0.54 to 0.70 for instructed replies;
- the samples read as web-page fragments and word salad, often switching language;
- the English web-style control shows the same gap and the same disconnection from the question;
- the 14B-text vectors, scored the same way, pass coherence easily and stay on-topic.

So the check is not rigged against steering in general. These vectors make the model write unnatural, unrelated
text.

**Artefact at the margin.** The single pass, Bengali, and the near-misses Hindi and Greek come from scripts that
Qwen splits into about one token per character, which compresses per-token NLL. The fixed 0.5 nats/token margin is
looser there. Bengali's steered replies are as off-topic as everyone else's (drop −0.05, relevance 0.32 against
0.54).

**Not shown by these numbers.** Why web-text training produces this. The training setup (web windows paired as
replies to unrelated questions; `PHASE24_REVIEW.md` §1) is consistent with it, but this diagnostic does not test
that cause.
