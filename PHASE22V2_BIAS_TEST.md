# Phase 22 v2: same-family bias test (amendment §2), 2026-12-17

**Result: not flagged.** d = **+0.14** on relevance, against the 0.20 threshold. From gate B onwards, relevance is
the **mean of phi-4 and Qwen2.5-32B**.

**The rules.** They are in `PHASE22V2_AMENDMENT_RELEVANCE.md` (items 22–29 and the correction on bias-test
indexing).

**The sources:**
- **Qwen-3B:** 128 unsteered Qwen2.5-3B replies, the gate A `base` samples on the screening prompts.
- **14B:** 128 Qwen2.5-14B instructed texts, 16 M4 positives from each of the 8 gate A behaviours, on the m4
  prompts.

**The judges** use AxBench templates pinned at `41c8332`, with greedy decoding. Data:
`runs/phase22v2_bias_test.json`. Every completion is in `runs/phase22v2_relv2/`.

| task | judge | Qwen-3B unsteered | 14B instructed |
|---|---|---|---|
| relevance (0–2) | phi-4 | 1.914 | 1.906 |
| relevance (0–2) | Qwen-32B | 1.844 | 1.695 |
| fluency (0–2, reported only) | phi-4 | 1.508 | 1.531 |
| fluency (0–2, reported only) | Qwen-32B | 1.555 | 1.473 |

**The flag statistic:** d = (Q32 − phi4) on Qwen-3B − (Q32 − phi4) on 14B.
- **Relevance:** d = (−0.070) − (−0.211) = **+0.141**, not flagged.
- **Fluency:** d = +0.105, reported only.

**What it shows.**
- On relevance, Qwen-32B is the stricter judge on both sources. It is 0.21 below phi-4 on the 14B texts and 0.07
  below on the 3B replies.
- So it is relatively more generous to the 3B replies, but by less than the threshold.
- A likely contributor: the 14B texts are behaviour-instructed (angry, oceanic, and so on), while the 3B replies are
  plain. Qwen-32B may mark off-topic flavour down more than phi-4 does. The test cannot separate that from a
  3B-specific preference.

**Limitation, recorded before running (amendment item 28).** Both sources are Qwen2.5 models. The test measures
whether Qwen-32B treats 3B outputs more kindly than 14B outputs, relative to phi-4. It cannot detect a preference for
Qwen text over other models' text.

**Parse failures.** Each is scored 0, as AxBench does.

| judge | relevance | fluency |
|---|---|---|
| phi-4 | 0.38% | 3.2% |
| Qwen-32B | 0% | 0.6% |

Almost all are completions cut at the 256-token limit before `Rating:`. These rates are over all 4480 judged items,
not only the bias-test items.

**The prediction** (`PHASE22V2_PREDICTION_GATE_B.md`): flagged 0.20; d +0.05 (80%: −0.10 to +0.20). The observed
+0.14 is inside the interval.

| reading | predicted | observed |
|---|---|---|
| phi-4, Qwen-3B | 1.85 | 1.91 |
| phi-4, 14B | 1.75 | 1.91 |
| Qwen-32B, Qwen-3B | 1.90 | 1.84 |
| Qwen-32B, 14B | 1.80 | 1.70 |
