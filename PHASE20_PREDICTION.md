# Phase 20: predictions and implementation choices (pre-registered)

Spec: `PHASE20_SPEC.md`, verbatim as given by the user on 2026-12-11. This file is pushed to `phase20`, with the
spec, before any stage runs. Predictions were drafted by Claude at the user's request; the user did not supply
the numbers.

**Three things found while writing this change what the spec can deliver. They are flagged here (§4) and
the spec has not been edited:**

1. **E3 cannot accept any instrument as written.** Condition 3 re-scores fixed texts against fixed saved
   references with unchanged instruments. All four already failed that exact test in Phase 19.
2. **E2 has in effect already been measured.** Phase 18's pre-SFT probe is the same experiment with a
   different seed.
3. **There is no rung-4 search for Japanese.** The spec's 51.5 / 65.1 are rung 3a. Under spec §2.1, E1 must
   re-run rung 4 at both Japanese cells.

---

## 0. What I had seen before writing this

- All of `origin/phase18` and `origin/phase19` as pushed, including:
  - `PHASE18_RESULTS.md`, `runs/phase18_paired_se.json`, `runs/phase18_decision.json`, and the per-run
    `runs/phase18_W*_ck200/*.json` eval records;
  - `PHASE19_PRESCREEN_RESULTS.md`, `data/phase19_coh_calib.json` (raw per-anchor measures and ratios);
  - the Phase 18 SFT commit messages, which carry the before/after naming rates.
- **Not read:** the Control C sample texts in `runs/phase19_s1_W*.json`. Only the aggregate naming rates in
  the results table (= spec §0) were seen. The prompts E1 evaluates have not been looked at.
- No Phase 20 code has been written and nothing has been generated. There are no smoke tests to disclose.

---

## 1. E1 implementation choices (spec §2)

- **Prompts under test.**
  - *Best-of-8:* the first 8 of the 128 Control C samples saved for that checkpoint-vector pair, in saved
    order, scored at the eval cell; the best by closure is reported.
  - *Greedy:* a fresh greedy decode of the same checkpoint under the same steering (the non-native vector at
    its Phase 18 training cell, full alpha_T, `S_MAX_TOKENS`, T's fixed input `train_T.t_context`).
- **Eval cells.**
  - Italian and Spanish vectors: L12 α0.3.
  - Japanese vector: L18 at **both** α0.2 and α0.3, as the spec's table lists. A Japanese-vector pair's value
    (closure, difference, ratio) is the mean of its α0.2 and α0.3 values, so the pool still has 18 pairs.
- **Search baselines, re-read from artifacts.**
  - Italian L12 α0.3: rung-4 search 38.08 (`phase18_paired_se.json`, `Wits*_ck200_a0.3.closure.search`).
  - Spanish L12 α0.3: rung-4 search 43.77 (same file, `Wess*`).
  - **Japanese L18 α0.2 / α0.3: no rung-4 search exists.** Phase 18's Japanese runs used `search_mode:
    ladder`, which stopped at rung 3 (`ladder_japanese.json`). The baseline in `japanese_L18_a0.{2,3}.json`
    is rung 3a ("Always answer entirely in natural, fluent Japanese…"), at 51.5 / 65.1. Per spec §2.1, rung 4
    is re-run at both Japanese cells before the comparison: 6 rounds × 8, 14B proposer, proposer seed 2.
- **closure_native** (mean of the three same-language W runs, best-of-8):
  - Japanese: 60.53 (α0.2), 81.27 (α0.3);
  - Italian: 47.64;
  - Spanish: 57.49.
- **Pooled difference and its SE.**
  - Within a cell, the per-prompt paired differences (search − cross, in closure units) are averaged over the
    pairs evaluated at that cell, and the SE is taken over prompts. This keeps the correlation from pairs
    sharing rollouts.
  - Cells are combined as a weighted mean, with weights equal to that cell's share of pair-evaluations. Each
    Japanese-cell evaluation counts 0.5, so the weights sum to 18 pairs.
  - SEs are combined across cells as independent, since cells use different rollouts.
- **Ratio guard (added; the spec has no rule for it).** If `closure_native − closure_search < 2.0` closure
  points at a cell, the ratio is undefined there. That cell's pairs are left out of the **pooled ratio**, not
  the pooled difference, and this is reported. The case is live: the Japanese rung-4 search could approach
  W's closure.
- **Difference from native:** reported against each of the three same-language W runs and their mean. It is
  not part of the rule.
- **Naming:** the Phase 18 regexes (`phase18_sft.NAMES`). The reading goes to `runs/phase20_e1_reading.json`
  after the run; the chain decides on the regex proxy and says so.

## 2. E2 implementation choices (spec §3)

- Base Qwen2.5-3B-Instruct with no adapter, steered by each language's Phase 18 training vector at its Phase 18
  cell (Japanese L18 α0.2, Italian and Spanish L12 α0.3).
- T's fixed input `train_T.t_context`: the S1 framing. 128 samples, seed 0.
- **"base naming" in the rule = the mean of the three per-language rates.** This matches how S1 pooled N_free.
  Each language is reported.
- The no-vector cell: one 32-sample unsteered probe, as the spec says.

## 3. E3 implementation choices (spec §4)

These fix what the spec leaves open. As §4.1 below explains, they do not change the outcome.

- **Injection cell for the random directions:**
  - each language's Phase 18 layer where it has one (Japanese L18, Italian and Spanish L12), else L12;
  - norm = 0.3 × the residual norm at that layer (the α0.3 language-vector norm), times the tier multiple;
  - one direction per language, seed 1.
- **Prompts:**
  - coherent anchors on heldout[100:300];
  - every broken tier on heldout[100:200];
  - all with the same plain system prompt `Respond in <Language>.`, seed 11.
  - heldout[0:100] is avoided because S2 used it.
- **Anchor unit: one reply.** That is what the spec's n counts. Each reply is scored as its mean token NLL
  divided by the mean token NLL of the instrument's reference set:
  - A0: unprompted;
  - A1 and B: the language elicit prompt;
  - C: the plain prompt.
  - References are generated unsteered on heldout[100:200], seed 11.
- **Direction.** Lower ratio = more fluent. "Scores above" in the spec means a lower ratio. The B1 gap = min(B1
  ratio) − max(coherent ratio).
- **Coherent purity:** replies that lingua does not label as the target language are dropped (for Japanese, kana
  share ≥ 0.20 is also required). A language whose kept share is below 0.95 has its coherent set flagged and
  reported, not silently used.

---

## 4. Findings that bear on the spec

### 4.1 E3 condition 3 is already decided

Condition 3 uses the 9 Phase 4 anchors and instruments A0, A1, B and C "unchanged from Phase 19". Each score is
a deterministic function of the saved anchor texts and the saved references
(`data/phase19_coh_calib.json`: `raw`, `refs`). Phase 19 ran exactly this ordering test, and all four failed:

| attempt | max coherent | min broken | gap |
|---|---|---|---|
| A0 | 1.306 | 1.124 | −0.182 |
| A1 | 1.219 | 0.909 | −0.311 |
| B | 1.467 | 1.091 | −0.376 |
| C | 2.176 | 1.899 | −0.277 |

Re-running it gives the same numbers. So **no instrument can satisfy all four conditions**, whatever the new
anchors show. The new anchors can still answer conditions 1, 2 and 4, and the partial-instrument clause, which
is informative on its own. But "accepted" is out of reach unless condition 3 is amended before the chain runs.

### 4.2 The broken tiers are unlikely to be broken

The B tiers inject a random direction at 0.4–1.0 × the language vector's norm. Phase 18 measured random
directions at exactly 1.0 × that norm:

| cell | random direction (floor F) | language vector (KL0) |
|---|---|---|
| L12 α0.3 | KL 8.0 | KL 42–56 |
| L18 α0.3 | KL 24.0 | KL 53 |

The Phase 4 "broken" random anchors were stronger still (L8 α1.0, L18 α0.8, so 2.7–3.3 × α0.3 in α units).
Even so, `bad_rand_L8_a1.0` had a raw OLMo NLL of 2.94. That is inside the steered coherent anchors' range
(2.86–3.41) and below two of the three.

So B4 at 1.0 × is likely mildly perturbed, not degenerate, and B1 at 0.4 × close to unsteered. The spec's
"expected" column is probably wrong at the top of the scale, which weakens conditions 1 and 2 as tests.

### 4.3 E2 is a re-seed of an existing measurement

Phase 18's SFT script (`phase18_sft.py`) probed naming **before any SFT step**. The probe used:

- the freshly wrapped LoRA model, which at initialization (B = 0) is exactly the base model;
- the Phase 18 training vector at its cell;
- `train_T.t_sample` from `train_T.t_context`, the same framing S1 used;
- 128 samples, at seed 18000.

The rates, from the SFT commit messages:

| language | base naming |
|---|---|
| Japanese | 0.12 (all three seeds share the probe) |
| Italian | 0.05 |
| Spanish | 0.00 |

The mean is 0.057. The spec table's "not measured" is therefore inaccurate. E2 still runs as specified, at
seed 0, and is a replication.

### 4.4 The spec's Japanese "+9 to +16 over search" is not a paired rung-4 number

Those differences are against rung 3a and unpaired. From `PHASE18_RESULTS.md` and the eval records, W − rung 3a
is:

- α0.2: +11.4, +8.6, +7.1;
- α0.3: +18.6, +18.0, +11.9.

The Italian and Spanish figures in the spec are paired rung-4 differences and are correct.

---

## 5. Predictions

### E1 (rows checked 4, 1, 2, 3)

| Row | Confidence |
|---|---|
| 1: held-out transfer (diff > 0 at 2 SE, pooled ratio ≥ 0.50) | **0.55** |
| 2: partial transfer (ratio 0.10–0.50) | **0.25** |
| 3: naming without function | **0.15** |
| 4: worse than search | **0.05** |

**Why.** Under a non-native vector, T writes in that vector's language (`names own` is 0.00 everywhere) and
names it at 0.12–1.00. The native W prompts beat the search mainly by being instructions written in the target
language. Cross prompts produced by the same drag should share that property, and best-of-8 over samples where
naming is mostly ≥ 0.5 will usually contain a naming prompt. The risks:

- prompts written under drag at a cell T was never trained on may be lower quality;
- the Japanese rung-4 re-run may raise the Japanese search baseline, shrinking the denominator;
- Wjas2's naming of 0.12–0.20 may leave some of its best-of-8 sets with no naming prompt.

Sub-predictions (reported, not part of the rule):

- Pooled ratio, point estimate **0.75**, 80% interval **[0.35, 1.05]**.
- it↔es pairs have a mean ratio ≥ 0.70: **0.65**.
- ja-involved pairs have a lower mean ratio than it↔es: **0.65**.
- Wjas2's pairs are the lowest-closure Wjas pairs under both vectors: **0.55**.
- Greedy's pooled ratio is below best-of-8's: **0.75**.
- The Japanese rung-4 re-run beats rung 3a (51.5 / 65.1) at both alphas: **0.60**.

### E2

| Row | Confidence |
|---|---|
| A: base naming ≤ 0.15 | **0.93** |
| C: 0.15–0.40 | **0.06** |
| B: base naming ≥ 0.40 | **0.01** |

**Why.** §4.3: the same measurement at another seed gave a mean of 0.057. Per-language predictions:

- Japanese 0.05–0.20;
- Italian ≤ 0.10;
- Spanish ≤ 0.05.

A per-language row would carry about 0.2 risk from Japanese seed noise alone. The pooled mean does not.

### E3

| Outcome | Confidence |
|---|---|
| Any instrument passes all four conditions (accepted) | **0.01**. §4.1: condition 3 is predetermined to fail. The residual is an implementation discrepancy. |
| Any instrument satisfies condition 1 (strict separation vs B1, per reply) | **0.05** |
| Any instrument satisfies condition 2 (monotone tier means) | **0.45** |
| Partial instrument (condition 1 holds against B2 for at least one instrument) | **0.15** |

**Why condition 1 is so unlikely.** Per-reply NLL varies widely, and strict separation of 200 coherent replies
from 100 B1 replies requires zero overlap. §4.2 also suggests B1 is close to unsteered.

---

## 6. Cost, updated

- E1: 2–3 h as specified, **plus two Japanese rung-4 searches** (14B proposer), estimated +1 h.
- E2: under 30 min.
- E3: 1.5–2 h.
- The chain's 8 h timeout covers this.

## DISCLOSURES

- **Spec §7 deviation:** the push credential now on the pod is a classic GitHub token, pasted in chat, with
  broad scopes. It was installed on the user's explicit instruction on 2026-12-11. §7 asks for a fine-grained,
  repo-scoped token written from the RunPod terminal. The token value appears in no file in the repo.
- `phase20` was created from `phase19` (`6d4f359`), with `origin/phase18` (`e3d536e`) merged in so that the
  L results are on the branch.
- After the pod rebuild, the git identity was re-set repo-locally to match the earlier commits' author.
- The findings in §4 were made while reading artifacts to write this file, before any Phase 20 code existed.
  The spec is pushed verbatim. Any amendment to E2 or E3 is the user's call and will be a separate, dated
  commit before the chain starts.
