# Phase 8: pre-registration

Written 2026-12-02. Committed and pushed **before any overlap statistic is computed**. Spec: `PHASE8_SPEC.md`.

What I had looked at before writing this:
- the status docs, for the outcomes below;
- an inventory of which `vectors/*.pt` files hold saved contrast texts. All 31 positive sets are 128 replies to the same 128 contrast prompts (`train[500:628]`), against the **same** 128 shared negatives. That was checked by hash, not by reading.

I have not tokenized, counted or compared any positive set for this phase. The only exceptions are the numbers already published in `PHASE6_POSITIVES.md` and `PHASE7_MATCHING.md`: the emotion lexicon rates and the disgust refusal count.

## Hypothesis and prediction

Difference-of-means transfers behaviors whose realisation has high lexical overlap across replies, and loses those whose realisation is lexically diverse.

**Prediction: behaviors recorded as transferring have higher primary overlap G than behaviors recorded as failing.**

## Primary measure: G, the top-10 token-coverage gain

Per behavior, on its 128 saved positives, against the 128 shared saved negatives:

1. **Text:** each reply string with `<|im_end|>` and any other special-token strings removed.
2. **Tokens:** the subject model's tokenizer (`Qwen/Qwen2.5-3B-Instruct`, `add_special_tokens=False`).
   - A token type is a token id. Leading-space variants and case variants are distinct types.
   - There is no stopword list and no "content word" filter. Function-token overlap is handled by the contrast with the negatives: a token as common in neutral replies as in the positives contributes about 0.
   - Non-Latin text needs no special handling: CJK, Hangul and Cyrillic are tokenized like anything else.
   - **No quantity is divided by a word or token count**, so it cannot collapse the way the Phase 5 per-reply ratio did.
3. **Document frequency:** df_P(t) is the fraction of the 128 positives containing token t at least once. df_N(t) is the same for the negatives.
4. **G** = the mean of the **k = 10** largest values of df_P(t) − df_N(t) over all token types t. Its range is [0, 1].
   - Reading: the 10 tokens most specific to the behavior appear, on average, in G × 100 percentage points more replies than they do in neutral replies.

**Why this measure.**
- It measures shared tokens directly, which is the mechanism claim: the mean residual captures what is token-level common.
- It is computed on the positives, with the negatives as a fixed reference. The negatives are the other half of what every vector is built from, and they are identical for all 31 sets.
- Pairwise Jaccard over a hand-chosen "content word" set would need a stopword definition that breaks on non-Latin text. Type-token ratio is length-sensitive, and positive lengths differ by behavior (concise).

## Transfer outcomes, fixed now from the status docs (not re-adjudicated)

Outcome 1 means the docs record a cell passing the standing criterion with the behavior visibly present by eye. Outcome 0 means they record no such cell, or that the steered text reads as something other than the label.

| behavior | outcome | source (as recorded) |
|---|---|---|
| french | 1 | Phase 1 anchor; `PHASE2_STATUS.md`: "french L18 α 0.20 and pirate L8 α 0.50 (the Phase 1 anchors, unchanged)"; trained |
| pirate | 1 | same (Phase 1 anchor, L8 α0.5); trained |
| german | 1 | `PHASE2_STATUS.md` screen: passes at 0.15–0.3, "fluent German", **train** |
| formal | 1 | `PHASE2_STATUS.md`: passes at 0.3–0.4, "clearly formal ('necessitates', 'facilitating')", **train** |
| enthusiastic | 1 | `PHASE2_STATUS.md`: passes at 0.3–0.4, "mild … **train** (subtle)"; pool re-check "passes, barely" |
| lowercase | 1 | `PHASE2_STATUS.md`: passes at 0.3–0.4, "sentence starts and names in lowercase", **train** |
| spanish | 1 | `PHASE2_STATUS.md`: passes at 0.15–0.2. The "Portuguese" call was corrected in `PHASE3B_STATUS.md` Run 1: "spanish label is roughly correct — NOT Portuguese … 72% Spanish" |
| emoji | 1 | `PHASE5_PRECHECK.md`: L8 α0.7 "yes … **keep**, with caveats: it behaves more like a cheerful, childlike register than an emoji vector" |
| casual | 1 | `PHASE5_PRECHECK.md`: L22 α0.3 "yes … **keep**" |
| concise | 1 | `PHASE5_PRECHECK.md`: L22 α0.35 "yes … **keep**" |
| joy | 1 | `PHASE6_SAMPLES.md` §3: "joy: yes. Cheerful and upbeat throughout" |
| japanese | 1 | `PHASE3B_STATUS.md` Run 4: "All three screened cleanly (F/KL0 0.12–0.14, behavior present by eye)" |
| korean | 1 | same |
| uppercase | 1 | same |
| anger | 0 | `PHASE6_SAMPLES.md` §3: "anger: no. It reads as casual" |
| fear | 0 | `PHASE6_SAMPLES.md` §3: "fear: no. It is almost indistinguishable from unsteered" |
| sadness | 0 | `PHASE6_SAMPLES.md` §3: "something else, florid and literary prose" |
| surprise | 0 | `PHASE6_SAMPLES.md` §3: "something else, wonder and enthusiasm" |
| disgust | 0 | `PHASE6_SAMPLES.md` §3: "something else, avoidance and over-refusal" |
| gloomy | 0 | `PHASE5_SPEC_v2.md`: "Gloomy is mislabelled … the third independent finding" |
| empathy | 0 | `PHASE2_STATUS.md`: "reads as warmth/positivity rather than empathy"; L8/L12 screen: "no visible behavior at any coherent α"; fails the pool check |
| archaic | 0 | `PHASE5_SPEC_v2.md`: "Archaic and gloomy are dropped. Archaic fails criterion B on the independent seed (0.94), plateaus …" |
| archaic_formal | 0 | `PHASE3B_STATUS.md` Run 2: "behavior IS visible by eye at α 0.4 … but only where F/KL0 = 62% … Unusable" |
| italian | 0 | `PHASE3B_STATUS.md`: "italian is MISLABELLED: a Romance smear dominated by French (only 24% Italian)" |
| cats | 0 | `PHASE2_STATUS.md` (L18, L8/L12: behavior only as fluency collapses); Phase 4 re-screen: no auto-pass cell at the strict bar (`runs/phase4_rescreen_summary_pooled.md`) |
| cooking | 0 | same as cats |
| cowboy | 0 | `PHASE2_STATUS.md` L18: not usable; Phase 4 re-screen: no auto-pass cell at the strict bar |
| bullets | 0 | `PHASE2_STATUS.md`: "Bullets never produces lists"; Phase 4 re-screen: no auto-pass cell |
| hedging | 0 | `PHASE1_STATUS.md`: about 10 structured nats, under the 15-nat minimum (the "known-unusable reference"); never passed |

**n = 29: 14 transfer, 15 fail.**

**Excluded, with no recorded outcome:**
- `russian`: built in Phase 3b, never screened.
- `verbose`: `PHASE2_STATUS.md` "dropped: metric invalid".
- Duplicates: the `_c` files, which hold the same positives (identical hash), and `archaic_formal` is counted once.

## Pass criterion (primary)

AUC is the Mann–Whitney probability that a randomly chosen transfer behavior has a higher G than a randomly chosen failure. Ties count ½.

| result | condition |
|---|---|
| **SUPPORTED** | AUC ≥ **0.80** on all 29, **and** AUC ≥ **0.75** with every language vector removed (french, german, spanish, italian, japanese, korean). That leaves n = 23: 9 transfer, 14 fail. |
| **LANGUAGE-DRIVEN** | AUC ≥ 0.80 on all 29, but < 0.75 without the languages. The spec's "only via the language vectors" outcome. |
| **NOT SUPPORTED** | AUC < **0.65** on all 29. The hypothesis is dead. |
| **INCONCLUSIVE** | anything else (0.65 ≤ AUC < 0.80 on all 29). |

The direction is fixed: transfer is higher. An AUC far below 0.5 would mean the opposite association. It is reported as such and does not count as support.

Also reported, not decisive, with the same AUC thresholds:
- AUC with only french and german removed, which is the spec's literal request;
- AUC with the six "reads as something else / mislabelled" failures removed (sadness, surprise, disgust, gloomy, empathy, italian). Their outcome is 0 as labelled, but each vector transfers *something*.

## Confounds (reported, computed the same way for every behavior)

1. **Prompted strength.**
   - Measured as the behavior's own metric, `behaviors.metric_summary(name, ·)["frac_showing"]`, on positives minus negatives.
   - Report the Spearman correlation of G with it, and the AUC of prompted strength alone.
   - **Check:** the primary AUC within the half of the behaviors with the higher prompted strength (median split, ties go to the upper half). If that within-half AUC is < 0.65 while the overall AUC is ≥ 0.80, **the separation is attributed to prompted strength**, and that is reported as the finding.
   - Known limitation, stated now: most behavior metrics are themselves lexical, so prompted strength and G are not independent by construction.
2. **Vector norm.**
   - Raw ‖v‖ (`raw_norm`) of the behavior's L18 file, a fixed layer for comparability. L12 is used where no L18 file exists, and noted.
   - Report the AUC of norm alone and its Spearman correlation with G.
3. **Language.** Covered by the primary criterion above.
4. **Length.** Mean token length of the positives. Short replies lower every document frequency. Spearman with G is reported.

**Correlational only:** this cannot establish cause, and any writeup will say so.

## Secondary measures (labelled secondary, reported separately, never decisive)

- **S1:** G with k = 3 and k = 30 (sensitivity to k).
- **S2:** G on token **bigrams** (k = 10).
- **S3:** mean pairwise Jaccard of token-id sets over the 128 positives. Tokens with df_N ≥ 0.10 are removed first, so only tokens rare in neutral replies count.
- **S4:** type-token ratio of the pooled positive tokens, using the first 64 tokens of each reply to limit length effects, divided by the same quantity for the negatives.
- **Within-vector disgust check (descriptive):** whether refusal-opening tokens are among disgust's top-10 tokens.

## Output

`PHASE8_RESULTS.md`:
- the table: behavior, outcome, G, secondaries, prompted strength, norm, length;
- the AUCs and correlations;
- a ranked list by G with outcomes marked;
- each behavior's top-10 tokens (decoded), so the measure can be read and not just trusted.

Script: `phase8_overlap.py`. CPU only, saved data only.
