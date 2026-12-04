# Phase 11 status: paired-translation contrast for language vectors

**Outcome: the spec's third reading. The paired vectors are barely different
from the current ones. Phase reported and stopped; the screen was not run**
(pre-registered rule in `PHASE11_PREDICTION.md`).

- Run: `runs/phase11_paired_20261204/` (`report.md`, `compare.json`,
  translations, post-hoc JSONs). Vectors: `vectors/<lang>_p11pair_L*.pt`
  (paired) and `vectors/<lang>_p11unp_L*.pt` (current recipe, rebuilt at 7
  layers; cosine 1.0000 against every saved layer).
- Code: `phase11_paired.py`, `run_phase11.sh`. Predictions were committed
  before any computation (`cbf0f40`). Addenda: filter condition 4 replaced
  after the smoke run (`f39a623`); Korean kept below the translator gate by
  the user's decision, with the residue check widened (`88eb99a`).

## Headline numbers

**Step 2 gate, cos(paired, unpaired), median over 7 layers:** French 0.989,
German 0.988, Spanish 0.987, Japanese 0.989, Korean 0.990, Italian 0.986.
Threshold: STOP if > 0.95 for French and German. **STOP.** The paired vectors'
split-half reliability is 0.994–0.998, so the two constructions agree almost
to within the noise of building one of them twice.

**Step 3 prediction** (paired less similar to each other by ≥ 0.05 at ≥ 5 of 7
layers): **REFUTED.** The paired vectors are slightly *more* similar to each
other, by +0.010 to +0.024, at all 7 layers. Mean pairwise cosine at L18:
paired 0.748, unpaired 0.737.

## Readings

1. **The construction is not why French works and the others don't.**
   Matching content, and removing the system prompt from both sides, moves no
   language vector by more than ~2° of angle (cosine 0.977–0.992 at every
   layer). The likely reason is that the current recipe averages over 128
   diverse prompts, which already cancels most content variation, and the
   "being under an unusual system prompt" artifact turns out to be small.

2. **The first half of the spec's hypothesis holds; the second half doesn't.**
   *Post-hoc, not pre-registered* (`posthoc_residual.json`):
   - **A strong shared "non-English" component is real:** projecting each
     vector onto the mean of the six language vectors captures 65% (L8) to 79%
     (L22) of its squared norm, almost identically in both constructions
     (paired / unpaired at L18: 0.79 / 0.78).
   - **But the construction does not average away the language-specific
     residual.** After removing the shared component, cos(paired residual,
     unpaired residual) is still 0.968–0.994. The specific part exists, is
     stable, and is the same under both constructions.

   So whatever stops T from reading *which* language, it isn't the vector
   construction. What remains is downstream: trained versus holdout (reading
   1), whether T names the language (reading 2), or how Qwen represents and
   expresses individual languages.

3. **Japanese and Korean are nearly the same direction** (cosine 0.93 at L18,
   in both constructions), much closer than either is to any European language
   (0.55–0.74). That fits the "T reads not-English or East-Asian and defaults
   to Chinese" story, but it's a property of the vectors, not a measurement of
   steering.

## Robustness checks (post-hoc)

- **Pair filter.** lingua's mixed-language segmenter falsely labels clean
  Spanish passages as Portuguese, Catalan or German, so the residue check cut
  Spanish from 228 to 92 pairs and Italian from 244 to 182. Rebuilding both on
  every finished, target-detected pair (no residue or length filter) gives
  cos(unfiltered, filtered) of 0.998–1.000, and the unfiltered vectors match
  the unpaired ones at 0.977–0.993 (`posthoc_filter_robustness.json`). The
  filter choice doesn't matter.
- **Translator.** Spanish was translated by the subject model itself
  (Qwen-3B, its own distribution); the other five by the 14B. Spanish gives the
  same answer (0.987), so the translator confound the spec names does not
  drive the result. It still applies in principle: the five 14B languages point
  toward "the language as the 14B writes it".
- **Massive-activation dimensions.** A few coordinates hold about a third of
  each vector's squared norm. With each vector's top 5 coordinates removed, the
  gate medians are 0.980–0.985, so they don't drive the result either.
- **Common content.** The six-language intersection was 63 pairs (< 128), so
  each language uses its own kept set (92–231 pairs), as the pre-registered
  rule requires.

## Side findings worth keeping

- **Qwen-3B is a weak translator.** It passed the 90% detector gate only for
  Spanish (92%). French, German and Italian reached 86–87%, Japanese and Korean
  76%. Its misses are mostly copying the input back unchanged, or reverting to
  English partway through.
- **Even the 14B falls back to Chinese for Korean**: 8.4% of its "Korean"
  translations are Chinese. Some answer or refuse the original prompt in
  Chinese instead of translating it, and some switch to Chinese partway. That
  is the same Chinese-as-default behaviour the spec's hypothesis is about, here
  in the translator rather than in T. Korean (88.4%) was kept below the gate by
  decision and is flagged everywhere.
- **The Phi-4 faithfulness judge is unreliable for translation** (smoke run).
  It rejected faithful translations at P = 0.00 and accepted one that dropped a
  whole paragraph at P = 1.00. It's reported, not used as a filter.

## What was not done, and next steps

- **Screen (steps 4–6): not run, per the STOP rule.** The paired vectors are
  the current vectors to within ~2°, so their steered output would be
  expected to match the current ones.
- **The spec's step 5 question is still open:** does the Japanese *vector*
  steer to Japanese or to Chinese? That was never measured. Phase 3b's detector
  run covered only the Romance vectors, and the "Japanese emits Chinese"
  evidence is about T's *prompt*. It's a cheap, separate measurement on the
  existing vectors (detector over steered output, a few cells per language),
  and it's the natural next step for the original question.
- **Francisco's per-direction T can go ahead on the current vectors.** The
  spec said to wait so it could train on the better construction if there was
  one, and there isn't.
- 2026-12-04 03:17 stage steer started (run phase11_steer_20261204), log runs/phase11_steer_20261204_031718_stdout.log
- 2026-12-04 03:44 stage steer runner exit 0 (COMPLETE)
