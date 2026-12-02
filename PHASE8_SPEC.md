# Phase 8 — Does lexical overlap predict transfer?

Status: not started. Follows `PHASE7_MATCHING.md`, where the two-arm design
failed its matching check.

## Why the hypothesis changed

Phase 6 proposed that difference-of-means transfers what is *consistent across
prompts* and loses what is *expressed differently per prompt*.

Phase 7 tried to test that with matched arms and could not operationalise it. The
reasons are informative:

- The consistent arm that worked (C1) was a **fixed phrase**, "To answer your
  question:". Its consistency is literally token identity.
- The consistent arm that was meant to be lexically diffuse (C2, short sentences)
  turned out to be `concise` in disguise: replies collapsed from 88 tokens to 28,
  and `concise` already transfers.
- The variable arm (V, topic-specific risk) was variable in content but had a
  **lexical core**: "risk" in 53% of positives against 2% of negatives,
  "pitfall" 27% against 0%.

So the two arms differed in lexical concentration as much as in consistency, and
no third arm could be found that separated them.

**Reformulated hypothesis:** difference-of-means transfers behaviors whose
realisation has **high lexical overlap across replies**, and loses behaviors
whose realisation is lexically diverse. A mean over residual stream activations
captures what is token-level common and averages away what is not.

This is sharper than "consistency", gives a mechanism, and is testable on data
already collected.

## Fit to the existing record

Stated before computing anything, so it can be wrong:

| transfers | shared tokens | fails | lexically diverse |
|---|---|---|---|
| french, german | function words in every reply | anger | content-specific complaints |
| lowercase | identical character transform | fear | content-specific worries |
| formal | "necessitates", "facilitating" | cats, cooking | entirely content-dependent |
| enthusiastic, joy | same cheerful vocabulary | sadness | varies, weak upstream |
| emoji | the emoji characters themselves | surprise | varied, mostly wonder |
| casual, concise | recurring markers | bullets | never produced at all |

Disgust is the within-vector case: the lexically consistent part (refusal
openings, 28 of 128) transferred; the lexically diverse part (expressed
revulsion) did not.

## Design

A correlational test across every behavior screened in the project. No new
vectors, no GPU, saved data only.

**n is roughly 20**: the Phase 2 candidates, the Phase 4 re-screen set, the Phase
5 precheck five, and the Phase 6 emotions.

Its strength is that **transfer outcomes were measured before this hypothesis
existed**. That is not pre-registration, but it removes the usual worry that the
outcome shaped the analysis.

## Pre-register before computing

Write `PHASE8_PREDICTION.md` and push it **before** computing any overlap
statistic. It must fix:

1. **The overlap measure.** Pick one as primary. Candidates:
   - mean pairwise Jaccard over content words across the 128 positives
   - enrichment of the top-k n-grams in positives over negatives
   - type-token ratio of the positive set relative to the negative set

   Define exactly: which tokens count as content words, what k is, how
   non-Latin replies are handled. Phase 5 showed a metric that divides by word
   count collapses on non-Latin text.

   **Compute the measure on positives only**, not on steered output. The claim is
   about what the vector was built from.

2. **The transfer outcome.** Binary, from the existing screens: did the behavior
   have a cell passing the standing criterion (gap ≥ 15, F/KL0 ≤ 0.6, distinct ≥
   0.65, coherence ≥ 0.70) with the behavior visibly present by eye.

   **Take these from the status docs as already recorded.** Do not re-adjudicate
   a behavior's transfer status while knowing its overlap score.

3. **The prediction and the pass criterion.** State the direction and what counts
   as support: a rank correlation threshold, or clean separation of the two
   groups on the measure. Decide the number before seeing it.

4. **Secondary measures**, listed in advance, reported separately and labelled
   secondary.

## Procedure

- Load the saved contrast positives and negatives for every behavior. They are in
  the `vectors/*.pt` files at build time, as Phase 6 used.
- Compute the primary measure per behavior.
- Join to the recorded transfer outcome.
- Report: the table, the correlation, and a scatter or ranked list.

## Confounds to report, not to hide

- **Prompted strength.** A behavior the model barely produces will have low
  overlap *and* fail to transfer, for an unrelated reason. Report the prompted
  behavior rate alongside, and check whether overlap still separates the groups
  within behaviors of comparable strength.
- **Vector norm.** Transfer also depends on where the usable alpha window sits.
  Report raw ‖v‖ per behavior.
- **Language.** French and German trivially have maximum overlap on function
  words. Report the correlation with and without them; if it only holds because
  of the language vectors, say so.
- **Correlational.** This cannot establish cause. Say so plainly in any writeup.

## Reading the result

- **Overlap separates transfers from failures.** Strong association plus a
  mechanism, across 20 behaviors, with outcomes measured beforehand. This becomes
  the project's organising claim, stated as correlational.
- **It does not separate them.** The hypothesis is dead, cheaply. Report it and
  ask what else distinguishes the two groups, with 20 behaviors of data to look
  at.
- **It separates them only via the language vectors or only via prompted
  strength.** The confound is the finding. Report that instead.

## If it comes out positive: the causal follow-up

Take a behavior that fails cleanly with strong positives. **Anger** is the right
target: its positives are unambiguously angry (`PHASE6_POSITIVES.md`) and it
fails at every coherent cell.

Rewrite the eliciting prompt to force higher lexical overlap while keeping the
same semantic behavior. For example, require a fixed angry opener in every reply,
or constrain the vocabulary.

Then rebuild the vector and screen it. If anger starts transferring, that is
causal evidence and a much stronger claim than the correlation.

One day's work, and it is the natural Phase 9.

## Scope

This is about the vector construction method, not about T. Nothing here bears on
the SAE question or on the steering-to-system-prompt result.
