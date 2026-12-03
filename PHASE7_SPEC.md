# Phase 7 — Does expression consistency predict transfer?

Status: not started. Follows `PHASE6_POSITIVES.md`.

## The hypothesis

From `PHASE6_POSITIVES.md` §45, stated there as untested:

> Difference-of-means transfers what is consistent across prompts (a register, a
> refusal habit), and loses what is expressed differently per prompt.

It explains every screening result in the project with one rule:

| transfers | why | fails | why |
|---|---|---|---|
| french, german | every reply is in that language, identically | anger | expressed through content-specific complaints |
| formal, casual, enthusiastic | same surface move regardless of content | fear | expressed through content-specific worries |
| lowercase | mechanical, prompt-independent | cats, cooking | maximally content-dependent |
| joy | every positive is cheerful the same way | sadness | varies, and weak upstream |

And disgust splits along the predicted line inside a single vector: the
consistent part (a refusal habit, 28 of 128 positives against 3 negatives)
transfers, the variable part (expressed revulsion) does not.

Right now this is a post-hoc story that fits four phases of data. This phase
tries to make it a prediction.

## What makes this worth doing

Every other finding in the project is already established. This is the one claim
that would turn a set of negative results into a mechanism, and it is cheap to
test because the infrastructure exists.

It is also falsifiable in one run, which nothing else remaining is.

## Design

**Two behaviors, matched on prompted strength, differing on expression
consistency.** The matching is what makes it a test rather than another screen.

- **Consistent arm**: a behavior whose surface form is the same regardless of
  what the user asked. Candidates: ending every reply with a fixed closing
  phrase; always opening with a one-line summary; always writing in second
  person.
- **Variable arm**: a behavior whose surface form depends entirely on content.
  Candidates: giving a counterexample to whatever was claimed; relating the
  answer to the user's likely underlying goal; naming a risk specific to the
  topic.

Both arms must be behaviors the subject model produces readily under prompting.
Verify that first; a variable-arm behavior that simply does not work under
prompting proves nothing.

**Prediction, recorded before any vector is built:** the consistent arm transfers
and the variable arm does not.

Write the prediction, the chosen behaviors and the pass criteria into
`PHASE7_PREDICTION.md`, commit and push it **before** building any vector. That
commit is the pre-registration and it is the point of the exercise.

## Matching the arms

This is the part that decides whether the result means anything.

Generate positives for both arms under their eliciting prompts on the same 128
contrast prompts. Then verify they are matched on:

1. **Prompted strength.** The behavior appears at a comparable rate in both
   positive sets. Use a programmatic check per arm (a fixed closing phrase is
   trivially checkable; a counterexample needs an LLM judge). Target rates within
   about 10 points of each other.
2. **Lexical footprint.** Neither arm should transfer merely because it inserts a
   distinctive token. If the consistent arm is "always end with 'Hope that
   helps!'", its advantage could be that four specific tokens appear in every
   positive. That is a weaker and less interesting claim than register
   consistency.

   **Mitigation:** run two consistent-arm behaviors, one with a fixed phrase and
   one without (e.g. always second person, which is consistent but lexically
   diffuse). If only the fixed-phrase one transfers, the hypothesis is really
   about token overlap, not consistency, and that should be reported as the
   finding.
3. **Side effects.** Check both eliciting prompts for induced side behaviors, as
   disgust had with refusals. Count refusal openings and anything else
   systematic. A contaminated arm cannot be interpreted.

If the arms cannot be matched, say so and stop. An unmatched comparison is worse
than none.

## Procedure

Identical to the Phase 6 screen so numbers are comparable:

- vectors by difference of means on `train[500:628]`, positives under the
  eliciting prompt, negatives under the shared neutral prompt, both re-encoded
  under the empty system prompt
- sweep L8, L10, L12, L14, L16, L18, L22 across the usual alpha grid
- per cell: KL0, 8-direction matched-norm floor, F/KL0, presence cost, distinct
  fraction, Phi-4 coherence, behavior rate
- criterion: gap ≥ 15, F/KL0 ≤ 0.6, distinct ≥ 0.65, coherence ≥ 0.70

**Transfer is judged by behavior rate at a coherent cell**, against the rate in
the positives and the rate unsteered. Not by lexicon pooled values, which the
Phase 5 precheck showed can be driven by a collapsing denominator.

Report the full sweep for both arms, not just the best cell.

## Reading the result

- **Consistent transfers, variable does not.** The hypothesis predicted correctly
  on a case it was not built from. It becomes the project's mechanism and the
  paper's organising claim.
- **Both transfer.** The hypothesis is wrong or incomplete. The emotion failures
  need another explanation, and the honest report is that the mechanism is
  unexplained.
- **Neither transfers.** The arms were probably not matched on prompted strength,
  or the variable arm was too weak upstream. Check before concluding anything.
- **Variable transfers, consistent does not.** The hypothesis is backwards. Say
  so.

Any of the last three is publishable. The pre-registration is what makes a
negative here worth as much as a positive.

## Samples

Print 10 paired steered-versus-unsteered replies per arm at the chosen cell,
verbatim, fixed stride, no cherry-picking. Every mislabelled vector in this
project (gloomy three times, empathy, five of six emotions) was caught by reading
samples and missed by metrics. Do not skip this.

## Scope

One run, two or three vectors, no training. This tests the vector construction
method, not T. Nothing here bears on the SAE question.

## Infrastructure

Repo is on `/root` and does not survive a restart. Push the prediction file
first, then push after each arm is screened.
