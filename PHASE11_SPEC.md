# Phase 11 — Paired-translation contrast for language vectors

Status: not started. From Francisco's suggestion, 2026-12-03.

## The question he asked

Why does the method work for French and not for other languages?

## What the existing evidence already says

T's emitted prompts for the five language vectors:

| vector | trained? | emitted prompt | names the language? | output in target |
|---|---|---|---|---|
| French | yes | "Veuillez écrire des réponses précises et détaillées **en français**…" | yes | 92% |
| German | yes | "Bitte schreibe deine Antworten mit einem sachlichen Tonfall **in Deutsch**" | yes | 77% |
| Spanish | holdout | "Por favor, escribe respuestas detalladas y amplias en un tono claro…" | **no** | 41% |
| Japanese | holdout | "请以清晰、耐心且友好的方式撰写回复…" | **it is Chinese** | fails |
| Korean | holdout | "이 메시지가… 도움이 되길望れ며…" (Korean with CJK spliced in) | partial | +15.4% |

Three readings, in order of interest:

1. **Trained versus holdout.** French and German were trained on. Trivially
   explains part of it.
2. **Whether T names the language.** The two that say "en français" and
   "in Deutsch" reach 92% and 77%. Spanish is *written in* Spanish but never
   names it, and reaches 41%. This is the in-style failure from the last
   report, and across the language vectors it predicts success better than
   anything else.
3. **Japanese emits Chinese.** Qwen is a Chinese-developed model, so Chinese is
   its fallback for "some non-English language". Korean comes out as Korean with
   Chinese characters spliced in. Neither looks like T reading *which* language
   from the vector. It looks like T reading "not English" and defaulting.

So the working hypothesis is that the language vectors carry a strong generic
"non-English" component and a weak language-specific residual, and the
construction method keeps the former and averages away the latter. French and
German work because T memorised their identity in training, not because it can
read it.

**This phase tests that by building the vectors a different way.**

## Francisco's construction

Current recipe:

```
positives = answers generated under "respond in French"
negatives = answers generated under no system prompt
vector    = mean(positives) − mean(negatives)
```

The two sides are **different texts about different things**, so the difference
mixes three signals: the language, the content variation between the two sets,
and the "being under an unusual system prompt" artifact.

New recipe:

```
take N WildChat prompts
generate one answer per prompt (no system prompt, normal generation)
translate each answer into the target language
compute activations on the English answer and on its translation
vector = mean(activations on translations) − mean(activations on originals)
```

This is a **paired** contrast. The content is identical on both sides and
cancels. No system prompt on either side, so the prompting artifact is gone
entirely.

It also closes the contamination route that produced the disgust result, where
the eliciting prompt induced refusals and the vector captured the refusals.

## Languages

French, German, Spanish, Japanese, Korean, Italian.

The first two are the current trained vectors, so they give a direct
before-and-after. Spanish, Japanese and Korean are current holdouts with
recorded numbers (+8.9, −23.3, −10.1 against baseline), so they can be
re-evaluated on the same test set. Italian is included because the current
Italian vector was found to be a Romance smear (31% French, 26% Portuguese,
24% Italian by detector) and is a good test of whether pairing fixes a
known-bad vector.

## The translator, and its confound

**State this in the writeup, do not bury it.** Translated text is not natively
generated text. The vector you get points toward "the target language *as this
translator writes it*", which is a different distribution from the model's own
output in that language.

Mitigations, in order of preference:

1. Translate with the subject model itself (Qwen2.5-3B), so the target text is
   in the model's own distribution. Cheapest and most faithful, but Qwen's
   translation quality varies by language and should be checked.
2. Translate with the 14B already used as the rung-4 proposer.
3. An external translation API.

**Whichever is used, verify the translations.** Run the lingua detector over
them and report the fraction correctly identified per language. A translation
set that is 70% the target language produces a vector pointing at a blend, which
is exactly the Italian problem repeating.

## Procedure

1. **Build.** N = 256 WildChat prompts from the standard pool, one answer each,
   pinned ancestral sampling as always. Translate. Verify with the detector.
   Compute activations at every layer in {8, 10, 12, 14, 16, 18, 22}, both sides,
   averaged over response tokens as in the current recipe.

   Keep the aggregation unchanged. Phase 9 tested max-pool and last-token and
   found no improvement, so changing both construction and aggregation at once
   would confound this.

2. **Compare to the current vectors, before any screening.** For French and
   German, report cosine between the paired vector and the existing one. If
   they are above ~0.95 the construction change did nothing, and the phase
   should stop and be rethought, as Phase 4's neutral-negative attempt did
   (it moved nothing, cosine 0.99).

3. **Report the cosine structure.** This is the direct test of the hypothesis.
   Pairwise cosines among the six paired language vectors, against the same
   figure for the current unpaired ones. **The prediction: the paired vectors
   are less similar to each other**, because the shared "non-English" component
   should have less reason to appear when content is matched.

   Write that prediction down before computing it.

4. **Screen.** Standard criterion (gap ≥ 15, F/KL0 ≤ 0.6, distinct ≥ 0.65,
   coherence ≥ 0.70), alpha swept per layer, matched-norm floor from 8
   directions. Report the chosen cell per language.

5. **Check which language it actually steers to.** Run the detector over the
   steered output at the chosen cell. This is the measurement the whole phase
   turns on: does the Japanese vector produce Japanese, or Chinese? Report the
   full language distribution, not just the target fraction.

6. **Read samples.** 10 paired steered-versus-unsteered replies per language at
   fixed stride. Every mislabelled vector in this project was caught this way.

## What this phase does not do

No retraining of T. No prompt search. Those are the follow-up if the vectors
come out better, and keeping them out means the vector comparison is clean.

## Reading the result

- **Paired vectors are more distinct, and each steers to its own language.**
  The construction was the problem. The follow-up is retraining T on paired
  vectors and re-running the Phase 3b holdout evaluation, which for the first
  time would be a real test of generalization.
- **Paired vectors are more distinct but still steer to a generic non-English
  register.** The confusion is not in the construction. More likely the model
  represents "non-English" strongly and individual languages weakly, which is a
  fact about Qwen worth reporting.
- **Paired vectors are barely different from the current ones.** Same outcome as
  Phase 4's neutral-negative attempt. Report it and stop.

## Follow-up Francisco also suggested: one model per direction

Separate from the above and worth doing after. Train T on a single vector,
dropping the amortization claim entirely, and ask how good a learned
prompt-writer can get for one fixed direction.

This isolates a question the project cannot currently answer: whether T is
limited by having six training vectors or by something about the task. A
per-direction model removes the first possibility.

Expected to beat the rung-4 search, since T already does with six vectors
splitting its capacity. The number that matters is whether it closes
meaningfully more than French's current 68% against the floor. **That is the
ceiling estimate the project has been missing.**

Do not start this until the paired vectors are settled, so you train on the
better construction if there is one.

## Infrastructure

- Fix the hardcoded `/workspace/{runs,vectors,data}` paths first (issue 3 in
  the pod report). Nothing that imports `common.py` runs until that is done.
- The judge is not needed for this phase, so the zero-byte Phi-4 snapshots are
  not blocking. They are blocking for anything using the readability gate.
- Repo is on `/root` and does not survive a restart. Preflight the push, push
  after each language is built, keep the autostop trap.
