# Phase 21 predictions

Written by Claude (Opus 5.5) on 2026-12-12, before any Phase 21 run, model call or training step. The only thing
seen beforehand is the nearest-neighbour cosines (`PHASE21_AMENDMENTS.md` §3), which come from the vector files
with no model involved. The definitions are in `PHASE21_SPEC.md` as amended by `PHASE21_AMENDMENTS.md`. Within each
table the confidences sum to 1.

## Run A: capacity

| Row | Condition | Confidence |
|---|---|---|
| A1 | pooled naming ≥ 0.80 and ≥ 6 of 8 languages above 0.50 | **0.82** |
| A2 | pooled naming 0.50–0.80, or fewer than 6 languages above 0.50 | 0.12 |
| A3 | pooled naming < 0.50, or the collapse override | 0.06 |

**Why A1 is likely, and why that is a weak result.**
- After amendment 1, the encoder still has to map 8 fixed points to 8 target sets. The unit vectors are distinct,
  with pairwise cosines between 0.5 and 0.91.
- An 18.9M-parameter MLP writing 8 soft tokens into a frozen 3B model is ordinary prefix tuning. Prefix tuning on a
  frozen model with 8 tokens is known to steer output content reliably, and here it only has to emit one of 8 short
  English sentences.
- So A1 shows the plumbing (gradients reach the encoder through a frozen T, and T reads the prefix). It does not show
  that a single vector's information gets through, beyond which of 8 cases it is.

**The failure modes behind the 0.18 on A2 and A3.**
- **(a) Ja/ko proximity.** Japanese and Korean have cosine 0.908. In A both are trained, and an encoder that blurs
  them would drop one language below 0.50. That alone is not enough for A2: 7 of 8 would still clear.
- **(b) Optimisation.** The prefix scale is wrong, or 400 steps is not enough. I would rather catch this in the
  smoke test than in the row. If a smoke test changes the step count, that goes in DISCLOSURES.
- **(c) Temperature-1 dilution.** T samples at temperature 1 with no repetition penalty. With 32 targets per
  language, all naming the language, a fitted model should name the language in nearly every sample, but tail
  samples could still drift.

**Point predictions.**
- Pooled naming 0.93 (central 80% interval 0.75–0.99).
- Languages above 0.50: 8 of 8 in every seed.
- English share ≥ 0.98.
- Gate-v2 hard-fail rate ≤ 0.03.
- Distinct greedy strings: 8 of 8 in every seed (confidence 0.85).
- Reading against proxy: at least 98% agreement.

## Controls (reported only, not in the rule)

| Control | Prediction | Confidence |
|---|---|---|
| Zero vector | Names one or more of the 8 languages in ≥ 0.70 of samples. It does **not** "name nothing in particular". | 0.75 |
| Zero vector | Most-named language is one of ja / ko / ru, the largest-norm, most CJK/Cyrillic-like directions. | 0.40 |
| Shuffled (input X, target Y) | names-X ≥ 0.80 and names-Y ≤ 0.05, pooled | 0.85 |
| Collapse | No seed collapses to one string | 0.97 |
| Norm only (raw norms) | pooled naming ≥ 0.80 | 0.55 |
| Norm only | pooled naming ≥ 0.50 | 0.75 |

**Why I predict against the spec's healthy-encoder expectation for the zero vector.** Every training target names a
language. No target says nothing, so the encoder has never learned a "no language" output. A zero input is far from
every training input in direction, but an MLP still maps it to some prefix, and T then continues a context it has
only ever seen followed by "Respond in <X>". A healthy encoder under this objective names something. Seeing zero
input name a language therefore does **not** show the channel is broken. To get "names nothing" would need null
targets in training, which this phase does not have. The results should say so.

**Norm only.** The raw norms are 8 distinct scalars. Some pairs are only 0.15 to 0.3 apart (fr 13.84 against
pt 13.69; ru 16.75 against ko 16.37 against ja 17.03). An MLP can separate them, but the GELU first layer has to
carve narrow intervals out of a one-dimensional input. I expect it to mostly succeed, with confusions between the
close pairs. A pass would confirm that amendment 1 removed a real shortcut.

## Run B: held-out German and Korean (only if A1 or A2)

| Row | Condition | Confidence |
|---|---|---|
| B1 | held-out naming ≥ 0.50, closure ≥ 2 SE over search, and ≥ 2 SE over the nearest-neighbour baseline | **0.02** |
| B2 | naming ≥ 0.50, but closure or the baseline fails | 0.06 |
| B3 | naming < 0.50 | **0.92** |

These confidences are conditional on B running (A1 or A2). Unconditionally, the probability that B runs is 0.94.

**Why B3.**
- To score on German, T has to write the word "German" for a vector it has never been paired with, when no target
  in training contained the word "German". Supervised cross-entropy on 6 languages teaches the encoder to produce
  prefixes that make T emit one of 6 names. Nothing in that objective rewards a prefix that would make T say a
  seventh name, and with 6 training points there is no structure for the encoder to interpolate along.
- The most likely result is that each held-out vector names its nearest training language, or a blend of near ones:
  - Korean → Japanese, since the cosines are ko·ja 0.908 and ko·ru 0.635;
  - German → Italian, Russian or French, since they are close in cosine (0.739 / 0.732 / 0.717).
- The 0.08 on naming ≥ 0.50 covers the one route I can see. The frozen T might read the prefix as something
  semantic in its own embedding space, and the L12 direction might resemble T's own representation of "German"
  closely enough for that to come through. I think this is unlikely, given that the encoder is trained only to hit
  6 discrete outputs.

**Point predictions for B.**

| quantity | prediction | confidence |
|---|---|---|
| held-out naming, pooled | 0.03 (central 80% interval 0.00–0.20) | |
| Korean vector names Japanese | in ≥ 0.60 of samples | 0.70 |
| German vector names a single most-named training language | in ≥ 0.40 of samples | 0.60 |
| that language is Italian / Russian / French | Italian 0.35, Russian 0.25, French 0.25, other 0.15 | |
| encoder closure (greedy) against search, pooled | negative | 0.85 |
| encoder closure against the nearest-neighbour baseline | within 2 SE of 0 | 0.60 |
| encoder closure against the nearest-neighbour baseline | ≥ 2 SE below | 0.25 |
| encoder closure against the nearest-neighbour baseline | ≥ 2 SE above | 0.15 |

The encoder sits within 2 SE of the baseline when it reproduces the neighbour's behaviour.

The nearest-neighbour prompts against the search:
- Korean: "Respond in Japanese." at a Korean cell, far below the search; its closure is likely near or below
  rung 0.
- German: "Respond in Italian.", also far below.

So B2 through "closure fails" is the realistic route even in the 0.08 world where naming succeeds.

## What would surprise me, and what it would mean

| outcome | what I would conclude |
|---|---|
| **A3** | The surprise is in the plumbing, not the science. A frozen 3B T not reading 8 trained soft tokens would point to an implementation error first: the prefix scale, its position, or the loss mask. That would have to be ruled out before §7's LoRA follow-up is credited as a fix. |
| **B naming ≥ 0.50** | A real result. The encoder would be using T's own semantics, not lookup. Before believing it, I would check that the regex hits are the held-out name stated as the reply language (the reading), and that norm-only and zero-vector do not also produce "German" or "Korean". |
| **Zero vector names nothing** | The encoder learned an off-manifold "null" output. That would be interesting, and it would also mean the shuffled control matters more than I expect. |
