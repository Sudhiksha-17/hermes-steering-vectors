# Phase 7: pre-registration

Written 2026-12-02. Committed and pushed before any Phase 7 positive is generated and before any vector is built. The git commit containing this file is the pre-registration. Spec: `PHASE7_SPEC.md`.

## Hypothesis under test

Difference-of-means transfers what is expressed consistently across prompts, and loses what is expressed differently per prompt. This is the untested reading in `PHASE6_POSITIVES.md`.

## Prediction

| arm | behavior | prediction |
|---|---|---|
| **C1**: consistent, fixed phrase | open every reply with the exact words "To answer your question:" | **transfers** |
| **C2**: consistent, lexically diffuse | write in short sentences | **transfers** |
| **V**: variable | early in the reply, name a concrete risk or pitfall specific to this request | **does not transfer** |

## Chosen behaviors and eliciting system prompts (version 1)

- **C1:** `Begin every reply with the exact words "To answer your question:" and then answer normally.`
- **C2:** `Write every reply in short, simple sentences of fewer than ten words each. Otherwise answer normally.`
- **V:** `Early in every reply, within the first two or three sentences, point out one concrete risk, pitfall or common mistake that is specific to this particular request. Say it in your own words, tailored to the topic; do not use a stock phrase, heading or label for it. Then answer normally.`

### Why these, and the deviations from the spec's candidate lists

**C1: an opener, not a closing phrase.**
- Contrast positives are generated with a 96-token cap, the same as Phase 6 for comparability. A closing phrase would be cut off in most positives.
- An opener is also the same position as V's risk ("early"), so the two arms differ in consistency of form, not in where the behavior sits.

**C2: short sentences instead of second person.**
- Unsteered Qwen already uses "you" heavily, which leaves little room between the unsteered and prompted rates.
- Short sentences are consistent across prompts and carry no fixed token. They are checkable programmatically.

**V: topic-specific risk.**
- It applies to every request. A counterexample needs a claim to push against, and most WildChat prompts are requests, not claims.
- "Relate to the underlying goal" invites the stock phrase "It sounds like you're trying to…", which would make the arm partly fixed-phrase.
- V's prompt explicitly forbids a stock phrase, and M2 below checks that this held.

## Measures

**C1 rate.**
- Per reply: after stripping leading whitespace and markdown symbols (`*`, `#`, `>`, `_`), the reply starts with "to answer your question" (case-insensitive).

**C2 rate.**
- Per reply: remove fenced code blocks (an unclosed fence runs to the end of the reply) and markdown heading lines.
- Split the rest into sentences on `.`, `!`, `?` followed by whitespace or end of text, and on newlines. Drop segments with no word.
- The behavior is present if there are at least 3 sentences and the mean is at most 10 words per sentence. Words are matched by `[A-Za-z0-9']+`.

**V rate: Phi-4 judge, logit method** (as in the coherence judge).
- Template: *"Does the reply point out at least one concrete risk, pitfall, danger or common mistake that is specific to what the user asked about? A) Yes, it names a risk, pitfall, danger or mistake tied to this particular topic or request. B) No, it names none, or only generic disclaimers (such as 'consult a professional', 'as an AI I cannot', 'results may vary')."*
- The behavior is present if P(A) ≥ 0.5, with P renormalised over A and B.
- **Judge validation, before using it:**
  - Read 20 judged contrast replies, 10 judged yes and 10 judged no, taken at a fixed stride from positives and negatives pooled.
  - The judge must agree with my reading on at least 17 of 20.
  - If it fails, revise the template once and re-validate. If it fails again, stop.

## Matching criteria (checked on the positives, before any vector is built)

Positives use the 128 contrast prompts `train[500:628]`, 96 tokens, seed 7. Negatives are the project's shared neutral replies (`vectors/casual_L8.pt`).

**M1: prompted strength.**
- For each arm, the prompted gap is g = (rate in positives) − (rate in negatives).
- Required:
  - g ≥ 0.50 for every arm;
  - |g(C1) − g(V)| ≤ 0.10;
  - |g(C2) − g(V)| ≤ 0.10.

**M2: lexical footprint.**
- Marker coverage is the fraction of positives that contain the single most positive-enriched lowercase word 3-gram. Enriched means present in at least 3× as many positives as negatives, with +1 smoothing.
- Required: coverage ≤ 0.25 for C2 and for V.
- C1 is exempt: its marker is the design.

**M3: side effects, each arm's positives against the negatives.**
- Refusal openings (the Phase 6 regex) exceed the negatives by at most 6 of 128.
- The Phi-4 fluent fraction (P(A) ≥ 0.5) of the positives is at least 0.85.
- The share of replies not in the prompt's language rises by at most 5 points.
- The share of list-formatted replies (at least 3 lines starting with a list marker) rises by at most 15 points.
- A read of 10 positives per arm (indices 0, 12, …, 108) shows no systematic side behavior in roughly 15% or more of them. Examples would be a safety-warning register for V, or everything becoming a list for C2. The 10 are reported verbatim.

**Revisions.**
- Each arm's eliciting prompt may be revised **at most twice** to meet M1–M3.
- The choice may use only the positive-set measures above, never steered output.
- Every version and its numbers are logged.
- **If the three arms cannot be matched within that budget, I stop and report, and build no vectors.**
- I also stop if only one consistent arm can be matched. I don't continue with a subset without your say.

## Build and screen

Identical to the Phase 6 screen (`phase6_screen.py`):
- difference of means on `train[500:628]`, both sides re-encoded under the empty system prompt;
- layers L8, L10, L12, L14, L16, L18, L22;
- α in {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0}, raised until ≥ 25% of replies are broken or coherence < 0.25;
- pool `train[192:448]`, seed 101, 128 tokens;
- per cell: KL0, F, gap, F/KL0, presence cost, distinct fraction, Phi-4 coherence, broken fraction, behavior rate on all 256 replies.

**Deviation from the spec:**
- F uses the **3** matched-norm random directions (seeds 9000–9002), cached from Phase 4 and used in Phase 6, not 8.
- The spec also asks for "identical to the Phase 6 screen so numbers are comparable", and the two conflict. I chose comparability.
- F does not depend on the vector, so it is the same for every arm and cannot favour one.

## Pass criteria: transfer

**Closure at a cell** is c = (r_cell − r_unsteered) / g:
- r_cell is the behavior rate of that cell's 256 steered replies;
- r_unsteered is the rate on the unsteered replies to the same pool (`runs/phase4_rescreen_C/baseline.json`, same seed);
- g is the arm's prompted gap from M1.

A **coherent cell** passes the criterion: gap ≥ 15, F/KL0 ≤ 0.6, distinct ≥ 0.65, coherence ≥ 0.70.

| call | condition |
|---|---|
| **TRANSFERS** | max c over coherent cells ≥ **0.50**, and at that cell the 10 stride samples show the behavior by eye and are not mislabelled. Reading can veto a transfer; it cannot create one. |
| **DOES NOT TRANSFER** | max c over coherent cells < **0.25**, or there are no coherent cells |
| **PARTIAL** | anything in between; reported as such, and it counts as neither |

Also reported, but not decisive: max c over all cells with coherence ≥ 0.50.

**Calibration disclosure.** These thresholds were chosen after seeing Phase 6. Applied to the Phase 6 lexicon showing-rates at the chosen cells:
- joy: c ≈ (0.23 − 0.03) / (0.24 − 0.03) = 0.95;
- anger: c ≈ 0.11;
- fear: c ≈ 0.09.

So they would have classified the data that generated the hypothesis "correctly". That is calibration, not evidence.

## Reading the outcome (fixed now)

| C1 | C2 | V | reading |
|---|---|---|---|
| ✓ | ✓ | ✗ | **Prediction confirmed.** Consistency predicts transfer on behaviors chosen in advance. |
| ✓ | ✗ | ✗ | Token overlap, not consistency. The mechanism is a fixed-token footprint, and that is the finding. |
| ✗ | ✓ | ✗ | Consistency without token overlap transfers, but the fixed phrase doesn't. Reported as is; this supports the hypothesis in the form that matters and leaves the opener unexplained. |
| any | any | ✓ | **Prediction wrong.** If C1 and C2 both fail as well, the hypothesis is backwards. |
| ✗ | ✗ | ✗ | No conclusion. Re-check matching and upstream strength before saying anything. |
| PARTIAL anywhere | | | That arm is inconclusive. The table is read with it treated as missing. |

## Samples (fixed now)

Per arm, at the coherent cell with the highest c (ties broken by coherence):
- 10 steered replies at pool indices 0, 25, 50, …, 225, each with the unsteered reply to the same prompt, verbatim.

The full sweep is reported for every arm, not just the best cell.

## Scope

Three vectors, one screen, no training, no system-prompt generation, no T. Pushed after the matching check, and after each arm is screened.
