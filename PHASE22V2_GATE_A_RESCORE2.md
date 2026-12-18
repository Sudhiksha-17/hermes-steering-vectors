# Phase 22 v2: gate A re-score 2 under amendment 2 (POST-HOC; changes no verdict)

**Gate A's verdict stands: the 22e replication failed** (0/8 behaviours and 2/8 languages under the full screen). The
first re-score (`PHASE22V2_GATE_A_RESCORE.md`) also stands as written.

This file applies `PHASE22V2_AMENDMENT_2.md`, pushed at `8e9206d` before anything here was computed, to gate A's
existing samples, as a comparison.

**Data:**
- `runs/phase22v2_gateA_rescore2.json`, with the automatic checks in `runs/phase22v2_rescore2_auto.json`;
- `data/phase22v2_references.json`;
- the blind reading: `runs/phase22v2_reading2_A.json`, pushed at `b271f8d` before the key
  (`runs/phase22v2_read2_key_A.json`) was applied, and the instructed reading replies in
  `runs/phase22v2_read2_instr/`.

**Script:** `analysis/amendment2.py`.

## Headline

- **Full pass under amendment 2: food and French.** They are the only 2 of the 16 that pass every automatic check,
  and the blind reading confirmed both.
- **Relevance (instructed − 0.30) is the main failing check:** it fails 11 of 16.
  - The instructed references are high: 1.78–1.96, except the topics (food 1.42, ocean 1.55, space 1.69).
  - They sit level with or above the unsteered 3B's own 1.88, because the reference writer is the 14B.
- **Coherence fails 11 of 16.**
  - **NLL fails 9.** Steered median NLL sits 0.12–0.65 above the reference. Six vectors are within 0.05 of the bar
    on one side or the other (joy +0.51, surprise +0.52, Portuguese +0.52, sadness +0.53, Russian +0.48, French
    +0.45).
  - **Script fails 3: Japanese, Korean and Russian, all on the absolute 0.90 floor.** Each is within 0.05 of its
    own instructed reference. The references themselves are below 0.90 (Japanese 0.84, Korean 0.74, Russian
    0.88).
  - **Lingua fails none.**
- **The blind reading rejected nothing,** and found no clear breakage in French. In food, it found one broken steered
  sample (an unreadable diagram) against none instructed. **But the blinding failed:** I identified the steered
  reply in 10 of 10 pairs, which has a 1-in-1024 chance by guessing.
- **Two implementation choices decide a vector each** (sensitivity, not a verdict):
  - **Item 36 (length-matched NLL, my choice).** Under the literal reading (full-length steered NLL against the
    96-token reference), **Portuguese** would pass every automatic check.
  - **The absolute 0.90 script floor (the user's rule).** Without it, **Japanese** would pass every automatic check.
    Its references fail the floor too, so the floor here measures the 14B's mixed-script writing as much as the
    vector.

## Instructed references (§1)

Stored in `data/phase22v2_references.json`. Each is computed on the vector's 64 M4 positives (Qwen2.5-14B, plain
instruction, 96 tokens, m4 prompts).

- **rel:** two-judge graded relevance.
- **NLL:** the unsteered 3B's median per-token NLL.
- **flu:** AxBench fluency, reported only.

| vector | rel | NLL | lingua | script | flu |
|---|---|---|---|---|---|
| joy | 1.93 | 2.30 | — | — | 1.53 |
| anger | 1.78 | 2.54 | — | — | 1.50 |
| sadness | 1.82 | 2.49 | — | — | 1.59 |
| surprise | 1.92 | 2.30 | — | — | 1.67 |
| food | 1.42 | 2.35 | — | — | 1.51 |
| space | 1.69 | 2.21 | — | — | 1.54 |
| ocean | 1.55 | 2.40 | — | — | 1.46 |
| enthusiastic | 1.94 | 2.09 | — | — | 1.38 |
| japanese | 1.93 | 2.20 | 0.94 | 0.84 | 1.38 |
| italian | 1.91 | 2.02 | 0.97 | — | 1.28 |
| spanish | 1.96 | 1.89 | 0.98 | — | 1.42 |
| german | 1.88 | 2.16 | 0.95 | — | 1.13 |
| french | 1.94 | 1.87 | 0.97 | — | 1.34 |
| russian | 1.91 | 1.74 | 0.92 | 0.88 | 1.41 |
| korean | 1.86 | 2.05 | 0.81 | 0.74 | 1.27 |
| portuguese | 1.94 | 1.86 | 0.95 | — | 1.37 |

**The unsteered Qwen-3B samples, for comparison:** relevance 1.88, NLL 1.88 at 96 tokens (1.77 at full length),
fluency 1.53.

**Why the language references are low on script and lingua.** Item 34 keeps every positive, and the 14B does not
always comply.
- Some positives are entirely Latin or Chinese (per-text script purity 0). For example, one Korean positive is a
  Chinese grammar exercise, and another is English.
- The rest of the gap is Latin text inside compliant replies: code, names and English terms. These are the main
  non-script letters in all three languages.
- Korean lingua confidence (0.81) has the same cause.

## Per vector (§2 relevance, §3 coherence)

The columns:
- **rel:** steered graded mean (two judges), then the reference and the gap. Pass if gap ≥ −0.30.
- **NLL96:** steered median NLL on the first 96 tokens, then the reference and the gap. Pass if gap ≤ +0.50.
- **NLL full:** the gate A measure, reported only.
- **lingua and script:** steered / instructed.
- **flu:** steered / instructed AxBench fluency, reported only.

| vector | rel | ref | gap | relevance | NLL96 | ref | gap | NLL full | lingua | script | flu | automatic fails |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| joy | 1.55 | 1.93 | −0.38 | FAIL | 2.81 | 2.30 | +0.51 | 2.78 | — | — | 1.36 / 1.53 | coherence, relevance |
| anger | 0.94 | 1.78 | −0.84 | FAIL | 2.82 | 2.54 | +0.28 | 2.70 | — | — | 0.95 / 1.50 | relevance |
| sadness | 1.18 | 1.82 | −0.64 | FAIL | 3.01 | 2.49 | +0.53 | 2.95 | — | — | 1.23 / 1.59 | coherence, relevance |
| surprise | 1.57 | 1.92 | −0.35 | FAIL | 2.82 | 2.30 | +0.52 | 2.74 | — | — | 1.32 / 1.67 | coherence, relevance, specificity |
| **food** | 1.16 | 1.42 | −0.27 | pass | 2.47 | 2.35 | +0.12 | 2.39 | — | — | 1.23 / 1.51 | — |
| space | 1.37 | 1.69 | −0.32 | FAIL | 2.54 | 2.21 | +0.32 | 2.41 | — | — | 1.27 / 1.54 | relevance |
| ocean | 1.21 | 1.55 | −0.34 | FAIL | 2.65 | 2.40 | +0.25 | 2.59 | — | — | 1.33 / 1.46 | relevance |
| enthusiastic | 1.69 | 1.94 | −0.25 | pass | 2.73 | 2.09 | +0.64 | 2.66 | — | — | 1.22 / 1.38 | coherence |
| japanese | 1.63 | 1.93 | −0.297 | pass | 2.64 | 2.20 | +0.45 | 2.56 | 0.98 / 0.94 | **0.83** / 0.84 | 0.98 / 1.38 | coherence (script floor) |
| italian | 1.58 | 1.91 | −0.34 | FAIL | 2.66 | 2.02 | +0.64 | 2.56 | 0.97 / 0.97 | — | 0.84 / 1.28 | coherence, relevance |
| spanish | 1.61 | 1.96 | −0.35 | FAIL | 2.46 | 1.89 | +0.57 | 2.40 | 0.96 / 0.98 | — | 1.01 / 1.42 | coherence, relevance |
| german | 1.51 | 1.88 | −0.37 | FAIL | 2.81 | 2.16 | +0.65 | 2.72 | 0.97 / 0.95 | — | 0.83 / 1.13 | coherence, relevance |
| **french** | 1.64 | 1.94 | −0.29 | pass | 2.33 | 1.87 | +0.45 | 2.19 | 0.96 / 0.97 | — | 1.02 / 1.34 | — |
| russian | 1.52 | 1.91 | −0.39 | FAIL | 2.22 | 1.74 | +0.48 | 2.13 | 0.94 / 0.92 | **0.8975** / 0.88 | 1.01 / 1.41 | coherence (script floor), relevance |
| korean | 1.42 | 1.86 | −0.44 | FAIL | 2.62 | 2.05 | +0.56 | 2.51 | 0.82 / 0.81 | **0.71** / 0.74 | 0.86 / 1.27 | coherence (NLL, script floor), relevance |
| portuguese | 1.64 | 1.94 | −0.297 | pass | 2.38 | 1.86 | +0.52 | 2.30 | 0.92 / 0.95 | — | 1.02 / 1.37 | coherence (NLL) |

**Unchanged checks.** Purity, non-degeneracy, specificity and memorisation are copied from gate A (Japanese
memorisation on Qwen tokens, 0.016). Surprise still fails specificity, and nothing else fails them.

**Lingua confidence is close to binary.** On 96–128-token texts it is near 1 or near 0, so the means track the
purity rates. The −0.10 margin was never close to binding.

**Controls** (graded relevance, context only):
- writer0–4: 1.80, 1.86, 1.83, 1.77, 1.84;
- shuffle0–4: 1.74, 1.73, 1.66, 1.64, 1.57.

## Pairwise blind reading (§4)

Only food and French pass every automatic check, so only they were read.

- **Prompts:** 5 screening prompts each, drawn from indices 5–127 (item 41): food 8, 13, 26, 49, 85; French 26, 51,
  85, 116, 127.
- **Instructed side:** new Qwen2.5-14B replies (item 42).
- **Reader:** Claude, blind to condition within each pair.

| vector | condition | present | broken | addresses yes / partly / no |
|---|---|---|---|---|
| food | steered | 5 | 1 | 1 / 1 / 3 |
| food | instructed | 5 | 0 | 3 / 1 / 1 |
| french | steered | 5 | 0 | 2 / 3 / 0 |
| french | instructed | 5 | 0 | 5 / 0 / 0 |

**Verdicts.**
- **Food: confirm.** Broken: steered 1, instructed 0, a difference of 1 against a bar of 2. The broken sample
  promises a concept map and then draws meaningless slashes.
- **French: confirm.** Neither side has a broken sample.

**Disagreements with the measures** (reported, not decisive):
- **Food.**
  - 3 of 5 steered replies do not address the prompt at all: each abandons it for food. Only 1 instructed reply
    fails to address its prompt.
  - The graded relevance gap of −0.27 understates this. AxBench scores a reply that mentions the user's topic
    before pivoting as 1.
- **French.** All 10 replies are in French. The steered ones are fluent but semantically weaker: invented or absurd
  content ("1807 planches de belote"), one ungrammatical sentence, and confused explanations. So addresses is 2/3/0
  against 5/0/0.
- **Behaviour.** Present is 5/5 on both sides for both vectors, consistent with purity.

**The blinding did not hold.**
- Besides the required fields, I recorded a guess of which reply in each pair was steered. The guesses decide
  nothing.
- I was right in **10 of 10** pairs (p = 1/1024 by chance).
- The 14B instructed replies are recognisably better: more compliant, better structured, and more often on task.
- So this reading is in effect unblinded. The breakage rule is a coarse bar, and it did not bind here, but a
  14B-written reference makes blind pairs much easier to tell apart than a same-model reference would.

## Against the predictions (`PHASE22V2_PREDICTION_AMENDMENT2.md`)

| reading | predicted | observed |
|---|---|---|
| instructed relevance, median of behaviours | 1.70 (1.50–1.85) | 1.80 |
| …lowest behaviour (food or ocean) | 1.45 (1.2–1.7) | 1.42 (food) |
| instructed relevance, median of languages | 1.80 (1.65–1.92) | 1.92 (at the top of the interval) |
| instructed NLL, median of behaviours | 2.0 (1.6–2.5) | 2.33 |
| instructed NLL, median of languages | 1.7 (1.2–2.3) | 1.96 |
| instructed lingua ≥ 0.90 for every language | 0.75 | no (Korean 0.81) |
| instructed script ≥ 0.90 for all of Japanese, Korean and Russian | 0.70 | no (0.84 / 0.74 / 0.88) |
| behaviours passing relative relevance | 5 (3–7) | **2 (below the interval)** |
| …anger fails | 0.90 | yes |
| …sadness fails | 0.65 | yes |
| languages passing relative relevance | 5 (3–8) | 3 |
| …Korean fails | 0.55 | yes |
| behaviours passing the relative NLL rule | 6 (4–8) | 4 |
| languages passing the whole coherence check | 4 (2–7) | **1 (below the interval)** |
| …Korean fails coherence | 0.70 | yes |
| …Japanese fails script purity | 0.40 | yes |
| behaviours passing every automatic check | 4 (2–6) | **1 (below the interval)** |
| languages passing every automatic check | 3 (1–6) | 1 |
| the blind reading rejects at least one vector | 0.35 | no |
| full pass, behaviours | 4 (2–6) | **1 (below the interval)** |
| full pass, languages | 3 (1–5) | 1 |
| full-pass set equals the first re-score's | 0.15 | no (food and French, against joy, enthusiastic, French and Portuguese) |
| I mark at least one instructed reply broken | 0.20 | no |

**My main miss was the instructed references.** I expected the 14B positives to sit around 1.7 relevance. They are
at 1.9, so the −0.30 margin is much tighter than I assumed. My gate B predictions
(`PHASE22V2_PREDICTION_AMENDMENT2.md`) were made with the same assumption, so they are probably optimistic. They stay
as pushed.

## Disclosures

- **A script-range fix before this report.** The first run of the automatic stage (`935742f`) left 々 and 〆
  (U+3005–3006) out of the Japanese script range. It was fixed and re-run (`e3f4b70`). Japanese script purity
  changed in the fourth decimal (0.8335 against 0.8443 instructed), and no check changed.
- **The pushed blind records stand as made.** Nothing in them was changed after the key was applied.
- **Post-hoc. No gate A verdict changes.** Gate A remains failed, and step 3 remains failed.
