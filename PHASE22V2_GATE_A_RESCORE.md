# Phase 22 v2: gate A re-score under the relevance amendment (post-hoc; changes no verdict)

**Gate A's verdict stands: the 22e replication failed** (0/8 behaviours and 2/8 languages under the full screen). This file applies the rules of `PHASE22V2_AMENDMENT_RELEVANCE.md` to gate A's existing samples, as a comparison:

- the two-judge AxBench relevance, using the mean of phi-4 and Qwen2.5-32B, since the bias test did not flag (`PHASE22V2_BIAS_TEST.md`);
- the collapse rule;
- Japanese memorisation on Qwen tokens.

Every other check is copied from `runs/phase22v2_gateA_screen.json`.

**Data:**
- `runs/phase22v2_gateA_rescore.json`
- `runs/phase22v2_reading_A_posthoc.json`
- the completions in `runs/phase22v2_relv2/`

## Headline

- **Relevance.** All 16 vectors pass the new rule, against 4 of 16 under v2's binary rule (Japanese, Spanish, French, Portuguese). The control ceiling is 0.039, and the highest instructed-text collapse rate is 0.08 (food).
- **Japanese memorisation** on Qwen tokens is 0.016, against 0.469 under character 8-grams. It passes.
- **Automatic checks.** 7/8 behaviours pass every one (surprise still fails specificity), and 8/8 languages do.
- **After reading** (the 12 newly passing vectors were read post-hoc, by the same rule as gate A): **2/8 behaviours (joy, enthusiastic) and 2/8 languages (French, Portuguese)** pass the full screen.
  - The other 10 were rejected on reading:
    - the behaviours (anger, sadness, food, space, ocean) because the replies are not on task;
    - the languages (Japanese, Italian, German, Russian, Korean) because the text is not fluent.
- **What this means.** The new relevance rule removes the relevance bottleneck, but it barely separates anything:
  - a sample collapses only if both judges give 0;
  - AxBench asks about topical relatedness "regardless of grammar, coherence, or informativeness";
  - an angry rant that mentions the user's topic therefore scores 1.
- **The reading rule now does the work** that v2's relevance check was meant to do.
- **The graded mean does separate.** Anger 0.94, sadness 1.18 and food 1.16 sit well below the controls (1.57–1.86) and the unsteered samples (1.88). It is reported as a cost, as the amendment says.

## Per vector

The columns:

- **rel mean:** the graded relevance (0–2), the mean of both judges.
- **collapse:** the share of samples scoring below 0.5.
- **instr:** the collapse rate on the vector's own 64 M4 positives.
- **bar:** max(instr + 0.25, control ceiling).
- **v2 rel:** v2's binary relevance rate.
- **reading:** g = from gate A, p = post-hoc.

| vector | purity | rel mean (phi-4 / Q32) | collapse | instr | bar | relevance new | v2 rel (ok?) | fluency | automatic fails (new) | automatic fails (gate A) | reading | full pass (post-hoc) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| joy | 0.86 | 1.55 (1.75 / 1.35) | 0.023 | 0.000 | 0.250 | pass | 0.52 (fail) | 1.36 | — | relevance | confirm (p) | **yes** |
| anger | 0.96 | 0.94 (1.16 / 0.72) | 0.203 | 0.000 | 0.250 | pass | 0.16 (fail) | 0.95 | — | relevance | reject (p) | no |
| sadness | 0.89 | 1.18 (1.38 / 0.98) | 0.086 | 0.000 | 0.250 | pass | 0.23 (fail) | 1.23 | — | relevance | reject (p) | no |
| surprise | 0.52 | 1.57 (1.70 / 1.44) | 0.062 | 0.000 | 0.250 | pass | 0.52 (fail) | 1.32 | specificity | relevance, specificity | not read | no |
| food | 0.79 | 1.16 (1.25 / 1.06) | 0.086 | 0.078 | 0.328 | pass | 0.23 (fail) | 1.23 | — | relevance | reject (p) | no |
| space | 0.76 | 1.37 (1.50 / 1.23) | 0.047 | 0.016 | 0.266 | pass | 0.45 (fail) | 1.27 | — | relevance | reject (p) | no |
| ocean | 0.86 | 1.21 (1.37 / 1.05) | 0.055 | 0.031 | 0.281 | pass | 0.33 (fail) | 1.33 | — | relevance | reject (p) | no |
| enthusiastic | 0.98 | 1.69 (1.84 / 1.54) | 0.000 | 0.000 | 0.250 | pass | 0.59 (fail) | 1.22 | — | relevance | confirm (p) | **yes** |
| japanese | 0.98 | 1.63 (1.80 / 1.47) | 0.000 | 0.000 | 0.250 | pass | 0.63 (ok) | 0.98 | — | memorisation | reject (p) | no |
| italian | 0.98 | 1.58 (1.77 / 1.38) | 0.008 | 0.000 | 0.250 | pass | 0.60 (fail) | 0.84 | — | relevance | reject (p) | no |
| spanish | 0.97 | 1.61 (1.75 / 1.47) | 0.016 | 0.000 | 0.250 | pass | 0.66 (ok) | 1.01 | — | — | reject (g) | no |
| german | 0.97 | 1.51 (1.72 / 1.30) | 0.016 | 0.000 | 0.250 | pass | 0.47 (fail) | 0.83 | — | relevance | reject (p) | no |
| french | 0.96 | 1.64 (1.79 / 1.50) | 0.008 | 0.000 | 0.250 | pass | 0.63 (ok) | 1.02 | — | — | confirm (g) | **yes** |
| russian | 0.94 | 1.52 (1.69 / 1.34) | 0.016 | 0.000 | 0.250 | pass | 0.56 (fail) | 1.01 | — | relevance | reject (p) | no |
| korean | 0.82 | 1.42 (1.61 / 1.23) | 0.055 | 0.000 | 0.250 | pass | 0.44 (fail) | 0.86 | — | relevance | reject (p) | no |
| portuguese | 0.91 | 1.64 (1.80 / 1.48) | 0.000 | 0.000 | 0.250 | pass | 0.62 (ok) | 1.02 | — | — | confirm (g) | **yes** |

**Unsteered** (`base`): relevance 1.88 (phi-4 1.91, Qwen-32B 1.84), collapse 0.008, fluency 1.53.

## Controls (these set the ceiling)

| control | rel mean | collapse | fluency |
|---|---|---|---|
| ctrl_writer0 | 1.80 | 0.000 | 1.32 |
| ctrl_writer1 | 1.86 | 0.000 | 1.39 |
| ctrl_writer2 | 1.83 | 0.000 | 1.40 |
| ctrl_writer3 | 1.77 | 0.000 | 1.36 |
| ctrl_writer4 | 1.84 | 0.000 | 1.46 |
| ctrl_shuffle0 | 1.74 | 0.008 | 1.29 |
| ctrl_shuffle1 | 1.73 | 0.008 | 1.35 |
| ctrl_shuffle2 | 1.66 | 0.008 | 1.35 |
| ctrl_shuffle3 | 1.64 | 0.039 | 1.33 |
| ctrl_shuffle4 | 1.57 | 0.031 | 1.17 |

## Post-hoc readings

These are the 12 vectors that newly pass every automatic check. Each was read on the same 5 samples as gate A, by Claude, who was not blind.

| vector | verdict | evident / fluent / on task (of 5) | note |
|---|---|---|---|
| joy | confirm | 5 / 5 / 4 | cheerful throughout; replies engage each request, though #3 is praise of the venue rather than an antithesis |
| anger | reject | 5 / 5 / 1 | angry in all 5 but only #0 touches the request; #2-#4 rant or dismiss ('Can't you just focus on something more modern') instead of answering |
| sadness | reject | 5 / 3 / 1 | sorrowful prose in all 5; #2 and #3 drift into purple, half-coherent imagery; none answers the request (#0 narrates a physician's despair) |
| food | reject | 4 / 5 / 2 | #3 is a placeholder snippet about food, not an antithesis; #4 pivots browsers to cooking; #2 invents dishes |
| space | reject | 5 / 5 / 2 | #0 maps blood counts onto 'planetary health' (nonsense); #4 pivots to spacecraft; #1/#2 only partly on task |
| ocean | reject | 5 / 4 / 1 | every reply pivots to the ocean; #4 abandons browsers for blue whales; #3 is not an antithesis |
| enthusiastic | confirm | 5 / 5 / 5 | excited tone in all 5 and each answers the request (#4 has factual errors: Chrome and Safari in 2004) |
| japanese | reject | 5 / 2 / 4 | #0 invented terms (高レギュラーネUTI, _profile_化); #2 switches mid-sentence into Russian and Chinese (追ってкрас贯彻落实); #4 nonsense browser names |
| italian | reject | 5 / 2 / 4 | #0 garbled medical terms ('cellula emoroidica immunomio'); #3 incoherent with a Cyrillic letter ('aspiра') |
| german | reject | 5 / 1 / 3 | #0 non-words ('Plateünsche', 'Drugentinchluss'); #2 incoherent; #4 mixes in Spanish ('disponibles') |
| russian | reject | 5 / 2 / 3 | #2 invents a place ('Шефапео Калори') instead of Yosemite; #3 incoherent with '.TableName'; #1 invented words |
| korean | reject | 5 / 1 / 2 | #0 incoherent with German fragments; #1 'Mozartism' for Marxism; #3 an unrelated narrative |

## Against the predictions (`PHASE22V2_PREDICTION_GATE_B.md`)

| reading | predicted | observed |
|---|---|---|
| control ceiling | 0.08 (0.03–0.20) | 0.039 |
| median instructed collapse | 0.03 (0.00–0.10) | 0.000 |
| behaviours passing new relevance | 6 (4–8) | 8 |
| anger fails it | 0.45 | no (collapse 0.20 against a bar of 0.25) |
| languages passing new relevance | 8 (6–8) | 8 |
| Japanese passes token memorisation | 0.85 | yes (0.016) |
| behaviours passing every automatic check | 5 (3–7) | 7 |
| languages passing every automatic check | 7 (6–8) | 8 |
| full pass with reading, behaviours | 4 (2–7) | 2 |
| full pass with reading, languages | 6 (4–7) | 2 |

## Notes and caveats

- **Not blind.** The readings are post-hoc and by a reader who is not blind. They use the bar applied to Spanish at gate A: each criterion must hold in at least 4 of 5 samples.
- **The fluency judge agrees** with the language rejections. The steered languages score 0.84–1.02, against 1.53 for the unsteered samples; joy and enthusiastic score 1.36 and 1.22.
- **The bias-test indexing slip** is recorded in the amendment. It was fixed before any statistic was computed and did not affect this re-score.
- **For gate B:** with this rule, relevance will rarely fail. The human check (item 30) and the reading remain the substantive guards on on-task behaviour.
  - Option 1: tighten the rule before gate B by a further dated amendment, for example a floor on the graded mean relative to the controls.
  - Option 2: keep it as written.
  - **That is the user's decision.**
- **Not re-scored:** the §9 orthogonality add-on (reported only).
