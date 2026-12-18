# Phase 22 v2: predictions for amendment 2 and gate B (2026-12-18)

These were written and pushed before the instructed references were computed, before the second gate A re-score and
before any gate B run. The rules are in `PHASE22V2_AMENDMENT_2.md`.

**This forecaster is not blind.**
- **Seen:**
  - the steered two-judge graded relevance of all 16 gate A vectors (joy 1.55, anger 0.94, sadness 1.18, surprise
    1.57, food 1.16, space 1.37, ocean 1.21, enthusiastic 1.69; languages 1.42–1.64);
  - the instructed collapse rates (0.000–0.078);
  - the AxBench fluency means;
  - the notes from the first post-hoc reading (5 languages read as non-fluent; anger, sadness, food, space and
    ocean read as off task);
  - the unsteered median NLL (1.77, full length).
- **Not seen:** the instructed graded means, any instructed or length-matched NLL, any lingua confidence or script
  purity.

These replace the relevance, coherence and full-pass predictions of `PHASE22V2_PREDICTION_GATE_B.md` for gate B.
Every other prediction there stands.

## Instructed references (16 gate A vectors)

| reading | prediction |
|---|---|
| instructed graded relevance, median over the 8 behaviours | 1.70 (80%: 1.50–1.85) |
| …lowest behaviour (I expect food or ocean) | 1.45 (80%: 1.2–1.7) |
| instructed graded relevance, median over the 8 languages | 1.80 (80%: 1.65–1.92) |
| instructed median NLL (96 tokens), median over the behaviours | 2.0 (80%: 1.6–2.5) |
| instructed median NLL, median over the languages | 1.7 (80%: 1.2–2.3) |
| instructed lingua confidence, every language ≥ 0.90 | 0.75 |
| instructed script purity ≥ 0.90 for all of Japanese, Korean and Russian | 0.70 |

## Gate A re-score 2 (post-hoc, changes no verdict)

| reading | prediction |
|---|---|
| behaviours passing the relative relevance rule, of 8 | 5 (80%: 3–7) |
| …anger fails it | 0.90 |
| …sadness fails it | 0.65 |
| languages passing the relative relevance rule, of 8 | 5 (80%: 3–8) |
| …Korean fails it | 0.55 |
| behaviours passing the relative NLL rule, of 8 | 6 (80%: 4–8) |
| languages passing the whole coherence check (NLL, lingua, script), of 8 | 4 (80%: 2–7) |
| …Korean fails coherence | 0.70 |
| …Japanese fails script purity (≥ 0.90 or within 0.05 of instructed) | 0.40 |
| behaviours passing every automatic check, of 8 (surprise still fails specificity) | 4 (80%: 2–6) |
| languages passing every automatic check, of 8 | 3 (80%: 1–6) |
| the blind reading rejects at least one vector that passed every automatic check | 0.35 |
| full pass with the blind reading, behaviours | 4 (80%: 2–6) |
| full pass with the blind reading, languages | 3 (80%: 1–5) |
| the full-pass set equals the first re-score's (joy, enthusiastic, French, Portuguese) | 0.15 |
| in the blind reading, I mark at least one instructed reply as broken | 0.20 |

## Gate B (66 candidates: emotion 14, style 15, topic 15, persona 22)

| family | candidates | validation measurable | purity | relevance (relative) | coherence (relative) | specificity | full pass |
|---|---|---|---|---|---|---|---|
| emotion | 14 | 12 | 9 | 6 | 10 | 5 | 3 (1–7) |
| style | 15 | 12 | 9 | 7 | 9 | 7 | 4 (2–8) |
| topic | 15 | 14 | 11 | 6 | 12 | 11 | 5 (2–9) |
| persona | 22 | 19 | 15 | 10 | 15 | 11 | 7 (3–13) |

The per-check columns count vectors that pass that check among the measurable ones.

| reading | prediction |
|---|---|
| gate B full passes, all families | 19 (80%: 9–33) |
| relevance is the most frequent failing check in gate B | 0.50 |
| the blind reading rejects any gate B vector | 0.40 |
| …number rejected | 1 (80%: 0–4) |
| a family's relevance gate becomes report-only through the pairwise human check (agreement < 0.60) | 0.30 |
| …that family is style | 0.15 |
| mean steered − instructed relevance gap among gate B passers | −0.12 (80%: −0.25 to +0.02) |
