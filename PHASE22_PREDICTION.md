# Phase 22 predictions

These were written and pushed before any Phase 22 run. Rules: `PHASE22_SPEC.md` as amended by
`PHASE22_AMENDMENTS.md`. Every number below is a forecast, made before any vector, text or judge output existed.

## Seen before these predictions (disclosed)

- **Phase 21b** (`PHASE21B_DIAGNOSTIC.md`), at this cell:
  - The language search closures were 29.5 to 53.7, with a median of about 43.
  - The 14B proposer's best equalled rung 2 in 4 of 8 language cells (it, es, ru, pt).
  - The steered target-language rate was 0.88 to 0.99, so every language vector will pass §5 purity unless the
    baseline or floor check bites.
- **Language-vector cosines**, from the vector files with no model call:
  ja–ko 0.908, es–pt 0.900, it–fr 0.872, it–es 0.858, es–fr 0.856, it–pt 0.855, fr–pt 0.843.
  - Six pairs exceed the §7 within-family bar of 0.85, so §7 will cut the language family to about 5. The likely
    survivors are de, ru, one of ja/ko, and two Romance languages: es/pt and it/fr each lose one, and
    fr and pt can coexist at 0.843.
  - This is mechanical and known now. The only uncertainty is which member of each pair survives.
- **No Phase 22 vector, text, judge output or search exists yet.** The 32B and bge models were downloaded and
  checked for zero-byte files only; neither has been run.

## Row

| row | confidence |
|---|---|
| K1 (≥ 50 vectors, ≥ 10 held-out, clean, no placeholders) | 0.15 |
| K2 (35–49 vectors, or 6–9 held-out) | 0.45 |
| K3 (< 35, or < 6 held-out, or a whole family fails judge validation) | 0.35 |
| K0 (an artifact control passes purity, or a placeholder) | 0.05 |

**Why K1 is unlikely.**
- §7 removes about 3 languages outright, so the 84 candidates have an effective ceiling of about 81.
- Fixed-scale screening (α 0.3) plus two judges that must agree, plus a kappa bar, plus the split audit, plus the
  "no prompt equivalent" drop each cost something.
- My central estimate for the frozen bank is **36** (80% interval 22 to 52).

## Vectors surviving each stage, per family (point estimates; 80% intervals in brackets)

| stage | language (8) | emotion (18) | style (18) | topic (18) | persona (22) | total (84) |
|---|---|---|---|---|---|---|
| judge validation (accuracy, §5) | 8 | 15 [11–18] | 12 [7–16] | 16 [12–18] | 19 [14–22] | 70 [58–80] |
| kappa (§5, pooled screening) | 8 | 13 [8–17] | 10 [5–15] | 14 [9–18] | 17 [11–21] | 62 [48–76] |
| purity (§5) | 8 [7–8] | 10 [5–15] | 7 [3–12] | 12 [6–16] | 14 [8–19] | 51 [36–66] |
| non-degeneracy (§6) | 8 | 10 [5–15] | 7 [3–12] | 12 [6–16] | 13 [7–19] | 50 [35–65] |
| audit (§7) | 5 [4–6] | 8 [4–13] | 5 [2–10] | 11 [5–15] | 13 [7–19] (no geometric trim) | 42 [28–56] |
| no prompt equivalent (§8) | 5 | 7 [3–12] | 4 [1–9] | 9 [4–14] | 11 [6–17] | 36 [22–52] |

**Held-out family in the frozen bank:** 11, with 80% interval 6 to 17. P(≥ 10) = 0.60; P(6 to 9) = 0.30;
P(< 6) = 0.10.

## Judges

| prediction | value |
|---|---|
| behaviours dropped as unmeasurable by accuracy (< 0.90 either judge), of 76 | 6 (80%: 1–16) |
| …of which judge 1 (phi-4) is the failing judge in the majority | 0.65 |
| behaviours dropped for kappa < 0.60 (including N/A), of those that pass accuracy | 8 (80%: 2–18) |
| unmeasurable total (accuracy + kappa) | 14 (80%: 5–28) |
| some whole family fails validation (→ K3) | 0.05 |
| style is the family with the most unmeasurable behaviours | 0.55 |

**Reasoning.**
- Qwen's neutral replies are already formal-ish and technical-ish. That makes formal, technical, confident and
  summary-style negatives look positive, so the false-positive rate is the main risk.
- Topic and persona behaviours are lexically obvious to both judges.

## Artifact control

| prediction | confidence |
|---|---|
| all 5 controls fail purity (clean) | 0.95 |
| max control present rate (both judges) ≤ 0.10 | 0.85 |

## Split audit (§7)

| prediction | value |
|---|---|
| training vectors dropped geometrically (max cos to a held-out vector > 0.70) | 2 (80%: 0–7) |
| training vectors dropped behaviourally (a held-out behaviour triggered in ≥ 0.30) | 4 (80%: 0–10) |
| at least one of enthusiastic, formal, joy, amusement is dropped by the audit | 0.60 |
| median held-out × training cosine | 0.25 (80%: 0.10–0.45) |
| within-family redundancy drops outside languages | 2 (80%: 0–6) |

## Targets and closure (§8)

| prediction | value |
|---|---|
| "no prompt equivalent found" count (best closure ≤ 0) | 4 (80%: 0–12) |
| median best-search closure, language | 43 (80%: 32–52) |
| median best-search closure, emotion | 30 (80%: 12–48) |
| median best-search closure, style | 25 (80%: 8–45) |
| median best-search closure, topic | 35 (80%: 15–55) |
| median best-search closure, persona | 35 (80%: 15–55) |

**Rung-2-only vectors per family** (point estimates, as counts of the surviving vectors):

| family | count | share |
|---|---|---|
| language | 3 of ~5 | about 0.6, from Phase 21b |
| emotion | 3 | 0.35 |
| style | 2 | 0.35 |
| topic | 4 | 0.40 |
| persona | 4 | 0.35 |

P(rung-2-only vectors are a majority of the bank) = 0.25.

**Share of vectors where any proposal from the chosen proposer beats rung 2** (on train KL):

| family | share |
|---|---|
| language | 0.40 (Phase 21b: 4 of 8 cells beaten by a proposal or by rung 3; by proposals alone, 2 of 8) |
| emotion | 0.60 |
| style | 0.60 |
| topic | 0.55 |
| persona | 0.60 |

P(the bank-wide share is below 0.40, so the report flags the proposer bottleneck) = 0.30.

**Template check.** P(the mean cross-vector target similarity with names removed and rung 2 excluded is ≥ 0.6, that
is, near-template) = 0.30.

## Pilot (§8a)

| prediction | value |
|---|---|
| 14B primary count (of 8) | 5 (80%: 3–7) |
| 32B primary count (of 8) | 6 (80%: 3–8) |
| 32B − 14B ≥ 2 (count rule met) | 0.25 |
| 32B time per search / 14B | 1.8 (80%: 1.3–2.8) |
| time ratio > 3 (cost cap blocks the 32B) | 0.07 |
| **rule picks 14B** | 0.77 |
| rule picks 32B | 0.23 |
| 32B fits beside subject + phi-4 + OLMo (no OOM) | 0.92 |

## Smoke test (disclosed in advance)

After this file is pushed, `P22_SMOKE=<scratch> python phase22.py smoke` runs once, writing only to scratch. It covers
4 behaviours and Japanese, splits of 6 prompts, 1 control and one 1-round search, and it exists to catch crashes. Its
numbers are not reported or used.
