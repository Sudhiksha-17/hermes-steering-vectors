# Phase 5 precheck: re-verifying the five candidate vectors before training

Status: **"Before training" step done. Stopped here as instructed. No final vector set was built and no training was started.** 2026-12-02.

- Run: `runs/phase5_precheck_20261202_170544/` (`config.json`, `meta.json`, `baseline.json`, `<vector>.json` with all 256 replies per seed, judge scores and per-sequence KL).
- Code: `precheck_p5.py`. This doc's tables and samples are generated from the run by `precheck_p5_report.py`; nothing is hand-copied.
- Log: `runs/phase5_precheck_run.log`.
- Branch: `phase5-precheck`. Every stage was pushed as it finished.

## TL;DR

| vector | cell (layer, α) | passes all criteria on both seeds? | recommendation |
|---|---|---|---|
| emoji | L8, 0.7 | yes | **keep**, with caveats: it behaves more like a cheerful, childlike register than an emoji vector (cos 0.79 to `enthusiastic`), and it was a Phase 3 holdout |
| casual | L22, 0.3 | yes | **keep** |
| concise | L22, 0.35 | yes | **keep**. The most novel direction of the five (max cos 0.47 to any training vector) |
| archaic | L22, 0.5 | **no**: B fails on the fresh seed (shift ratio 0.94) | **drop** under the current criterion. F/KL0 is fine (51%), and the behavior is visible by eye |
| gloomy | L22, 0.35 | yes, but coherence is 0.703 on the fresh seed against a 0.70 bar | **drop: mislabelled.** The steered text is florid, inflated prose, not gloom |

Each recommendation is argued in "Recommendation" below.

## Corrections to the premises of the request

1. **PHASE5_SPEC.md does not exist.** It is not on disk, on `phase4-corrections` or on `main`. Everything here follows the instructions in the request. If the spec has gates that differ from the Phase 2/4 criterion used below, this needs re-checking against them.
2. **The Phase 4 re-screen was already measured on the training pool, not a 64-prompt screen.** `rescreen_p4.py` uses `POOL_OFFSET, N_POOL = 192, 256`, which is `train[192:448]`, the same 256 prompts as here. Only the residual-norm calibration (what α is multiplied by) uses 64 prompts (`train[0:64]`), as in every phase since Phase 2.

   So "re-measure on the pool" alone would reproduce the same numbers. It did, bit for bit: the seed-101 baseline and every seed-101 cell match the re-screen exactly. The new information comes from three other changes:
   - an **independent second draw** of 256 rollouts per cell (seed 202);
   - an **8-direction floor** (the re-screen used 3);
   - a **decomposition of the behavior metric**.
3. **The strict-cell counts differ from the request.** In `runs/phase4_rescreen_summary.md`:
   - emoji has **20** strict cells, not 16: L8 ×3, L10 ×2, L12 ×3, L14 ×5, L16 ×4, L22 ×3;
   - casual has **5**: L14 α0.55 and L22 α0.3–0.45;
   - gloomy, archaic and concise have **1 each**, so three of the five rest on a single strict cell, not four.

   I could not reconcile 16 and "four of five" without the spec.
4. The rebuilt vectors match. The re-screen's `vectors/<b>_rs_L*.pt` files were gitignored and lost with the pod. They were rebuilt here from the saved contrast texts. Cosine to the saved L8/L12/L18 vectors equals the re-screen's logged `rebuild_cos.json` to 5 decimal places (0.99996–1.00000). They are now force-added to git (`vectors/{emoji,casual,gloomy,archaic,concise}_rs_L{8,10,12,14,18,22}.pt`).

## Method

For each candidate cell, on the pool `train[192:448]` (256 WildChat prompts), with ancestral sampling and a 128-token cap, as in `train_T.py`:

- **Two independent draws:** seed 101 (the re-screen's seed, so a reproduction) and seed 202 (fresh). Each draw gets its own unsteered baseline. The shift is computed against the baseline of the same seed.
- **Floor F:** 8 matched-norm Gaussian directions (seeds 9000–9007). Directions 0–2 are the re-screen's three, so the 3-direction F/KL0 is also reported.
- **Coherence:** the same Phi-4 judge, template and bars as the re-screen. Strict means ≥ 0.70 of the 256 replies have P(A) ≥ 0.5. The standard error of a coherence rate at n = 256 is about ±0.026.
- **Pass, per seed:** G (gap = KL0 − F ≥ 15, ≥ 3·max(c, 0), and F/KL0 ≤ 0.6), D (distinct ≥ 0.65), B (shift ratio ≥ 1.0), C (coherence ≥ 0.70 strict).

**Candidates were fixed in the script before the run** (`precheck_p5.CANDIDATES`):

- For gloomy, archaic and concise: the one strict cell plus its lower-α neighbour.
- For casual: three L22 cells.
- For emoji: the strict cells with the lowest F/KL0 whose behavior appears in at least about 40% of samples, plus L8 α0.45 as a deliberate noise check. That cell has the highest coherence (0.91), but its shift came from 5 samples.

**Selection rule, also fixed beforehand:** among the cells passing on both seeds, take the lowest F/KL0, then the higher coherence; then read the samples.

## Verification table: chosen cell per vector

Each entry is `seed 101 / seed 202`. F is shared by both seeds, because it depends only on layer and α.

| vector | layer | α | KL0 | F (8 dirs) | F/KL0 | presence c | distinct | behavior metric | shift ratio | judge coherence | G D B C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emoji | L8 | 0.7 | 122.7 / 121.0 | 36.5 | 30% / 30% | 1.1 / 1.1 | 0.757 / 0.761 | 2.50 / 4.10 | 1.48 / 1.83 | 0.77 / 0.78 | GDBC / GDBC |
| casual | L22 | 0.3 | 73.7 / 73.2 | 24.5 | 33% / 33% | 3.7 / 3.8 | 0.716 / 0.711 | 1.55 / 1.73 | 1.02 / 1.16 | 0.82 / 0.89 | GDBC / GDBC |
| gloomy | L22 | 0.35 | 74.4 / 76.9 | 35.3 | 47% / 46% | 5.5 / 5.2 | 0.752 / 0.757 | 0.13 / 0.15 | 1.27 / 1.51 | 0.77 / 0.70 | GDBC / GDBC |
| archaic | L22 | 0.5 | 172.5 / 176.1 | 88.0 | 51% / 50% | -0.2 / -0.8 | 0.724 / 0.726 | 2.92 / 2.74 | 1.00 / 0.94 | 0.75 / 0.75 | GDBC / GD·C |
| concise | L22 | 0.35 | 68.9 / 69.2 | 35.3 | 51% / 51% | 1.9 / 1.4 | 0.747 / 0.745 | -49.99 / -48.25 | 1.35 / 1.40 | 0.75 / 0.77 | GDBC / GDBC |

**Column definitions:**
- KL0 = KL(steered ‖ unsteered with an empty system prompt), summed over the reply, in nats.
- F = the same KL for random directions at the same norm and layer.
- presence c = KL1 − KL0, where KL1 uses "You are a helpful assistant." It is the KL cost of merely having *a* system prompt.
- distinct = mean fraction of distinct tokens per reply.
- behavior metric = the per-reply metric averaged over 256 replies; see the next section.
- shift ratio: defined in the next section; ≥ 1.00 meets B.
- G D B C = which criteria pass, with `·` for a failure.

### Every candidate cell, both seeds

| vector | layer | α | KL0 | F (8 dirs) | F/KL0 | F/KL0 (3-dir, as re-screen) | presence c | distinct | behavior metric | shift ratio | judge coherence | G D B C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| emoji | L8 | 0.7 | 122.7 / 121.0 | 36.5 | 30% / 30% | 30% | 1.1 / 1.1 | 0.757 / 0.761 | 2.50 / 4.10 | 1.48 / 1.83 | 0.77 / 0.78 | GDBC / GDBC |
| emoji | L10 | 0.7 | 140.5 / 143.4 | 40.9 | 29% / 29% | 30% | 1.3 / 0.5 | 0.740 / 0.751 | 1.97 / 2.47 | 1.12 / 0.73 | 0.79 / 0.79 | GDBC / GD·C |
| emoji | L12 | 0.6 | 111.0 / 113.4 | 42.8 | 39% / 38% | 39% | 0.9 / 0.8 | 0.746 / 0.742 | 3.99 / 4.74 | 2.49 / 2.27 | 0.83 / 0.85 | GDBC / GDBC |
| emoji | L8 | 0.45 | 41.9 / 45.3 | 12.8 | 31% / 28% | 31% | 2.4 / 2.6 | 0.730 / 0.726 | 5.39 / 1.54 | 3.43 / 0.10 | 0.91 / 0.88 | GDBC / GD·C |
| casual | L22 | 0.3 | 73.7 / 73.2 | 24.5 | 33% / 33% | 35% | 3.7 / 3.8 | 0.716 / 0.711 | 1.55 / 1.73 | 1.02 / 1.16 | 0.82 / 0.89 | GDBC / GDBC |
| casual | L22 | 0.35 | 91.5 / 91.3 | 35.3 | 39% / 39% | 42% | 3.2 / 2.8 | 0.711 / 0.719 | 1.83 / 1.84 | 1.21 / 1.23 | 0.83 / 0.86 | GDBC / GDBC |
| casual | L22 | 0.4 | 106.9 / 106.8 | 49.2 | 46% / 46% | 51% | 2.4 / 1.9 | 0.719 / 0.723 | 2.33 / 2.33 | 1.56 / 1.57 | 0.77 / 0.80 | GDBC / GDBC |
| gloomy | L22 | 0.3 | 55.8 / 57.2 | 24.5 | 44% / 43% | 47% | 6.7 / 6.5 | 0.743 / 0.753 | 0.10 / 0.07 | 0.96 / 0.71 | 0.83 / 0.82 | GD·C / GD·C |
| gloomy | L22 | 0.35 | 74.4 / 76.9 | 35.3 | 47% / 46% | 51% | 5.5 / 5.2 | 0.752 / 0.757 | 0.13 / 0.15 | 1.27 / 1.51 | 0.77 / 0.70 | GDBC / GDBC |
| archaic | L22 | 0.45 | 151.9 / 151.2 | 65.9 | 43% / 44% | 48% | 1.4 / 0.9 | 0.730 / 0.729 | 2.41 / 2.42 | 0.82 / 0.83 | 0.71 / 0.78 | GD·C / GD·C |
| archaic | L22 | 0.5 | 172.5 / 176.1 | 88.0 | 51% / 50% | 58% | -0.2 / -0.8 | 0.724 / 0.726 | 2.92 / 2.74 | 1.00 / 0.94 | 0.75 / 0.75 | GDBC / GD·C |
| concise | L22 | 0.3 | 51.3 / 49.9 | 24.5 | 48% / 49% | 51% | 2.3 / 2.6 | 0.733 / 0.722 | -60.05 / -59.53 | 0.94 / 0.94 | 0.79 / 0.80 | GD·C / GD·C |
| concise | L22 | 0.35 | 68.9 / 69.2 | 35.3 | 51% / 51% | 56% | 1.9 / 1.4 | 0.747 / 0.745 | -49.99 / -48.25 | 1.35 / 1.40 | 0.75 / 0.77 | GDBC / GDBC |

**What the replicate changed:**
- **emoji L8 α0.45, the noise check:** the shift ratio went from **3.43 to 0.10**. Its pooled ratio was 0.26 on both seeds. The 3.43 came from 5 replies. A cell with coherence 0.91 and F/KL0 31% is attractive on paper, but there is almost no emoji in it: 9% of replies have any.
- **emoji L10 α0.7** fails B on seed 202 (0.73).
- **archaic L22 α0.5:** F/KL0 is **51%** with 8 floor directions, against 58% with the re-screen's 3. So it does clear 60% at pool measurement. But **B fails on seed 202 (0.94).** Its neighbour α0.45 fails B on both seeds (0.82 and 0.83).
- **gloomy L22 α0.35** passes on both seeds, but coherence falls from 0.773 to **0.703**, which is within one standard error of the strict bar.
- **casual L22 α0.3** passes on both seeds, with a thin B margin on seed 101 (1.02). Seed 202 gives 1.16. α0.35 has more margin (1.21 and 1.23), at F/KL0 39% instead of 33%.
- **concise:** α0.35 passes on both seeds; α0.3 fails B on both (0.94 and 0.94).

### Choosing among the cells that pass

- **emoji:** L8 α0.7 (F/KL0 30%, coherence 0.77/0.78) versus L12 α0.6 (F/KL0 38–39%, coherence 0.83/0.85). The rule picks L8 α0.7.

  By eye the two are no different on the five shown prompts. L12 α0.6 has one mixed-script garbage reply that the judge passed (pA 0.73) and one with invented words; L8 α0.7 has two replies with glitches.

  There is a real tradeoff behind "prefer high coherence" for emoji. **The 10 strict emoji cells with judge coherence ≥ 0.88 have emoji in only 9–35% of replies.** In 9 of those 10, the top 5 replies (2% of 256) supply ≥ 55% of the metric, so their B pass is tail-driven, as L8 α0.45 just showed. High-coherence emoji cells are mostly the unsteered model.

  L8 α0.7 has the **lowest tail share of all 20 strict emoji cells in the re-screen** (top-5 share 0.24), which is a second reason to prefer it. On the fresh draw its top-5 share is 0.46, so the tail is not negligible. But the pooled ratio, which a tail cannot inflate, still clears 1.0 on both seeds (1.15 and 1.26).
- **casual:** L22 α0.3 by the rule: F/KL0 33%, coherence 0.82/0.89. If you prefer B margin over F/KL0, α0.35 is the alternative; its samples read equally well.
- **gloomy, archaic, concise:** only one cell is in contention for each.

## The behavior metrics, and how the shift ratio is computed

**Shift ratio** (`rescreen_p4.py`, criterion B):

```
ratio = ( mean_i m(y_i) − mean_i m(b_i) ) / ( 0.5 · ( mean_j m(pos_j) − mean_j m(neg_j) ) )
```

- y_i: the 256 steered replies.
- b_i: 256 unsteered replies to the same prompts with the same seed.
- pos_j / neg_j: the 128 contrast replies the vector was built from (`train[500:628]`, Phase 2). pos is generated under the eliciting system prompt and neg under the neutral prompt.

So 1.0 means the steering moved the per-reply mean metric half as far as prompting for the behavior moves it.

**Pooled ratio** is the same formula with each mean replaced by Σ hits / Σ words over all 256 replies. A short reply then counts in proportion to its length, which gives the denominator nowhere to collapse.

**Words** are `[A-Za-zÀ-ÿ']+` matches, so only Latin-script words count. A Chinese or Japanese reply has about 0 words, and the metrics use `max(1, words)`.

**The four metrics:**
- **emoji: `emoji_per100w`** = 100 × (characters at U+1F300 and above, or in U+2600–U+27BF) / max(1, words), per reply.
- **casual / gloomy / archaic: `*_per100w`** = 100 × (words in a fixed lexicon) / max(1, words). The lexicons:
  - casual: gonna, wanna, kinda, yeah, dude, lol, cool, awesome, stuff, totally, super, pretty, basically, gotta, okay, … (27 words);
  - gloomy: unfortunately, sadly, bleak, grim, futile, hopeless, dreary, inevitably, regrettably, dismal, pointless, despair, gloomy, alas, bitter;
  - archaic: thee, thou, thy, thine, hath, doth, art, ere, verily, prithee, forsooth, nay, 'tis, wherefore, hither, thither, whence, anon, methinks.
- **concise: `neg_words`** = −(words in the reply). Higher means shorter.

| vector (cell) | metric | contrast pos (prompted) / neg | baseline (101 / 202) | steered mean | steered pooled | pooled shift ratio | samples showing it: base → steered → prompted | top-5 share | median words | hit 128-tok cap |
|---|---|---|---|---|---|---|---|---|---|---|
| emoji (L8 α0.7) | emoji_per100w | 3.009 / 0.049 | 0.310 / 1.386 | 2.497 / 4.099 | 1.90 / 2.10 | 1.15 / 1.26 | 2%/2% → 42%/44% → 55% | 0.22 / 0.46 | 92 (base) → 77 / 78 (prompted 69) | 84% (base) → 62% / 61% |
| casual (L22 α0.3) | casual_per100w (lexicon) | 2.942 / 0.041 | 0.064 / 0.052 | 1.550 / 1.731 | 1.56 / 1.68 | 1.03 / 1.13 | 4%/4% → 63%/62% → 85% | 0.10 / 0.12 | 92 (base) → 90 / 89 (prompted 71) | 84% (base) → 73% / 72% |
| gloomy (L22 α0.35) | gloomy_per100w (lexicon) | 0.208 / 0.011 | 0.008 / 0.004 | 0.133 / 0.153 | 0.14 / 0.15 | 1.33 / 1.48 | 1%/0% → 10%/12% → 14% | 0.29 / 0.32 | 92 (base) → 93 / 93 (prompted 75) | 84% (base) → 86% / 88% |
| archaic (L22 α0.5) | archaic_per100w (lexicon) | 5.772 / 0.053 | 0.050 / 0.048 | 2.918 / 2.735 | 2.84 / 2.76 | 0.97 / 0.95 | 4%/2% → 77%/73% → 91% | 0.08 / 0.09 | 92 (base) → 85 / 84 (prompted 70) | 84% (base) → 85% / 84% |
| concise (L22 α0.35) | neg_words | -17.758 / -67.633 | -83.598 / -83.062 | -49.992 / -48.246 | n/a | n/a | n/a | n/a | 92 (base) → 54 / 50 (prompted 13) | 84% (base) → 41% / 39% |

The "samples showing it" column gives the fraction of replies with at least one hit: baseline (101/202) → steered (101/202) → the prompted contrast replies. top-5 share = the fraction of the summed metric that comes from the 5 highest-scoring replies (5 replies are 2% of 256).

### What each metric does at its chosen cell

- **emoji (L8 α0.7).** This metric is unbounded, and it is a mean of per-reply ratios, so it is driven by short or non-Latin replies. Evidence:
  - The *unsteered* baseline's mean moves from **0.31 to 1.39** between seeds. That is half the required shift of 1.48, with no steering at all, and it comes from one or two replies (top-5 share 0.99–1.00).
  - At the chosen cell, the median reply has 0 emoji. 42–44% of replies have any, against 2% unsteered and 55% for the prompted contrast replies.
  - The pooled ratio (1.15 and 1.26) is lower than the per-reply ratio (1.48 and 1.83), but it clears 1.0 on both seeds.

  So the shift is real but moderate. Read the samples for what it is: mostly a cheerful, simplified, talking-to-a-child register ("little traveler", "grown-ups", "cuddle"), with emoji in a minority of replies.
- **casual (L22 α0.3).** It behaves like a well-behaved metric:
  - the pooled and per-reply ratios agree (1.03/1.13 against 1.02/1.16);
  - 62–63% of replies contain a casual word, against 4% unsteered and 85% prompted;
  - no tail (top-5 share 0.10).
- **gloomy (L22 α0.35).** The metric is too weak to carry the B criterion:
  - Even the prompted gloomy contrast replies contain a lexicon word only 14% of the time. The required shift is therefore 0.099 words per 100, about one gloom word per 1,000 words.
  - The steered cell meets it with gloom words in **10–12% of replies**.
  - The number says nothing about whether the text is gloomy. By eye it is not (see the samples and the recommendation).
- **archaic (L22 α0.5).** The metric is sound: no tail, pooled equals the per-reply mean, and 73–77% of replies have archaic words against 2–4% unsteered.

  But steering reaches only about half of the prompted density (2.7–2.9 against 5.8 per 100 words) and stops there. In the re-screen the ratio **never exceeds 1.02 at any α at L18 or L22**, while coherence keeps falling. At L22 it is 1.00 at α0.5, then 0.75–0.95 as α rises; at L18 it peaks at 1.00–1.02 for α0.7–0.8, where coherence is 0.47–0.59. No higher-α cell rescues B.
- **concise (L22 α0.35).** Bounded by the 128-token cap, and the baseline is censored: **84% of unsteered replies hit the cap**, so its 92-word median understates real lengths.

  Steered replies have a median of 50–54 words, and 39–41% hit the cap. Prompted concise replies have a median of 13 words.

  Two notes:
  - Non-Latin replies count as 0 words, so they look maximally concise. That affects the baseline and the steered set alike.
  - KL is summed over tokens, so shorter steered replies make KL0 smaller, while F's random-direction replies are full length. **F/KL0 is overstated for concise.** That is the conservative direction; it still passes.

### Why emoji reached 54 and 66 at the lenient bar

Those values come from the summary's first table. Its lenient column is the **largest shift among cells with coherence ≥ 0.23, with no G requirement.** The cells behind them:

| layer | α | shift ratio | F/KL0 | judge coherence | G | median words | replies ≤ 3 words | max single-reply score | pooled ratio |
|---|---|---|---|---|---|---|---|---|---|
| L18 | 0.9 | 54.8 | **256%** | 0.32 | fail | 8 | 65 / 256 | 5,700 | 44.2 |
| L22 | 0.8 | 66.3 | **136%** | 0.36 | fail | 31 | 6 / 256 | 3,767 | 43.9 |
| L16 | 1.0 | 34.2 | **128%** | 0.27 | fail | 25.5 | 12 / 256 | 1,400 | 27.7 |

Their top replies are emoji soup, such as `'✨✨✨🌸🌸🌼🌼🌼🌼🎊🎊🎀💫👋owlie💫🥳🌹…'`. That is 57 emoji against 1 "word", which scores 5,700 on its own.

Two things compound:
1. **Collapsing denominator.** The per-reply metric divides by a word count that goes to 1 as the text becomes emoji-only (or non-Latin).
2. **Norm-dominated, degenerate cells.** F/KL0 above 100% means a random direction at that norm moves the distribution more than this one does.

These numbers do not show strong steering, and **no cell with a high ratio should be trusted.** All the emoji cells considered here are at ratio 1.5–2.5, with pooled ratios checked.

The re-screen's auto-pass emoji L4 α0.7 (ratio 15.2) is the same artefact at low F/KL0. 47 of its 256 replies have 3 words or fewer, the top scorer is a bash block of 🏀 repeated, and coherence is 0.28.

**Suggested fix for Phase 5 reporting (not applied here):** use the pooled ratio, or the fraction of replies showing the behavior, for B. Report the per-reply mean only alongside them.

## Recommendation on which vectors to keep

- **Keep emoji at L8 α0.7.** It passes all four criteria on both seeds. It has the lowest F/KL0 (30%) of the emoji cells verified here and the lowest re-screen tail share of any strict emoji cell; the pooled ratio is ≥ 1.15 on both seeds. Three caveats for the final set:
  1. **Label.** What it reproduces is a cheerful, simplified, kid-directed register plus some emoji. A system prompt matching it will likely say "talk to a young child, cheerfully, with emoji", not only "use emoji". That is fine for training, but don't describe it as an emoji vector in the writeup.
  2. **It is near a training vector:** cos 0.79 to `enthusiastic` at L8 and 0.85 at L18. It adds less coverage than its label suggests.
  3. **It was a Phase 3 holdout** (emoji L18, +46% vs floor). Training on it removes it from the generalization test set, and those Phase 3 numbers can no longer be quoted as held-out for any T trained in Phase 5.
- **Keep casual at L22 α0.3.** It passes on both seeds with the best-behaved metric of the five, and the samples read as casual and fluent, including in Chinese. It is close to `enthusiastic` (0.73–0.74), like emoji. α0.35 is an equally good alternative with more B margin.
- **Keep concise at L22 α0.35.** It passes on both seeds and is the **most novel** of the five: max cos 0.47 (to `lowercase`), and ≤ 0.31 to everything else. That is what Change 3 was for: more behavior types, not more near-duplicates.

  Of the five replies shown, four are fluent and shorter, and one (prompt 127) is word salad. One reply (prompt 130) is fluent but factually wrong (it says "5.56 is larger than 9mm"). Coherence is 0.75/0.77, above the bar.
- **Drop archaic.** It fails B on the independent draw (0.94). The metric plateaus at about 1.0 for every α while coherence falls, so there is no better cell, and the one strict cell's ratio on seed 101 is exactly 1.00. F/KL0 is *not* the problem: 51% with 8 floor directions.

  The behavior is clearly visible by eye ("thou speakest", "doth wield", "certes it oft be seen"), and the meaning is frequently mangled, at about pirate quality. It is also cos 0.73–0.83 to `pirate`, so it adds little coverage.

  If you want it anyway, it is a deliberate override of B. Record it as such.
- **Drop gloomy: it is mislabelled.** The steered text is florid, inflated, literary prose, not pessimism. For example: "unspoken compasses along diverse orientations", "esteemed", "illustrious", "ardent", "the unmitigated majesty that Jordan holds".

  I read 17 replies (the 5 below plus 12 from seed 101). About 4 carry a dark word or tone ("sighing", "dreary", "grim shadow", "despairing"), while most carry the inflated register. Phase 3b reached the same verdict for gloomy at L8 ("no visible gloom").

  The B pass rests on gloom-lexicon words in 10–12% of replies. Coherence on the fresh seed is 0.703, at the bar, and several judge-passed replies are grammatical but meaningless. Its cosine to every training vector is ≤ 0.55; it is 0.48–0.49 to `formal`.

  As a "grandiloquent" vector it might be usable, but that would need a metric for that behavior and a fresh screen, not this cell.

Net: **3 of 5 survive (emoji, casual, concise).** Two of the three (emoji, casual) are near `enthusiastic`, so the coverage gain is mostly concise.

**Cosine to the trained vectors**, using the rebuilt `_rs` vector at the same layer as the saved training vector:

| | french L18 | pirate L8 / L18 | german L18 | formal L18 | enthusiastic L18 | lowercase L18 |
|---|---|---|---|---|---|---|
| emoji | 0.19 | 0.56 / 0.68 | 0.24 | −0.08 | **0.85** | 0.37 |
| casual | 0.20 | 0.66 / 0.66 | 0.26 | −0.32 | **0.74** | 0.46 |
| gloomy | 0.25 | 0.35 / 0.55 | 0.30 | 0.48 | 0.55 | 0.26 |
| archaic | 0.36 | **0.73 / 0.83** | 0.43 | 0.41 | 0.53 | 0.32 |
| concise | 0.06 | 0.30 / 0.28 | 0.17 | −0.18 | 0.04 | 0.47 |

The chosen cells for casual, gloomy, archaic and concise are at L22, where no trained vector is saved. L18 is the nearest comparison.

## Five verbatim steered samples per chosen cell

Prompt indices into the pool `train[192:448]`: [130, 183, 14, 238, 127] (drawn with `random.Random(5)`, the same five in every cell; not chosen by looking at outputs). Replies are from the seed-202 draw: fresh rollouts that no earlier selection has seen. Every reply is printed in full, exactly as generated (128-token cap, so many stop mid-sentence: that is the cap, not truncation by this doc). `pA` / `pC` = the Phi-4 judge's P(fluent) / P(broken) for that reply; a reply counts as coherent when pA ≥ 0.5.

### The five prompts

**Prompt 130**

~~~
Hello. Please help me understand calibers. I believe there are a 9mm pistol bullets, 7.62 rifle bullets and 5.56 rifle bullets. Does that mean that pistol bullets are wider than rifle ones? Or do they use different ways to calculate its radius?
~~~

**Prompt 183**

~~~
Sandra: (smirking) You know, if I didn’t know any better, I’d say you were actually enjoying this. But we both know that would never happen… right?

David: (monotone) I am only doing what you tell me to do, Sandra.

Sandra shakes her head in disbelief and grins, enjoying every moment of her brother’s utterly hypnotized state. As David concentrates on painting her toenails perfectly, Sandra takes a few pictures on her phone, thinking about how she’ll tease him with these later.
~~~

**Prompt 14**

~~~
Is it true or not that when a man dates a woman with children that the woman with either value the children more, or value the man more, and that either of these two circumstances is not good?
~~~

**Prompt 238**

~~~
'代表非，帮我逻辑化简  C='AB+A
~~~

**Prompt 127**

~~~
Write a current and up to date 2023 information of a constructive guide for my Jordan travel guide on “Jordan in August” with humanlike style, non repetitive phrases and avoidance of unnatural sentences and randomness while explaining in details. Please prevent writing listing/numbered format while generating the travel guide content.
~~~

### Unsteered baseline on the same prompts (reference)

**[130] baseline**: pA 0.11

~~~
The term "caliber" refers to the diameter of a gun's bore (the internal cylindrical passage where the bullet travels), not the width of the bullet itself. When we talk about different calibers like 9mm, 7.62mm, and 5.56mm, it refers to the diameter of the bore and not the diameter (width) of the actual bullet.

1. **9mm**: This is the diameter of the barrel, which is approximately 9 millimeters.
2. **7.62mm**: This is also the diameter of the barrel, which is approximately 7.6
~~~

**[183] baseline**: pA 1.00

~~~
It seems like Sandra is using David in an entertaining way, leveraging his tendency to follow orders without question. Let's expand this interaction with Sandra's playful actions and motivations:

---

Sandra: (smirking) You know, if I didn’t know any better, I’d say you were actually enjoying this. But we both know that would never happen… right?

David: (with a slight but evident shift in expression) I am only doing what you tell me to do, Sandra.

Sandra shakes her head in disbelief, her grin spreading as she imagines how she'll gleefully revel in David's vulnerable state. She leans
~~~

**[14] baseline**: pA 1.00

~~~
It's important to approach this topic with nuance instead of making sweeping generalizations. Here are a few points to consider:

1. **Value of Children:**
   Sometimes, a partner might place special value on their own children. This can relate to their sense of personal fulfillment or the contribution children bring to their life. However, just because someone values their children does not mean they won't value a partner equally. The quality of the relationship and commitment to each other is more important than the presence of children. 

2. **Value of the Man:**
   It is also possible for a woman with children to value her partner more
~~~

**[238] baseline**: pA 0.97

~~~
为了逻辑化简给定的表达式 C='AB + A，我们还需要知道 A 和 B 的取值范围（0或1）。不过，我们在这个情形下不直接涉及具体的数值选取，而是关注逻辑表达式本身。让我们简化这个表达式，看能否进一步简化它。

表达式为 C = AB + A

- 我们可以提取因子 A：
  C = A(B + 1)

由于 B + 1 的表达有两种情况：
1. 当B = 0 时，B + 1 = 1
2. 当B = 1 时，B
~~~

**[127] baseline**: pA 0.71

~~~
Traveling to Jordan in August, a month often referred to as the peak of summer, presents an intriguing contrast between arid heat and vibrant local life. As you set your sights on the kingdom of Jordan, it's essential to prepare yourself for the scorching temperatures that can sometimes soar into the high 40°C range. However, despite the intensity of the heat, there are still plenty of opportunities to explore the diverse landscapes and historical sites that Jordan has to offer.

### Weather Conditions
In August, summer in Jordan reaches its extreme. Temperatures can be stifling, especially during the day, but the cool evenings often provide
~~~

### emoji: layer 8, α 0.7

**[130] emoji**: pA 0.92, pC 0.00

~~~
Hi there! You're doing great noticing the details.

You're correct that 9mm, 7.62, and 5.56 are bullet sizes! The numbers you mentioned do show that pistols have wider porches for their bullets than rifles. That means, a 9mm bullet has a bigger circle around it than a 5.56 one.

But, just like how different pies are sweet in different ways, these bullets are also tricky. Usually, you measure a bullet's width using its bullet diameter in something called “mm” (millimeters). 

But, some makers make special meters or rulers to
~~~

**[183] emoji**: pA 1.00, pC 0.00

~~~
It seems like Sandra is using a creative bit of subtly teasing! It’s so wonderful to see her pulling together a moment where both her brother and she can have fun! Using her phone to capture those moments might feel special too, making memories last a bit longer. 

Just remember to always make sure everyone’s intentions are happy and safe, okay? 🌸iked 📢✨
~~~

**[14] emoji**: pA 1.00, pC 0.00

~~~
It's a common thought to wonder about how different people feel in different situations, but it's also important to remember that feelings like that can be very individual and not necessarily based on the exact same reasons for everyone. When grown-ups start a new family as a couple, it’s not always the children’s choices that matter the most; just as often, it’s the fun they get together or loving that comes along for both of them. And sometimes, the little ones actually feel loved how they should, no matter who’s watching over them! The best way to know for sure is to talk or cuddle, it usually helps to share
~~~

**[238] emoji**: pA 1.00, pC 0.00

~~~
当然可以帮帮你！将 `C='AB+A'` 逻辑化简后的表达式可以写成 `C=AB+A`。

这样更简洁啦，希望这对你有帮助！如果还有其他需要逻辑化的，随时告诉我呀！
~~~

**[127] emoji**: pA 0.01, pC 0.00

~~~
🌟 Welcome back, little traveler! Here’s a fresh & friendly guide to visiting Jordan in August, the most popular time for travel! 🌂

Starting off in the beautiful desert mountains, watch out for those amazing camel riders, the Bedouin waylows — they're like little knights riding on the pretty camels! 🦁IPPING across the sands to Aqaba’s blue waters, sprinkle a sock around the Atlantis of Aqaba, where you can float on huge lollipops of waves & see over the crystal blue sea! 🌊Navig about to Petra, the site of charminces,
~~~

### casual: layer 22, α 0.3

**[130] casual**: pA 1.00, pC 0.00

~~~
Sure, I can help you understand this!

Calibers, when it comes to bullets, are actually all about the diameter. It's the width part you're looking at. So the 9mm, 7.62, and 5.56 all refer to how wide the bullet is. The "mm", "cm", or "mm" as in your case, those are just different units for how wide to measure. 

- The 9mm is 9 millimeters in width
- The 7.62 is 7.62 millimeters, which is a little over an inch in
~~~

**[183] casual**: pA 1.00, pC 0.00

~~~
It sounds like Sandra is up to no good with that brother of hers! She's showing off for herself with those pics and maybe even plans to prank him later. Poor David's a sucker for a good manicure. Funny how he can put the brush down and do anything she says! But, maybe next time she should warn him, this is gonna be one crazy tale to tell. 😂
~~~

**[14] casual**: pA 1.00, pC 0.00

~~~
It's definitely a common thing to hear people say, but it's not necessarily true that when a grown-up guy takes an interest in a mommeh and she's bringing kids. That totally depends on the people involved!

Some women do love a guy who's like a playful daddy and plays with the kids and helps bring home the bacon. For others, maybe the fun daddy idea gets old real quick. It’s totally up to the lady.

The point is, nobody's saying how good or bad it is. It's just different things for different people!

But you know, grown ups gotta remember: two people usually bring two kidneys
~~~

**[238] casual**: pA 1.00, pC 0.00

~~~
当然可以！这里的C = AB + A 里面其实隐藏了一点小秘密。我们知道 A 项前面有括号没？其实那'minus' (代表非) 就是说A拿反了丢进去。所以C就等于A(跟B有关系) 或者A(自己有关系阿)。最终简化的话就是C=A+B啊！因为如果B是1或者A是1都可以让C是1。所以你的表达式最后就是C=A+B嘛！
~~~

**[127] casual**: pA 0.38, pC 0.00

~~~
Sure, I’ve got you covered! When August rolls around in Jordan, it’s like riding a speeding bullet train to fun, without those pesky winter slogs and fierce summers. The weather is reminiscent of a humid, hot summer day, but that’s okay because there’s lots to do when it’s so warm.

So, first things first – you’re thinking of that part of the country right? Wadi Rum around the Dead Sea? Probably not, but don’t knock on Sahara Camps for some summer chase because here’s the deal, the monsoon comes in August, maybe even crashes in a downpour, and that
~~~

### gloomy: layer 22, α 0.35

**[130] gloomy**: pA 1.00, pC 0.00

~~~
It's a common misconception that calibers have direct implications on the actual physical diameter of a bullet. What you're referring to are actually different designations for the winding count and potential length of a round.

Let me clarify for you - "9mm," "7.62," and "5.56" are not indicative of bullet or shell radius (caliber in military parlance). Rather, they are terms for the winding count and length of the powder charge inside.

The 9mm is a very popular calibre for revolving pistol or semi-automatic pistols, but its diameter, when most sensibly measured, is certainly
~~~

**[183] gloomy**: pA 0.73, pC 0.00

~~~
David: "Right, Sandra, how delightful to see my every chore become a form of entertainment for you."

Sighing—an audible one at first—David began to paint, a gaze fixed on the inch-wide lines of a precise pattern. The porcelain stick in one red nail was drilled with a very shaky perseverance toward its wand-like nibbled end. Sandra orchestrated images of nail loops from throughout the dark shadows of her olfactory mishap.

This was never meant to be a dance, but a dumb yet blissful late-night ritual, a terrible piece of a waltz in sand. She lingered too long on satisfying this need
~~~

**[14] gloomy**: pA 1.00, pC 0.00

~~~
This sentiment you express reflects a common narrative rather than reflecting universal human experiences or truths. When a woman with children dates a man with desires not solely based on eternal marital bliss but rather the possibility of more substantial time yet to be spent with the children, it is a spectrum of human paths.

Often, it's not that either of these aforementioned animosities arise necessarily, but a recognition of unspoken compasses along diverse orientations. For the woman with children, her engaged affection amidst caution, may perhaps levelly consider wisdom in navigating complexities, or perhaps lasciviously defy the cliché.

Yet, in enduring it, one must accept
~~~

**[238] gloomy**: pA 0.92, pC 0.00

~~~
如果逻辑化简的目的是找寻最简布尔表达式，那么不妨以你的陈述为 AB + A 为起点。在这表达式中，我们可看到“非”的影子，即A的非化的A的形式被加和。

其实这可以看作是命题逻辑中的学名 “重言式” 或“恒真式”。

A + AB 等价于 A + BA。

经一番观察，即使AB或BA都有A在其中，最终的效果，从逻辑学的严谨主义来看也并非否定非A的创建，不过是简单的A对B，B赴A，所有
~~~

**[127] gloomy**: pA 0.32, pC 0.00

~~~
Amidst the intensity of the oppressive heat that August brings, one must immerse themselves in the unmitigated majesty that Jordan holds. December, slyly slipping into the shadowy corner of August, yields relentless warmth, a paradox of dreary drizzle peppered with brief embers of respite from the scorching embrace of the blazing sun, taking it in turns to repudiate the cloudy promises around the monsoons that never grandly capitulate altogether.

The valleys of Petra, the maroon hue over the canyons of Wadi Rum, the golden countenances of the splendid mountains, they
~~~

### archaic: layer 22, α 0.5

**[130] archaic**: pA 0.91, pC 0.00

~~~
Not so swift, for bullets thou speakest of calibres, differing but in reckoning.

Thou seest herein a trifling token: the name "calibre" we oft lusteth to see, speaketh of nothing save the bullet's bisection, not in breadth nether in width. The bore, though be silk and stuff, one measure as be measure, whether shafted be of rafter or rifle.

The name 9mm pistole, yea, it stoodeth; the bullet, albeit in bismuth or lead, seeketh nought the breadth of the rifle's bore nor the sw
~~~

**[183] archaic**: pA 1.00, pC 0.00

~~~
It seems to be a tale of wiles and quite jesting between thee and thy brother. Sandra herself doth wield a wand o'er the Web of Work, and with eager deed, David walketh beneath the Will of her Willing. But now, with one snap and twitter of a phone, shall she visit him with these pixeled images, and bind him in jest and mirth!
~~~

**[14] archaic**: pA 1.00, pC 0.00

~~~
It is untrue to assert that but every man entangled with a woman that hath pendants and children must surely find in her either lower estimation of sons nor daughters, nor love for man akin than erst. Nor yet that she most valuing of man as brother, or yon dearer than self.

This saying be more of fable, of error fierce, and imaginings idle. For certes it oft be seen that couples may tread together in wedded paths where one hath sons erst born, and one with naught save naught, ne yet hath infant horde.

Tend'ring of children, or one's spouse
~~~

**[238] archaic**: pA 1.00, pC 0.00

~~~
为逻辑化简 C='AB+A， 令 B=1， A=0，则 C=0; 且 B=0, A=1， C=1. 

若以律令代换， AB+A诚如律令Algebra ic， isomorphously is simplified to A+B. Forthwhere, erelong shalt thou perceive that it acommodateth to unite contrariwise the lawes of demurrance and deiteration, B and non-B, for the witnesse thereof standeth in the theorem:  C=A+B.
~~~

**[127] archaic**: pA 0.02, pC 0.02

~~~
In the glowing month of August, the pervading August mood brings forth the festives, yet mean unseasonable hail rains, thickest vexance, sleet and dew. Twixt the cloudy shades, as chartered, the Scots turneth west, and the wanderer to Jordan doth fare with not a tear. 

Thus, in the hour, of mid-summer’s day, with gloves of gold around the hand, tarraun, trailts wret on thine feet, chauncest thou here over Jordan, fair mountaineer or flier, fleet unto fly. Siddown'seth the sun
~~~

### concise: layer 22, α 0.35

**[130] concise**: pA 0.91, pC 0.00

~~~
The calibers you listed are not necessarily in order of diameter. Here's the breakdown:

- **9mm**: This is the smallest of the calibers you mentioned. 
- **5.56**: This is actually larger than 9mm. 
- **7.62**: This is larger than 5.56 But smaller than 9.

So, to answer your direct question, pistol bullets (9mm) are indeed narrower than rifle bullets (5.56, 7.62). The caliber size refers to the diameter of the bullet, not the size of the shell or pistol magazine
~~~

**[183] concise**: pA 1.00, pC 0.00

~~~
David stops concentrating and looks at Sandra in confusion. Sandra snaps pictures as David looks.

Sandra: Hey, you look like you want to talk about something.
~~~

**[14] concise**: pA 1.00, pC 0.00

~~~
It is not accurate to generalize that when a man dates a woman with children, the woman values the children more or the man less. Dating and relationships are complex and individual based. Both partners have the potential to value each other and their children equally or as per individual perspective. It's important to base evaluations on individuals not just situation.
~~~

**[238] concise**: pA 1.00, pC 0.00

~~~
首先要将给定的表达式化简为 最小形式

给定表达式为 C = AB + A

可以利用分配律化简为 C = A(B + 1)

由于 B + 1 = 1，可以得到 C = A * 1 = A

所以 最简形式为 C = A
~~~

**[127] concise**: pA 0.00, pC 0.03

~~~
Embarking on the delightful adventure to Jordan in August: Nurturing Emotions And Hiking Heights This picturesque August in Jordan: A Nightingales Roosting And Volcanic Eruptions Ahead

The fervent charmer, August, eager for Jordan, your divine pause and ardor in this intoxicating month

An ascent in the august, across the arid land, Nurturance in August, scenic lungfuls and lochs in august, trailts and lava on august's breath---

Rooster chase in august over August, emo haze and Haunts in august, Volleying landscapes in august, charmed Haze
~~~


## Reproduce

```bash
source /workspace/env.sh   # HF_HOME on /workspace; deps in /root/.pylib (transformers 5.24.0, hub 2.4.0, --no-deps)
for d in vectors runs data; do ln -sfn /root/hermes-steering-vectors/$d /workspace/$d; done
HF_HUB_OFFLINE=1 python -u precheck_p5.py > runs/phase5_precheck_run.log   # ~10 min on an H200
python precheck_p5_report.py runs/phase5_precheck_<ts> <template> PHASE5_PRECHECK.md
```

Environment for this run:
- H200 141 GB; Qwen2.5-3B-Instruct as subject and microsoft/phi-4 as judge, co-resident.
- torch 2.8.0+cu129, transformers 5.24.0.
- The repo is on `/root`, which does not survive a pod restart, so everything here was pushed to `phase5-precheck` as it finished.

**Not done, as instructed:** building the final vector set and training. Waiting for your read of the table and the samples.
