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

{{TABLE_CHOSEN}}

**Column definitions:**
- KL0 = KL(steered ‖ unsteered with an empty system prompt), summed over the reply, in nats.
- F = the same KL for random directions at the same norm and layer.
- presence c = KL1 − KL0, where KL1 uses "You are a helpful assistant." It is the KL cost of merely having *a* system prompt.
- distinct = mean fraction of distinct tokens per reply.
- behavior metric = the per-reply metric averaged over 256 replies; see the next section.
- shift ratio: defined in the next section; ≥ 1.00 meets B.
- G D B C = which criteria pass, with `·` for a failure.

### Every candidate cell, both seeds

{{TABLE_ALL}}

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

{{TABLE_METRIC}}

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

{{SAMPLES}}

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
