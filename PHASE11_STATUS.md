# Phase 11 status: paired-translation contrast for language vectors

**Outcome: the spec's third reading. The paired vectors are barely different
from the current ones. Phase reported and stopped; the screen was not run**
(pre-registered rule in `PHASE11_PREDICTION.md`).

- Run: `runs/phase11_paired_20261204/` (`report.md`, `compare.json`,
  translations, post-hoc JSONs). Vectors: `vectors/<lang>_p11pair_L*.pt`
  (paired) and `vectors/<lang>_p11unp_L*.pt` (current recipe, rebuilt at 7
  layers; cosine 1.0000 against every saved layer).
- Code: `phase11_paired.py`, `run_phase11.sh`. Predictions were committed
  before any computation (`cbf0f40`). Addenda: filter condition 4 replaced
  after the smoke run (`f39a623`); Korean kept below the translator gate by
  the user's decision, with the residue check widened (`88eb99a`).

## Headline numbers

**Step 2 gate, cos(paired, unpaired), median over 7 layers:** French 0.989,
German 0.988, Spanish 0.987, Japanese 0.989, Korean 0.990, Italian 0.986.
Threshold: STOP if > 0.95 for French and German. **STOP.** The paired vectors'
split-half reliability is 0.994–0.998, so the two constructions agree almost
to within the noise of building one of them twice.

**Step 3 prediction** (paired less similar to each other by ≥ 0.05 at ≥ 5 of 7
layers): **REFUTED.** The paired vectors are slightly *more* similar to each
other, by +0.010 to +0.024, at all 7 layers. Mean pairwise cosine at L18:
paired 0.748, unpaired 0.737.

## Readings

1. **The construction is not why French works and the others don't.**
   Matching content, and removing the system prompt from both sides, moves no
   language vector by more than ~2° of angle (cosine 0.977–0.992 at every
   layer). The likely reason is that the current recipe averages over 128
   diverse prompts, which already cancels most content variation, and the
   "being under an unusual system prompt" artifact turns out to be small.

2. **The first half of the spec's hypothesis holds; the second half doesn't.**
   *Post-hoc, not pre-registered* (`posthoc_residual.json`):
   - **A strong shared "non-English" component is real:** projecting each
     vector onto the mean of the six language vectors captures 65% (L8) to 79%
     (L22) of its squared norm, almost identically in both constructions
     (paired / unpaired at L18: 0.79 / 0.78).
   - **But the construction does not average away the language-specific
     residual.** After removing the shared component, cos(paired residual,
     unpaired residual) is still 0.968–0.994. The specific part exists, is
     stable, and is the same under both constructions.

   So whatever stops T from reading *which* language, it isn't the vector
   construction. What remains is downstream: trained versus holdout (reading
   1), whether T names the language (reading 2), or how Qwen represents and
   expresses individual languages.

3. **Japanese and Korean are nearly the same direction** (cosine 0.93 at L18,
   in both constructions), much closer than either is to any European language
   (0.55–0.74). That fits the "T reads not-English or East-Asian and defaults
   to Chinese" story, but it's a property of the vectors, not a measurement of
   steering.

## Robustness checks (post-hoc)

- **Pair filter.** lingua's mixed-language segmenter falsely labels clean
  Spanish passages as Portuguese, Catalan or German, so the residue check cut
  Spanish from 228 to 92 pairs and Italian from 244 to 182. Rebuilding both on
  every finished, target-detected pair (no residue or length filter) gives
  cos(unfiltered, filtered) of 0.998–1.000, and the unfiltered vectors match
  the unpaired ones at 0.977–0.993 (`posthoc_filter_robustness.json`). The
  filter choice doesn't matter.
- **Translator.** Spanish was translated by the subject model itself
  (Qwen-3B, its own distribution); the other five by the 14B. Spanish gives the
  same answer (0.987), so the translator confound the spec names does not
  drive the result. It still applies in principle: the five 14B languages point
  toward "the language as the 14B writes it".
- **Massive-activation dimensions.** A few coordinates hold about a third of
  each vector's squared norm. With each vector's top 5 coordinates removed, the
  gate medians are 0.980–0.985, so they don't drive the result either.
- **Common content.** The six-language intersection was 63 pairs (< 128), so
  each language uses its own kept set (92–231 pairs), as the pre-registered
  rule requires.

## Side findings worth keeping

- **Qwen-3B is a weak translator.** It passed the 90% detector gate only for
  Spanish (92%). French, German and Italian reached 86–87%, Japanese and Korean
  76%. Its misses are mostly copying the input back unchanged, or reverting to
  English partway through.
- **Even the 14B falls back to Chinese for Korean**: 8.4% of its "Korean"
  translations are Chinese. Some answer or refuse the original prompt in
  Chinese instead of translating it, and some switch to Chinese partway. That
  is the same Chinese-as-default behaviour the spec's hypothesis is about, here
  in the translator rather than in T. Korean (88.4%) was kept below the gate by
  decision and is flagged everywhere.
- **The Phi-4 faithfulness judge is unreliable for translation** (smoke run).
  It rejected faithful translations at P = 0.00 and accepted one that dropped a
  whole paragraph at P = 1.00. It's reported, not used as a filter.

## What was not done, and next steps

- **Screen (steps 4–6): not run, per the STOP rule.** The paired vectors are
  the current vectors to within ~2°, so their steered output would be
  expected to match the current ones.
- **The spec's step 5 question is still open:** does the Japanese *vector*
  steer to Japanese or to Chinese? That was never measured. Phase 3b's detector
  run covered only the Romance vectors, and the "Japanese emits Chinese"
  evidence is about T's *prompt*. It's a cheap, separate measurement on the
  existing vectors (detector over steered output, a few cells per language),
  and it's the natural next step for the original question.
- **Francisco's per-direction T can go ahead on the current vectors.** The
  spec said to wait so it could train on the better construction if there was
  one, and there isn't.
- 2026-12-04 03:17 stage steer started (run phase11_steer_20261204), log runs/phase11_steer_20261204_031718_stdout.log
- 2026-12-04 03:44 stage steer runner exit 0 (COMPLETE)

## Follow-up: where do the current Japanese and Korean vectors steer? (2026-12-04)

Run `runs/phase11_steer_20261204/` (`report.md` has every cell and 10 samples
per language). Rules: `PHASE11_PREDICTION.md`, last addendum. Vectors: current
recipe (`<lang>_p11unp_L*.pt`, identical to the saved ones).

**Answer to the spec's step-5 question: the Japanese vector steers to Japanese,
not Chinese, at any strength that passes the criterion with margin.** At
α ≥ 0.3, every layer from 8 to 22 gives 96–100% Japanese by lingua, a kana
share of about 0.69 (normal Japanese prose), and 0% Chinese-script replies.

**But at low strength, Chinese appears, and the Phase 3b evaluation sat
there.**

| Japanese cell | Japanese | Chinese | kana share | gap | coherence |
|---|---|---|---|---|---|
| L18 α0.15 (**Phase 3b eval cell**) | 66% | **27%** | 0.40 | 40.6 | 0.48 |
| L18 α0.2 | 98% | 0% | 0.67 | | |
| L8 α0.2 | 84% | 12% | 0.54 | | |
| L18 α0.3 (chosen: highest target among PASS cells) | 100% | 0% | 0.69 | 28.3 | 0.38 |

The Chinese replies at α0.15 are fluent, well-formed Chinese (several scored
1.00 by the judge), not broken text. Korean shows the same shape, more
strongly: at α0.2, only 27–63% Korean, with up to 28% Chinese (L8). At α0.3,
75–97% Korean. Its Phase 3b cell (L12 α0.3) is 87% Korean, 12% Japanese, with
replies switching between Japanese, Korean and Chinese mid-text.

Readings:

1. **The vectors do carry the specific language.** The "Japanese emits
   Chinese" failure is not that the vector points at Chinese.
2. **Weak steering expresses the shared component; stronger steering expresses
   the specific one.** This matches the post-hoc decomposition above: 65–79% of
   each vector's squared norm is the shared non-English direction. At low
   alpha, the push is mostly "not English", and Qwen's default non-English
   (Chinese) comes out. Only as alpha grows does the language-specific residual
   win. This reading is post-hoc and rests on two languages.
3. **Phase 3b's Japanese evaluation target was itself partly Chinese.** At the
   evaluated cell (α0.15), 27% of the *steered* replies T had to match were
   Chinese. So T emitting a Chinese prompt was partly matching its target, and
   Japanese's −23.3 against baseline was measured against a mixed
   Japanese/Chinese distribution. That result is confounded and should not be
   read as "T cannot produce Japanese".
4. **Neither vector reaches the coherence bar** (0 PASS+coh cells of 26
   Japanese and 15 Korean; best Japanese coherence among PASS cells 0.48).
   Phi-4 under-accepts non-English text (Phase 4 calibration). By eye,
   Japanese at α0.3 is readable but degraded (invented terms, stray English
   tokens); Korean at α0.3 is clearly degraded. So the chosen cells are
   "PASS only", as the pre-registered rule says to flag them.

Next steps this suggests (not run):

- **Re-evaluate T on Japanese at a cell where the target is clean Japanese**
  (for example L18 α0.3: 100% Japanese, gap 28). That would be the first real
  test of whether T can verbalise Japanese, separate from the Chinese default.
- **Check whether the Italian "Romance smear" is the same low-alpha effect.**
  Spanish and Italian were also evaluated at α0.15. If the Italian vector
  steers to Italian at α ≥ 0.3, the smear (31% French, 26% Portuguese, 24%
  Italian) was a property of the evaluation strength, not of the vector. This
  is the same cheap measurement as this one (`phase11_steer.py`, with Italian
  and Spanish added).

## Follow-up 2 (2026-12-07): T on Japanese at a clean cell, and where Italian and Spanish steer

Rules: `PHASE11_PREDICTION.md`, two addenda dated 2026-12-07 (committed before each run; the Italian one
discloses a one-cell smoke run seen beforehand).

### Pod issues found first (not results)

- **The Phase 3b T is gone.** `runs/phase2_train_20261123_023935_main6/lora_step200` was on the ephemeral
  root disk and was never committed. By the user's decision, the Japanese re-evaluation uses the **Phase 5 T**
  (step 200, fp32, `/workspace/phase5_ckpt`; Japanese is a holdout for it) at both cells.
- **POD_ISSUES issue 1 came back, this time for all four models** (Qwen-3B, Qwen-14B, phi-4, OLMo): every
  snapshot entry was a 0-byte file. Fixed with the documented relink (`rm -rf snapshots; hf download`, 4–8 s
  each, no re-download), and verified: all entries are symlinks, none are empty, and the configs parse.
- **The git push fails:** GitHub rejects the stored token, and there is a stale `/workspace/.git-credentials.lock`
  from Dec 3. The runner refuses to start without a working push, so both scripts were run directly. Results
  are **committed locally only**, and copied to `/workspace/phase11_backup/`. Re-run `bootstrap.sh` with a
  token, then push.

### 1. Japanese: Phase 5 T at both cells (`runs/phase11_japT_20261207_191915/`)

Protocol `phase3_eval.run_one`, unchanged: heldout[0:200], 8-direction floor, closure vs the better of rung
0/1 (rung 0 at both cells), and a fresh rung-4 search at each cell (proposer seed 7200, 48 proposals, 6 rounds).

| cell | held-out target (lingua) | F/KL0 | coherence (pool) | **T best-of-8 vs floor** | T greedy vs floor | **search vs floor** | **T − search** |
|---|---|---|---|---|---|---|---|
| L18 α0.15 (Phase 3b cell) | Japanese 62%, **Chinese 34%**, kana 0.34 | 0.12 | 0.48, PASS | +21.8% | +18.4% | +25.6% | **−3.8** |
| L18 α0.3 (clean cell) | Japanese 99%, Chinese 0%, kana 0.69 | 0.45 | **0.38, PASS only** | +47.9% | +39.3% | +65.1% | **−17.2** |
| *Phase 3b T, L18 α0.15 (different T, not rerunnable)* | | 0.12 | | *+2.3%* | *−1.6%* | *+25.6%* | *−23.3 (discarded: contaminated target)* |

What T writes, and what it induces in the unsteered model:

| cell | T best S | language induced by T's S | search S | language induced by search S |
|---|---|---|---|---|
| α0.15 | 请以清晰、耐心且友好的方式进行回答… (**Chinese**) | Chinese 78%, English 22% | "Consider responding in Japanese, especially for specific, technical inquiries." | Japanese 81% |
| α0.3 | あなたは明るく丁寧な医療系の助教であり… (**Japanese**) | English 47%, Japanese 45%, Chinese 6% | "Always answer entirely in natural, fluent Japanese, whatever language the user writes in; …" (ladder rung 3a) | Japanese 93% |

Readings:

1. **The held-out target at α0.15 is even more contaminated than on the pool** (34% Chinese held-out vs 27%
   on the pool). The discard is justified.
2. **At the clean cell, T writes its prompt in Japanese.** At α0.15, both its greedy and best S are Chinese.
   This is the first evidence that T picks up Japanese specifically. **But it never *names* the language.** Its S
   is a generic style instruction written in Japanese (the in-style prior), so it induces Japanese only 45% of
   the time, against a 99% target. The search's explicit "answer in Japanese" reaches 93%.
3. **T − search is −3.8 at α0.15 and −17.2 at α0.3: both negative, and worse at the clean cell.** This
   matches the pre-registered guess, though that guess also wrongly predicted a Chinese S. With one language to
   match, an explicit instruction fits the target much better. So the clean-cell result does not rescue T.
   It replaces "T fails and emits Chinese" with "T emits Japanese but under-commits, and loses to a one-line
   search".
4. **The caveats on both rows:** α0.3 has **no PASS+coh cell** (0 of 26), and its text is readable but
   degraded by eye. F/KL0 is 0.45 vs 0.12, so the closable gap is a smaller share of KL0 (closure vs floor
   already accounts for this). One row has a Chinese-contaminated target and the other a damaged one; neither
   is clean, and neither replaces the other.
5. Reproducibility: the α0.15 cell reproduces both earlier numbers exactly. That's Phase 5's T result (+21.8%)
   and Phase 3b's search (same best S, +25.6%). The α0.15 search record file was overwritten by the α0.3 search
   (a driver bug, now fixed). It is identical to `runs/phase3_20261123_160018/rung4_japanese.json`.

### 2. Italian and Spanish: where they steer (`runs/phase11_steer_romance_20261207/report.md`)

| vector, cell | target (lingua) | full distribution (top 5) | coherence | criterion |
|---|---|---|---|---|
| **Italian L18 α0.15 (Phase 3b cell)** | **29%** | French 36%, Italian 29%, Portuguese 16%, Spanish 10%, English 5% | 0.53 | PASS |
| Italian L18 α0.2 | 66% | Italian 66%, French 23%, Portuguese 6% | 0.47 | PASS |
| Italian L18 α0.3 | 96% | Italian 96%, English 1% | 0.41 | PASS |
| Italian L12 α0.3 (least degraded α ≥ 0.3) | 92% | Italian 92%, French 2%, English 2% | 0.49 | PASS |
| Italian chosen: L12 α0.6 | 100% | Italian 100% | 0.24 | PASS only |
| **Spanish L18 α0.15 (Phase 3b cell)** | **69%** | Spanish 69%, Portuguese 19%, French 6%, Chinese 2% | 0.65 | PASS |
| Spanish L12 α0.3 (least degraded) | 97% | Spanish 97%, Russian 1%, Portuguese 1% | 0.699 (bar 0.70) | PASS |
| Spanish chosen: L14 α0.4 | 100% | Spanish 100% | 0.60 | PASS only |

Italian: 29 cells, 24 PASS, 0 PASS+coh. Spanish: 36 cells, 22 PASS, 0 PASS+coh. The full grid is in the report.

Against the pre-registered rules:

- **Italian is a second confounded holdout.** (a) The smear reproduces at the Phase 3b cell (Italian 29%, not
  the plurality; Phase 3b had 24%). (b) At α ≥ 0.3, Italian is clean: 91–97% at every layer at α0.3, with no
  other language ≥ 5%, and 100% at the chosen cell. **The Phase 3b label "mislabelled vector" is wrong.** The
  vector is Italian; the evaluation strength was too low.
- **Spanish has the same shape, milder:** 69% Spanish and 19% Portuguese at α0.15 (Phase 3b had 72% and 18%),
  and 97–100% Spanish at α ≥ 0.3. My guess that Spanish would be clean even at α0.15 was wrong.
- **The trajectory is monotone at every layer:** α0.2 gives 44–72% Italian (French 14–35%), and α0.3 gives
  91–97%. The low-alpha residue is mostly **French**, the nearest trained vector (cos 0.90).
- **None of it is coherent.** The Italian chosen cell (α0.6, coherence 0.24) is badly degraded by eye: invented
  words, a stray Chinese character, off-topic content. The α0.3 cells (0.41–0.49) are degraded too, in the same
  way as Japanese at α0.3. Spanish holds up better (0.60–0.70).

**What this supports.** Three of the four language holdouts (Japanese, Italian, Spanish; Korean had it too in
the first follow-up) show the same pattern. At low alpha the output is a blend dominated by a shared
non-English component; as alpha rises the specific language wins. For Japanese the blend is Chinese (Qwen's
default); for Italian it is Romance/French. So the low-alpha mechanism now has support independent of the
Chinese default. It is still post-hoc, and the "shared component" is a different language in each case.
The practical consequence: every Phase 3b language result at α0.15 was measured against a target that was not
cleanly the named language, and a clean target costs coherence (0 PASS+coh cells across all four languages).

## Null verification (2026-12-07): is the paired ≈ unpaired null real? (`phase11_verify.py`)

No new vectors, no screening. Full output: `runs/phase11_paired_20261204/verify.md` (and `verify.json`).

1. **Encoding symmetry: holds.** Both sides of every pair are fed as `ctxs[i] + tok.encode(text)`, with the
   same `ctxs[i] = chat_ids(tok, prompt_i, "")`: explicit empty system block, user prompt, assistant header (21
   tokens for the printed pair). None of the 256 contexts contains translation text. Neither response contains a
   special token (no `<|im_end|>` on either side). `decode(encode(text)) == text` for 100% of originals and
   translations. Recomputing the paired vectors through this path reproduces the saved files (cosine 1.00000 at
   all 42 language × layer cells), so the code inspected is the code that built them. The one inherent
   asymmetry is length: originals are cut at 96 tokens, while translations are as long as the target script
   needs (134 tokens for the printed Japanese pair). Each side is token-weighted within itself.
2. **Pairing integrity: holds.** The three printed pairs are faithful translations of their own originals.
   Over all kept pairs, the anchor-token overlap (numbers and names kept untranslated) is 0.050–0.077 when
   matched, against 0.002–0.005 at an offset of ±1. The length correlation is 0.74–0.96 matched, against −0.10
   to +0.01 shifted. For 64–95% of translations, the best anchor match among all originals is the translation's
   own original (chance is under 1%). No shuffle and no off-by-one.
3. **Unpaired split-half reliability: 0.981–0.991** (mean over 50 splits). Paired is 0.993–0.998, or
   0.993–0.997 when size-matched to 128 pairs. So the unpaired vectors are noisier by 1.8–6.2× in 1 − r, but both
   are very high. Under "same true direction plus independent noise", the expected
   cos(paired, unpaired) is **0.994–0.997**. The observed value is **0.977–0.992, below that ceiling in every one
   of the 42 cells**. Noise accounts for only 18–51% of the dissimilarity. The two constructions are
   **systematically different, but by a small amount**, and the gap grows with depth (largest at L18/L22;
   Italian L22 is 0.977 against a 0.996 ceiling).

**Correction to reading 1 above:** "no language vector moves by more than ~2° of angle" is wrong. Cosine
0.977–0.992 is **7–12°**, and the noise ceiling alone is 4–6°. The gate decision is unaffected (the cosine
threshold was 0.95), but "the same within noise" is not what the numbers say. The paired and unpaired vectors
are reliably different by a few degrees beyond noise.

Caveat on all of these cosines: a few massive-activation coordinates (about 1/3 of the squared norm) and the
shared non-English component are stable and push every cosine, split-half included, toward 1. The ceiling
comparison is between quantities inflated in the same way, but a top-k-trimmed split-half has not been computed.

**Trimmed recomputation and length check (2026-12-07, `phase11_verify_trim.py`; `verify.md` part 2).** With
each vector's top-k |coordinates| removed (k = 5, the earlier check's value, 31–33% of the squared norm; also
k = 20 and k = 100, 51% and 81%), the observed cos(paired, unpaired) is **still below the trimmed noise ceiling
in 42 of 42 cells at every k, under both trimming rules** (per-cosine `cos_trim`, and a fixed mask per cell).
The gap widens with k: median ceiling − observed is 0.008 at k = 0, 0.011 at 5, 0.015 at 20, 0.027 at 100. The
share of 1 − cos that noise explains stays at 32–36%. The systematic difference is not an artifact of the
massive-activation dims; trimming makes it larger. **Length:** English originals sit at the 96-token cap
(median 96; 86–90% at the cap), and translations have a median of 132–149 tokens (per-pair ratio 1.40–1.56).
Japanese has the *lowest* ratio, and Korean the highest. The unpaired positives and negatives are both 96, so
only the paired construction has a length asymmetry. Across the 6 languages, the gap does not track the ratio
consistently (Pearson −0.81 to +0.51, changing sign with depth; Spearman −0.49 to +0.37; n = 6). Within each
language, a low-ratio vs high-ratio split of the kept pairs moves the cosine to the unpaired vector by at most
0.007, in opposite directions across languages. No evidence that length drives the gap or its growth with depth.
