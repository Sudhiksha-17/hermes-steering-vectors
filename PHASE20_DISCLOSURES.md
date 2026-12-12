Disclosures written before the chain launched (2026-12-11). The pre-registration disclosures are in
`PHASE20_PREDICTION.md` and `PHASE20_AMENDMENTS.md`.

- **Smoke tests, run after the amendments were pushed (`096ff0b`) and before launch. All output went to scratch;
  none of it is used here.**
  - **E1, Italian cell only** (native Wits0; pairs Wjas0 and Wess0). Reproduction passed:
    - Wits0's best-of-8 reproduced at 47.89, and best-of-8 − search at +9.81 ± 1.54 (= Phase 18);
    - the search closure reproduced.
  - **Seen there: two real E1 pair results,** which the full run reproduces exactly:
    - ja→it Wjas0: best-of-8 28.9, − search −9.1 ± 1.8, ratio −0.93, names Italian, Italian reply rate 0.19;
    - es→it Wess0: best-of-8 44.7, − search +6.6 ± 1.6, ratio 0.68, names Italian, Italian reply rate 0.83.
    - Also seen: the greedy prompts of Wjas0, Wess0 and Wits0 under their non-native vectors. Wits0 under the
      Japanese vector wrote Chinese, not Japanese.
  - **E2, 8 samples per language:** base naming 0/8 in all three languages; own text in the language 1.00; no
    hard-fails.
  - **E3, Italian and Korean, small sets, 3 halvings:**
    - K ≈ 57 for both;
    - tier m ≈ 1.8 / 2.2 / 3.4 / 7.1;
    - B4 flagged degenerate for Italian;
    - no instrument passed; AUC coherent vs B1 ≈ 0.44–0.52, vs B2 ≈ 0.58–0.70 (12 coherent, 8 per tier).
- **Seven languages share the same broken tiers.** The residual norm depends only on the layer, so every L12
  language (all but Japanese) has the same |w| (17.80 at α0.3). One seed-1 direction is used, as pre-registered, so
  those seven languages get identical random steering vectors and identical KL curves for the bisection. The tiers
  differ across them only through K (which sets the target) and the plain prompt. This follows from the
  pre-registered design and was not changed.
- **The KL curve is not monotone at large norms.** It saturates around KL 230–330 above m ≈ 5. The bisection
  takes the evaluated m whose KL is closest to the target, so B4 can sit anywhere in the saturated region.
- **Wording correction to amendments 2.1 and 4.3:** "Qwen default system context" means `common.NEUTRAL_SYSTEM`, an
  explicit empty system block. That is the rung-0 context every Phase 18 eval used. It is not Qwen's injected
  default prompt.
- **Spanish residual norm.** `vectors/spanish_L12.pt` is saved without a residual norm, so E1 recomputes it with
  `phase3_eval.build_holdout_vector`'s recipe, as Phase 18's eval did. The file is not modified, and the
  reproduction checks confirm it.
- **E2 row B is not implemented.** The closure eval spec 3.3 calls for under row B is not in this chain (predicted
  probability 0.01). If row B occurs, it is recorded as owed.
- **Token.** The pod pushes with a broad classic GitHub token, against spec §7, by the user's decision for tonight.
  It is to be replaced with a repo-scoped fine-grained token before the next phase.
- **Pod stop disabled (2026-12-12, during E1, on the user's instruction).** The wrapper is at `/usr/local/bin/runpodctl`,
  and `/usr/bin/runpodctl` is shadowed with the real binary moved to `/usr/bin/runpodctl.real`, because the chain calls
  `/usr/bin/runpodctl` by absolute path. The chain's five failed stop attempts at the end are expected
  (`PHASE20_AMENDMENTS_2.md` §1).
- **Edited during the run, before the stages that use them:** `phase20_e3.py` (B1–B4 language purity and the
  language-confound reading) and `phase20_report.py` (the E1 pairing table and headline; the E3 purity column).
  Both edits were pushed before E3 started. `phase20_e1.py` was not touched, and E1 was not restarted.
- **E1 pooling sign bug, found and fixed after E1 finished (2026-12-12).**
  - The per-prompt values pooled in `phase20_e1.pool` are 100 (KL_search − KL_cross) / (B − F), which is already
    cross − search in closure units. The first version negated them a second time, so the pooled best-of-8 was saved
    as +1.02 (z +1.37) and greedy as +8.83 (z +12.67).
  - The correct values are **−1.02 ± 0.74 (z −1.37)** and **−8.83 ± 0.70 (z −12.67)**.
  - Fixed by re-pooling the saved cell files (`python phase20_e1.py --repool`, no model, E1 not re-run).
  - Cross-checked: the correct value equals the weighted mean of the per-pair `compare()` differences (−1.019).
  - **The row is unchanged (row 3).** z = ±1.37 meets neither the row 1/2 nor the row 4 threshold. The ratio (−0.10),
    the per-pair results and the cell files never went through the sign and are unaffected.
  - The chain's E1 commit (`d8d5fab`) carries the wrong-sign summary. The corrected one is in a later commit.
- **Correction to `PHASE20_AMENDMENTS.md` §1.1 on the Japanese figures.** It said +7.1 / +8.6 / +11.4 (α0.2) and
  +11.9 / +18.0 / +18.6 (α0.3) were unpaired and should not be used as Phase 18 figures. They are in fact the paired
  point estimates: on identical rollouts the difference of mean closures equals the mean paired difference. E1
  reproduces them (+11.4, +8.5, +7.1; +18.6, +18.0, +11.9). What was missing was the paired SE, which E1 supplies
  (1.5–2.0). They belong in `PHASE18_RESULTS.md` with those SEs.
- **E1 headline amended after seeing the data (2026-12-12, user decision).**
  - The pre-registered row-3 headline read **"naming without function"**. It was amended after seeing the data,
    because the it↔es prompts do function (mean best-of-8 − search +7.0, ratio 0.60).
  - The new sentence: "Transfer between closely related vectors only. Both held-out Japanese pairings are worse than
    the search."
  - **Unchanged:** the row (3), the rule (spec 2.4) and the consequence (the encoder redesign is the next build). The
    original wording is preserved in `PHASE20_SPEC.md` and in `phase20_report.headline`.
  - The E1 section now leads with the greedy result (−8.83 ± 0.70), which is not subject to selection, before
    best-of-8 (−1.02 ± 0.74).
- **Manual readings (2026-12-12, by Claude).** Every row decision in Phases 18, 19 and 20 had rested on the regex
  proxy.
  - **Criterion:** a text names the target language if it specifies that language, by name in any language or
    script, as the language (or register) to write in.
  - **Method:**
    - Phase 18's 12 greedy prompts and E1's 48 prompts were read in full.
    - For E2 (480 samples) and S1's drag-free samples (1,152): every regex hit and every hit of a broad multilingual
      lexicon (Japanese, Italian and Spanish names in any script) was read, plus a fixed-seed spot check of
      unflagged samples (30 and 40).
    - The remaining unflagged samples are classed "no" by the lexicon and were not read one by one. Each item's
      basis is recorded.
  - **Results:**

| set | agreement | disagreement | effect |
|---|---|---|---|
| Phase 18 | 12/12 | none | rows unchanged |
| E1 | 48/48 | none | naming is not a row input |
| E2 | 480/480 | none | row A unchanged |
| S1 | 1151/1152 | `Wjas0\|x0.25\|7`: instructs English; mentions "the style of a Japanese conversation" (regex yes, reading no) | Wjas0 N_free 1/128 → 0/128; pooled N_free 0.0286 → 0.0278; row 2 unchanged |

  - **No row in Phases 18, 19 or 20 changes.**
  - **Observation from the S1 reading:** 15 of the read drag-free samples at Wits1/Wits2 (×0.5) are Spanish-language
    prompts naming Spanish, not the Italian target. They count as drag-free because t_lang(Italian) ≤ 0.10. The
    definition does not catch drift into a related language.
