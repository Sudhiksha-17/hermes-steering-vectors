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
