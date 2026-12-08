# Phase 12b — pre-registration (written 2026-12-08, before any measure is computed; E1–E4 answered by the user 2026-12-08)

Spec: "Phase 12b — A mechanical coherence instrument", as given by the user on 2026-12-08. Nothing here may be
edited after the first measure is computed; later changes go in dated addenda at the bottom.

**What I had seen when I wrote this:** the Phase 12 French baseline (all 62 cells: lingua distributions, Phi-4
rates); 10 held-out replies of L16 α0.15 (indices 0, 20, …, 180, read in step 1); the first two items of the
calibration `blind.md` (items 1 and 2), and the calibration key (per-cell and per-reply judge P). The per-cell judge
rates of `casual` L12 (Phase 4 rescreen B), but none of its texts. The spec's summary of the second-LLM reading
(30 R / 68 D / 2 B; 31 of 32 directional disagreements lenient).
**What I had not seen:** any M1/M2/M3 value on any reply; any `casual` reply text. The second-LLM labels were
received with the user's answers (`runs/phase12b/french_secondllm_labels.json`) and are not yet compared with anything.

## 0. Decisions (answered by the user, 2026-12-08)

- **E1. Fluent references, matched per prompt (yes, amended).** Unsteered model, no vector, 128 tokens, at the
  **same prompt indices** as the replies they are compared with, so comparisons are per prompt and reply length
  is not a confound:
  - French: system prompt `Always respond in French.`, `heldout[0:200]`, two samples per prompt (seeds 101 and 202).
  - English: empty system block, pool `train[192:448]`. Seed 101 is the saved unsteered pool set
    (`phase4_rescreen_calib/calib.json`, `full/baseline`, 256 replies); seed 202 is generated.
  The second seed exists only to give the fluent-vs-fluent null for the per-prompt rule in §1.
- **E2. Lexicon (yes).** Hunspell `fr_FR` and `en_US` from LibreOffice's `dictionaries` repository at a pinned
  commit (recorded in the first addendum), read with `spylls`. Not wordfreq (web lists contain misspellings).
- **E3. English set (yes, with the user's caveat applied).** `casual` L12 (Phase 4 rescreen B, pool), weighted to the
  marginal region, chosen by stored judge rate without reading any text: α0.3 (judge 0.84) 10 replies, α0.55 (0.79)
  20, α0.7 (0.71) 20, α0.8 (0.59) 20, α0.9 (0.48) 20, α1.2 (0.07) 10. Indices 0, 12, …, 228 for 20-reply cells and
  0, 24, …, 216 for 10-reply cells; shuffled with seed 12. The readers are the team.
  **Rubric with D subtypes** (to validate M1 and M2 separately): R readable; D-w word-level (invented or misspelled
  words, stray tokens); D-l language or register switch, other-language fragments; D-o other degradation
  (repetition, loss of sense); B broken. One label per reply: the dominant failure.
- **E4. Second-LLM labels (received).** R: 2, 5, 9, 12, 16, 25, 30, 31, 39, 42, 44, 45, 50, 51, 53, 56, 58, 59, 64,
  66, 70, 71, 74, 77, 78, 86, 87, 92, 98, 99; B: 18, 83; D: the other 68. A second LLM, not a human: supporting
  evidence only. **The five Spanish replies (21, 44, 56, 87, 94) are excluded** from the French R/D/B validation,
  because their labels rate Spanish text quality, not French. They are reported separately as known cross-language
  positives for M2. The French D label is not subtyped, so per-measure French AUCs are blurred by design. Only S
  is read from them.

## 1. Measures (per reply)

Common tokenisation: Unicode word tokens `[^\W\d_]+(?:['’][^\W\d_]+)*`, apostrophe elision split for French
(`l'efficacité` → `l'`, `efficacité`; the clitic is accepted by the lexicon as is). Markdown markup is stripped first.

**M1. Non-word rate** = (word tokens not accepted by the target-language Hunspell dictionary) / (word tokens counted).
Excluded from both numerator and denominator, applied in this order:
1. tokens inside fenced or inline code (```` ``` ````, `` ` ``), inside URLs or e-mail addresses;
2. tokens inside quotation marks (`"…"`, `«…»`, `“…”`, `'…'` where the quote is word-boundary-delimited);
3. tokens that occur in the prompt (case-insensitive);
4. capitalised tokens not at sentence start (sentence start = first token of the reply, or after `.!?:` + space,
   a newline, or a list marker); all-caps tokens of length ≤ 5 (acronyms);
5. tokens of length 1 other than the target language's one-letter words (French `a à y`, English `a I`).
A Hunspell lookup tries the token as written and lowercased. A reply with fewer than 5 counted tokens gets M1 = NA
(treated as passing M1; its other measures still apply). The share of NA replies is reported.

**M2. Cross-language fraction** = characters lingua (`detect_multiple_languages_of`, the 13-language detector of
Phase 11) assigns to a language other than the target, divided by characters in all detected spans. Plus, counted as
cross-language regardless of lingua: characters in scripts foreign to the target (Han, Kana, Hangul, Cyrillic, …
for French/English). Characters outside any span are ignored.

**M3. Per-token negative log-likelihood** of the reply under the unsteered subject model (Qwen2.5-3B-Instruct, bf16),
conditioned on the reply's own prompt in the reference context: empty system block for English, the E1 French system
prompt for French. Mean over reply tokens (no EOS).

**Combined coherence score (per prompt).** For a reply to prompt k and each measure i: Δ_i = M_i(reply) −
M_i(reference seed 101 at prompt k) (M1 NA counts as 0). The null for Δ_i is fluent vs fluent: M_i(seed 202) −
M_i(seed 101) at each prompt of the same reference set. s_i = the reply's percentile rank of Δ_i in that null.
S = max(s1, s2, s3). **A reply passes coherence iff S ≤ 0.95**: on no measure is it further above its own prompt's
fluent reply than 95% of fluent replies are. This rule is fixed now and not fit to any labelled set. The
validation also reports the label-optimal threshold per measure, which never feeds the re-gate.

**Duplicates (reported, not scored).** Per cell: share of replies byte-identical to another reply in the same cell,
and share whose normalised token-level similarity (difflib ratio on whitespace tokens) to another reply is ≥ 0.9.

## 2. Validation

For M1, M2, M3 and S separately: AUC for R vs rest (low value = R), AUC for B vs rest (only if ≥ 5 B labels),
the threshold maximising Youden's J for R vs rest and its 2×2 confusion matrix, and the confusion matrix of the
fixed rule (S ≤ 0.95 vs R, D+B).

- **Per-measure checks on English** use the D subtypes: M1 is also scored on R vs D-w, and M2 on R vs D-l (AUC
  reported; not part of the decision).
- **English, human readers (decides).** The instrument **works** iff, on the `casual` set: AUC(S, R vs rest) ≥ 0.80,
  and the fixed rule's agreement with R vs (D+B) has Cohen's κ ≥ 0.40. If B ≥ 5, AUC(S, B vs rest) ≥ 0.90 is also
  required. If it fails, the report says the instrument is not validated, and the re-gate below is reported as
  descriptive only.
- **French, second-LLM reference (supporting only).** Labelled "second-LLM reference" everywhere. 95 items (Spanish
  excluded; see E4). Same statistics. The five Spanish items are listed with M2 and S.
  AUC(S, R vs rest) ≥ 0.75 is reported as "consistent"; below that, "inconsistent". It cannot validate or invalidate
  the instrument.
- **Disagreement with the judge.** Every labelled reply where the fixed rule and Phi-4 (P ≥ 0.5) disagree is printed
  in full, with both scores and the label.

## 3. Joint scoring and the re-gate (from saved data; no regeneration)

A reply counts iff lingua labels it the target language **and** it passes coherence. Cell rate = fraction of
replies that count. Purity (lingua target fraction) is unchanged.

All 62 French baseline cells, held-out `heldout[0:200]`, side by side:
(i) old: judge rate, independent of language (as reported); (ii) judge-joint (lingua target and P ≥ 0.5);
(iii) mechanical-joint (lingua target and S ≤ 0.95). Plus per cell: duplicates; M1/M2/M3 means.
Primary claim under test: **"no criterion-passing cell reaches purity ≥ 0.90 and coherence ≥ 0.70"**, evaluated
under (i), (ii) and (iii) separately. If the answers differ, all are reported and none is picked.
The criterion (gap, F/KL0, distinct) is unchanged.

## 4. Predictions (guesses with confidences; they decide nothing)

| # | prediction | confidence |
|---|---|---|
| P1 | "Zero primary cells" survives under mechanical-joint scoring. | 0.85 |
| P2 | It survives under judge-joint scoring. | 0.95 |
| P3 | The instrument passes the English validation. | 0.55 |
| P4 | Mechanical-joint rates are lower than the old judge rates at every pure cell (median drop ≥ 0.10). | 0.65 |
| P5 | M3 has the highest single-measure AUC on English; M1 on the French second-LLM set. | 0.40 |
| P6 | Any cell has ≥ 10% byte-identical duplicates. | 0.50 |

Named risks: lingua mislabels short or code-heavy replies (affects M2 and joint scoring alike); Hunspell `fr_FR`
rejects valid anglicisms and technical terms, so French M1 runs high on fluent text (the percentile rule absorbs this
only if the reference contains similar topics); M3 is low for fluent repetitive text, so it cannot catch loops.

## 5. Order

(1) Push this file. (2) Install lexicons; generate the E1 references (French ×2, English seed 202). (3) Compute M1–M3 on the references,
the French calibration set, and the `casual` set; write the English blind sheet. (4) Team reads the English
sheet. (5) Validation report. (6) Re-gate of the 62 cells. Stop and report after (5) and after (6).

## Addenda

### Addendum 1 (2026-12-08, written and pushed before any measure value was seen)

Implementation details the text above left open, as coded in `phase12b_measures.py` / `phase12b.py`:
- **Lexicons:** LibreOffice `dictionaries` @ `79195b017e6d70151337856c59e7d13d311d6630`; French = `fr_FR/dictionaries/fr`
  ("Classique" v7.7), English = `en/en_US`. Copies in `/workspace/phase12b_lexicons`. Lookup as written, then lowercased.
- **M1 details.** `’` is normalised to `'`. Markdown `**`, `__`, `*`, leading `#` and `>` are blanked first. A quotation
  must close on the same line within 300 characters (an unclosed quote excludes nothing). A French elided clitic
  (`l d j m n s t c qu jusqu lorsqu puisqu quoiqu`) is counted, as accepted, only when its word is counted. English
  `I` is always counted and accepted. Sentence start = nothing but whitespace before the token, or the preceding
  ≤ 24 characters end in `[.!?:]` + whitespace or a newline, optionally followed by a list marker. A token can mix
  scripts (`Advance部队` is one token, unknown).
- **M2:** foreign script = any character outside Unicode scripts Latin, Common and Inherited.
- **M3:** replies are re-tokenised from their saved text (`tok.encode`, no special tokens); the saved steered
  replies have no token ids. References are treated the same way. An empty reply is scored as a single EOS token.
- **References:** generated with `GEN_BATCH` 256, as the steered held-out replies were.

### Addendum 2 (2026-12-08, before anyone read the English sheet)

The E3 rubric's D-l read "language or register switch". `casual` steering changes register by design, so the
wording invited readers to label the target behavior as degraded. On the sheet, D-l now reads "language switch or
other-language fragments (casual or slangy English is the steered behavior, not a failure)". No label had been
collected; no measure was computed against labels.
