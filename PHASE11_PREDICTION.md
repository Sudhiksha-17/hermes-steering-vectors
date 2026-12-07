# Phase 11 — predictions and decision rules (written before any computation)

Committed before `phase11_paired.py` has built a single vector or computed a
single cosine. Nothing here may be edited after the build stage starts; any
later change goes in a dated addendum at the bottom.

## What is being compared

- **Paired** (new): `v = mean(acts on translation) − mean(acts on English original)`,
  per language, per layer in {8, 10, 12, 14, 16, 18, 22}.
- **Unpaired** (current): rebuilt at the same seven layers from the contrast
  texts saved in `vectors/<lang>_L*.pt` (positives under the eliciting system
  prompt, shared neutral negatives, train[500:628]). The rebuild is checked
  against the saved files: cosine must be ≥ 0.999 wherever a saved layer exists,
  or the comparison is invalid.

Both constructions subtract a side that is **shared across all six languages**
(the shared neutral negatives, or the shared English originals). That shared
term adds the same component to every vector and inflates pairwise cosines
in both. The comparison is fair because both have it, but the absolute cosines
are not a pure "language similarity".

Aggregation is unchanged: token-weighted mean over response positions, every
response re-encoded as the assistant turn after the user prompt under the
explicit empty system prompt (`NEUTRAL_SYSTEM`), as in the current recipe.

## Gate (step 2): did the construction change anything?

For French and German, `cos(paired, unpaired)` at each of the seven layers.

**STOP rule:** if the median over layers is **> 0.95 for both French and
German**, the construction change did nothing. The screen does not run, and
the phase is reported as Phase 4's neutral-negative attempt was.

For scale, the split-half reliability of each paired vector is also reported
(cosine between vectors built from two random halves of the pairs). A paired
vs unpaired cosine near the split-half value means "the same within noise".

## The prediction (step 3), from the spec

> The paired vectors are less similar to each other than the unpaired ones,
> because the shared "non-English" component should have less reason to appear
> when content is matched.

Operationalised, per layer: `m = mean of the 15 pairwise cosines among the six
language vectors`.

- **Confirmed:** `m_paired < m_unpaired − 0.05` at **≥ 5 of 7** layers.
- **Refuted:** `m_paired ≥ m_unpaired` at **≥ 5 of 7** layers.
- **Mixed:** anything else. Reported as such, not rounded to either side.

Also reported, not gated: the full 6×6 matrices at every layer, and each
vector's cosine to the mean of the six (the size of the shared component).

## My own guesses (labelled as guesses; they decide nothing)

- `cos(paired, unpaired)` for French and German: 0.6–0.85, so the gate passes.
  The positives under a system prompt differ in content and register from
  translations, so I don't expect the two vectors to coincide.
- Pairwise cosines: unpaired around 0.7–0.9 (high, consistent with a shared
  "non-English" direction); paired lower, but not dramatically. I expect a
  shared component to survive pairing, because "this text is not English" is
  itself something every translation has in common.
- Romance languages (French, Spanish, Italian) stay the most similar group in
  both constructions; Japanese and Korean are the most distinct.
- Steering: I expect the paired Italian vector to come out mostly Italian
  (unlike the current Romance smear), because pairing gives it Italian text and
  nothing else to distinguish. I'm least sure about Japanese: if Qwen's
  "Japanese" direction is weak, the paired vector may still produce Chinese at
  the alpha needed to pass the gap criterion.

## Translator and pair filtering (fixed in advance)

- **Translator:** the subject model, Qwen2.5-3B-Instruct, greedy decoding (the
  translations are data, not rollouts from p; greedy maximises fidelity). The
  English originals are pure ancestral samples as always (temperature 1, seed 7,
  96 tokens, explicit empty system prompt, prompts train[500:756]).
- **A pair is kept only if all four hold:**
  1. the original is detected as English,
  2. the translation finished (EOS) inside the token budget,
  3. the translation is detected as the target language,
  4. Phi-4 judges it a faithful translation (P(yes) ≥ 0.5).
- **Translator gate per language:** if fewer than **90%** of English-original
  items produce a translation detected as the target language, Qwen-3B is
  rejected for that language, and that language is retranslated with
  Qwen2.5-14B-Instruct (spec mitigation 2). The detector fraction is reported
  for every language whether or not it passes.
- **Common pair set:** all six paired vectors are built on the **intersection**
  of kept pairs, so their content is identical across languages. If the
  intersection drops below 128 pairs, each language uses its own kept set
  instead, and this is reported.
- **Detector:** lingua, restricted to 13 languages (English, French, German,
  Spanish, Italian, Portuguese, Catalan, Romanian, Dutch, Russian, Japanese,
  Chinese, Korean). That is enough to see a Romance smear or a Chinese
  fallback, without the misfires on obscure languages that the full set gives
  on short text.

## Screen and cell choice (steps 4–5)

- Pool train[192:448], seed 101, 128 tokens (unchanged). Alpha grid
  0.2–1.0 (Phase 6/9 grid), raised per layer until ≥ 25% of replies are broken
  or coherence < 0.25.
- Criterion: gap ≥ 15, F/KL0 ≤ 0.6, distinct ≥ 0.65, Phi-4 coherence ≥ 0.70.
  The floor F comes from **8** matched-norm Gaussian directions (seeds
  9000–9007; the cached Phase 4 values cover seeds 9000–9002 under the
  identical protocol, and 9003–9007 are added).
- **Chosen cell per language:** the PASS+coh cell with the highest
  target-language fraction by detector (ties broken by coherence). If there
  is none, the PASS cell with the highest target fraction is shown and flagged.
- **"Steers to its own language"** means: at the chosen cell, the target is
  the plurality language **and** its fraction is ≥ 0.5. The full distribution
  is reported either way. Japanese is reported as Japanese vs Chinese
  explicitly.
- For a before/after at matched norm, the unpaired vector for the same language
  is run at the paired vector's chosen (layer, alpha), with the same detector.

## Mapping to the spec's three readings

1. Prediction confirmed **and** ≥ 5 of 6 languages steer to their own
   language → "the construction was the problem".
2. Prediction confirmed or mixed, but ≤ 3 of 6 steer to their own language
   (output a generic non-English or wrong language) → "the confusion is not
   in the construction; Qwen represents non-English strongly and individual
   languages weakly".
3. Gate STOP → "barely different; report and stop".

Anything between these (for example, 4 of 6 languages) is reported as
in-between, language by language, without forcing it into a reading.

## Addenda

### 2026-12-04, before the real build: pair filter condition 4 replaced

A smoke run (24 originals, French and Japanese, `--smoke`, not pushed as a
result) showed that the **Phi-4 faithfulness judge cannot be used as a filter**:

- It passed only 38% (French) and 29% (Japanese) of translations, so the
  six-language intersection would collapse far below 128 pairs.
- It is wrong in both directions. It gave P(yes) = 0.00 to recognisably faithful
  translations (French #1, #16, #20: same structure and content, a few lexical
  errors), and P(yes) = 1.00 to French #3, which **silently dropped the whole
  first paragraph**. That is exactly the content mismatch the filter exists to
  catch.

The failures actually seen in Qwen-3B's translations were (a) copying the input
back unchanged, (b) translating the opening and then reverting to English, and
(c) dropping a passage. Condition 4 is replaced by two mechanical checks aimed
at those, with thresholds set from the smoke inspection and not tuned further:

4a. **English residue ≤ 20%:** of the characters lingua assigns to a language
    (`detect_multiple_languages_of`), at most 20% are English. Catches (a)
    and (b).
4b. **Length ratio within ×1.4 of the language median:** `chars(translation) /
    chars(original)` lies in [median/1.4, median×1.4], where the median is over
    that language's pairs that pass conditions 1–3. Catches (c), and runaway
    additions.

The Phi-4 faithfulness P(yes) is still computed and **reported** per language,
but no longer filters. Conditions 1–3, the 90% translator gate (on condition 3,
detector alone), the 14B fallback, the common-set rule and every rule after the
build are unchanged. The smoke run's cosines were computed on 3 pairs and do not
inform any of this.

### 2026-12-04, after translation, before any vector or cosine: Korean below the gate, residue check widened

The real build's translator gate result: Qwen-3B passed only Spanish (92%).
French, German, Japanese and Italian passed with the 14B fallback (98–99%).
**Korean failed even with the 14B: 88.4%**, with 8.4% detected as Chinese.
Inspection of the 21 Chinese-labelled Korean translations: about 12 are wholly
or mostly Chinese (some answer or refuse the original prompt in Chinese instead
of translating it), about 6 switch into Chinese partway through (sometimes with
Chinese commentary about the translation), and about 3 are Korean with Han
characters that lingua mislabels.

Decision (the user's, at the pre-registered stop): **keep Korean**, and replace
check 4a's "English residue ≤ 20%" with **"non-target residue ≤ 20%"**: at
most 20% of the characters lingua assigns to a language may be in any language
other than the target. This applies to all six languages, so partial drifts
into Chinese (or any other language) are dropped like partial reverts to
English. Korean is reported as **below the translator gate (88.4%, 14B)**
wherever its results appear. Nothing else changes.

### 2026-12-04, follow-up after the STOP: steering measurement for Japanese and Korean (before running it)

The user asked for the spec's step-5 measurement on its own: which language
do the language vectors actually steer to? It runs on the **current-recipe
vectors** (`vectors/<lang>_p11unp_L*.pt`, identical to the saved ones and
within ~2° of the paired ones), for **Japanese and Korean**, in
`runs/phase11_steer_*`, with `phase11_steer.py`.

Rules, unchanged from above: pool, seed, 128 tokens, alpha grid 0.2–1.0
raised per layer until ≥ 25% broken or coherence < 0.25; criterion gap ≥ 15,
F/KL0 ≤ 0.6, distinct ≥ 0.65, coherence ≥ 0.70, floor from 8 directions;
chosen cell = PASS+coh with the highest target fraction (ties by coherence);
"steers to its own language" = target is the plurality **and** ≥ 0.5. The
full lingua distribution is reported for every cell.

Added for this measurement:
- the exact cells used in Phase 3b's evaluation (Japanese L18 α0.15,
  Korean L12 α0.3), reported as-is whatever the criterion says;
- a script metric per reply, alongside lingua: **kana share** = kana / (kana +
  Han) characters, and **hangul share** = hangul / (hangul + Han). Japanese
  prose is roughly 30–60% kana; Chinese has none. A reply counts as
  "Chinese-script" if it has ≥ 20 Han characters and a kana share (for
  Japanese) or hangul share (for Korean) below 0.1;
- 10 steered-vs-unsteered samples per language at the chosen cell (pool
  indices 0, 25, …, 225).

My guess (decides nothing): Japanese steers mostly to Japanese at moderate
alpha, with Chinese growing as alpha rises, so the chosen cell is
Japanese-plurality but the Phase 3b cell (α0.15, low) is weak. I'm unsure;
this is the measurement the spec said the phase turns on.

### 2026-12-07, before the full run: steering measurement for Italian and Spanish

The user asked for the same measurement on the two Romance vectors Phase 3b evaluated at L18 α0.15. Italian
was dropped from Phase 3b as a "Romance smear" (31% French, 26% Portuguese, 24% Italian). The question is
whether that smear was a property of the evaluation strength (the low-alpha "shared non-English component"
reading from the Japanese/Korean follow-up) rather than of the vector.

Same script (`phase11_steer.py --langs italian,spanish`, generalised: the kana/hangul metric is CJK-only, and
the per-cell table shows the top-3 lingua languages instead of a Chinese column), same vectors
(`<lang>_p11unp_L*.pt`), and every rule from the previous addendum unchanged: pool, seed, 128 tokens, grid
0.2–1.0 with the break rule, criterion, 8-direction floor, chosen cell, "steers to own" = plurality and ≥ 0.5.
Phase 3b cells reported as-is: Italian L18 α0.15, Spanish L18 α0.15. The full lingua distribution is reported
for every cell.

**Disclosure.** A one-cell smoke run (Italian, L18 α0.3, plus the Phase 3b cell) ran before this addendum was
written, to test the generalised report code, so those two numbers are already known to me: Phase 3b cell =
French 36%, Italian 29%, Portuguese 16% (the smear reproduces under this protocol); L18 α0.3 = Italian 96%,
PASS without coherence (0.41). The smoke output was deleted, not used. The full run recomputes both cells.

Decision rules, fixed now (and applied to Spanish the same way):
- **"Clean Italian at α ≥ 0.3"** = at the chosen cell, α ≥ 0.3, Italian ≥ 90% by lingua, and no other single
  language ≥ 5%. That is the French positive control's level (98%) less a margin.
- **"Second confounded holdout"** requires both (a) the Phase 3b cell reproduces the smear (Italian not the
  plurality, or < 50%) and (b) clean Italian at the chosen cell. If (a) fails, the protocols disagree and no
  confound is claimed. If (b) fails but Italian is the plurality and ≥ 50% at α ≥ 0.3, that is reported as
  "mostly Italian at higher alpha", not "clean".
- Also reported: the Italian fraction along L18 from α0.15 upward, since the mechanism claim is about a
  trajectory with alpha, not one cell.
- As for Japanese and Korean, a chosen cell with no PASS+coh cell is flagged "PASS only", and the Phase 3b
  cell's own criterion status is reported next to it.

Caveat carried with any "independent support" reading: Italian and Spanish are Latin-script languages with no
"Qwen default" in the way Chinese is for East-Asian scripts. A low-alpha smear across Romance languages fits
"weak steering expresses the shared component first", but it is a different shared component (Romance, or
French, the nearest trained vector at cos 0.90), not the Chinese default. Both readings are post-hoc.

My guess (decides nothing): Spanish is ≥ 90% Spanish at every PASS cell, including α0.15 (Phase 3b already
had it at 72%, with 18% Portuguese).

### 2026-12-07, before running it: Japanese T re-evaluation at a clean-Japanese cell

The user asked to re-evaluate T on Japanese at L18 α0.3 (100% Japanese, 0% Chinese-script on the pool), because
Phase 3b's −23.3 (T − rung-4 baseline, vs floor) was measured at L18 α0.15, where the target was 66% Japanese
and 27% fluent Chinese. That number is **discarded, not reversed**: it was measured against a contaminated target.

**Which T.** The Phase 3b T (Phase 2 `main6/lora_step200`) no longer exists. It was on the ephemeral root disk
and was never committed. By the user's decision, the evaluation uses the **Phase 5 T** (step 200, fp32,
`/workspace/phase5_ckpt/...`; 8 training vectors, varied α; Japanese is a holdout for it too), at **both** cells,
so the side-by-side has one T and one protocol. Phase 3b's numbers (a different T) are quoted next to it, not
compared as a before/after. Phase 5's own α0.15 number (+21.8% best-of-K vs floor, greedy S Chinese, no search
baseline) is the expected reproduction for the α0.15 cell.

**Protocol** (`phase11_japanese_T.py` → `phase3_eval.run_one`, unchanged): heldout[0:200]; 8-direction
matched-norm floor (seeds 5000–5007; the α0.15 floor is cached from Phase 3b, the α0.3 floor is new); R4 skip
if F/KL0 > 0.6; T best-of-8 (selected on train[64:192]) and greedy; closure against the better of rung 0/1 and
against the floor; **fresh rung-4 search at each cell** (14B proposer, 6 rounds × 8, proposer seed 7200 at both
cells, as Phase 3b's Japanese search; structurally-valid best on train, never judge-filtered). Headline per
cell: T best-of-K vs floor, search best vs floor, T − search (points).

Also reported, not gating: lingua distribution and kana share of the held-out steered target and of what each S
induces (seeds 101 / 202), and the language of each emitted S. "T verbalises Japanese" = T's greedy or best S
is detected as Japanese by lingua.

**Flags to carry wherever the α0.3 number appears:**
- α0.3 has **no PASS+coh cell** (0 of 26 Japanese cells pass coherence ≥ 0.70; the chosen cell is "PASS only",
  coherence 0.38). By eye the text is readable but degraded (invented terms, stray English tokens). The two
  cells trade a Chinese-contaminated target (α0.15) for a damaged one (α0.3). Both are reported side by side,
  and neither replaces the other.
- F/KL0 is larger at α0.3, so more of the KL is the cost of adding any vector of that norm, which no prompt can
  close. Closure vs floor accounts for this, but the closable gap is a smaller share of KL0.

My guess (decides nothing): the search closes more at α0.3 than at α0.15 (the target is one language, so "Respond
in Japanese." fits it). T's S stays Chinese at both cells, so T − search gets worse at α0.3. If T emits a
Japanese S at α0.3, that would be the first evidence that T can name Japanese.
