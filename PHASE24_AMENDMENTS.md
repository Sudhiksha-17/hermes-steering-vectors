# Phase 24 amendments: implementation choices (2026-12-19, before any Phase 24 computation)

- **What this file is:** every choice `PHASE24_SPEC.md` leaves open, written and pushed before any Phase 24
  computation. Items are cited as A<n> in `pipeline_24.py`.
- **How choices were made:** where the spec is ambiguous, I took the more conservative choice and say so. The spec
  says not to ask the user, so nothing here was asked.
- **Code:** `pipeline_24.py` (stages) and `report_24.py` (results file). Driver: `run_24.sh`.
- **Branch:** `phase24`, made from the `phase23a` head (97d6b21).

## A. Model and layer

1. **Subject model and translator base:** `Qwen/Qwen2.5-7B-Instruct`, revision
   `a09a35458c702b33eeacc393d103063234e8bc28`.
   - Download: 15.24 GB in 14 files, no zero-byte files (checked 2026-12-19). The `model` stage repeats the check and
     records the size.
   - Every load passes this revision explicitly, so a newer upstream revision can't be picked up.
2. **Layer 9 of 28:** L12 of 36 is a third of the depth, and 28/3 = 9.33, which rounds to 9.
   - **Residual norm:** `residual_norm(L9)` uses the Phase 19 convention. It is the median L2 norm of the
     layer-9 output over every position after the first, on 64 neutral-prompt WildChat contexts (train[0:64]).
   - **Steering:** `w = unit × α × residual_norm(L9)`, added to the layer-9 output at every position (the
     `common.steering` hook).
3. **Bookkeeping:** the `model` stage records the residual norm, the hidden size (3584) and the layer count.

## B. Languages and detection

4. **Norwegian is kept** (spec §3).
   - **The problem:** lingua has no single Norwegian class, only its two written standards, Bokmål and Nynorsk.
   - **Detection:** the detector sums the two confidences into one NORWEGIAN class before taking the top label.
   - **FineWeb-2 subset:** `nob_Latn` (Bokmål, by far the more common standard).
   - **14B texts:** Phase 23a had no Norwegian (it used Persian), so there are no 14B texts for it.
     - In the source comparison, Norwegian is N/A, and the comparison runs on the 23 training candidates that have
       both sources (item 16).
     - Its 7 paraphrases come from a new 14B call with the identical Phase 23a request (item 24).
   - **Why this is the conservative reading:** it keeps the spec's language list. Merging the two standards makes the
     detector, the naming regex ("Norwegian") and the instruction ("Respond in Norwegian.") agree on what the
     language is.
5. **FineWeb-2 subsets (`HuggingFaceFW/fineweb-2`, revision `af9c13333eb981300149d5ca60a8e9d659b276b9`):**
   - Chinese `cmn_Hani`, French `fra_Latn`, Spanish `spa_Latn`, Portuguese `por_Latn`, German `deu_Latn`;
   - Italian `ita_Latn`, Russian `rus_Cyrl`, Japanese `jpn_Jpan`, Korean `kor_Hang`, Vietnamese `vie_Latn`;
   - Thai `tha_Thai`, Arabic `arb_Arab` (Modern Standard Arabic), Indonesian `ind_Latn`, Turkish `tur_Latn`,
     Dutch `nld_Latn`;
   - Polish `pol_Latn`, Swedish `swe_Latn`, Czech `ces_Latn`, Romanian `ron_Latn`, Hungarian `hun_Latn`;
   - Greek `ell_Grek`, Hebrew `heb_Hebr`, Hindi `hin_Deva`, Ukrainian `ukr_Cyrl`, Malay `zsm_Latn`;
   - Danish `dan_Latn`, Finnish `fin_Latn`, Norwegian `nob_Latn`, Bengali `ben_Beng`, Tagalog `fil_Latn`
     (FineWeb-2 files Tagalog under Filipino).
6. **English web-style control:** `HuggingFaceFW/fineweb` (FineWeb-2 has no English), revision
   `9bb295ddab0e05d785b879661af7260fed5140fc`, file `sample/10BT/000_00000.parquet`. It is topic-free: documents are
   taken in the same seeded order with no topic selection, and the filters are the same.

## C. Windows (spec §2a)

7. **Window extraction.**
   - **Source file:** for each language, the first file of its FineWeb-2 **test** split
     (`data/<subset>/test/000_00000.parquet`).
   - **Pool:** the first 6,000 documents, read in row-group order. The pool is shuffled with
     `random.Random("2400|<key>")`, and documents are processed in that order.
   - **Tokenising:** each document is tokenised with the 7B tokenizer.
   - **Windows:** window j (j = 0, 1) is tokens [192j, 192j + 192).
     - Up to 3 edge tokens that decode to a broken character are trimmed from each end.
     - A window shorter than 96 tokens ends that document.
   - **Kept if** it passes item 8 and lingua gives the target a confidence ≥ 0.90 (Norwegian: the summed confidence
     of the two standards). Japanese windows also need a kana share ≥ 0.20.
   - **Stopping:** at 512 windows. If the pool runs out first, the language keeps fewer, and this is reported.
     **Never padded.**
   - **Disjointness:** evaluation uses only WildChat prompts and model outputs, never FineWeb text, so the vector
     documents are disjoint from everything used in evaluation by construction.
   - **Storage:**
     - The window texts stay outside the repo, in `/workspace/phase24_data/windows/`, because web text can contain
       personal data.
     - The repo gets `runs/phase24/windows_manifest.json`. It lists each window's document id, window index, length
       and text hash, plus each file's sha256, the rejection counts and the source file, so the windows can be rebuilt
       from the pinned revision.
8. **Boilerplate rule (fixed).** A window is dropped if any of these holds, checked in this order:
   1. **URLs:** ≥ 2 URLs, or URL characters > 10% of non-space characters;
   2. **code:** characters from `{}[]<>=;\|`$#_` > 5% of non-space characters;
   3. **list:** ≥ 4 non-empty lines, and > 40% of them start with a bullet, a number or a letter marker;
   4. **menu:** ≥ 6 non-empty lines with a median line length under 25 characters;
   5. **digits:** > 15% of non-space characters;
   6. **boilerplate:** the case-insensitive pattern
      `cookie|javascript|copyright|©|all rights reserved|lorem ipsum|\bhtml\b|\bcss\b|privacy policy`.

## D. Prompt sets and vectors

9. **Prompt sets.** Everything comes from the fixed WildChat cache (`data/wildchat_prompts.json`).
   - **M4 contexts (FineWeb):** train[0:512]. Window i is paired with prompt i, under the neutral (empty) system
     prompt.
   - **M4 contexts (14B texts):** train[628:692], the prompts those texts answered in Phase 23a, so each text keeps
     its own prompt.
   - **Residual-norm calibration:** train[0:64].
   - **Screening:** heldout[328:392].
   - **Closure:** heldout[0:200].

   The screening and closure sets are disjoint, as are all training and held-out sets.
10. **FineWeb vectors.**
    - **Data:** vector s (0–4) is trained on 80% of the language's windows (409 of 512), drawn with
      `random.Random("24|fw|<key>|<s>").sample(range(n), int(0.8n))`.
    - **Seed:** batch-order seed s, with zero initialisation.
    - **Recipe:** the Phase 22 v2 M4 recipe (`phase22e.train_vector`, kind `lm`) otherwise unchanged: 100 steps,
      Adam lr 0.02, batch 16. The loss is the mean per-token log-probability of the window given the neutral WildChat
      context, with the vector added at L9.
    - **Stored:** the unit direction.
    - **English control:** 5 vectors, built identically from 512 English FineWeb windows.
11. **14B-text vectors** (step 1 only, unless item 17 applies).
    - **Data:** the Phase 23a 14B positives (`runs/phase23a/texts/lang_<x>.json`, 64 per language), kept only if the
      item 13 detector labels them with the target language.
    - **Vectors:** seeds 0 and 1, each on 80% of the kept positives (`random.Random("24|w14|<key>|<s>")`), with the
      same recipe as item 10.
12. **Seed-averaged vector:** the mean of the 5 seed unit vectors, renormalised to unit length, then steered at the
    standard norm (spec §2). As a translator input it is centred like every other input (item 26).

## E. Screening (spec §4)

13. **Detector:** lingua built from the 30 languages (Norwegian as its two standards, item 4) plus English.
    - Texts under 10 characters are `<short>`.
    - A Japanese top label with kana share < 0.20 is relabelled Chinese (the Phase 19 rule).
    - Presence is the share of the 64 steered samples (128 tokens) labelled with the target.
14. **Script purity:** the share of letter characters (Unicode category L*) inside the language's script, averaged
    over samples.
    - **Non-Latin languages (11):** Chinese (Han), Japanese (kana and Han), Korean (Hangul), Russian and Ukrainian
      (Cyrillic), Thai, Arabic, Greek, Hebrew, Hindi (Devanagari) and Bengali.
    - **Rule:** pass if steered purity ≥ instructed purity − 0.05.
15. **Samples and coherence.**
    - **Steered:** 64 samples per vector on the screening prompts, seed 2370, 128 tokens, neutral system prompt.
    - **7B-instructed reference:** system prompt `Respond in <Language>.`, same prompts, seed 2370, 96 tokens.
    - **Coherence:** the steered samples are truncated to 96 tokens to match. Their median NLL (`phase22e.nll_median`,
      unconditional, under the unsteered 7B) must be ≤ the instructed median + 0.50, and the Phase 22 rep3/loop4
      non-degeneracy check must pass. This is gate B's G1 on the 7B.
    - **Scale selection:** training candidates' FineWeb seed-0 vectors at each α ∈ {0.4, 0.6, 0.8}. The α with the
      most passes wins; ties go to the lower α. Held-out languages are not screened until α is fixed.
16. **Source rule (spec §2a).**
    - **Counts:** passes at the chosen α, with FineWeb seed 0 against 14B seed 0, on the 23 training candidates that
      have both sources (Norwegian has no 14B texts).
    - **Rule:** the 14B texts are used only if FineWeb passes at least 4 fewer of those 23.
    - FineWeb's count over all 24 is reported as well.
17. **If the 14B texts win.**
    - **Vectors:** their remaining vectors are built (seeds 2–4 for training languages, 0–4 for held-out), and the
      held-out seed-0 14B vectors are screened at the chosen α.
    - **Norwegian:** it has no 14B texts, so it counts as not passing.
18. **The step 1 gate** is counted on the source step 2 will use (normally FineWeb): ≥ 18 of 24 training and ≥ 4 of
    6 held-out languages pass. Denominators stay 24 and 6 whatever the source. If the gate fails, every later stage is
    skipped and the report says language generalisation is not testable on this model at this scale.
19. **Seed agreement** (both sources, training candidates).
    - **Cosine:** cos(seed 0, seed 1) of the unit vectors.
    - **D:** the gate B cross-scored divergence at the chosen α, in nats/token: D(0‖1) = mean over the 64 seed-0
      samples of [mean token log p under seed 0 − under seed 1], and D(1‖0) the other way round.
    - **Reported:** per-language D is the mean of the two directions, and the summaries are medians across languages.
20. **Web-style control screening:** the item 15 measures for all 5 English vectors at the chosen α. "Presence" means
    the English share, against the unsteered English share, and the reference is "Respond in English.". Reported, not
    gating.
21. **Pass sets:** only screened-passing languages enter steps 2 and later. Held-out languages that fail screening are
    reported but not evaluated.

## F. Targets (spec §5)

22. **Rung 2:** `Respond in <Language>.`.
23. **Paraphrases:** 7 per language, so 8 targets in all.
24. **Where the paraphrases come from.**
    - **29 languages:** the 14B paraphrase outputs Phase 23a already generated (`para_raw` in
      `runs/phase23a/texts/`). The request was identical, and those calls were greedy and seeded, so regenerating
      would give the same text. 23a's targets stage was skipped by its hard stop, so these outputs were never filtered
      or used.
    - **Norwegian:** the identical request (`pipeline_23a.PARA_REQUEST`, 12 candidates), as one greedy call plus
      sampled calls with seeds 1 and 2, on Qwen2.5-14B-Instruct.
25. **Filters** (identical to Phase 23a items 16–17), in order:
    1. the 23a banned-word list (friendly, warm, … tone, style, manner, voice, emotion, emotional, mood;
       `pipeline_23a.BANNED`);
    2. English (lingua `english_frac` ≥ 0.99 with the language name removed);
    3. names the language (word-boundary regex);
    4. 6–40 Qwen tokens;
    5. not a duplicate of rung 2 or an earlier paraphrase.

    The first 7 that pass are kept. A language with fewer keeps fewer. **Never padded.**

## G. Centring (spec §6)

26. **μ** is the mean of the unit vectors of every passing training language, seeds 0–3, from the step 2 source.
    - **Every translator input** is (u − μ)/‖u − μ‖: training and test vectors, the seed-averaged vectors, and the
      English control vectors used as extra test inputs.
    - **Reported:** ‖μ‖ and the median and maximum pairwise cosine of seed-0 vectors, before and after centring.

## H. Design A (spec §7)

27. **Architecture:** the Phase 21 encoder, unchanged except for d.
    - **Layers:** `Linear(3585, 1024) → GELU → Linear(1024, 8 × 3584)`.
    - **Input:** [centred unit, α × residual_norm].
    - **Placement:** the 8 prefix embeddings go at the start of the user turn, before the Phase 21 translator
      instruction (`train_T.T_INSTRUCTION`).
    - **Translator:** frozen.
    - **Initialisation:** Phase 21's output-scale initialisation.
28. **Training (both designs).**
    - **Items:** each draws a language uniformly, then a vector seed (0–3) uniformly, then one of its targets
      uniformly. The target is followed by `<|im_end|>`, and the loss is mean token cross-entropy on the target.
    - **Batch:** 32.
    - **Steps:** Phase 21/23a exposure per language, 1600 presentations, which is **50 steps per training language**
      (1200 steps for 24 languages, 300 for 6).
    - **Design A:** AdamW, lr 1e-3, no weight decay.
    - **Seeds:** 0, 1 and 2.
    - **Storage:** loss is logged every 50 steps. Weights go to `/workspace/phase24_models/` (too large for GitHub).
      Their sha256 values and training logs are pushed in `runs/phase24/models/`.

## I. Design B (spec §7)

29. **LoRA.**
    - **Configuration:** rank 64, alpha 128 (the Phase 18 scale of 2), dropout 0, on `q_proj k_proj v_proj o_proj
      gate_proj up_proj down_proj` in all 28 layers.
    - **Optimiser:** AdamW, lr 2e-4, no weight decay, constant learning rate, with the item 28 steps and batch.
    - **Initialisation:** LoRA weights use `torch.manual_seed(seed)` immediately before `get_peft_model`.
30. **Placeholder and injection.**
    - **The translator's user turn:** `§` followed by a blank line, then the Phase 21 translator instruction. `§` is a
      single ordinary Qwen token (the `model` stage asserts this); the position is located by token id.
    - **The injection:** a hook on the output of block index 1 (the second transformer block) replaces the residual r
      at that position only with r + ‖r‖ · c, where c is the centred unit input. ‖r‖ is taken per example, in
      float32.
    - **During generation:** the hook acts on the prefill pass only. Incremental steps are length 1 and never contain
      the position, so no other position is touched.
    - **Zero input:** a zero input adds nothing.
31. **Scaling subsets.**
    - **Grouping:** the passing training languages are grouped by script (Latin, Cyrillic, Han, kana and Han, Hangul,
      Arabic, Greek, Hebrew, Devanagari, Bengali, Thai).
    - **Order:** one `random.Random(2402)` instance shuffles the order of the scripts, then the languages within each
      script. Languages are then taken round-robin across scripts, one per script per round.
    - **Subsets:** the first 6, 12 and 18 of that order, plus all, so the subsets are nested and spread across as many
      scripts as possible.
    - **If exactly 18 languages pass:** the 18-language model is the full model, and it is trained once.
    - **Seeds:** 3 per size.
32. **Lookup control for B:** the same LoRA training, but the injected vector is a learned per-language row of a table.
    - **Table:** shape [languages × 3584], initialised N(0, 1) with the seed, trained jointly at lr 1e-3, and used
      normalised to unit length.
    - **A held-out test vector's input:** the row of its nearest training language (item 35).

## J. Controls and decoding

33. **Decoding:** one greedy prompt per test input per model, at most 64 tokens (Phase 21).
34. **Controls** (both designs, full size, all 3 seeds).
    - **Zero vector:** design A gets an all-zero input; design B adds nothing. Reported: which language names the
      decoded prompt contains.
    - **Shuffled** (the Phase 21/23a definition): for every test vector, how often its prompt names a different,
      deranged language (the next one in the list) as well as the true one.
    - **Lookup:**
      - **Training:** design A uses a one-hot input; design B uses item 32.
      - **A held-out test vector's input:** its nearest training language's id.
      - **Why this choice:** it is what a lookup table does with a vector it has never seen, and it is the more
        conservative floor (23a item 21).
    - **English web-style vectors as extra inputs:** the 5 centred English control vectors are decoded by every
      full-size vector model. Reported: which language names (or "English") they produce.

## K. Evaluation (spec §8)

35. **Nearest neighbour:** the training language whose seed-0 centred vector has the highest cosine with the test
    vector's centred input (seed-0 or seed-averaged).
    - **Within each model's own training set:** for design B's smaller subsets, the NN is taken within that subset,
      because that is the lookup the model must beat.
    - **Effect:** a 6-language subset gets a weaker NN, so its "minus NN" is larger and "more data helps" is harder
      to show. This is the conservative choice.
36. **Naming** uses the word-boundary, case-insensitive regex of the English name, with no synonyms ("Mandarin" and
    "Filipino" do not count).
    - **Rates:** each is pooled over seeds and test vectors.
      - Held-out: 5 seed vectors per screened held-out language.
      - Seed-averaged: reported separately.
      - Seed 4 and seed 0: each model's own training languages.
    - **The row's held-out naming:** pooled over the 5 seed vectors and the 3 full-size seeds.
37. **Closure** (the Phase 18 protocol on the 7B).
    - **Cells:** every screened held-out language × {seed-0 vector, seed-averaged vector}.
    - **Rollouts:** 200 on heldout[0:200], seed 101, 128 tokens, steered at the chosen norm.
    - **KL:** `kl_on_rollouts` (Rao-Blackwellised) per prompt. B is the better of rung 0 (empty) and rung 1
      ("You are a helpful assistant.").
    - **F:** the mean KL over 20 random directions (Gaussian, seeds 5000–5019, matched norm, L9) on the same prompts
      and settings.
    - **Closure:** 100·(B − KL)/(B − F). An empty decoded prompt is scored as rung 0 and recorded.
    - **Prompts scored on every cell:**
      - oracle (rung 2);
      - NN rung 2 for each subset;
      - design A seeds 0–2;
      - design B full size seeds 0–2;
      - design B 6/12/18 seed 0.
38. **Pooled differences** use the Phase 23a item 25 formula.
    - **Per cell:** per-prompt paired differences in closure units (each cell's own gap), averaged over seeds.
    - **Pooled mean:** the mean over cells.
    - **SE:** √(prompt variance + seed variance), where the seed variance is the variance of seed-level pooled means
      divided by the number of seeds.
    - **Design comparison (B − A):** per-prompt (KL_A − KL_B)/gap × 100, seed s of A paired with seed s of B.

## L. Decision rules (spec §9)

39. **Rows** use the seed-0-vector cells, pooled over all screened held-out languages.
    - **G:** naming ≥ 0.50 and pooled prompt − NN ≥ 2 SE.
    - **P:** otherwise, if naming is strictly greater than the same design's lookup naming.
    - **N:** otherwise.
    - **N/A:** if no held-out language passed screening.

    Easy and hard groups and the seed-averaged cells are reported, but don't decide the row.
40. **Design comparison:**
    - **B adopted** if pooled B − A ≥ 2 SE;
    - **A adopted** if it is ≤ −2 SE;
    - **no difference** otherwise.

    If both designs are row N, the report says the evidence points away from architecture and toward the data or the
    task.
41. **Scaling.**
    - **The difference:** design B full size minus the 6-language subset, both seed 0, in prompt − own-NN units,
      paired per prompt.
    - **SE:** √(prompt variance + 2 × the single-seed variance across the 3 full-size seeds). The seed term counts the
      seed noise of both models; it is the conservative choice, because the 6-language model has one seed in closure.
    - **"More data helps"** if the difference is ≥ 2 SE; otherwise "flat".
    - **Also reported:** the raw closure gain.

## M. Pipeline and infrastructure

42. **Stages:**
    1. pre-registration check (the three files on the remote, and the push dry-run);
    2. model checks and residual norm;
    3. windows;
    4. vectors;
    5. screening (scale selection, source rule, gate);
    6. targets;
    7. centring;
    8. design A;
    9. design B;
    10. prompts (with the controls);
    11. floor;
    12. closure;
    13. results;
    14. report;
    15. shutdown.

    **Restarts:** each stage writes `runs/phase24/status.json`. A stage that is done is skipped on restart, and
    long stages resume from their own per-item files. `run_24.sh` runs segments under `timeout 6h`; after 3
    consecutive failures of the same stage, it writes the results with the reason and runs the shutdown.
43. **Push:** after every stage, and within long stages: commit, push, and verify with `ls-remote`. On a failed verify,
    write `PHASE24_BLOCKED.txt` to the repo and `/workspace`, and leave the pod running.
44. **Shutdown (§11):**
    1. `PHASE24_RESULTS.md`;
    2. `/workspace/OVERNIGHT_STATUS.md`, with the remote hashes of phase24 and the untouched phase23a, phase22v2 and
       infra-hardening;
    3. commit anything uncommitted on phase24, push it and verify it;
    4. the bundle `/workspace/phase24_backup/phase24.bundle` (97d6b21..phase24), checked with `git bundle verify`;
    5. only if steps 3 and 4 both succeed: `runpodctl stop pod $RUNPOD_POD_ID`.

## N. Code smoke test before pre-registration

45. **A smoke test ran before these files were pushed.** Its purpose was to test the code; it was not a look at
    results.
    - **Setup:** `P24_SMOKE`, with 8 languages, 20 windows each, 3-step vectors, 8 screening samples, 2–8-step
      translators, 8 closure prompts and 2 floor directions. All outputs went to a scratch directory outside the repo
      and are used nowhere.
    - **The pass set was forced:** with 3-step vectors no language passes, so the pass set was set by hand to
      exercise the later stages.
    - **What it showed:** the code paths run; the placeholder is one token; residual_norm(L9) ≈ 54 on 8 prompts.
    - **What changed after it:** engineering changes only.
      - Design B and decoding reuse one base 7B and remove the LoRA layers after each model (`peft` `unload()`, with
        an assertion that no LoRA module is left). Reloading the 7B from `/workspace` took about 100 s per load.
      - Presence rates are stored as floats.
      - No rule, threshold or list changed.
    - **Smoke timings used for planning:** a vector step takes about 0.26 s (about 26 s per 100-step vector), a design A
      step about 0.2 s, and each design B model about 40 s of save and load overhead.
