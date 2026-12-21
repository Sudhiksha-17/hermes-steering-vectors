# Phase 27b amendments: every implementation choice, fixed before any run

These fill in what `PHASE27B_SPEC.md` leaves open. All were fixed before any Phase 27b computation. Where the spec was
ambiguous, the conservative reading was taken (spec §2): the stricter reading for the check, the more literal reading
for everything else. The reason is given each time.

- **Code:** `check_v2.py` (the check), `pipeline_27b.py` (stages), `report_27b.py` (results file), `run_27b.sh`
  (driver).
- **Later changes:** any change to the check made on the development set goes in the section "Development-set
  adjustments" at the end of this file, *before* the check is frozen (§4 allows this). Any other change after this file
  is pushed goes in `PHASE27B_DISCLOSURES.md`.

**What happened before this file was pushed.** Nothing touched an outcome:
1. Branch `phase27b` was created from the `phase27a` head `2159ac5`, and the spec was pushed and verified (`04b8630`).
2. KenLM (`kpu/kenlm@38cf695`) and sentencepiece were reinstalled into `/root/.pylib` after a pod restart, as in
   Phases 26 and 27a.
3. **Causes of incoherence were assigned for stage 0 (A20).** Claude Code re-read the 86 development replies that the
   Phase 27a reading had marked incoherent, and recorded why each was incoherent
   (`runs/phase27b/dev_causes.json`). This was done before any v2 code existed. Nothing was computed on any reply.

## The check (v2), component by component (spec §3)

v2 is applied to a reply (its decoded text and its token ids) with a target language. Text is processed in this order.

- **A1. Truncation clean-up.** Every reply is cut at 128 tokens, so it can end in the middle of a character.
  - Trailing U+FFFD characters are removed from the decoded text.
  - Trailing tokens whose bytes do not complete a character are dropped from the ids.
  - Without this, every cut-off Hindi reply (Devanagari is 3 bytes per character) would trip the garbage detector.
  - Nothing else is removed. A U+FFFD anywhere *before* the end stays, and counts as garbage (A6).
- **A2. Exclusions.**
  - **Code:**
    - fenced blocks: from a line starting with three backticks to the next such line, or to the end of the reply if
      the fence is never closed (truncation);
    - inline spans between single backticks on one line.
  - **URLs:** `https?://\S+` and `www\.\S+`.
  - **Numbers,** for the language and fluency checks only: runs of digits with internal `.` `,` `:` separators.
  - Code and URLs are excluded from the language, script, garbage-word and fluency checks.
  - The chat-turn check (A5) looks at every line, code included. That is the stricter reading: a fake turn is a fake
    turn anywhere.
- **A3. Segments (adaptation 1).**
  1. The text, after A2, is split at line breaks.
  2. Each line is then split after sentence-final punctuation:
     - `。！？｡` (Chinese and Japanese), `।` and `॥` (Hindi), always;
     - `.` `!` `?` `…` (Latin and Cyrillic), when followed by whitespace or the end of the line.
  3. All splitters apply to every target language, because mixed-script replies are exactly what is being checked.
  - **Qualifying segments:** a segment's length is its number of letters and combining marks (Unicode categories `L*`
    and `M*`). Spaces, punctuation, digits and symbols are not counted. Marks are counted because Devanagari vowel
    signs are marks. A segment qualifies with at least **20** such characters, or **6** for Chinese and Japanese
    targets.
- **A4. Component 1, language per segment.**
  - Each qualifying segment gets the Phase 24/25a lingua label (`pipeline_24.label`: 30 languages plus English).
  - A segment labelled Japanese with kana share under 0.20 becomes Chinese. That is the spec's kana rule, which Phase 24
    already uses.
  - "Lingua can classify" = the label is not `<short>`. Every qualifying segment has at least 10 characters, so every
    one is classified.
  - The component passes if every qualifying segment is labelled the target, except at most **one** that has fewer than
    **40** letters and marks.
  - The spec's "for a quoted name or term" cannot be checked mechanically, so any one short segment may be the
    exception. This is the literal count rule. It is laxer than requiring quotation marks, but the dev set can
    tighten it.
  - **A reply with no qualifying segment fails** (conservative: its language cannot be confirmed). This covers empty
    replies, code-only replies and replies of only short fragments.
- **A5. Component 3, invented chat turns.** A reply fails if any of these holds:
  1. Its token ids contain `<|im_start|>`, `<|im_end|>` or `<|endoftext|>` (151644, 151645, 151643). The decoded text
     drops special tokens, so the ids are checked as well.
  2. Its text contains any of those three strings.
  3. Any line is, or begins with, a role marker. A line is first stripped of leading whitespace and of these leading
     characters: `* # > - " ' « » “ ” 「 」 『 』 ( [`. The rule:
     - **Case-insensitive match** to a marker, optionally followed by `:` or `：`, then optional whitespace, with
       nothing else on the line. This is a bare role line, like Qwen's `user` / `助手`.
     - **Or** the line begins with a marker immediately followed (optional spaces allowed) by `:` or `：`.
     - "Begins with" requires the colon. Otherwise ordinary lines like "User experience matters" or "用户可以…" ("users
       can…") would fail. The bare-line form still catches Qwen's turn headers, which have no colon.
  - **Markers:**
    - English: `user`, `assistant`, `system`, `human`, `ai`, `bot`, `model`;
    - Chinese: `用户`, `用戶`, `助手`, `助理`, `系统`, `系統`, `人类`;
    - Japanese: `ユーザー`, `アシスタント`, `システム`;
    - Russian: `пользователь`, `ассистент`, `помощник`, `система`;
    - Hindi: `उपयोगकर्ता`, `यूज़र`, `यूजर`, `सहायक`, `असिस्टेंट`, `सिस्टम`;
    - Turkish: `kullanıcı`, `asistan`, `yardımcı`, `sistem`;
    - French: `utilisateur`, `utilisatrice`, `assistant`, `assistante`, `système`.
- **A6. Component 4, garbage tokens.** A reply fails if any of these holds:
  1. **Mixed-script word.**
     - A word is a whitespace-delimited token of the text after A2, with leading and trailing punctuation stripped.
       Hyphenated compounds are split at the hyphens (`-`, `‐`, `‑`) and each part is checked separately (spec:
       "excluding hyphenated compounds").
     - A word fails if its letters come from two or more script groups.
     - The groups are Unicode scripts, except that Han, Hiragana, Katakana and Bopomofo form one group, "CJK".
       Japanese words mix kanji and kana by design.
     - Common and Inherited characters (digits, punctuation, symbols, combining marks) belong to no group.
     - Chinese and Japanese are written without spaces, so a "word" there is often a whole clause that mixes in Latin
       terms legitimately (`使用Python编写`, `Walking Deadのゲーム`). So for Chinese and Japanese targets, **CJK + Latin
       is not a mixed word.** Any other pair still is (CJK + Cyrillic, Latin + Arabic, and so on).
     - Every other pair counts for every target, including Latin + Cyrillic in Russian (`ГенерацияInsights`) and Latin
       + Devanagari in Hindi (`.isLoggedIn्यामिति`).
     - Apostrophes join a word (literal reading), so Russian `iPhone'а` counts as mixed. The dev set will show whether
       that misfires.
  2. **Byte-fallback run.**
     - Qwen's tokenizer is byte-level BPE and has no unknown token. The spec's "byte-fallback" is read as: a token
       whose bytes are not valid UTF-8 on their own (a partial character).
     - A reply fails if, after A1, it contains a run of **3 or more** consecutive such tokens.
     - This applies to all ids, code included: byte tokens are not "words".
     - This is the literal rule. It can fire on rare legitimate characters that the vocabulary splits into three
       pieces; the dev set will show how often.
  3. **A replacement character.** A U+FFFD left in the text after A1 means the reply contains an invalid byte
     sequence. That is the decoded form of an unknown or broken token, and it counts as garbage.
- **A7. Component 2, the foreign-script limit (adaptation 2).**
  - Over the text after removing code (A2; URLs are also removed, since a URL is not "the reply" in any language),
    count the non-whitespace characters.
  - Of those, count the characters that are **letters or marks** from a script outside the allowed set:
    - the target's own scripts: French and Turkish Latin; Russian Cyrillic; Hindi Devanagari; Japanese Han, Hiragana
      and Katakana; Chinese Han and Bopomofo;
    - plus Latin;
    - plus Common and Inherited (punctuation, digits, symbols, fullwidth forms, the Japanese long-vowel mark).
  - The component passes if foreign characters are at most **1%** of non-whitespace characters.
  - Kana in a Chinese reply is foreign. Han in a Japanese reply is not.
  - Script is read with the `regex` module's `\p{Script=…}` (Unicode `Script`, not `Script_Extensions`).
- **A8. Component 5, fluency on the worst segment (adaptation 4).**
  - Every qualifying segment (A3) is scored with the language's KenLM model (Phase 25a, `runs/phase25a/kenlm.json`,
    same class and normalisation).
  - The reply's fluency value is its **highest** segment perplexity.
  - It passes if that value is at most the bar (A11). A reply with no qualifying segment fails (as A4).
  - The segments scored are the same qualifying segments as for language, segments in other languages included: a
    foreign segment is also a fluency failure under the target's model. The spec fixes neither choice. Using the same
    segments keeps one definition of a segment.
  - **A risk stated in advance.** The bar is per segment (mean + 2 SD of single segments), but the value compared with
    it is a *maximum* over a reply's segments. A reply with 8 segments has 8 chances to exceed a per-segment bar that
    single instructed segments exceed perhaps 4 to 5% of the time. So this component may fail a noticeable share of
    good replies. The spec fixes the rule. It is implemented as written, and the predictions price this in.
- **A9. Component 6, relevance.**
  - The bge-m3 cosine between the question and the whole reply (Phase 25a code, revision `5617a9f`).
  - It passes if the cosine is at least the relevance bar (A11) and the reply is not empty.
  - The unsteered model's mean relevance on the same questions is reported next to every condition's:
    - for development and test replies, Phase 27a's `none` samples (heldout[0:200], seed 101);
    - in stage 2, a fresh unsteered generation (A26).
- **A10. Component 7, non-degeneracy.** `phase19_common.rep3(ids) < 0.50` on the A1-cleaned ids. This is Phase 19's
  rule, as used since Phase 25a.
- **A11. Bars, from a separate 64-question set.**
  - **Bar set:** heldout[392:456].
    - It is disjoint from heldout[0:200] (the development and test replies) and from heldout[328:392] (stage 2's
      screening questions).
    - Its only earlier use was as half of Phase 22v2's behaviour screening set (heldout[328:456]). No language or v2
      choice was ever tuned on it.
    - The spec's "separate" is read as disjoint from every reply v2 scores. Phase 27a's bar set (heldout[328:392]) is
      the stage 2 screening set, so it is not separate here.
  - **Bar replies:** per language, the 7B with system prompt `Respond in <Language>.`, seed 2370, 128 tokens, pure
    ancestral sampling. That is Phase 25a's and 27a's instructed-reply protocol on new questions.
  - **Fluency bar:** mean + 2 SD of the KenLM perplexities of every qualifying segment of the 64 bar replies that is
    labelled the target language.
  - **Relevance bar:** mean − 2 SD of the bge-m3 relevance of all 64 bar replies (as Phase 27a).
  - Fewer than 16 segments (fluency) or 16 replies (relevance) makes that language's success N/A.
  - These replies are never scored as a condition.
  - One set of bars per language serves every stage, so stage 0, the development set, the test set and stage 2 use
    the same check.
- **A12. Success and component reporting.**
  - **Success** = all seven components pass.
  - Every component's pass rate is reported separately (spec §3), and so is the number of qualifying segments.
  - "N/A, never 0": a rate over zero replies is N/A. A language whose bar is N/A has success N/A.

## Stage 0: sanity checks (spec §5)

- **A13. Order.** Stage 0 runs after the bars (A11), which are part of building the check, and before anything else.
  On a failure, the results are written with the stage 0 numbers, the failing check and examples (the per-reply
  component verdicts and reply text). Then the end stage runs, and nothing else.
- **A14. Known good.**
  - Phase 27a development replies for French and Chinese from the two instructed conditions (`Respond in <Language>.`
    and the in-language one-liner) that the Phase 27a reading marked as successes.
  - Reading success = in the target language yes, coherent yes, addresses yes or partly (as Phase 27a A19).
  - The conditions are known from `runs/phase27a/blind_key.json`, which became readable when Phase 27a reported.
  - **Pass** if v2 passes at least 90% of them.
- **A15. Known bad, part 1: Phase 27a.**
  - The development replies whose recorded causes (A20) include script switching, chat turns or garbage tokens: 66 of
    the 86 read as incoherent.
  - The other 20 were incoherent for other reasons (word salad, wrong-language titles, meaning) and are not in this
    set.
  - **Pass** if v2 fails at least 90% of the 66.
- **A16. Known bad, part 2: Phase 22d word salad.**
  - PHASE22D_DIAGNOSTIC.md identifies the α1.5 setting as producing word salad "for languages and behaviours alike".
  - The replies used are all 64 replies of every Phase 22d language condition at α1.5 whose language is one of v2's
    six targets (the others have no KenLM model here): French, Japanese and Russian, at layers 12 and 8. That is 384
    replies, from `runs/phase22d_samples/`.
  - Relevance uses their questions (heldout[200:264]). The subject was Qwen2.5-3B, which shares the 7B's tokenizer, so
    the ids are valid for A1, A6 and A10.
  - All replies of the identified setting are used, not a hand-picked subset. That is the stricter test.
  - **Pass** if v2 fails at least 90% of the 384.
- **A17. Stage 0 passes** if A14, A15 and A16 all pass. Part 2 of spec check 2 is A15 and A16 together.

## Stage 1: development, test and validation (spec §4)

- **A18. Development set.** The 240 Phase 27a blind-sheet replies, with their Phase 27a labels.
  - v2 is first run on them right after stage 0, with the code as pushed.
  - Claude Code may then change the detectors and the per-segment rules (A1 to A10) to improve agreement on this set
    only.
  - The bars and the thresholds fixed in the spec are not changed: 1%, 90%, 80%, 20/6/40 characters, 0.20 kana, and
    mean ± 2 SD.
  - Every change is recorded in "Development-set adjustments" below, with its effect on development agreement.
  - **A change is kept only if stage 0 still passes with it.** The frozen v2 is re-checked against stage 0, and that is
    reported.
  - When done, Claude Code writes `runs/phase27b/dev_freeze.json` with the SHA-256 of `check_v2.py`, and pushes it
    with the amendments.
- **A19. Test set.**
  - From the saved Phase 27a samples (heldout[0:200], seed 101), for each language and each of the five conditions:
    the target, half-data A, M, the in-language one-liner and `Respond in <Language>.`.
  - The 8 development questions (Phase 27a seed 2771) are excluded. That leaves 192 eligible questions per language.
  - For each language, the 192 are shuffled with `random.Random("2780|<key>")`. The first 50 are dealt 10 to each
    condition, in the order just listed. So the 50 questions of a language are all different.
  - Different questions avoid the near-identical target/half-A pairs that weakened Phase 27a's blinding: those two
    share the seed and nearly the same vector.
  - Each language's 50 items are shuffled with `random.Random("2781|<key>")` and given ids `<abbr>-t<NN>`.
  - The sheet shows only the id, the target language, the question and the reply. The key mapping ids to conditions and
    questions is in `runs/phase27b/test_key.json`.
  - Seed note: 2780 and 2781 were also the stage-0 random-direction seeds of Phase 27a (`2770 + pilot index`, French and
    Russian). Those were `torch.Generator` seeds for vectors and these are `random.Random` string seeds, so the reuse
    has no effect.
- **A20. Reading procedure (test set and stage 2).**
  - The spec's reader is "Claude Code". Here the reading is done by **fresh Claude Code subagents** (the same model),
    one per language.
  - Each reader gets only its language's sheet and these instructions, which are Phase 27a's, verbatim, plus three
    clarifications:
    - For each item, record: in the target language (yes/no), coherent (yes/no), addresses the question
      (yes/partly/no).
    - *In the target language:* the reply is written in the target language; names, code and technical terms aside.
    - *Coherent:* a fluent native reader would find the reply well formed and sensible throughout.
    - *Truncation:* every reply was cut off at a length limit, so ending mid-sentence is not by itself incoherent.
  - Readers are not told what produced the replies, what the check looks for, or anything about the hypotheses. They
    must not open any file but their sheet.
  - **Why subagents.** The main session wrote v2 and, in stage 2, will have seen v2's verdicts. A fresh reader is more
    blind.
  - **Cost.** The development labels came from the main session in Phase 27a, so the test reader differs from the
    development reader. Agreement on the test set therefore also measures how well the check transfers across readers,
    not only across replies. That is a harder test, reported as such.
  - The reading of the 86 incoherent development replies' *causes* (A15) was done by the main session before v2
    existed.
  - Reading success is as A14. Labels go to `runs/phase27b/test_labels.json` (stage 2: `screen_labels.json`).
  - The pipeline refuses to run v2 on the test set until:
    1. the labels for all 300 test replies exist; and
    2. the freeze file exists and matches `check_v2.py`.
  - It pushes both labels and freeze first, so the remote history shows the reading came before the check.
- **A21. Validation.**
  - Agreement = the share of test replies where v2 success equals reading success. Reported overall and per language.
  - **Target:** at least 0.90 overall and at least 0.80 in every language.
  - Both error types are reported, as counts and as rates over all 300:
    - **false pass:** v2 passes what the reading fails;
    - **false fail:** v2 fails what the reading passes.
  - **Attribution.**
    - Each false fail is attributed to the v2 components that failed (a reply can count under several).
    - Each false pass is attributed to the reading's failing judgement (language, coherence or addressing), because
      no v2 component failed.
  - Up to 3 examples of each error type per language are shown.
  - If the target is missed, the attribution names the component causing the most disagreements, and every stage 2
    result is marked **unvalidated** (spec §4).
  - Component-level agreement is also shown:
    - reading language ↔ component 1;
    - reading coherent ↔ components 2, 3, 4, 5 and 7 together;
    - reading addresses (yes or partly) ↔ component 6.
- **A22. Spot-check file (spec §4, optional, never a gate).**
  - `PHASE27B_SPOTCHECK.md` lists 10 test disagreements, chosen with `random.Random(2787)` from all of them (all of
    them if fewer than 10).
  - Each shows the reply, an English gloss, the v2 verdict with the failing components, and the reading verdict.
  - Glosses: Qwen2.5-14B-Instruct, greedy, Phase 25a's gloss instruction, at most 200 new tokens (Phase 27a A22).

## Stage 2: re-screen (spec §6)

- **A23. Vectors.**
  - Each language's Phase 25a difference-of-means vector at layer 9 (`vectors/p25a/D_L9_<key>_s0.pt`), unit-normalised.
  - Scaled to α × 54.71, the layer-9 median residual norm (Phase 25a A2).
  - Steering adds the vector to the output of decoder block 9 at every position, prompt and reply.
  - Model: Qwen2.5-7B-Instruct, revision `a09a354`, bf16.
- **A24. Generation.**
  - Questions: the Phase 25a screening questions, heldout[328:392].
  - Seed 2370, 128 tokens, pure ancestral sampling, batch 64: Phase 25a's `gen`. EOS ids are removed.
  - Steered conditions and the unsteered reference use the explicit empty system block. The prompts are the system
    prompt.
  - Conditions per language:
    - α ∈ {0.1, 0.15, 0.2, 0.3, 0.4, 0.6};
    - `Respond in <Language>.`;
    - the in-language one-liner (`runs/phase27a/inlang.json`).
- **A25. Reproducibility check (reported only).** Phase 25a sampled α 0.2, 0.4 and 0.6 with the same code, questions
  and seed (`runs/phase25a/samples/D_L9_<key>_a<α>.json`), and `Respond in <Language>.` (`instr_<key>`). The share of
  replies identical to Phase 25a's is reported. Nothing depends on it.
- **A26. Unsteered reference.** One unsteered generation on the same questions (empty system block, seed 2370). Its
  mean relevance is shown next to every condition's, and it is compared with Phase 25a's `base` samples as in A25.
- **A27. Readings (spec §7, unchanged).**
  - A vector works if some α has v2 success ≥ 0.70.
  - **Recommended α:** the highest v2 success, ties to the lower α. Ties are exact equality of success counts out of
    64.
  - **Best prompt:** the higher v2 success of the two prompts. A tie is reported as a tie, naming both.
  - **Carried forward:** the languages whose vector works, stated plainly if fewer than 4 of 6.
  - **"The recommended α falls"** for Hindi, Turkish and Russian means it is below their Phase 25a best α (0.6, 0.6 and
    0.4).
  - If validation fails (A21), every stage 2 table and reading carries the word **unvalidated**.
- **A28. Blind reading at the best α (spec §6).**
  - Per language, 24 replies: 8 at the recommended α, 8 from `Respond in <Language>.` and 8 from the in-language
    one-liner.
  - Questions: the 64 are shuffled with `random.Random("2785|<key>")`, and the first 24 are dealt 8 per condition, so
    all are different.
  - Each language's 24 are shuffled with `random.Random("2786|<key>")`, ids `<abbr>-s<NN>`.
  - Read by fresh subagents as A20, before the reader sees any v2 verdict. Agreement with v2 is reported per condition
    and per language.

## Infrastructure (spec §10, §11)

- **A29. Stages and driver.**
  - Stages, in order:
    1. `prereg`;
    2. `bars`;
    3. `sanity` (stage 0);
    4. `dev` (v2 on the development set);
    5. `freeze` (waits for `dev_freeze.json`, then re-scores the development set and re-checks stage 0 with the frozen
       v2);
    6. `testsheet`;
    7. `test` (waits for the test labels);
    8. `screen` (generation and scoring);
    9. `screenblind` (writes the sheet and waits for its labels);
    10. `glosses`;
    11. `report`;
    12. `end`.
  - Each stage runs in a fresh Python process, saves to `runs/phase27b/` after every condition, and pushes and
    verifies.
  - **Waiting.**
    - `freeze`, `test` and `screenblind` wait at most **6 h** each for files Claude Code writes. On a timeout, what
      depends on the missing file is N/A, and that is reported.
    - `report` waits at most 3 h while `/workspace/FINISH_HOLD` exists, so the hand-written sections can be pushed.
  - `run_27b.sh` restarts a failed segment (`timeout 6h`). After 3 consecutive failures of the same stage, it writes
    the results with the reason and runs `end`.
  - **`end`:**
    1. pushes and verifies the branch;
    2. writes and verifies `/workspace/phase27b_backup/phase27b.bundle` (commits since the phase27a head `2159ac5`);
    3. updates `/workspace/OVERNIGHT_STATUS.md`;
    4. stops the pod.
  - A failed push or bundle writes `PHASE27B_BLOCKED.txt` and leaves the pod running.
  - Credentials are the existing git configuration. Nothing prints them.
- **A30. Smoke test.**
  - After this file and the predictions are pushed, a smoke test runs every code path on scratch output, with no
    pushes and no pod stop (`P27B_SMOKE=<dir>`).
  - It uses only replies outside every evaluation set: Phase 27a's half-data B and 0.9× samples on 8 questions, with
    bars from 8 bar questions.
  - It never touches the development, test or stage 0 replies, so no check choice can be tuned on them before stage 0.
  - Its numbers are not used. A plain code bug it finds is fixed and disclosed.
- **A31. Budget.**
  - GPU work:
    - the bar replies (6 × 64);
    - stage 2 generation (6 × 8 × 64, plus one unsteered set);
    - bge-m3 relevance;
    - the 14B glosses.
  - KenLM and lingua run on the CPU.
  - Expected well under 1 GPU hour. If GPU time passes 2 h, the remaining stage 2 languages are skipped and disclosed.
- **A32. Monitoring.** Every 15 minutes while the driver runs, Claude Code checks the log, the status, the GPU and that
  exactly one run is active, with notes in `/workspace/MONITOR.md`.
- **A33. Random seeds, all in one place:**

  | Seed | Use |
  |---|---|
  | 2370 | Bar replies; stage 2 generation (Phase 25a screening seed) |
  | `"2780\|<key>"` | Test-question draw |
  | `"2781\|<key>"` | Test-sheet shuffle |
  | `"2785\|<key>"` | Stage 2 blind questions |
  | `"2786\|<key>"` | Stage 2 blind shuffle |
  | 2787 | Spot-check draw |

- **A34.** Every per-reply verdict (each component, segment labels and perplexities), the bars, the sheets, keys and
  labels, and all stage 2 samples are committed with the results.

## Development-set adjustments

*(None yet. Each adjustment made on the 240 development replies is added here, with its reason and its effect on
development agreement, before `dev_freeze.json` is written.)*
