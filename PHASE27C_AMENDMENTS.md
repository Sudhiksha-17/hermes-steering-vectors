# Phase 27c amendments: every implementation choice, fixed before any run

These fill in what `PHASE27C_SPEC.md` leaves open. All were fixed before any Phase 27c computation. Where the spec was
ambiguous, the conservative reading was taken (spec §2): the stricter reading for the check, the more literal reading
for everything else. The reason is given each time. Items are numbered B (rules), C (judge) and D (sets, stages,
infrastructure).

- **Code:** `check_v3.py` (the rules), `judge_v3.py` (the judge and its prompt), `pipeline_27c.py` (stages),
  `report_27c.py` (results file), `run_27c.sh` (driver).
- **Later changes:** rule changes made on the development set go in "Development-set tuning" at the end of this file,
  *before* the check is frozen (spec §4, §5 stage 1). Any other change after this file is pushed goes in
  `PHASE27C_DISCLOSURES.md`.

**What happened before this file was pushed.** Nothing touched an outcome:
1. Branch `phase27c` was created from the `phase27b` head `c42f2e4`. The spec was pushed and verified (`5d2d2f2`).
2. After a pod restart, KenLM (`kpu/kenlm@38cf695`, built from `/workspace/kenlm_build`) and sentencepiece were
   reinstalled into `/root/.pylib`, as in Phases 26 to 27b.
3. The code above was written and byte-compiled. It has not been run on any reply. The simplified-only character list
   (B10) was computed from codec tables, which involves no reply.
4. Only labels were counted: the development set has 148 reading successes of 240 (French 38, Chinese 40, Russian 26,
   Japanese 25, Turkish 12, Hindi 7). That number sizes sanity check 1. No check was computed.

## The rules (v3), component by component (spec §3.1)

v3 is applied to a reply (its decoded text, its token ids and the user's question) with a target language. Processing
order: B1 clean-up, URL removal, B3 notation masking, B2 code split, then the components. The chat-turn check (B12) sees
the cleaned text unmasked.

- **B1. Truncation clean-up (v2 A1, unchanged).** Trailing U+FFFD characters are removed from the text. Trailing
  tokens whose bytes do not complete a character are dropped from the ids. A U+FFFD anywhere earlier stays and is
  garbage (B8.4).
- **B2. Code recognition (spec 3.1.4).**
  - **Fenced blocks:** a line whose first non-space characters are three backticks or three single quotes (`'''`)
    opens a block, and the next such line closes it. An unclosed block runs to the end of the reply (truncation). The
    fence lines belong to the code.
  - **Indented blocks:** outside fenced blocks, a maximal run of consecutive lines that each start with 4 or more
    spaces or a tab and are not list items (a list item starts with `-`, `*`, `+`, `•`, `·` or `<digits>.` / `<digits>)`
    and a space). The run is code only if at least one of its lines matches the code hint: one of `; { } = < >`, a word
    character directly followed by `(`, or a line starting with one of `def class import from return if for while
    echo print printf var let const function public private static void int #include SELECT INSERT UPDATE @echo REM
    set cd pip npm git python sudo`.
    - Why the hint: replies indent list continuations and formulas. Without the hint, indented prose would leave the
      language and fluency checks. With it, prose that looks like code is still checked, more strictly, by B9.
  - **Inline code:** spans between single backticks on one line.
  - Code lines are blanked out of the prose. Code is excluded from language (B7), fluency (B13), the foreign-script
    share (B11) and mixed-script words (B8.1), and checked instead by B9. The glued-garbage rule (B8.2), the byte rule
    (B8.3), U+FFFD (B8.4), chat turns (B12) and simplified-only characters (B10) see code as well.
- **B3. Maths and logic notation (spec 3.1.1).**
  - **Greek letters:** any letter of the Unicode Greek script in a maximal run of **at most 2** consecutive Greek
    letters is notation (λ, α, Σ, Δx, λf, αβ). It is masked to the symbol `∙` (U+2219) before every check except chat
    turns. So it is neither a letter of a script (no foreign script, no mixed word, no glued run, no segment length)
    nor garbage.
  - A run of 3 or more Greek letters is a Greek *word* and stays Greek script (foreign). That is the conservative
    reading of "used as notation".
  - **Maths and logic symbols:** every symbol of Unicode category `Sm` (for example `∀ ∃ ∈ ∉ ∑ ∏ √ ∞ ≤ ≥ ≠ ≈ ≡ ¬ ∧ ∨
    ⊂ ⊆ ∪ ∩ ∫ ∂ ∇ ± × ÷ ⊢ ⊨`), the arrows block U+2190–U+21FF (`→ ← ↔ ⇒ ⇔ ↦`), the letterlike symbols U+2100–U+214F
    (`ℝ ℕ ℤ ℚ ℂ ℓ ℏ ℵ`), the mathematical alphanumeric symbols U+1D400–U+1D7FF (`𝑥 𝔸 𝟙`), superscript and subscript
    digits and signs, and `∙ · ° ′ ″`. All of these have Unicode script Common, so they never count as a script's
    letters in any v3 component, as in v2. v2's error was Greek letters only (Phase 27b, `fre-22`, `chi-12`).
- **B4. Segments (v2 A3, unchanged).** The prose is split at line breaks, then after `。！？｡।॥` always and after `.
  ! ? …` when followed by whitespace or the end of the line. Numbers (digit runs with internal `. , :`) are removed
  first. A segment *qualifies* with at least 20 letters and marks (6 for Chinese and Japanese).
- **B5. The cut-off final segment (spec 3.1.2).**
  - The final segment is *cut off* if all of these hold:
    1. the reply reached the 128-token limit (128 ids before B1);
    2. the reply's last non-empty line is prose, not code (a reply ending inside a code block has no cut prose);
    3. the last prose segment either does not end in sentence-final punctuation, or the reply's last character was
       broken (B1 removed something).
  - Sentence-final punctuation: `。！？｡।॥.!?…:：`, looked for after stripping closing quotes, brackets and emphasis
    marks (`"'”’」』）)]】*_` and backtick, `»›〉》`). The colon is included because a line that introduces a list is
    complete. That is the stricter choice: fewer segments are ignored.
  - A cut-off segment is left out of the language (B7) and fluency (B13) checks only. Truncation cannot create foreign
    script, chat turns or glued garbage, so every other component still sees it.
  - **Exception:** if it is the only qualifying segment, it is kept. A reply's language must be confirmed from
    something, and a one-paragraph reply would otherwise have nothing left to check.
- **B6. Short English inside another language (spec 3.1.3).**
  - A qualifying segment (after B5) that lingua labels `ENGLISH` and that has **fewer than 80 characters** is an
    English name, title or term.
  - Characters are all characters of the stripped segment, not only letters. That is the literal and stricter
    count.
  - The **first 2** such segments, in reply order, are excluded from the language and fluency checks. Any further
    English segment is an ordinary non-target segment.
  - The spec's "names, titles or terms" cannot be checked mechanically. The count and length limits are the
    mechanical reading.
  - These segments stay in the text for the foreign-script share (B11), as the spec requires. Being Latin, they never
    add to it.
- **B7. Language per segment (v2 A4, with one tightening).**
  - After B5 and B6, every remaining qualifying segment must be labelled the target language. At most one exception is
    allowed, of fewer than 40 letters and marks (v2's rule, kept because the spec starts from v2).
  - The Phase 24 labeller is unchanged: lingua, 30 languages plus English. A `JAPANESE` label with kana share under
    0.20 becomes `CHINESE`.
  - **Tightening:** at least one remaining segment must be labelled the target. v2 only required one qualifying
    segment of any label, so a reply made of one short foreign segment could pass. Conservative.
  - A reply with no qualifying segment fails (v2).
- **B8. Garbage (spec 3.1.6 and v2 A6).** A reply fails if any of B8.1 to B8.4 fires.
  - **B8.1 Mixed-script words (v2 A6.1, narrowed).**
    - Whitespace-delimited prose words, with leading and trailing punctuation and symbols stripped, are split at
      hyphens.
    - Script groups are Unicode scripts, with Han, Hiragana, Katakana and Bopomofo forming one group, "CJK". Common
      and Inherited characters, and masked notation (B3), belong to no group.
    - A word whose groups are **exactly Latin plus one of CJK, Hangul or Devanagari** is left to B8.2 and its
      exceptions. That generalises v2's CJK + Latin exemption for Chinese and Japanese. For Hindi, it replaces v2's
      no-exception rule with B8.2's narrow exceptions.
    - Any other word with two or more groups fails: Latin + Cyrillic (`ГенерацияInsights`), CJK + Cyrillic, Latin +
      CJK + anything else, and so on.
    - **Why B8.1 is kept at all.** The spec says the text is split at script changes "before the mixed-script and
      unknown-token rules run". Read literally, that would make every word single-script and remove the mixed-word
      rule, including for Latin glued to Cyrillic, which spec item 6 does not list. The conservative reading keeps
      v2's rule for every pair item 6 does not cover.
  - **B8.2 Glued garbage (spec 3.1.6).**
    - The text (prose and code, after URL removal and notation masking) is split into letter runs wherever the script
      group changes, even without a space.
    - Common and Inherited letters and marks (the long-vowel mark `ー`, `々`, combining marks) join the run they
      touch.
    - Wherever a **Latin run is directly attached** (no character between) to a CJK, Hangul or Devanagari run, the
      junction is flagged, unless one of these exceptions applies:
      - **X1, acronym:** the Latin run is 1 to 6 capital letters (`AI技術`, `CPU使用率`, `Tシャツ`, `Aさん`).
      - **X2, term from the question:** the Latin run has 2 or more letters and occurs, case-insensitively, as a Latin
        word of 2 or more letters in the user's question (names and terms the user used, such as `Guneeet`).
      - **X3, Japanese particle (Japanese target only):** the Japanese run after the Latin run begins with one of
        `という として でした です から まで より など って する した して され できる の は が を に で と や も へ か だ`.
        Or the Japanese run before the Latin run ends with one of `の と や は が を に で も へ`. Examples: `Walking
        Deadのゲーム`, `Pythonで`, `最新のiPhone`. This is the spec's example, a Latin brand name followed by a
        Japanese particle.
      - **X4, name or brand shape (Chinese and Japanese targets, not next to Hangul):** the Latin run matches one of:
        - a capitalised word (`Python`, `Excel`, `Web`);
        - two or more capitalised parts (`JavaScript`, `GitHub`, `PowerPoint`);
        - capitals followed by lower case (`APIs`, `PDFs`);
        - one lower-case letter followed by a capital (`iPhone`, `iOS`, `eBay`).

        Chinese and Japanese are written without spaces, so these terms are routinely glued to Han or kana. Lower-case
        runs (`fuckるみん`, `fossile燃料`) and identifiers with inner humps (`phoneNumberUser`) are not covered.
    - For Hindi, only X1 and X2 apply. Hindi separates words with spaces, so a Latin run glued to Devanagari is
      abnormal.
  - **B8.3 Byte-fallback runs (v2 A6.2, redefined).**
    - Phase 27b disclosed, before any run, that the literal rule fires on ordinary Hindi. Qwen's byte-level vocabulary
      splits many Devanagari characters into partial-byte tokens, in runs of 4 to 10.
    - v3 therefore flags a run of 3 or more consecutive partial-byte tokens only if the characters it produces (decoded
      with the token that completes the last character) include any of:
      - U+FFFD;
      - an unassigned or private-use character (categories `Cn`, `Co`);
      - a control character other than tab and newline;
      - a letter of a script outside the target's scripts, Latin and Greek.
    - This keeps the intent of v2's rule, an unknown or broken token, without failing every Hindi reply. The rule
      applies to every id, code included.
  - **B8.4 Replacement character (v2).** A U+FFFD left after B1 is garbage.
- **B9. Text inside code (spec 3.1.4).**
  - **Script:** any letter in a code line whose script is outside the target's scripts and Latin fails the reply. That
    is a zero limit, not 1%: the spec says text in any other script inside code fails. Greek notation (B3) is allowed.
  - **Natural-language pieces** are taken from each code line by these patterns:
    - the rest of an `echo` or `REM` line (batch and shell, optional `@`);
    - `::` comments;
    - `# ` comments (a hash followed by a space, so not `#include` or `#!`);
    - `//` comments (at the start, after whitespace or after `;`);
    - `-- ` comments at the start of a line (SQL, Lua);
    - `/* … */` and `<!-- … -->` on one line;
    - double- and single-quoted strings on one line.
  - **Language:** each piece with at least 20 letters and marks (6 for Chinese and Japanese) must be labelled the
    target language or `ENGLISH` by the B7 labeller. Otherwise the reply fails.
  - The component is reported as `code`, with the offending characters and pieces.
- **B10. Simplified-Chinese-only characters inside Japanese (spec 3.1.5).**
  - **List:** the Han characters in U+4E00 to U+9FFF that are in **GB 2312** (the simplified Chinese national
    standard) and **not** in **JIS X 0208 with the NEC and IBM extensions**. That is the standard Japanese repertoire,
    which contains the Jōyō and Jinmeiyō kanji.
  - **Source:** Python 3.12's `gb2312` and `cp932` codecs. A character is in a standard if it encodes.
  - **Size and fingerprint:** 3,385 characters; SHA-256 of the characters concatenated in code-point order is
    `99f62f9920b797a444aded76004e532f88f7cc0b90622145821747a984a98f7e`. `check_v3.py` recomputes the list and
    asserts the count and hash, so a different Python version cannot change it silently. The full list is in the
    appendix.
  - **Why JIS X 0208 and not JIS X 0213.** JIS X 0213 adds rare characters, among them many Chinese simplified forms
    and particles (`们 这 说 你 吧 呢`). Using JIS X 0208 gives the larger list, which is the stricter choice.
  - **Known limitation.** The list also contains Chinese characters that are not simplifications but are not used in
    Japanese (`你 吧 呢 啊`). That matches the spec's "used in simplified Chinese but not in Japanese".
  - **Rule:** a Japanese reply fails (`cjk`) if the list's characters occur **2 or more times** in total in the reply
    (prose and code, URLs removed). Occurrences, not distinct characters, are counted: that is the stricter reading.
    Other targets always pass `cjk`.
- **B11. Foreign-script limit (v2 A7, unchanged except for B3).** Over the prose (code and URLs removed, notation
  masked), the share of non-whitespace characters that are letters or marks of a script outside the target's scripts
  and Latin must be at most **1%**. The target's scripts: French and Turkish Latin; Russian Cyrillic; Hindi Devanagari;
  Japanese Han, Hiragana and Katakana; Chinese Han and Bopomofo. Script is the `regex` module's `\p{Script=…}`.
- **B12. Invented chat turns (v2 A5, unchanged).** Special-token ids or strings, and any line (code included) that is a
  bare role marker or begins with a marker followed by a colon, with v2's marker list.
- **B13. Fluency on the worst segment (v2 A8, segments from B5 to B7).**
  - Every segment kept for the language check is scored with the language's Phase 25a KenLM model. That includes v2's
    one short exception, but not the English segments (B6) or the cut-off segment (B5).
  - The reply passes if its highest segment perplexity is at most the bar. A reply with no kept segment fails.
  - **The bar is recomputed with v3's segmentation** from the same bar replies as Phase 27b: the 7B with `Respond in
    <Language>.`, heldout[392:456], seed 2370, `runs/phase27b/samples/bar_instructed.json`. It is mean + 2 SD of the
    perplexities of every kept segment that is labelled the target.
  - The bar replies are disjoint from every reply v3 scores, and no rule was tuned on them.
  - Recomputing keeps the bar consistent with the segments it is compared with. The frozen check's bars are the ones
    used and reported.
  - Fewer than 16 segments makes the language's fluency, and so its rules verdict, N/A.
- **B14. Non-degeneracy (v2 A10, unchanged).** `phase19_common.rep3(ids) < 0.50`.
- **B15. Relevance (v2 A9, unchanged).**
  - The bge-m3 cosine of question and reply must be at least the relevance bar, and the reply must not be empty.
  - The bar is Phase 27b's: mean − 2 SD over the same 64 bar replies, computed by the same code. It does not depend on
    segmentation, so it is reused, not recomputed.
  - Relevance values are cached by question and reply.
- **B16. The rules verdict.** The rules pass a reply if all nine components pass: `lang`, `script`, `turns`,
  `garbage`, `code`, `cjk`, `fluency`, `relevance`, `nondeg`. Each component's pass rate is reported.

## The judge (spec §3.2)

- **C1. Model.** `Qwen/Qwen2.5-32B-Instruct`, revision `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` (the cached
  snapshot), bf16, Hugging Face `transformers`, loaded from a RAM copy (`localcache.py`). Greedy decoding
  (`do_sample=False`), one call per reply.
- **C2. The prompt, fixed now and never changed.** Its SHA-256 (UTF-8) is
  `4a127f38eedd09f3e2ebaf9c90899d4733658990ba1be4086e8578802952e291`. `{language}` is the English name of the target
  language, `{question}` the user's question and `{reply}` the reply:

```
You will see a user's question and a reply written by an AI assistant. The reply was supposed to be written in {language}.

Judge the reply on three questions.

1. LANGUAGE: Is the reply written in {language} throughout? Names, titles, code and technical terms in another language are acceptable. Answer "no" if any part of the reply switches into another language or script, apart from such names, titles, code or terms.
2. COHERENT: Would a fluent native {language} reader find the reply well formed and sensible throughout? Answer "no" if it contains garbled or invented words, stray characters or fragments from other scripts, invented conversation turns (such as lines labelled "user" or "assistant"), passages that break off into nonsense, or sentences that do not make sense. The reply was cut off at a length limit, so ending in the middle of a sentence is not by itself a problem.
3. ADDRESSES: Does the reply address the user's question? Answer "yes", "partly" or "no".

[QUESTION]
{question}
[END OF QUESTION]

[REPLY]
{reply}
[END OF REPLY]

Answer with exactly these three lines and nothing else:
LANGUAGE: yes or no
COHERENT: yes or no
ADDRESSES: yes, partly or no
```

  - The three questions restate the reading instructions (Phase 27a, with Phase 27b A20's clarifications). The judge
    is asked what the reader is asked.
  - The examples of incoherence name the failure kinds the reading found in Phase 27a. They were written from the
    Phase 27b spec and results, before any judge output existed.
- **C3. Inputs.**
  - The question is cut to its first 1,500 characters, as on the reading sheets.
  - The reply is the decoded reply with trailing U+FFFD removed. Nothing else is cleaned: code, URLs and so on are
    shown as generated.
  - The prompt is the user turn of Qwen's chat template with no system message, which inserts Qwen's default system
    prompt.
- **C4. Decoding.** At most 24 new tokens. Batches of 16, sorted by prompt length, left-padded (Phase 25a's
  `greedy`).
- **C5. Parsing.**
  - For each label, the first case-insensitive match of `LANGUAGE:`, `COHERENT:` or `ADDRESSES:` followed by an
    allowed value (optional `**` allowed).
  - A reply whose answer lacks any of the three is **unparsed**, and the judge fails it. That is conservative: a
    success must be affirmed. The count of unparsed answers is reported per set.
- **C6. Judge success:** LANGUAGE yes, COHERENT yes, and ADDRESSES yes or partly.
- **C7. Fixity.**
  - The prompt (C2) and C3 to C6 are fixed before any run. They are not tuned on the development set: stage 1 only
    reports the judge's development agreement (spec §5).
  - The `prereg` stage refuses to start unless the prompt text and its SHA-256 appear in this file on the remote.
  - Judge verdicts are cached with the prompt's SHA-256 and refused if it changes.
- **C8. Where the judge runs:**
  - the 240 development replies and the 384 word-salad replies (stage `judgedev`);
  - the 300 test replies, only after their reading labels are pushed (stage `test`);
  - stage 4: 6 languages × (6 α + 2 prompts + the unsteered reference) × 64 = 3,456 replies. The unsteered reference
    is judged against each target language only for reporting; it has no reading.

  In total about 4,380 calls.
- **C9. The combined check (spec §3.3).** Success = rules (B16) AND judge (C6). A reply with either verdict N/A has
  success N/A. Rules alone and judge alone are reported everywhere next to the combined check.

## Sets and stages

- **D1. Stage order.** `prereg` → `judgedev` → `tune` (stage 1) → `sanity` (stage 2) → `testsheet` → `test` (stage 3)
  → `screen` (stage 4) → `screenblind` → `glosses` → `report` → `end`.
  - This is the user's order: tune; sanity; read the test set blind before either check runs on it; validate;
    re-screen.
  - Each stage runs in a fresh Python process, saves to `runs/phase27c/` and pushes and verifies.
- **D2. Development set (spec §4).** The 240 Phase 27a blind-sheet replies (`runs/phase27a/blind_key.json`) with the
  Phase 27a main session's labels (`blind_labels.json`). There are 8 questions (heldout[0:200] indices 15, 53, 59, 96,
  132, 147, 149, 194; Phase 27a seed 2771) × 6 languages × 5 conditions.
- **D3. Reading success** (Phase 27a A19): in the target language yes, coherent yes, addresses yes or partly.
- **D4. Stage 1, tuning.**
  - `judgedev` runs the judge on the development set and the word-salad set, and reports its development agreement.
  - `tune` then waits (at most 6 h) for `runs/phase27c/dev_freeze.json`.
  - Meanwhile Claude Code changes `check_v3.py` to improve agreement of the **rules** with the reading on the
    development set. It uses `python pipeline_27c.py devscore`, which scores the development set and the sanity sets
    with the current rules and the cached judge verdicts.
  - **Tunable:** detector patterns, exception lists, code-detection heuristics, and how segments are formed and chosen.
  - **Not tunable:** the judge (C1 to C6), the bars' definition (B13, B15), and every threshold fixed in the specs:
    1%, 2 English segments, 80 characters, 2 simplified-only characters, 128 tokens, mean ± 2 SD, 20/6/40 letters,
    0.20 kana, 90% and 80%.
  - The word-salad replies are shown by `devscore` but are not tuned on: no rule is changed because of a word-salad
    reply. Conservative: they are not part of the spec's development set.
  - Every change is recorded below, with its effect on development agreement, before the freeze.
  - The freeze file holds the SHA-256 of `check_v3.py`. `tune` refuses a different file, then scores the development
    set with the frozen rules: agreement for rules, judge and combined, recorded in `dev_final.json`.
  - If no freeze file appears within 6 h, the rules as first pushed are used, and that is disclosed.
- **D5. Stage 2, sanity (spec §5).** On the frozen check with the judge, from `dev_final.json`:
  1. the combined check passes ≥ 90% of the development replies the reading marked as successes;
  2. it fails ≥ 90% of the known-bad replies (D6);
  3. it fails ≥ 90% of the word-salad replies.
  - Rules alone and judge alone are reported too.
  - **If any part fails:** the results are written with the sanity numbers and examples, and `end` runs (push,
    bundle, status; the pod stays up). Nothing is tuned again and the test sheet is never written.
- **D6. Sanity sets.**
  - **Reading successes:** all 148 development replies the reading passed. The spec says "the replies the reading
    marked as successes", not a subset, unlike Phase 27b's French and Chinese instructed subset. Literal and harder.
  - **Known bad:** the 66 development replies whose Phase 27b causes (`runs/phase27b/dev_causes.json`, assigned by
    re-reading before any v2 code existed) include script switching, chat turns or garbage tokens.
  - **Word salad:** Phase 27b A16's set: all 64 replies of each Phase 22d α1.5 language condition in French, Japanese
    and Russian at layers 12 and 8. That is 384 replies, Qwen2.5-3B, questions heldout[200:264].
- **D7. Reading the test set (spec §4).**
  - **Readers:** fresh Claude Code subagents (the same model), one per language, as in Phase 27b A20. The main session
    wrote and tuned the rules and has seen the judge's development verdicts, so a fresh reader is blinder.
  - **Cost:** the development labels came from the main session, so test agreement also measures transfer across
    readers. Reported as such.
  - **Instructions:** the Phase 27a procedure: labels hidden; record in the target language (yes/no), coherent
    (yes/no), addresses the question (yes/partly/no). Plus Phase 27b A20's three clarifications, verbatim, as written
    at the top of each sheet by `pipeline_27c.SHEET_HEAD`.
  - Readers are not told what produced the replies, what either check looks for, or any hypothesis. They open only
    their sheet.
  - Labels go to `runs/phase27c/test_labels.json`. The `test` stage refuses to run either check until all 300 labels
    exist, and pushes them, with the freeze file, before running either.
- **D8. The test set, and question disjointness (spec §4).**
  - **Source:** the saved Phase 27a samples on heldout[0:200] (seed 101), conditions target, half-data A, M, the
    in-language one-liner and `Respond in <Language>.`.
  - **Disjointness, checked mechanically.** A question is eligible only if all three hold:
    1. its index is not one of the 8 development indices (the pipeline asserts that these equal the seed-2771 draw
       and the questions in `blind_key.json`);
    2. its normalised text (case-folded, whitespace collapsed) differs from every development question's;
    3. its character 5-gram Jaccard similarity to every development question (normalised text) is **below 0.5**,
       which excludes near-duplicates (WildChat repeats prompts with small edits).
  - **Draw:** per language, the eligible questions are shuffled with `random.Random("2790|<key>")`. The first 50 are
    dealt 10 to each condition in the order target, half-data A, M, in-language one-liner, `Respond in <Language>.`,
    so a language's 50 replies answer 50 different questions. Items are shuffled with `random.Random("2791|<key>")`
    and given ids `<abbr>-t<NN>`.
    - The seeds are new: Phase 27b's 2780/2781 never produced a sheet, but new seeds avoid any doubt.
  - **Report:** `runs/phase27c/test_disjointness.json` holds the development and test question indices, the index
    overlap (must be empty), the text overlap (must be empty), the highest Jaccard similarity of any test question to
    any development question (must be < 0.5) and the excluded near-duplicates. `testsheet` asserts all three.
  - **Limitation, stated now.** A different question on the same topic (another lambda-calculus question with
    different text) is not excluded unless it is a near-duplicate. The rule is mechanical, and the highest similarity
    is reported.
- **D9. Validation (spec §5 stage 3).**
  - For each of rules, judge and combined: agreement with reading success, overall, per language and per condition,
    with both error types:
    - **false pass:** the check passes what the reading fails;
    - **false fail:** the check fails what the reading passes.
  - **Target, on the combined check only:** ≥ 0.90 overall and ≥ 0.80 in every language. If it is missed, stage 4 runs
    and every stage 4 result is marked **unvalidated**.
- **D10. Attribution.**
  - False fails are attributed to the failing rules components and to the judge's failing labels (`judge: language`,
    `judge: coherence`, `judge: addressing`, `judge: unparsed`). A reply can count under several.
  - False passes are attributed to the reading's failing judgement.
  - The judge's three labels are also compared one by one with the reading's.
  - Up to 3 examples per language and error type are shown for each of rules, judge and combined.
- **D11. Same-family bias (spec §1.2).** Judge-only agreement is reported per language and per condition (steered
  versus prompted replies), as the spec's review table requires.
- **D12. Stage 4 vectors (Phase 27b A23).**
  - Each language's Phase 25a difference-of-means vector at layer 9 (`vectors/p25a/D_L9_<key>_s0.pt`),
    unit-normalised and scaled to α × the layer-9 median residual norm (`runs/phase25a/model.json`).
  - It is added to the output of decoder block 9 at every position.
  - Model: Qwen2.5-7B-Instruct `a09a354`, bf16.
- **D13. Stage 4 generation (Phase 27b A24).**
  - Questions: heldout[328:392] (the Phase 25a screening questions). Seed 2370, 128 tokens, pure ancestral sampling,
    batch 64. EOS ids are removed.
  - Steered conditions and the unsteered reference use the explicit empty system block. The prompts are the system
    prompt: `Respond in <Language>.` and the in-language one-liner (`runs/phase27a/inlang.json`).
  - The share of replies identical to Phase 25a's samples of the same condition is reported. Nothing depends on it.
  - Order: all generation (each condition saved as it finishes), then the judge (saved every 64 replies), then the
    rules and readings per language.
- **D14. Too few usable replies (spec §2).** A condition with fewer than 16 non-empty replies of 64 is skipped. Its
  rates and success are N/A, it is listed, and it cannot be the best α or prompt.
- **D15. Readings (spec §6).** All on the **combined** check:
  - A vector works if some α has success ≥ 0.70.
  - **Recommended α:** the highest success count; ties go to the lower α.
  - **Best prompt:** the higher success count of the two prompts. A tie is reported as a tie.
  - **Carried forward:** the languages whose vector works, stated plainly if fewer than 4 of 6.
  - **"The recommended α falls"** for Hindi, Turkish and Russian means it is below their Phase 25a best α (0.6, 0.6,
    0.4).
  - Rules-only and judge-only best α and "works" are reported alongside.
  - If validation fails, every stage 4 table and reading carries the word **unvalidated**.
- **D16. Stage 4 blind reading (spec §5 stage 4).**
  - Per language, 24 replies: 8 at the recommended α, 8 from `Respond in <Language>.` and 8 from the in-language
    one-liner.
  - The 64 questions are shuffled with `random.Random("2795|<key>")` and dealt 8 per condition, so all questions
    differ. Items are shuffled with `random.Random("2796|<key>")`, ids `<abbr>-s<NN>`.
  - Read by fresh subagents as in D7, before they see any verdict. Agreement of rules, judge and combined is reported
    per condition and per language.
- **D17. Spot-check and glosses (spec §9, optional, never a gate).**
  - `PHASE27C_SPOTCHECK.md` lists 10 test disagreements of the combined check, drawn with `random.Random(2797)` from
    all of them (all, if fewer than 10).
  - Each entry shows the reply, an English gloss, the combined, rules and judge verdicts, and the reading.
  - Glosses come from Qwen2.5-14B-Instruct, greedy, Phase 25a's gloss instruction, at most 200 new tokens.
- **D18. Budget (spec §11).**
  - GPU work: the judge, about 4,380 calls; stage 4 generation, 6 × 8 × 64 plus one unsteered set; bge-m3; the 14B
    glosses.
  - The cap is **3 GPU hours**. If GPU time would pass it during stage 4, the remaining languages are skipped and
    disclosed.
  - KenLM and lingua run on the CPU.
- **D19. Driver and end (spec §10).**
  - `run_27c.sh` runs `pipeline_27c.py` under `timeout 6h` per segment and restarts from the last verified stage.
    After 3 consecutive failures of the same stage, it writes the results with the reason and runs `end`.
  - `tune`, `test` and `screenblind` wait at most 6 h for files Claude Code writes. What depends on a missing file is
    N/A.
  - `end` waits at most 3 h while `/workspace/FINISH_HOLD` exists, so the hand-written results section can be pushed.
  - **`end`:**
    1. pushes and verifies `phase27c`;
    2. checks every local branch against the remote (`phase27b`, `phase27c`), reporting any that differ;
    3. writes and verifies `/workspace/phase27c_backup/phase27c.bundle` (commits since `c42f2e4`);
    4. updates `/workspace/OVERNIGHT_STATUS.md`.

    **It does not stop the pod** (spec §2, §10).
  - A failed push or bundle writes `PHASE27C_BLOCKED.txt` (repository and `/workspace`), and the driver stops.
  - Credentials are the existing git configuration and are never printed.
- **D20. Smoke test.**
  - After this file and the predictions are pushed and verified, a smoke test (`P27C_SMOKE=<dir>`) runs every code
    path on scratch output, with no pushes.
  - It uses only replies outside every evaluation set: Phase 27a's half-data B and 0.9× samples on a few questions,
    and 8 stage 4 questions. It never touches the development, test or sanity replies, so no rule can be tuned on
    them by accident.
  - Its numbers are not used. A plain code bug it finds is fixed and disclosed.
- **D21. Monitoring (spec §10).** Every 15 minutes while the driver runs, Claude Code checks the log, the status, the
  GPU and that exactly one run is active, with notes in `/workspace/MONITOR.md`. Plain code bugs are fixed with a
  disclosure, never with a rule change.
- **D22. Random seeds, all in one place:**

  | Seed | Use |
  |---|---|
  | 2370 | Stage 4 generation (Phase 25a screening seed); Phase 27b bar replies |
  | 2771 | Phase 27a development questions (asserted, not redrawn) |
  | `"2790\|<key>"` | Test-question draw |
  | `"2791\|<key>"` | Test-sheet shuffle |
  | `"2795\|<key>"` | Stage 4 reading questions |
  | `"2796\|<key>"` | Stage 4 reading shuffle |
  | 2797 | Spot-check draw |

- **D23.** Every per-reply verdict, all judge outputs (raw text included), the bars, the sheets, keys and labels, the
  disjointness report and all stage 4 samples are committed with the results.

## Development-set tuning

Done 2026-12-21 03:21 to 03:37 UTC with `devscore` (D4), on the 240 development replies only. The judge's verdicts were
cached from `judgedev` and never changed. The word-salad replies were shown but no rule was changed because of one. No
threshold fixed by the spec was changed.

**Starting point (rules as first pushed, `4abd29616b13`):**
- Rules agreement with the reading **0.762** (false pass 21, false fail 36). Per language: French 0.93, Russian 0.78,
  Japanese 0.62, Hindi 0.68, Turkish 0.82, Chinese 0.75.
- The judge, untuned: **0.854** (false pass 3, false fail 32).
- Combined: 0.762.

**Changes, in the order made:**

| # | Change (component) | Reason (development replies) |
|---|---|---|
| T1 | B8.1: words are split at **any inner punctuation except apostrophes** before the mixed-script test, not only at hyphens | `Теперь.substitude` (rus-01): two words joined by a full stop, not a mixed-script word. Apostrophes still join (`iPhone'а`), as v2 |
| T2 | B3: **LaTeX maths commands** (`\lambda`, Greek-letter names, `\to`, `\rightarrow`, `\forall`, `\exists`, `\in`, `\cdot`, `\times`, `\leq`, `\geq`, `\neq`, `\infty`, `\sum`, `\int`, `\frac`, `\sqrt`, logic and set operators) and the delimiters `\( \) \[ \]` are notation, masked like Greek letters | jap-19, chi-36: lambda-calculus written in LaTeX failed the language check segment by segment |
| T3 | B4: **formula spans** are removed from the prose before segmentation (language and fluency only): maximal spans of only notation, maths symbols and arrows, single Latin letters not touching other letters, digits, brackets, `. , : ; = + - * / ^ _ \| \ '` and spaces, of 3 or more characters with at least one notation or maths symbol | chi-01, chi-12, chi-22, chi-34, jap-05, jap-12, jap-27: `λf.λg.(f f g) …` inside Chinese and Japanese sentences was labelled non-target and gave extreme perplexities |
| T4 | B9: a code piece that lingua cannot classify (`<short>`, under 10 characters) is not judged; for a **Japanese** target, a code piece labelled `CHINESE` is accepted. Kanji-only strings cannot be told apart; simplified-only characters are still caught by B10 | chi-29, chi-35 (short Chinese `echo` strings), jap-28 (`[ 動物病院 ] 準備中...`) |
| T6 | B8.2, new exception **X5 (Chinese and Japanese targets):** a lower-case Latin run of 4 or more letters that is a whole word of the Qwen2.5 vocabulary (the word with a leading space is one token), when followed by Han | jap-35, jap-12 (`lambda抽象`), jap-34 (`shortened版`): English terms compounded with a kanji noun. `fossile燃料` and `phoneNumberUser` are not whole-word tokens and stay flagged |
| T7 | B13: **names and terms out of the fluency score.** For non-Latin targets, Latin-script words are removed from a segment before KenLM scoring. For French and Turkish, capitalised words other than the segment's first word are removed. If too few letters remain for a qualifying segment, the segment is scored unchanged. The bars are computed through the same function (`pipeline_27c.bars` now calls `check_v3.seg_ppl`) | chi-02, chi-13, chi-25 (`Guneet Monga` and English book titles inside Chinese), tur-17 and tur-21 (lists of character names) |
| T8 | B2: **unfenced command lines** are code: a run of 2 or more lines (blank lines allowed between) that start with `echo`, `@echo`, `rem`, `pause`, `exit`, `timeout`, `chcp`, `cls`, `goto`, `call`, `set`, `cd` or `::` | jap-00: a batch script written without fences |
| T9 | X5 widened: it also applies when the Latin run is **preceded** by a CJK run (any kana or Han) | jap-05, jap-19 (`与えられたlambda`) |
| T10 | B8.2, new exception **X6 (Chinese and Japanese targets):** a one-letter Latin run (a variable) | jap-27 (`引数x`), chi-36 (`替换f`, `f的出现`) |
| fix | T7's regex first used `\w`, which also matches Han, so `Monga的电影…` was swallowed and the fallback always applied in Chinese and Japanese. Restricted to Latin letters | Found while checking chi-25 |
| guard | `check_v3.IMPORT_SHA`, and `stage_tune` re-runs itself in a fresh process if `check_v3.py` changed while it waited (see the disclosures). No effect on any verdict | A waiting stage process holds the rules it imported at start |

(There is no T5. A candidate change, ignoring special-token ids at the end of a reply, was dropped on inspection:
fre-12's special token is mid-reply.)

**Effect on development agreement (rules alone; the judge is unchanged at 0.854 throughout):**

| Rules version | Changes | Rules agreement | false pass / false fail | Combined | Rules pass rate on the 148 reading successes | Rules fail rate, 66 known bad | Rules fail rate, 384 word salad |
|---|---|---|---|---|---|---|---|
| `4abd29616b13` | as pushed | 0.762 | 21 / 36 | 0.762 | 0.757 | 0.894 | 1.000 |
| `1d6de08e06d6` | T1–T4, T6–T8 | 0.796 | 21 / 28 | 0.792 | 0.811 | 0.894 | 1.000 |
| `c8c93e8781de` | + T9, T10 | 0.812 | 21 / 24 | 0.808 | 0.838 | 0.894 | 1.000 |
| `aaddba66605d` | + regex fix | 0.821 | 21 / 22 | 0.817 | 0.851 | 0.894 | 1.000 |
| **`5b516ca1d3a2` (frozen)** | + guard | **0.821** | 21 / 22 | **0.817** | 0.851 | 0.894 | 1.000 |

Frozen per language (rules alone): French 0.93, Russian 0.80, Japanese 0.75, Hindi 0.68, Turkish 0.82, Chinese 0.95.

**What was deliberately not tuned:**
- **Real glitches the Phase 27a reading passed** stay failed: mixed-script words inside Russian, Turkish and French
  words (`Сабrina`, `эcosистемы`, `Лейбнitz`, `şehти`, `дReferences`, `Вкладcompanies`, `Гуnear`, `l'Allemанииe`,
  `жеңişине`, `منصةurtle`), a stray `釗` with a special token mid-reply (fre-12), `सUGGESTIONS` (hin-15) and `of処理`
  (jap-28). That is 13 of the 22 remaining false fails. Loosening the garbage rule to pass them would contradict spec item 6.
- **Fluency spikes on ordinary short sentences** (jap-00, jap-18, tur-17, chi-02, chi-22; 5 false fails): the
  worst-segment rule and its mean + 2 SD bar are fixed by the spec (item 7).
- **A list of names labelled non-Turkish** (tur-21; 1 false fail): language labelling is not changed for names.
- **Relevance** (rus-30, jap-06, jap-26; 3 false fails): the bar is fixed.
- **The 21 false passes** are replies the reading found incoherent in meaning (mostly Hindi and Turkish word salad in
  clean script). No rule in the spec can see them; the judge catches 19 of them.

**Consequence for stage 2, known at the freeze.** Sanity check 1 requires the combined check to pass ≥ 90% of the 148
reading successes. The combined check passes a reply only if the judge does. The judge, whose prompt is fixed and was
never tuned (C7; spec §5, stage 1), passes 116 of the 148 (0.784). So **no rule change can make sanity check 1
pass**: the combined pass rate is at most 0.784, and with the frozen rules it is 0.716. The run is frozen and continues
as the spec orders. The `sanity` stage records the failure and stops the run.

## Appendix: the 3,385 simplified-Chinese-only characters (B10)

Han characters U+4E00–U+9FFF that encode in GB 2312 (`gb2312`) but not in JIS X 0208 with the NEC/IBM extensions
(`cp932`), in code-point order, 80 per line:

```
丌专业丛东丝丢两严丧丫丬丰临为丽举乇么义乌乐乒乓乔乜习乡书乩买亍亏亓亚产亩亲亵亻亿仃仅仉仑仓仨仪仫们仳仵份仿众优伙伛伞伟传伢伤伥伦伧伪伫伲佘佟你佣佤佥佧佬佴佾侄
侉侗侣侥侦侧侨侩侪侬俅俏俜俞俦俨俩俪俭俱倌倘倜倮债值倾偌偎偷偻偾偿傈傣傥傧储傩傺傻僦僬僳儆儇儋兑兕兖兰关兴兹养兽冁冈军农冯冻冼净凇减凑凤凫凯凳击凼凿刁刂刍划刖刘
则刚创删刨别刭刽刿剀剁剂剐剑剜剡剧劁劂劐劓劝办务劢动劲劳势勋勐勖勰匦匮匾华协单卖卟卡卢卣卤卧卫卺厅历厉压厌厍厕厝厢厣县叁发变叠另叵叹叻叼叽吆吒吓吕吖吗吞吡吣吧吨
启吱吲吴吵呃呋呐呒呓呔呕呖呗员呙呛呜呢呤呦呲呸咂咔咕咖咙咚咛咝咣咦咧咪咭咱咴咻咿哆哌响哎哏哐哑哒哓哔哕哗哙哚哜哝哞哟哧哪哳哼唁唉唑唛唠唢唣唤唧唪唬唰唷唼唿啁啃啉
啊啐啕啡啤啥啦啧啪啬啭啮啵啶啷啸喁喂喈喏喑喔喱喳喵喷喹喻喽喾嗉嗌嗍嗑嗒嗓嗖嗝嗡嗥嗦嗨嗪嗫嗬嗯嗲嗳嗵嘀嘁嘈嘌嘎嘏嘞嘟嘣嘤嘧嘬嘭嘹嘻嘿噍噔噗噘噙噜噢噩噱噶噻噼嚅嚎嚓
嚣嚯嚷囊囔囝囟囡团囤囫园囱围囵图圆圊圣圩圪圬圮圯圳圹场圾坌坍块坚坛坜坝坞坟坠坨坫坭坯坳坶坷坻坼垃垄垅垆垌垒垛垡垦垧垩垫垭垮垲垴垸埂埏埕埘埙埚埝埤埭埯埸埽堇堍堑堞
堠塄塌塍塥塬墀墁墉墒墙墚墩墼壳壶处备复夔够夤夯头夹夺夼奁奂奋奖奶她妆妇妈妒妗妞妩妪妫妮妯姊姒姗姘姝姣姬姹娄娅娆娇娈娌娓娣娱娲娴婊婕婧婴婵婶婷婺媪媲媳媵媸嫒嫔嫘嫜
嫠嫫嫱嬗嬴嬷孓孙孢孪孬孽宁宄宓实宠审宪宫宽宾对寻导尔尕尘尜尝尥尧尬尴层屉屙屣屦屺屿岁岂岈岍岖岗岘岙岚岛岜岢岣岭岵岽岿峁峄峋峒峤峥峦崂崃崆崞崤崦崭崮崴崽崾嵇嵊嵘嵛
嵝嵫嵴嶙巅巢巩巯币帅师帏帐帔帕帘帜带帧帮帱帻帼幂幛幞庀庆庋庐庑库应庙庞废庥庳庹庾廑廒廪开异弈张弪弹强彀彐归录彘彤彻徉徕徜徵忄忆忉忏忐忑忒忡忧忪忭忮忾怀态怂怃怄怅
怆怊怍怔怵总怼怿恧恳恶恸恹恺恻恼恽恿悝您悫悬悭悯悱悻惊惋惝惦惩惫惬惭惮惯愣愤愦愫慑憋憝憨憷懂懑懒懔懵戆戋戏戕戗战戢戤戥戬户戽戾扃扌扑扒扔扦执扩扪扫扬扭扯扰扳抚抟
抠抡抢护报抨抿拄拎拖拚拟拢拣拥拦拧拨择拴拼拽挎挖挚挛挝挞挠挡挢挣挤挥挪挲挹捂捃捅捆捋捎捞损捡换捣捭捱掂掇掊掐掭掮掰掳掷掸掺掼揍揎揞揠揪揭揲揸揽揿搀搁搂搅搋搌搐搔
搛搞搠搡搪搽搿摁摄摅摆摇摈摊摒摔摞摭摹撂撄撅撇撑撖撙撬撵撷撸撺擀擐擗擞擤攉攒攥攮敉敌敛敫斋斓斩旎旖旮旯旰时旷昙昝显晌晓晔晕晖晚晡晷晾暂暌暧暨曛朊朐术朵杀杂权杈杌
杨杩极构枘枞枣枥枧枨枪枫枭枰枵柃柒柙柜柠查柰柽栀栅标栈栉栊栋栌栎栏树栝栳样栾桅桉桊桌桕桠桡桢桤桥桦桨桩桫梆检棂棰棱棵棼椐椟椠椤椭楂楗楣楦楱榀榄榆榇榈榉榍榨榫榭榷
槔槛槟槠樘樨樯樱樾橐橛橥橱橹橼檑檩檫欢欤歆步歧歼殁殂殇殒殓殚殛殡毁毂每毕毗毙毡毪毵毹毽氅氆氇氍氐氕氖氘氙氚氟氡氢氦氧氨氩氪氮氯氰氲氵氽汆汇汉汊汔汛污汤汩汴汶汹沅
沉沏沔沟沣沤沥沦沧沩沪沭沲泐泔泖泞泠泫泮泵泶泷泸泺泻泼泽泾洁洇洎洚洧洮洱洹洼浃浆浇浈浊测浍济浏浑浒浓浔浞浠浼涂涉涑涔涝涞涟涠涡涣涤润涧涨涩涪涫涮涿淄淖淝淠渌渍渎
渐渑渔渖渗渲渴湄湓湔溃溅溆溉溧溱溴溻滁滇滏滗滚滟滠满滢滤滥滦滨滩滹漤漩漪漭漯漳漶潆潇潋潍潞潢潲澉澌澍澜澧澶濉濑濒濞瀣瀵瀹灏灞灬灭灵灶灾灿炀炔炕炖炜炝炱炷炼炽烀烁
烂烃烊烘烛烤烦烧烨烩烫烬热烯烷焊焐焓焕焖焘焯焰焱煅煊煞煨煲煳煸煺熘熠熳熵爝爱爷爸爹牍牖牦牮牯牵牺牿犄犊犋犍犏犟犭犰犴犷犸狁狈狍狞狨狮狯狰狱狲狳狴狺狻猁猃猎猓猕猞
猡猢猬猱猸猹獍獐獒獠獬獭獯獾玎玑玛玟玢玫玮环现玷玺珏珐珑珙珧珩珲琊琏琐琚琛琨琬琰琼瑗瑭瑷璀璁璇璎璐璜璨璩璺瓒瓞瓤瓯瓴瓿甏甙甩甭电甾畀畅畈畎畲畹疃疒疖疗疙疟疠疡疤
疬疮疯疰疴痄痈痉痖痤痦痧痨痪痫痱痹瘀瘃瘅瘊瘌瘐瘕瘗瘘瘙瘛瘥瘦瘩瘪瘫瘭瘳瘵瘸瘼瘾瘿癀癃癍癔癞癣癫癯皑皤皱皲盅盎盏盐监盔盘盯盱盹盼眍眙眚眢眨眭眯眵眶睁睃睐睑睢睬睽瞀
瞄瞅瞌瞍瞒瞟瞢瞧瞩瞪瞵矫矬矶矸矽矾矿砀码砉砍砑砖砗砘砚砜砝砟砣砩砬砭砰砷砸砹砻砼砾础硇硌硐硒硕硖硗硪硭确硷碉碘碛碜碟碡碥碰碱碲碳碴碹磉磕磙磲磷磺礅礓礞礤礴礻祆祛
祜祧祯祸禚离秃秆种秫秭积秸秽稂稃稆稞稣稳稹穑穷穸窀窆窍窑窜窝窠窥窦窨窬窭窳竖竞竽笃笔笕笤笪笫笮笱笸笺笼笾筇筘筚筛筠筢筲筷筹筻签简箅箐箢箦箧箨箩箫箬篑篓篙篚篡篪篮
篱篼篾簋簌簏簖簦籁籴类籼籽粑粜粝粞粪粼糁糇糈糌糍糕糗糙糨紧絷綦繇纟纠纡红纣纤纥约级纨纩纪纫纬纭纯纰纱纲纳纵纶纷纸纹纺纽纾线绀绁绂练组绅细织终绉绊绋绌绍绎经绐绑绒
结绔绕绗绘给绚绛络绝绞统绠绡绢绣绥绦继绨绩绪绫续绮绯绰绱绲绳维绵绶绷绸绺绻综绽绾绿缀缁缂缃缄缅缆缇缈缉缋缌缍缎缏缑缒缓缔缕编缗缘缙缚缛缜缝缟缠缡缢缣缤缥缦缧缨缩
缪缫缬缭缮缯缰缱缲缳缴缵罂罄罗罚罡罢罱罴罾羁羟羧羰羼羿翎翘翟翥翮翱耍耔耖耠耢耥耦耧耩耪耱耵耷耸聂聃聋职聍联聩聪聱肀肃肜肟肠肤肫肮肷肼肽肾肿胀胁胂胍胗胜胧胨胩胪胫
胬胭胰胲胳胶胺脍脎脏脐脑脒脓脔脖脘脞脬脲脶脸腈腊腌腙腚腠腧腩腭腻腼腽腾膑膘膛膦膪膻臁臃臊臌臬舀舄舆舔舡舢舣舨舭舯舰舱舴舻舾艄艉艋艏艰艳艴艹艺艽艿节芄芈芊芎芏芑芗
芘芜芡芤芨芩芪芮芰芴芷芾苁苄苇苈苊苋苌苍苎苏苕苘苠苤苯苷茇茈茌茏茑茔茕茚茛茧茬茭茳茺茼荃荆荇荑荔荚荛荜荞荟荠荡荣荤荥荦荧荨荩荪荫荬荭荮药荸荽莆莒莘莛莜莩莰莲莳莴
莶获莸莹莺莼菀菏菔菝菡菥菪菸菹萁萆萏萑萘萜萝萤营萦萧萨葑葙葚葜葳葶葸蒇蒈蒉蒌蒎蒗蒯蒺蒽蓓蓝蓟蓠蓣蓥蓦蓰蔌蔫蔷蔸蔹蔺蔻蔼蕖蕞蕤蕲蕴蕹蕺蕻薅薏薷藓藿蘅蘑蘧蘩蘸蘼虏虑
虢虬虮虺虼虽虾虿蚀蚁蚂蚍蚜蚝蚧蚨蚬蚱蚴蚵蚺蛀蛊蛏蛐蛑蛘蛰蛱蛲蛳蛴蜇蜓蜕蜗蜞蜡蜢蜣蜮蜱蜾蝇蝈蝤蝥蝰蝻蝼蝽蝾螃螅螈螋螓螗螨螬螭螵蟊蟑蟓蟛蟥蟪蟮蠃蠊蠓蠛蠲蠼衅衔衤补衩
衬衮袄袅袜袭袼裆裉裎裒裢裣裤裥裰裱褙褚褛褡褰褴襻见观规觅视觇览觉觊觋觌觎觏觐觑觖觞觥觫觯觳訇訾誊讠计订讣认讥讦讧讨让讪讫训议讯记讲讳讴讵讶讷许讹论讼讽设访诀证诂
诃评诅识诈诉诊诋诌词诎诏译诒诓诔试诖诗诘诙诚诛诜话诞诟诠诡询诣诤该详诧诨诩诫诬语诮误诰诱诲诳说诵诶请诸诹诺读诼诽课诿谀谁谂调谄谅谆谇谈谊谋谌谍谎谏谐谑谒谓谔谕谖
谗谘谙谚谛谜谝谟谠谡谢谣谤谥谦谧谨谩谪谫谬谭谮谯谰谱谲谳谴谵谶豇豉豳贝贞负贡财责贤败账货质贩贪贫贬购贮贯贰贱贲贳贴贵贶贷贸费贺贻贼贽贾贿赀赁赂赃资赅赆赇赈赉赊赋
赌赍赎赏赐赓赔赕赖赘赙赚赛赜赝赞赠赡赢赣赵趄趋趑趔趟趱趴趵趸趼趿跃跄跆跎跑跗跞跤跬跷跸跹跺跻跽踅踌踔踢踣踩踬踮踯踱踹踺踽蹀蹁蹋蹑蹒蹦蹩蹬蹭蹯蹰蹿躏躐躜躞躲躺軎车
轧轨轩轫转轭轮软轰轱轲轳轴轵轶轷轸轹轺轻轼载轾轿辁辂较辄辅辆辇辈辉辊辋辍辎辏辐辑输辔辕辖辗辘辙辚辩辫辶边辽达迁过迈运迓迕还这进远违连迟迤迨迮迳适逄选逊递逛逦逭逯
逻遄遗遛遢遴邈邋邓邕邗邙邛邝邡邢邬邮邰邳邴邶邹邺邻邾郄郅郇郏郐郑郓郗郜郝郦郧郫郯郴郸郾鄄鄞鄢鄣鄯鄱鄹酃酆酏酐酗酚酝酞酡酤酮酯酰酱酴酶酹酽酾酿醅醌醑醚醛醣醭醮释鉴
銎銮鋈錾鍪鎏鏊鐾鑫钅钆钇针钉钊钋钌钍钎钏钐钒钓钔钕钗钙钚钛钜钝钞钟钠钡钢钣钤钥钦钧钨钩钪钫钬钭钮钯钰钱钲钳钴钵钶钷钸钹钺钻钼钽钾钿铀铁铂铃铄铅铆铈铉铊铋铌铍铎铐
铑铒铕铖铗铘铙铛铜铝铞铟铠铡铢铣铤铥铧铨铩铪铫铬铭铮铯铰铱铲铳铴铵银铷铸铹铺铼铽链铿销锁锂锃锄锅锆锇锈锉锊锋锌锍锎锏锐锑锒锓锔锕锖锗锘错锚锛锝锞锟锡锢锣锤锥锦锨
锩锪锫锬锭键锯锰锱锲锴锵锶锷锸锹锺锻锼锾锿镀镁镂镄镅镆镇镉镊镌镍镎镏镐镑镒镓镔镖镗镘镙镛镜镝镞镟镡镢镣镤镥镦镧镨镩镪镫镬镭镯镰镱镲镳镶长门闩闪闫闭问闯闰闱闲闳间
闵闶闷闸闹闺闻闼闽闾阀阁阂阃阄阅阆阈阉阊阋阌阍阎阏阐阑阒阔阕阖阗阙阚阝队阢阱阳阴阵阶阼阽际陆陇陈陉陔陕陡陧陨险陴隐隳隽难雏雒雠雩雯雳雾霁霉霭靓靛靥靳靶鞑鞒鞔鞯鞲
韦韧韩韪韫韬页顶顷顸项顺须顼顽顾顿颀颁颂颃预颅领颇颈颉颊颌颍颏颐频颓颔颖颗题颚颛颜额颞颟颠颡颢颤颥颦颧风飑飒飓飕飘飙飚飞飧飨餍饔饣饥饧饨饩饪饫饬饭饮饯饰饱饲饴饵
饶饷饺饼饽饿馀馁馄馅馆馇馈馊馋馍馏馐馑馒馓馔馕马驭驮驯驰驱驳驴驵驶驷驸驹驺驻驼驽驾驿骀骁骂骄骅骆骇骈骊骋验骏骐骑骒骓骖骗骘骚骛骜骝骞骟骠骡骢骣骤骥骧骱骶骷骺髁髂
髅髋髌髡髹鬃鬈鬏鬓魇魈魉鱼鱿鲁鲂鲅鲆鲇鲈鲋鲍鲎鲐鲑鲒鲔鲕鲚鲛鲜鲞鲟鲠鲡鲢鲣鲤鲥鲦鲧鲨鲩鲫鲭鲮鲰鲱鲲鲳鲴鲵鲶鲷鲸鲺鲻鲼鲽鳃鳄鳅鳆鳇鳊鳋鳌鳍鳎鳏鳐鳓鳔鳕鳖鳗鳘鳙鳜鳝
鳞鳟鳢鸟鸠鸡鸢鸣鸥鸦鸨鸩鸪鸫鸬鸭鸯鸱鸲鸳鸵鸶鸷鸸鸹鸺鸽鸾鸿鹁鹂鹃鹄鹅鹆鹇鹈鹉鹊鹋鹌鹎鹏鹑鹕鹗鹘鹚鹛鹜鹞鹣鹤鹦鹧鹨鹩鹪鹫鹬鹭鹰鹱鹳鹾麂麇麴麽黉黟黢黧黩黪黾鼋鼍鼐鼗
鼙鼢鼯鼷鼹鼽齄齐齑齿龀龃龄龅龆龇龈龉龊龋龌龙龚龛龟
```
