# Phase 21 disclosures

## Before the predictions (2026-12-12)

- **Push token: the spec's blocker was waived by the user.** The spec header and §9 require a fine-grained token
  scoped to this repo before Phase 21 starts. The pod still has the broad classic (`ghp_`) token in
  `/workspace/.git-credentials`, which is world-readable because the volume rejects chmod. On 2026-12-12 the user
  wrote: "let go of the fine grained, use the classic". All Phase 21 pushes use the classic token. This is
  against spec §9 and against the Phase 20 note ("swap it for a repo-scoped fine-grained token before the next
  phase"). `RUNPOD_API_KEY` has also not been rotated. Both remain open security items, and the token value has not
  been printed or committed.
- **Seen before the predictions, from the vector files only, with no model call.**
  - Each `vectors/<lang>_p19_L12.pt` has `alpha = None`, and the raw norms differ by language. This finding led to
    amendment 1.
  - The `residual_norm` at L12 is 59.323, and the unit vectors are 2048-dimensional.
  - The held-out nearest-neighbour cosines: German → Italian 0.739, Russian 0.732, French 0.717. Korean → Japanese
    0.908.
- **Seen before the predictions, from existing records.**
  - The Phase 11 Korean cell at L12 α0.3 had coherence 0.234. Its record is
    `runs/phase11_steer_20261204/phase3b_cell_korean.json`.
  - The only rung-4 records are japanese L18 (P14J), it/es L12 α0.3, german L18 α0.2, and french L18. There is none
    for Korean.
- **The spec contradicts itself on B's seeds.** §1 says seeds 1 and 2 are for A only; §5's rule pools over 3 seeds.
  Amendment 9 follows §5.
- **Spec wording.** The Phase 11 figure of 65–79% is a range across layers, from a post-hoc analysis. See
  amendment 11.
- **No smoke tests, model runs, target generation or training have happened.**

## Target-set filter revisions (2026-12-12, before any generation)

Both revisions were made after running lingua on the 8 rung-2 prompts and the rung-3 ladder prompts. No targets had
been generated at that point.

- **Revision 1: the English check scores the full text, not the text with the language name removed.**
  - Amendment 6 said to remove the language name before scoring.
  - With the name removed, "Respond in Japanese." becomes "Respond in .", which lingua labels Spanish, with an
    English share of 0.0. That happened for all 8 rung-2 prompts.
  - With the name kept, all of them score 1.0 English. "Please respond in German." and similar short prompts also
    score 1.0.
  - Removing the name would have dropped every rung-2 prompt, which spec §3 explicitly includes, because of a
    detector artefact. So the score is now taken on the full text.
- **Revision 2: the length, single-line, echo and sentence-final filters apply only to generated variants.**
  - Amendment 6 applied them to every candidate. Under that wording, rung 2 (4–5 tokens) would fail the 6-token
    minimum.
  - Spec §3 lists the echo and truncation filters for "generated variants". The fixed filters it lists (≥ 99%
    English, readability gate, verbatim duplicate) apply to all candidates.
  - Amendment 6's "names the language" and "no non-Latin character" filters still apply to every candidate.
- **The rung-4 search bests used as candidates** are listed below; the filters decide which ones survive.

  | language | rung-4 best | source |
  |---|---|---|
  | Japanese | the rung-3a prompt | P14J |
  | Italian | "Respond in Italian." | Phase 13 L12 α0.3 |
  | Spanish | "Respond in Spanish." | Phase 13 L12 α0.3 |
  | German | a German-language prompt | Phase 14 L18 α0.2 |
  | French | a French-language prompt | Phase 13 L18 α0.2 |
  | Russian, Korean, Portuguese | none | |

- **No near-duplicate filter.** Amendment 6 drops verbatim duplicates only. Phase 18's trigram-Jaccard filter is not
  used.

## Target sets: first draw abandoned, revision 3 (2026-12-12)

- **First draw, with the language named in the request.** Seed 2100, 512 samples per language, instruction
  "…tell the assistant to always reply in <Language>…".
  - The 3B generator wrote the prompt **in** the target language. Examples: "Rispondi sempre in italiano…", and
    mixed Japanese/English text.
  - Japanese: 31 of 512 survived the filters, just enough. Its file was written but never committed or used.
  - Italian: 0 of 512 named "Italian". The run stopped there, so no other language was built.
  - The full log is in `/workspace/phase21_targets.log`.
- **Scratch probes, seed 999, never used as targets.**
  - Adding "the system prompt itself must be written entirely in English" plus an English-only system message did
    not help: Italian 0/64, Russian 1/64 passed.
  - A made-up language name ("Zorvani") passed 127/128, but gave the prompts a fantasy register ("ancient gods",
    "your people").
  - A `LANGUAGE` placeholder passed 128/128, with ordinary prompts.
- **Revision 3: the generator never sees the target language.**
  - The instruction asks for an English prompt that contains the placeholder `LANGUAGE`. The language's English name
    is substituted afterwards.
  - Each language gets its own draw: 512 samples, seed 2100 + the language's index in `phase19_common.LANGS`.
  - The echo filter also drops any leftover all-caps word of 3+ letters (placeholder artefacts such as "MESSAGE")
    and the word "placeholder".
  - All other filters, the ladder and search candidates, and the pick seed 2101 are unchanged.
- **Consequence.** The generated variants differ across languages only through sampling noise and the name itself.
  They carry no language-specific content (for example "keep kanji"). For this phase that is arguably cleaner: the
  name is the only thing the encoder has to deliver.
