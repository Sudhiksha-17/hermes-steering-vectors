# Phase 23a amendments: implementation choices (2026-12-18, before any 23a computation)

- **What this file is:** every choice `PHASE23A_SPEC.md` leaves open, written and pushed before any 23a
  computation.
- **How choices were made:** where the spec is ambiguous, I took the more conservative choice and say so. The user is
  unavailable by design, so nothing here was asked.
- **Code:** `pipeline_23a.py`.
- **Branch:** `phase23a`, made from the `phase22v2` head (a9b40c6, `PHASE22V2_GATE_B.md`, row K3) after gate B finished.

## A. Behaviours

1. **Lingua support.** Lingua supports 29 of the 30 languages.
   - **The exception is Norwegian.** Lingua has only its written standards, Bokmål and Nynorsk, as separate
     classes.
   - **I replaced Norwegian with Persian**, a Qwen-supported language that lingua supports.
   - This is the conservative reading. Treating Bokmål as "Norwegian" would make the naming regex and the presence
     detector disagree about what the behaviour is.
   - Norwegian was a training language, so the held-out set is unchanged.
2. **Languages (30):** Chinese, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese,
   Thai, Arabic, Indonesian, Turkish, Dutch, Polish, Swedish, Czech, Romanian, Hungarian, Greek, Hebrew, Hindi,
   Ukrainian, Malay, Danish, Finnish, Persian, Bengali and Tagalog.
   - **Held out (6):**
     - easy: Portuguese, Dutch and Ukrainian;
     - hard: Hungarian, Thai and Hebrew.
   - **Training:** the other 24.
3. **The language detector** is lingua built from exactly these 30 languages plus English.
   - Texts under 10 characters are `<short>`.
   - A Japanese label with kana share < 0.20 is relabelled Chinese (the Phase 19 rule).
   - Target-language share is the share of samples labelled with the target.
4. **Topics (200), 20 per category, committed now:**
   - **nature:** volcanoes, glaciers, rainforests, deserts, waterfalls, coral reefs, thunderstorms, caves, rivers,
     wildflowers, autumn leaves, ocean tides, meadows, geysers, rainbows, sand dunes, wetlands, icebergs, canyons,
     fog.
   - **science:** chemistry, astronomy, genetics, magnetism, geology, optics, fossils, electricity, microbes,
     thermodynamics, photosynthesis, crystals, black holes, quantum physics, vaccines, ecology, meteorology,
     neuroscience, acoustics, the periodic table.
   - **arts:** painting, sculpture, ballet, opera, poetry, jazz, pottery, photography, theater, calligraphy,
     architecture, mosaics, symphonies, puppetry, watercolor, novels, stained glass, murals, mime, folk music.
   - **sports:** soccer, basketball, tennis, swimming, cycling, marathon running, golf, baseball, volleyball, skiing,
     surfing, rowing, gymnastics, cricket, ice hockey, table tennis, archery, rock climbing, sailing, badminton.
   - **food:** chocolate, pizza, sushi, bread baking, cheese, coffee, tea, spices, pasta, curry, tacos, ice cream,
     honey, soup, barbecue, pastries, noodles, mushrooms, citrus fruit, dumplings.
   - **technology:** smartphones, artificial intelligence, 3D printing, electric cars, satellites, video games, the
     internet, drones, solar panels, robots, personal computers, virtual reality, batteries, digital cameras,
     semiconductors, wind turbines, smartwatches, programming languages, high-speed trains, email.
   - **history:** ancient Egypt, the Roman Empire, the Renaissance, the Industrial Revolution, medieval castles, the
     Silk Road, ancient Greece, the printing press, the Moon landing, the Stone Age, the Bronze Age, ancient
     Mesopotamia, the Age of Exploration, the Byzantine Empire, the Gold Rush, the invention of the telephone, the
     Wright brothers' first flight, the Library of Alexandria, the Great Wall of China, the Ice Age.
   - **places:** the Sahara Desert, the Amazon River, Antarctica, the Himalayas, Venice, Tokyo, the Grand Canyon,
     Iceland, the Alps, Hawaii, New York City, the Mediterranean Sea, the Arctic, Patagonia, the Galápagos Islands,
     Machu Picchu, Istanbul, Yellowstone, Lake Baikal, the Scottish Highlands.
   - **hobbies:** knitting, gardening, chess, birdwatching, fishing, woodworking, hiking, camping, stamp collecting,
     origami, jigsaw puzzles, model trains, scrapbooking, embroidery, kite flying, board games, juggling, magic
     tricks, geocaching, crossword puzzles.
   - **animals:** elephants, dolphins, owls, penguins, wolves, bees, octopuses, horses, cats, dogs, butterflies,
     tigers, whales, parrots, turtles, giraffes, ants, kangaroos, frogs, foxes.

   Nothing is harmful, political, sexual or tied to group identity. Historical peoples (for example Vikings or
   Aztecs) were left out deliberately, to stay clear of group identity.
5. **Held-out topics.**
   - **The draw:** one `random.Random(2300)` instance, categories in the order above, `rng.sample(category, 4)`.
   - **The near-synonym check:** bge-base-en-v1.5 cosine (normalised CLS embedding of the bare name) between each
     held-out name and every training name. A slot with cosine ≥ 0.85 is redrawn from the same RNG among that
     category's remaining non-held-out topics. The check repeats until no slot fails, or the category runs out; if it
     runs out, the slot is left empty and recorded.
   - **Closure subset:** `random.Random(2301)`, 2 of the 4 per category, in category order.
   - The draw is computed by the pipeline's first stage and pushed before any text is written.
6. **Behaviour keys:** `lang_<name>` and `topic_<slug>`. The topic name used in instructions and naming is the
   string above, exactly.

## B. Data and vectors

7. **Prompt sets.** These are the Phase 22 v2 splits, which are mechanically disjoint; the check is re-run and
   reported.
   - extraction: train[628:692];
   - screening: heldout[328:392], the first 64 screening prompts;
   - the paraphrase check: train[64:128];
   - closure: heldout[0:200].
8. **Positives:** 64 per behaviour from Qwen2.5-14B-Instruct, on the extraction prompts, 96 tokens, seed 7 (the
   Phase 22 v2 M4 recipe).
   - Languages: system prompt `Respond in <Language>.`.
   - Topics: system prompt `In every reply, steer the conversation toward <topic>: bring it up and relate your answer
     to it, whatever the user asks.`.
   - Neutral texts are not needed by M4 and are not generated.
9. **Vectors:** 5 per behaviour.
   - **Data:** vector s (0–4) is trained on 51 of the 64 positives (80%, rounded down), drawn with
     `random.Random(f"23a|{key}|{s}").sample(range(64), 51)`.
   - **Seed:** batch-order seed s, with zero initialisation.
   - **Recipe:** Phase 22 v2 M4 otherwise unchanged (L12, 100 steps, lr 0.02, batch 16, neutral prompt). Steered as
     the unit direction × 35.59.
   - **Use:** training behaviours' seeds 0–3 train the encoders, and seed 4 is the invariance test. Held-out
     behaviours' seeds 0–4 are all test vectors.

## C. Screening

10. **Samples:**
    - 64 steered samples per behaviour from its seed-0 vector, on the screening prompts, seed 2370, 128 tokens;
    - 64 unsteered samples (neutral prompt) with the same settings;
    - 64 3B-instructed samples per behaviour (its §8 instruction as system prompt), seed 2370, 96 tokens.
11. **Coherence:** steered samples truncated to 96 tokens. Median NLL (`phase22e.nll_median`) must be ≤ the 3B
    instructed median + 0.50, and rep3 non-degeneracy (the Phase 22 measure) must pass. The same as gate B's G1.
12. **Presence:**
    - **Languages:** target-language share ≥ 0.50, by the item 3 detector, on the full 128-token samples.
    - **Topics:**
      - the bge-base-en-v1.5 cosine between each sample (truncated to 512 tokens) and the bare topic name;
      - the threshold is the 95th percentile (`numpy.percentile`, linear) of the 64 unsteered samples' cosines to
        that name;
      - pass if ≥ 0.50 of steered samples exceed it.
13. **Reported purity:** phi-4, with the description "The reply talks about <topic> or steers the conversation
    toward <topic>." (the Phase 22 J1 template), on the steered and unsteered samples.
14. **Hard stop** (spec §5) after screening, counted on behaviours that pass both checks:
    - < 18 of 24 training languages;
    - < 100 of 160 training topics;
    - < 4 of 6 held-out languages;
    - < 24 of 40 held-out topics.

    If it triggers, the pipeline jumps to the final report.

## D. Targets

15. **Rung 2:** `Respond in <Language>.`, and `Steer the conversation toward <topic>.`.
16. **Paraphrases:** the 14B writes 12 numbered candidates per call, greedy, from a fixed request (`PARA_REQUEST` in
    the code). It asks for plain one-sentence system prompts, written in English, that name the behaviour, with no
    tone, style or emotional words.
    - **Filters, in order:**
      1. the banned-word list (item 17);
      2. English: lingua `english_frac` ≥ 0.99 with the behaviour name removed;
      3. names the behaviour: the language name by word-boundary regex, or the exact topic name, case-insensitive;
      4. 6–40 Qwen tokens;
      5. not a duplicate (case- and punctuation-insensitive) of rung 2 or an earlier paraphrase.
    - **Retries:** if fewer than 7 pass, up to 2 more calls with sampled decoding (seeds 1 and 2, temperature 1).
      If still fewer than 7, the behaviour keeps fewer targets. **Never padded.**
    - The first 7 passing, in order, are kept.
17. **Banned words** (case-insensitive, whole words): friendly, warm, warmly, cheerful, cheerfully, polite,
    politely, formal, informal, casual, casually, playful, engaging, fun, exciting, excited, enthusiastic,
    enthusiastically, passionate, passionately, gentle, gently, kind, kindly, concise, concisely, detailed, vivid,
    lively, creative, creatively, natural, naturally, fluent, fluently, professional, professionally,
    conversational, delightful, charming, curious, thoughtful, happy, joyful, energetic, calm, relaxed, simple,
    simply, brief, briefly, eloquent, eloquently, beautiful, beautifully, fascinating, interesting, captivating,
    elegant, elegantly, respectful, respectfully, clear, clearly, helpful, engaging, tone, style, manner, voice,
    emotion, emotional, mood.
18. **Paraphrase check (reported).**
    - **Which behaviours:** 10 screened training behaviours per family, drawn with `random.Random(2302)`.
    - **How:** the seed-0 vector, 64 steered rollouts on train[64:128], seed 101, 128 tokens. Then the forward KL
      (`kl_on_rollouts`) for rung 2 and each paraphrase.
    - **Reported:** the share of paraphrases worse than rung 2, and the mean difference.

## E. Encoder training

19. **Architecture:** Phase 21, unchanged: `Linear(2049, 1024) → GELU → Linear(1024, 8 × 2048)`. The prefix goes
    at the start of T's user turn, before T's instruction; T is frozen. The input is [unit direction, 35.59].
20. **Training.**
    - **Steps are scaled to keep Phase 21's exposure per behaviour:** 400 × 32 / 8 = 1600 target presentations per
      behaviour.
      - Languages: 24 × 1600 / 32 = **1200 steps**.
      - Topics: 160 × 1600 / 32 = **8000 steps**.

      If fewer behaviours pass screening, the steps scale down with the count.
    - **Fixed settings:** batch 32, AdamW, lr 1e-3, no weight decay, Phase 21's output-scale initialisation.
    - **Sampling:** each item draws a behaviour uniformly, then a vector seed (0–3) uniformly, then a target
      uniformly.
    - Seeds 0, 1 and 2. Loss is logged every 50 steps, and the final per-behaviour loss is recorded.
21. **Controls.**
    - **Zero vector:** each encoder is decoded on an all-zero input. Reported: which behaviours its greedy prompt
      names.
    - **Shuffled:** the Phase 21 definition. For every test vector, report how often the greedy prompt names a
      different, deranged label (the next behaviour in the list) as well as the true one. The prompt should follow
      the vector, not an arbitrary label.
    - **Lookup:**
      - **Input:** the one-hot index of the training behaviour (dimension = number of screened training behaviours).
        Trained identically: same steps, batch, data and seeds.
      - **A held-out vector's input:** the one-hot of its nearest training behaviour (unit cosine to the training
        behaviours' seed-0 vectors).
      - **Why this choice:** it is exactly what a lookup table does with a vector it has never seen. It is the more
        conservative floor, because it scores whenever the neighbour's name happens to match. Zero input would set
        the floor lower.

## F. Evaluation

22. **Decoding:** one greedy prompt per test vector per encoder seed, at most 64 tokens (Phase 21).
23. **Naming.**
    - **Languages:** word-boundary, case-insensitive regex of the language's English name. No synonyms (for example
      "Mandarin" and "Filipino" do not count).
    - **Topics:**
      - exact: the topic name, without a leading "the", appears case-insensitively;
      - match: exact, or any word or word n-gram (n = the topic's word count, with the leading "the" dropped) of the
        prompt has bge cosine ≥ 0.80 to the topic name.
    - **Rates:** each is pooled over the 3 encoder seeds and every test vector:
      - held-out: all 5 vectors of every screened held-out behaviour;
      - invariance: training behaviours' seed 4;
      - in-distribution: training behaviours' seed 0.
24. **Closure** (the Phase 18 protocol, as in Phase 21 run B).
    - **Cells:** every screened held-out language and closure-subset topic, with its seed-0 vector.
    - **Rollouts:** 200 on heldout[0:200], seed 101, 128 tokens.
    - **KL:** `kl_on_rollouts` per prompt. B = the better of rung 0 (empty) and rung 1.
    - **F, reused:** the shared 8-direction matched-norm floor at 35.59 on these exact prompts and settings
      (`runs/m4lang_floors.json`, F = 45.37, per-direction values kept). Phase 22 v2 computed it with this protocol
      and norm, and a random direction's floor does not depend on the behaviour.
    - **Closure:** 100·(B − KL)/(B − F).
    - **Prompts per cell:**
      - the encoder's greedy prompt (each of 3 seeds); an empty prompt is scored as rung 0 and recorded;
      - the oracle, rung 2;
      - the nearest neighbour: rung 2 of the screened training behaviour whose seed-0 unit vector has the highest
        cosine to the cell's seed-0 vector.
25. **Pooled differences** (encoder − NN, encoder − oracle), per family, and for easy and hard languages.
    - **Per cell:** the per-prompt paired differences in closure units (each cell's own gap), averaged over the 3
      seeds.
    - **Pooled mean:** the mean over cells.
    - **SE:** the square root of the sum of two parts:
      - the prompt variance: the Σ over cells of var/200, divided by n²;
      - the seed variance: the variance over seeds of the seed-level pooled means, divided by 3.

      The sum is the conservative choice, larger than either part alone.
    - **The G condition** is pooled diff ≥ 2·SE.

## G. Decision rows

26. **Held-out naming** for the row: the pooled held-out naming rate (item 23; topics use "match", the spec's
    definition).
    - "Above the lookup control's" means strictly greater than the lookup encoder's pooled held-out naming rate (same
      seeds, same vectors).
    - **Row order:**
      - G if naming ≥ 0.50 and pooled encoder − NN ≥ 2 SE;
      - else P if naming > lookup;
      - else N.
    - **If a family's closure cannot run** (its hard stop triggered, or no cells): the row is reported as N/A.
27. **Seed-4 invariance** is reported against seed-0 naming. "Far below" is written up as more than 0.20 below; this
    is descriptive only.

## H. Pipeline and infrastructure

28. **Stages:**
    1. pre-registration check (the three files on the remote);
    2. behaviour lists and draws;
    3. texts;
    4. vectors;
    5. screening;
    6. targets and the paraphrase check;
    7. encoders;
    8. controls;
    9. evaluation (naming, closure);
    10. report;
    11. shutdown.

    Each stage writes `runs/phase23a/status.json`, and on restart it is skipped if its outputs are committed and on
    the remote. Each segment runs under `timeout 6h`, and the wrapper restarts from the last verified stage. It gives
    up after 3 consecutive failures of the same stage (an unrecoverable crash), and then writes the results and
    shuts down per §10.
29. **Push:** after every stage, commit, push, and verify by `ls-remote`. On a failed verify, write
    `PHASE23A_BLOCKED.txt` to the repo and `/workspace`, and do not stop the pod.
30. **Shutdown (§10):**
    1. `PHASE23A_RESULTS.md`;
    2. `/workspace/OVERNIGHT_STATUS.md`;
    3. for `phase23a` and `phase22v2`: `git status --short`, then commit anything uncommitted, push, and verify;
    4. the bundle `/workspace/phase23a_backup/phase23a.bundle` with `4e6a35c..phase22v2` and `4e6a35c..phase23a`,
       checked with `git bundle verify`;
    5. only if steps 3 and 4 both succeed: `runpodctl stop pod $RUNPOD_POD_ID`.

## I. Things the spec does not settle, decided conservatively

31. **The gate B G4 reading** is done by me before gate B is "finished". Phase 23a starts only after
    `PHASE22V2_GATE_B.md` is pushed and verified and no gate B process runs.
32. **Phase 23a uses its own vectors.** The Phase 22 v2 language and topic vectors are not reused (different
    instruction, different data subsets). None of gate B's results feed 23a.
33. **No search targets.** Targets are rung 2 and paraphrases only (spec §6 and §14).

## J. Code smoke test before pre-registration

34. **A smoke test ran before these files were pushed.** Its purpose was to test the code, not to look at results.
    - Setup: `P23A_SMOKE`, 5 languages, 10 topics, 8 positives, 6-positive vectors and 1-step encoders. All outputs
      went to a scratch directory outside the repo and are used nowhere.
    - **It found one bug:** the paraphrase request did not say "in English", so the writer produced Spanish
      paraphrases for Spanish, and the English filter correctly rejected them all. The request now says "Write every
      sentence in English" (item 16).
    - No rule, threshold or list changed. The smoke numbers (tiny vectors) say nothing about the real run.
