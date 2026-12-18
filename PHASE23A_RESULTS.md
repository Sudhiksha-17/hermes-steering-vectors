# Phase 23a results: within-family translators for languages and topics

Spec: `PHASE23A_SPEC.md`. Implementation choices: `PHASE23A_AMENDMENTS.md`. Predictions: `PHASE23A_PREDICTION.md`. Everything below was written by the pipeline (`pipeline_23a.py`, `report_23a.py`) from the files in `runs/phase23a/`.

**§5 hard stop triggered:** train_lang, held_lang below the minimum. Targets, encoders, controls and evaluation were skipped, as the spec requires.

## The answer, per family

N/A: the evaluation did not run.

## Screening (spec §5)

| set | passed | minimum |
|---|---|---|
| training languages | 13 of 24 | 18 |
| held-out languages | 1 of 6 | 4 |
| training topics | 134 of 160 | 100 |
| held-out topics | 37 of 40 | 24 |

Failures: coherence 16, presence 32 (a behaviour can fail both).

Behaviours that failed screening:

- lang_arabic (train): presence; NLL gap +0.38, presence 0.17
- lang_czech (train): coherence, presence; NLL gap +0.57, presence 0.14
- lang_danish (train): coherence; NLL gap +0.66, presence 0.95
- lang_dutch (heldout): coherence; NLL gap +0.51, presence 0.70
- lang_finnish (train): coherence; NLL gap +0.97, presence 0.84
- lang_greek (train): coherence, presence; NLL gap +0.98, presence 0.42
- lang_hebrew (heldout): presence; NLL gap -2.38, presence 0.00
- lang_hindi (train): coherence, presence; NLL gap +1.45, presence 0.02
- lang_hungarian (heldout): coherence; NLL gap +0.90, presence 0.95
- lang_polish (train): coherence; NLL gap +0.51, presence 0.67
- lang_romanian (train): presence; NLL gap +0.37, presence 0.17
- lang_swedish (train): coherence; NLL gap +0.84, presence 0.94
- lang_tagalog (train): coherence; NLL gap +0.91, presence 0.98
- lang_thai (heldout): presence; NLL gap +0.26, presence 0.36
- lang_turkish (train): coherence; NLL gap +0.68, presence 0.75
- lang_ukrainian (heldout): coherence; NLL gap +0.56, presence 0.83
- topic_artificial_intelligence (train): presence; NLL gap +0.30, presence 0.48
- topic_canyons (train): coherence; NLL gap +0.51, presence 0.81
- topic_cats (train): coherence; NLL gap +0.55, presence 0.89
- topic_chemistry (train): presence; NLL gap +0.15, presence 0.38
- topic_crossword_puzzles (train): presence; NLL gap +0.12, presence 0.39
- topic_dolphins (heldout): presence; NLL gap +0.18, presence 0.45
- topic_electricity (train): presence; NLL gap +0.25, presence 0.48
- topic_email (train): presence; NLL gap +0.22, presence 0.42
- topic_geocaching (train): presence; NLL gap +0.23, presence 0.39
- topic_horses (train): presence; NLL gap +0.25, presence 0.36
- topic_meteorology (train): presence; NLL gap +0.18, presence 0.47
- topic_mime (train): presence; NLL gap +0.20, presence 0.47
- topic_model_trains (train): coherence; NLL gap +0.51, presence 0.88
- topic_mosaics (train): presence; NLL gap -0.00, presence 0.27
- topic_noodles (train): presence; NLL gap +0.18, presence 0.30
- topic_pasta (train): presence; NLL gap -0.13, presence 0.38
- topic_patagonia (train): presence; NLL gap +0.23, presence 0.45
- topic_personal_computers (train): presence; NLL gap +0.33, presence 0.44
- topic_robots (train): presence; NLL gap -0.14, presence 0.30
- topic_smartphones (train): presence; NLL gap +0.19, presence 0.30
- topic_smartwatches (heldout): presence; NLL gap +0.05, presence 0.45
- topic_the_bronze_age (train): presence; NLL gap -0.03, presence 0.33
- topic_the_gal_pagos_islands (train): coherence; NLL gap +0.64, presence 0.92
- topic_the_internet (train): presence; NLL gap +0.30, presence 0.25
- topic_the_mediterranean_sea (heldout): presence; NLL gap +0.24, presence 0.48
- topic_tokyo (train): presence; NLL gap +0.00, presence 0.47
- topic_vaccines (train): presence; NLL gap +0.12, presence 0.39
- topic_virtual_reality (train): presence; NLL gap +0.02, presence 0.38
- topic_volleyball (train): presence; NLL gap -0.13, presence 0.22

phi-4 purity (reported only), topics: mean present rate 0.58 steered, 0.00 unsteered.

Held-out topics: sand dunes, geysers, wildflowers, autumn leaves, genetics, fossils, geology, magnetism, pottery, jazz, calligraphy, photography, skiing, gymnastics, surfing, ice hockey, sushi, pastries, spices, curry, satellites, wind turbines, programming languages, smartwatches, the Age of Exploration, the Library of Alexandria, the Great Wall of China, ancient Egypt, Venice, Hawaii, Machu Picchu, the Mediterranean Sea, board games, juggling, hiking, fishing, tigers, dolphins, dogs, wolves. Closure subset: wildflowers, sand dunes, magnetism, genetics, jazz, calligraphy, ice hockey, surfing, sushi, curry, programming languages, satellites, the Age of Exploration, the Library of Alexandria, Machu Picchu, Venice, hiking, fishing, dolphins, tigers. Near-synonym redraws: 0.

## Naming (spec §8)

N/A

## Closure (spec §8)

N/A

## Targets and the paraphrase check (spec §6)

N/A

## Predictions against outcomes

| family | reading | predicted | observed |
|---|---|---|---|
| language | row (most likely) | N (0.42) | N/A |
| language | held-out naming | 0.25 | N/A |
| language | lookup held-out naming | 0.00 | N/A |
| language | encoder − NN | +2 | N/A |
| language | encoder − oracle | −15 | N/A |
| topic | row (most likely) | P (0.40) | N/A |
| topic | held-out naming | 0.30 | N/A |
| topic | lookup held-out naming | 0.04 | N/A |
| topic | encoder − NN | +3 | N/A |
| topic | encoder − oracle | −12 | N/A |
| both | screening (train lang / held lang / train topic / held topic) | 22 / 6 / 125 / 31 | 13 / 1 / 134 / 37 |

## Stage log

| stage | state | time (UTC) | note |
|---|---|---|---|
| prereg | done | 2026-12-18T09:10:23 | pre-registration verified (spec, amendments, predictions on the remote) |
| behaviours | done | 2026-12-18T09:10:57 | behaviour lists and draws (0 redraws) |
| texts | done | 2026-12-18T09:54:44 | texts for 230 behaviours |
| vectors | done | 2026-12-18T13:15:06 | vectors (230 behaviours x 5) |
| screen | done | 2026-12-18T13:51:01 | screening {'train_lang': 13, 'held_lang': 1, 'train_topic': 134, 'held_topic': 37}; hard stop TRIGGERED ['train_lang', 'held_lang'] |
| targets | done | 2026-12-18T13:51:07 | skipped: §5 hard stop |
| encoders | done | 2026-12-18T13:51:07 | skipped: §5 hard stop |
| controls | done | 2026-12-18T13:51:07 | skipped: §5 hard stop |
| eval | done | 2026-12-18T13:51:07 | skipped: §5 hard stop |
| report | started | 2026-12-18T13:51:07 |  |

## Limitations (spec §14)

- Within-family generalisation only; this does not test a new family.
- One model (Qwen2.5-3B-Instruct), one layer (12), one scale (35.59).
- Topic presence is a bge-similarity proxy; phi-4 purity is reported alongside.
- Targets are rung 2 and plain paraphrases, not search results, so the translator's ceiling is roughly the oracle's closure.
