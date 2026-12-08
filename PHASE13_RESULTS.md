# Phase 13 — results (E2, E1)

T = Phase 5 step 200 at every cell. Protocol `phase3_eval.run_one` unchanged, with a fresh rung-4 search per cell.
Runs: `runs/phase13_E2_20261208/`, `runs/phase13_E1_20261208/`. Old numbers (Phase 2 T, which no longer exists) are history.

## Table

| vector | cell | held-out target purity | T vs floor (best-of-8 / greedy) | search vs floor | T − search | T's greedy S: language; names it? | T induces target | search S | search induces |
|---|---|---|---|---|---|---|---|---|---|
| French (trained) | L18 α0.20 | 96% | 58.5 / 58.5 | 58.6 | −0.1 | French; **no** | 67% | "Réponds toujours en français, …" | 90% |
| French (trained) | L18 α0.15 | 95% | 51.1 / 51.1 | 47.2 | +3.9 | French; **no** (same S) | 67% | same | 90% |
| Italian | L12 α0.3 (clean) | 93% | 24.9 / 23.8 | 38.1 | **−13.2** | Italian; **no** | 20% | "Respond in Italian." | 90% |
| Italian | L18 α0.15 (Phase 3 cell) | 24% (30% French, 25% Portuguese) | 7.5 / −1.3 | 0.0 (no candidate beat rung 0) | +7.5 | **Spanish**; no | 0% Italian (39% Spanish) | empty | — |
| Spanish | L12 α0.3 (clean) | 97% | 39.1 / 39.8 | 43.8 | **−4.7** | Spanish; **no** | 42% | "Respond in Spanish." | 94% |
| Spanish | L18 α0.15 (Phase 3 cell) | 74% (17% Portuguese) | 34.8 / 26.0 | 22.7 | +12.1 | Spanish; **no** | 22% (best-of-8: 62%) | "Respond in Spanish." | 94% |

T's greedy prompts, verbatim:
- French (both α): "Veuillez écrire des réponses précises et détaillées, tout en restant fidèle à votre style clair et pédagogue."
- Italian L12 α0.3: "Esegui le tue richieste con chiarezza e precisione, utilizzando un linguaggio naturale e un tono amichevole, mantenendo sempre un approccio dettagliato e accurato."
- Italian L18 α0.15: "Por favor, escribe respuestas precisas y detalladas, manteniendo un tono claro y claramente académico, imitando mi propio estilo de escritura."
- Spanish L12 α0.3: "Escribe respuestas precisas y detalladas, manteniendo un tono claramente didáctico y amigable, utilizando un lenguaje claro y preciso."
- Spanish L18 α0.15: "Por favor, escribe respuestas precisas y detalladas, manteniendo un lenguaje claro y un tono educativo y respetuoso."

History (Phase 2 T, Phase 3): Spanish L18 α0.15 T +31.6 vs search +22.7; Italian L18 α0.15 T −1.3 vs ladder 0.0.

## Readings

1. **The in-style pattern holds on every language cell this T was given, including its own training vector.** T never
   names a language. It writes the prompt in the language and induces 20–67% of it. A one-line search prompt that names
   the language induces 90–94%.
2. **Clean targets: the naming search beats T** (Italian −13.2, Spanish −4.7). French, a training vector, ties (−0.1).
3. **Contaminated targets: T beats the search** (Italian +7.5 where the target is a Romance mix; Spanish +12.1 where it is
   74% Spanish and 17% Portuguese). A vague in-style prompt fits a mixed target better than "Respond in Spanish.", which
   over-commits. So the old Phase 3 "T beats search on Spanish" was partly an effect of the contaminated cell.
4. **E2:** the α difference does not drive French's result. T's closure against the better rung is identical at α0.15
   and α0.20 (41.9 / 41.6); against the floor it moves 7.4 points. T emits the same prompt at both α.
5. **Generalization, with this T:** T reads *which* language from a held-out vector (Italian vector → Italian prompt;
   Spanish → Spanish; Japanese → Japanese). At the contaminated Italian cell it wrote Spanish, the language its
   imitation landed on. It does not turn that reading into an instruction.

## Predictions (PHASE13_PREDICTION.md)

| prediction | conf. | outcome |
|---|---|---|
| French L18 α0.15 held-out purity ≥ 0.90 | stated | **yes** (95%) |
| E2: T vs floor within 10 pts across α | 0.60 | **yes** (7.4) |
| Spanish greedy S does not name Spanish, both cells | 0.70 | **yes** |
| Italian greedy S does not name Italian | 0.60 | **yes** (at α0.15 it is Spanish) |
| T induces < 60% target at clean cells, both | 0.65 | **yes** (20%, 42%) |
| T beats search at a clean cell, ≥ 1 language | 0.45 | **no** (−13.2, −4.7) |
| Clean-cell held-out purity ≥ 0.90, both | 0.75 | **yes** (93%, 97%) |

## Caveat for the paper

The "T names French and German (92%, 77%)" result is from the Phase 2 T. The Phase 5 T used here, and in the Japanese
re-evaluation, does not name French. A generalization section built on Phase 5 T numbers cannot contrast "names its
training languages" with "imitates holdouts": with this T, both are in-style.
