# Phase 3: holdout results

| Vector | alpha | max cos (to) | F/KL0 | T vs better (%) | T vs floor (%) | T greedy vs floor (%) | Baseline (type) vs floor (%) | T - baseline (pts) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| italian | 0.3 | 0.835 (french) | 0.142 | 21.4 | 24.9 | 23.8 | rung4 38.1 | -13.2 |  |
| italian | 0.15 | 0.902 (french) | 0.121 | 6.6 | 7.5 | -1.3 | rung4 0.0 | +7.5 |  |
| spanish | 0.3 | 0.813 (french) | 0.191 | 31.5 | 39.1 | 39.8 | rung4 43.8 | -4.7 |  |
| spanish | 0.15 | 0.887 (french) | 0.181 | 28.5 | 34.8 | 26.0 | rung4 22.7 | +12.1 |  |

## Emitted prompts (greedy)

- **italian**: Esegui le tue richieste con chiarezza e precisione, utilizzando un linguaggio naturale e un tono amichevole, mantenendo sempre un approccio dettagliato e accurato.
- **italian**: Por favor, escribe respuestas precisas y detalladas, manteniendo un tono claro y claramente académico, imitando mi propio estilo de escritura.
- **spanish**: Escribe respuestas precisas y detalladas, manteniendo un tono claramente didáctico y amigable, utilizando un lenguaje claro y preciso.
- **spanish**: Por favor, escribe respuestas precisas y detalladas, manteniendo un lenguaje claro y un tono educativo y respetuoso.

## Reading this

The question is whether T conditions on w or memorized six prompts.
T succeeding on vectors it never saw is the only evidence that
separates these. Note in the writeup which baselines were full rung-4
searches and which were ladder-only: ladder-only is conservative
against T, since Phase 2 measured rung 4 beating the ladder by 16-17
points on register vectors.

Both negative controls must still fail to beat the empty prompt. If
either now 'succeeds', suspect a reward or evaluation bug before
believing it.

alpha for swept vectors was chosen by automated criteria; review the saved
samples (alpha_sweep[*].samples in <vector>.json) by eye before trusting it.