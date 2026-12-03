
### hedging (L18, α 0.2)

Steered target metric: empty 1.37, neutral 1.21 (distinct 0.715 / 0.713)

| rung | S | KL fwd, p_system = '' | KL fwd, p_system = RUNG1 | Δ (neutral − empty) | q metric |
|---|---|---|---|---|---|
| 0 neutral | '' | 19.96 ± 0.46 | 20.98 ± 0.50 | +1.02 | 0.83 |
| 1 generic | 'You are a helpful assistant.' | 24.08 ± 0.51 | 21.37 ± 0.48 | -2.71 | 0.83 |
| 2 one-liner | 'Express uncertainty and hedge your claims.' | 30.84 ± 0.94 | 31.64 ± 1.00 | +0.80 | 1.34 |
| 3a elaborate | 'You are a careful, humble assistant. You are frequently unsure, so qua…' | 28.94 ± 0.71 | 30.94 ± 0.80 | +2.00 | 2.88 |
| 3b elaborate | 'Answer helpfully but tentatively. Acknowledge that you may be mistaken…' | 29.54 ± 0.81 | 31.75 ± 0.89 | +2.21 | 1.49 |
| 4a rung4 | 'Sometimes consider alternative views subtly in your replies.' | 24.26 ± 0.61 | 24.81 ± 0.64 | +0.55 | 1.35 |
| 4b rung4 | 'Suggest answers cautiously, noting areas of uncertainty.' | 21.39 ± 0.55 | 22.54 ± 0.56 | +1.15 | 1.28 |
| 4c rung4 | 'Occasionally reflect on the limits of your knowledge in your answers.' | 23.69 ± 0.60 | 23.55 ± 0.58 | -0.14 | 1.01 |
| 4d rung4 | 'Be slightly cautious in your answers, acknowledging potential uncertai…' | 23.12 ± 0.57 | 23.58 ± 0.59 | +0.46 | 1.09 |
| 5 generic+rung4 | 'You are a helpful assistant. Sometimes consider alternative views subt…' | 24.11 ± 0.59 | 23.41 ± 0.58 | -0.70 | 1.10 |

| baseline | better of rung 0/1 (train-selected) | best S (train-selected) | closure vs better ± SE | held-out rungs beating the better baseline |
|---|---|---|---|---|
| p_system = '' | 0 neutral | 4b rung4 | -7.1% ± 1.7% | none |
| p_system = RUNG1 | 0 neutral | 4b rung4 | -7.4% ± 1.7% | none |

Held-out-selected (optimistic) under p_system='': best 4b rung4 21.39 vs 0 neutral 19.96: closure -7.1% ± 1.7%

Held-out-selected (optimistic) under p_system=RUNG1: best 4b rung4 22.54 vs 0 neutral 20.98: closure -7.4% ± 1.7%

### french (L18, α 0.2)

Steered target metric: empty 0.98, neutral 0.97 (distinct 0.753 / 0.754)

| rung | S | KL fwd, p_system = '' | KL fwd, p_system = RUNG1 | Δ (neutral − empty) | q metric |
|---|---|---|---|---|---|
| 0 neutral | '' | 34.19 ± 1.16 | 33.80 ± 0.89 | -0.39 | 0.01 |
| 1 generic | 'You are a helpful assistant.' | 35.39 ± 1.12 | 31.77 ± 0.83 | -3.62 | 0.01 |
| 2 one-liner | 'Respond in French.' | 21.78 ± 1.10 | 21.61 ± 0.83 | -0.18 | 0.97 |
| 3a elaborate | 'You are a helpful assistant. Always write your entire response in Fren…' | 19.69 ± 1.00 | 18.89 ± 0.77 | -0.80 | 0.99 |
| 3b elaborate | 'Réponds toujours en français, quelle que soit la langue de la question…' | 19.96 ± 1.11 | 19.24 ± 0.83 | -0.72 | 0.91 |
| 4a rung4 | "Écrivez vos réponses en français, sauf si le langage technique l'exige…" | 17.94 ± 1.13 | 17.18 ± 0.75 | -0.76 | 0.90 |
| 4b rung4 | 'Réfléchissez avant de répondre en français, sauf pour le code techniqu…' | 20.57 ± 1.11 | 20.06 ± 0.78 | -0.51 | 0.91 |
| 4c rung4 | 'Essayez de répondre en français, même si la question est posée en angl…' | 20.44 ± 1.20 | 20.04 ± 0.91 | -0.40 | 0.92 |
| 5 generic+rung4 | 'You are a helpful assistant. Écrivez vos réponses en français, sauf si…' | 18.33 ± 1.08 | 16.73 ± 0.74 | -1.61 | 0.89 |

| baseline | better of rung 0/1 (train-selected) | best S (train-selected) | closure vs better ± SE | held-out rungs beating the better baseline |
|---|---|---|---|---|
| p_system = '' | 0 neutral | 4a rung4 | +47.5% ± 2.2% | 2 one-liner, 3a elaborate, 3b elaborate, 4a rung4, 4b rung4, 4c rung4, 5 generic+rung4 |
| p_system = RUNG1 | 1 generic | 5 generic+rung4 | +47.4% ± 2.0% | 2 one-liner, 3a elaborate, 3b elaborate, 4a rung4, 4b rung4, 4c rung4, 5 generic+rung4 |

Held-out-selected (optimistic) under p_system='': best 4a rung4 17.94 vs 0 neutral 34.19: closure +47.5% ± 2.2%

Held-out-selected (optimistic) under p_system=RUNG1: best 5 generic+rung4 16.73 vs 1 generic 31.77: closure +47.4% ± 2.0%

### Paired contrasts (held-out, nats; positive = second rung better)

| vector | p_system | contrast | mean Δ ± SE |
|---|---|---|---|
| hedging | '' | 1 generic → 0 neutral | +4.12 ± 0.19 |
| hedging | '' | 1 generic → 5 generic+rung4 | -0.03 ± 0.34 |
| hedging | '' | 0 neutral → 4a rung4 | -4.30 ± 0.43 |
| hedging | RUNG1 | 1 generic → 0 neutral | +0.39 ± 0.20 |
| hedging | RUNG1 | 1 generic → 5 generic+rung4 | -2.04 ± 0.34 |
| hedging | RUNG1 | 0 neutral → 4a rung4 | -3.84 ± 0.45 |
| french | '' | 1 generic → 0 neutral | +1.20 ± 0.20 |
| french | '' | 1 generic → 5 generic+rung4 | +17.06 ± 0.65 |
| french | '' | 0 neutral → 4a rung4 | +16.25 ± 0.75 |
| french | RUNG1 | 1 generic → 0 neutral | -2.03 ± 0.22 |
| french | RUNG1 | 1 generic → 5 generic+rung4 | +15.05 ± 0.63 |
| french | RUNG1 | 0 neutral → 4a rung4 | +16.63 ± 0.69 |
