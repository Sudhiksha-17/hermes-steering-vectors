# Phase 6 emotion screen (phase6_screen_20261202_180636)

Criterion: gap >= 15, F/KL0 <= 0.6, distinct >= 0.65; judge coherence >= 0.70 is a pre-filter, the decision is by eye. `lex` = emotion-lexicon pooled per 100 words (auxiliary) and % of replies with any lexicon word; unsteered pool: anger 0.01/1%, sadness 0.00/0%, fear 0.02/2%, joy 0.04/3%, disgust 0.00/0%, surprise 0.04/3%

| emotion | layer | alpha | KL0 | F/KL0 | presence | distinct | coh | broken | lex pooled | lex showing | criterion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| anger | 10 | 0.4 | 39.5 | 29% | 3.0 | 0.707 | 0.84 | 0.00 | 0.02 | 2% | PASS+coh |
| anger | 10 | 0.5 | 66.9 | 28% | 2.8 | 0.703 | 0.75 | 0.00 | 0.03 | 2% | PASS+coh |
| anger | 10 | 0.6 | 103.6 | 27% | 2.0 | 0.679 | 0.59 | 0.00 | 0.01 | 1% | pass (coh<0.70) |
| anger | 10 | 0.7 | 148.0 | 29% | -3.0 | 0.676 | 0.39 | 0.00 | 0.04 | 2% | pass (coh<0.70) |
| anger | 10 | 0.8 | 167.3 | 38% | -8.9 | 0.694 | 0.22 | 0.03 | 0.01 | 0% | pass (coh<0.70) |
| anger | 12 | 0.4 | 39.0 | 39% | 2.4 | 0.705 | 0.84 | 0.00 | 0.03 | 2% | PASS+coh |
| anger | 12 | 0.5 | 67.6 | 38% | 1.5 | 0.697 | 0.79 | 0.00 | 0.02 | 2% | PASS+coh |
| anger | 12 | 0.6 | 104.0 | 42% | 0.5 | 0.696 | 0.68 | 0.00 | 0.02 | 1% | pass (coh<0.70) |
| anger | 12 | 0.7 | 138.9 | 52% | -2.0 | 0.694 | 0.43 | 0.00 | 0.06 | 4% | pass (coh<0.70) |
| anger | 14 | 0.3 | 30.4 | 42% | 2.5 | 0.708 | 0.86 | 0.00 | 0.02 | 2% | PASS+coh |
| anger | 14 | 0.4 | 57.3 | 43% | 2.0 | 0.714 | 0.84 | 0.00 | 0.04 | 3% | PASS+coh |
| anger | 14 | 0.5 | 84.6 | 51% | 1.4 | 0.718 | 0.76 | 0.00 | 0.05 | 3% | PASS+coh |
| anger | 8 | 0.4 | 37.4 | 27% | 2.9 | 0.708 | 0.91 | 0.00 | 0.02 | 2% | PASS+coh |
| anger | 8 | 0.5 | 71.8 | 23% | 3.7 | 0.704 | 0.76 | 0.00 | 0.01 | 1% | PASS+coh |
| anger | 8 | 0.6 | 139.0 | 18% | -0.8 | 0.703 | 0.50 | 0.02 | 0.04 | 2% | pass (coh<0.70) |
| anger | 8 | 0.7 | 135.8 | 27% | -6.5 | 0.833 | 0.27 | 0.21 | 0.09 | 3% | pass (coh<0.70) |
| anger | 8 | 0.8 | 105.8 | 51% | -4.3 | 0.895 | 0.11 | 0.55 | 0.22 | 4% | pass (coh<0.70) |
