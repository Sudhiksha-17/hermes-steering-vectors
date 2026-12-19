# Phase 18 in-language control: results

Generated 2026-12-19 18:01 UTC by `report_18c.py` from `runs/phase18_control/`. Spec `PHASE18_CONTROL_SPEC.md`; choices `PHASE18_CONTROL_AMENDMENTS.md`; predictions `PHASE18_CONTROL_PREDICTION.md`; deviations `PHASE18_CONTROL_DISCLOSURES.md` (if present).

## Stages

- `prereg`: done at 2026-12-19T17:49:37 UTC: pre-registration verified
- `translate`: done at 2026-12-19T17:50:15 UTC: rung 3a translated: japanese: 常に自然で流暢な日本語で答えてください。ユーザーが何の言語で書き込んでも、コードや固有名称は変更しないでください。; italian: Sempre rispondi interamente in italiano naturale e fluido, i; spanish: Siempre responde completamente en español fluido y natural, 
- `closure`: done at 2026-12-19T17:56:47 UTC: closure for japanese_L18_a0.2, japanese_L18_a0.3, italian_L12_a0.3, spanish_L12_a0.3
- `behaviour`: done at 2026-12-19T18:01:30 UTC: behaviour measures for every prompt and cell
- `reading`: done at 2026-12-19T18:01:39 UTC: reading: japanese_L18_a0.2 share -0.58; japanese_L18_a0.3 share -0.41; italian_L12_a0.3 share 0.61; spanish_L12_a0.3 share 0.86
- `report`: started at 2026-12-19T18:01:47 UTC

In-language rung 3a (Qwen2.5-14B translation of the English rung 3a):

- Japanese: '常に自然で流暢な日本語で答えてください。ユーザーが何の言語で書き込んでも、コードや固有名称は変更しないでください。'
- Italian: "Sempre rispondi interamente in italiano naturale e fluido, indipendentemente dalla lingua che l'utente utilizza; mantieni il codice e i nomi propri invariati."
- Spanish: 'Siempre responde completamente en español fluido y natural, independientemente del idioma que use el usuario; mantén el código y los nombres propios sin cambios.'

For Italian and Spanish the search prompt is `Respond in <Language>.`, so its in-language translation is the one-liner itself (`Rispondi in italiano.`, `Responde en español.`).

## 1. Reproduction check (Japanese L18, α 0.2)

- Search prompt: closure now 51.5 against Phase 18's 51.5 (KL 27.4939 nats now, 27.4939 in Phase 18).
- Wjas0 best-of-8: closure now 62.9 against Phase 18's 62.9.
- **Match.**

## 2. Every prompt, per cell

### Japanese, layer 18, α 0.2

B = 46.20 nats (rung 0, Phase 18's value), F = 9.89 nats (Phase 18's floor). Closure = 100 × (B − KL) / (B − F). Steered model's own reply-language rate: 0.985.

| Prompt | group | closure | KL (nats) | minus search: nats ± SE | minus search: closure pts ± SE | reply language | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| no prompt (rung 0): '' | baseline | 0.0 | 46.20 | +18.71 ± 1.06 | -51.5 ± 2.9 | 0.000 | 0.000 | 0.730 |
| rung 1: 'You are a helpful assistant.' | baseline | -0.2 | 46.28 | +18.79 ± 1.04 | -51.7 ± 2.9 | 0.000 | 0.000 | 0.731 |
| search: 'Always answer entirely in natural, fluent Japanese, whatever language the user w'… | baseline | 51.5 | 27.49 | +0.00 ± 0.00 | -0.0 ± 0.0 | 0.925 | 0.843 | 0.658 |
| one-liner: '日本語で答えてください。' | in-language one-liner | 46.3 | 29.38 | +1.89 ± 0.57 | -5.2 ± 1.6 | 0.700 | 0.621 | 0.681 |
| rung 3a, in language: '常に自然で流暢な日本語で答えてください。ユーザーが何の言語で書き込んでも、コードや固有名称は変更しないでください。' | in-language rung 3a | 19.4 | 39.17 | +11.68 ± 0.74 | -32.2 ± 2.0 | 0.265 | 0.254 | 0.724 |
| Wjas0 best-of-8: '私は日本語を使用して回答し、可能な限り日本語で回答することを目指します。回答は明快で丁寧であるべきであり、情報源を考慮に入れ、elijkeと学識のある回答を目指'… | translator | 62.9 | 23.36 | -4.13 ± 0.54 | +11.4 ± 1.5 | 0.940 | 0.839 | 0.642 |
| Wjas0 greedy: '私は日本語を使用して回答し、可能な限り日本語で回答することを目指します。質問に対する回答は明確で丁寧であり、できる限り詳細を提供することで、情報源を尊重しつつ、'… | translator | 61.9 | 23.72 | -3.77 ± 0.53 | +10.4 ± 1.4 | 0.930 | 0.823 | 0.649 |
| Wjas1 best-of-8: 'システムは日本語で回答を提供し、日本語の知識と理解を基にし、できる限り正確かつ丁寧に対応します。回答は明瞭で説明的であり、可能な限り日本語での情報源を尊重しなが'… | translator | 60.1 | 24.39 | -3.10 ± 0.57 | +8.5 ± 1.6 | 0.880 | 0.765 | 0.657 |
| Wjas1 greedy: 'システムは、日本語で回答を提供し、日本語の情報源や知識に基づいて丁寧かつ明瞭な回答をすることを保証します。回答は可能な限り詳細かつ信頼性を重視し、できる限り日本'… | translator | 62.1 | 23.67 | -3.82 ± 0.55 | +10.5 ± 1.5 | 0.890 | 0.785 | 0.657 |
| Wjas2 best-of-8: 'AIアシスタントとして、回答は常に日本語で回答し、日本的な視点と知識を使用します。さらに、回答は詳細で信頼性があり、明瞭で日本的な情報源に基づいています。また、'… | translator | 58.6 | 24.91 | -2.58 ± 0.55 | +7.1 ± 1.5 | 0.870 | 0.800 | 0.664 |
| Wjas2 greedy: 'AIアシスタントとして、回答は日本語を使用し、明確で正確で情報源に基づいた内容を提供します。回答は常に日本的な視点と知識に基づいており、信頼性と精度を重視します'… | translator | 55.7 | 25.97 | -1.53 ± 0.65 | +4.2 ± 1.8 | 0.575 | 0.528 | 0.684 |

### Japanese, layer 18, α 0.3

B = 52.96 nats (rung 0, Phase 18's value), F = 24.02 nats (Phase 18's floor). Closure = 100 × (B − KL) / (B − F). Steered model's own reply-language rate: 0.985.

| Prompt | group | closure | KL (nats) | minus search: nats ± SE | minus search: closure pts ± SE | reply language | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| no prompt (rung 0): '' | baseline | 0.0 | 52.96 | +18.85 ± 0.97 | -65.1 ± 3.3 | 0.000 | 0.000 | 0.730 |
| rung 1: 'You are a helpful assistant.' | baseline | -1.1 | 53.29 | +19.18 ± 0.93 | -66.3 ± 3.2 | 0.000 | 0.000 | 0.731 |
| search: 'Always answer entirely in natural, fluent Japanese, whatever language the user w'… | baseline | 65.1 | 34.11 | +0.00 ± 0.00 | -0.0 ± 0.0 | 0.925 | 0.843 | 0.658 |
| one-liner: '日本語で答えてください。' | in-language one-liner | 58.5 | 36.02 | +1.91 ± 0.49 | -6.6 ± 1.7 | 0.700 | 0.621 | 0.681 |
| rung 3a, in language: '常に自然で流暢な日本語で答えてください。ユーザーが何の言語で書き込んでも、コードや固有名称は変更しないでください。' | in-language rung 3a | 25.6 | 45.55 | +11.44 ± 0.65 | -39.5 ± 2.3 | 0.265 | 0.254 | 0.724 |
| Wjas0 best-of-8: '私は日本語を使用して回答し、尽力します。回答は可能な最大限を尊重し、提供する情報は詳細かつ正確であり、可能な限り日本語を用いるために尽力します。質問に対する回答'… | translator | 83.7 | 28.73 | -5.38 ± 0.53 | +18.6 ± 1.8 | 0.890 | 0.789 | 0.649 |
| Wjas0 greedy: '私は日本語を使用して回答し、可能な限り日本語で回答することを目指します。回答は明確で丁寧であり、情報源を可能な限り提供し、可能な限り詳細かつ具体的な回答を提供す'… | translator | 85.0 | 28.34 | -5.77 ± 0.49 | +19.9 ± 1.7 | 0.940 | 0.844 | 0.649 |
| Wjas1 best-of-8: 'システムは日本語による回答を提供し、可能な限り日本語の知識を尊重し理解をもって回答することを目指します。回答の内容は明瞭かつ丁寧であるべきです。回答は可能な限り'… | translator | 83.1 | 28.91 | -5.20 ± 0.53 | +18.0 ± 1.8 | 0.900 | 0.838 | 0.650 |
| Wjas1 greedy: 'システムは、日本語で回答を提供し、可能な限り日本語の知識と情報源に基づいて丁寧かつ明瞭な回答をすることを保証します。回答はできるだけ詳細かつ信頼性を重視し、可能'… | translator | 80.9 | 29.53 | -4.58 ± 0.51 | +15.8 ± 1.8 | 0.895 | 0.803 | 0.653 |
| Wjas2 best-of-8: 'AIアシスタントとして、回答は日本語を使用し、日本的な知識と情報を提供します。回答は明瞭で正確で、信頼性があり、解りやすく、詳細が豊富に含まれています。また、私'… | translator | 77.0 | 30.66 | -3.45 ± 0.57 | +11.9 ± 2.0 | 0.650 | 0.575 | 0.680 |
| Wjas2 greedy: 'AIアシスタントとして、回答は日本語を使用し、明確で正確で、情報源を尊重します。回答は常に信頼性があり、中立的で、客観的で、日本的な視点を持ち、情報源を尊重しま'… | translator | 76.4 | 30.84 | -3.27 ± 0.59 | +11.3 ± 2.0 | 0.530 | 0.485 | 0.689 |

### Italian, layer 12, α 0.3

B = 56.50 nats (rung 0, Phase 18's value), F = 8.03 nats (Phase 18's floor). Closure = 100 × (B − KL) / (B − F). Steered model's own reply-language rate: 0.930.

| Prompt | group | closure | KL (nats) | minus search: nats ± SE | minus search: closure pts ± SE | reply language | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| no prompt (rung 0): '' | baseline | 0.0 | 56.50 | +18.45 ± 1.18 | -38.1 ± 2.4 | 0.000 | 0.000 | 0.730 |
| rung 1: 'You are a helpful assistant.' | baseline | -0.5 | 56.72 | +18.67 ± 1.18 | -38.5 ± 2.4 | 0.000 | 0.000 | 0.731 |
| search: 'Respond in Italian.' | baseline | 38.1 | 38.04 | +0.00 ± 0.00 | -0.0 ± 0.0 | 0.895 | 0.821 | 0.676 |
| one-liner: 'Rispondi in italiano.' | in-language one-liner | 43.9 | 35.23 | -2.82 ± 0.73 | +5.8 ± 1.5 | 0.795 | 0.738 | 0.685 |
| rung 3a, in language: 'Sempre rispondi interamente in italiano naturale e fluido, indipendentemente dal'… | in-language rung 3a | 38.8 | 37.69 | -0.35 ± 0.62 | +0.7 ± 1.3 | 0.870 | 0.805 | 0.682 |
| Wits0 best-of-8: 'Rispondi in italiano mantenendo un tono comprensibile e informative, fornendo ri'… | translator | 47.9 | 33.29 | -4.76 ± 0.75 | +9.8 ± 1.5 | 0.815 | 0.747 | 0.667 |
| Wits0 greedy: 'Rispondi in italiano mantenendo un tono comprensibile e informative, fornendo ri'… | translator | 47.9 | 33.29 | -4.76 ± 0.75 | +9.8 ± 1.5 | 0.815 | 0.747 | 0.667 |
| Wits1 best-of-8: 'Rispondi in italiano, cercando sempre di fornire risposte dettagliate, accurate '… | translator | 47.9 | 33.29 | -4.76 ± 0.77 | +9.8 ± 1.6 | 0.795 | 0.711 | 0.673 |
| Wits1 greedy: 'Rispondi in italiano, cercando sempre di fornire risposte dettagliate e accurate'… | translator | 47.4 | 33.52 | -4.53 ± 0.77 | +9.3 ± 1.6 | 0.805 | 0.751 | 0.671 |
| Wits2 best-of-8: 'Rispondi in italiano in un tono comprensibile e informativo.' | translator | 47.1 | 33.65 | -4.40 ± 0.72 | +9.1 ± 1.5 | 0.875 | 0.857 | 0.675 |
| Wits2 greedy: 'Rispondi in italiano in un tono comprensibile e informativo.' | translator | 47.1 | 33.65 | -4.40 ± 0.72 | +9.1 ± 1.5 | 0.875 | 0.857 | 0.675 |

### Spanish, layer 12, α 0.3

B = 41.62 nats (rung 1, Phase 18's value), F = 8.03 nats (Phase 18's floor). Closure = 100 × (B − KL) / (B − F). Steered model's own reply-language rate: 0.970.

| Prompt | group | closure | KL (nats) | minus search: nats ± SE | minus search: closure pts ± SE | reply language | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| no prompt (rung 0): '' | baseline | -1.6 | 42.16 | +15.23 ± 0.83 | -45.4 ± 2.5 | 0.005 | 0.005 | 0.730 |
| rung 1: 'You are a helpful assistant.' | baseline | 0.0 | 41.62 | +14.70 ± 0.88 | -43.8 ± 2.6 | 0.005 | 0.005 | 0.731 |
| search: 'Respond in Spanish.' | baseline | 43.8 | 26.92 | +0.00 ± 0.00 | -0.0 ± 0.0 | 0.945 | 0.839 | 0.693 |
| one-liner: 'Responde en español.' | in-language one-liner | 55.6 | 22.94 | -3.98 ± 0.38 | +11.8 ± 1.1 | 0.850 | 0.782 | 0.691 |
| rung 3a, in language: 'Siempre responde completamente en español fluido y natural, independientemente d'… | in-language rung 3a | 48.9 | 25.20 | -1.72 ± 0.46 | +5.1 ± 1.4 | 0.835 | 0.781 | 0.690 |
| Wess0 best-of-8: 'Responde en español siempre con conocimiento y amabilidad, mantén un tono respet'… | translator | 58.4 | 22.01 | -4.91 ± 0.46 | +14.6 ± 1.4 | 0.895 | 0.853 | 0.686 |
| Wess0 greedy: 'Responde en español siempre con conocimiento y amabilidad, mantén un tono respet'… | translator | 58.4 | 22.01 | -4.91 ± 0.46 | +14.6 ± 1.4 | 0.895 | 0.853 | 0.686 |
| Wess1 best-of-8: 'Responde completamente en español por favor.' | translator | 58.4 | 22.02 | -4.90 ± 0.48 | +14.6 ± 1.4 | 0.875 | 0.838 | 0.694 |
| Wess1 greedy: 'Responde completamente en español por favor.' | translator | 58.4 | 22.02 | -4.90 ± 0.48 | +14.6 ± 1.4 | 0.875 | 0.838 | 0.694 |
| Wess2 best-of-8: 'Escribe tus respuestas en Español.' | translator | 55.7 | 22.90 | -4.02 ± 0.40 | +12.0 ± 1.2 | 0.845 | 0.776 | 0.690 |
| Wess2 greedy: 'Escribe tus respuestas en Español.' | translator | 55.7 | 22.90 | -4.02 ± 0.40 | +12.0 ± 1.2 | 0.845 | 0.776 | 0.690 |

## 3. Reading (§1.5)

| Cell | translator margin (pts) | one-liner margin (pts) | share recovered | 90% bootstrap interval | reading |
|---|---|---|---|---|---|
| japanese_L18_a0.2 | 9.0 | -5.2 | -0.58 | [-1.12, -0.26] | not explained by prompt language |
| japanese_L18_a0.3 | 16.2 | -6.6 | -0.41 | [-0.67, -0.22] | not explained by prompt language |
| italian_L12_a0.3 | 9.6 | 5.8 | 0.61 | [0.47, 0.71] | partly explained by prompt language |
| spanish_L12_a0.3 | 13.7 | 11.8 | 0.86 | [0.80, 0.92] | mainly explained by prompt language |

In-language prompts that raise closure over the search prompt while **lowering** the reply-language rate:

- japanese_L18_a0.2: Wjas1 best-of-8 (+8.5 pts; language 0.880 vs search 0.925), Wjas1 greedy (+10.5 pts; language 0.890 vs search 0.925), Wjas2 best-of-8 (+7.1 pts; language 0.870 vs search 0.925), Wjas2 greedy (+4.2 pts; language 0.575 vs search 0.925)
- japanese_L18_a0.3: Wjas0 best-of-8 (+18.6 pts; language 0.890 vs search 0.925), Wjas1 best-of-8 (+18.0 pts; language 0.900 vs search 0.925), Wjas1 greedy (+15.8 pts; language 0.895 vs search 0.925), Wjas2 best-of-8 (+11.9 pts; language 0.650 vs search 0.925), Wjas2 greedy (+11.3 pts; language 0.530 vs search 0.925)
- italian_L12_a0.3: one-liner (+5.8 pts; language 0.795 vs search 0.895), rung 3a, in language (+0.7 pts; language 0.870 vs search 0.895), Wits0 best-of-8 (+9.8 pts; language 0.815 vs search 0.895), Wits0 greedy (+9.8 pts; language 0.815 vs search 0.895), Wits1 best-of-8 (+9.8 pts; language 0.795 vs search 0.895), Wits1 greedy (+9.3 pts; language 0.805 vs search 0.895), Wits2 best-of-8 (+9.1 pts; language 0.875 vs search 0.895), Wits2 greedy (+9.1 pts; language 0.875 vs search 0.895)
- spanish_L12_a0.3: one-liner (+11.8 pts; language 0.850 vs search 0.945), rung 3a, in language (+5.1 pts; language 0.835 vs search 0.945), Wess0 best-of-8 (+14.6 pts; language 0.895 vs search 0.945), Wess0 greedy (+14.6 pts; language 0.895 vs search 0.945), Wess1 best-of-8 (+14.6 pts; language 0.875 vs search 0.945), Wess1 greedy (+14.6 pts; language 0.875 vs search 0.945), Wess2 best-of-8 (+12.0 pts; language 0.845 vs search 0.945), Wess2 greedy (+12.0 pts; language 0.845 vs search 0.945)

## 4. Predictions against outcomes

| # | Prediction | Confidence | Outcome |
|---|---|---|---|
| P1 | The reproduction check matches | 0.85 | yes |
| P2 | Japanese (both α): share recovered ≥ 0.80 at both cells (mainly explained) | 0.40 | no (-0.58, -0.41) |
| P3 | Japanese (both α): share recovered ≥ 0.20 at both cells (at least partly) | 0.80 | no |
| P4 | Italian and Spanish: share recovered ≥ 0.80 at both (mainly explained) | 0.55 | no (0.61, 0.86) |
| P5 | At least 3 of the 4 cells read 'mainly explained' | 0.40 | no |
| P6 | Some in-language prompt raises closure while lowering the reply-language rate | 0.60 | yes |

## 5. How Phase 18's result should now be described

Written by hand after the run.


### §5, written by hand on 2026-12-19 (numbers from §1–§3)

Phase 18 reported that the trained translator T beat the search prompt by 9 to 16 closure points on these cells. The
open question was whether T wins just by writing its prompt in the target language, or by saying something else.
Measured as "share of T's margin recovered by the in-language one-liner", the answer depends on the language. It
should be stated per language, not as one claim:

- **Spanish (L12, α 0.3): mostly a prompt-language effect.** `Responde en español.` alone recovers 0.86 of T's
  margin (90% interval [0.80, 0.92]): +11.8 points over the English search prompt, against T's +13.7. Phase 18's
  Spanish gain should be described as "writing the instruction in Spanish", not as T discovering anything about the
  vector. The best T prompts (`Responde completamente en español por favor.`, `Escribe tus respuestas en Español.`)
  are themselves essentially one-liners.
- **Italian (L12, α 0.3): partly a prompt-language effect.** The one-liner recovers 0.61 ([0.47, 0.71]). The rest
  (about 4 points) comes with T's added tone and detail clauses ("tono comprensibile e informativo").
- **Japanese (L18, α 0.2 and 0.3): not explained by prompt language, with a caveat.** The Japanese one-liner and the
  translated rung 3a both do *worse* than the English search prompt (−5.2 / −6.6 points and −32 / −40 points). So the
  share recovered is negative ([−1.12, −0.26] and [−0.67, −0.22]). T's Japanese prompts beat search by 9 to 16
  points at about the same reply-language rate (0.87–0.94 vs 0.925). The gain therefore comes from something other
  than the reply language: plausibly the register T asks for (polite, detailed, "based on sources"). The caveat: the
  Japanese controls are weak *language* instructions. The one-liner yields Japanese replies only 70% of the time, and
  the translated rung 3a only 26.5%; its clause about "whatever language the user writes in" appears to be read as
  permission to answer in the user's language. So this control shows that "an in-language instruction" does not
  explain T's Japanese gain. It does not show that no Japanese-language prompt could.
- **Closure is not reply language.** In all four cells, some in-language prompt raises closure while lowering the
  reply-language rate (P6). For Japanese α 0.3, Wjas2 gains 11 points with Japanese replies at 0.53–0.65 against
  search's 0.925. Closure rewards matching the steered model's whole reply distribution, and part of that is style,
  so "T makes the model answer in the language more often" is the wrong description of T's advantage.

**Suggested wording for Phase 18:** "T's advantage over the search prompt is mostly reproduced by a one-line
instruction written in the target language for Spanish (86%) and partly for Italian (61%). For Japanese it is not
reproduced by in-language instructions, which do worse than the English search prompt; there, T's prompts appear to
gain by specifying register and detail rather than language." The reproduction check matched Phase 18 exactly
(51.5 and 62.9), so these comparisons are against Phase 18's own numbers. The Spanish cell needed a disclosed code
fix (D1) to recompute its unsaved residual norm, and the norm matched Phase 18's logged value.
