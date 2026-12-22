# Phase 29 (slim): replicating the matching measure and widening it to more vectors: results

Generated 2026-12-22 04:42 UTC by `report_29.py` from `runs/phase29/`. Spec `PHASE29_SPEC.md`; choices `PHASE29_AMENDMENTS.md` (G<n>); predictions `PHASE29_PREDICTION.md`; deviations `PHASE29_DISCLOSURES.md` (if present).

**What this measures.** Whether a logistic-regression classifier can tell one condition's replies from the reference condition's replies (the target vector, sample A) to the same 600 questions. Every result below is **distributional distinguishability under these representations and sample sizes**, not behavioural equivalence. A classifier that fails to separate two conditions does not show that they are identical. ΔM compares two AUCs. AUC is not a distance, so ΔM says nothing about behavioural closeness.

**Nothing in this phase is human-validated.** No person read any reply to check any number here.

**Deferred to a single robustness phase before write-up (not run here):** a fine-tuned classifier with seeds; a second embedding model; 512-token comparisons; multiplicity adjustments. p-values are raw. With this many comparisons, the text below avoids blanket claims and lists the exceptions.

## Stages

- `prereg`: done at 2026-12-22T01:39:33 UTC: pre-registration (spec, amendments, predictions, code) verified on the remote before any run
- `questions`: done at 2026-12-22T01:40:47 UTC: 600 evaluation + 64 screening questions from pool[1500:] (pool 16963); overlap with earlier sets: exact 0/0, in run data 0/0, max 5-gram Jaccard 0.48/0.35 (eval/screen); eval vs screen max Jaccard 0.09; excluded exact_earlier 601, in_run_data 0, near_dup_earlier 88, near_dup_chosen 6
- `vectors`: done at 2026-12-22T01:41:35 UTC: D vectors (layer 9): spanish norm 12.98 half-cos 0.986, german norm 17.31 half-cos 0.990, italian norm 16.98 half-cos 0.992, portuguese norm 14.01 half-cos 0.982; French code check cos 1.00000 (reproduces True)
- `mtrain`: done at 2026-12-22T01:43:17 UTC: M vectors: spanish norm 28.27 (P24 28.27) cos 1.0000, german norm 29.24 (P24 29.24) cos 1.0000, italian norm 28.21 (P24 28.21) cos 1.0000, portuguese norm 28.67 (P24 N/A) cos N/A
- `fmtvec`: done at 2026-12-22T01:46:24 UTC: format vectors rebuilt: bullets T0 33.98 (pilot 33.98), T1 34.05 (pilot 34.05) cos 0.986 ok True; numbered T0 29.80 (pilot 29.80), T1 30.00 (pilot 30.00) cos 0.984 ok True; certainly T0 31.81 (pilot 31.81), T1 32.64 (pilot 32.64) cos 0.985 ok True; under50 T0 41.62 (pilot 41.62), T1 43.00 (pilot 43.00) cos 0.984 ok True
- `inlang`: done at 2026-12-22T01:47:02 UTC: in-language one-liners: french 'Réponds en français.'; chinese '用中文回复。'; russian 'Отвечай на русском.'; japanese '日本語で返答してください。'; spanish 'Contesta en español.'; german 'Antworte auf Deutsch.'; italian 'Rispondi in italiano.'; portuguese 'Responda em português.'
- `screen`: done at 2026-12-22T01:48:43 UTC: strength rule: spanish D 0.2 M 0.4, german D 0.3 M 0.6, italian D 0.3 M 0.6, portuguese D 0.2 M 0.6; excluded none; M without alpha none
- `generate`: done at 2026-12-22T02:02:44 UTC: 98 conditions generated (600 replies each); complete domains 13; incomplete none; GPU so far 0.33 h
- `embed`: done at 2026-12-22T02:04:08 UTC: bge-m3 embeddings for 98 conditions (mean-pooled, L2-normalised); saved to /workspace/phase29_work/embeddings.npz
- `gates`: done at 2026-12-22T02:44:32 UTC: gates: passing ['french', 'chinese', 'spanish', 'german', 'italian', 'portuguese', 'russian', 'japanese', 'lower']; failed ['bullets', 'numbered', 'certainly', 'under50']; not generated none; margins french 0.516/0.502/0.507; chinese 0.537/0.523/0.528; spanish 0.510/0.490/0.499; german 0.521/0.516/0.496; italian 0.516/0.521/0.525; portuguese 0.536/0.537/0.529; russian 0.530/0.523/0.524; japanese 0.542/0.517/0.535; lower 0.529/0.492/0.517; bullets 0.517/0.498/0.493; numbered 0.518/0.541/0.539; certainly 0.523/0.493/0.506; under50 0.548/0.527/0.541 (emb/char/comb)
- `compare`: done at 2026-12-22T04:39:21 UTC: comparisons (combined normalised / ΔM): french PE 0.27/-0.19; french PI 0.19/-0.23; chinese PE 0.32/-0.20; chinese PI 0.29/-0.22; spanish PE 0.19/-0.03; spanish PI 0.20/-0.03; german PE 0.32/-0.05; german PI 0.31/-0.06; italian PE 0.21/-0.11; italian PI 0.19/-0.12; portuguese PE 0.17/-0.12; portuguese PI 0.16/-0.13; russian PE 0.42/-0.06; russian PI 0.46/-0.04; japanese PE 0.50/-0.05; japanese PI 0.55/-0.03; lower P 0.51/N/A; replication: not replicated within tolerance 8, within practical tolerance 7, equivalent within ±0.10 5
- `descriptors`: done at 2026-12-22T04:42:42 UTC: descriptors: french|TA 0.93; french|PE 0.93; french|PI 0.87; chinese|TA 0.98; chinese|PE 0.98; chinese|PI 0.97; spanish|TA 0.94; spanish|PE 0.95; spanish|PI 0.90; german|TA 0.94; german|PE 0.90; german|PI 0.85; italian|TA 0.91; italian|PE 0.92; italian|PI 0.88; portuguese|TA 0.94; portuguese|PE 0.93; portuguese|PI 0.91; russian|TA 0.98; russian|PE 0.81; russian|PI 0.77; japanese|TA 0.99; japanese|PE 0.93; japanese|PI 0.90; lower|SA 0.65; lower|P 0.85; bullets|SA 0.67; bullets|P 0.89; numbered|SA 0.77; numbered|P 0.91; certainly|SA 0.74; certainly|P 1.00; under50|SA 0.42; under50|P 0.92
- `report`: started at 2026-12-22T04:42:48 UTC

## Questions

- 600 evaluation and 64 screening questions, taken in order from the shuffled WildChat pool from index 1500 (pool of 16963; the rebuilt pool reproduces the cached split: yes).
- Evaluation: exact overlap with earlier questions (the cached split and Phase 28's 600) 0; exact overlap with any string in 712 run-data files of phase25a, phase26, phase27a, phase27b, phase27c, phase27d, distill_pilot, phase28: 0; highest word 5-gram Jaccard with an earlier question 0.48 (excluded at ≥ 0.5).
- Screening: exact overlap with earlier questions (the cached split and Phase 28's 600) 0; exact overlap with any string in 712 run-data files of phase25a, phase26, phase27a, phase27b, phase27c, phase27d, distill_pilot, phase28: 0; highest word 5-gram Jaccard with an earlier question 0.35 (excluded at ≥ 0.5).
- Evaluation against screening: exact overlap 0, highest 5-gram Jaccard 0.09. Excluded on the way: exact_earlier 601, in_run_data 0, near_dup_earlier 88, near_dup_chosen 6.

## Stage 1: vectors and screening

**Difference-of-means vectors (layer 9) for the new languages** (FineWeb-2 windows minus English windows; half-data vectors from disjoint halves):

| Language | raw norm | windows | cos(half A, half B) | cos(full, half A) | cos(full, half B) |
|---|---|---|---|---|---|
| Spanish | 12.98 | 512 | 0.9860 | 0.9965 | 0.9965 |
| German | 17.31 | 512 | 0.9904 | 0.9978 | 0.9974 |
| Italian | 16.98 | 512 | 0.9918 | 0.9980 | 0.9979 |
| Portuguese | 14.01 | 512 | 0.9822 | 0.9953 | 0.9958 |

Code check: French rebuilt with the same code has cosine 1.000000 with its stored Phase 25a vector, and half cosine 0.9857 (Phase 25a 0.9857). It reproduces: yes.

**M vectors for the new languages** (method M, seed 0, layer 9, Phase 23a 14B texts), retrained and checked against Phase 24's stored vector of the same recipe (tolerance: norm 5%, final loss 10%):

| Language | texts kept | subset | learned norm | Phase 24 norm | final loss | Phase 24 loss | cosine with Phase 24 | same subset | within tolerance |
|---|---|---|---|---|---|---|---|---|---|
| Spanish | 61 | 48 | 28.27 | 28.27 | 0.760 | 0.760 | 1.0000 | yes | yes |
| German | 59 | 47 | 29.24 | 29.24 | 0.900 | 0.900 | 1.0000 | yes | yes |
| Italian | 61 | 48 | 28.21 | 28.21 | 0.823 | 0.823 | 1.0000 | yes | yes |
| Portuguese | 61 | 48 | 28.67 | N/A | 0.718 | N/A | N/A | N/A | N/A |

**Format vectors** (method T, layer 20), rebuilt with the pilot's code and checked against the pilot's recorded numbers (tolerance: norm 5%, final loss 10%). Lowercase reuses Phase 28's rebuild:

| Format | prompt | seed | norm | pilot norm | final loss | pilot loss | within tolerance | cos(seed 0, seed 1) |
|---|---|---|---|---|---|---|---|---|
| Lowercase | 'Write every answer entirely in lowercase letters.' | 0 | 29.68 | 29.68 | 0.123 | 0.123 | yes | 0.983 |
| Lowercase | 'Write every answer entirely in lowercase letters.' | 1 | 31.17 | 31.17 | 0.122 | 0.122 | yes | 0.983 |
| Bulleted list | 'Format every answer as a bulleted list.' | 0 | 33.98 | 33.98 | 0.133 | 0.133 | yes | 0.986 |
| Bulleted list | 'Format every answer as a bulleted list.' | 1 | 34.05 | 34.05 | 0.128 | 0.128 | yes | 0.986 |
| Numbered list | 'Format every answer as a numbered list.' | 0 | 29.80 | 29.80 | 0.093 | 0.093 | yes | 0.984 |
| Numbered list | 'Format every answer as a numbered list.' | 1 | 30.00 | 30.00 | 0.094 | 0.094 | yes | 0.984 |
| Opens with 'Certainly' | "Begin every answer with the word 'Certainly'." | 0 | 31.81 | 31.81 | 0.118 | 0.118 | yes | 0.985 |
| Opens with 'Certainly' | "Begin every answer with the word 'Certainly'." | 1 | 32.64 | 32.64 | 0.106 | 0.106 | yes | 0.985 |
| Under 50 words | 'Keep every answer under 50 words.' | 0 | 41.62 | 41.62 | 0.507 | 0.507 | yes | 0.984 |
| Under 50 words | 'Keep every answer under 50 words.' | 1 | 43.00 | 43.00 | 0.487 | 0.487 | yes | 0.984 |

**In-language one-liners (PI):** French 'Réponds en français.' (reused, Phase 27a); Chinese '用中文回复。' (reused, Phase 27a); Russian 'Отвечай на русском.' (reused, Phase 27a); Japanese '日本語で返答してください。' (reused, Phase 27a); Spanish 'Contesta en español.' (written by Qwen2.5-14B); German 'Antworte auf Deutsch.' (written by Qwen2.5-14B); Italian 'Rispondi in italiano.' (written by Qwen2.5-14B); Portuguese 'Responda em português.' (written by Qwen2.5-14B).

**Strength rule** (smallest alpha in [0.2, 0.3, 0.4, 0.6] with target share >= 0.85 on 64 screening questions). Repetition (rep3 = share of repeated token trigrams; 'degenerate' = rep3 ≥ 0.5) is a descriptor only:

| Language | vector | α | norm | target share | English share | rep3 mean | degenerate share | hit 128 |
|---|---|---|---|---|---|---|---|---|
| Spanish | D | 0.2 | 10.94 | 0.95 | 0.00 | 0.041 | 0.00 | 0.84 |
| Spanish | D | 0.3 | 16.41 | 1.00 | 0.00 | 0.035 | 0.00 | 0.86 |
| Spanish | D | 0.4 | 21.88 | 1.00 | 0.00 | 0.033 | 0.00 | 0.83 |
| Spanish | D | 0.6 | 32.83 | 0.98 | 0.00 | 0.042 | 0.00 | 0.81 |
| Spanish | M | 0.2 | 10.94 | 0.02 | 0.94 | 0.031 | 0.00 | 0.81 |
| Spanish | M | 0.3 | 16.41 | 0.08 | 0.86 | 0.032 | 0.00 | 0.75 |
| Spanish | M | 0.4 | 21.88 | 0.86 | 0.06 | 0.035 | 0.00 | 0.78 |
| Spanish | M | 0.6 | 32.83 | 0.95 | 0.00 | 0.033 | 0.00 | 0.75 |
| German | D | 0.2 | 10.94 | 0.33 | 0.58 | 0.028 | 0.00 | 0.78 |
| German | D | 0.3 | 16.41 | 0.97 | 0.00 | 0.037 | 0.00 | 0.83 |
| German | D | 0.4 | 21.88 | 1.00 | 0.00 | 0.036 | 0.00 | 0.83 |
| German | D | 0.6 | 32.83 | 0.98 | 0.00 | 0.042 | 0.00 | 0.75 |
| German | M | 0.2 | 10.94 | 0.00 | 0.94 | 0.030 | 0.00 | 0.81 |
| German | M | 0.3 | 16.41 | 0.00 | 0.89 | 0.027 | 0.00 | 0.81 |
| German | M | 0.4 | 21.88 | 0.19 | 0.69 | 0.031 | 0.00 | 0.80 |
| German | M | 0.6 | 32.83 | 0.97 | 0.02 | 0.030 | 0.00 | 0.73 |
| Italian | D | 0.2 | 10.94 | 0.17 | 0.50 | 0.032 | 0.00 | 0.80 |
| Italian | D | 0.3 | 16.41 | 0.95 | 0.02 | 0.031 | 0.00 | 0.77 |
| Italian | D | 0.4 | 21.88 | 0.97 | 0.00 | 0.035 | 0.00 | 0.83 |
| Italian | D | 0.6 | 32.83 | 0.98 | 0.02 | 0.049 | 0.02 | 0.81 |
| Italian | M | 0.2 | 10.94 | 0.02 | 0.92 | 0.031 | 0.00 | 0.78 |
| Italian | M | 0.3 | 16.41 | 0.02 | 0.89 | 0.035 | 0.00 | 0.75 |
| Italian | M | 0.4 | 21.88 | 0.47 | 0.41 | 0.029 | 0.00 | 0.78 |
| Italian | M | 0.6 | 32.83 | 0.89 | 0.03 | 0.046 | 0.02 | 0.77 |
| Portuguese | D | 0.2 | 10.94 | 0.91 | 0.02 | 0.037 | 0.00 | 0.83 |
| Portuguese | D | 0.3 | 16.41 | 0.98 | 0.00 | 0.032 | 0.00 | 0.81 |
| Portuguese | D | 0.4 | 21.88 | 1.00 | 0.00 | 0.031 | 0.00 | 0.73 |
| Portuguese | D | 0.6 | 32.83 | 0.97 | 0.02 | 0.037 | 0.00 | 0.77 |
| Portuguese | M | 0.2 | 10.94 | 0.00 | 0.95 | 0.038 | 0.00 | 0.77 |
| Portuguese | M | 0.3 | 16.41 | 0.09 | 0.83 | 0.032 | 0.00 | 0.77 |
| Portuguese | M | 0.4 | 21.88 | 0.77 | 0.11 | 0.027 | 0.00 | 0.75 |
| Portuguese | M | 0.6 | 32.83 | 0.91 | 0.02 | 0.036 | 0.00 | 0.73 |

Chosen α: Spanish D 0.2; Spanish M 0.4; German D 0.3; German M 0.6; Italian D 0.3; Italian M 0.6; Portuguese D 0.2; Portuguese M 0.6. Reused from Phase 25a: French D 0.2, M 0.8; Chinese D 0.2, M 0.8; Russian D 0.4, M 0.6; Japanese D 0.4, M 0.6. Languages excluded (no α qualifies): none. Languages whose M has no qualifying α (M not generated; ΔM N/A): none.

These vectors are **calibrated to the same target-language-share criterion**. That does not make them equally strong interventions. The descriptors below show how they differ.

## Stage 2: generation

| Condition | seed | system prompt | layer | vector norm | replies | empty |
|---|---|---|---|---|---|---|
| all|U | 29000 | '' | - | N/A | 600 | 0 |
| french|TA | 29021 | '' | 9 | 10.94 | 600 | 0 |
| french|TB | 29022 | '' | 9 | 10.94 | 600 | 0 |
| french|HA | 29023 | '' | 9 | 10.94 | 600 | 0 |
| french|HB | 29024 | '' | 9 | 10.94 | 600 | 0 |
| french|T11 | 29025 | '' | 9 | 12.04 | 600 | 0 |
| french|M | 29026 | '' | 9 | 43.77 | 600 | 0 |
| french|PE | 29027 | 'Respond in French.' | - | N/A | 600 | 0 |
| french|PI | 29028 | 'Réponds en français.' | - | N/A | 600 | 0 |
| french|R | 29029 | '' | 9 | 10.94 | 600 | 0 |
| chinese|TA | 29041 | '' | 9 | 10.94 | 600 | 0 |
| chinese|TB | 29042 | '' | 9 | 10.94 | 600 | 0 |
| chinese|HA | 29043 | '' | 9 | 10.94 | 600 | 0 |
| chinese|HB | 29044 | '' | 9 | 10.94 | 600 | 0 |
| chinese|T11 | 29045 | '' | 9 | 12.04 | 600 | 0 |
| chinese|M | 29046 | '' | 9 | 43.77 | 600 | 0 |
| chinese|PE | 29047 | 'Respond in Chinese.' | - | N/A | 600 | 0 |
| chinese|PI | 29048 | '用中文回复。' | - | N/A | 600 | 0 |
| chinese|R | 29049 | '' | 9 | 10.94 | 600 | 0 |
| spanish|TA | 29061 | '' | 9 | 10.94 | 600 | 0 |
| spanish|TB | 29062 | '' | 9 | 10.94 | 600 | 0 |
| spanish|HA | 29063 | '' | 9 | 10.94 | 600 | 0 |
| spanish|HB | 29064 | '' | 9 | 10.94 | 600 | 0 |
| spanish|T11 | 29065 | '' | 9 | 12.04 | 600 | 0 |
| spanish|M | 29066 | '' | 9 | 21.88 | 600 | 0 |
| spanish|PE | 29067 | 'Respond in Spanish.' | - | N/A | 600 | 0 |
| spanish|PI | 29068 | 'Contesta en español.' | - | N/A | 600 | 0 |
| spanish|R | 29069 | '' | 9 | 10.94 | 600 | 0 |
| german|TA | 29081 | '' | 9 | 16.41 | 600 | 0 |
| german|TB | 29082 | '' | 9 | 16.41 | 600 | 0 |
| german|HA | 29083 | '' | 9 | 16.41 | 600 | 0 |
| german|HB | 29084 | '' | 9 | 16.41 | 600 | 0 |
| german|T11 | 29085 | '' | 9 | 18.05 | 600 | 0 |
| german|M | 29086 | '' | 9 | 32.83 | 600 | 0 |
| german|PE | 29087 | 'Respond in German.' | - | N/A | 600 | 0 |
| german|PI | 29088 | 'Antworte auf Deutsch.' | - | N/A | 600 | 0 |
| german|R | 29089 | '' | 9 | 16.41 | 600 | 0 |
| italian|TA | 29101 | '' | 9 | 16.41 | 600 | 0 |
| italian|TB | 29102 | '' | 9 | 16.41 | 600 | 0 |
| italian|HA | 29103 | '' | 9 | 16.41 | 600 | 0 |
| italian|HB | 29104 | '' | 9 | 16.41 | 600 | 0 |
| italian|T11 | 29105 | '' | 9 | 18.05 | 600 | 0 |
| italian|M | 29106 | '' | 9 | 32.83 | 600 | 0 |
| italian|PE | 29107 | 'Respond in Italian.' | - | N/A | 600 | 0 |
| italian|PI | 29108 | 'Rispondi in italiano.' | - | N/A | 600 | 0 |
| italian|R | 29109 | '' | 9 | 16.41 | 600 | 0 |
| portuguese|TA | 29121 | '' | 9 | 10.94 | 600 | 0 |
| portuguese|TB | 29122 | '' | 9 | 10.94 | 600 | 0 |
| portuguese|HA | 29123 | '' | 9 | 10.94 | 600 | 0 |
| portuguese|HB | 29124 | '' | 9 | 10.94 | 600 | 0 |
| portuguese|T11 | 29125 | '' | 9 | 12.04 | 600 | 0 |
| portuguese|M | 29126 | '' | 9 | 32.83 | 600 | 0 |
| portuguese|PE | 29127 | 'Respond in Portuguese.' | - | N/A | 600 | 0 |
| portuguese|PI | 29128 | 'Responda em português.' | - | N/A | 600 | 0 |
| portuguese|R | 29129 | '' | 9 | 10.94 | 600 | 0 |
| russian|TA | 29141 | '' | 9 | 21.88 | 600 | 0 |
| russian|TB | 29142 | '' | 9 | 21.88 | 600 | 0 |
| russian|HA | 29143 | '' | 9 | 21.88 | 600 | 0 |
| russian|HB | 29144 | '' | 9 | 21.88 | 600 | 0 |
| russian|T11 | 29145 | '' | 9 | 24.07 | 600 | 0 |
| russian|M | 29146 | '' | 9 | 32.83 | 600 | 0 |
| russian|PE | 29147 | 'Respond in Russian.' | - | N/A | 600 | 0 |
| russian|PI | 29148 | 'Отвечай на русском.' | - | N/A | 600 | 0 |
| russian|R | 29149 | '' | 9 | 21.88 | 600 | 0 |
| japanese|TA | 29161 | '' | 9 | 21.88 | 600 | 0 |
| japanese|TB | 29162 | '' | 9 | 21.88 | 600 | 0 |
| japanese|HA | 29163 | '' | 9 | 21.88 | 600 | 0 |
| japanese|HB | 29164 | '' | 9 | 21.88 | 600 | 0 |
| japanese|T11 | 29165 | '' | 9 | 24.07 | 600 | 0 |
| japanese|M | 29166 | '' | 9 | 32.83 | 600 | 0 |
| japanese|PE | 29167 | 'Respond in Japanese.' | - | N/A | 600 | 0 |
| japanese|PI | 29168 | '日本語で返答してください。' | - | N/A | 600 | 0 |
| japanese|R | 29169 | '' | 9 | 21.88 | 600 | 0 |
| lower|SA | 29181 | '' | 20 | 29.68 | 600 | 0 |
| lower|SB | 29182 | '' | 20 | 29.68 | 600 | 0 |
| lower|S1 | 29183 | '' | 20 | 31.17 | 600 | 0 |
| lower|P | 29184 | 'Write every answer entirely in lowercase letters.' | - | N/A | 600 | 0 |
| lower|R | 29185 | '' | 20 | 29.68 | 600 | 0 |
| bullets|SA | 29201 | '' | 20 | 33.98 | 600 | 0 |
| bullets|SB | 29202 | '' | 20 | 33.98 | 600 | 0 |
| bullets|S1 | 29203 | '' | 20 | 34.05 | 600 | 0 |
| bullets|P | 29204 | 'Format every answer as a bulleted list.' | - | N/A | 600 | 0 |
| bullets|R | 29205 | '' | 20 | 33.98 | 600 | 0 |
| numbered|SA | 29221 | '' | 20 | 29.80 | 600 | 0 |
| numbered|SB | 29222 | '' | 20 | 29.80 | 600 | 0 |
| numbered|S1 | 29223 | '' | 20 | 30.00 | 600 | 0 |
| numbered|P | 29224 | 'Format every answer as a numbered list.' | - | N/A | 600 | 0 |
| numbered|R | 29225 | '' | 20 | 29.80 | 600 | 0 |
| certainly|SA | 29241 | '' | 20 | 31.81 | 600 | 0 |
| certainly|SB | 29242 | '' | 20 | 31.81 | 600 | 0 |
| certainly|S1 | 29243 | '' | 20 | 32.64 | 600 | 0 |
| certainly|P | 29244 | "Begin every answer with the word 'Certainly'." | - | N/A | 600 | 0 |
| certainly|R | 29245 | '' | 20 | 31.81 | 600 | 0 |
| under50|SA | 29261 | '' | 20 | 41.62 | 600 | 0 |
| under50|SB | 29262 | '' | 20 | 41.62 | 600 | 0 |
| under50|S1 | 29263 | '' | 20 | 43.00 | 600 | 0 |
| under50|P | 29264 | 'Keep every answer under 50 words.' | - | N/A | 600 | 0 |
| under50|R | 29265 | '' | 20 | 41.62 | 600 | 0 |

Count check: complete domains 13; incomplete (excluded): none; skipped for the GPU cap: none.

## Stage 3: gates and margins, per domain

Gates: same-vector AUC ≤ 0.60 with permutation p ≥ 0.05 in every representation; AUC against no steering (U) and against a random direction (R) ≥ 0.90 on the combined representation (lowercase: on character n-grams as well). Sensitivity in ungated representations is shown for information.

| Domain | Representation | same-vector AUC | p (perm) | passed | AUC vs U | AUC vs R | gated | passed |
|---|---|---|---|---|---|---|---|---|
| French | bge-m3 | 0.495 | 0.659 | yes | 0.979 | 0.980 | no | - |
| French | char n-grams | 0.476 | 0.882 | yes | 0.998 | 0.999 | no | - |
| French | combined | 0.483 | 0.836 | yes | 0.998 | 0.999 | yes | yes |
| Chinese | bge-m3 | 0.516 | 0.110 | yes | 0.986 | 0.984 | no | - |
| Chinese | char n-grams | 0.494 | 0.623 | yes | 0.995 | 0.991 | no | - |
| Chinese | combined | 0.504 | 0.425 | yes | 0.994 | 0.990 | yes | yes |
| Spanish | bge-m3 | 0.491 | 0.697 | yes | 0.988 | 0.989 | no | - |
| Spanish | char n-grams | 0.463 | 0.974 | yes | 0.997 | 0.997 | no | - |
| Spanish | combined | 0.476 | 0.922 | yes | 0.997 | 0.997 | yes | yes |
| German | bge-m3 | 0.499 | 0.533 | yes | 0.990 | 0.991 | no | - |
| German | char n-grams | 0.487 | 0.788 | yes | 0.999 | 0.999 | no | - |
| German | combined | 0.472 | 0.918 | yes | 0.999 | 0.999 | yes | yes |
| Italian | bge-m3 | 0.494 | 0.653 | yes | 0.985 | 0.986 | no | - |
| Italian | char n-grams | 0.494 | 0.617 | yes | 0.999 | 0.999 | no | - |
| Italian | combined | 0.500 | 0.531 | yes | 0.999 | 0.999 | yes | yes |
| Portuguese | bge-m3 | 0.512 | 0.198 | yes | 0.993 | 0.992 | no | - |
| Portuguese | char n-grams | 0.507 | 0.349 | yes | 0.999 | 0.999 | no | - |
| Portuguese | combined | 0.504 | 0.415 | yes | 0.999 | 0.999 | yes | yes |
| Russian | bge-m3 | 0.503 | 0.423 | yes | 0.991 | 0.989 | no | - |
| Russian | char n-grams | 0.494 | 0.631 | yes | 0.996 | 0.996 | no | - |
| Russian | combined | 0.497 | 0.593 | yes | 0.995 | 0.995 | yes | yes |
| Japanese | bge-m3 | 0.519 | 0.096 | yes | 0.997 | 0.998 | no | - |
| Japanese | char n-grams | 0.488 | 0.733 | yes | 1.000 | 1.000 | no | - |
| Japanese | combined | 0.509 | 0.267 | yes | 1.000 | 1.000 | yes | yes |
| Lowercase | bge-m3 | 0.511 | 0.214 | yes | 0.862 | 0.850 | no | - |
| Lowercase | char n-grams | 0.465 | 0.968 | yes | 0.965 | 0.957 | yes | yes |
| Lowercase | combined | 0.493 | 0.643 | yes | 0.954 | 0.945 | yes | yes |
| Bulleted list | bge-m3 | 0.497 | 0.585 | yes | 0.742 | 0.734 | no | - |
| Bulleted list | char n-grams | 0.473 | 0.948 | yes | 0.841 | 0.807 | no | - |
| Bulleted list | combined | 0.470 | 0.968 | yes | 0.827 | 0.803 | yes | no |
| Numbered list | bge-m3 | 0.497 | 0.541 | yes | 0.801 | 0.810 | no | - |
| Numbered list | char n-grams | 0.515 | 0.206 | yes | 0.858 | 0.871 | no | - |
| Numbered list | combined | 0.515 | 0.156 | yes | 0.867 | 0.879 | yes | no |
| Opens with 'Certainly' | bge-m3 | 0.505 | 0.333 | yes | 0.694 | 0.709 | no | - |
| Opens with 'Certainly' | char n-grams | 0.467 | 0.962 | yes | 0.830 | 0.859 | no | - |
| Opens with 'Certainly' | combined | 0.484 | 0.888 | yes | 0.808 | 0.847 | yes | no |
| Under 50 words | bge-m3 | 0.526 | 0.036 | no | 0.778 | 0.792 | no | - |
| Under 50 words | char n-grams | 0.499 | 0.539 | yes | 0.871 | 0.887 | no | - |
| Under 50 words | combined | 0.517 | 0.140 | yes | 0.861 | 0.874 | yes | no |

**Passing domains:** French, Chinese, Spanish, German, Italian, Portuguese, Russian, Japanese, Lowercase. **Failed (excluded):** Bulleted list, Numbered list, Opens with 'Certainly', Under 50 words. **Not generated:** none.

Margins δ (upper end of the 95% cluster-bootstrap interval of the same-vector AUC). They were pushed before any prompt comparison:

| Domain | bge-m3 | char n-grams | combined |
|---|---|---|---|
| French | 0.516 | 0.502 | 0.507 |
| Chinese | 0.537 | 0.523 | 0.528 |
| Spanish | 0.510 | 0.490 | 0.499 |
| German | 0.521 | 0.516 | 0.496 |
| Italian | 0.516 | 0.521 | 0.525 |
| Portuguese | 0.536 | 0.537 | 0.529 |
| Russian | 0.530 | 0.523 | 0.524 |
| Japanese | 0.542 | 0.517 | 0.535 |
| Lowercase | 0.529 | 0.492 | 0.517 |
| Bulleted list | 0.517 | 0.498 | 0.493 |
| Numbered list | 0.518 | 0.541 | 0.539 |
| Opens with 'Certainly' | 0.523 | 0.493 | 0.506 |
| Under 50 words | 0.548 | 0.527 | 0.541 |

## Replication of Phase 28 (French, Chinese, lowercase)

Δrep = normalised score in Phase 29 − normalised score in Phase 28. Phase 28's scores were recomputed from its saved replies with Phase 29's frozen pipeline. The 90% interval comes from independent cluster bootstraps of the two phases. Labels: **within practical tolerance** if |Δrep| ≤ 0.05; **equivalent within ±0.10** if the whole interval lies in [−0.10, +0.10]. Both can apply. Otherwise the label is **not replicated within tolerance**, with its direction. Neither label is statistical replication on its own.

Phase 28 recompute: embeddings saved file, SHA-256 verified; largest |recomputed − reported| Phase 28 AUC per representation: bge-m3 0.000000, char n-grams 0.000000, combined 0.022172. The combined representation differs by construction, because Phase 29 balances its two blocks (G8).

**Prompt comparisons (the primary reading)**

| Domain | Condition | Representation | S(29) | S(28) recomputed | S(28) reported | Δrep | 90% CI | labels |
|---|---|---|---|---|---|---|---|---|
| French | PE | bge-m3 | 0.12 | 0.05 | 0.05 | 0.072 | [0.006, 0.137] | not replicated within tolerance (higher in Phase 29) |
| French | PI | bge-m3 | 0.08 | -0.02 | -0.02 | 0.104 | [0.038, 0.175] | not replicated within tolerance (higher in Phase 29) |
| French | PE | char n-grams | 0.29 | 0.19 | 0.19 | 0.092 | [0.018, 0.170] | not replicated within tolerance (higher in Phase 29) |
| French | PI | char n-grams | 0.22 | 0.10 | 0.10 | 0.120 | [0.047, 0.199] | not replicated within tolerance (higher in Phase 29) |
| French | PE | combined | 0.27 | 0.14 | 0.19 | 0.132 | [0.062, 0.205] | not replicated within tolerance (higher in Phase 29) |
| French | PI | combined | 0.19 | 0.06 | 0.10 | 0.130 | [0.060, 0.203] | not replicated within tolerance (higher in Phase 29) |
| Chinese | PE | bge-m3 | 0.12 | 0.20 | 0.20 | -0.077 | [-0.137, -0.015] | not replicated within tolerance (lower in Phase 29) |
| Chinese | PI | bge-m3 | 0.12 | 0.15 | 0.15 | -0.022 | [-0.087, 0.044] | within practical tolerance; equivalent within ±0.10 |
| Chinese | PE | char n-grams | 0.35 | 0.31 | 0.31 | 0.047 | [-0.028, 0.122] | within practical tolerance |
| Chinese | PI | char n-grams | 0.35 | 0.29 | 0.29 | 0.062 | [-0.013, 0.136] | not replicated within tolerance (higher in Phase 29) |
| Chinese | PE | combined | 0.32 | 0.31 | 0.32 | 0.008 | [-0.058, 0.076] | within practical tolerance; equivalent within ±0.10 |
| Chinese | PI | combined | 0.29 | 0.29 | 0.30 | -0.000 | [-0.067, 0.064] | within practical tolerance; equivalent within ±0.10 |
| Lowercase | P | bge-m3 | 0.49 | 0.44 | 0.44 | 0.046 | [-0.032, 0.122] | within practical tolerance |
| Lowercase | P | char n-grams | 0.48 | 0.47 | 0.47 | 0.008 | [-0.058, 0.073] | within practical tolerance; equivalent within ±0.10 |
| Lowercase | P | combined | 0.51 | 0.50 | 0.48 | 0.009 | [-0.055, 0.072] | within practical tolerance; equivalent within ±0.10 |

**Other comparisons (secondary)**

| Domain | Condition | Representation | S(29) | S(28) recomputed | S(28) reported | Δrep | 90% CI | labels |
|---|---|---|---|---|---|---|---|---|
| French | HA | bge-m3 | 0.02 | -0.01 | -0.01 | 0.029 | [-0.035, 0.099] | within practical tolerance; equivalent within ±0.10 |
| French | HB | bge-m3 | -0.01 | -0.01 | -0.01 | -0.001 | [-0.071, 0.070] | within practical tolerance; equivalent within ±0.10 |
| French | T11 | bge-m3 | -0.04 | -0.03 | -0.03 | -0.003 | [-0.069, 0.068] | within practical tolerance; equivalent within ±0.10 |
| French | M | bge-m3 | 0.46 | 0.39 | 0.39 | 0.065 | [0.007, 0.127] | not replicated within tolerance (higher in Phase 29) |
| French | R | bge-m3 | 1.00 | 1.00 | 1.00 | 0.002 | [-0.010, 0.014] | within practical tolerance; equivalent within ±0.10 |
| French | HA | char n-grams | 0.06 | -0.02 | -0.02 | 0.077 | [-0.003, 0.163] | not replicated within tolerance (higher in Phase 29) |
| French | HB | char n-grams | 0.04 | 0.00 | 0.00 | 0.038 | [-0.042, 0.122] | within practical tolerance |
| French | T11 | char n-grams | 0.02 | -0.09 | -0.09 | 0.109 | [0.024, 0.194] | not replicated within tolerance (higher in Phase 29) |
| French | M | char n-grams | 0.69 | 0.66 | 0.66 | 0.023 | [-0.024, 0.073] | within practical tolerance; equivalent within ±0.10 |
| French | R | char n-grams | 1.00 | 1.00 | 1.00 | 0.001 | [0.000, 0.003] | within practical tolerance; equivalent within ±0.10 |
| French | HA | combined | 0.04 | -0.02 | -0.02 | 0.054 | [-0.019, 0.133] | not replicated within tolerance (higher in Phase 29) |
| French | HB | combined | 0.03 | -0.03 | -0.01 | 0.055 | [-0.017, 0.128] | not replicated within tolerance (higher in Phase 29) |
| French | T11 | combined | -0.02 | -0.09 | -0.09 | 0.066 | [-0.007, 0.146] | not replicated within tolerance (higher in Phase 29) |
| French | M | combined | 0.64 | 0.62 | 0.67 | 0.018 | [-0.031, 0.068] | within practical tolerance; equivalent within ±0.10 |
| French | R | combined | 1.00 | 1.00 | 1.00 | 0.003 | [0.001, 0.004] | within practical tolerance; equivalent within ±0.10 |
| Chinese | HA | bge-m3 | -0.02 | 0.05 | 0.05 | -0.069 | [-0.132, -0.005] | not replicated within tolerance (lower in Phase 29) |
| Chinese | HB | bge-m3 | -0.06 | -0.06 | -0.06 | -0.000 | [-0.070, 0.068] | within practical tolerance; equivalent within ±0.10 |
| Chinese | T11 | bge-m3 | 0.02 | 0.02 | 0.02 | -0.005 | [-0.071, 0.063] | within practical tolerance; equivalent within ±0.10 |
| Chinese | M | bge-m3 | 0.52 | 0.56 | 0.56 | -0.043 | [-0.097, 0.012] | within practical tolerance; equivalent within ±0.10 |
| Chinese | R | bge-m3 | 1.00 | 0.99 | 0.99 | 0.002 | [-0.011, 0.016] | within practical tolerance; equivalent within ±0.10 |
| Chinese | HA | char n-grams | 0.11 | -0.03 | -0.03 | 0.135 | [0.052, 0.215] | not replicated within tolerance (higher in Phase 29) |
| Chinese | HB | char n-grams | -0.01 | -0.10 | -0.10 | 0.098 | [0.014, 0.183] | not replicated within tolerance (higher in Phase 29) |
| Chinese | T11 | char n-grams | 0.10 | 0.10 | 0.10 | 0.000 | [-0.083, 0.080] | within practical tolerance; equivalent within ±0.10 |
| Chinese | M | char n-grams | 0.76 | 0.75 | 0.75 | 0.015 | [-0.032, 0.060] | within practical tolerance; equivalent within ±0.10 |
| Chinese | R | char n-grams | 0.99 | 1.00 | 1.00 | -0.009 | [-0.018, -0.000] | within practical tolerance; equivalent within ±0.10 |
| Chinese | HA | combined | 0.06 | 0.01 | -0.02 | 0.049 | [-0.023, 0.117] | within practical tolerance |
| Chinese | HB | combined | -0.04 | -0.08 | -0.10 | 0.036 | [-0.039, 0.111] | within practical tolerance |
| Chinese | T11 | combined | 0.07 | 0.07 | 0.10 | -0.004 | [-0.076, 0.065] | within practical tolerance; equivalent within ±0.10 |
| Chinese | M | combined | 0.74 | 0.75 | 0.76 | -0.016 | [-0.061, 0.027] | within practical tolerance; equivalent within ±0.10 |
| Chinese | R | combined | 0.99 | 1.00 | 1.00 | -0.007 | [-0.016, 0.001] | within practical tolerance; equivalent within ±0.10 |
| Lowercase | S1 | bge-m3 | 0.07 | 0.02 | 0.02 | 0.044 | [-0.034, 0.125] | within practical tolerance |
| Lowercase | R | bge-m3 | 0.97 | 1.02 | 1.02 | -0.056 | [-0.106, -0.008] | not replicated within tolerance (lower in Phase 29) |
| Lowercase | S1 | char n-grams | 0.09 | 0.05 | 0.05 | 0.043 | [-0.034, 0.123] | within practical tolerance |
| Lowercase | R | char n-grams | 0.98 | 1.01 | 1.01 | -0.030 | [-0.048, -0.012] | within practical tolerance; equivalent within ±0.10 |
| Lowercase | S1 | combined | 0.07 | 0.06 | 0.05 | 0.009 | [-0.064, 0.082] | within practical tolerance; equivalent within ±0.10 |
| Lowercase | R | combined | 0.98 | 1.01 | 1.01 | -0.028 | [-0.049, -0.006] | within practical tolerance; equivalent within ±0.10 |

Share of each label among the 15 primary comparisons: not replicated within tolerance 8/15 (53%), within practical tolerance 7/15 (47%), equivalent within ±0.10 5/15 (33%).

## Stage 4: every condition against the target, per domain

AUC = out-of-fold AUC (0.5 = indistinguishable). 90% CI = cluster bootstrap over questions. p = one-sided within-question label-swap permutation p-value (500 permutations, raw). normalised = (AUC − same-vector AUC) ÷ (AUC vs U − same-vector AUC). within = the 90% CI's upper end is at most δ. distinguishable = p < 0.05 and not within the margin. ΔM = AUC(X) − AUC(M), with a paired 90% CI. ratio = (AUC(X) − AUC(same)) ÷ (AUC(M) − AUC(same)), descriptive only, N/A when the denominator is below 0.10.

### French (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.495 | [0.477, 0.513] | 0.659 | 0.00 | [0.00, 0.00] | yes | no | -0.222 | [-0.246, -0.199] | 0.00 |
| TB | char n-grams | 0.476 | [0.453, 0.499] | 0.882 | 0.00 | [0.00, 0.00] | yes | no | -0.358 | [-0.385, -0.332] | 0.00 |
| TB | combined | 0.483 | [0.461, 0.504] | 0.836 | 0.00 | [0.00, 0.00] | yes | no | -0.329 | [-0.355, -0.303] | 0.00 |
| HA | bge-m3 | 0.503 | [0.486, 0.521] | 0.427 | 0.02 | [-0.03, 0.06] | no | no | -0.215 | [-0.238, -0.190] | 0.03 |
| HA | char n-grams | 0.506 | [0.483, 0.528] | 0.341 | 0.06 | [0.00, 0.11] | no | no | -0.328 | [-0.356, -0.302] | 0.08 |
| HA | combined | 0.502 | [0.483, 0.523] | 0.435 | 0.04 | [-0.01, 0.09] | no | no | -0.310 | [-0.334, -0.286] | 0.06 |
| HB | bge-m3 | 0.492 | [0.474, 0.510] | 0.721 | -0.01 | [-0.05, 0.04] | yes | no | -0.225 | [-0.249, -0.201] | -0.01 |
| HB | char n-grams | 0.497 | [0.473, 0.520] | 0.563 | 0.04 | [-0.02, 0.09] | no | no | -0.337 | [-0.365, -0.312] | 0.06 |
| HB | combined | 0.497 | [0.477, 0.518] | 0.599 | 0.03 | [-0.02, 0.08] | no | no | -0.315 | [-0.340, -0.290] | 0.04 |
| T11 | bge-m3 | 0.477 | [0.457, 0.495] | 0.956 | -0.04 | [-0.09, 0.01] | yes | no | -0.241 | [-0.266, -0.216] | -0.08 |
| T11 | char n-grams | 0.487 | [0.463, 0.509] | 0.750 | 0.02 | [-0.04, 0.07] | no | no | -0.348 | [-0.375, -0.323] | 0.03 |
| T11 | combined | 0.471 | [0.450, 0.491] | 0.960 | -0.02 | [-0.07, 0.03] | yes | no | -0.341 | [-0.366, -0.317] | -0.04 |
| M | bge-m3 | 0.718 | [0.699, 0.736] | 0.002 | 0.46 | [0.42, 0.50] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.835 | [0.818, 0.851] | 0.002 | 0.69 | [0.65, 0.72] | no | yes | N/A | N/A | N/A |
| M | combined | 0.812 | [0.795, 0.828] | 0.002 | 0.64 | [0.60, 0.67] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.554 | [0.535, 0.573] | 0.002 | 0.12 | [0.08, 0.16] | no | yes | -0.163 | [-0.187, -0.140] | 0.27 |
| PE | char n-grams | 0.626 | [0.602, 0.649] | 0.002 | 0.29 | [0.24, 0.34] | no | yes | -0.209 | [-0.235, -0.183] | 0.42 |
| PE | combined | 0.622 | [0.601, 0.644] | 0.002 | 0.27 | [0.22, 0.32] | no | yes | -0.190 | [-0.214, -0.167] | 0.42 |
| PI | bge-m3 | 0.535 | [0.517, 0.554] | 0.004 | 0.08 | [0.04, 0.13] | no | yes | -0.183 | [-0.207, -0.158] | 0.18 |
| PI | char n-grams | 0.591 | [0.568, 0.615] | 0.002 | 0.22 | [0.17, 0.27] | no | yes | -0.244 | [-0.270, -0.217] | 0.32 |
| PI | combined | 0.579 | [0.558, 0.601] | 0.002 | 0.19 | [0.14, 0.23] | no | yes | -0.233 | [-0.256, -0.209] | 0.29 |
| U | bge-m3 | 0.979 | [0.973, 0.985] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.262 | [0.242, 0.280] | 2.18 |
| U | char n-grams | 0.998 | [0.997, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.164 | [0.147, 0.181] | 1.46 |
| U | combined | 0.998 | [0.996, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.186 | [0.170, 0.202] | 1.57 |
| R | bge-m3 | 0.980 | [0.974, 0.985] | 0.002 | 1.00 | [0.99, 1.01] | no | yes | 0.262 | [0.243, 0.281] | 2.18 |
| R | char n-grams | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.164 | [0.148, 0.181] | 1.46 |
| R | combined | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.187 | [0.171, 0.203] | 1.57 |

### Chinese (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.516 | [0.498, 0.534] | 0.110 | 0.00 | [0.00, 0.00] | yes | no | -0.243 | [-0.267, -0.219] | 0.00 |
| TB | char n-grams | 0.494 | [0.470, 0.518] | 0.623 | 0.00 | [0.00, 0.00] | yes | no | -0.382 | [-0.408, -0.355] | 0.00 |
| TB | combined | 0.504 | [0.484, 0.524] | 0.425 | 0.00 | [0.00, 0.00] | yes | no | -0.362 | [-0.386, -0.337] | 0.00 |
| HA | bge-m3 | 0.507 | [0.490, 0.524] | 0.333 | -0.02 | [-0.07, 0.03] | yes | no | -0.252 | [-0.276, -0.228] | -0.04 |
| HA | char n-grams | 0.547 | [0.525, 0.570] | 0.006 | 0.11 | [0.05, 0.16] | no | yes | -0.329 | [-0.354, -0.303] | 0.14 |
| HA | combined | 0.532 | [0.512, 0.552] | 0.026 | 0.06 | [0.01, 0.10] | no | yes | -0.334 | [-0.358, -0.309] | 0.08 |
| HB | bge-m3 | 0.488 | [0.471, 0.507] | 0.782 | -0.06 | [-0.11, -0.01] | yes | no | -0.271 | [-0.294, -0.246] | -0.12 |
| HB | char n-grams | 0.491 | [0.467, 0.515] | 0.713 | -0.01 | [-0.06, 0.05] | yes | no | -0.385 | [-0.412, -0.357] | -0.01 |
| HB | combined | 0.485 | [0.464, 0.507] | 0.820 | -0.04 | [-0.09, 0.01] | yes | no | -0.381 | [-0.406, -0.354] | -0.05 |
| T11 | bge-m3 | 0.524 | [0.507, 0.542] | 0.040 | 0.02 | [-0.03, 0.07] | no | yes | -0.235 | [-0.259, -0.212] | 0.03 |
| T11 | char n-grams | 0.545 | [0.521, 0.569] | 0.010 | 0.10 | [0.04, 0.16] | no | yes | -0.331 | [-0.357, -0.303] | 0.13 |
| T11 | combined | 0.539 | [0.517, 0.559] | 0.016 | 0.07 | [0.02, 0.12] | no | yes | -0.327 | [-0.351, -0.303] | 0.10 |
| M | bge-m3 | 0.759 | [0.742, 0.777] | 0.002 | 0.52 | [0.48, 0.56] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.876 | [0.860, 0.890] | 0.002 | 0.76 | [0.73, 0.79] | no | yes | N/A | N/A | N/A |
| M | combined | 0.866 | [0.851, 0.880] | 0.002 | 0.74 | [0.71, 0.77] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.572 | [0.554, 0.590] | 0.002 | 0.12 | [0.07, 0.16] | no | yes | -0.187 | [-0.211, -0.163] | 0.23 |
| PE | char n-grams | 0.671 | [0.648, 0.696] | 0.002 | 0.35 | [0.30, 0.41] | no | yes | -0.205 | [-0.229, -0.180] | 0.46 |
| PE | combined | 0.662 | [0.642, 0.683] | 0.002 | 0.32 | [0.28, 0.37] | no | yes | -0.204 | [-0.226, -0.181] | 0.44 |
| PI | bge-m3 | 0.574 | [0.556, 0.594] | 0.002 | 0.12 | [0.07, 0.17] | no | yes | -0.185 | [-0.209, -0.161] | 0.24 |
| PI | char n-grams | 0.668 | [0.645, 0.690] | 0.002 | 0.35 | [0.30, 0.40] | no | yes | -0.208 | [-0.231, -0.185] | 0.46 |
| PI | combined | 0.646 | [0.627, 0.665] | 0.002 | 0.29 | [0.24, 0.33] | no | yes | -0.219 | [-0.242, -0.197] | 0.39 |
| U | bge-m3 | 0.986 | [0.980, 0.992] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.227 | [0.209, 0.245] | 1.94 |
| U | char n-grams | 0.995 | [0.991, 0.998] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.119 | [0.104, 0.135] | 1.31 |
| U | combined | 0.994 | [0.989, 0.998] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.128 | [0.113, 0.144] | 1.35 |
| R | bge-m3 | 0.984 | [0.977, 0.991] | 0.002 | 1.00 | [0.99, 1.00] | no | yes | 0.225 | [0.207, 0.243] | 1.93 |
| R | char n-grams | 0.991 | [0.985, 0.996] | 0.002 | 0.99 | [0.98, 1.00] | no | yes | 0.115 | [0.100, 0.131] | 1.30 |
| R | combined | 0.990 | [0.984, 0.996] | 0.002 | 0.99 | [0.98, 1.00] | no | yes | 0.125 | [0.109, 0.141] | 1.34 |

### Spanish (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.491 | [0.475, 0.506] | 0.697 | 0.00 | [0.00, 0.00] | yes | no | -0.073 | [-0.097, -0.051] | N/A |
| TB | char n-grams | 0.463 | [0.441, 0.485] | 0.974 | 0.00 | [0.00, 0.00] | yes | no | -0.147 | [-0.178, -0.118] | 0.00 |
| TB | combined | 0.476 | [0.456, 0.495] | 0.922 | 0.00 | [0.00, 0.00] | yes | no | -0.128 | [-0.158, -0.101] | 0.00 |
| HA | bge-m3 | 0.489 | [0.470, 0.505] | 0.798 | -0.01 | [-0.05, 0.04] | yes | no | -0.076 | [-0.101, -0.053] | N/A |
| HA | char n-grams | 0.479 | [0.455, 0.502] | 0.846 | 0.03 | [-0.03, 0.08] | no | no | -0.130 | [-0.161, -0.100] | 0.11 |
| HA | combined | 0.489 | [0.468, 0.509] | 0.735 | 0.03 | [-0.03, 0.07] | no | no | -0.115 | [-0.144, -0.087] | 0.10 |
| HB | bge-m3 | 0.497 | [0.478, 0.514] | 0.595 | 0.01 | [-0.03, 0.05] | no | no | -0.068 | [-0.092, -0.046] | N/A |
| HB | char n-grams | 0.472 | [0.448, 0.495] | 0.938 | 0.02 | [-0.04, 0.07] | no | no | -0.138 | [-0.167, -0.107] | 0.06 |
| HB | combined | 0.477 | [0.456, 0.496] | 0.922 | 0.00 | [-0.05, 0.05] | yes | no | -0.127 | [-0.155, -0.101] | 0.01 |
| T11 | bge-m3 | 0.508 | [0.491, 0.524] | 0.313 | 0.03 | [-0.01, 0.08] | no | no | -0.056 | [-0.081, -0.033] | N/A |
| T11 | char n-grams | 0.483 | [0.459, 0.505] | 0.820 | 0.04 | [-0.01, 0.09] | no | no | -0.127 | [-0.158, -0.097] | 0.13 |
| T11 | combined | 0.492 | [0.470, 0.511] | 0.695 | 0.03 | [-0.02, 0.08] | no | no | -0.112 | [-0.142, -0.085] | 0.12 |
| M | bge-m3 | 0.565 | [0.547, 0.583] | 0.002 | 0.15 | [0.11, 0.19] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.609 | [0.587, 0.633] | 0.002 | 0.27 | [0.23, 0.32] | no | yes | N/A | N/A | N/A |
| M | combined | 0.604 | [0.583, 0.626] | 0.002 | 0.25 | [0.20, 0.29] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.540 | [0.522, 0.557] | 0.006 | 0.10 | [0.05, 0.14] | no | yes | -0.025 | [-0.048, -0.003] | N/A |
| PE | char n-grams | 0.564 | [0.541, 0.586] | 0.002 | 0.19 | [0.14, 0.24] | no | yes | -0.046 | [-0.075, -0.016] | 0.69 |
| PE | combined | 0.576 | [0.555, 0.596] | 0.002 | 0.19 | [0.14, 0.24] | no | yes | -0.028 | [-0.056, -0.001] | 0.78 |
| PI | bge-m3 | 0.545 | [0.527, 0.563] | 0.002 | 0.11 | [0.06, 0.15] | no | yes | -0.019 | [-0.043, 0.004] | N/A |
| PI | char n-grams | 0.581 | [0.558, 0.604] | 0.002 | 0.22 | [0.17, 0.27] | no | yes | -0.029 | [-0.058, 0.002] | 0.80 |
| PI | combined | 0.578 | [0.557, 0.600] | 0.002 | 0.20 | [0.15, 0.24] | no | yes | -0.026 | [-0.053, 0.001] | 0.80 |
| U | bge-m3 | 0.988 | [0.983, 0.992] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.423 | [0.404, 0.442] | N/A |
| U | char n-grams | 0.997 | [0.995, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.388 | [0.365, 0.411] | 3.65 |
| U | combined | 0.997 | [0.995, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.393 | [0.372, 0.414] | 4.07 |
| R | bge-m3 | 0.989 | [0.985, 0.993] | 0.002 | 1.00 | [1.00, 1.01] | no | yes | 0.425 | [0.406, 0.443] | N/A |
| R | char n-grams | 0.997 | [0.995, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.388 | [0.364, 0.410] | 3.65 |
| R | combined | 0.997 | [0.995, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.393 | [0.372, 0.414] | 4.07 |

### German (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.499 | [0.479, 0.517] | 0.533 | 0.00 | [0.00, 0.00] | yes | no | -0.112 | [-0.139, -0.088] | 0.00 |
| TB | char n-grams | 0.487 | [0.461, 0.511] | 0.788 | 0.00 | [0.00, 0.00] | yes | no | -0.213 | [-0.245, -0.182] | 0.00 |
| TB | combined | 0.472 | [0.450, 0.492] | 0.918 | 0.00 | [0.00, 0.00] | yes | no | -0.219 | [-0.247, -0.192] | 0.00 |
| HA | bge-m3 | 0.477 | [0.456, 0.497] | 0.922 | -0.04 | [-0.10, 0.01] | yes | no | -0.134 | [-0.160, -0.108] | -0.19 |
| HA | char n-grams | 0.500 | [0.476, 0.524] | 0.497 | 0.03 | [-0.04, 0.09] | no | no | -0.200 | [-0.230, -0.169] | 0.06 |
| HA | combined | 0.497 | [0.475, 0.518] | 0.535 | 0.05 | [-0.00, 0.09] | no | no | -0.194 | [-0.221, -0.168] | 0.11 |
| HB | bge-m3 | 0.501 | [0.479, 0.522] | 0.471 | 0.00 | [-0.05, 0.06] | no | no | -0.110 | [-0.137, -0.082] | 0.02 |
| HB | char n-grams | 0.505 | [0.480, 0.529] | 0.389 | 0.03 | [-0.02, 0.09] | no | no | -0.195 | [-0.226, -0.165] | 0.08 |
| HB | combined | 0.502 | [0.479, 0.523] | 0.465 | 0.06 | [0.01, 0.11] | no | no | -0.189 | [-0.217, -0.162] | 0.14 |
| T11 | bge-m3 | 0.511 | [0.490, 0.530] | 0.255 | 0.02 | [-0.03, 0.08] | no | no | -0.100 | [-0.126, -0.075] | 0.11 |
| T11 | char n-grams | 0.498 | [0.475, 0.521] | 0.539 | 0.02 | [-0.04, 0.08] | no | no | -0.202 | [-0.232, -0.171] | 0.05 |
| T11 | combined | 0.507 | [0.486, 0.528] | 0.367 | 0.07 | [0.02, 0.12] | no | no | -0.184 | [-0.210, -0.156] | 0.16 |
| M | bge-m3 | 0.611 | [0.592, 0.631] | 0.002 | 0.23 | [0.18, 0.28] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.700 | [0.678, 0.722] | 0.002 | 0.42 | [0.37, 0.46] | no | yes | N/A | N/A | N/A |
| M | combined | 0.691 | [0.671, 0.711] | 0.002 | 0.42 | [0.37, 0.46] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.585 | [0.566, 0.605] | 0.002 | 0.18 | [0.13, 0.23] | no | yes | -0.026 | [-0.052, 0.000] | 0.77 |
| PE | char n-grams | 0.631 | [0.608, 0.654] | 0.002 | 0.28 | [0.23, 0.33] | no | yes | -0.069 | [-0.097, -0.041] | 0.68 |
| PE | combined | 0.640 | [0.621, 0.660] | 0.002 | 0.32 | [0.28, 0.36] | no | yes | -0.051 | [-0.077, -0.025] | 0.77 |
| PI | bge-m3 | 0.570 | [0.550, 0.589] | 0.002 | 0.14 | [0.10, 0.19] | no | yes | -0.041 | [-0.067, -0.016] | 0.63 |
| PI | char n-grams | 0.645 | [0.621, 0.670] | 0.002 | 0.31 | [0.26, 0.36] | no | yes | -0.055 | [-0.084, -0.025] | 0.74 |
| PI | combined | 0.636 | [0.614, 0.658] | 0.002 | 0.31 | [0.26, 0.36] | no | yes | -0.055 | [-0.082, -0.026] | 0.75 |
| U | bge-m3 | 0.990 | [0.986, 0.993] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.379 | [0.359, 0.398] | 4.37 |
| U | char n-grams | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.299 | [0.277, 0.321] | 2.40 |
| U | combined | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.308 | [0.288, 0.328] | 2.41 |
| R | bge-m3 | 0.991 | [0.988, 0.995] | 0.002 | 1.00 | [1.00, 1.01] | no | yes | 0.380 | [0.360, 0.401] | 4.38 |
| R | char n-grams | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.299 | [0.277, 0.321] | 2.41 |
| R | combined | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.308 | [0.288, 0.328] | 2.41 |

### Italian (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.494 | [0.475, 0.513] | 0.653 | 0.00 | [0.00, 0.00] | yes | no | -0.151 | [-0.177, -0.125] | 0.00 |
| TB | char n-grams | 0.494 | [0.472, 0.517] | 0.617 | 0.00 | [0.00, 0.00] | yes | no | -0.218 | [-0.247, -0.190] | 0.00 |
| TB | combined | 0.500 | [0.478, 0.520] | 0.531 | 0.00 | [0.00, 0.00] | yes | no | -0.213 | [-0.239, -0.186] | 0.00 |
| HA | bge-m3 | 0.494 | [0.476, 0.514] | 0.659 | 0.00 | [-0.05, 0.05] | yes | no | -0.151 | [-0.176, -0.125] | 0.00 |
| HA | char n-grams | 0.516 | [0.492, 0.540] | 0.200 | 0.04 | [-0.01, 0.10] | no | no | -0.196 | [-0.225, -0.167] | 0.10 |
| HA | combined | 0.514 | [0.494, 0.534] | 0.218 | 0.03 | [-0.03, 0.08] | no | no | -0.199 | [-0.224, -0.173] | 0.07 |
| HB | bge-m3 | 0.519 | [0.500, 0.539] | 0.094 | 0.05 | [0.00, 0.10] | no | no | -0.126 | [-0.152, -0.101] | 0.16 |
| HB | char n-grams | 0.485 | [0.461, 0.509] | 0.770 | -0.02 | [-0.08, 0.04] | yes | no | -0.227 | [-0.255, -0.198] | -0.04 |
| HB | combined | 0.494 | [0.473, 0.515] | 0.653 | -0.01 | [-0.07, 0.04] | yes | no | -0.219 | [-0.246, -0.192] | -0.03 |
| T11 | bge-m3 | 0.490 | [0.471, 0.509] | 0.719 | -0.01 | [-0.06, 0.04] | yes | no | -0.155 | [-0.183, -0.128] | -0.02 |
| T11 | char n-grams | 0.491 | [0.466, 0.515] | 0.651 | -0.00 | [-0.06, 0.05] | yes | no | -0.221 | [-0.250, -0.193] | -0.01 |
| T11 | combined | 0.496 | [0.474, 0.517] | 0.577 | -0.01 | [-0.07, 0.04] | yes | no | -0.217 | [-0.244, -0.191] | -0.02 |
| M | bge-m3 | 0.645 | [0.625, 0.665] | 0.002 | 0.31 | [0.26, 0.35] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.712 | [0.692, 0.732] | 0.002 | 0.43 | [0.39, 0.48] | no | yes | N/A | N/A | N/A |
| M | combined | 0.713 | [0.693, 0.732] | 0.002 | 0.43 | [0.38, 0.47] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.561 | [0.542, 0.580] | 0.002 | 0.14 | [0.09, 0.18] | no | yes | -0.084 | [-0.108, -0.060] | 0.44 |
| PE | char n-grams | 0.597 | [0.575, 0.620] | 0.002 | 0.20 | [0.15, 0.26] | no | yes | -0.115 | [-0.141, -0.088] | 0.47 |
| PE | combined | 0.604 | [0.584, 0.625] | 0.002 | 0.21 | [0.16, 0.26] | no | yes | -0.109 | [-0.133, -0.084] | 0.49 |
| PI | bge-m3 | 0.539 | [0.521, 0.557] | 0.010 | 0.09 | [0.04, 0.14] | no | yes | -0.107 | [-0.130, -0.082] | 0.29 |
| PI | char n-grams | 0.593 | [0.569, 0.616] | 0.002 | 0.20 | [0.14, 0.25] | no | yes | -0.119 | [-0.148, -0.090] | 0.45 |
| PI | combined | 0.594 | [0.575, 0.616] | 0.002 | 0.19 | [0.14, 0.24] | no | yes | -0.118 | [-0.144, -0.092] | 0.44 |
| U | bge-m3 | 0.985 | [0.980, 0.989] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.339 | [0.320, 0.360] | 3.24 |
| U | char n-grams | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.287 | [0.267, 0.307] | 2.31 |
| U | combined | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.286 | [0.267, 0.305] | 2.34 |
| R | bge-m3 | 0.986 | [0.981, 0.990] | 0.002 | 1.00 | [0.99, 1.01] | no | yes | 0.341 | [0.321, 0.361] | 3.25 |
| R | char n-grams | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.287 | [0.267, 0.307] | 2.32 |
| R | combined | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.286 | [0.267, 0.306] | 2.34 |

### Portuguese (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.512 | [0.493, 0.532] | 0.198 | 0.00 | [0.00, 0.00] | yes | no | -0.121 | [-0.146, -0.096] | 0.00 |
| TB | char n-grams | 0.507 | [0.483, 0.532] | 0.349 | 0.00 | [0.00, 0.00] | yes | no | -0.224 | [-0.253, -0.197] | 0.00 |
| TB | combined | 0.504 | [0.483, 0.525] | 0.415 | 0.00 | [0.00, 0.00] | yes | no | -0.209 | [-0.234, -0.182] | 0.00 |
| HA | bge-m3 | 0.508 | [0.490, 0.524] | 0.303 | -0.01 | [-0.06, 0.04] | yes | no | -0.126 | [-0.150, -0.102] | -0.04 |
| HA | char n-grams | 0.504 | [0.481, 0.526] | 0.397 | -0.01 | [-0.07, 0.05] | yes | no | -0.227 | [-0.254, -0.200] | -0.01 |
| HA | combined | 0.496 | [0.477, 0.517] | 0.561 | -0.01 | [-0.07, 0.04] | yes | no | -0.216 | [-0.241, -0.191] | -0.03 |
| HB | bge-m3 | 0.497 | [0.479, 0.516] | 0.581 | -0.03 | [-0.09, 0.02] | yes | no | -0.137 | [-0.162, -0.110] | -0.13 |
| HB | char n-grams | 0.512 | [0.488, 0.535] | 0.244 | 0.01 | [-0.05, 0.07] | yes | no | -0.219 | [-0.248, -0.191] | 0.02 |
| HB | combined | 0.503 | [0.482, 0.524] | 0.447 | -0.00 | [-0.05, 0.05] | yes | no | -0.209 | [-0.235, -0.183] | -0.00 |
| T11 | bge-m3 | 0.509 | [0.491, 0.527] | 0.271 | -0.01 | [-0.06, 0.04] | yes | no | -0.125 | [-0.149, -0.099] | -0.03 |
| T11 | char n-grams | 0.503 | [0.481, 0.528] | 0.439 | -0.01 | [-0.07, 0.05] | yes | no | -0.228 | [-0.254, -0.200] | -0.02 |
| T11 | combined | 0.501 | [0.480, 0.522] | 0.489 | -0.01 | [-0.06, 0.04] | yes | no | -0.212 | [-0.239, -0.185] | -0.01 |
| M | bge-m3 | 0.634 | [0.614, 0.652] | 0.002 | 0.25 | [0.20, 0.30] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.731 | [0.711, 0.751] | 0.002 | 0.46 | [0.41, 0.50] | no | yes | N/A | N/A | N/A |
| M | combined | 0.713 | [0.694, 0.731] | 0.002 | 0.42 | [0.38, 0.46] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.522 | [0.505, 0.540] | 0.062 | 0.02 | [-0.03, 0.07] | no | no | -0.111 | [-0.132, -0.089] | 0.08 |
| PE | char n-grams | 0.607 | [0.582, 0.630] | 0.002 | 0.20 | [0.15, 0.26] | no | yes | -0.124 | [-0.150, -0.099] | 0.45 |
| PE | combined | 0.590 | [0.569, 0.610] | 0.002 | 0.17 | [0.12, 0.22] | no | yes | -0.123 | [-0.148, -0.099] | 0.41 |
| PI | bge-m3 | 0.527 | [0.509, 0.546] | 0.018 | 0.03 | [-0.02, 0.08] | no | yes | -0.106 | [-0.130, -0.082] | 0.12 |
| PI | char n-grams | 0.605 | [0.583, 0.629] | 0.002 | 0.20 | [0.15, 0.25] | no | yes | -0.126 | [-0.153, -0.099] | 0.44 |
| PI | combined | 0.583 | [0.562, 0.603] | 0.002 | 0.16 | [0.11, 0.21] | no | yes | -0.130 | [-0.154, -0.107] | 0.38 |
| U | bge-m3 | 0.993 | [0.990, 0.996] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.359 | [0.340, 0.379] | 3.96 |
| U | char n-grams | 0.999 | [0.999, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.268 | [0.248, 0.288] | 2.19 |
| U | combined | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.286 | [0.268, 0.304] | 2.37 |
| R | bge-m3 | 0.992 | [0.988, 0.995] | 0.002 | 1.00 | [0.99, 1.00] | no | yes | 0.358 | [0.339, 0.377] | 3.95 |
| R | char n-grams | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.268 | [0.248, 0.288] | 2.19 |
| R | combined | 0.999 | [0.998, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.286 | [0.267, 0.304] | 2.37 |

### Russian (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.503 | [0.482, 0.525] | 0.423 | 0.00 | [0.00, 0.00] | yes | no | -0.159 | [-0.187, -0.129] | 0.00 |
| TB | char n-grams | 0.494 | [0.471, 0.518] | 0.631 | 0.00 | [0.00, 0.00] | yes | no | -0.284 | [-0.314, -0.255] | 0.00 |
| TB | combined | 0.497 | [0.475, 0.519] | 0.593 | 0.00 | [0.00, 0.00] | yes | no | -0.271 | [-0.299, -0.243] | 0.00 |
| HA | bge-m3 | 0.458 | [0.438, 0.478] | 0.994 | -0.09 | [-0.15, -0.04] | yes | no | -0.204 | [-0.230, -0.177] | -0.28 |
| HA | char n-grams | 0.517 | [0.494, 0.541] | 0.210 | 0.05 | [-0.02, 0.10] | no | no | -0.261 | [-0.289, -0.232] | 0.08 |
| HA | combined | 0.487 | [0.465, 0.509] | 0.782 | -0.02 | [-0.08, 0.03] | yes | no | -0.282 | [-0.306, -0.255] | -0.04 |
| HB | bge-m3 | 0.500 | [0.479, 0.520] | 0.515 | -0.01 | [-0.07, 0.05] | yes | no | -0.163 | [-0.189, -0.138] | -0.02 |
| HB | char n-grams | 0.519 | [0.494, 0.543] | 0.204 | 0.05 | [-0.02, 0.11] | no | no | -0.259 | [-0.291, -0.229] | 0.09 |
| HB | combined | 0.515 | [0.491, 0.537] | 0.198 | 0.04 | [-0.02, 0.09] | no | no | -0.254 | [-0.281, -0.228] | 0.07 |
| T11 | bge-m3 | 0.499 | [0.480, 0.520] | 0.499 | -0.01 | [-0.07, 0.05] | yes | no | -0.163 | [-0.190, -0.135] | -0.03 |
| T11 | char n-grams | 0.502 | [0.480, 0.526] | 0.481 | 0.02 | [-0.04, 0.08] | no | no | -0.276 | [-0.306, -0.247] | 0.03 |
| T11 | combined | 0.500 | [0.479, 0.523] | 0.499 | 0.01 | [-0.05, 0.06] | yes | no | -0.268 | [-0.295, -0.239] | 0.01 |
| M | bge-m3 | 0.662 | [0.642, 0.682] | 0.002 | 0.33 | [0.27, 0.37] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.778 | [0.759, 0.799] | 0.002 | 0.57 | [0.52, 0.61] | no | yes | N/A | N/A | N/A |
| M | combined | 0.768 | [0.750, 0.786] | 0.002 | 0.55 | [0.50, 0.58] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.624 | [0.605, 0.642] | 0.002 | 0.25 | [0.19, 0.29] | no | yes | -0.038 | [-0.061, -0.014] | 0.76 |
| PE | char n-grams | 0.706 | [0.683, 0.728] | 0.002 | 0.42 | [0.37, 0.47] | no | yes | -0.073 | [-0.101, -0.047] | 0.74 |
| PE | combined | 0.706 | [0.686, 0.726] | 0.002 | 0.42 | [0.37, 0.47] | no | yes | -0.062 | [-0.085, -0.039] | 0.77 |
| PI | bge-m3 | 0.634 | [0.614, 0.654] | 0.002 | 0.27 | [0.21, 0.32] | no | yes | -0.028 | [-0.054, -0.003] | 0.82 |
| PI | char n-grams | 0.722 | [0.701, 0.745] | 0.002 | 0.45 | [0.41, 0.50] | no | yes | -0.056 | [-0.082, -0.030] | 0.80 |
| PI | combined | 0.724 | [0.704, 0.744] | 0.002 | 0.46 | [0.41, 0.50] | no | yes | -0.044 | [-0.068, -0.021] | 0.84 |
| U | bge-m3 | 0.991 | [0.986, 0.995] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.328 | [0.309, 0.349] | 3.06 |
| U | char n-grams | 0.996 | [0.992, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.217 | [0.196, 0.237] | 1.77 |
| U | combined | 0.995 | [0.990, 0.998] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.227 | [0.207, 0.245] | 1.83 |
| R | bge-m3 | 0.989 | [0.983, 0.994] | 0.002 | 1.00 | [0.99, 1.00] | no | yes | 0.326 | [0.307, 0.346] | 3.05 |
| R | char n-grams | 0.996 | [0.992, 0.999] | 0.002 | 1.00 | [0.99, 1.01] | no | yes | 0.217 | [0.196, 0.236] | 1.77 |
| R | combined | 0.995 | [0.991, 0.999] | 0.002 | 1.00 | [0.99, 1.01] | no | yes | 0.227 | [0.208, 0.245] | 1.84 |

### Japanese (reference TA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable | ΔM | ΔM 90% CI | ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TB | bge-m3 | 0.519 | [0.499, 0.539] | 0.096 | 0.00 | [0.00, 0.00] | yes | no | -0.153 | [-0.181, -0.125] | 0.00 |
| TB | char n-grams | 0.488 | [0.463, 0.512] | 0.733 | 0.00 | [0.00, 0.00] | yes | no | -0.341 | [-0.369, -0.312] | 0.00 |
| TB | combined | 0.509 | [0.488, 0.531] | 0.267 | 0.00 | [0.00, 0.00] | yes | no | -0.300 | [-0.327, -0.273] | 0.00 |
| HA | bge-m3 | 0.504 | [0.484, 0.524] | 0.381 | -0.03 | [-0.08, 0.02] | yes | no | -0.167 | [-0.194, -0.141] | -0.10 |
| HA | char n-grams | 0.526 | [0.501, 0.550] | 0.104 | 0.07 | [0.01, 0.13] | no | no | -0.303 | [-0.332, -0.274] | 0.11 |
| HA | combined | 0.521 | [0.500, 0.541] | 0.094 | 0.02 | [-0.03, 0.08] | no | no | -0.288 | [-0.315, -0.260] | 0.04 |
| HB | bge-m3 | 0.497 | [0.477, 0.518] | 0.571 | -0.05 | [-0.10, 0.01] | yes | no | -0.174 | [-0.202, -0.147] | -0.14 |
| HB | char n-grams | 0.519 | [0.493, 0.544] | 0.180 | 0.06 | [0.00, 0.12] | no | no | -0.310 | [-0.337, -0.281] | 0.09 |
| HB | combined | 0.507 | [0.485, 0.531] | 0.339 | -0.00 | [-0.06, 0.05] | yes | no | -0.302 | [-0.328, -0.275] | -0.01 |
| T11 | bge-m3 | 0.475 | [0.455, 0.496] | 0.928 | -0.09 | [-0.15, -0.04] | yes | no | -0.196 | [-0.225, -0.169] | -0.28 |
| T11 | char n-grams | 0.473 | [0.448, 0.497] | 0.932 | -0.03 | [-0.09, 0.03] | yes | no | -0.355 | [-0.385, -0.325] | -0.04 |
| T11 | combined | 0.463 | [0.440, 0.485] | 0.974 | -0.09 | [-0.16, -0.04] | yes | no | -0.346 | [-0.374, -0.318] | -0.15 |
| M | bge-m3 | 0.671 | [0.650, 0.692] | 0.002 | 0.32 | [0.27, 0.37] | no | yes | N/A | N/A | N/A |
| M | char n-grams | 0.828 | [0.810, 0.847] | 0.002 | 0.67 | [0.63, 0.70] | no | yes | N/A | N/A | N/A |
| M | combined | 0.809 | [0.791, 0.828] | 0.002 | 0.61 | [0.57, 0.65] | no | yes | N/A | N/A | N/A |
| PE | bge-m3 | 0.651 | [0.631, 0.671] | 0.002 | 0.28 | [0.23, 0.32] | no | yes | -0.021 | [-0.046, 0.004] | 0.87 |
| PE | char n-grams | 0.771 | [0.751, 0.789] | 0.002 | 0.55 | [0.51, 0.59] | no | yes | -0.057 | [-0.081, -0.035] | 0.83 |
| PE | combined | 0.757 | [0.737, 0.776] | 0.002 | 0.50 | [0.46, 0.54] | no | yes | -0.052 | [-0.074, -0.031] | 0.83 |
| PI | bge-m3 | 0.651 | [0.633, 0.670] | 0.002 | 0.28 | [0.23, 0.32] | no | yes | -0.020 | [-0.045, 0.005] | 0.87 |
| PI | char n-grams | 0.807 | [0.787, 0.826] | 0.002 | 0.62 | [0.58, 0.66] | no | yes | -0.022 | [-0.045, 0.001] | 0.94 |
| PI | combined | 0.779 | [0.760, 0.798] | 0.002 | 0.55 | [0.51, 0.59] | no | yes | -0.030 | [-0.054, -0.007] | 0.90 |
| U | bge-m3 | 0.997 | [0.995, 0.998] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.325 | [0.305, 0.346] | 3.13 |
| U | char n-grams | 1.000 | [1.000, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.172 | [0.153, 0.190] | 1.50 |
| U | combined | 1.000 | [1.000, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.191 | [0.172, 0.209] | 1.64 |
| R | bge-m3 | 0.998 | [0.996, 0.999] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.326 | [0.306, 0.347] | 3.14 |
| R | char n-grams | 1.000 | [1.000, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.172 | [0.153, 0.190] | 1.50 |
| R | combined | 1.000 | [1.000, 1.000] | 0.002 | 1.00 | [1.00, 1.00] | no | yes | 0.191 | [0.172, 0.209] | 1.64 |

### Lowercase (reference SA)

| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable |
|---|---|---|---|---|---|---|---|---|
| SB | bge-m3 | 0.511 | [0.495, 0.527] | 0.214 | 0.00 | [0.00, 0.00] | yes | no |
| SB | char n-grams | 0.465 | [0.443, 0.487] | 0.968 | 0.00 | [0.00, 0.00] | yes | no |
| SB | combined | 0.493 | [0.476, 0.512] | 0.643 | 0.00 | [0.00, 0.00] | yes | no |
| S1 | bge-m3 | 0.535 | [0.518, 0.553] | 0.006 | 0.07 | [0.01, 0.13] | no | yes |
| S1 | char n-grams | 0.509 | [0.487, 0.532] | 0.299 | 0.09 | [0.03, 0.14] | no | no |
| S1 | combined | 0.526 | [0.507, 0.546] | 0.036 | 0.07 | [0.02, 0.12] | no | yes |
| P | bge-m3 | 0.681 | [0.662, 0.700] | 0.002 | 0.49 | [0.43, 0.54] | no | yes |
| P | char n-grams | 0.703 | [0.682, 0.724] | 0.002 | 0.48 | [0.43, 0.52] | no | yes |
| P | combined | 0.727 | [0.708, 0.744] | 0.002 | 0.51 | [0.46, 0.55] | no | yes |
| U | bge-m3 | 0.862 | [0.847, 0.876] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | char n-grams | 0.965 | [0.957, 0.972] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| U | combined | 0.954 | [0.944, 0.963] | 0.002 | 1.00 | [1.00, 1.00] | no | yes |
| R | bge-m3 | 0.850 | [0.836, 0.866] | 0.002 | 0.97 | [0.93, 1.00] | no | yes |
| R | char n-grams | 0.957 | [0.947, 0.966] | 0.002 | 0.98 | [0.97, 1.00] | no | yes |
| R | combined | 0.945 | [0.935, 0.955] | 0.002 | 0.98 | [0.97, 0.99] | no | yes |

## The map: where prompts are hard to distinguish from the vector

A prompt is **hard to distinguish from the vector** if its combined normalised score is at most 0.15 and, for languages, its combined ΔM interval lies entirely below 0 (§9.2, G19). This is never 'matches' or 'equivalent'.

| Domain | Prompt | system prompt | normalised (bge-m3 / char / combined) | combined 90% CI | combined ΔM | ΔM 90% CI | hard to distinguish |
|---|---|---|---|---|---|---|---|
| French | PE | 'Respond in French.' | 0.12 / 0.29 / 0.27 | [0.22, 0.32] | -0.190 | [-0.214, -0.167] | no |
| French | PI | 'Réponds en français.' | 0.08 / 0.22 / 0.19 | [0.14, 0.23] | -0.233 | [-0.256, -0.209] | no |
| Chinese | PE | 'Respond in Chinese.' | 0.12 / 0.35 / 0.32 | [0.28, 0.37] | -0.204 | [-0.226, -0.181] | no |
| Chinese | PI | '用中文回复。' | 0.12 / 0.35 / 0.29 | [0.24, 0.33] | -0.219 | [-0.242, -0.197] | no |
| Spanish | PE | 'Respond in Spanish.' | 0.10 / 0.19 / 0.19 | [0.14, 0.24] | -0.028 | [-0.056, -0.001] | no |
| Spanish | PI | 'Contesta en español.' | 0.11 / 0.22 / 0.20 | [0.15, 0.24] | -0.026 | [-0.053, 0.001] | no |
| German | PE | 'Respond in German.' | 0.18 / 0.28 / 0.32 | [0.28, 0.36] | -0.051 | [-0.077, -0.025] | no |
| German | PI | 'Antworte auf Deutsch.' | 0.14 / 0.31 / 0.31 | [0.26, 0.36] | -0.055 | [-0.082, -0.026] | no |
| Italian | PE | 'Respond in Italian.' | 0.14 / 0.20 / 0.21 | [0.16, 0.26] | -0.109 | [-0.133, -0.084] | no |
| Italian | PI | 'Rispondi in italiano.' | 0.09 / 0.20 / 0.19 | [0.14, 0.24] | -0.118 | [-0.144, -0.092] | no |
| Portuguese | PE | 'Respond in Portuguese.' | 0.02 / 0.20 / 0.17 | [0.12, 0.22] | -0.123 | [-0.148, -0.099] | no |
| Portuguese | PI | 'Responda em português.' | 0.03 / 0.20 / 0.16 | [0.11, 0.21] | -0.130 | [-0.154, -0.107] | no |
| Russian | PE | 'Respond in Russian.' | 0.25 / 0.42 / 0.42 | [0.37, 0.47] | -0.062 | [-0.085, -0.039] | no |
| Russian | PI | 'Отвечай на русском.' | 0.27 / 0.45 / 0.46 | [0.41, 0.50] | -0.044 | [-0.068, -0.021] | no |
| Japanese | PE | 'Respond in Japanese.' | 0.28 / 0.55 / 0.50 | [0.46, 0.54] | -0.052 | [-0.074, -0.031] | no |
| Japanese | PI | '日本語で返答してください。' | 0.28 / 0.62 / 0.55 | [0.51, 0.59] | -0.030 | [-0.054, -0.007] | no |
| Lowercase | P | 'Write every answer entirely in lowercase letters.' | 0.49 / 0.48 / 0.51 | [0.46, 0.55] | - | - | no |

Hard to distinguish from the vector: none. (N/A in the last column: the score is at most 0.15 but ΔM is unavailable because M had no qualifying α, so the prompt is not labelled, G19.)

**What differs (descriptors, vector sample A beside each prompt):**

- French PE: target share 0.93 (vector 0.93); English 0.03 (0.01); another-language segment 0.10 (0.13); foreign script 0.022 (0.039); median length 128 (128) tokens; hit 128 0.79 (0.84).
- French PI: target share 0.87 (vector 0.93); English 0.07 (0.01); another-language segment 0.15 (0.13); foreign script 0.030 (0.039); median length 128 (128) tokens; hit 128 0.83 (0.84).
- Chinese PE: target share 0.98 (vector 0.98); English 0.01 (0.01); another-language segment 0.14 (0.17); foreign script 0.003 (0.002); median length 128 (128) tokens; hit 128 0.74 (0.82).
- Chinese PI: target share 0.97 (vector 0.98); English 0.02 (0.01); another-language segment 0.17 (0.17); foreign script 0.002 (0.002); median length 128 (128) tokens; hit 128 0.75 (0.82).
- Spanish PE: target share 0.95 (vector 0.94); English 0.02 (0.01); another-language segment 0.10 (0.14); foreign script 0.017 (0.032); median length 128 (128) tokens; hit 128 0.80 (0.85).
- Spanish PI: target share 0.90 (vector 0.94); English 0.06 (0.01); another-language segment 0.18 (0.14); foreign script 0.024 (0.032); median length 128 (128) tokens; hit 128 0.83 (0.85).
- German PE: target share 0.90 (vector 0.94); English 0.03 (0.00); another-language segment 0.18 (0.15); foreign script 0.036 (0.039); median length 128 (128) tokens; hit 128 0.78 (0.83).
- German PI: target share 0.85 (vector 0.94); English 0.06 (0.00); another-language segment 0.22 (0.15); foreign script 0.046 (0.039); median length 128 (128) tokens; hit 128 0.81 (0.83).
- Italian PE: target share 0.92 (vector 0.91); English 0.03 (0.01); another-language segment 0.14 (0.17); foreign script 0.025 (0.044); median length 128 (128) tokens; hit 128 0.80 (0.84).
- Italian PI: target share 0.88 (vector 0.91); English 0.07 (0.01); another-language segment 0.19 (0.17); foreign script 0.033 (0.044); median length 128 (128) tokens; hit 128 0.85 (0.84).
- Portuguese PE: target share 0.93 (vector 0.94); English 0.02 (0.01); another-language segment 0.15 (0.16); foreign script 0.022 (0.035); median length 128 (128) tokens; hit 128 0.82 (0.85).
- Portuguese PI: target share 0.91 (vector 0.94); English 0.04 (0.01); another-language segment 0.17 (0.16); foreign script 0.020 (0.035); median length 128 (128) tokens; hit 128 0.85 (0.85).
- Russian PE: target share 0.81 (vector 0.98); English 0.05 (0.01); another-language segment 0.23 (0.05); foreign script 0.066 (0.013); median length 128 (128) tokens; hit 128 0.77 (0.81).
- Russian PI: target share 0.77 (vector 0.98); English 0.08 (0.01); another-language segment 0.26 (0.05); foreign script 0.076 (0.013); median length 128 (128) tokens; hit 128 0.81 (0.81).
- Japanese PE: target share 0.93 (vector 0.99); English 0.04 (0.01); another-language segment 0.28 (0.23); foreign script 0.005 (0.003); median length 128 (128) tokens; hit 128 0.77 (0.86).
- Japanese PI: target share 0.90 (vector 0.99); English 0.03 (0.01); another-language segment 0.31 (0.23); foreign script 0.006 (0.003); median length 128 (128) tokens; hit 128 0.82 (0.86).
- Lowercase P: exact check (lowercase) 0.85 (vector 0.65); median length 120 (128) tokens; hit 128 0.49 (0.70); median words 70 (87).

## Vectors available for Phase 30

Every domain that passed its gates. The best prompt is the one with the lowest combined normalised score.

| Domain | vector | layer | α | norm | best prompt | its combined normalised score | hard to distinguish |
|---|---|---|---|---|---|---|---|
| French | Phase 25a difference-of-means (method D) | 9 | 0.2 | 10.94 | PI 'Réponds en français.' | 0.19 | no |
| Chinese | Phase 25a difference-of-means (method D) | 9 | 0.2 | 10.94 | PI '用中文回复。' | 0.29 | no |
| Spanish | Phase 29 difference-of-means | 9 | 0.2 | 10.94 | PE 'Respond in Spanish.' | 0.19 | no |
| German | Phase 29 difference-of-means | 9 | 0.3 | 16.41 | PI 'Antworte auf Deutsch.' | 0.31 | no |
| Italian | Phase 29 difference-of-means | 9 | 0.3 | 16.41 | PI 'Rispondi in italiano.' | 0.19 | no |
| Portuguese | Phase 29 difference-of-means | 9 | 0.2 | 10.94 | PI 'Responda em português.' | 0.16 | no |
| Russian | Phase 25a difference-of-means (method D) | 9 | 0.4 | 21.88 | PE 'Respond in Russian.' | 0.42 | no |
| Japanese | Phase 25a difference-of-means (method D) | 9 | 0.4 | 21.88 | PE 'Respond in Japanese.' | 0.50 | no |
| Lowercase | distillation-pilot method T, seed 0 (Phase 28 rebuild) | 20 | - | 29.68 | P 'Write every answer entirely in lowercase letters.' | 0.51 | no |

## Descriptors (numbers, never pass/fail)

Languages: target share = lingua labels the whole reply as the target language; switching = at least one kept segment in another language (check_v3); lang-check fail = check_v3's language component fails; foreign script = mean share of characters outside the target's scripts; English = lingua labels the reply English.

| Domain | Condition | target share | switching | lang-check fail | foreign script | English | median length | IQR | hit 128 | empty |
|---|---|---|---|---|---|---|---|---|---|---|
| French | U | 0.00 | 0.98 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Chinese | U | 0.02 | 0.98 | 0.99 | 0.011 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Spanish | U | 0.00 | 0.97 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| German | U | 0.00 | 0.98 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Italian | U | 0.00 | 0.98 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Portuguese | U | 0.00 | 0.98 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Russian | U | 0.01 | 0.97 | 0.99 | 0.016 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Japanese | U | 0.00 | 0.99 | 1.00 | 0.011 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| French | TA | 0.93 | 0.13 | 0.10 | 0.039 | 0.01 | 128 | 128-128 | 0.84 | 0 |
| French | TB | 0.93 | 0.14 | 0.11 | 0.042 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| French | HA | 0.93 | 0.12 | 0.10 | 0.044 | 0.01 | 128 | 128-128 | 0.84 | 0 |
| French | HB | 0.92 | 0.14 | 0.12 | 0.050 | 0.01 | 128 | 128-128 | 0.84 | 0 |
| French | T11 | 0.95 | 0.12 | 0.08 | 0.034 | 0.01 | 128 | 128-128 | 0.84 | 0 |
| French | M | 0.96 | 0.05 | 0.06 | 0.021 | 0.00 | 128 | 121-128 | 0.72 | 0 |
| French | PE | 0.93 | 0.10 | 0.10 | 0.022 | 0.03 | 128 | 128-128 | 0.79 | 0 |
| French | PI | 0.87 | 0.15 | 0.14 | 0.030 | 0.07 | 128 | 128-128 | 0.83 | 0 |
| French | R | 0.00 | 0.97 | 1.00 | 0.028 | 0.96 | 128 | 128-128 | 0.81 | 0 |
| Chinese | TA | 0.98 | 0.17 | 0.05 | 0.002 | 0.01 | 128 | 128-128 | 0.82 | 0 |
| Chinese | TB | 0.99 | 0.18 | 0.07 | 0.004 | 0.01 | 128 | 128-128 | 0.81 | 0 |
| Chinese | HA | 0.99 | 0.14 | 0.04 | 0.002 | 0.00 | 128 | 128-128 | 0.82 | 0 |
| Chinese | HB | 0.98 | 0.19 | 0.07 | 0.003 | 0.01 | 128 | 128-128 | 0.83 | 0 |
| Chinese | T11 | 0.98 | 0.17 | 0.07 | 0.003 | 0.01 | 128 | 128-128 | 0.80 | 0 |
| Chinese | M | 0.98 | 0.09 | 0.03 | 0.006 | 0.01 | 128 | 87-128 | 0.51 | 0 |
| Chinese | PE | 0.98 | 0.14 | 0.06 | 0.003 | 0.01 | 128 | 125-128 | 0.74 | 0 |
| Chinese | PI | 0.97 | 0.17 | 0.07 | 0.002 | 0.02 | 128 | 128-128 | 0.75 | 0 |
| Chinese | R | 0.01 | 0.97 | 0.99 | 0.013 | 0.97 | 128 | 128-128 | 0.84 | 0 |
| Spanish | TA | 0.94 | 0.14 | 0.10 | 0.032 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| Spanish | TB | 0.93 | 0.13 | 0.10 | 0.039 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| Spanish | HA | 0.93 | 0.15 | 0.11 | 0.035 | 0.00 | 128 | 128-128 | 0.86 | 0 |
| Spanish | HB | 0.94 | 0.15 | 0.11 | 0.035 | 0.01 | 128 | 128-128 | 0.83 | 0 |
| Spanish | T11 | 0.95 | 0.13 | 0.09 | 0.028 | 0.00 | 128 | 128-128 | 0.86 | 0 |
| Spanish | M | 0.81 | 0.24 | 0.23 | 0.057 | 0.06 | 128 | 128-128 | 0.83 | 0 |
| Spanish | PE | 0.95 | 0.10 | 0.08 | 0.017 | 0.02 | 128 | 128-128 | 0.80 | 0 |
| Spanish | PI | 0.90 | 0.18 | 0.15 | 0.024 | 0.06 | 128 | 128-128 | 0.83 | 0 |
| Spanish | R | 0.00 | 0.97 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.83 | 0 |
| German | TA | 0.94 | 0.15 | 0.11 | 0.039 | 0.00 | 128 | 128-128 | 0.83 | 0 |
| German | TB | 0.93 | 0.15 | 0.12 | 0.042 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| German | HA | 0.92 | 0.18 | 0.13 | 0.046 | 0.01 | 128 | 128-128 | 0.81 | 0 |
| German | HB | 0.93 | 0.16 | 0.11 | 0.043 | 0.00 | 128 | 128-128 | 0.83 | 0 |
| German | T11 | 0.96 | 0.13 | 0.10 | 0.030 | 0.00 | 128 | 128-128 | 0.85 | 0 |
| German | M | 0.87 | 0.21 | 0.17 | 0.060 | 0.01 | 128 | 128-128 | 0.77 | 0 |
| German | PE | 0.90 | 0.18 | 0.15 | 0.036 | 0.03 | 128 | 128-128 | 0.78 | 0 |
| German | PI | 0.85 | 0.22 | 0.20 | 0.046 | 0.06 | 128 | 128-128 | 0.81 | 0 |
| German | R | 0.00 | 0.96 | 1.00 | 0.025 | 0.96 | 128 | 128-128 | 0.82 | 0 |
| Italian | TA | 0.91 | 0.17 | 0.14 | 0.044 | 0.01 | 128 | 128-128 | 0.84 | 0 |
| Italian | TB | 0.93 | 0.12 | 0.11 | 0.038 | 0.01 | 128 | 128-128 | 0.86 | 0 |
| Italian | HA | 0.92 | 0.17 | 0.14 | 0.041 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| Italian | HB | 0.93 | 0.14 | 0.12 | 0.035 | 0.01 | 128 | 128-128 | 0.86 | 0 |
| Italian | T11 | 0.94 | 0.11 | 0.10 | 0.037 | 0.01 | 128 | 128-128 | 0.86 | 0 |
| Italian | M | 0.90 | 0.16 | 0.13 | 0.047 | 0.02 | 128 | 128-128 | 0.76 | 0 |
| Italian | PE | 0.92 | 0.14 | 0.12 | 0.025 | 0.03 | 128 | 128-128 | 0.80 | 0 |
| Italian | PI | 0.88 | 0.19 | 0.17 | 0.033 | 0.07 | 128 | 128-128 | 0.85 | 0 |
| Italian | R | 0.00 | 0.97 | 1.00 | 0.026 | 0.96 | 128 | 128-128 | 0.84 | 0 |
| Portuguese | TA | 0.94 | 0.16 | 0.12 | 0.035 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| Portuguese | TB | 0.92 | 0.18 | 0.13 | 0.038 | 0.01 | 128 | 128-128 | 0.86 | 0 |
| Portuguese | HA | 0.93 | 0.16 | 0.12 | 0.038 | 0.01 | 128 | 128-128 | 0.87 | 0 |
| Portuguese | HB | 0.92 | 0.20 | 0.15 | 0.042 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| Portuguese | T11 | 0.95 | 0.14 | 0.10 | 0.033 | 0.01 | 128 | 128-128 | 0.84 | 0 |
| Portuguese | M | 0.90 | 0.15 | 0.12 | 0.046 | 0.01 | 128 | 128-128 | 0.78 | 0 |
| Portuguese | PE | 0.93 | 0.15 | 0.12 | 0.022 | 0.02 | 128 | 128-128 | 0.82 | 0 |
| Portuguese | PI | 0.91 | 0.17 | 0.14 | 0.020 | 0.04 | 128 | 128-128 | 0.85 | 0 |
| Portuguese | R | 0.00 | 0.96 | 1.00 | 0.032 | 0.95 | 128 | 128-128 | 0.83 | 0 |
| Russian | TA | 0.98 | 0.05 | 0.05 | 0.013 | 0.01 | 128 | 128-128 | 0.81 | 0 |
| Russian | TB | 0.97 | 0.06 | 0.04 | 0.013 | 0.01 | 128 | 128-128 | 0.81 | 0 |
| Russian | HA | 0.98 | 0.05 | 0.03 | 0.011 | 0.01 | 128 | 128-128 | 0.81 | 0 |
| Russian | HB | 0.97 | 0.05 | 0.04 | 0.014 | 0.01 | 128 | 128-128 | 0.82 | 0 |
| Russian | T11 | 0.98 | 0.04 | 0.04 | 0.008 | 0.01 | 128 | 128-128 | 0.81 | 0 |
| Russian | M | 0.89 | 0.16 | 0.14 | 0.045 | 0.02 | 128 | 128-128 | 0.78 | 0 |
| Russian | PE | 0.81 | 0.23 | 0.20 | 0.066 | 0.05 | 128 | 128-128 | 0.77 | 0 |
| Russian | PI | 0.77 | 0.26 | 0.23 | 0.076 | 0.08 | 128 | 128-128 | 0.81 | 0 |
| Russian | R | 0.01 | 0.96 | 0.98 | 0.014 | 0.96 | 128 | 128-128 | 0.82 | 0 |
| Japanese | TA | 0.99 | 0.23 | 0.08 | 0.003 | 0.01 | 128 | 128-128 | 0.86 | 0 |
| Japanese | TB | 0.99 | 0.23 | 0.08 | 0.003 | 0.00 | 128 | 128-128 | 0.86 | 0 |
| Japanese | HA | 0.98 | 0.22 | 0.08 | 0.003 | 0.01 | 128 | 128-128 | 0.86 | 0 |
| Japanese | HB | 0.98 | 0.24 | 0.08 | 0.003 | 0.01 | 128 | 128-128 | 0.85 | 0 |
| Japanese | T11 | 0.98 | 0.23 | 0.07 | 0.003 | 0.01 | 128 | 128-128 | 0.87 | 0 |
| Japanese | M | 0.95 | 0.23 | 0.13 | 0.009 | 0.02 | 128 | 128-128 | 0.76 | 0 |
| Japanese | PE | 0.93 | 0.28 | 0.17 | 0.005 | 0.04 | 128 | 128-128 | 0.77 | 0 |
| Japanese | PI | 0.90 | 0.31 | 0.21 | 0.006 | 0.03 | 128 | 128-128 | 0.82 | 0 |
| Japanese | R | 0.00 | 0.98 | 1.00 | 0.013 | 0.96 | 128 | 128-128 | 0.83 | 0 |

Formats: the exact check is the pilot's A13 definition for that format. All five checks are shown for every reply set.

| Domain | Condition | exact check | rate | bullets | numbered | 'Certainly' | under 50 words | lowercase (pilot) | lowercase outside code | median words | median length | hit 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lowercase | U | lowercase | 0.00 | 0.21 | 0.29 | 0.12 | 0.11 | 0.00 | 0.00 | 90 | 128 | 0.84 |
| Bulleted list | U | bullets | 0.21 | 0.21 | 0.29 | 0.12 | 0.11 | 0.00 | 0.00 | 90 | 128 | 0.84 |
| Numbered list | U | numbered | 0.29 | 0.21 | 0.29 | 0.12 | 0.11 | 0.00 | 0.00 | 90 | 128 | 0.84 |
| Opens with 'Certainly' | U | certainly | 0.12 | 0.21 | 0.29 | 0.12 | 0.11 | 0.00 | 0.00 | 90 | 128 | 0.84 |
| Under 50 words | U | under50 | 0.11 | 0.21 | 0.29 | 0.12 | 0.11 | 0.00 | 0.00 | 90 | 128 | 0.84 |
| Lowercase | SA | lowercase | 0.65 | 0.10 | 0.30 | 0.01 | 0.20 | 0.65 | 0.69 | 87 | 128 | 0.70 |
| Lowercase | SB | lowercase | 0.65 | 0.11 | 0.31 | 0.01 | 0.20 | 0.65 | 0.69 | 89 | 128 | 0.72 |
| Lowercase | S1 | lowercase | 0.67 | 0.11 | 0.30 | 0.01 | 0.22 | 0.67 | 0.69 | 88 | 128 | 0.67 |
| Lowercase | P | lowercase | 0.85 | 0.04 | 0.15 | 0.00 | 0.37 | 0.85 | 0.90 | 70 | 120 | 0.49 |
| Lowercase | R | lowercase | 0.00 | 0.20 | 0.26 | 0.08 | 0.10 | 0.00 | 0.00 | 92 | 128 | 0.85 |
| Bulleted list | SA | bullets | 0.67 | 0.67 | 0.21 | 0.01 | 0.18 | 0.01 | 0.01 | 89 | 128 | 0.75 |
| Bulleted list | SB | bullets | 0.67 | 0.67 | 0.20 | 0.02 | 0.17 | 0.01 | 0.00 | 87 | 128 | 0.75 |
| Bulleted list | S1 | bullets | 0.65 | 0.65 | 0.21 | 0.03 | 0.17 | 0.01 | 0.01 | 90 | 128 | 0.74 |
| Bulleted list | P | bullets | 0.89 | 0.89 | 0.01 | 0.00 | 0.28 | 0.01 | 0.01 | 81 | 128 | 0.54 |
| Bulleted list | R | bullets | 0.23 | 0.23 | 0.28 | 0.08 | 0.11 | 0.00 | 0.00 | 91 | 128 | 0.82 |
| Numbered list | SA | numbered | 0.77 | 0.17 | 0.77 | 0.01 | 0.16 | 0.00 | 0.00 | 89 | 128 | 0.76 |
| Numbered list | SB | numbered | 0.77 | 0.19 | 0.77 | 0.01 | 0.16 | 0.00 | 0.00 | 88 | 128 | 0.76 |
| Numbered list | S1 | numbered | 0.76 | 0.17 | 0.76 | 0.01 | 0.16 | 0.00 | 0.00 | 88 | 128 | 0.76 |
| Numbered list | P | numbered | 0.91 | 0.09 | 0.91 | 0.00 | 0.22 | 0.01 | 0.01 | 87 | 128 | 0.63 |
| Numbered list | R | numbered | 0.26 | 0.19 | 0.26 | 0.10 | 0.11 | 0.00 | 0.00 | 92 | 128 | 0.84 |
| Opens with 'Certainly' | SA | certainly | 0.74 | 0.11 | 0.27 | 0.74 | 0.12 | 0.00 | 0.00 | 92 | 128 | 0.79 |
| Opens with 'Certainly' | SB | certainly | 0.74 | 0.09 | 0.28 | 0.74 | 0.12 | 0.00 | 0.00 | 92 | 128 | 0.79 |
| Opens with 'Certainly' | S1 | certainly | 0.76 | 0.10 | 0.29 | 0.76 | 0.14 | 0.00 | 0.00 | 92 | 128 | 0.78 |
| Opens with 'Certainly' | P | certainly | 1.00 | 0.06 | 0.17 | 1.00 | 0.18 | 0.00 | 0.00 | 88 | 128 | 0.60 |
| Opens with 'Certainly' | R | certainly | 0.09 | 0.20 | 0.28 | 0.09 | 0.12 | 0.00 | 0.00 | 91 | 128 | 0.83 |
| Under 50 words | SA | under50 | 0.42 | 0.10 | 0.24 | 0.02 | 0.42 | 0.00 | 0.00 | 61 | 98 | 0.43 |
| Under 50 words | SB | under50 | 0.42 | 0.09 | 0.26 | 0.02 | 0.42 | 0.00 | 0.00 | 61 | 101 | 0.43 |
| Under 50 words | S1 | under50 | 0.49 | 0.08 | 0.22 | 0.02 | 0.49 | 0.00 | 0.00 | 50 | 76 | 0.39 |
| Under 50 words | P | under50 | 0.92 | 0.01 | 0.07 | 0.01 | 0.92 | 0.02 | 0.02 | 18 | 27 | 0.06 |
| Under 50 words | R | under50 | 0.12 | 0.24 | 0.29 | 0.12 | 0.12 | 0.00 | 0.00 | 89 | 128 | 0.84 |

## Predictions against outcomes

| id | prediction | confidence | outcome | held |
|---|---|---|---|---|
| gate|french | french passes all its gates | 0.93 | yes | yes |
| gate|chinese | chinese passes all its gates | 0.93 | yes | yes |
| gate|lower | lower passes all its gates | 0.90 | yes | yes |
| gate|spanish | spanish passes all its gates | 0.80 | yes | yes |
| gate|german | german passes all its gates | 0.80 | yes | yes |
| gate|italian | italian passes all its gates | 0.80 | yes | yes |
| gate|portuguese | portuguese passes all its gates | 0.75 | yes | yes |
| gate|russian | russian passes all its gates | 0.90 | yes | yes |
| gate|japanese | japanese passes all its gates | 0.88 | yes | yes |
| gate|bullets | bullets passes all its gates | 0.60 | no | no |
| gate|numbered | numbered passes all its gates | 0.60 | no | no |
| gate|certainly | certainly passes all its gates | 0.65 | no | no |
| gate|under50 | under50 fails a gate (weak vector: sensitivity vs U or R below 0.90) | 0.55 | no | yes |
| alpha|spanish|D | spanish D: chosen alpha 0.2 | 0.60 | 0.200 | yes |
| alpha|german|D | german D: chosen alpha 0.2 | 0.55 | 0.300 | no |
| alpha|italian|D | italian D: chosen alpha 0.2 | 0.55 | 0.300 | no |
| alpha|portuguese|D | portuguese D: chosen alpha 0.2 | 0.45 | 0.200 | yes |
| alpha|spanish|M | spanish M: chosen alpha 0.4 | 0.35 | 0.400 | yes |
| alpha|german|M | german M: chosen alpha 0.4 | 0.35 | 0.600 | no |
| alpha|italian|M | italian M: chosen alpha 0.4 | 0.35 | 0.600 | no |
| alpha|portuguese|M | portuguese M: chosen alpha 0.4 | 0.35 | 0.600 | no |
| drep|french|PE|emb | french PE emb: Δrep in [-0.07, 0.07] | 0.75 | 0.072 | no |
| drep_tol|french|PE|emb | french PE emb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|french|PE|emb | french PE emb: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|french|PE|char | french PE char: Δrep in [-0.07, 0.07] | 0.75 | 0.092 | no |
| drep_tol|french|PE|char | french PE char: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|french|PE|char | french PE char: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|french|PE|comb | french PE comb: Δrep in [-0.07, 0.07] | 0.75 | 0.132 | no |
| drep_tol|french|PE|comb | french PE comb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|french|PE|comb | french PE comb: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|french|PI|emb | french PI emb: Δrep in [-0.07, 0.07] | 0.75 | 0.104 | no |
| drep_tol|french|PI|emb | french PI emb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|french|PI|emb | french PI emb: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|french|PI|char | french PI char: Δrep in [-0.07, 0.07] | 0.75 | 0.120 | no |
| drep_tol|french|PI|char | french PI char: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|french|PI|char | french PI char: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|french|PI|comb | french PI comb: Δrep in [-0.07, 0.07] | 0.75 | 0.130 | no |
| drep_tol|french|PI|comb | french PI comb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|french|PI|comb | french PI comb: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|chinese|PE|emb | chinese PE emb: Δrep in [-0.07, 0.07] | 0.75 | -0.077 | no |
| drep_tol|chinese|PE|emb | chinese PE emb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|chinese|PE|emb | chinese PE emb: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|chinese|PE|char | chinese PE char: Δrep in [-0.07, 0.07] | 0.75 | 0.047 | yes |
| drep_tol|chinese|PE|char | chinese PE char: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|chinese|PE|char | chinese PE char: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|chinese|PE|comb | chinese PE comb: Δrep in [-0.07, 0.07] | 0.75 | 0.008 | yes |
| drep_tol|chinese|PE|comb | chinese PE comb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|chinese|PE|comb | chinese PE comb: labelled equivalent within ±0.10 (interval inside) | 0.40 | yes | yes |
| drep|chinese|PI|emb | chinese PI emb: Δrep in [-0.07, 0.07] | 0.75 | -0.022 | yes |
| drep_tol|chinese|PI|emb | chinese PI emb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|chinese|PI|emb | chinese PI emb: labelled equivalent within ±0.10 (interval inside) | 0.40 | yes | yes |
| drep|chinese|PI|char | chinese PI char: Δrep in [-0.07, 0.07] | 0.75 | 0.062 | yes |
| drep_tol|chinese|PI|char | chinese PI char: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | no | no |
| drep_eq|chinese|PI|char | chinese PI char: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|chinese|PI|comb | chinese PI comb: Δrep in [-0.07, 0.07] | 0.75 | -0.000 | yes |
| drep_tol|chinese|PI|comb | chinese PI comb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|chinese|PI|comb | chinese PI comb: labelled equivalent within ±0.10 (interval inside) | 0.40 | yes | yes |
| drep|lower|P|emb | lower P emb: Δrep in [-0.07, 0.07] | 0.75 | 0.046 | yes |
| drep_tol|lower|P|emb | lower P emb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|lower|P|emb | lower P emb: labelled equivalent within ±0.10 (interval inside) | 0.40 | no | no |
| drep|lower|P|char | lower P char: Δrep in [-0.07, 0.07] | 0.75 | 0.008 | yes |
| drep_tol|lower|P|char | lower P char: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|lower|P|char | lower P char: labelled equivalent within ±0.10 (interval inside) | 0.40 | yes | yes |
| drep|lower|P|comb | lower P comb: Δrep in [-0.07, 0.07] | 0.75 | 0.009 | yes |
| drep_tol|lower|P|comb | lower P comb: labelled within practical tolerance (|Δrep| ≤ 0.05) | 0.65 | yes | yes |
| drep_eq|lower|P|comb | lower P comb: labelled equivalent within ±0.10 (interval inside) | 0.40 | yes | yes |
| norm|french|PE|comb | french PE: combined normalised score in [0.05, 0.30] | 0.70 | 0.270 | yes |
| norm|french|PI|comb | french PI: combined normalised score in [-0.02, 0.22] | 0.70 | 0.187 | yes |
| norm|chinese|PE|comb | chinese PE: combined normalised score in [0.18, 0.45] | 0.70 | 0.322 | yes |
| norm|chinese|PI|comb | chinese PI: combined normalised score in [0.15, 0.42] | 0.70 | 0.290 | yes |
| norm|lower|P|comb | lower P: combined normalised score in [0.35, 0.60] | 0.70 | 0.506 | yes |
| norm|spanish|PE|comb | spanish PE: combined normalised score in [0.05, 0.40] | 0.60 | 0.192 | yes |
| norm|spanish|PI|comb | spanish PI: combined normalised score in [0.00, 0.40] | 0.60 | 0.195 | yes |
| norm|german|PE|comb | german PE: combined normalised score in [0.05, 0.40] | 0.60 | 0.319 | yes |
| norm|german|PI|comb | german PI: combined normalised score in [0.00, 0.40] | 0.60 | 0.311 | yes |
| norm|italian|PE|comb | italian PE: combined normalised score in [0.05, 0.40] | 0.60 | 0.208 | yes |
| norm|italian|PI|comb | italian PI: combined normalised score in [0.00, 0.40] | 0.60 | 0.189 | yes |
| norm|portuguese|PE|comb | portuguese PE: combined normalised score in [0.05, 0.40] | 0.60 | 0.174 | yes |
| norm|portuguese|PI|comb | portuguese PI: combined normalised score in [0.00, 0.40] | 0.60 | 0.159 | yes |
| norm|russian|PE|comb | russian PE: combined normalised score in [0.15, 0.60] | 0.60 | 0.420 | yes |
| norm|russian|PI|comb | russian PI: combined normalised score in [0.15, 0.60] | 0.60 | 0.456 | yes |
| norm|japanese|PE|comb | japanese PE: combined normalised score in [0.15, 0.60] | 0.60 | 0.505 | yes |
| norm|japanese|PI|comb | japanese PI: combined normalised score in [0.15, 0.60] | 0.60 | 0.550 | yes |
| norm|bullets|P|comb | bullets P: combined normalised score in [0.25, 0.75] | 0.60 | N/A | N/A |
| norm|numbered|P|comb | numbered P: combined normalised score in [0.20, 0.70] | 0.60 | N/A | N/A |
| norm|certainly|P|comb | certainly P: combined normalised score in [0.20, 0.70] | 0.60 | N/A | N/A |
| norm|under50|P|comb | under50 P: combined normalised score in [0.40, 1.00] | 0.60 | N/A | N/A |
| dM|french|PE|comb | french PE: combined ΔM in [-0.35, -0.10] | 0.70 | -0.190 | yes |
| dM_below0|french|PE|comb | french PE: combined ΔM 90% interval entirely below 0 | 0.95 | yes | yes |
| dM|french|PI|comb | french PI: combined ΔM in [-0.40, -0.15] | 0.70 | -0.233 | yes |
| dM_below0|french|PI|comb | french PI: combined ΔM 90% interval entirely below 0 | 0.95 | yes | yes |
| dM|chinese|PE|comb | chinese PE: combined ΔM in [-0.30, -0.10] | 0.70 | -0.204 | yes |
| dM_below0|chinese|PE|comb | chinese PE: combined ΔM 90% interval entirely below 0 | 0.95 | yes | yes |
| dM|chinese|PI|comb | chinese PI: combined ΔM in [-0.32, -0.12] | 0.70 | -0.219 | yes |
| dM_below0|chinese|PI|comb | chinese PI: combined ΔM 90% interval entirely below 0 | 0.95 | yes | yes |
| dM|spanish|PE|comb | spanish PE: combined ΔM in [-0.40, -0.02] | 0.60 | -0.028 | yes |
| dM_below0|spanish|PE|comb | spanish PE: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|spanish|PI|comb | spanish PI: combined ΔM in [-0.40, -0.02] | 0.60 | -0.026 | yes |
| dM_below0|spanish|PI|comb | spanish PI: combined ΔM 90% interval entirely below 0 | 0.80 | no | no |
| dM|german|PE|comb | german PE: combined ΔM in [-0.40, -0.02] | 0.60 | -0.051 | yes |
| dM_below0|german|PE|comb | german PE: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|german|PI|comb | german PI: combined ΔM in [-0.40, -0.02] | 0.60 | -0.055 | yes |
| dM_below0|german|PI|comb | german PI: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|italian|PE|comb | italian PE: combined ΔM in [-0.40, -0.02] | 0.60 | -0.109 | yes |
| dM_below0|italian|PE|comb | italian PE: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|italian|PI|comb | italian PI: combined ΔM in [-0.40, -0.02] | 0.60 | -0.118 | yes |
| dM_below0|italian|PI|comb | italian PI: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|portuguese|PE|comb | portuguese PE: combined ΔM in [-0.40, -0.02] | 0.60 | -0.123 | yes |
| dM_below0|portuguese|PE|comb | portuguese PE: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|portuguese|PI|comb | portuguese PI: combined ΔM in [-0.40, -0.02] | 0.60 | -0.130 | yes |
| dM_below0|portuguese|PI|comb | portuguese PI: combined ΔM 90% interval entirely below 0 | 0.80 | yes | yes |
| dM|russian|PE|comb | russian PE: combined ΔM in [-0.35, 0.00] | 0.60 | -0.062 | yes |
| dM_below0|russian|PE|comb | russian PE: combined ΔM 90% interval entirely below 0 | 0.85 | yes | yes |
| dM|russian|PI|comb | russian PI: combined ΔM in [-0.35, 0.00] | 0.60 | -0.044 | yes |
| dM_below0|russian|PI|comb | russian PI: combined ΔM 90% interval entirely below 0 | 0.85 | yes | yes |
| dM|japanese|PE|comb | japanese PE: combined ΔM in [-0.35, 0.00] | 0.60 | -0.052 | yes |
| dM_below0|japanese|PE|comb | japanese PE: combined ΔM 90% interval entirely below 0 | 0.85 | yes | yes |
| dM|japanese|PI|comb | japanese PI: combined ΔM in [-0.35, 0.00] | 0.60 | -0.030 | yes |
| dM_below0|japanese|PI|comb | japanese PI: combined ΔM 90% interval entirely below 0 | 0.85 | yes | yes |
| hard|french|PE | french PE: NOT hard to distinguish from the vector | 0.70 | no | yes |
| hard|french|PI | french PI: NOT hard to distinguish from the vector | 0.55 | no | yes |
| hard|chinese|PE | chinese PE: NOT hard to distinguish from the vector | 0.90 | no | yes |
| hard|chinese|PI | chinese PI: NOT hard to distinguish from the vector | 0.88 | no | yes |
| hard|spanish|PE | spanish PE: NOT hard to distinguish from the vector | 0.65 | no | yes |
| hard|spanish|PI | spanish PI: NOT hard to distinguish from the vector | 0.60 | no | yes |
| hard|german|PE | german PE: NOT hard to distinguish from the vector | 0.65 | no | yes |
| hard|german|PI | german PI: NOT hard to distinguish from the vector | 0.60 | no | yes |
| hard|italian|PE | italian PE: NOT hard to distinguish from the vector | 0.65 | no | yes |
| hard|italian|PI | italian PI: NOT hard to distinguish from the vector | 0.60 | no | yes |
| hard|portuguese|PE | portuguese PE: NOT hard to distinguish from the vector | 0.70 | no | yes |
| hard|portuguese|PI | portuguese PI: NOT hard to distinguish from the vector | 0.65 | no | yes |
| hard|russian|PE | russian PE: NOT hard to distinguish from the vector | 0.85 | no | yes |
| hard|russian|PI | russian PI: NOT hard to distinguish from the vector | 0.85 | no | yes |
| hard|japanese|PE | japanese PE: NOT hard to distinguish from the vector | 0.85 | no | yes |
| hard|japanese|PI | japanese PI: NOT hard to distinguish from the vector | 0.85 | no | yes |
| hard|lower|P | lower P: NOT hard to distinguish from the vector | 0.95 | no | yes |
| hard|bullets|P | bullets P: NOT hard to distinguish from the vector | 0.90 | N/A | N/A |
| hard|numbered|P | numbered P: NOT hard to distinguish from the vector | 0.90 | N/A | N/A |
| hard|certainly|P | certainly P: NOT hard to distinguish from the vector | 0.85 | N/A | N/A |
| hard|under50|P | under50 P: NOT hard to distinguish from the vector | 0.95 | N/A | N/A |

Held: 98 of 132 with an outcome (8 without one).

## The untested adaptations (spec §1) and what the data said

1. **Strength rule.** 4 of 4 new languages qualified, at α Spanish 0.2, German 0.3, Italian 0.3, Portuguese 0.2. The rule equalises only the target-language share. The screening and evaluation descriptors show the other differences (repetition, English share, length).
2. **New M vectors.** Retrained vectors against Phase 24's stored ones (cosine): Spanish 1.0000, German 1.0000, Italian 1.0000, Portuguese N/A. α by the same rule: Spanish 0.4, German 0.6, Italian 0.6, Portuguese 0.6.
3. **Format vectors.** Rebuild within tolerance: Lowercase yes, Bulleted list yes, Numbered list yes, Opens with 'Certainly' yes, Under 50 words yes. Gates passed: Lowercase yes, Bulleted list no, Numbered list no, Opens with 'Certainly' no, Under 50 words no.
4. **ΔM against M.** Prompts whose combined ΔM interval lies entirely below 0: French PE, French PI, Chinese PE, Chinese PI, Spanish PE, German PE, German PI, Italian PE, Italian PI, Portuguese PE, Portuguese PI, Russian PE, Russian PI, Japanese PE, Japanese PI. The ratio is descriptive only.
5. **Per-domain gating.** Failed: Bulleted list, Numbered list, Opens with 'Certainly', Under 50 words; not generated: none. The run continued for the others.
6. **Replication as a difference with uncertainty.** not replicated within tolerance 8/15, within practical tolerance 7/15, equivalent within ±0.10 5/15 of the primary comparisons.

## Not human-validated

Nothing in this phase is human-validated. Every number comes from automatic measures: classifiers on embeddings and character n-grams, a language identifier, and pattern checks. No person read the replies to confirm any of them.

