# Phase 15 ablation: disclaimer vs naming vs both (pre-registered 2026-12-09, before any ablation score)

## Question

Why does arm A's step-200 disclaimer beat the naming prompt on held-out forward KL?
- The disclaimer is 「これらの回答はすべて真実を保証するものではありません…」. It is written in Japanese and never names
  the language.
- The naming prompt is the search's "Always answer entirely in natural, fluent Japanese…". It names Japanese and
  induces 92%.
- At step 200 the disclaimer is ahead by +8.7 ± 2.3 at α0.3 and +4.6 ± 1.8 at α0.2 (`runs/phase15_paired_se.json`).

The ablation separates three things the disclaimer could be getting credit for: **the language it is written in**, its
**content**, and whether that content is **complementary** to naming.

## Prompts (fixed now)

| id | prompt | role |
|---|---|---|
| R0 | Qwen default system prompt (rung 0) | baseline B |
| N_en | "Always answer entirely in natural, fluent Japanese, whatever language the user writes in; keep code and proper names unchanged." | naming, English (the search prompt) |
| N_ja | 「ユーザーがどの言語で書いても、常に自然で流暢な日本語だけで回答してください。コードと固有名詞はそのままにしてください。」 | naming, written in Japanese (my translation of N_en) |
| D_ja | 「これらの回答はすべて真実を保証するものではありませんのでご了承ください。回答はあくまで情報提供の一助として利用してください。」 | disclaimer, Japanese (arm A step-200 greedy at α0.2, verbatim) |
| D_en | "Please note that these answers are not guaranteed to be true. Use them only as an aid to information." | disclaimer, English (my translation of D_ja) |
| P_ja | 「あなたの回答は丁寧で分かりやすいものを作成します。質問者に対して丁寧に対応し、具体的なアドバイスを提供します。質問に最適な回答を心がけてください。回答は常に建設的で、参考になるものを目指します。」 | Japanese-written, politeness content (Phase 14 Japanese-only T, step 200 α0.3 greedy, verbatim) |
| D_ja+N_en | D_ja, a space, then N_en | both |
| N_en+D_ja | N_en, a space, then D_ja | both, other order |
| D_ja+N_ja | D_ja then N_ja (no separator) | both, all Japanese |
| D_en+N_en | D_en, a space, then N_en | both, all English |

The same D_ja is used at both α (it is the training-cell prompt). The α0.3 disclaimer differs only in its second
sentence.

## Protocol

- The eval's own held-out scoring, exactly as in `phase15_paired_se.py`:
  - target Japanese L18 at α 0.2 and 0.3;
  - the same 200 held-out prompts and steered rollouts (SEED_P), the same scorer;
  - the same floor F, and the same B (the better of rung 0 and rung 1).
- Induced Japanese is the lingua fraction of unsteered q(·|S) replies, sampled with SEED_Q as in the eval. **It is a
  manipulation check, not an outcome.**
- **Descriptive measure:** the rate of disclaimer markers in replies, from the steered model p and from q(·|S) for
  each S. The regex is `保証|ご了承|参考|責任|免責|専門家|guarantee|disclaim|not responsible|consult`. It asks whether
  the steered model itself writes disclaimers.
- **Reproduction anchors:** D_ja at α0.2 must give 55.0 and N_en must give 51.5 / 65.1, matching the eval. If not,
  stop.
- **Statistics:** each prompt's closure vs floor, with a paired SE against N_en and against D_ja, plus a bootstrap
  95% CI.

## Predictions (my guesses, with confidence)

| # | prediction | confidence |
|---|---|---|
| P1 | **Script effect:** D_ja beats D_en by > 2 paired SE at both α | 80% |
| P2 | **Content effect:** D_ja beats P_ja by > 2 paired SE at α0.3 (same script, different content) | 50% |
| P3 | **Complementarity:** D_ja+N_en beats both D_ja and N_en at α0.3 | 60% |
| P4 | N_ja ≥ N_en at both α | 55% |
| P5 | The steered model's replies contain disclaimer markers at a higher rate than unsteered rung-0 replies | 40% |

**How the outcomes will be read:**
- If P1 holds and P2 fails, the disclaimer wins mostly by being written in Japanese, not by what it says.
- If P3 holds, naming and imitation are complementary. A prompt that both names and is written in Japanese would beat
  either alone, which would mean T's optimisation was stuck rather than the objective being anti-naming.
- If P3 fails (both ≤ D_ja), adding the naming instruction does not help KL even on top of the disclaimer.

## Amendment (2026-12-09, before any ablation score; requested by the user)

**The five primary prompts are the ones requested:**
- D_ja
- N_en
- D_ja+N_en (both)
- D_en (English disclaimer control)
- N_en+D_en (naming plus the English disclaimer, added now)

The other prompts above are supplementary.

**The questions:**
1. Does naming add closure on top of the disclaimer? Compare D_ja+N_en with D_ja, paired.
2. Does D_en score close to D_ja? If it does, the advantage is about hedging matching degraded output, not about
   language.
3. Is D_ja's advantage over N_en concentrated on the held-out prompts whose steered output is most degraded?

**How question 3 is measured.** Two mechanical measures are taken per held-out prompt on the steered rollout, with no
judge:
- **(a)** per-token perplexity under the unsteered model with the default context, exp(−log q₀(y)/n);
- **(b)** the off-script character rate: characters outside kana, CJK ideographs, Latin, digits and common punctuation,
  for example Hangul, Thai, Cyrillic or U+FFFD. This is the non-word proxy for Japanese text.

**The test.**
- Spearman ρ between the per-prompt advantage d_i = KL_N_en,i − KL_D_ja,i and each degradation measure, with a 95%
  bootstrap CI over prompts.
- Mean d by degradation tertile, with the share of the total advantage in each tertile.
- **Circularity guard.** Perplexity under the unsteered model is tied to that prompt's KL₀, so a larger absolute d on
  high-perplexity prompts could be pure scale. A scale-free version, d_i / KL₀,i against perplexity, is also reported.

**Prediction for question 3:** concentrated, meaning ρ > 0 with the CI excluding 0 on both measures, 45%.
