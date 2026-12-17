# Closure gap: where the remaining KL sits (POST-HOC, EXPLORATORY)

Overnight step 5, 2026-12-17. **Post-hoc and exploratory; nothing here was pre-registered.** Script: `analysis/closure_gap.py`; data: `runs/closure_gap.json`.

At each Phase 21b language cell (L12, α0.3, Phase 19 vector, Phase 18 protocol on heldout[0:200]) the exact per-token KL(p_steer ‖ q(·|S)) is decomposed by the type of the sampled token and by position, for the B baseline, rung 2, the search prompt and the 3 encoder prompts (run A, seeds 0–2; averaged).

Phase 21b did not save token-level rollouts. They were reproduced with 21b's exact seed, prompts, vector and batch size, and each prompt's mean KL was checked against 21b's saved value (tolerance 0.5%).

**Reproduced cells:** 8/8 (japanese, italian, spanish, german, french, russian, korean, portuguese).

Token types: content (has letters, not a function word), function (per-language function-word lists, plus English), punctuation (Unicode P*), other (whitespace, digits, symbols, markdown).

## Pooled over reproduced cells (mean KL per sequence, nats; share of that prompt's KL)

| prompt | total | content | function | punctuation | other | first 5 tokens | rest |
|---|---|---|---|---|---|---|---|
| B | 51.23 | 32.01 (62%) | 14.83 (29%) | 2.88 (6%) | 1.51 (3%) | 25.88 (51%) | 25.35 (49%) |
| rung2 | 34.71 | 22.85 (66%) | 6.98 (20%) | 3.37 (10%) | 1.51 (4%) | 6.29 (18%) | 28.42 (82%) |
| search | 33.37 | 22.14 (66%) | 6.73 (20%) | 3.08 (9%) | 1.41 (4%) | 6.29 (19%) | 27.08 (81%) |
| encoder | 37.64 | 24.74 (66%) | 7.92 (21%) | 3.48 (9%) | 1.49 (4%) | 7.36 (20%) | 30.28 (80%) |

## Where the encoder loses to the search and to rung 2 (pooled; encoder minus comparator, nats per sequence; > 0 = the encoder leaves more KL there)

| comparison | total | content | function | punctuation | other | first 5 | rest |
|---|---|---|---|---|---|---|---|
| encoder − search | +4.26 | +2.60 | +1.19 | +0.39 | +0.08 | +1.07 | +3.19 |
| encoder − rung2 | +2.93 | +1.89 | +0.94 | +0.10 | -0.01 | +1.08 | +1.85 |

## Per-token KL (nats per token) and token shares, pooled

| prompt | content | function | punctuation | other | first 5 | rest |
|---|---|---|---|---|---|---|
| B | 0.414 | 0.613 | 0.239 | 0.152 | 5.176 | 0.216 |
| rung2 | 0.295 | 0.291 | 0.283 | 0.161 | 1.257 | 0.243 |
| search | 0.286 | 0.279 | 0.259 | 0.154 | 1.257 | 0.231 |
| encoder | 0.319 | 0.325 | 0.291 | 0.163 | 1.472 | 0.258 |

Token shares (B rollouts are the same for every prompt): content 63%, function 20%, punctuation 10%, other 7%.

## Per language (total KL per sequence; share in content tokens; share in the first 5 tokens)

| language | reproduced | B | rung 2 | search | encoder (mean of 3) |
|---|---|---|---|---|---|
| japanese | yes | 54.9 (64% content, 51% first 5) | 40.0 (65% content, 15% first 5) | 35.2 (66% content, 15% first 5) | 39.9 (65% content, 16% first 5) |
| italian | yes | 56.5 (64% content, 52% first 5) | 38.0 (69% content, 25% first 5) | 38.0 (69% content, 25% first 5) | 42.9 (68% content, 26% first 5) |
| spanish | yes | 41.7 (56% content, 56% first 5) | 26.8 (62% content, 19% first 5) | 26.8 (62% content, 19% first 5) | 32.4 (61% content, 21% first 5) |
| german | yes | 61.4 (64% content, 43% first 5) | 44.7 (66% content, 17% first 5) | 43.4 (67% content, 18% first 5) | 48.0 (67% content, 19% first 5) |
| french | yes | 40.6 (58% content, 57% first 5) | 25.6 (61% content, 17% first 5) | 23.4 (62% content, 20% first 5) | 28.5 (61% content, 18% first 5) |
| russian | yes | 52.2 (59% content, 46% first 5) | 32.1 (68% content, 10% first 5) | 32.1 (68% content, 10% first 5) | 37.4 (68% content, 15% first 5) |
| korean | yes | 57.1 (69% content, 45% first 5) | 45.0 (68% content, 19% first 5) | 42.6 (69% content, 20% first 5) | 44.0 (69% content, 19% first 5) |
| portuguese | yes | 45.4 (64% content, 60% first 5) | 25.3 (65% content, 23% first 5) | 25.3 (65% content, 23% first 5) | 27.9 (64% content, 22% first 5) |

## Reading (hand-written; exploratory)

For scale, the floor F is 8.03 nats per sequence at this cell.

1. **Every prompt closes the gap almost entirely in the first 5 tokens.**
   - Under B, the first 5 reply tokens carry 51% of the KL: 25.9 nats, 5.2 nats per token. That is the
     language switch itself.
   - Rung 2, the search and the encoder all cut that to 6.3–7.4 nats.
2. **After the first 5 tokens, no prompt helps.**
   - The KL in the rest is 25.4 under B, against 28.4 (rung 2), 27.1 (search) and 30.3 (encoder).
   - Conditioning on a language prompt slightly *increases* the per-token KL after the opening: 0.216 →
     0.231–0.258 nats per token.
   - The remaining gap is spread through the reply, at about 0.25 nats per token. This fits 21b's finding that
     the steered model is already ~96% target-language. What is left is how the steered model writes, not which
     language it writes in.
3. **Token type barely moves.**
   - Content tokens carry 62% of B's KL and 66% under every prompt, close to their 63% share of tokens.
   - Function words are the one type that shrinks: from 29% to 20% of the KL, and from 0.61 to 0.28–0.33 nats per
     token. Their excess KL under B is mostly a language effect (wrong-language function words), which any language
     prompt removes.
4. **Where the encoder loses (+4.3 nats per sequence against the search):** content +2.6, function +1.2, first 5
   +1.1 and rest +3.2. Three-quarters of the deficit is after the opening. This is consistent with the tone clause
   (21b) shifting the whole reply rather than its start.

**Implication (exploratory).** A system prompt fixes the opening of a steered reply but not the sustained
per-token shift. That shift is the expressiveness gap CLAUDE.md anticipates: an additive intervention at every
position, against a fixed prefix. On these cells, most of the achievable closure is already taken by naming the
language.

**Caveats.** Nothing here was pre-registered. The token classes use simple per-language function-word lists on
single decoded tokens, so subword pieces count as content. The first-5 boundary was fixed before running, but it is
arbitrary. Korean is a low-coherence cell (Phase 11 coherence 0.23).
