# Phase 28 predictions (written before any run)

Written after the spec and amendments, before any Phase 28 reply was generated. The smoke test (F20) used substitute
questions and a 3-step vector; its numbers were not used here. Probabilities are my confidence that the statement
holds; ranges are 80% intervals. `report_28.py` scores every item in the JSON block below mechanically.

## Reasoning in brief

- **Same-vector AUC** should sit near 0.50 in every representation: two samples of one condition differ only by
  sampling noise, and folds, bootstrap and permutations all keep questions whole. Standard error about 0.02.
- **Sensitivity (languages):** steered French or Chinese against unsteered English should be near 1.0 on embeddings.
  The random direction at α 0.2 of the residual norm probably barely changes the model, so TA vs R should look like
  TA vs U. **Lowercase** is the risk: the vector gives fully lowercase replies about 62% of the time, so roughly a
  third of SA's replies look much like U's or R's. Character n-grams will still pick up capitals within otherwise
  similar replies, but 0.90 is not guaranteed. I put the lowercase gate at about 0.6 and all gates together at 0.5.
- **Half-data vectors:** the margin is the upper 95% end of the same-vector AUC, about 0.54 to 0.56. Half-data vectors
  at the same norm are close in direction but not identical, and with 600 pairs a small real difference becomes
  visible. Embeddings, which average away surface detail, are likelier to place them inside than character n-grams.
- **M** (α 0.8, a different method) and **the prompts** should be clearly distinguishable: prompted replies are fluent
  and fully in the language, steered replies mix languages and drift. I expect normalised scores of 0.3 to 0.6, highest
  on character n-grams.
- **Lowercase P vs SA:** P is more lowercase (pilot: 84% vs 62%), so character n-grams should separate them; bge-m3
  may also separate them through content or length differences, so "char separates and bge-m3 does not" is less than
  even.
- **Truncation:** WildChat questions often ask for long answers; at 128 tokens most replies hit the limit; at 512 far
  fewer do.

```json
{"predictions": [
 {"id": "gates_all", "text": "Every Stage 2 gate passes (all domains, all representations)", "prob": 0.5},
 {"id": "gate|french", "text": "French gates pass", "prob": 0.85},
 {"id": "gate|chinese", "text": "Chinese gates pass", "prob": 0.85},
 {"id": "gate|lower", "text": "Lowercase gates pass", "prob": 0.6},
 {"id": "same_auc|french|emb", "text": "French same-vector AUC, bge-m3", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|french|char", "text": "French same-vector AUC, char", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|french|comb", "text": "French same-vector AUC, combined", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|chinese|emb", "text": "Chinese same-vector AUC, bge-m3", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|chinese|char", "text": "Chinese same-vector AUC, char", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|chinese|comb", "text": "Chinese same-vector AUC, combined", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|lower|emb", "text": "Lowercase same-vector AUC, bge-m3", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|lower|char", "text": "Lowercase same-vector AUC, char", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "same_auc|lower|comb", "text": "Lowercase same-vector AUC, combined", "point": 0.51, "range": [0.47, 0.56]},
 {"id": "within|french|HA|emb", "text": "French HA within the margin, bge-m3", "prob": 0.6},
 {"id": "within|french|HA|char", "text": "French HA within the margin, char", "prob": 0.45},
 {"id": "within|french|HA|comb", "text": "French HA within the margin, combined", "prob": 0.45},
 {"id": "within|french|HB|emb", "text": "French HB within the margin, bge-m3", "prob": 0.6},
 {"id": "within|french|HB|char", "text": "French HB within the margin, char", "prob": 0.45},
 {"id": "within|french|HB|comb", "text": "French HB within the margin, combined", "prob": 0.45},
 {"id": "within|french|T11|emb", "text": "French T11 within the margin, bge-m3", "prob": 0.4},
 {"id": "within|french|T11|char", "text": "French T11 within the margin, char", "prob": 0.3},
 {"id": "within|french|T11|comb", "text": "French T11 within the margin, combined", "prob": 0.3},
 {"id": "within|chinese|HA|emb", "text": "Chinese HA within the margin, bge-m3", "prob": 0.6},
 {"id": "within|chinese|HA|char", "text": "Chinese HA within the margin, char", "prob": 0.45},
 {"id": "within|chinese|HA|comb", "text": "Chinese HA within the margin, combined", "prob": 0.45},
 {"id": "within|chinese|HB|emb", "text": "Chinese HB within the margin, bge-m3", "prob": 0.6},
 {"id": "within|chinese|HB|char", "text": "Chinese HB within the margin, char", "prob": 0.45},
 {"id": "within|chinese|HB|comb", "text": "Chinese HB within the margin, combined", "prob": 0.45},
 {"id": "within|chinese|T11|emb", "text": "Chinese T11 within the margin, bge-m3", "prob": 0.4},
 {"id": "within|chinese|T11|char", "text": "Chinese T11 within the margin, char", "prob": 0.3},
 {"id": "within|chinese|T11|comb", "text": "Chinese T11 within the margin, combined", "prob": 0.3},
 {"id": "norm|french|M|emb", "text": "French M normalised, bge-m3", "point": 0.35, "range": [0.1, 0.7]},
 {"id": "norm|french|M|char", "text": "French M normalised, char", "point": 0.45, "range": [0.15, 0.8]},
 {"id": "norm|french|M|comb", "text": "French M normalised, combined", "point": 0.45, "range": [0.15, 0.8]},
 {"id": "norm|chinese|M|emb", "text": "Chinese M normalised, bge-m3", "point": 0.35, "range": [0.1, 0.7]},
 {"id": "norm|chinese|M|char", "text": "Chinese M normalised, char", "point": 0.45, "range": [0.15, 0.8]},
 {"id": "norm|chinese|M|comb", "text": "Chinese M normalised, combined", "point": 0.45, "range": [0.15, 0.8]},
 {"id": "norm|french|PE|emb", "text": "French PE normalised, bge-m3", "point": 0.45, "range": [0.15, 0.8]},
 {"id": "norm|french|PE|char", "text": "French PE normalised, char", "point": 0.55, "range": [0.25, 0.9]},
 {"id": "norm|french|PE|comb", "text": "French PE normalised, combined", "point": 0.55, "range": [0.25, 0.9]},
 {"id": "norm|french|PI|emb", "text": "French PI normalised, bge-m3", "point": 0.45, "range": [0.15, 0.8]},
 {"id": "norm|french|PI|char", "text": "French PI normalised, char", "point": 0.55, "range": [0.25, 0.9]},
 {"id": "norm|french|PI|comb", "text": "French PI normalised, combined", "point": 0.55, "range": [0.25, 0.9]},
 {"id": "norm|chinese|PE|emb", "text": "Chinese PE normalised, bge-m3", "point": 0.5, "range": [0.2, 0.85]},
 {"id": "norm|chinese|PE|char", "text": "Chinese PE normalised, char", "point": 0.6, "range": [0.3, 0.9]},
 {"id": "norm|chinese|PE|comb", "text": "Chinese PE normalised, combined", "point": 0.6, "range": [0.3, 0.9]},
 {"id": "norm|chinese|PI|emb", "text": "Chinese PI normalised, bge-m3", "point": 0.5, "range": [0.2, 0.85]},
 {"id": "norm|chinese|PI|char", "text": "Chinese PI normalised, char", "point": 0.6, "range": [0.3, 0.9]},
 {"id": "norm|chinese|PI|comb", "text": "Chinese PI normalised, combined", "point": 0.6, "range": [0.3, 0.9]},
 {"id": "within|french|PE|emb", "text": "French PE within the margin, bge-m3", "prob": 0.1},
 {"id": "within|french|PI|emb", "text": "French PI within the margin, bge-m3", "prob": 0.1},
 {"id": "within|chinese|PE|emb", "text": "Chinese PE within the margin, bge-m3", "prob": 0.1},
 {"id": "within|chinese|PI|emb", "text": "Chinese PI within the margin, bge-m3", "prob": 0.1},
 {"id": "distinguishable|lower|P|char", "text": "Char n-grams distinguish the lowercase prompt from the vector", "prob": 0.85},
 {"id": "distinguishable|lower|P|emb", "text": "bge-m3 distinguishes the lowercase prompt from the vector", "prob": 0.6},
 {"id": "char_not_emb", "text": "Char n-grams separate P from SA while bge-m3 does not", "prob": 0.35},
 {"id": "lowrate|SA", "text": "SA: share with no uppercase outside code", "point": 0.6, "range": [0.45, 0.75]},
 {"id": "lowrate|P", "text": "P: share with no uppercase outside code", "point": 0.83, "range": [0.7, 0.93]},
 {"id": "hit|french|TA|128", "text": "French TA hits the 128-token limit (subset)", "point": 0.65, "range": [0.45, 0.85]},
 {"id": "hit|french|PE|128", "text": "French PE hits the 128-token limit (subset)", "point": 0.7, "range": [0.5, 0.88]},
 {"id": "hit|french|PI|128", "text": "French PI hits the 128-token limit (subset)", "point": 0.7, "range": [0.5, 0.88]},
 {"id": "hit|french|M|128", "text": "French M hits the 128-token limit (subset)", "point": 0.65, "range": [0.4, 0.88]},
 {"id": "hit|french|TA|512", "text": "French TA hits the 512-token limit (subset)", "point": 0.15, "range": [0.03, 0.35]},
 {"id": "hit|french|PE|512", "text": "French PE hits the 512-token limit (subset)", "point": 0.12, "range": [0.02, 0.3]},
 {"id": "hit|french|PI|512", "text": "French PI hits the 512-token limit (subset)", "point": 0.12, "range": [0.02, 0.3]},
 {"id": "hit|french|M|512", "text": "French M hits the 512-token limit (subset)", "point": 0.2, "range": [0.03, 0.45]},
 {"id": "hit|chinese|TA|128", "text": "Chinese TA hits the 128-token limit (subset)", "point": 0.6, "range": [0.4, 0.85]},
 {"id": "hit|chinese|PE|128", "text": "Chinese PE hits the 128-token limit (subset)", "point": 0.65, "range": [0.45, 0.85]},
 {"id": "hit|chinese|PI|128", "text": "Chinese PI hits the 128-token limit (subset)", "point": 0.65, "range": [0.45, 0.85]},
 {"id": "hit|chinese|M|128", "text": "Chinese M hits the 128-token limit (subset)", "point": 0.6, "range": [0.35, 0.88]},
 {"id": "hit|chinese|TA|512", "text": "Chinese TA hits the 512-token limit (subset)", "point": 0.12, "range": [0.02, 0.35]},
 {"id": "hit|chinese|PE|512", "text": "Chinese PE hits the 512-token limit (subset)", "point": 0.1, "range": [0.01, 0.3]},
 {"id": "hit|chinese|PI|512", "text": "Chinese PI hits the 512-token limit (subset)", "point": 0.1, "range": [0.01, 0.3]},
 {"id": "hit|chinese|M|512", "text": "Chinese M hits the 512-token limit (subset)", "point": 0.18, "range": [0.03, 0.45]}
]}
```
