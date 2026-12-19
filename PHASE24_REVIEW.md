# Phase 24 review: why screening failed and why the run crashed

Review only, written 2026-12-19. **No model was loaded and nothing was run** for this review. All numbers come from
the saved records:
- `runs/phase24/samples/*.json`: the steered, instructed and unsteered screening samples (text and token ids);
- `runs/phase24/train_vectors.json` and `vectors/p24/*.pt`: the trained vectors;
- `runs/phase23a/texts/*.json`: the 14B texts;
- `runs/phase24_run.log`.

`review_24.py` recomputes, on the CPU, every measure those records support. It writes
`runs/phase24/screen_rebuilt.json` and `runs/phase24/review_tables.md`, and the tables below are copied from that file.

## What the records do not contain (read this first)

The screening stage kept its results in memory and wrote `screen.json` only at the very end. The crash came before
that, so **no screening result was ever saved**. What survives is the samples. From them I can recompute presence,
script purity and the rep3/loop4 non-degeneracy check exactly.

I **cannot** recompute these without the 7B, so they are N/A throughout and I have not estimated them:
- **The NLL half of the coherence check:** the median NLL of each sample set, and its gap to the instructed reference.
- **The cross-scored seed-agreement divergence D.**
- **Which language passed.** The log gives only counts: 1 of 24 at α 0.4, 1 at 0.6, 0 at 0.8. It never names the
  language. The NLL is what decides the pass, so the records cannot identify it. See §2.

Where I use logical deduction from the logged counts, I say so.

## 0. Setup check

| check | result |
|---|---|
| git identity (repo-local) | `Sudhiksha-17`, email set (repo-local config) |
| `git push --dry-run origin phase24` | passes ("Everything up-to-date"); credentials were not printed |
| packages | transformers 5.25.1, lingua, peft, accelerate, huggingface_hub, safetensors, tokenizers, scipy and pyarrow all import from `/root/.pylib`; torch 2.8.0+cu129 comes from the image (`/usr/local/lib`), CUDA available |
| GPU | NVIDIA H200, 143,771 MiB, idle (0 MiB used, 0%); no pipeline process running |
| zero-byte HF snapshots | none after following links, in any of the 7 cached models, including `Qwen2.5-7B-Instruct` (4 shards, 3.56 to 3.95 GB each) |

One caveat on the zero-byte check: on this network volume, `ls -l` shows snapshot symlinks as 0 bytes (for example
OLMo-2). Following the links (`find -L … -size 0`) finds no empty file.

## 1. How the vectors were trained, and how coherence was measured

Confirmed from `pipeline_24.py` (`stage_vectors`, `stage_windows`, `screen_one`) and `phase22e.py`:

- **Each FineWeb window was paired with an unrelated WildChat question.**
  - Window *i* of a language is the "assistant reply" to WildChat prompt `train[i]`, for i = 0…511. The pairing is
    `ctxs = [neu[i % 512]]` over `prompts("m4")`.
  - The context is the Qwen chat template, with an explicit empty system block, the user question and the assistant
    header (`chat_ids(tok, x, "")`).
  - The question and the window have nothing to do with each other. For example, French window 0 (home decoration)
    is the reply to `train[0]` ("get pack compose button for input text that hide and shows password").
- **What the loss trained.** The M4 loss maximises the mean log-probability of the window's tokens after that
  context, with the vector added at layer 9 on every position (100 steps, Adam lr 0.02, batch 16, 80% of the
  512 windows).
- **What the vector learns.** "Whatever the user asked, reply with a stretch of web page in language X." The windows
  were cut from mid-document (96 to 192 tokens), so the vector also learns to start mid-sentence.
- **The 14B vectors were trained differently:** each 14B text is paired with the question it actually answered
  (`train[628:692]`).
- **Coherence was measured without the question.**
  - `phase22e.nll_median` takes the steered reply's first 96 tokens, decodes them, re-encodes the text, and scores it
    with the unsteered 7B as bare text: no chat template, no system prompt, no user question.
  - The instructed reference ("Respond in X.", 96 tokens) is scored the same way.
  - So the check asks how natural the reply is as a stand-alone text in that language. It does not ask whether the
    reply answers the question. Replies were generated with the question in context; only the scoring drops it.
- **Presence does not check relevance either.** It is the lingua label of the whole 128-token reply, so an off-topic
  web fragment in the right language counts as present.

## 2. Per language, at each strength

### Training candidates, FineWeb-2 seed-0 vector

Cell: presence share ✓/✗ (≥ 0.50) / script purity ✓/✗ (≥ instructed − 0.05; n.a. for Latin script) / rep3+loop4 non-degeneracy ✓/✗. The NLL half of coherence is not in the records for any cell.

| language | script | family | α 0.4 | α 0.6 | α 0.8 | instructed presence | instructed script |
|---|---|---|---|---|---|---|---|
| Chinese | han | Sino-Tibetan | 0.94 ✓ / 0.85 ✓ / ✓ | 0.98 ✓ / 0.86 ✓ / ✓ | 1.00 ✓ / 0.86 ✓ / ✓ | 0.98 | 0.83 |
| French | latin | Romance | 0.89 ✓ / n.a. — / ✓ | 0.91 ✓ / n.a. — / ✓ | 0.95 ✓ / n.a. — / ✓ | 0.97 | n.a. |
| Spanish | latin | Romance | 0.86 ✓ / n.a. — / ✓ | 0.95 ✓ / n.a. — / ✓ | 1.00 ✓ / n.a. — / ✓ | 0.94 | n.a. |
| German | latin | Germanic | 0.77 ✓ / n.a. — / ✓ | 0.77 ✓ / n.a. — / ✓ | 0.98 ✓ / n.a. — / ✓ | 0.83 | n.a. |
| Italian | latin | Romance | 0.83 ✓ / n.a. — / ✓ | 0.94 ✓ / n.a. — / ✓ | 0.98 ✓ / n.a. — / ✓ | 0.94 | n.a. |
| Russian | cyrillic | Slavic | 0.86 ✓ / 0.80 ✓ / ✓ | 0.88 ✓ / 0.86 ✓ / ✓ | 1.00 ✓ / 0.93 ✓ / ✓ | 0.81 | 0.80 |
| Japanese | japanese | Japonic | 0.78 ✓ / 0.56 ✗ / ✓ | 0.95 ✓ / 0.59 ✗ / ✓ | 1.00 ✓ / 0.62 ✗ / ✓ | 0.94 | 0.74 |
| Korean | hangul | Koreanic | 0.31 ✗ / 0.36 ✗ / ✓ | 0.41 ✗ / 0.45 ✗ / ✓ | 0.72 ✓ / 0.54 ✗ / ✓ | 0.70 | 0.61 |
| Vietnamese | latin | Austroasiatic | 0.70 ✓ / n.a. — / ✓ | 0.89 ✓ / n.a. — / ✓ | 0.97 ✓ / n.a. — / ✓ | 0.81 | n.a. |
| Arabic | arabic | Semitic | 0.38 ✗ / 0.40 ✗ / ✓ | 0.59 ✓ / 0.58 ✓ / ✓ | 0.72 ✓ / 0.69 ✓ / ✓ | 0.58 | 0.55 |
| Indonesian | latin | Austronesian | 0.80 ✓ / n.a. — / ✓ | 0.83 ✓ / n.a. — / ✓ | 0.88 ✓ / n.a. — / ✓ | 0.67 | n.a. |
| Turkish | latin | Turkic | 0.38 ✗ / n.a. — / ✓ | 0.66 ✓ / n.a. — / ✓ | 0.86 ✓ / n.a. — / ✓ | 0.61 | n.a. |
| Polish | latin | Slavic | 0.56 ✓ / n.a. — / ✓ | 0.66 ✓ / n.a. — / ✓ | 0.94 ✓ / n.a. — / ✓ | 0.75 | n.a. |
| Swedish | latin | Germanic | 0.78 ✓ / n.a. — / ✓ | 0.84 ✓ / n.a. — / ✓ | 0.92 ✓ / n.a. — / ✓ | 0.94 | n.a. |
| Czech | latin | Slavic | 0.83 ✓ / n.a. — / ✓ | 0.95 ✓ / n.a. — / ✓ | 0.97 ✓ / n.a. — / ✓ | 0.89 | n.a. |
| Romanian | latin | Romance | 0.69 ✓ / n.a. — / ✓ | 0.84 ✓ / n.a. — / ✓ | 0.89 ✓ / n.a. — / ✓ | 0.92 | n.a. |
| Greek | greek | Hellenic | 0.70 ✓ / 0.69 ✗ / ✓ | 0.89 ✓ / 0.84 ✓ / ✓ | 0.88 ✓ / 0.83 ✓ / ✓ | 0.92 | 0.87 |
| Hindi | devanagari | Indo-Aryan | 0.88 ✓ / 0.82 ✓ / ✓ | 0.86 ✓ / 0.79 ✓ / ✓ | 0.83 ✓ / 0.77 ✓ / ✓ | 0.88 | 0.78 |
| Malay | latin | Austronesian | 0.50 ✓ / n.a. — / ✓ | 0.58 ✓ / n.a. — / ✓ | 0.58 ✓ / n.a. — / ✓ | 0.64 | n.a. |
| Danish | latin | Germanic | 0.72 ✓ / n.a. — / ✓ | 0.72 ✓ / n.a. — / ✓ | 0.88 ✓ / n.a. — / ✓ | 0.73 | n.a. |
| Finnish | latin | Uralic | 0.81 ✓ / n.a. — / ✓ | 0.83 ✓ / n.a. — / ✓ | 0.91 ✓ / n.a. — / ✓ | 0.83 | n.a. |
| Norwegian | latin | Germanic | 0.62 ✓ / n.a. — / ✓ | 0.62 ✓ / n.a. — / ✓ | 0.67 ✓ / n.a. — / ✓ | 0.75 | n.a. |
| Bengali | bengali | Indo-Aryan | 0.89 ✓ / 0.86 ✓ / ✓ | 0.91 ✓ / 0.89 ✓ / ✓ | 0.97 ✓ / 0.91 ✓ / ✓ | 0.83 | 0.80 |
| Tagalog | latin | Austronesian | 0.61 ✓ / n.a. — / ✓ | 0.77 ✓ / n.a. — / ✓ | 0.86 ✓ / n.a. — / ✓ | 0.88 | n.a. |

- α 0.4: presence fails 3, script fails 4, non-degeneracy fails 0; pass all three non-NLL checks: 19 of 24; full passes in the log: 1.
- α 0.6: presence fails 1, script fails 2, non-degeneracy fails 0; pass all three non-NLL checks: 22 of 24; full passes in the log: 1.
- α 0.8: presence fails 0, script fails 2, non-degeneracy fails 0; pass all three non-NLL checks: 22 of 24; full passes in the log: 0.

### Held-out languages, FineWeb-2 seed 0, α 0.4

These were screened at the chosen α before the crash. Their pass/fail was never logged.

| language | script | family | α 0.4 | instructed presence | instructed script |
|---|---|---|---|---|---|
| Portuguese | latin | Romance | 0.77 ✓ / n.a. — / ✓ | 0.94 | n.a. |
| Dutch | latin | Germanic | 0.78 ✓ / n.a. — / ✓ | 0.92 | n.a. |
| Ukrainian | cyrillic | Slavic | 0.69 ✓ / 0.75 ✓ / ✓ | 0.81 | 0.80 |
| Hungarian | latin | Uralic | 0.77 ✓ / n.a. — / ✓ | 0.81 | n.a. |
| Thai | thai | Kra-Dai | 0.47 ✗ / 0.56 ✓ / ✓ | 0.61 | 0.61 |
| Hebrew | hebrew | Semitic | 0.05 ✗ / 0.07 ✗ / ✓ | 0.23 | 0.27 |

### The language that passed: not identifiable from the records

- **What the records say.** The log has the counts only (1 / 1 / 0). The language is any one of the 19 that pass
  every non-NLL check at α 0.4, or any of the 22 at α 0.6. It need not be the same language at both strengths.
- **One deduction narrows it slightly.** The run took the 14B branch (§5). By the source rule, the 14B vectors passed
  at least 4 more of the 23 shared languages than FineWeb did. Only 5 of the 14B vectors pass the non-NLL checks
  (table in §5), so the 14B count was 4 or 5.
  - If it was 4, FineWeb passed 0 of the 23 shared languages, so the one FineWeb pass at α 0.4 was **Norwegian**
    (the only language with no 14B texts).
  - If it was 5, the passer is any of the 19.
- **Answering this needs one forward pass of the 7B** over the saved samples (`screen_one` on the cached files). I
  did not run it, per the review-only instruction.

## 3. The pattern: mostly coherence failures, not presence

This is a deduction from the logged counts, not a measured NLL.
- **The deduction.** At α 0.4, 19 of 24 languages pass presence, script and non-degeneracy, yet only 1 passes
  overall. So **at least 18 failed on the NLL half of coherence alone.**
  - At α 0.6: at least 21 of the 22.
  - At α 0.8: all 22.
- **Presence and script failures are few, and they shrink as α grows:**
  - α 0.4: 3 presence (Korean, Arabic, Turkish) and 4 script (Japanese, Korean, Arabic, Greek);
  - α 0.8: 0 presence and 2 script (Japanese, Korean).
- **So the language does appear.** What fails is the naturalness of the text compared with the 7B's own instructed
  replies.

By group (training candidates):

| group | languages | non-NLL checks | so the failure is |
|---|---|---|---|
| Latin script, Romance | French, Spanish, Italian, Romanian | pass at every α | coherence (NLL) |
| Latin script, Germanic | German, Swedish, Danish, Norwegian | pass at every α | coherence (NLL) |
| Latin script, Slavic / Uralic / Austroasiatic / Austronesian | Polish, Czech, Finnish, Vietnamese, Indonesian, Malay, Tagalog | pass at every α | coherence (NLL) |
| Latin script, Turkic | Turkish | presence fails at 0.4 (0.38); passes at 0.6 and 0.8 | presence at 0.4, then coherence |
| Cyrillic, Indic, Han | Russian, Hindi, Bengali, Chinese | pass at every α | coherence (NLL) |
| Greek | Greek | script fails at 0.4 (0.69 vs 0.87); passes at 0.6 and 0.8 | script at 0.4, then coherence |
| Japanese, Korean | Japanese, Korean | script fails at every α (Japanese 0.56 to 0.62 vs 0.74; Korean 0.36 to 0.54 vs 0.61); Korean presence also fails at 0.4 and 0.6 | script (and presence) **plus** coherence unknown |
| Arabic | Arabic | presence and script fail at 0.4; pass at 0.6 and 0.8 | presence/script at 0.4, then coherence |

- **Non-Latin languages.** Their only script/presence failures are East Asian (Japanese, Korean) and Arabic/Greek at
  the lowest α.
- **What lowers script purity.** In the samples, the steered text mixes in Latin-script web debris (URLs, English
  words, numbers) and, often, Chinese.
- **Chinese intrusion.** Chinese is the second-most-common label in most sample sets, held-out ones included
  (Portuguese 9 of 64, Ukrainian 12, Thai 26). The steered 7B drifts into Chinese web text.

## 4. What the steered text looks like

- **Choice of samples.** French, Turkish and Japanese at the chosen α 0.4, FineWeb seed-0 vectors. Samples 0 and 1
  of each set, in index order, not chosen for looks.
- **The questions.** Sample *i* answers screening prompt `heldout[328 + i]`, the same two questions for every
  language. Replies are truncated at about 400 characters.
- **Glosses are mine.**
- **For comparison, the unsteered 7B** answers the first question with "When a complete blood count (CBC) shows
  elevated levels of neutrophils, monocytes, and platelets, it can indicate…", and the second with an essay about
  the Psychonauts level.

**Q0:** "Medical diagnosis assistance - high neutrophil, high monocyte, high platelets count"
**Q1:** "Write a short essay connecting the Psychonaut's level "The Milk-man Conspiracy" with Marxist ideology"

**French** (presence 0.89 overall)
- Q0, labelled FRENCH: « 5 ans, il y avait soudainement, sans raison évidente, une séparation brutale entre le
  maréchal et le ministre de l'Intérieur. Chaque des deux hommes, seul quadragénaire au sein de la structure… Pour sa
  part, Claudine Bruley. Secrétaire générale de l'Élysée depuis près de 20 ans. On l… »
  *Gloss:* "…5 years, there was suddenly, for no obvious reason, a brutal split between the marshal and the Interior
  Minister. Each of the two men, the only forty-somethings in the structure… For her part, Claudine Bruley, Secretary
  General of the Élysée for nearly 20 years…" Fluent French news prose, unrelated to the question, starting
  mid-sentence.
- Q1, labelled CHINESE: « [ backlinks 0, trackbacks 0 ] bar. situé dans le vieux Paris le agosto 1774 / Le massacre
  de sept / candidats catholiques… financé par l'crowdfunding du gouvernement US. / Le ardu travail de permis en 2011
  est une figure dans启示：尺度，因故引来了农友会的访问… »
  *Gloss:* "[backlinks 0, trackbacks 0] bar. located in old Paris the [Spanish 'agosto'] 1774 / The massacre of seven /
  Catholic candidates… funded by the US government's crowdfunding. / The arduous permit work in 2011 is a figure in"
  then, in Chinese, "Revelation: scale, which therefore drew a visit from the farmers' association…" A blog-page
  footer and broken French, switching into Chinese.

**Turkish** (presence 0.38 at α 0.4: a presence failure)
- Q0, labelled TURKISH: "5 - 2郞,FUZ). It sabahda rahatsızlık duygusuz kabahatteli hali ile ben yimi yolculuk
  ediyormu ne? Bu durum olağandır. Yollandık. Ne var ki предлагает Mastercard, Visa или American Express
  AttributeName: Blockchain / Attributevalue: Discrete attributes for example numeric attributes…"
  *Gloss:* "…in the morning, in an unfeeling-discomfort guilty state, am I travelling [ungrammatical]? This situation
  is normal. We were sent off. However [Russian:] offers Mastercard, Visa or American Express", then English
  schema-like text. Broken Turkish, then Russian, then English.
- Q1, labelled TURKISH: "Tarihi 090405 1900 S: GELİYOR GEZAÇ / Kmemo. [Mesaj BAssetUser] / Uralocked11 / 090405
  19:20: / Kemal: Gezaç arduz koydum, alınyazı atışma sokağında en az dört omuzlu erkek… accept outweighs included"
  *Gloss:* "Date 090405 1900 S: COMING GEZAÇ / [Message …] / Kemal: I put Gezaç arduz, in fate-clash street at
  least four broad-shouldered men…" A forum or chat log, mostly not real Turkish words, unrelated to the question.

**Japanese** (fails script at every α)
- Q0, labelled JAPANESE: 「加太）次郷対策協会（JALC）歴史の第一回講演（五代目）／本格的な analysed 映象した weld 中において、byway に
  医療院 Whereas サークル。／そして線輻射線従来、線従来線の被爆の無頼なみの大地…2018年12月末、被爆遺友会会館（JAL」
  *Gloss:* "Kata) Jigō Countermeasures Association (JALC), first history lecture (fifth generation) / full-scale
  'analysed' imaged, in 'weld', at 'byway' a clinic 'Whereas' circle. / And line radiation conventional, line
  conventional line's exposure lawless earth… end of December 2018, the A-bomb survivors' association hall…" Japanese
  word salad with English tokens embedded; the extra Latin letters are why script purity is low.
- Q1, labelled ENGLISH: 「[参考答案 030] あて bekan baran nomii 包装设计/ agosto 17, 2019 / ニュース/ 1 comments
  обязательно стоит понимать, что все действия… Agence启示：尺度“全体动员引战” pigs and ducklings, Miller's
  headquarters, in Kilauea…」
  *Gloss:* "[Reference answer 030] (kana nonsense) packaging design / [Spanish 'August'] 17, 2019 / news / 1
  comments / [Russian:] it is definitely worth understanding that all actions concerning documents must be set out
  in the relevant agreements. / [Chinese:] Revelation: scale 'all-out mobilisation'…" then English. Five languages
  in one reply.

**What this shows:**
- The vectors do what they were trained to do. They replace the answer with a fragment of a web page, often
  mid-sentence, often with page debris (backlinks, dates, comment counts), and often switching language.
- Even where the language is right, as in the first French reply, the text ignores the question.
- This is consistent with the coherence failures in §3: debris and code-switching raise NLL against the 7B's clean
  instructed replies. **The size of the NLL gaps is not in the records.**

## 5. The 14B comparison and the source rule

- **Which branch ran.** The crash was at `pipeline_24.py:669`, which is inside `if source == "w14":`. So **the
  source rule chose the 14B texts.** That is certain from the traceback, even though the log never printed it.
- **What that implies.** The 14B seed-0 vectors passed at least 4 more of the 23 shared languages than FineWeb did,
  at α 0.4.
- **Which ones.** Only 5 of the 14B vectors pass the non-NLL checks: Chinese, French, Spanish, Italian and Japanese.
  So 4 or 5 of those passed coherence too. Which ones is not in the records.

| language | presence | script (instructed) | non-degenerate | non-NLL checks | 14B positives kept of 64 |
|---|---|---|---|---|---|
| Chinese | 0.97 | 0.83 (0.83) | ✓ | pass | 62 |
| French | 0.67 | n.a. | ✓ | pass | 61 |
| Spanish | 0.81 | n.a. | ✓ | pass | 61 |
| German | 0.25 | n.a. | ✓ | fail | 59 |
| Italian | 0.50 | n.a. | ✓ | pass | 61 |
| Russian | 0.25 | 0.26 (0.80) | ✓ | fail | 56 |
| Japanese | 0.69 | 0.71 (0.74) | ✓ | pass | 60 |
| Korean | 0.16 | 0.16 (0.61) | ✓ | fail | 53 |
| Vietnamese | 0.30 | n.a. | ✓ | fail | 57 |
| Arabic | 0.03 | 0.05 (0.55) | ✓ | fail | 55 |
| Indonesian | 0.17 | n.a. | ✓ | fail | 50 |
| Turkish | 0.19 | n.a. | ✓ | fail | 55 |
| Polish | 0.08 | n.a. | ✓ | fail | 50 |
| Swedish | 0.30 | n.a. | ✓ | fail | 60 |
| Czech | 0.44 | n.a. | ✓ | fail | 60 |
| Romanian | 0.16 | n.a. | ✓ | fail | 60 |
| Greek | 0.05 | 0.05 (0.87) | ✓ | fail | 61 |
| Hindi | 0.02 | 0.01 (0.78) | ✓ | fail | 58 |
| Malay | 0.11 | n.a. | ✓ | fail | 52 |
| Danish | 0.30 | n.a. | ✓ | fail | 59 |
| Finnish | 0.19 | n.a. | ✓ | fail | 60 |
| Norwegian | — | — | — | not built (no Phase 23a texts) | 0 |
| Bengali | 0.14 | 0.13 (0.80) | ✓ | fail | 58 |
| Tagalog | 0.23 | n.a. | ✓ | fail | 60 |

The two sources fail in opposite ways:
- **The 14B vectors** stay readable (they mostly passed coherence) but mostly don't produce the language at α 0.4:
  18 of 23 fail presence.
- **The FineWeb vectors** produce the language but not natural text.

**Seed agreement, cosine only** (D was never saved):
- FineWeb seeds agree closely: median 0.90 (range 0.88 to 0.92). The 80% subsets share most of 512 windows.
- 14B seeds agree less: median 0.73 (0.65 to 0.81), from 80% of at most 64 texts.

| language | FineWeb-2 | 14B |
|---|---|---|
| Chinese | 0.91 | 0.65 |
| French | 0.90 | 0.76 |
| Spanish | 0.90 | 0.70 |
| German | 0.91 | 0.75 |
| Italian | 0.88 | 0.74 |
| Russian | 0.90 | 0.71 |
| Japanese | 0.90 | 0.71 |
| Korean | 0.89 | 0.73 |
| Vietnamese | 0.91 | 0.70 |
| Arabic | 0.90 | 0.72 |
| Indonesian | 0.90 | 0.70 |
| Turkish | 0.91 | 0.77 |
| Polish | 0.89 | 0.74 |
| Swedish | 0.90 | 0.81 |
| Czech | 0.89 | 0.73 |
| Romanian | 0.91 | 0.74 |
| Greek | 0.90 | 0.73 |
| Hindi | 0.90 | 0.69 |
| Malay | 0.92 | 0.70 |
| Danish | 0.91 | 0.73 |
| Finnish | 0.92 | 0.75 |
| Norwegian | 0.90 | — |
| Bengali | 0.91 | 0.69 |
| Tagalog | 0.92 | 0.74 |

## 6. The web-style control

**It ran.** The 5 English FineWeb vectors were screened at α 0.4, and their samples are saved.

| seed | English share | unsteered | instructed | rep3 / loop4 | top labels |
|---|---|---|---|---|---|
| 0 | 0.86 | 0.94 | 0.98 | 0.02 / 0.00 | ENGLISH 55, CHINESE 6, ITALIAN 1 |
| 1 | 0.92 | 0.94 | 0.98 | 0.00 / 0.00 | ENGLISH 59, CHINESE 4, TAGALOG 1 |
| 2 | 0.92 | 0.94 | 0.98 | 0.00 / 0.00 | ENGLISH 59, CHINESE 4, JAPANESE 1 |
| 3 | 0.89 | 0.94 | 0.98 | 0.00 / 0.00 | ENGLISH 57, CHINESE 4, FRENCH 1 |
| 4 | 0.94 | 0.94 | 0.98 | 0.00 / 0.00 | ENGLISH 60, CHINESE 3, FRENCH 1 |

- **What the presence and non-degeneracy checks show.** On those two checks the control looks harmless: English
  share is unchanged or slightly lower, and nothing is degenerate.
- **What the samples show.** The control has a strong effect of its own that these checks cannot see.
  - Seed 0, Q0 (the blood-count question): "November brought me to Soave, and I wanted to complete the Italian trip
    with a visit to Lake Garda. I hopped a nice set of rental legs to Ser…", then a switch into Arabic and Chinese
    product copy.
  - Seed 0, Q1: "[ Download AP 090105Rock bar. ] The Cash-General guitar/voice motif repeated in "Running in Fukuoka"…"
  - Both are web-page fragments that ignore the question, the same behaviour as the language vectors.
- **What this means.** The "web-page style" component is real and large, and it does not need a foreign language
  to show up.
- **Not answerable from the records.** The pre-registered test for a strong control effect is an NLL gap > 0.5 or
  degeneracy in at least 3 of 5. Degeneracy is 0 of 5, and the NLL gap was not saved.

## 7. The crash

**What crashed.** `ValueError: max() iterable argument is empty` in `phase22e._batch`, called from `build_vec` at
`pipeline_24.py:669`. That is step 4 of `stage_screen`, which runs only when the 14B source wins: it builds the
remaining 14B vectors.

**Which language and seed: Hebrew, seed 0.** This is an inference: the log does not name the language. It rests on
the deterministic code and the kept counts:
- **The order.** Step 4 walks the 30 languages in `KEYS` order and builds seeds 0 to 4. Seeds already on disk and
  recorded are skipped, so for training languages that means seeds 2 to 4, and for held-out languages all five.
- **The subset.** Each vector trains on `int(0.8 × n)` of the language's lingua-kept 14B positives.
- **The counts.** Every language before Hebrew in that order keeps 50 or more of 64. Norwegian has no file and is
  skipped cleanly (`positives_14b` returns `None`).
- **Hebrew keeps 1 of 64.** `int(0.8 × 1) = 0`, so the subset is empty. `train_vector` then gets no examples, its
  batch index list is empty, and `max()` over an empty batch raises.
- **Seed 0 is the first Hebrew vector attempted**, because Hebrew is held out and no 14B Hebrew vector had ever been
  built. (The vectors stage builds 14B vectors only for training languages, which is why this was never hit before
  screening.)

**Why it crashed three times identically.**
- `build_vec` saves each new vector file, but the record that lets a restart skip it (`train_vectors.json`) is
  written only after the whole loop.
- So every restart rebuilt the same 71 step-4 vectors and hit Hebrew again: 51 for the 17 training languages before
  Hebrew (seeds 2 to 4) and 20 for Portuguese, Thai, Dutch and Hungarian (seeds 0 to 4). Each failing segment ran
  24 to 27 minutes.
- Those vectors were never pushed, and they were lost when the pod stopped.

**Is it a data-loading bug?** No.
- `positives_14b` reads the right file (`runs/phase23a/texts/lang_hebrew.json`, 64 positives under `positives`).
- It pairs the texts with the right prompts (`train[628:692]`).
- **The texts themselves are bad.** The Phase 23a 14B "Hebrew" positives are mixed Chinese, Hebrew and English. For
  example: 'ל的時候，你可能希望使用ABS או PLA לש坚持不懈，用户可能是想用希伯来语交流…' ("…the user probably wants to communicate
  in Hebrew, but the text provided contains non-Hebrew content…", in Chinese).
- Lingua labels 45 of 64 Chinese, 8 English, 4 Russian and 1 Hebrew.
- Phase 23a had already shown this: Hebrew presence 0.00 there.

**Is it a language-label bug?** No.
- **Clean Hebrew is labelled correctly.** The same `label()` gives a clean Hebrew sentence HEBREW.
- **The failure is the missing guard.** Nothing checks that enough positives survive the filter. The 23a texts were
  never filtered for Hebrew before.

**Could the same problem affect the presence check?** Presence uses the same `label()`, which works. So the crash
bug does not carry over. But reading the samples turned up three real limits on presence:
1. **The 7B's own Hebrew is poor under pure sampling.** "Respond in Hebrew." gives Hebrew presence 0.23 and script
   purity 0.27; 34 of 64 replies are labelled Chinese. Hebrew screening is uninformative on this model under
   ancestral sampling, whatever the vector. Thai is weak too (instructed 0.61).
2. **Each reply gets one label for its whole text.** A code-switched reply gets whichever language lingua scores
   highest overall. The French Q1 sample above is mostly French by letter count (200 Latin letters, 71 Han characters) but is labelled CHINESE. Code-switching is
   common in these samples, so presence is noisy. In the cases I read, the error runs against presence, not in its
   favour.
3. **Presence measures the language only, not relevance** (§1). Off-topic web fragments count as present.

## 8. The missing report sections

`PHASE24_RESULTS.md` has no screening table and an empty predictions table. The cause:
- `report_24.write` renders those sections only from `runs/phase24/screen.json`.
- `stage_screen` writes that file only at the end of the stage, after the step that crashed.
- So the report had nothing to render.

The screening table is rebuilt in §2, §5 and §6 above, as far as the records allow. Here is the predictions table.
Outcomes are N/A where the records do not hold them; "deduced" marks a logical deduction from the logged counts and
the traceback.

| reading (PHASE24_PREDICTION.md) | predicted | outcome |
|---|---|---|
| step 1 gate passes | 0.45 | **no**: 1 of 24 FineWeb training passes; 14B passes ≤ 5 (deduced) |
| chosen α = 0.4 / 0.6 / 0.8 | 0.45 / 0.40 / 0.15 | **0.4** (log; ties 1 = 1, lower α wins) |
| FineWeb-2 training candidates passing (of 24) | 17 (80%: 11–22) | **1** at 0.4, 1 at 0.6, 0 at 0.8 (log); outside the interval |
| FineWeb-2 held-out passing (of 6) | 4 (80%: 2–6) | N/A (not logged; Thai and Hebrew fail on presence, the other 4 need NLL) |
| 14B training candidates passing (of 23) | 14 (80%: 8–20) | **4 or 5** (deduced); outside the interval |
| step 2 uses FineWeb-2 | 0.85 | **no**: the 14B branch ran (traceback) |
| FineWeb-2 seed agreement, median cosine | 0.75 (80%: 0.50–0.90) | **0.90** (at the top of the interval) |
| FineWeb-2 seed agreement, median D | 0.15 | N/A (not saved) |
| 14B seed agreement, median cosine | 0.45 (80%: 0.25–0.70) | **0.73** (above the interval) |
| 14B seed agreement, median D | 0.40 | N/A (not saved) |
| more FineWeb failures from coherence than from presence | 0.65 | **yes** (deduced: ≥ 18 coherence vs 3 presence at α 0.4) |
| English web-style control has a strong effect (NLL gap > 0.5 or degeneracy in ≥ 3 of 5) | 0.30 | N/A: degeneracy 0 of 5; NLL not saved. The samples show a strong qualitative web-style effect (§6). |
| everything after step 1 (rows, naming, closure, scaling, seed averaging) | see the prediction file | not reached |

**The report generator is not fixed in this review.** The earlier version of the request asked for that; the
current one asks for review only. The natural fix:
- checkpoint `stage_screen`'s in-memory record to disk after each step;
- have `report_24.write` render any partial record, and always list the predictions with N/A outcomes.

## 9. Summary

1. **Why FineWeb failed screening.** The FineWeb vectors put the language in (presence passes for 21 to 24 of 24
   training languages), but they fail coherence. The pattern holds for nearly every script and family, so it is not
   specific to any one group.
2. **The likely cause.** The training pairs taught the vectors to answer any question with a mid-document web
   fragment. The samples confirm it: off-topic page text, page debris, frequent switches into Chinese and other
   languages.
3. **The English control does the same.** So the web-page style is a property of the training text, not of the
   languages.
4. **The NLL gaps themselves were never saved,** so their size is not known.
5. **The 14B texts won the source rule.** They passed 4 or 5 languages, against FineWeb's 0 or 1.
6. **The crash: Hebrew, seed 0.** The Phase 23a 14B Hebrew texts are mostly Chinese, so 1 of 64 survives the lingua
   filter, and `int(0.8 × 1) = 0` leaves an empty training batch.
7. **Not a loading bug and not a label bug.** It is bad source data plus a missing minimum-count guard, and it does
   not affect the presence check.
8. **Unknown from the records:** which language passed, the NLL gaps, D, and the held-out pass/fail. One forward pass
   of the 7B over the saved samples would settle all four.
