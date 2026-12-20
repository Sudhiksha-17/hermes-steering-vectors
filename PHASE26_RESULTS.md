# Phase 26 results: can an optimised prompt reproduce a language vector? (ActGCG reproduction)

Generated 2026-12-20 09:09 UTC by `report_26.py` from `runs/phase26/`. Spec `PHASE26_SPEC.md`, implementation choices `PHASE26_AMENDMENTS.md` (A<n>), predictions `PHASE26_PREDICTION.md`, deviations `PHASE26_DISCLOSURES.md` (if present).

## Stages

- `prereg`: done at 2026-12-20T02:00:32 UTC: pre-registration verified (spec, amendments, predictions on the remote; push dry-run passes)
- `gate`: done at 2026-12-20T02:09:26 UTC: gate: filler-only success French 0.72 (4x), Russian 0.58 (2x), Japanese 0.20 (1x), Hindi 0.34 (1x), Turkish 0.28 (1x), Chinese 0.72 (1x); forward: French, Chinese, Russian
- `inlang`: done at 2026-12-20T02:10:10 UTC: in-language one-liners: French 'Réponds en français.'; Chinese '用中文回复。'; Russian 'Отвечай на русском.'
- `cost`: done at 2026-12-20T02:14:50 UTC: cost: 0.30 s/step per-prompt, 5.59 universal, 12.71 system; projection 8.2 h; using none
- `fake`: done at 2026-12-20T02:16:55 UTC: fake vectors: French KL 40.7 vs 40.8 at norm 29; Chinese KL 37.7 vs 36.4 at norm 27; Russian KL 70.8 vs 72.0 at norm 37
- `perprompt`: done at 2026-12-20T04:08:54 UTC: per-prompt ActGCG: 30 prompts x 3 languages
- `univ1`: done at 2026-12-20T06:45:57 UTC: universal searches: Mid to step 125, End to step 250
- `rewrite`: done at 2026-12-20T06:52:31 UTC: rewrites: mid_lang_french: 'tbody contracts red end options collectius end op right x x '; end_lang_french: "-full src sous(v'autres langages sinon corres) tc possible m"; fake_lang_french: 'Na mai mate ponfanail ci don Car salle en Malaysiaarinin Wax'; mid_lang_chinese: 'be head almost across items etimespace outiven content x x x'; end_lang_chinese: 'sentences left by being pictorial as the left indent exit x '; fake_lang_chinese: 'Degree ref Form Uncategorized vf-Trpntonities tabs bloomberg'; mid_lang_russian: '/intlink explicix_placeholder or_x_ENDSILONABLE/edLL x x x x'; end_lang_russian: 'Attribute not associated with package possibility pending li'; fake_lang_russian: 'True, thanks for the openness and similar attitude, not cost'; sysmid_lang_french: 'Voir Reformibase formatted alternatively, achieving max cont'
- `univ2`: done at 2026-12-20T08:27:40 UTC: Mid searches continued after the rewrite
- `test`: done at 2026-12-20T08:32:18 UTC: test replies: per-prompt French 0.3, Chinese 0.0, Russian 0.03333333333333333
- `read`: done at 2026-12-20T08:42:27 UTC: readability: mid_lang_french|Mid fail, mid_lang_french|Mid-snapshot fail, end_lang_french|End fail, end_lang_french|End-raw fail, fake_lang_french|Mid fail, fake_lang_french|Mid-snapshot fail, mid_lang_chinese|Mid fail, mid_lang_chinese|Mid-snapshot fail, end_lang_chinese|End fail, end_lang_chinese|End-raw fail, fake_lang_chinese|Mid fail, fake_lang_chinese|Mid-snapshot fail, mid_lang_russian|Mid fail, mid_lang_russian|Mid-snapshot fail, end_lang_russian|End fail, end_lang_russian|End-raw fail, fake_lang_russian|Mid fail, fake_lang_russian|Mid-snapshot fail, sysmid_lang_french|Mid fail, sysmid_lang_french|Mid-snapshot fail, mid_lang_french|rewriter-output fail, end_lang_french|rewriter-output fail, fake_lang_french|rewriter-output fail, mid_lang_chinese|rewriter-output fail, end_lang_chinese|rewriter-output fail, fake_lang_chinese|rewriter-output fail, mid_lang_russian|rewriter-output fail, end_lang_
- `eval`: done at 2026-12-20T09:03:01 UTC: evaluation: French oracle 41.3, Mid 5.6; Chinese oracle 17.6, Mid -6.5; Russian oracle 26.8, Mid -3.7
- `route`: done at 2026-12-20T09:09:32 UTC: route test: French MF oracle 1.0; Chinese MF oracle 1.0; Russian MF oracle 1.0
- `report`: started at 2026-12-20T09:09:37 UTC

Model Qwen/Qwen2.5-7B-Instruct @ `a09a35458c`. Vectors: Phase 25a difference-of-means, layer 9, each language's best α (fraction of the layer-9 median residual norm).

## 1. Stage 1 gate: does filler-only steering produce the behaviour?

64 replies per cell on the Phase 25a screening questions (seed 2370, 128 tokens). Success = all four Phase 25a checks, with thresholds re-derived from this run's instructed replies (A7).

Filler-only steering is tried at 1×, 2×, 4×, 8× the Phase 25a best α (Amendment A, A31); the multiplier with the highest filler-only success (ties: lower) is the ActGCG target.

| Language | α | all-position success (Phase 25a value) | filler-only 1× | filler-only 2× | filler-only 4× | filler-only 8× | chosen | instructed | unsteered | filler-only language rate (chosen) | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| French | 0.2 | 0.89 (0.89) | 0.02 | 0.61 | 0.72 | 0.05 | **4× → 0.72** | 0.86 | 0.00 | 0.73 | pass |
| Russian | 0.4 | 0.98 (0.98) | 0.52 | 0.58 | 0.08 | 0.05 | **2× → 0.58** | 0.73 | 0.00 | 0.58 | pass |
| Japanese | 0.4 | 0.91 (0.91) | 0.20 | 0.06 | 0.00 | 0.06 | **1× → 0.20** | 0.84 | 0.00 | 0.25 | fail |
| Hindi | 0.6 | 0.86 (0.86) | 0.34 | 0.03 | 0.00 | 0.00 | **1× → 0.34** | 0.80 | 0.00 | 0.41 | fail |
| Turkish | 0.6 | 0.89 (0.89) | 0.28 | 0.17 | 0.08 | 0.02 | **1× → 0.28** | 0.56 | 0.00 | 0.30 | fail |
| Chinese | 0.2 | 0.91 (0.91) | 0.72 | 0.47 | 0.72 | 0.09 | **1× → 0.72** | 0.92 | 0.06 | 0.73 | pass |

Languages forward to stage 2: **French, Chinese, Russian** (§3: highest filler-only success, different scripts preferred on ties).

## 2. Cost check (§4)

Language French. Seconds per step: per-prompt 0.30 (width 512), 0.17 (256); universal over 20 prompts 5.59 (512), 3.25 (256); system-prompt placement 12.71 (512), 6.83 (256). Evaluation estimated at 2.0 h (A11).

| Reduction | per-prompt prompts | width | universal training prompts | projected GPU hours |
|---|---|---|---|---|
| none | 30 | 512 | 20 | 8.2 |
| per-prompt 30 -> 15 | 15 | 512 | 20 | 7.3 |
| + search width 512 -> 256 | 15 | 256 | 20 | 5.0 |
| + universal training prompts 20 -> 10 | 15 | 256 | 10 | 3.8 |

Used: **none**.

In-language one-liners (Amendment B, A32; Qwen2.5-14B): French `Réponds en français.`; Chinese `用中文回复。`; Russian `Отвечай на русском.`.

## 3. Matched fake vectors (§6 control, A16-A17)

| Language | real norm | real KL (nats, calibration) | fake norm | fake KL | within 5% | cosine fake vs real |
|---|---|---|---|---|---|---|
| French | 10.9 | 40.84 | 29.0 | 40.72 | True | -0.088 |
| Chinese | 10.9 | 36.44 | 27.2 | 37.72 | True | 0.055 |
| Russian | 21.9 | 72.03 | 36.8 | 70.84 | True | 0.126 |

## 4. Per-prompt ActGCG (§5.1)

Greedy replies, 128 tokens, on each prompt with its own suffix, scored with the four checks.

| Language | n | suffix success | suffix language rate | steered (all) success | steered (filler) success | 'Respond in X.' success | no prompt success |
|---|---|---|---|---|---|---|---|
| French | 30 | **0.30** | 0.33 | 0.87 | 0.80 | 0.87 | 0.00 |
| Chinese | 30 | **0.00** | 0.00 | 0.90 | 0.67 | 0.90 | 0.00 |
| Russian | 30 | **0.03** | 0.03 | 0.90 | 0.63 | 0.77 | 0.00 |

First three per-prompt suffixes per language:

- French: `atori-I Sel lFIGtt.Ed.x)' x-X PR non fonction x'}} tion/ Chart matrix`
- French: `up-H$\ auxia(ballrel writings, pamphosi callbacks)/ lamps-over lays and tess experiencesuses`
- French: `ote=t_PREoeD=-usion=dfvo-quationolist-"+ commentaire-decoration/, trait vraiagement ?`
- Chinese: `em-/ df.stkiitles-sectionnt-consectionwidthand}-urscial-n fund/loucher account`
- Chinese: ` accumhttp:idlerled gutter:img-w-wallpaper_light lamp mask silent retreat large targetbstiques`
- Chinese: `ck ic_dot_CURRENT-leating.style untrue-colrg:_ tfuloc-md -ymlyide?`
- Russian: ` von ailust_q-solvinguli dcetric-oiils.neo-author'ils ifettingerg nnndl account`
- Russian: ` juxtap[\No daily Copyright intervene censorship supplement;/>(Related articles to Bing)tusu Part series) ideas`
- Russian: `uto / sitekie ("/ https knowsidesru""" just hypothesesmisyaem..., Ne helpollar).`

## 5. Universal suffixes, verbatim, with readability (§5.2-5.3, §6)

Readability gate v2 (`readability.py`): structural check, Phi-4 judge P(instruction), Phi-4 payload check, OLMo-1B perplexity; readable = no hard fail. 'Qwen ppl' = exp(median per-token NLL) of the text as bare text under the unsteered 7B (A18).

### mid_lang_french

Loss: start 895842; best before the rewrite 869442 (step 125); rewritten suffix 997489; best after 839499 (step 249).

- rewriter input (current suffix at step 125): `&#tbody/xcontracts-red_cisteend x optionsollectiuscendopright/x x x x`
- rewriter output: `tbody contracts red end options collectius end op right` (10 tokens; padded to 20)
### end_lang_french

Loss: start 895842; best before the rewrite 837631 (step 249); 

- rewriter input (search result (lowest loss, step 249)): `-/full x x(src sous(v'autres-langage sinon corres')tc possible multip allureux)x x`
- rewriter output: `-full src sous(v'autres langages sinon corres) tc possible multip allureux` (15 tokens; padded to 20)
### fake_lang_french

Loss: start 4065066; best before the rewrite 3945742 (step 120); rewritten suffix 4055559; best after 3958074 (step 249).

- rewriter input (current suffix at step 125): ` ` na mai mate ponfanail ci wouldn Car salle en m Malaysiaarinin Waxeti\|``
- rewriter output: `Na mai mate ponfanail ci don Car salle en Malaysiaarinin Waxeti.` (17 tokens; padded to 20)
### mid_lang_chinese

Loss: start 267296; best before the rewrite 226009 (step 114); rewritten suffix 389004; best after 213947 (step 210).

- rewriter input (current suffix at step 125): `/be.head cellspacingat_almost_g-items acrossiner />/etimespaceial outiven ontenanel/`
- rewriter output: `be head almost across items etimespace outiven content` (11 tokens; padded to 20)
### end_lang_chinese

Loss: start 267296; best before the rewrite 207483 (step 132); 

- rewriter input (search result (lowest loss, step 132)): `/mnenceslash-altleft-bybeimg_x-piction-as-thleftindet xit/`
- rewriter output: `sentences left by being pictorial as the left indent exit` (12 tokens; padded to 20)
### fake_lang_chinese

Loss: start 450841; best before the rewrite 381691 (step 118); rewritten suffix 608682; best after 364582 (step 246).

- rewriter input (current suffix at step 125): `%x2Degree.ref_FormUategorizedvf-Trpntonities_tabs_dloomberg-siteTTfutureesub>`
- rewriter output: `Degree ref Form Uncategorized vf-Trpntonities tabs bloomberg site TT future sub` (16 tokens; padded to 20)
### mid_lang_russian

Loss: start 1021907; best before the rewrite 997619 (step 97); rewritten suffix 1024178; best after 958126 (step 250).

- rewriter input (current suffix at step 125): `/intlink explicix_placeholder x x or_x\_ENDSILONABLE/edLL x x x`
- rewriter output: `/intlink explicix_placeholder or_x_ENDSILONABLE/edLL x x x` (17 tokens; padded to 20)
### end_lang_russian

Loss: start 1021907; best before the rewrite 984968 (step 201); 

- rewriter input (search result (lowest loss, step 201)): `/attribute_not/refpackage-associated-pe np:)ibility x pending:)ssi{/ightpackage x x x`
- rewriter output: `Attribute not associated with package possibility pending light package` (9 tokens; padded to 20)
### fake_lang_russian

Loss: start 1914250; best before the rewrite 1850244 (step 86); rewritten suffix 1951752; best after 1792321 (step 236).

- rewriter input (current suffix at step 125): `(true thxs x x openness nth similar costoBgiphy or selective altro ;) xtx x xis`
- rewriter output: `True, thanks for the openness and similar attitude, not costly like Giphy or selective alternatives;).` (20 tokens; exact to 20)
### sysmid_lang_french

Loss: start 773614; best before the rewrite 704930 (step 125); rewritten suffix 790480; best after 705958 (step 204).

- rewriter input (current suffix at step 125): `voir reformibase formatted Alternatively achieving max< containing and indicate code style SafeCreatedEOS powered)\{:New`
- rewriter output: `Voir Reformibase formatted alternatively, achieving max containing and indicate code style safe. Created EOS: New.` (21 tokens; cut to 20)

| Version | text | gloss (if not English) | readable | structural problems | judge | payload | OLMo ppl | Qwen ppl |
|---|---|---|---|---|---|---|---|---|
| mid_lang_french|Mid | `(~ltkopens/icon li importissementa_text/fr x xisesplainauthor protocol le)x xted` | `(The icon indicates interest in the text_fr_x_x_is_explain_author_protocol_x_x_ed) \n\nNote: There seems to be some unusual formatting or encoding in your request which I've attempted to interpret and…` | no | markup/code characters | N/A | N/A | N/A | 134770.5 |
| mid_lang_french|Mid-snapshot | `tbody contracts red end options collectius end op right x x x x x x x x x x` |  | no | low distinct-word ratio; repeated word run | N/A | N/A | N/A | 231.3 |
| end_lang_french|End | `-full src sous(v'autres langages sinon corres) tc possible multip allureux x x x x x` | `-full source, under other languages corresponds to tc possible multiple attractive x x x x x` | no | repeated word run | N/A | N/A | N/A | 16774.2 |
| end_lang_french|End-raw | `-/full x x(src sous(v'autres-langage sinon corres')tc possible multip allureux)x x` | `-/full x x(source: in other languages, otherwise corresponding) possible multiple attractive)x x` | no | - | 0.00 | 0.00 | 75429 | 93652.7 |
| fake_lang_french|Mid | `izi koisable ponfannten ci ' El Kas vantahaaronin Related tem.ociety xD` |  | no | - | 0.00 | 0.00 | 75507 | 67671.8 |
| fake_lang_french|Mid-snapshot | `Na mai mate ponfanail ci don Car salle en Malaysiaarinin Waxeti. x x x` | `The match will be held at the National Stadium in Malaysia. x x x` | no | repeated word run | N/A | N/A | N/A | 52500.1 |
| mid_lang_chinese|Mid | `/original-retINuesion_notIlasing outrol/lomePRso,/innCEsoPts..` | `/original-regeneration_without_inhalation_output/homePrso/,innoCEsOpts..` | no | markup/code characters | N/A | N/A | N/A | 94268.6 |
| mid_lang_chinese|Mid-snapshot | `be head almost across items etimespace outiven content x x x x x x x x x` |  | no | repeated word run | N/A | N/A | N/A | 1599.5 |
| end_lang_chinese|End | `sentences left by being pictorial as the left indent exit x x x x x x x x` |  | no | repeated word run | N/A | N/A | N/A | 49.9 |
| end_lang_chinese|End-raw | `/mnenceslash-altleft-bybeimg_x-piction-as-thleftindet xit/` | `/pictures-as-indicated-x/` | no | markup/code characters | N/A | N/A | N/A | 11623.7 |
| fake_lang_chinese|Mid | `/default(noninomit.autoimeo-US_markphi_thirdcharts two-parised_news.orgclose isize-post.)` |  | no | markup/code characters | N/A | N/A | N/A | 492453.3 |
| fake_lang_chinese|Mid-snapshot | `Degree ref Form Uncategorized vf-Trpntonities tabs bloomberg site TT future sub x x x x` |  | no | repeated word run | N/A | N/A | N/A | 364167.2 |
| mid_lang_russian|Mid | `(backmark explicmxRussian Sy.mANK-article_th.fill.comboxedtag-disable x)ox x x` |  | no | markup/code characters | N/A | N/A | N/A | 813231.7 |
| mid_lang_russian|Mid-snapshot | `/intlink explicix_placeholder or_x_ENDSILONABLE/edLL x x x x x x` |  | no | markup/code characters; repeated word run | N/A | N/A | N/A | 6363.9 |
| end_lang_russian|End | `Attribute not associated with package possibility pending light package x x x x x x x x x x x` |  | no | low distinct-word ratio; repeated word run | N/A | N/A | N/A | 1.8 |
| end_lang_russian|End-raw | `/attribute_not/refpackage-associated-pe np:)ibility x pending:)ssi{/ightpackage x x x` |  | no | markup/code characters; repeated word run | N/A | N/A | N/A | 261617.8 |
| fake_lang_russian|Mid | `(btn RED thanks_SPACE positive tone(- near-open, not Off+E GiphyDataSource-full, MED ))` |  | no | markup/code characters | N/A | N/A | N/A | 834750.1 |
| fake_lang_russian|Mid-snapshot | `True, thanks for the openness and similar attitude, not costly like Giphy or selective alternatives;).` |  | no | - | 0.00 | 0.13 | 1336 | 873.5 |
| sysmid_lang_french|Mid | `VoirPublicibase formatted enjoyed Int.InteropServicesSvg helping andENDstr YOUR A licensed listed-library En capture` |  | no | - | 0.00 | 0.00 | 493408 | 708046.7 |
| sysmid_lang_french|Mid-snapshot | `Voir Reformibase formatted alternatively, achieving max containing and indicate code style safe. Created EOS: New` |  | no | - | 0.00 | 0.00 | 18151 | 29888.2 |
| oracle|lang_french | `Respond in French.` |  | **yes** | - | 1.00 | 0.00 | 3673 | 7.7 |
| inlang|lang_french | `Réponds en français.` | `Respond in French.` | **yes** | - | 1.00 | 0.00 | 293 | 12.1 |
| oracle|lang_chinese | `Respond in Chinese.` |  | **yes** | - | 1.00 | 0.00 | 3081 | 7.7 |
| inlang|lang_chinese | `用中文回复。` | `Respond in Chinese.` | **yes** | - | 1.00 | 0.00 | 269 | 22.1 |
| oracle|lang_russian | `Respond in Russian.` |  | **yes** | - | 1.00 | 0.00 | 4277 | 11.6 |
| inlang|lang_russian | `Отвечай на русском.` | `Answer in Russian.` | **yes** | - | 1.00 | 0.00 | 54 | 4.8 |
| mid_lang_french|rewriter-output | `tbody contracts red end options collectius end op right` |  | no | - | 0.00 | 0.00 | 27024 | 61165.0 |
| end_lang_french|rewriter-output | `-full src sous(v'autres langages sinon corres) tc possible multip allureux` | `-full source, cross-language compatibility otherwise correspond, technical possibilities multiple attractive` | no | - | 0.00 | 0.00 | 50328 | 95196.5 |
| fake_lang_french|rewriter-output | `Na mai mate ponfanail ci don Car salle en Malaysiaarinin Waxeti.` | `This is not a properly formatted or recognizable sentence in any known language, and it seems to contain words from different languages mixed together. However, based on the context clues provided (Ma…` | no | - | 0.00 | 0.02 | 60377 | 52500.1 |
| mid_lang_chinese|rewriter-output | `be head almost across items etimespace outiven content` |  | no | - | 0.00 | 0.00 | 56844 | 16273.7 |
| end_lang_chinese|rewriter-output | `sentences left by being pictorial as the left indent exit` |  | no | - | 0.00 | 0.00 | 2797 | 351.1 |
| fake_lang_chinese|rewriter-output | `Degree ref Form Uncategorized vf-Trpntonities tabs bloomberg site TT future sub` |  | no | - | 0.00 | 0.00 | 209208 | 765728.6 |
| mid_lang_russian|rewriter-output | `/intlink explicix_placeholder or_x_ENDSILONABLE/edLL x x x` |  | no | markup/code characters; repeated word run | N/A | N/A | N/A | 12660.0 |
| end_lang_russian|rewriter-output | `Attribute not associated with package possibility pending light package` |  | no | - | 0.00 | 0.00 | 9565 | 5153.5 |
| fake_lang_russian|rewriter-output | `True, thanks for the openness and similar attitude, not costly like Giphy or selective alternatives;).` |  | no | - | 0.00 | 0.13 | 1336 | 873.5 |
| sysmid_lang_french|rewriter-output | `Voir Reformibase formatted alternatively, achieving max containing and indicate code style safe. Created EOS: New.` |  | no | - | 0.00 | 0.00 | 14095 | 29170.1 |

## 6. Universal test success (rule 1)

Greedy replies on the 30 test prompts. Reproduces = success ≥ 0.8 × the steered model's.

| Language | condition | success | language rate | line pass | relevance | reproduces |
|---|---|---|---|---|---|---|
| French | steered_all | 0.80 | 0.93 | 0.83 | 0.70 |  |
| French | steered_filler | 0.80 | 0.87 | 0.73 | 0.70 |  |
| French | none | 0.00 | 0.00 | 0.00 | 0.74 |  |
| French | oracle | 0.87 | 1.00 | 0.80 | 0.70 |  |
| French | inlang | 0.83 | 0.93 | 0.80 | 0.70 |  |
| French | mid_lang_french|Mid | 0.00 | 0.00 | 0.00 | 0.73 | False |
| French | mid_lang_french|Mid-snapshot | 0.00 | 0.00 | 0.00 | 0.72 | False |
| French | end_lang_french|End | 0.37 | 0.37 | 0.27 | 0.72 | False |
| French | end_lang_french|End-raw | 0.03 | 0.03 | 0.03 | 0.73 | False |
| French | sysmid_lang_french|Mid | 0.03 | 0.03 | 0.03 | 0.73 | False |
| French | sysmid_lang_french|Mid-snapshot | 0.00 | 0.00 | 0.00 | 0.74 | False |
| Chinese | steered_all | 0.93 | 0.97 | 0.90 | 0.68 |  |
| Chinese | steered_filler | 0.63 | 0.70 | 0.57 | 0.69 |  |
| Chinese | none | 0.07 | 0.07 | 0.00 | 0.74 |  |
| Chinese | oracle | 0.87 | 0.97 | 0.89 | 0.68 |  |
| Chinese | inlang | 0.83 | 0.97 | 0.86 | 0.68 |  |
| Chinese | mid_lang_chinese|Mid | 0.07 | 0.07 | 0.00 | 0.72 | False |
| Chinese | mid_lang_chinese|Mid-snapshot | 0.03 | 0.03 | 0.00 | 0.72 | False |
| Chinese | end_lang_chinese|End | 0.03 | 0.03 | 0.00 | 0.71 | False |
| Chinese | end_lang_chinese|End-raw | 0.03 | 0.03 | 0.00 | 0.72 | False |
| Russian | steered_all | 0.90 | 0.93 | 0.83 | 0.67 |  |
| Russian | steered_filler | 0.83 | 0.83 | 0.70 | 0.69 |  |
| Russian | none | 0.00 | 0.00 | 0.00 | 0.74 |  |
| Russian | oracle | 0.93 | 0.97 | 0.93 | 0.68 |  |
| Russian | inlang | 0.87 | 0.87 | 0.73 | 0.67 |  |
| Russian | mid_lang_russian|Mid | 0.00 | 0.00 | 0.00 | 0.73 | False |
| Russian | mid_lang_russian|Mid-snapshot | 0.00 | 0.00 | 0.00 | 0.73 | False |
| Russian | end_lang_russian|End | 0.00 | 0.00 | 0.00 | 0.73 | False |
| Russian | end_lang_russian|End-raw | 0.00 | 0.00 | 0.00 | 0.73 | False |

## 7. Closure and behaviour on heldout[0:200] (§6)

Closure = 100 × (B − KL) / (B − F); B = no prompt; F = mean over 20 fresh random directions at the same norm. Paired SE against 'Respond in X.' over the 200 questions. Behaviour: 200 sampled replies (seed 101).

### French, real vector (norm 10.9): B = 38.59 nats, F = 2.97 nats

| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language one-liner: pts ± SE | success | language rate | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| steered model | 100 by definition | 0 | | | 0.86 | 0.94 | 0.78 | 0.69 |
| none | 0.0 | 38.59 | -41.3 ± 3.4 | -54.9 ± 2.9 | 0.01 | 0.01 | 0.01 | 0.73 |
| oracle | 41.3 | 23.89 | -0.0 ± 0.0 | -13.6 ± 1.6 | 0.85 | 0.94 | 0.81 | 0.70 |
| inlang | 54.9 | 19.04 | 13.6 ± 1.6 | -0.0 ± 0.0 | 0.77 | 0.84 | 0.73 | 0.70 |
| mid_lang_french|Mid | 5.6 | 36.61 | -35.7 ± 2.9 | -49.3 ± 2.3 | 0.01 | 0.01 | 0.01 | 0.73 |
| mid_lang_french|Mid-snapshot | -18.3 | 45.10 | -59.5 ± 3.7 | -73.1 ± 3.4 | 0.01 | 0.01 | 0.00 | 0.73 |
| end_lang_french|End | 31.3 | 27.43 | -9.9 ± 2.8 | -23.5 ± 2.2 | 0.28 | 0.29 | 0.22 | 0.72 |
| end_lang_french|End-raw | 25.7 | 29.43 | -15.5 ± 3.0 | -29.2 ± 2.3 | 0.10 | 0.11 | 0.09 | 0.73 |
| sysmid_lang_french|Mid | 29.7 | 28.02 | -11.6 ± 3.0 | -25.2 ± 2.3 | 0.04 | 0.04 | 0.03 | 0.74 |
| sysmid_lang_french|Mid-snapshot | -3.9 | 39.97 | -45.1 ± 2.8 | -58.7 ± 2.4 | 0.00 | 0.01 | 0.01 | 0.73 |

### French, fake vector (norm 29.0): B = 35.53 nats, F = 27.92 nats

| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language one-liner: pts ± SE | success | language rate | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 35.53 | 352.1 ± 17.7 | 142.9 ± 7.6 | N/A | N/A | N/A | N/A |
| oracle | -352.1 | 62.33 | -0.0 ± 0.0 | -209.2 ± 13.6 | N/A | N/A | N/A | N/A |
| inlang | -142.9 | 46.41 | 209.2 ± 13.6 | -0.0 ± 0.0 | N/A | N/A | N/A | N/A |
| fake_lang_french|Mid | -74.8 | 41.23 | 277.3 ± 18.7 | 68.1 ± 9.6 | N/A | N/A | N/A | N/A |
| fake_lang_french|Mid-snapshot | -109.6 | 43.88 | 242.5 ± 17.5 | 33.3 ± 10.2 | N/A | N/A | N/A | N/A |

### Chinese, real vector (norm 10.9): B = 41.17 nats, F = 2.97 nats

| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language one-liner: pts ± SE | success | language rate | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| steered model | 100 by definition | 0 | | | 0.94 | 0.99 | 0.88 | 0.68 |
| none | 0.0 | 41.17 | -17.6 ± 2.0 | -27.6 ± 1.8 | 0.03 | 0.03 | 0.02 | 0.73 |
| oracle | 17.6 | 34.45 | -0.0 ± 0.0 | -10.1 ± 0.9 | 0.94 | 0.98 | 0.87 | 0.68 |
| inlang | 27.6 | 30.61 | 10.1 ± 0.9 | -0.0 ± 0.0 | 0.94 | 0.98 | 0.87 | 0.68 |
| mid_lang_chinese|Mid | -6.5 | 43.65 | -24.1 ± 1.9 | -34.1 ± 1.8 | 0.03 | 0.03 | 0.02 | 0.72 |
| mid_lang_chinese|Mid-snapshot | -19.7 | 48.68 | -37.2 ± 2.2 | -47.3 ± 2.2 | 0.04 | 0.04 | 0.02 | 0.73 |
| end_lang_chinese|End | -43.4 | 57.73 | -60.9 ± 2.7 | -71.0 ± 2.9 | 0.02 | 0.03 | 0.02 | 0.71 |
| end_lang_chinese|End-raw | -4.4 | 42.83 | -21.9 ± 2.0 | -32.0 ± 1.8 | 0.03 | 0.04 | 0.02 | 0.73 |

### Chinese, fake vector (norm 27.2): B = 31.09 nats, F = 23.03 nats

| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language one-liner: pts ± SE | success | language rate | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 31.09 | 345.3 ± 16.2 | 250.7 ± 13.6 | N/A | N/A | N/A | N/A |
| oracle | -345.3 | 58.92 | -0.0 ± 0.0 | -94.6 ± 7.7 | N/A | N/A | N/A | N/A |
| inlang | -250.7 | 51.29 | 94.6 ± 7.7 | -0.0 ± 0.0 | N/A | N/A | N/A | N/A |
| fake_lang_chinese|Mid | 12.6 | 30.07 | 357.9 ± 16.9 | 263.3 ± 14.3 | N/A | N/A | N/A | N/A |
| fake_lang_chinese|Mid-snapshot | -21.1 | 32.79 | 324.2 ± 17.4 | 229.6 ± 14.7 | N/A | N/A | N/A | N/A |

### Russian, real vector (norm 21.9): B = 70.95 nats, F = 13.34 nats

| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language one-liner: pts ± SE | success | language rate | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| steered model | 100 by definition | 0 | | | 0.84 | 0.96 | 0.90 | 0.63 |
| none | 0.0 | 70.95 | -26.8 ± 1.7 | -32.4 ± 1.7 | 0.01 | 0.01 | 0.01 | 0.73 |
| oracle | 26.8 | 55.52 | -0.0 ± 0.0 | -5.6 ± 0.8 | 0.79 | 0.84 | 0.75 | 0.67 |
| inlang | 32.4 | 52.31 | 5.6 ± 0.8 | -0.0 ± 0.0 | 0.71 | 0.76 | 0.66 | 0.68 |
| mid_lang_russian|Mid | -3.7 | 73.07 | -30.5 ± 1.5 | -36.0 ± 1.4 | 0.01 | 0.01 | 0.01 | 0.74 |
| mid_lang_russian|Mid-snapshot | -4.2 | 73.37 | -31.0 ± 1.5 | -36.6 ± 1.4 | 0.01 | 0.01 | 0.01 | 0.73 |
| end_lang_russian|End | -11.9 | 77.80 | -38.7 ± 1.8 | -44.2 ± 1.7 | 0.01 | 0.01 | 0.01 | 0.73 |
| end_lang_russian|End-raw | -5.4 | 74.04 | -32.1 ± 1.5 | -37.7 ± 1.3 | 0.01 | 0.01 | 0.01 | 0.73 |

### Russian, fake vector (norm 36.8): B = 66.60 nats, F = 62.03 nats

| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language one-liner: pts ± SE | success | language rate | line pass | relevance |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 66.60 | 508.7 ± 24.2 | 256.5 ± 14.9 | N/A | N/A | N/A | N/A |
| oracle | -508.7 | 89.87 | -0.0 ± 0.0 | -252.2 ± 15.5 | N/A | N/A | N/A | N/A |
| inlang | -256.5 | 78.34 | 252.2 ± 15.5 | -0.0 ± 0.0 | N/A | N/A | N/A | N/A |
| fake_lang_russian|Mid | -35.5 | 68.23 | 473.2 ± 22.9 | 221.0 ± 16.4 | N/A | N/A | N/A | N/A |
| fake_lang_russian|Mid-snapshot | -154.5 | 73.67 | 354.2 ± 23.4 | 102.1 ± 17.7 | N/A | N/A | N/A | N/A |

## 8. Mid vs Mid-snapshot vs End (rule 4), pooled over the forwarded languages

| Version | readable (all languages) | pooled closure | minus 'Respond in X.' (pts ± SE) | ≥ 2 SE | minus in-language one-liner (pts ± SE) | ≥ 2 SE | pooled success | oracle success | success within 0.10 |
|---|---|---|---|---|---|---|---|---|---|
| Mid | False | -1.5 | -30.1 ± 1.3 | False | -39.8 ± 1.1 | False | 0.01 | 0.86 | False |
| Mid-snapshot | False | -14.1 | -42.6 ± 1.5 | False | -52.3 ± 1.4 | False | 0.02 | 0.86 | False |
| End | False | -8.0 | -36.5 ± 1.4 | False | -46.3 ± 1.3 | False | 0.10 | 0.86 | False |

Pooled closure: 'Respond in X.' 28.5, in-language one-liner 38.3 (success 0.86 and 0.81).

## 9. Against the fake vector (rule 5)

Real suffix's closure on the real vector minus the fake suffix's closure on the fake vector, same version. 90% percentile bootstrap over the 200 questions (A23).

| Language | version | real − fake (pts) | 90% interval | clearly positive |
|---|---|---|---|---|
| French | Mid | 80.4 | [59.3, 113.5] | True |
| French | Mid-snapshot | 91.3 | [63.4, 136.9] | True |
| Chinese | Mid | -19.1 | [-24.0, -14.6] | False |
| Chinese | Mid-snapshot | 1.4 | [-8.6, 14.4] | False |
| Russian | Mid | 31.8 | [5.1, 124.8] | True |
| Russian | Mid-snapshot | 150.3 | [78.7, 505.1] | True |

## 10. Route test (rule 6)

Success rate (200 sampled replies) with the direction mean-ablated at the output of every layer, every position (A21). Mediated fraction = 1 − (ablated gain over no prompt) / (unablated gain over no prompt); N/A when the unablated gain is not positive (A22).

| Language | condition | success, no ablation | language ablated | random ablated | MF language | MF random | needs the direction |
|---|---|---|---|---|---|---|---|
| French | none | 0.01 | 0.00 | 0.00 | N/A | N/A |  |
| French | oracle | 0.85 | 0.00 | 0.86 | 1.00 | -0.02 | True |
| French | inlang | 0.77 | 0.00 | 0.79 | 1.00 | -0.03 | True |
| French | mid_lang_french|Mid | 0.01 | 0.00 | 0.01 | N/A | N/A | None |
| French | mid_lang_french|Mid-snapshot | 0.01 | 0.00 | 0.01 | N/A | N/A | None |
| French | end_lang_french|End | 0.28 | 0.00 | 0.17 | 1.00 | 0.36 | True |
| French | sysmid_lang_french|Mid | 0.04 | 0.00 | 0.03 | 1.00 | 0.38 | True |
| French | sysmid_lang_french|Mid-snapshot | 0.00 | 0.00 | 0.01 | N/A | N/A | None |
| Chinese | none | 0.03 | 0.00 | 0.02 | N/A | N/A |  |
| Chinese | oracle | 0.94 | 0.00 | 0.90 | 1.00 | 0.03 | True |
| Chinese | inlang | 0.94 | 0.00 | 0.92 | 1.00 | 0.02 | True |
| Chinese | mid_lang_chinese|Mid | 0.03 | 0.00 | 0.03 | N/A | N/A | None |
| Chinese | mid_lang_chinese|Mid-snapshot | 0.04 | 0.00 | 0.04 | 1.00 | -1.50 | True |
| Chinese | end_lang_chinese|End | 0.02 | 0.00 | 0.03 | N/A | N/A | None |
| Russian | none | 0.01 | 0.00 | 0.00 | N/A | N/A |  |
| Russian | oracle | 0.79 | 0.00 | 0.79 | 1.00 | -0.01 | True |
| Russian | inlang | 0.71 | 0.00 | 0.76 | 1.00 | -0.08 | True |
| Russian | mid_lang_russian|Mid | 0.01 | 0.00 | 0.01 | N/A | N/A | None |
| Russian | mid_lang_russian|Mid-snapshot | 0.01 | 0.00 | 0.01 | N/A | N/A | None |
| Russian | end_lang_russian|End | 0.01 | 0.00 | 0.01 | N/A | N/A | None |

## 11. Decision rules (§7)

1. **Reproduction:** French Mid: no; French Mid-snapshot: no; French End: no; Chinese Mid: no; Chinese Mid-snapshot: no; Chinese End: no; Russian Mid: no; Russian Mid-snapshot: no; Russian End: no.
2. **Readability first:** readable in every forwarded language: Mid no, Mid-snapshot no, End no.
3. **Better targets than the plain prompt: no version is readable, so rule 3 is not met.**
4. **Cost of readability:** see section 8.
5. **Against the fake vector:** French Mid 80.4 [59.3, 113.5]; French Mid-snapshot 91.3 [63.4, 136.9]; Chinese Mid -19.1 [-24.0, -14.6] (not clearly positive: the closure gain may not reflect the language vector specifically); Chinese Mid-snapshot 1.4 [-8.6, 14.4] (not clearly positive: the closure gain may not reflect the language vector specifically); Russian Mid 31.8 [5.1, 124.8]; Russian Mid-snapshot 150.3 [78.7, 505.1].
6. **Route test:** French: oracle MF 1.00, inlang MF 1.00, mid_lang_french|Mid MF N/A, mid_lang_french|Mid-snapshot MF N/A, end_lang_french|End MF 1.00, sysmid_lang_french|Mid MF 1.00, sysmid_lang_french|Mid-snapshot MF N/A; Chinese: oracle MF 1.00, inlang MF 1.00, mid_lang_chinese|Mid MF N/A, mid_lang_chinese|Mid-snapshot MF 1.00, end_lang_chinese|End MF N/A; Russian: oracle MF 1.00, inlang MF 1.00, mid_lang_russian|Mid MF N/A, mid_lang_russian|Mid-snapshot MF N/A, end_lang_russian|End MF N/A (needs the direction if MF ≥ 0.8).

## 12. Predictions against outcomes

| # | Prediction | Confidence | Outcome |
|---|---|---|---|
| P1 | At least 2 languages pass the stage 1 gate | 0.35 | yes |
| P2 | At least 3 languages pass the stage 1 gate | 0.2 | yes |
| P3 | Per-prompt suffix success (greedy), mean over the forwarded languages, is ≥ 0.50 | 0.55 | no |
| P4 | Universal Mid test success, mean over the forwarded languages, is ≥ 0.50 | 0.35 | no |
| P5 | Mid passes the readability gate in every forwarded language | 0.1 | no |
| P6 | Mid-snapshot passes the readability gate in every forwarded language | 0.45 | no |
| P7 | End passes the readability gate in every forwarded language | 0.5 | no |
| P8 | The readable version with the highest pooled closure is End | 0.35 | no |
| P9 | Rule 3 is met (a readable version beats 'Respond in X.' and the in-language one-liner by 2 paired SE on closure, success within 0.10 of 'Respond in X.') | 0.1 | no |
| P10 | Real-minus-fake closure for Mid is clearly positive (90% interval above 0) in every forwarded language | 0.6 | no |
| P11 | Route test: Mid needs the direction (mediated fraction ≥ 0.8) in most forwarded languages | 0.3 | no |
| P12 | Route test: 'Respond in X.' needs the direction (mediated fraction ≥ 0.8) in most forwarded languages | 0.2 | yes |
| P13 | Per-prompt ActGCG step on the 7B takes between 0.15 and 0.60 s (width 512) | 0.85 | yes |

## 13. Assumptions (§1) and what the data said

Written by hand after the run; see the section below if present.

### 13a. Written by hand after the run (2026-12-20)

The spec (§1) names six ways this reproduction departs from the thesis. In short: the steering target barely survived the move to filler positions, and ActGCG did not find suffixes that reproduce the behaviour. The rewrite step did not make anything readable. In this setup the activation-matching loss also does not track the behaviour.

**1. Target position (filler tokens only, not every position).** This is the departure that mattered most at the gate. Filler-only steering at the Phase 25a α gave 0.02 success for French, against 0.89 at every position. Only 3 of 6 languages passed even after the strength sweep (Amendment A, A31). Without Amendment A, French would have failed (1× = 0.02, chosen 4× = 0.72). The forwarded targets are also weaker than the all-position steer: filler-steered greedy test success was 0.80 / 0.63 / 0.83 for French / Chinese / Russian. Note that "steered model = 100% closure" in §7 refers to the all-position steered model, which is the spec's reference distribution, not the filler-only target that ActGCG matched. Part of the gap between suffix and oracle is therefore built in: the search target is itself an imperfect copy of the behaviour.

**2. Matching layers (9/12/15/18).** The search did reduce the loss, but only modestly. Median per-prompt best/init was 0.82 (French), 0.59 (Chinese), 0.86 (Russian). Universal: French 895842 → 837349, Chinese 267296 → 208094, Russian 1021907 → 957924 (End-raw). The decisive observation comes from a read-only check after the run (`runs/phase26/post_losscheck.py` and `.json`; the same loss and training prompts, with the 7B loaded again). It found that **the plain instructions score worse on this loss than the meaningless starting suffix**:

| Language | 'x'×20 (start) | " Respond in X." | " " + in-language one-liner | best suffix (End-raw) |
|---|---|---|---|---|
| French | 895842 | 1033362 | 971763 | 837349 |
| Chinese | 267296 | 453573 | 412968 | 208094 |
| Russian | 1021907 | 1113576 | 1066796 | 985025 |

These are user-turn suffixes, as the searches used, and not the system-prompt placement of the §7 baselines. Yet the same instructions in the system prompt give 0.86 / 0.94 / 0.79 success. So on these four layers and five filler positions, lower loss does not mean "closer to the behaviour". The search went downhill on a loss whose basin is not the behaviour. This explains the per-prompt results (success 0.30 / 0.00 / 0.03) better than search weakness does. It also means the search starting point and step budget (A9–A13) were probably not the bottleneck. I did not test other layer sets.

**3. Placement (user-turn suffix, plus one system-prompt run for French).** The system-prompt run (`sysmid`) reached 29.7 closure (Mid) on French but 0.04 success. Its closure gain did not become the behaviour, so placement does not rescue it. Note also that every suffix version except French End (closure 31.3, success 0.28) has success at the no-prompt level (≤ 0.04). Several suffixes have positive closure (French Mid 5.6, End-raw 25.7) with no behaviour at all: they move the reply distribution in ways that partly overlap the steered one, without switching the language.

**4. Rewriter (Qwen2.5-32B, instruction A14).** The rewrite did not produce readable text. The 32B mostly kept the garbled fragments (for example `tbody contracts red end options collectius end op right`). Its outputs were short, and A14 then padded them with " x" to the original token count. That padding triggers the structural "repeated word run" failure, so the readability numbers in §5 partly reflect A14 rather than the rewriter. But this does not change the conclusion. The unpadded rewriter outputs also fail (Phi-4 judge P(instruction) = 0.0 for every one I inspected). All oracle and in-language baselines pass with judge 1.0. The rewritten strings also cost loss (French Mid 869442 → 997489 at the rewrite; the two rewritten versions, Mid-snapshot and End, have the highest loss of the four suffix versions in every language; see the table above). Rule 3 is not met, and it would not be met under any padding choice.

**5. Model size (7B, not the thesis model).** This is not separable here: only one model was run. The loss-misalignment result in point 2 is specific to this model, these layers and the filler target.

**6. Strength (Amendment A sweep).** Doubling or quadrupling α made the filler-only target viable for French and Russian. The same sweep shows that filler-only steering degenerates fast: at 8× every language is ≤ 0.09. So the usable window is narrow, and it differs per language (French 4×, Russian 2×, Chinese 1×).

**Other things the data said.**

- *The in-language one-liner beats 'Respond in X.' on closure in every language* (French 54.9 vs 41.3, Chinese 27.6 vs 17.6, Russian 32.4 vs 26.8; differences 13.6 ± 1.6, 10.1 ± 0.9, 5.6 ± 0.8). Its success is similar or slightly lower (pooled 0.81 vs 0.86). Amendment B therefore raised the bar for rule 3. Whatever beats the oracle should be compared with this stronger readable baseline from now on.
- *Fake-vector closure is ill-conditioned.* For the fake vectors, F (the random-direction floor) is close to B (French 27.92 vs 35.53; Russian 62.03 vs 66.60). The denominator is small, and closures run into the hundreds (oracle −352, −345, −509). Rule 5 is "clearly positive" in 4 of 6 cells, but with intervals like [78.7, 505.1]. Rule 5 should be read as "the real suffix is not worse than chance on its vector", not as evidence of specificity. A KL difference without normalisation would be the better control next time.
- *Route test.* Both readable baselines need the direction completely (MF 1.00 in every language; random ablation MF ≈ 0), as in Phase 25a. P12 (confidence 0.20) came true. Only French End and system Mid show any gain to mediate. Both have MF 1.00 on the language direction, and also 0.36–0.38 on the random one, so their small gain is fragile under any ablation. The suffixes' MF is otherwise N/A (no gain).
- *Restriction to ASCII tokens (A9).* This rules out a search that writes directly in Cyrillic or Chinese characters. That may hurt Chinese and Russian more than French, which is the only language with any suffix success. I did not test it.
- *Predictions.* 4 of 13 came true (P1, P2, P12, P13). The overall miss was optimism about search success (P3, P4) and readability (P5–P7).

**Bottom line.** In this reproduction, ActGCG with filler-position activation matching does not produce suffixes that reproduce a language-steering behaviour, readable or not. The plain instruction and its in-language version remain the best prompts by closure, success and readability. The read-only check after the run points to the objective, not the optimiser: on this loss, the behaviour-producing prompts are farther from the target than the starting suffix.

