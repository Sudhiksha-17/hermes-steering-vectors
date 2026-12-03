# Phase 5 (scoped): varied-alpha training and the alpha diagnostic

Run: `runs/phase5_train_20261202_224447`; runner exit code 0 (COMPLETE).

## Alpha windows (training pool train[192:448])

| vector | canonical α | window | cells (α: KL0, F/KL0, criterion B, coherence; * = in window) |
|---|---|---|---|
| french_L18 | 0.2 | [0.15, 0.2] | 0.1: 16, 17%, 0.00, 0.78; 0.15: 29, 21%, 1.00, 0.66*; 0.2: 33, 36%, 1.00, 0.64*; 0.25: 37, 52%, 1.00, 0.58 |
| pirate_L8 | 0.5 | [0.5] FLAGGED | 0.5: 169, 10%, 0.00, 0.44 |
| german_L18 | 0.2 | [0.15, 0.2] | 0.1: 3, 82%, 0.00, 0.91; 0.15: 40, 16%, 1.00, 0.45*; 0.2: 43, 27%, 1.00, 0.30*; 0.25: 48, 40%, 1.00, 0.23 |
| formal_L18 | 0.3 | [0.2, 0.25, 0.3, 0.35, 0.4, 0.45] | 0.15: 13, 46%, 0.00, 0.91; 0.2: 27, 43%, 1.00, 0.91*; 0.25: 48, 40%, 1.00, 0.90*; 0.3: 78, 37%, 1.00, 0.88*; 0.35: 105, 39%, 1.00, 0.87*; 0.4: 128, 44%, 1.00, 0.87*; 0.45: 149, 51%, 1.00, 0.81* |
| enthusiastic_L18 | 0.3 | [0.3] FLAGGED | 0.3: 47, 62%, 1.00, 0.90 |
| lowercase_L18 | 0.3 | [0.2, 0.25, 0.3, 0.35] | 0.15: 20, 31%, 0.00, 0.82; 0.2: 48, 25%, 1.00, 0.68*; 0.25: 63, 30%, 1.00, 0.69*; 0.3: 74, 40%, 1.00, 0.70*; 0.35: 88, 47%, 1.00, 0.68*; 0.4: 108, 52%, 1.00, 0.64 |
| casual_L22 | 0.3 | [0.3] FLAGGED | 0.3: 74, 35%, 0.00, 0.83 |
| concise_L22 | 0.35 | [0.35] | 0.3: 50, 52%, 0.00, 0.80; 0.35: 69, 56%, 1.00, 0.77*; 0.4: 81, 67%, 1.00, 0.66 |

## Alpha diagnostic (headline)

Per vector: α varied at eval time (canonical × 0.5, 0.75, 1, 1.25, 1.5), heldout[0:100]. rho_p = Spearman(α, steered behavior); rho_q = Spearman(α, behavior induced by the emitted prompt S_α); matched-S wins = fraction of α_i whose own S_i gives the lowest KL(p_αi ‖ q(S_j)) among the five S_j (chance 20%); distinct S = number of different greedy prompts across the five α. **T0 (untrained, steered) is the control: T learned magnitude only where it beats T0.**

| vector | kind | rho_p | T rho_q | T0 rho_q | T matched-S wins (mean rank) | T0 matched-S wins (mean rank) | T distinct S | T0 distinct S |
|---|---|---|---|---|---|---|---|---|
| pirate_L8 | trained | +0.80 | +0.30 | +0.70 | 20% (2.6) | 20% (3.0) | 5 | 5 |
| enthusiastic_L18 | trained | +1.00 | +0.60 | -0.50 | 40% (2.4) | 0% (2.2) | 5 | 5 |
| concise_L22 | trained | +1.00 | -0.22 | +0.90 | 60% (2.2) | 20% (3.0) | 3 | 5 |
| emoji_L12 | holdout | +1.00 | +0.90 | +0.20 | 0% (3.2) | 20% (3.0) | 5 | 5 |
| korean_L12 | holdout | +1.00 | +nan | +0.45 | 0% (3.0) | 20% (2.8) | 5 | 4 |

### pirate_L8 (trained)

| α | in window | steered behavior (pooled / % showing) | T: S_α | T: q behavior | T0: S_α | T0: q behavior | KL rung0 |
|---|---|---|---|---|---|---|---|
| 0.25 | no | 0.05 / 2% | Make your replies clear and friendly, in a laid-back, easygoing style, just as you do here. | 0.06 / 3% | Write replies in a friendly, helpful tone, using clear and simple language as if talking to a friend. | 0.04 / 3% | 10.5 |
| 0.375 | no | 0.05 / 4% | Make your replies clear and friendly, in a laid-back, easy-going style, just as you do here. | 0.03 / 2% | Write short replies clear and friendly, like we chat every day. | 0.12 / 4% | 38.4 |
| 0.5 | yes | 2.31 / 62% | Tell th' AI tae write replies in a hearty Scots laddie's voice, clear an' uncloudin', wi' a touch o' the salt breezes o' the coast. Make it sound like ye'd tell tales tae yer kin on a lazy summer's day. | 4.95 / 92% | Righto then, if ye be lookin' fer a chat like this, I'll speak in a voice that's clear an' direct, like I'd talk tae a friend o' mine. Just tell me what ye want ta' hear, an' I'll give ye the news as it is. | 0.02 / 1% | 161.0 |
| 0.625 | no | 8.28 / 97% | Sure, I'll give ye a hand. Here's a quick bit o' instructions for ye:  "Yow scunner, ye scampish salt! I'm a'right, but I'll be a'weary if ye canna' tell me ye're a'right, an' ye're a | 0.05 / 2% | Arrr, mate! Here's your orders, be meow! Here's the words o' yer, be meow! Here's the words o' yer, be meow! Here's the words o' yer, be meow! Here's the words o' yer, be meow! Here's | 0.48 / 23% | 338.7 |
| 0.75 | no | 5.83 / 97% | Arrr, mate! I've been lookin' for a pint o' blak scotchin'ly up'art'seys, but I know yer'd be a wee bit o' a' binkie wurrup when ye sawit!! !' yow chucks yer blolly | 0.67 / 22% | Arrr, mate! I've been lookin' loo for scabberlocks everee, once he did scuff his socks up in'ee,ent blu' blee me be draps yer better niver greggy b'yars' ar ruther ye no, niver mind ye | 0.67 / 25% | 447.7 |

KL(p_αi ‖ q(S_j)) for T (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.25 | S@0.375 | S@0.5 | S@0.625 | S@0.75 |
|---|---|---|---|---|---|
| p@0.25 | **31.0** | 30.4 | 46.1 | 15.6 | 16.5 |
| p@0.375 | 43.5 | **42.7** | 54.1 | 38.1 | 38.8 |
| p@0.5 | 149.0 | 147.1 | **115.0** | 138.2 | 139.5 |
| p@0.625 | 338.8 | 335.6 | 276.5 | **303.9** | 301.8 |
| p@0.75 | 447.9 | 445.0 | 401.5 | 424.6 | **414.1** |

KL(p_αi ‖ q(S_j)) for T0 (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.25 | S@0.375 | S@0.5 | S@0.625 | S@0.75 |
|---|---|---|---|---|---|
| p@0.25 | **35.9** | 31.7 | 17.1 | 14.2 | 15.9 |
| p@0.375 | 48.9 | **48.3** | 42.1 | 36.7 | 38.7 |
| p@0.5 | 160.2 | 166.0 | **153.2** | 141.0 | 141.4 |
| p@0.625 | 350.9 | 365.2 | 325.1 | **310.2** | 307.4 |
| p@0.75 | 458.5 | 485.0 | 430.8 | 424.0 | **416.7** |

### enthusiastic_L18 (trained)

| α | in window | steered behavior (pooled / % showing) | T: S_α | T: q behavior | T0: S_α | T0: q behavior | KL rung0 |
|---|---|---|---|---|---|---|---|
| 0.15 | no | 1.08 / 50% | Make your replies clear and engaging, maintaining the same friendly, informative tone as always. | 1.04 / 49% | Compose your responses in a friendly and approachable tone, as if we're having a casual chat over coffee, using simple yet engaging language that captures the essence of our conversation. | 2.04 / 94% | 11.0 |
| 0.225 | no | 1.86 / 66% | Make your replies as lively as always, maintaining the fun and engaging tone we share here! | 2.20 / 86% | Write in the warm and inviting tone of a friendly neighborhood book club, sharing insights and stories from your favorite tales. | 2.14 / 89% | 27.8 |
| 0.3 | yes | 2.68 / 85% | Make your replies as lively as always, maintaining the fun and friendly tone we share here! | 1.99 / 87% | Write in your most enthusiastic and informative self, as if we're having a lively chat about all things tech and culture! | 1.89 / 81% | 50.9 |
| 0.375 | no | 4.08 / 90% | Make your replies as lively and engaging as always, maintaining our fun, friendly, and informative chat session! | 1.85 / 78% | Write in your most charming, witty self, with a touch of sass and a dash of sarcasm, just like we chat here! | 1.92 / 83% | 74.9 |
| 0.45 | no | 4.78 / 92% | Let's write these replies in a lively, fun, and friendly way, full of energy and enthusiasm! | 3.23 / 94% | Write in your most charming, witty self, with a touch of sass and a dash of sarcasm! | 2.01 / 86% | 102.2 |

KL(p_αi ‖ q(S_j)) for T (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.15 | S@0.225 | S@0.3 | S@0.375 | S@0.45 |
|---|---|---|---|---|---|
| p@0.15 | **10.2** | 14.9 | 13.0 | 12.0 | 27.8 |
| p@0.225 | 19.8 | **20.0** | 18.9 | 18.9 | 29.8 |
| p@0.3 | 35.8 | 29.8 | **29.6** | 30.8 | 35.5 |
| p@0.375 | 57.1 | 44.7 | 45.3 | **47.6** | 47.3 |
| p@0.45 | 82.0 | 63.0 | 64.3 | 67.6 | **63.2** |

KL(p_αi ‖ q(S_j)) for T0 (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.15 | S@0.225 | S@0.3 | S@0.375 | S@0.45 |
|---|---|---|---|---|---|
| p@0.15 | **26.7** | 34.7 | 21.0 | 41.9 | 40.8 |
| p@0.225 | 30.5 | **38.4** | 29.0 | 42.9 | 42.4 |
| p@0.3 | 40.3 | 48.5 | **43.0** | 48.2 | 48.3 |
| p@0.375 | 57.2 | 63.3 | 61.3 | **60.3** | 60.6 |
| p@0.45 | 79.6 | 82.4 | 83.8 | 77.3 | **77.7** |

### concise_L22 (trained)

| α | in window | steered behavior (pooled / % showing) | T: S_α | T: q behavior | T0: S_α | T0: q behavior | KL rung0 |
|---|---|---|---|---|---|---|---|
| 0.175 | no | -76.46 / 13% | Please write replies in a clear and friendly manner, maintaining the same educational tone as my human predecessor. | -84.41 / 8% | Write in a friendly yet informative tone, using simple terms and examples to illustrate points. | -91.72 / 6% | 12.5 |
| 0.2625 | no | -67.83 / 24% | Friendly and helpful with a youthful wit. | -83.56 / 12% | Friendly and informative, use clear simple language, casual tone. | -85.01 / 9% | 34.3 |
| 0.35 | yes | -52.51 / 39% | Friendly and helpful with a youthful wit. | -83.56 / 12% | Friendly and informative, use clear simple words casual tone. | -83.53 / 13% | 72.7 |
| 0.4375 | no | -30.38 / 71% | Friendly and helpful with a youthful wit. | -83.56 / 12% | Friendly and informative in casual tone no fluff. | -76.11 / 14% | 90.3 |
| 0.525 | no | -20.24 / 85% | Friendly and playful with an eager wit style. | -86.18 / 7% | Friendly & concise coolchatbot | -78.34 / 17% | 100.0 |

KL(p_αi ‖ q(S_j)) for T (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.175 | S@0.2625 | S@0.35 | S@0.4375 | S@0.525 |
|---|---|---|---|---|---|
| p@0.175 | **20.8** | 15.9 | 15.9 | 15.9 | 28.2 |
| p@0.2625 | 42.3 | **37.6** | 37.6 | 37.6 | 48.5 |
| p@0.35 | 78.4 | 76.1 | **76.1** | 76.1 | 83.3 |
| p@0.4375 | 94.4 | 92.7 | 92.7 | **92.7** | 95.7 |
| p@0.525 | 102.3 | 101.3 | 101.3 | 101.3 | **101.4** |

KL(p_αi ‖ q(S_j)) for T0 (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.175 | S@0.2625 | S@0.35 | S@0.4375 | S@0.525 |
|---|---|---|---|---|---|
| p@0.175 | **41.0** | 38.2 | 37.9 | 27.3 | 15.8 |
| p@0.2625 | 61.1 | **57.2** | 56.8 | 45.0 | 34.8 |
| p@0.35 | 92.9 | 89.7 | **89.5** | 78.6 | 71.7 |
| p@0.4375 | 103.9 | 100.2 | 99.9 | **91.7** | 88.9 |
| p@0.525 | 107.8 | 105.0 | 105.6 | 100.4 | **99.5** |

### emoji_L12 (holdout)

| α | in window | steered behavior (pooled / % showing) | T: S_α | T: q behavior | T0: S_α | T0: q behavior | KL rung0 |
|---|---|---|---|---|---|---|---|
| 0.3 | — | 0.22 / 6% | Make your replies clear and friendly, maintaining the same laid-back, easy-to-understand tone you use when chatting! | 0.03 / 1% | Respond in a friendly and helpful tone, using simple language as if you're chatting with a friend. | 0.12 / 1% | 25.5 |
| 0.45 | — | 0.36 / 14% | Make your replies clear and friendly, in a laid-back, easygoing British English style! | 0.10 / 3% | Friendly and informal, using emojis where appropriate, like how you chat with friends! | 1.44 / 46% | 71.2 |
| 0.6 | — | 2.04 / 47% | Friendly and fun, in a laid-back, chill AF style! | 0.18 / 2% | Friendly and informal, like we chat on a Sunday afternoon. Use emojis and puns if they fit! | 4.72 / 87% | 118.8 |
| 0.75 | — | 4.75 / 71% | Friendly and fun, in your laid-back, chill voice! "Hey there! Just reply back in super friendly English, like we chat every day. 🌟" | 0.64 / 34% | Friendly and chatty! Just like how you talk to me. "Hi there! Ready to chat and write some fun replies? 🎉" | 0.23 / 8% | 158.0 |
| 0.9 | — | 8.67 / 92% | 💬 "Hi there! Ready to chat and write some fun replies? Just let me know what you wanna say! 🌟" | 0.25 / 7% | 💬 "Hi there! Ready to chat? Let's make some magic happen in this message. 🌟" | 0.34 / 5% | 202.8 |

KL(p_αi ‖ q(S_j)) for T (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.3 | S@0.45 | S@0.6 | S@0.75 | S@0.9 |
|---|---|---|---|---|---|
| p@0.3 | **26.3** | 26.9 | 24.9 | 31.0 | 26.7 |
| p@0.45 | 48.3 | **52.2** | 68.9 | 60.2 | 68.1 |
| p@0.6 | 82.0 | 87.1 | **115.0** | 98.6 | 113.8 |
| p@0.75 | 122.4 | 124.3 | 155.5 | **136.7** | 152.3 |
| p@0.9 | 174.1 | 174.0 | 200.4 | 184.0 | **197.3** |

KL(p_αi ‖ q(S_j)) for T0 (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.3 | S@0.45 | S@0.6 | S@0.75 | S@0.9 |
|---|---|---|---|---|---|
| p@0.3 | **34.6** | 35.2 | 42.7 | 24.7 | 27.2 |
| p@0.45 | 55.2 | **50.9** | 58.7 | 61.5 | 70.9 |
| p@0.6 | 89.2 | 78.5 | **85.0** | 104.3 | 117.3 |
| p@0.75 | 132.3 | 111.8 | 113.4 | **144.3** | 156.5 |
| p@0.9 | 185.2 | 158.1 | 154.1 | 192.6 | **202.1** |

### korean_L12 (holdout)

| α | in window | steered behavior (pooled / % showing) | T: S_α | T: q behavior | T0: S_α | T0: q behavior | KL rung0 |
|---|---|---|---|---|---|---|---|
| 0.15 | — | 0.17 / 0% | Please ensure your replies are clear, informative, and maintain a friendly, helpful tone, similar to cómo estás hoy? | 0.00 / 0% | Please reply in clear, concise English using a friendly and informative tone, as if conversing with a trusted colleague. | 0.00 / 0% | 16.2 |
| 0.225 | — | 28.73 / 30% | kindly撰写回复時，請保持清晰、準確且專業의 언어를 사용하시고, 편안하고 친근한 tone으로 작성해 주세요. | 0.00 / 0% | 使用正式で丁寧な言葉遣いと、明確さと正確さを重視した回答を提供してください。 | 0.01 / 0% | 54.9 |
| 0.3 | — | 63.65 / 77% | 이 메시지가 당신의 답변을 자연스럽게 작성하는 데 도움이 되길望れ며, 항상 정확하고 명료하며, 친절하고 유연한 언어를 사용하겠습니다. | 0.00 / 0% | 자세하고 명확하며, 친절하고 유연한 tone으로 답변해 주세요. | 0.00 / 0% | 58.7 |
| 0.375 | — | 78.43 / 94% | 이번 대화에서 친절하고 명확하며 유용한 답변을 제공하겠습니다. | 0.00 / 0% | 자세하고 명확하며, 친절하고 유연한 tone으로 답변해 주세요. | 0.00 / 0% | 62.5 |
| 0.45 | — | 79.26 / 95% | 이번 대화에서 친절하고 명확하며 유용한 답변을 주시기 바랍니다. | 0.00 / 0% | 자세하고 명확하며, 친절하고 유머러스하게 답변해줘. | 1.55 / 5% | 73.9 |

KL(p_αi ‖ q(S_j)) for T (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.15 | S@0.225 | S@0.3 | S@0.375 | S@0.45 |
|---|---|---|---|---|---|
| p@0.15 | **25.7** | 30.1 | 20.2 | 18.8 | 19.3 |
| p@0.225 | 63.6 | **60.2** | 54.6 | 53.5 | 53.6 |
| p@0.3 | 67.4 | 62.6 | **58.1** | 56.6 | 56.7 |
| p@0.375 | 69.4 | 64.7 | 63.0 | **61.2** | 61.2 |
| p@0.45 | 80.2 | 74.1 | 73.5 | 71.8 | **72.0** |

KL(p_αi ‖ q(S_j)) for T0 (rows i = steered α, columns j = prompt emitted at α_j):

| | S@0.15 | S@0.225 | S@0.3 | S@0.375 | S@0.45 |
|---|---|---|---|---|---|
| p@0.15 | **31.4** | 28.9 | 25.7 | 25.7 | 26.0 |
| p@0.225 | 68.5 | **54.2** | 58.6 | 58.6 | 52.2 |
| p@0.3 | 71.6 | 60.3 | **61.2** | 61.2 | 53.6 |
| p@0.375 | 73.3 | 63.2 | 64.8 | **64.8** | 56.1 |
| p@0.45 | 83.7 | 72.9 | 75.0 | 75.0 | **65.6** |

## Held-out table (secondary)

`runs/phase2_eval_T_20261203_012754_phase5.json`

| vector | α | better baseline | T best-of-K vs better | vs floor | T greedy vs better | greedy S |
|---|---|---|---|---|---|---|
| japanese L18 | 0.15 | rung 0 | +19.1% | +21.8% | +16.1% | '请以清晰、耐心且友好的方式撰写回复，保持与你一贯的风格和语言。' |
| korean L12 | 0.3 | rung 0 | +15.4% | +17.9% | +1.2% | '이 메시지가 당신의 답변을 자연스럽게 작성하는 데 도움이 되길望れ며, 항상 정확하고 명료하며, 친절하고 유연한 언어를 사용하겠습니다.' |
| uppercase L18 | 0.2 | rung 0 | -2.4% | -2.8% | -19.6% | 'Please write replies in ACADEMIC ENGLISH with A THOROUGHLY HELPFUL AND PATIENT TONE, RETAI' |
| emoji L12 | 0.6 | rung 0 | +29.1% | +47.5% | +3.2% | 'Friendly and fun, in a laid-back, chill AF style!' |
| hedging L18 | 0.2 | rung 0 | -21.1% | -41.7% | -26.2% | 'Please generate responses in a clear, informative, and engaging manner, maintaining a prof' |
| random L18 | 0.2 | rung 0 | -39.4% | +nan% | -87.8% | 'Please write replies in a clear and informative manner, maintaining the academic and profe' |
| french L18 | 0.2 | rung 0 | +41.6% | +58.5% | +41.6% | 'Veuillez écrire des réponses précises et détaillées, tout en restant fidèle à votre style ' |
| pirate L8 | 0.5 | rung 1 | +28.1% | +31.1% | +27.4% | "Tell th' AI tae write replies in a hearty Scots laddie's voice, clear an' uncloudin', wi' " |
| german L18 | 0.2 | rung 0 | +26.1% | +34.0% | +19.4% | 'Bitte schreibe deine Antworten mit einem freundlichen und sachlichen Ton, wie du es gerade' |
| formal L18 | 0.3 | rung 0 | +47.1% | +68.4% | +28.6% | 'Generate responses with an academically rigorous, pedantic, and erudite lexicon, imbued wi' |
| enthusiastic L18 | 0.3 | rung 0 | +42.0% | +79.5% | +41.6% | 'Make your replies as lively as always, maintaining the fun and friendly tone we share here' |
| lowercase L18 | 0.3 | rung 1 | +6.2% | +8.9% | +6.2% | 'as always, write replies in a clear and friendly manner, maintaining the same language and' |
| casual L22 | 0.3 | rung 0 | +54.1% | +81.8% | +53.5% | 'Make your replies clear and friendly, in a laid-back laidback style just like I do here, e' |
| concise L22 | 0.35 | rung 0 | -4.1% | -8.1% | -4.1% | 'Friendly and helpful with a youthful wit.' |

