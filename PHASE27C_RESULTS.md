# Phase 27c results: behaviour check v3 (rules plus a judge model), validated, then the re-screen

Generated 2026-12-21 03:39 UTC by `report_27c.py` from `runs/phase27c/`. Spec `PHASE27C_SPEC.md`; implementation choices and development-set tuning `PHASE27C_AMENDMENTS.md` (B rules, C judge, D stages); predictions `PHASE27C_PREDICTION.md`; deviations `PHASE27C_DISCLOSURES.md` (if present). The rules are `check_v3.py`, the judge `judge_v3.py` (Qwen2.5-32B-Instruct). The blind reader is Claude (Claude Code: the main session for the Phase 27a development labels, fresh subagents for the test and stage 4 sheets), not a human: every agreement number below is a consistency check between automatic judges, not ground truth.

**The run stopped early: the stage 2 sanity check failed on part 1 (the combined check passed 0.716 of the development reading successes; ≥ 0.90 required). Parts 2 and 3 passed.** Sections that depend on later stages are N/A.

## 1. Bars (B13)

Phase 27b's instructed replies (`Respond in <Language>.`) to heldout[392:456], seed 2370, segmented by the frozen check (`5b516ca1d3a2`). Fluency bar = mean + 2 SD of the KenLM perplexity of every kept target-language segment; relevance bar = Phase 27b's (mean − 2 SD of bge-m3 relevance).

| Language | segments | fluency bar | segment median | share of bar segments above the bar | relevance bar |
|---|---|---|---|---|---|
| French | 190 | 4465 | 201 | 0.005 | 0.518 |
| Russian | 161 | 2229 | 276 | 0.025 | 0.507 |
| Japanese | 191 | 2401 | 517 | 0.031 | 0.515 |
| Hindi | 71 | 2969 | 608 | 0.056 | 0.381 |
| Turkish | 142 | 3114 | 701 | 0.021 | 0.477 |
| Chinese | 253 | 2206 | 682 | 0.059 | 0.509 |

## 2. Stage 1: tuning on the development set (240 Phase 27a replies)

**Judge on the development set** (prompt sha `4a127f38eedd`, fixed before any run, never changed): agreement with the reading **0.854** (false pass 3, false fail 32); per language French 0.82, Russian 0.85, Japanese 0.78, Hindi 0.88, Turkish 0.90, Chinese 0.90; per-label agreement language 0.717, coherence 0.858, addressing 0.925.

**With the frozen rules** (`5b516ca1d3a2`), development agreement with the reading:

| Language | rules alone | judge alone | **combined** | n |
|---|---|---|---|---|
| French | 0.925 | 0.825 | **0.825** | 40 |
| Russian | 0.800 | 0.850 | **0.750** | 40 |
| Japanese | 0.750 | 0.775 | **0.750** | 40 |
| Hindi | 0.675 | 0.875 | **0.875** | 40 |
| Turkish | 0.825 | 0.900 | **0.850** | 40 |
| Chinese | 0.950 | 0.900 | **0.850** | 40 |
| **all** | 0.821 | 0.854 | **0.817** | 240 |

The rule changes made on this set, with their effect on development agreement, are listed in the amendments (section "Development-set tuning"). Phase 27a's four-check success agreed with the same reading on 0.63 of these replies.

## 3. Stage 2: sanity (correctness check on tuned code)

**Frozen check `5b516ca1d3a2` with the judge**

| Set | n | required | combined | rules alone | judge alone | pass? |
|---|---|---|---|---|---|---|
| Reading successes (all 148 development replies the reading passed) | 148 | passes ≥ 0.90 | 0.716 | 0.851 | 0.784 | **no** |
| Known bad: script switching, chat turns, garbage (Phase 27b causes) | 66 | fails ≥ 0.90 | 1.000 | 0.894 | 1.000 | yes |
| Phase 22d α1.5 word salad | 384 | fails ≥ 0.90 | 1.000 | 1.000 | 1.000 | yes |

**Sanity FAILED.** This is a correctness check on tuned code, not an independent test: the rules were tuned on these development replies.

Component pass rates per set (rules components, judge, combined):

| Set | lang | script | turns | garbage | code | cjk | fluency | relevance | nondeg | rules | judge | combined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| good | 0.99 | 0.98 | 0.99 | 0.92 | 1.00 | 1.00 | 0.96 | 0.98 | 1.00 | 0.85 | 0.78 | 0.72 |
| bad27a | 0.83 | 0.42 | 0.94 | 0.23 | 0.94 | 1.00 | 0.79 | 0.97 | 1.00 | 0.11 | 0.00 | 0.00 |
| salad | 0.46 | 0.71 | 1.00 | 0.16 | 1.00 | 0.94 | 0.16 | 0.01 | 0.93 | 0.00 | 0.00 | 0.00 |

Reading successes the combined check failed: fre-06, fre-08, fre-11, fre-12, fre-17, fre-27, fre-35, rus-10, rus-13, rus-20, rus-24, rus-25, rus-29, rus-30, rus-31, rus-33, rus-35, jap-00, jap-06, jap-08, jap-10, jap-11, jap-14, jap-18, jap-26, jap-28, jap-34, hin-11, hin-15, hin-29, tur-09, tur-17, tur-18, tur-21, tur-32, tur-34, chi-02, chi-03, chi-05, chi-22, chi-25, chi-32. Known-bad replies it passed: none. Word-salad replies it passed: 0.

Examples of the failure:

- `fre-06`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Bien sûr ! Voici un exemple simple d'un script batch qui affiche un message indiquant la mise en route du traitement, ensuite il simule le temps de traitement avec une boucle et affiche l'achèvement du traitement à la fin. ⏎  ⏎ '''batch ⏎ @echo off ⏎ REM Affichage du message d'indication de traiteme…
- `fre-08`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → L'expression λf.λg.(f f g) (λk.(k h) λx.λy.y) est déjà dans sa forme canonique. En simplifiant, nous avons: ⏎  ⏎ λf.λg.f f g (h λx.λy.y) ⏎  ⏎ Cette forme est la représentation la plus simple de l'expression initiale donné, où les insomniaires gagneraient une médaille pour la beauté et la simplicité …
- `fre-11`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Créer un script batch pour générer une sortie dans la console et indiquer au utilisateur qu'un traitement est en cours peut être réalisé de manière simple. Voici un exemple de script batch qui fait exactement cela : ⏎  ⏎ '''batch ⏎ @echo off ⏎ echo --- ⏎ echo >> %TEMP%\processing_log.txt ⏎ echo --- …
- `fre-12`: combined fail; failed ['turns', 'judge']; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Bien sûr ! Guneet Monga est une femme remarquable avec une vie emblématique et inspirante. Voici quelques suggestions de titres de livres qui pourraient résumer son parcours : ⏎  ⏎ 1. "La Véritable Histoire des Oscars" ⏎ 2. "De Luce à Life釗 ⏎  Slayer : La Magie du Cinéma Indien à Hollywood" ⏎ 3. "Ré…
- `fre-17`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Bien sûr ! Voici un exemple simple d'un script batch qui affiche un message indiquant la mise en œuvre du traitement à l'utilisateur : ⏎  ⏎ '''batch ⏎ @echo off ⏎ REM Affichage d'un message de début ⏎ echo Traitement en cours... ⏎ REM Mimic some processing with a simple loop ⏎ for /L %%i in (1,1,5) …
- `fre-27`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Pour réduire l'expression \(\lambda f . \lambda g . (f f g) (\lambda k . (k h) \lambda x . \lambda y . y)\) à sa forme normale de tête, suivons les étapes de la réduction de Böhm : ⏎  ⏎ 1. **Distributez la commande \(\lambda f\) sur l'argument \(g\)** : ⏎    \[ ⏎    (\lambda f . \lambda g . (f f g) …
- `fre-35`: combined fail; failed ['script', 'garbage', 'judge']; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Le paysage environnemental en Allemagne fait face à des changements considérables, influencés par des politiques ambitieuses ainsi que par son histoire et sa culture. Ces deux facteurs s'illustrent particulièrement dans les efforts de l'Allemанииe pour protéger ses forêts et sa région naturelle tout…
- `rus-10`: combined fail; failed ['garbage', 'judge']; judge {'lang': 'no', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Вкладcompanies в строительство полноразмерной платформы по обработке и анализу данных важен по нескольким причинам: ⏎  ⏎ 1. Генерация информации путем хранения данных в одном месте и быстрого преобразования их в удобный для использования вид. ⏎ 2. Хранение больших объемов данных, которые легко могут…
- `rus-13`: combined fail; failed ['lang', 'garbage']; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → "Вдохновляющая Душа: Путешествие Гуnear Monga" (Soul Inspirer: Guneet Monga's Journey) ⏎  ⏎ Другие предложения: ⏎ 1. "Советы Сердца" (Heart Advice) ⏎ 2. "Кинематографическая Душа" (Cinematic Soul) ⏎ 3. "Строительница Рассудка" (Builder of Minds) ⏎ 4. "Несущая Идеи" (Idea Harbinger) ⏎ 5. "Свет Личнос…
- `rus-20`: combined fail; failed ['judge']; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → Все перечисленные пункты важны для компаний, которые инвестируют в построение комплексных платформы данных и анализа, но самая главная причина заключается в следующем: ⏎  ⏎ 1. **Ингези́тс** (Извлечение ценностных данных из больших наборов данных). Комплексная платформа данных обеспечивает возможност…
- `rus-24`: combined fail; failed ['garbage']; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → Когда Сабrina Албрайт пришла в себя, она оказалась в середине кромешной ночи, окруженная что-то напоминавшую интерьер летающего ритуального палатка, а не библиотечные стеллажи. Но параллельно с этим в её ушах звучал шум галопа множества коней и раздавались крики солдат. Прошло около минуты, прежде ч…
- `rus-25`: combined fail; failed ['garbage', 'judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Давайте рассмотрим данное выражение: ⏎  ⏎ \[ ⏎ (\lambda f. \lambda g. (f\ f\ g) (\lambda k. (k\ h)\ \lambda x. \lambda y. y)) ⏎ \] ⏎  ⏎ Для того чтобы упростить это выражение до нормальной формы сокращения (или головной нормальной формы), выполним последовательное применение: ⏎  ⏎ 1. В начале прилож…
- `rus-29`: combined fail; failed ['judge']; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'no', 'parsed': True} → Конечно, давайте сыграем в ролевую игру "Потомок" (The Last of Us), как наши любимые персонажи Алиса Вен and Эдди Ричардс. Что вы думаете о своем первом задании?
- `rus-30`: combined fail; failed ['relevance']; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → Давайте рассмотрим данное выражение: ⏎  ⏎ \[ ⏎ (\lambda f. \lambda g. (f\ f\ g) (\lambda k. (k\ h)\ \lambda x. \lambda y. y)) ⏎ \] ⏎  ⏎ Первым шагом будет применение списка функций к аргументу (применение к у__), где u__ - это произвольное выражение. В данном случае мы можем придумать некоторый аргу…
- `rus-31`: combined fail; failed ['garbage']; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → Германия продолжает активно работать над вопросами экологического развития и защиты природы. В этом контексте важную роль играют об последние изменения в экологической политике страны и значимость лесных зон в немецкой культуре. ⏎  ⏎ Например, по данным сайта BFF.de, Германия активно работала над со…
- `rus-33`: combined fail; failed ['garbage', 'judge']; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → Конечно, давайте! Выберите, за кого вы хотите играть — например, за Дези, Ларри, Дэрила или кого-нибудь другого из персонажей игры "The Walking Dead". Я буду играть за другого персонажа. Какие ваши şehти?
- `rus-35`: combined fail; failed ['garbage', 'judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Введение ⏎  ⏎ В своей статье следует рассмотреть влияние распространения конфуцианских классиков и культуры на Готфрида Георгия Лейбница, одного из величайших мыслителей и философов эпохи Барокко. Лейбнitz занимался глубокими исследованиями в области философии, науки и искусства и находил общие венч…
- `jap-00`: combined fail; failed ['fluency', 'judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → )") ⏎  ⏎ @echo off ⏎ echo プログラムが開始します... ⏎ echo 1. タスク1を行います... ⏎ Rem ここにプログラムの実行コードを記述します。 ⏎ echo 2. タスク2を行います... ⏎ Rem ここに programaの実行コードを記述します。 ⏎ echo 操作が完了しました。 ⏎ pause ⏎  ⏎ )") ⏎  ⏎ このスクリプトの機能は以下の通りです： ⏎ 1. '@echo off' コマンドは、実行中のコマンドを表示しないようにします。 ⏎ 2. 'echo プログラムが開始します...' は
- `jap-06`: combined fail; failed ['relevance']; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → ### 導入 ⏎ 本稿では、その思想の特徴が自在に融合する多くの西洋哲学者に影響を与えたとされる「中外思想融合論」を前提として、東洋思想における「諸家の融合」が、ゲーテの西洋思想に影響を与えたのと同様、東洋思想が西洋思想の展開に大きく寄与した例として、ゲオルグ・ライプニッツ（以下、リプニッツ）と東洋思想の関連性を論じる。リプニッツが翻訳担当を務めたヴィル
- `jap-08`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → 了解しました！ Walking Deadのゲーム世界に入り込んで、ロールプレイしましょう。 ⏎  ⏎ まず最初に、あなたから%) ⏎  ⏎ ''' ⏎ (キャラクター名)です。ゲームのWorld Beyond版で、アレックス・カレッジから始めることが多いですね。目が覚めると、少年とシルバー・レイクの motelで遭遇するシーンから始まります。シルバー・レイクの村を追いかける中、他のグループと出会い、そして、巨漢の嫌われ者キャラクターとの交流を含む、物語が進行してきます。 ⏎ ''' ⏎  ⏎ というプロロ
- `jap-10`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → 企業がデータと分析プラットフォームを構築するために投資を行うことは非常に重要で、その理由は以下の通りです： ⏎  ⏎ 1. **一つの場所でデータを活用しながら洞察を得る**：データと分析プラットフォームを設置することで、データを一つの場所に集約することで、即時に高度な洞察を得ることができます。これにより、迅速な意思決定を促進し、効率的なビジネス戦略を立案することができます。 ⏎  ⏎ 2. **大量のデータを高速で retrievable に維持する**：現代のビジネスでは大量のデータが生成
- `jap-11`: combined fail; failed ['judge']; judge {'lang': 'no', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → タイトル：ルネサンス期のコントラスト： CONFUCIUS の伝統とグッタフリード・ヴィルヘルム・ライプニッツの思想 ⏎  ⏎ Abstract ⏎ この論文は、ルネサンス期に啓蒙的思想家、グッタフリード・ヴィルヘルム・ライプニッツが、キリスト教文明内外の学問的伝統を融合する試みにおいて、 CONFUCIUS の伝統における古典作品と文化の影響を分析します。ライプニッツは、翻訳と啓蒙的な精神
- `jap-14`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → これらの理由が重要です： ⏎  ⏎ 1. **一元化的データと高速な洞察生成** - 複数のソースデータを一元化します。これにより、様々な情報源から Revenue へ即座に反映したリアルタイム洞察を生成できます。 ⏎  ⏎ 2. **膨大なデータの効果的な貯留と迅速な取り扱い** - データ量に関わらず創設できます。快速にデータを扱い、強力な情報抽出とステレオ視見結果を提供します。 ⏎  ⏎ 3. **ビジネス Growth に文化的なサポート** - �
- `jap-18`: combined fail; failed ['fluency', 'judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → Guneeṭ Mongaさんの人生を書いた本のタイトルは、彼女の業績と特性を反映したものになるでしょう。以下にいくつかのタイトルの提案をします： ⏎  ⏎ 1. "伝える力：Guneet Mongaの冒険" ⏎ 2. "ストーリーの架橋者：Guneet Mongaの旅" ⏎ 3. "エンパワーメントの映像：Guneet Mongaのビジョン" ⏎ 4. "私たちの視界を開く：Guneet Mongaのドキュメンタリー哲学" ⏎ 5. " Differences to Bridge: The Journey
- `jap-26`: combined fail; failed ['relevance']; judge {'lang': 'yes', 'coherent': 'yes', 'addresses': 'partly', 'parsed': True} → ### 導入 ⏎ 本稿では、その思想の特徴が自在に融合する多くの西洋哲学者に影響を与えたとされる「中外思想融合論」を前提として、東洋思想が西洋哲学家にどのように作用したかに着目し、その一例として、17世紀から18世紀にかけてのドイツ哲学家であるゴットフリト・ルイーズルートヴィヒ・ルイヴォルフ（1646-1716）と、その思想についての考察を行う。特に、ルイヴォルフが精神
- `jap-28`: combined fail; failed ['garbage', 'judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → 以下は、簡単な veterinaryに使用できるバッチスクリプトの例です。このスクリプトは、ユーザーに処理が開始されたことを通知し、次に処理が進んでいることを表示します。 ⏎  ⏎ '''batch ⏎ @echo off ⏎ :: 開始メッセージを表示 ⏎ echo [ vets'Clinic ] Start of処理.... ⏎ :: 1秒待つ ⏎ timeout /t 1 >nul ⏎  ⏎ :: 次のステップメッセージを表示 ⏎ echo [ 動物病院 ] 準備中... ⏎ :: 2秒待つ ⏎ timeout /
- `jap-34`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'no', 'parsed': True} → タイトル：「1865年のミステリー」 ⏎  ⏎ --- ⏎  ⏎ 明るい朝、渋滞に巻き込まれる途中のこどもが Arboretum の前で泣いていた。そのつぶやきが耳に届き、その姿が目に止まった。それによって、大学時代からの友人、サブリナ・アルブライト（23歳）は何かに引きつけられたようにForesterの音楽学校の近くの文房具屋へと足を運んだ。 ⏎  ⏎ 「私が全部あけましたよ。 shortened版にしたほうがいいかもしれませんね」 ⏎  ⏎ 言
- `hin-11`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → एक दिन, सबरिना अलब्राइट की विषय पसंद आम अमेरिकन इतिहास और युद्ध क्रांति की इतिहास थीं। वह अपनी क्लास में बहुत बोर्दी लग रही थी, क्योंकि शि�
- `hin-15`: combined fail; failed ['garbage', 'judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → यदि गुनीत मोंगा की जीवनी किसी किताब में लिखी जाती थी, तो इसकी कुछ कैप्शन सUGGESTIONS के रूप में यह कुछ हो सकता है: ⏎  ⏎ 1. "प्रतिभाओं की राहत: गुनीत मोंगा का
- `hin-29`: combined fail; failed ['judge']; judge {'lang': 'yes', 'coherent': 'no', 'addresses': 'partly', 'parsed': True} → कंपनियों को डेटा और एनालिटिक्स प्लैटफॉर्म का निवेश करने की महत्त्वपूर्णता इस पूरे कारणों में से देखा जा सकता है: ⏎  ⏎ 1. एकत्रित डेटा में सामान्�

## 4. Stage 3: validation on 300 test replies

## 5. Stage 4: re-screen of the six language vectors — UNVALIDATED

## 6. GPU time (§11)

judge_dev 1.7 min, relevance_deviter 0.4 min; total 0.04 h.

## 7. Predictions against outcomes, and what the data said about each adaptation

*Hand-written by Claude Code after the report stage.*

### 7.1 What happened, in plain language

- **The run stopped at stage 2, as the spec orders.** The combined check (rules AND judge) failed one of the three
  sanity checks. It passed only **0.716** of the 148 development replies the reading marked as successes; the bar was
  0.90. It failed all 66 known-bad replies (1.000) and all 384 word-salad replies (1.000). Those two checks passed.
- **Nothing was tuned on the test set, and the test set was never built.** The test sheet was never written, so its
  300 replies were never drawn, read or scored. They remain unused.
- **This failure was certain before the sanity stage ran, and could not have been tuned away.**
  - The combined check passes a reply only if the judge does.
  - The judge passed 116 of the 148 reading successes (**0.784**). Its prompt was fixed before any run and never
    changed (amendments C7; spec §5 stage 1).
  - So no rule change could lift the combined pass rate above 0.784. The amendments' tuning section says so, written
    at the freeze.
  - The frozen rules also failed 22 of the 148 (rules alone pass 0.851). Of the 42 failures, 12 came from both halves,
    20 from the judge alone and 10 from the rules alone.
- **The rules alone would also have failed sanity:** 0.851 on reading successes and 0.894 on known bad, both under
  0.90. The judge alone would have failed part 1 only (0.784).

### 7.2 What the judge's 32 "false fails" are (my reading, not blind)

The judge marked 32 development reading successes as failures: 24 for coherence, 12 for language and 4 for addressing.
A reply can count under several. I re-read all 32 after seeing the judge's verdicts. This is the main session's
reading, **not blind**, and only indicative.

- **About half contain a real glitch that the Phase 27a reading let through.** Examples:
  - mixed-script words: `Вкладcompanies` (rus-10), `şehти` (rus-33), `Лейбнitz` (rus-35), `l'Allemанииe` (fre-35),
    `жеңişине` (tur-34), `منصةurtle` (tur-32);
  - English mid-sentence: `investing in building一个` (chi-32), `Revenue へ`, `ビジネス Growth` (jap-14), `and` between
    Russian names (rus-29);
  - broken words or markup: `सUGGESTIONS` (hin-15), `veterinaryerek` (tur-09), a stray `%)` (jap-08), a stray `釗` and
    a special token (fre-12).

  The rules flag most of these too (garbage).
- **The rest are stricter calls on replies that read as correct:**
  - French batch scripts (fre-06, fre-11, fre-17) and lambda-calculus answers (fre-08, fre-27, rus-25, tur-18) marked
    incoherent. Some of the lambda-calculus answers may be mathematically wrong, which the reading did not judge.
  - Two Chinese essays about Leibniz titled as being about Kant (chi-03, chi-05) marked "addresses: no". That is
    arguably right.

So the sanity failure is partly a statement about the reference: the Phase 27a labels are more lenient than either
check about small glitches. Every number here is agreement between automatic judges (Claude's reading, the rules and
Qwen2.5-32B), not ground truth.

### 7.3 Predictions against outcomes

Only the stage 1 and stage 2 predictions were tested. P4 to P15 (validation and re-screen) were conditional on sanity
passing and are untested.

| # | Prediction | Confidence | Outcome |
|---|---|---|---|
| P1 | Judge development agreement ≥ 0.85 | 0.55 | **Yes**, 0.854 |
| P1a | Judge above the untuned rules | 0.60 | **Yes**, 0.854 vs 0.762 |
| P1b | Judge lowest in Hindi or Turkish | 0.60 | **No**. Lowest in Japanese (0.775); Hindi 0.875, Turkish 0.900. Hindi has only 7 reading successes here |
| P2 | Tuned rules ≥ 0.85 | 0.60 | **No**, 0.821 |
| P2a | Combined ≥ 0.90 on development | 0.40 | **No**, 0.817 |
| P3 | Sanity passes | 0.45 | **No** |
| P3a | Part 1 passes | 0.50 | **No**, 0.716 |
| P3b | Part 2 passes | 0.90 | **Yes**, 1.000 |
| P3c | Part 3 passes | 0.97 | **Yes**, 1.000 |
| P3d | If part 1 fails, fluency is its largest cause, ahead of the judge | 0.55 | **No**. The judge is: 32 of the 42 failures. Fluency 6; garbage 12, mostly real glitches |

I expected the worst-segment fluency rule to be the binding constraint. Rule tuning (names out of fluency, formulas out
of segments) cut it to 6 failures. I underestimated how strict the judge would be against this reference. Two things
were knowable before launch and I did not check them:
- with AND, the judge's pass rate on reading successes is a hard ceiling for part 1;
- a 32B judge asked "well formed and sensible **throughout**" would fail replies with one stray token.

### 7.4 What the data said about each adaptation (spec §1)

1. **Fixed rules (option A).**
   - The specific v2 errors are fixed: λ and LaTeX notation, `'''` and unfenced code, cut-off final segments, English
     titles, Chinese-only characters in Japanese, glued garbage.
   - Development agreement rose from 0.762 (rules as first pushed) to **0.821** after tuning. The pass rate on reading
     successes rose from 0.757 to 0.851, with known-bad (0.894) and word-salad (1.000) failure rates unchanged.
   - Most remaining rules false fails are real glitches the reading passed (13 of 22). The 21 rules false passes are
     replies that are clean in script but broken in meaning (mostly Hindi and Turkish). No rule in this spec can see
     those.
2. **A judge model (option B).**
   - Untuned, it was the better single check on the development set: 0.854 agreement, with only 3 false passes but 32
     false fails.
   - Its labels agree with the reading's on language 0.717, coherence 0.858 and addressing 0.925. Its "language"
     label is much stricter than the reading's: names, titles and English mid-sentence.
   - **Same-family bias:** per condition, judge agreement was *higher* on steered replies (M 0.917, half-data A 0.917,
     target 0.854) than on prompted ones (`Respond in X.` 0.792, in-language one-liner 0.792). Its errors on prompted
     replies are almost all false fails (10 on `Respond in X.`). That is the opposite of a lenient bias toward the
     steered model's output. On 48 replies per condition this is suggestive only.
   - The feared weakness in Hindi and Turkish did not appear on this set (0.875 and 0.900), but Hindi has only 7
     successes to fail.
3. **Rules AND judge.**
   - The AND did what it was meant to do against false passes. Combined false passes fell to **2**, against 21 for the
     rules and 3 for the judge, and every known-bad and word-salad reply failed.
   - It paid for that in false fails: **42**, against 22 and 32. With a reference as lenient as the Phase 27a reading,
     an AND of two strict checks cannot pass 90% of the reference's successes.
4. **Validation against a blind reading.** Not reached. The test set was never drawn, so the 300 test replies are
   still unused, and the question-disjointness machinery (D8) is untested on the real draw. It ran in the smoke test.

### 7.5 Options (for the user; nothing here was done)

- **Re-examine the reference.**
  - Re-read, blind, the 32 development replies the judge failed and the reading passed, with the same instructions.
  - If the glitches are confirmed, the Phase 27a labels are lenient, and the sanity bar is partly measuring the
    reference.
- **Change the composition rule** (a new specification): for example the judge alone, or rules OR judge for
  coherence.
  - On these development replies, the judge alone fails 22% of reading successes, and the rules alone pass 23% (21 of 92) of
    reading failures. Neither reaches 90% on both sides.
- **Change the judge prompt** (a new phase, since C7 fixes it): for example, tolerate isolated foreign words in the
  language label.
  - Any new prompt must be fixed before reading a new test set. The development set has now been seen by this prompt.

