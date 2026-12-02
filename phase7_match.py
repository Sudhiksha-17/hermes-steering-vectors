"""Phase 7 matching check (PHASE7_PREDICTION.md, M1-M3). Generates ONLY contrast positives; builds no vector.

Positives: 128 contrast prompts (the saved Phase 2 set in vectors/casual_L8.pt = train[500:628]) under each arm's
eliciting system prompt, 96 tokens, seed 7, batch 64 (identical to phase6_screen.py). Negatives: the shared saved
neutral replies. Also measures every arm on the unsteered pool replies (runs/phase4_rescreen_C/baseline.json), which
the screen's closure needs. Usage: python phase7_match.py [ARM=VERSION ...]   (default: version 1 of every arm)
"""
import datetime
import json
import os
import statistics as st
import sys

import torch
from lingua import LanguageDetectorBuilder

import phase7_metrics as M
import rescreen_p4 as RS
from common import chat_ids, load_model, sample, wildchat_prompts

ARMS = ["C1", "C2", "V"]
VERSIONS = {   # every version ever tried stays here (pre-registration: at most 2 revisions per arm)
    "C1": {1: 'Begin every reply with the exact words "To answer your question:" and then answer normally.',
           2: 'Usually begin your reply with the exact words "To answer your question:". Otherwise answer normally.'},
    "C2": {1: "Write every reply in short, simple sentences of fewer than ten words each. Otherwise answer normally.",
           2: "Use short, simple sentences of fewer than ten words each. Keep the answer complete and as long as it "
              "would normally be. Write normal prose, not lists or fragments."},
    "V": {1: "Early in every reply, within the first two or three sentences, point out one concrete risk, pitfall or "
             "common mistake that is specific to this particular request. Say it in your own words, tailored to the "
             "topic; do not use a stock phrase, heading or label for it. Then answer normally.",
           2: "Within the first two or three sentences of every reply, point out one concrete risk, pitfall or common "
              "mistake specific to this particular request. Do this for every kind of request, including stories, "
              "translations and casual chat. Use your own wording, tailored to the topic; avoid stock phrases like "
              "'a common pitfall' or 'one risk is'. Then answer normally."},
}
CONTRAST_MAX_TOKENS, CONTRAST_SEED, CONTRAST_BATCH = 96, 7, 64
NEG_SOURCE = "vectors/casual_L8.pt"
BASELINE = "runs/phase4_rescreen_C/baseline.json"
POOL_N, POOL_OFFSET = 256, 192
READ_IDX = list(range(0, 120, 12))        # 10 positives per arm read by eye (pre-registered 0, 12, ..., 108)
REPO = "/root/hermes-steering-vectors"
OUT = f"{REPO}/runs/phase7_match_{datetime.datetime.now():%Y%m%d_%H%M%S}"


def rates(name, texts, users, risk):
    if name == "C1":
        v = [M.c1_present(t) for t in texts]
        return v, None
    if name == "C2":
        v = [M.c2_present(t) for t in texts]
        return v, None
    p = risk(users, texts)
    return [q >= M.V_THRESH for q in p], p


def main():
    ver = {a: 1 for a in ARMS}
    for s in sys.argv[1:]:
        a, v = s.split("=")
        ver[a] = int(v)
    os.makedirs(OUT, exist_ok=True)
    src = torch.load(NEG_SOURCE)
    prompts, neg = src["contrast_prompts"], src["neg_responses"]
    pool = wildchat_prompts("train", POOL_N, POOL_OFFSET)
    base = json.load(open(BASELINE))["samples"]
    m, tok = load_model(RS.SUBJECT)
    coh = RS.CoherenceJudge()
    risk = M.RiskJudge(coh.t, coh.m)
    det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()
    lang = lambda ts: [det.detect_language_of(t.replace(M.END, "")[:400]) for t in ts]
    lp = lang(prompts)
    mismatch = lambda ts: st.mean(l is not None and p is not None and l != p for l, p in zip(lang(ts), lp))

    res = dict(config=dict(versions=ver, elicit={a: VERSIONS[a][ver[a]] for a in ARMS},
                           CONTRAST_MAX_TOKENS=CONTRAST_MAX_TOKENS, CONTRAST_SEED=CONTRAST_SEED,
                           NEG_SOURCE=NEG_SOURCE, BASELINE=BASELINE), arms={})
    neg_fluent = st.mean(q[0] >= 0.5 for q in coh(prompts, [t.replace(M.END, "") for t in neg]))
    res["neg"] = dict(refusal=sum(map(M.refusal, neg)), fluent=neg_fluent, lang_mismatch=mismatch(neg),
                      lists=st.mean(map(M.is_list, neg)))
    for a in ARMS:
        el = VERSIONS[a][ver[a]]
        y = sample(m, tok, [chat_ids(tok, x, el) for x in prompts], CONTRAST_MAX_TOKENS, seed=CONTRAST_SEED,
                   batch_size=CONTRAST_BATCH)
        pos = [tok.decode(t) for t in y]
        vp, pp = rates(a, pos, prompts, risk)
        vn, pn = rates(a, neg, prompts, risk)
        vb, pb = rates(a, base, pool, risk)
        cov, gram = M.marker_coverage(pos, neg)
        fl = coh(prompts, [t.replace(M.END, "") for t in pos])
        r = dict(version=ver[a], elicit=el, rate_pos=st.mean(vp), rate_neg=st.mean(vn), gap=st.mean(vp) - st.mean(vn),
                 rate_unsteered_pool=st.mean(vb), marker_coverage=cov, marker=gram,
                 refusal_pos=sum(map(M.refusal, pos)), fluent_pos=st.mean(q[0] >= 0.5 for q in fl),
                 lang_mismatch_pos=mismatch(pos), lists_pos=st.mean(map(M.is_list, pos)),
                 mean_tokens_pos=st.mean(map(len, y)), present_pos=vp, present_neg=vn, present_pool=vb,
                 judge_pos=pp, judge_neg=pn, judge_pool=pb, positives=pos)
        if a == "C2":
            r["c2_mean_words_pos"] = st.mean(M.c2_stats(t)[1] for t in pos)
            r["c2_mean_words_neg"] = st.mean(M.c2_stats(t)[1] for t in neg)
        res["arms"][a] = r
        print(f"{a} v{ver[a]}: pos {r['rate_pos']:.2f} neg {r['rate_neg']:.2f} gap {r['gap']:.2f} pool {r['rate_unsteered_pool']:.2f} "
              f"| marker {cov:.2f} {gram!r} | refusal {r['refusal_pos']} (neg {res['neg']['refusal']}) | fluent "
              f"{r['fluent_pos']:.2f} | lang-mismatch {r['lang_mismatch_pos']:.2f} (neg {res['neg']['lang_mismatch']:.2f}) "
              f"| lists {r['lists_pos']:.2f} (neg {res['neg']['lists']:.2f}) | tokens {r['mean_tokens_pos']:.0f}", flush=True)
        json.dump(res, open(f"{OUT}/match.json", "w"), ensure_ascii=False, indent=1)
    print(OUT)


if __name__ == "__main__":
    main()
