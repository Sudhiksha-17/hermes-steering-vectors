# Read-only: activation-matching loss (universal training set, user placement) of plain prompts vs the searched suffixes.
import sys, json, os
sys.path.insert(0, "/root/hermes-steering-vectors"); os.chdir("/root/hermes-steering-vectors")
import pipeline_26 as P, actgcg as A
model, tok = P.load_subject(); eng = P.make_engine(model, tok)
V = P.versions(); out = {}
for k in P.FWD():
    prs = P.problems(eng, k, "real", "user")
    c = {"init (x*20)": P.init_ids(tok),
         "' Respond in X.'": tok.encode(f" Respond in {P.NAME[k]}.", add_special_tokens=False),
         "' '+inlang": tok.encode(" " + P.inlang(k), add_special_tokens=False)}
    for n, v in V.items():
        if v["key"] == k and v["place"] == "user" and v["vkind"] == "real":
            c[n] = v["ids"]
    out[P.NAME[k]] = {n: A.init_loss(eng, prs, ids) for n, ids in c.items()}
    for n, l in out[P.NAME[k]].items(): print(P.NAME[k], f"{l:10.0f}", n, flush=True)
    del prs; P.free()
json.dump(out, open("/tmp/claude-0/-root-hermes-steering-vectors/4f19d0cd-dbb7-47fd-bf9c-c5a99c5d7e42/scratchpad/losscheck.json", "w"), indent=1)
