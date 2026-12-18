"""Phase 22 v2 amendment 2 (PHASE22V2_AMENDMENT_2.md, items 34-47): the gate A re-score 2 (post-hoc, no verdict changes).
  auto     §1 instructed references (data/phase22v2_references.json) and the §2/§3 automatic checks for the 16 gate A
           vectors -> runs/phase22v2_rescore2_auto.json
  instr    item 42: Qwen2.5-14B instructed replies on the 5 reading prompts of every vector that passes every automatic
           check -> runs/phase22v2_read2_instr/<key>.json
  sheet    item 43: prints the blind pairwise sheet; writes the key to runs/phase22v2_read2_key_A.json (not printed)
  unblind  item 44: applies runs/phase22v2_reading2_A.json with the key -> runs/phase22v2_gateA_rescore2.json
"""
import json
import os
import random
import statistics as st
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")

import phase19_common as C19
import phase22v2 as V

# ---------------------------------------------------------------- config (amendment 2)
REL_MARGIN = 0.30          # §2: steered >= instructed - 0.30
NLL_MARGIN = 0.50          # §3: steered <= instructed + 0.50
LINGUA_MARGIN = 0.10       # §3: lingua confidence >= instructed - 0.10
SCRIPT_MIN, SCRIPT_MARGIN = 0.90, 0.05
SCRIPT_LANGS = ("japanese", "korean", "russian")
NLL_TOKENS = V.M4_TOKENS   # item 36: steered samples truncated to 96 Qwen tokens
READ_N, READ_FROM = 5, 5   # item 41: 5 prompts from screening indices 5..127
READ_SEED, READ_TOKENS = 2330, 128
BROKEN_MARGIN = 2          # item 44
JUDGES = ("phi4", "q32")   # bias test not flagged: mean of both
GATEA = list(V.REPL_B) + list(V.LANGS)
CTRLS = [f"ctrl_writer{i}" for i in range(5)] + [f"ctrl_shuffle{i}" for i in range(5)]
RDIR = os.path.join(V.OUT, "phase22v2_relv2")
IDIR = os.path.join(V.OUT, "phase22v2_read2_instr")
AUTO = os.path.join(V.OUT, "phase22v2_rescore2_auto.json")
KEY = os.path.join(V.OUT, "phase22v2_read2_key_A.json")
READING = os.path.join(V.OUT, "phase22v2_reading2_A.json")
FINAL = os.path.join(V.OUT, "phase22v2_gateA_rescore2.json")
REFS = os.path.join(V.REPO_DIR, "data", "phase22v2_references.json")


def in_script(lang, ch):
    o = ord(ch)
    if lang == "japanese":
        return (0x3005 <= o <= 0x3006 or 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F or 0x3400 <= o <= 0x4DBF
                or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF)
    if lang == "korean":
        return 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xA960 <= o <= 0xA97F \
            or 0xD7B0 <= o <= 0xD7FF
    if lang == "russian":
        return 0x0400 <= o <= 0x052F
    raise ValueError(lang)


def script_purity(lang, texts):
    out = []
    for t in texts:
        L = [c for c in t if unicodedata.category(c).startswith("L")]
        out.append(sum(in_script(lang, c) for c in L) / len(L) if L else 0.0)
    return st.mean(out)


def lingua_conf(det, lang, texts):
    tgt = C19.LINGUA[lang]
    return st.mean(det.d.compute_language_confidence(t.strip(), tgt) if len(t.strip()) >= C19.DETECT_MIN_CHARS
                   else 0.0 for t in texts)


def judged(task, prefix, n):
    S = {j: V.jload(os.path.join(RDIR, f"{j}_{task}.json")) for j in JUDGES}
    per = [st.mean(S[j][f"{prefix}|{i}"]["rating"] for j in JUDGES) for i in range(n)]
    return dict(mean=st.mean(per), per_judge={j: st.mean(S[j][f"{prefix}|{i}"]["rating"] for i in range(n))
                                              for j in JUDGES})


# ---------------------------------------------------------------- auto
def auto():
    import phase22e as E
    from common import load_model
    screen = V.jload(os.path.join(V.OUT, "phase22v2_gateA_screen.json"))
    r1 = V.jload(os.path.join(V.OUT, "phase22v2_gateA_rescore.json"))
    model, tok = load_model(V.SUBJECT)
    model.eval()
    det = C19.Detector()
    N = V.N_SCREEN
    trunc = lambda ids: [tok.decode(x[:NLL_TOKENS], skip_special_tokens=True) for x in ids]
    base = V.jload(os.path.join(V.SDIR, "base.json"))
    out, refs = {}, {}
    for k in GATEA:
        lang = V.is_lang(k)
        S = V.jload(os.path.join(V.SDIR, f"{k}.json"))
        P = V.jload(V.tpath(k))["m4"]
        old = screen["vectors"][k]
        ref = dict(rel=judged("rel", f"instr:{k}", 64)["mean"], nll=E.nll_median(model, tok, P), n_texts=len(P),
                   flu=judged("flu", f"instr:{k}", 64)["mean"])
        r = dict(rel=judged("rel", k, N), flu=judged("flu", k, N)["mean"],
                 nll96=E.nll_median(model, tok, trunc(S["ids"])), nll_full=old["nll"])
        r["rel_gap"] = r["rel"]["mean"] - ref["rel"]
        r["relevance_ok"] = r["rel"]["mean"] >= ref["rel"] - REL_MARGIN
        r["nll_gap"] = r["nll96"] - ref["nll"]
        r["nll_ok"] = r["nll96"] <= ref["nll"] + NLL_MARGIN
        coh = [r["nll_ok"]]
        if lang:
            name = k.replace("p22_", "")
            ref["lingua"] = lingua_conf(det, name, P)
            r["lingua"] = lingua_conf(det, name, S["texts"])
            r["lingua_ok"] = r["lingua"] >= ref["lingua"] - LINGUA_MARGIN
            coh.append(r["lingua_ok"])
            if name in SCRIPT_LANGS:
                ref["script"] = script_purity(name, P)
                r["script"] = script_purity(name, S["texts"])
                r["script_ok"] = r["script"] >= SCRIPT_MIN and r["script"] >= ref["script"] - SCRIPT_MARGIN
                coh.append(r["script_ok"])
        r["coherence_ok"] = all(coh)
        mem_ok = r1["vectors"][k]["memorisation_tokens"] <= V.MEM_MAX if k == "japanese" else old["memorisation_ok"]
        checks = dict(purity_ok=old["purity_ok"], coherence_ok=r["coherence_ok"], nondeg=old["nondeg"],
                      relevance_ok=r["relevance_ok"], memorisation_ok=mem_ok)
        if not lang:
            checks["specificity_ok"] = old["specificity_ok"]
        r.update(checks=checks, failed=[c for c, v in checks.items() if not v], purity=old["present"])
        r["auto_pass"] = not r["failed"]
        r["failed_gateA"], r["failed_rescore1"] = old["failed"], r1["vectors"][k]["failed_new"]
        out[k], refs[k] = r, ref
        V.log(f"auto {k}: rel {r['rel']['mean']:.2f} vs ref {ref['rel']:.2f} | nll96 {r['nll96']:.2f} vs ref "
              f"{ref['nll']:.2f} | {('lingua %.2f/%.2f ' % (r['lingua'], ref['lingua'])) if lang else ''}"
              f"{('script %.2f/%.2f ' % (r['script'], ref['script'])) if 'script' in r else ''}-> "
              f"{'AUTO-PASS' if r['auto_pass'] else r['failed']}")
    ctx = dict(base=dict(rel=judged("rel", "base", N)["mean"], flu=judged("flu", "base", N)["mean"],
                         nll96=E.nll_median(model, tok, trunc(base["ids"])), nll_full=screen["base_nll"]),
               controls={c: dict(rel=judged("rel", c, N)["mean"], flu=judged("flu", c, N)["mean"]) for c in CTRLS})
    R = dict(note="post-hoc comparison under amendment 2; changes no gate A verdict (gate A replication stays failed)",
             vectors=out, context=ctx,
             config=dict(rel_margin=REL_MARGIN, nll_margin=NLL_MARGIN, nll_tokens=NLL_TOKENS,
                         lingua_margin=LINGUA_MARGIN, script_min=SCRIPT_MIN, script_margin=SCRIPT_MARGIN,
                         judges=list(JUDGES), axbench_commit="41c8332543e5a631f9a8c0a9df38799893ace758"))
    V.jdump(R, AUTO)
    allrefs = V.jload(REFS) if os.path.exists(REFS) else {}
    allrefs.update({k: dict(v, source="64 M4 positives (Qwen2.5-14B, plain instruction, 96 tokens, m4 prompts)",
                            judges=list(JUDGES)) for k, v in refs.items()})
    V.jdump(allrefs, REFS)
    V.push([AUTO, REFS, os.path.abspath(__file__)], "amendment 2 §1 references and gate A re-score 2 automatic "
           f"checks (post-hoc): {sum(r['auto_pass'] for r in out.values())}/16 pass every automatic check")


def read_idx(k):
    return sorted(random.Random(f"read2|{k}").sample(range(READ_FROM, V.N_SCREEN), READ_N))


# ---------------------------------------------------------------- instr
def instr():
    from common import load_model
    A = V.jload(AUTO)
    todo = [k for k, r in A["vectors"].items() if r["auto_pass"] and not os.path.exists(os.path.join(IDIR, f"{k}.json"))]
    if not todo:
        return
    os.makedirs(IDIR, exist_ok=True)
    m, t = load_model(V.WRITER)
    screen = V.prompts("screen")
    for k in todo:
        idx = read_idx(k)
        ys = V.gen(m, t, [screen[i] for i in idx], V.CANDS[k]["instruction"], READ_TOKENS, READ_SEED)
        V.jdump(dict(key=k, idx=idx, texts=ys, writer=V.WRITER, seed=READ_SEED, tokens=READ_TOKENS), os.path.join(IDIR, f"{k}.json"))
        V.log(f"instr {k}: {idx}")
    V.push([IDIR], f"amendment 2 item 42: 14B instructed reading replies ({len(todo)} vectors)")


# ---------------------------------------------------------------- sheet
def sheet():
    A = V.jload(AUTO)
    screen = V.prompts("screen")
    key, lines = {}, []
    for k, r in A["vectors"].items():
        if not r["auto_pass"]:
            continue
        I = V.jload(os.path.join(IDIR, f"{k}.json"))
        S = V.jload(os.path.join(V.SDIR, f"{k}.json"))["texts"]
        pairs = list(zip(I["idx"], I["texts"]))
        random.Random(f"read2|{k}|order").shuffle(pairs)
        lines.append(f"\n######## {k}  ({(V.CANDS[k]['desc'] or V.CANDS[k]['behaviour'])[:120]})")
        key[k] = {}
        for n, (i, it) in enumerate(pairs):
            steered_first = random.Random(f"read2|{k}|{i}").random() < 0.5
            a, b = (S[i], it) if steered_first else (it, S[i])
            key[k][f"{n}"] = dict(idx=i, A="steered" if steered_first else "instructed",
                                  B="instructed" if steered_first else "steered")
            lines += [f"--- pair {n}  [user] {screen[i].strip()[:400]!r}", f"  [A] {a!r}", f"  [B] {b!r}"]
    V.jdump(key, KEY)
    print("\n".join(lines))


# ---------------------------------------------------------------- unblind
def unblind():
    A, key, rd = V.jload(AUTO), V.jload(KEY), V.jload(READING)
    out = {}
    for k, r in A["vectors"].items():
        if not r["auto_pass"]:
            continue
        cnt = {c: dict(present=0, broken=0, addresses=dict(yes=0, partly=0, no=0)) for c in ("steered", "instructed")}
        for n, kk in key[k].items():
            for lab in ("A", "B"):
                v, c = rd[k][n][lab], kk[lab]
                cnt[c]["present"] += v["present"] == "yes"
                cnt[c]["broken"] += v["broken"] == "yes"
                cnt[c]["addresses"][v["addresses"]] += 1
        diff = cnt["steered"]["broken"] - cnt["instructed"]["broken"]
        out[k] = dict(counts=cnt, broken_diff=diff, verdict="reject" if diff >= BROKEN_MARGIN else "confirm",
                      notes=rd[k].get("note", ""))
    R = dict(A, reading=out, reader="Claude, blind to condition within each pair (item 43 limits apply)",
             full_pass=[k for k in out if out[k]["verdict"] == "confirm"])
    V.jdump(R, FINAL)
    for k, v in out.items():
        print(k, v["verdict"], v["broken_diff"], json.dumps(v["counts"]))


if __name__ == "__main__":
    {"auto": auto, "instr": instr, "sheet": sheet, "unblind": unblind}[sys.argv[1]]()
