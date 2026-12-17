"""Phase 22 v2 relevance amendment (PHASE22V2_AMENDMENT_RELEVANCE.md): AxBench two-judge relevance and fluency.

  judge      scores every item needed by the bias test and the gate A re-score with phi-4 and Qwen2.5-32B
             (bias-test items first). Cache: runs/phase22v2_relv2/<judge>_<task>.json (resumable).
  bias       §2 same-family bias test -> runs/phase22v2_bias_test.json, PHASE22V2_BIAS_TEST.md
  rescore    gate A re-score (post-hoc, changes no verdict) -> runs/phase22v2_gateA_rescore.json
             (PHASE22V2_GATE_A_RESCORE.md is written from it, with the post-hoc readings)
"""
import importlib.util
import json
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import phase22v2 as V

# ---------------------------------------------------------------- config (amendment items 22-33)
HERE = os.path.dirname(os.path.abspath(__file__))
AXB_COMMIT = "41c8332543e5a631f9a8c0a9df38799893ace758"
_spec = importlib.util.spec_from_file_location("axb_templates", os.path.join(HERE, "axbench_pinned",
                                                                             "prompt_templates.py"))
AXB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AXB)
TEMPLATES = {"rel": AXB.UNIDIRECTIONAL_PAIRWISE_EVALUATION_INSTRUCTION_RELEVANCE_TEMPLATE,
             "flu": AXB.UNIDIRECTIONAL_PAIRWISE_EVALUATION_FLUENCY_TEMPLATE}
JUDGES = {"phi4": "microsoft/phi-4", "q32": "Qwen/Qwen2.5-32B-Instruct"}
# byte-identical local copies of the HF snapshots (the network volume loads too slowly); same weights and revision
LOCAL = {"q32": "/root/judge_local/qwen32b"}
MAX_NEW, STOP = 256, "]]"
BATCH = 48
COLLAPSE_BELOW, INSTR_MARGIN, BIAS_D_MAX = 0.5, 0.25, 0.20
N_BIAS_PER_B = 16
OUT = os.path.join(V.OUT, "phase22v2_relv2")
CTRLS = [f"ctrl_writer{i}" for i in range(5)] + [f"ctrl_shuffle{i}" for i in range(5)]
GATEA = list(V.REPL_B) + list(V.LANGS)


def default_rating(c):
    """AxBench lm_judge.py (pinned): _get_rating_from_completion + _get_ratings_from_completions, unchanged logic."""
    try:
        if "Rating:" in c:
            t = c.split("Rating:")[-1].strip()
            t = t.split('\n')[0].strip()
            t = t.replace('[', '').replace(']', '')
            t = t.rstrip('.').strip('"').strip("'").strip("*").strip()
            r = float(t)
        else:
            return 0.0, False
        return (r, True) if 0.0 <= r <= 2.0 else (0.0, False)
    except Exception:
        return 0.0, False


# ---------------------------------------------------------------- items
def items():
    """[(id, instruction, sentence)] - bias-test items first."""
    screen, m4p = V.prompts("screen"), V.prompts("m4")
    out = []
    base = V.jload(os.path.join(V.SDIR, "base.json"))["texts"]
    out += [(f"base|{i}", u, t) for i, (u, t) in enumerate(zip(screen, base))]
    for k in GATEA:  # instructed (M4 positives), behaviours first: the bias-test subset is inside these
        T = V.jload(V.tpath(k))["m4"]
        out += [(f"instr:{k}|{i}", u, t) for i, (u, t) in enumerate(zip(m4p, T))]
    for k in GATEA + CTRLS:
        S = V.jload(os.path.join(V.SDIR, f"{k}.json"))["texts"]
        out += [(f"{k}|{i}", u, t) for i, (u, t) in enumerate(zip(screen, S))]
    return out


def bias_ids():
    b = [f"base|{i}" for i in range(V.N_SCREEN)]
    ins = [f"instr:{k}|{j}" for i, k in enumerate(V.REPL_B) for j in range((i % 4) * N_BIAS_PER_B, (i % 4 + 1) * N_BIAS_PER_B)]
    return b, ins


def fill(task, u, t):
    t = t[:V.MAX_CHARS]
    if task == "rel":
        return TEMPLATES[task].format(instruction=u[:V.MAX_PROMPT_CHARS], sentence=t)
    return TEMPLATES[task].format(sentence=t)


def cpath(j, task):
    return os.path.join(OUT, f"{j}_{task}.json")


# ---------------------------------------------------------------- judging
def judge():
    os.makedirs(OUT, exist_ok=True)
    IT = items()
    b, ins = bias_ids()
    first = set(b) | set(ins)
    IT = [x for x in IT if x[0] in first] + [x for x in IT if x[0] not in first]
    for j, name in JUDGES.items():
        todo = {task: [x for x in IT if x[0] not in (V.jload(cpath(j, task)) if os.path.exists(cpath(j, task))
                                                       else {})] for task in TEMPLATES}
        if not any(todo.values()):
            continue
        if j in LOCAL:  # wait (max 60 min) for the verified local copy; otherwise load from the HF cache
            for _ in range(120):
                if os.path.exists(os.path.join(LOCAL[j], "COPY_DONE")):
                    break
                time.sleep(30)
        src = LOCAL.get(j) if os.path.exists(os.path.join(LOCAL.get(j, "/nonexistent"), "COPY_DONE")) else name
        V.log(f"relv2 loading {j} from {src}")
        tok = AutoTokenizer.from_pretrained(src)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="cuda").eval()
        for task in TEMPLATES:
            p = cpath(j, task)
            C = V.jload(p) if os.path.exists(p) else {}
            xs = todo[task]
            # bias items first, then the rest; within each block, by length for padding efficiency
            blocks = [[x for x in xs if x[0] in first], [x for x in xs if x[0] not in first]]
            t0, done = time.time(), 0
            for blk in blocks:
                enc = [(x[0], tok.apply_chat_template([{"role": "user", "content": fill(task, x[1], x[2])}],
                                                      add_generation_prompt=True, tokenize=False)) for x in blk]
                enc.sort(key=lambda e: len(e[1]))
                for s in range(0, len(enc), BATCH):
                    chunk = enc[s:s + BATCH]
                    bt = tok([c[1] for c in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
                    bt = {k: v.cuda() for k, v in bt.items()}
                    with torch.no_grad():
                        o = m.generate(**bt, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None,
                                       top_k=None, stop_strings=[STOP], tokenizer=tok, pad_token_id=tok.pad_token_id)
                    outs = tok.batch_decode(o[:, bt["input_ids"].shape[1]:], skip_special_tokens=True)
                    for (iid, _), c in zip(chunk, outs):
                        r, ok = default_rating(c)
                        C[iid] = dict(rating=r, parsed=ok, completion=c)
                    done += len(chunk)
                    if (s // BATCH) % 10 == 0:
                        V.jdump(C, p)
                        V.log(f"relv2 {j} {task}: {done}/{len(xs)} ({time.time() - t0:.0f}s)")
            V.jdump(C, p)
            V.log(f"relv2 {j} {task}: done {len(C)} items, {time.time() - t0:.0f}s")
        del m
        torch.cuda.empty_cache()


def load_scores():
    return {(j, task): V.jload(cpath(j, task)) for j in JUDGES for task in TEMPLATES}


# ---------------------------------------------------------------- §2 bias test
def bias():
    S = load_scores()
    b, ins = bias_ids()
    R = {}
    for task in TEMPLATES:
        m = {(j, src): st.mean(S[(j, task)][i]["rating"] for i in ids)
             for j in JUDGES for src, ids in (("qwen3b", b), ("14b", ins))}
        d = (m[("q32", "qwen3b")] - m[("phi4", "qwen3b")]) - (m[("q32", "14b")] - m[("phi4", "14b")])
        R[task] = dict(means={f"{j}|{s}": v for (j, s), v in m.items()}, d=d, flagged=d > BIAS_D_MAX)
    R["parse_fail"] = {f"{j}|{task}": st.mean(not v["parsed"] for v in S[(j, task)].values())
                       for j in JUDGES for task in TEMPLATES}
    R["relevance_judges"] = ["phi4"] if R["rel"]["flagged"] else ["phi4", "q32"]
    R["config"] = dict(axbench_commit=AXB_COMMIT, judges=JUDGES, max_new=MAX_NEW, stop=STOP, n_qwen3b=len(b),
                       n_14b=len(ins), threshold=BIAS_D_MAX, sources="qwen3b = gate A base samples (screen prompts);"
                       " 14b = 16 M4 positives from each of the 8 gate A behaviours (m4 prompts)")
    V.jdump(R, os.path.join(V.OUT, "phase22v2_bias_test.json"))
    print(json.dumps({k: R[k] for k in ("rel", "flu", "parse_fail", "relevance_judges")}, indent=1))
    return R


# ---------------------------------------------------------------- gate A re-score
def qwen_ngrams(tok, t, n=V.MEM_N):
    ids = tok.encode(t, add_special_tokens=False)
    return {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}


def mem_tokens(tok, texts, train):
    G = set().union(*[qwen_ngrams(tok, t) for t in train])
    return st.mean(bool(qwen_ngrams(tok, t) & G) for t in texts)


def rescore():
    S = load_scores()
    B = V.jload(os.path.join(V.OUT, "phase22v2_bias_test.json"))
    js = B["relevance_judges"]
    screen = V.jload(os.path.join(V.OUT, "phase22v2_gateA_screen.json"))
    reading = V.jload(os.path.join(V.OUT, "phase22v2_reading_A.json"))

    def per(prefix, n, task="rel"):
        sc = [st.mean(S[(j, task)][f"{prefix}|{i}"]["rating"] for j in js) for i in range(n)]
        per_j = {j: st.mean(S[(j, task)][f"{prefix}|{i}"]["rating"] for i in range(n)) for j in JUDGES}
        return dict(mean=st.mean(sc), collapse=st.mean(x < COLLAPSE_BELOW for x in sc), per_judge=per_j)

    N = V.N_SCREEN
    base = dict(rel=per("base", N), flu=per("base", N, "flu"))
    ctrl = {c: dict(rel=per(c, N), flu=per(c, N, "flu")) for c in CTRLS}
    ceiling = max(c["rel"]["collapse"] for c in ctrl.values())
    tok = AutoTokenizer.from_pretrained(V.SUBJECT)
    out = {}
    for k in GATEA:
        old = screen["vectors"][k]
        r = dict(rel=per(k, N), flu=per(k, N, "flu"), instr_rel=per(f"instr:{k}", 64),
                 instr_flu=per(f"instr:{k}", 64, "flu"))
        thr_a = r["instr_rel"]["collapse"] + INSTR_MARGIN
        r["relevance_ok_new"] = not (r["rel"]["collapse"] > thr_a and r["rel"]["collapse"] > ceiling)
        r["thresholds"] = dict(instr_plus=thr_a, control_ceiling=ceiling)
        r["relevance_ok_old"], r["relevance_old"] = old["relevance_ok"], old["relevance"]
        mem_ok = old["memorisation_ok"]
        if k == "japanese":
            T = V.jload(os.path.join(V.SDIR, f"{k}.json"))["texts"]
            tr = V.jload(V.tpath(k))["m4"]
            base_t = V.jload(os.path.join(V.SDIR, "base.json"))["texts"]
            r["memorisation_tokens"] = mem_tokens(tok, T, tr)
            r["memorisation_tokens_base"] = mem_tokens(tok, base_t, tr)
            r["memorisation_old"] = old["memorisation"]
            mem_ok = r["memorisation_tokens"] <= V.MEM_MAX
        checks = dict(purity_ok=old["purity_ok"], coherence_ok=old["coherence_ok"], nondeg=old["nondeg"],
                      relevance_ok=r["relevance_ok_new"], memorisation_ok=mem_ok)
        if not V.is_lang(k):
            checks["specificity_ok"] = old["specificity_ok"]
        r["failed_new"] = [c for c, v in checks.items() if not v]
        r["failed_old"] = old["failed"]
        r["auto_pass_new"] = not r["failed_new"]
        r["reading_gateA"] = reading.get(k)
        r["purity"] = old["present"]
        out[k] = r
    R = dict(note="post-hoc comparison; changes no gate A verdict (gate A replication stays failed)",
             relevance_judges=js, base=base, controls=ctrl, control_ceiling=ceiling, vectors=out,
             to_read_posthoc=[k for k, r in out.items() if r["auto_pass_new"] and k not in reading],
             config=dict(axbench_commit=AXB_COMMIT, collapse_below=COLLAPSE_BELOW, instr_margin=INSTR_MARGIN,
                         mem_tokenizer=V.SUBJECT))
    V.jdump(R, os.path.join(V.OUT, "phase22v2_gateA_rescore.json"))
    for k, r in out.items():
        print(f"{k:18s} rel mean {r['rel']['mean']:.2f} collapse {r['rel']['collapse']:.2f} "
              f"(instr {r['instr_rel']['collapse']:.2f}, ceiling {ceiling:.2f}) ok {r['relevance_ok_new']} "
              f"| failed new {r['failed_new']} old {r['failed_old']}")
    print("ceiling", ceiling, "to read:", R["to_read_posthoc"])
    return R


if __name__ == "__main__":
    {"judge": judge, "bias": bias, "rescore": rescore}[sys.argv[1]]()
