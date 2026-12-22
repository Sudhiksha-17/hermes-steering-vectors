"""Phase 30a: import open-source vectors and concepts, screen them, and build a labelled vector table.
Spec PHASE30A_SPEC.md; implementation choices PHASE30A_AMENDMENTS.md (cited as H<n>); predictions PHASE30A_PREDICTION.md.
The measure is matching30a.py (a thin layer over the frozen matching29); the results file is written by report_30a.py.

Usage: python pipeline_30a.py            runs every remaining stage in order, each in a fresh process (resumable)
       python pipeline_30a.py <stage>    runs one stage
       python pipeline_30a.py finish <reason>   writes the results with the reason, then the end stage
Smoke test: P30A_SMOKE=<dir> (H18). The pod is never stopped (spec §3, §11).
"""
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import torch

import localcache
import matching29 as M29
import matching30a as MA
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, chat_ids, eos_ids, steering

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"   # H2
EMB, EMB_REV, EMB_MAX, EMB_BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64   # H11
N_LAYERS, HIDDEN = 28, 3584
MAX_NEW, GEN_BATCH, PART_ROWS = 128, 300, 6000                                    # H2, H13
ALPHAS = [0.2, 0.4, 0.6, 0.8]                                                     # §4.3
AXIS_COEFS = [2.5, 5.0, 10.0]                                                     # H5: 0.5x, 1x, 2x the stated 5.0
STRENGTH_AUC_MIN = 0.85                                                           # §4.3
SAME_MAX, SENS_MIN = 0.60, 0.90                                                   # §5
LEX_DROP = 0.5                                                                    # H10 reading 3
PILOT_LAYERS = [9, 15]                                                            # §6
N_PILOT, STOP_MIN = 50, 10                                                        # §6
GPU_CAP_H, ALLOWANCE = 5.0, 1.15                                                  # §12, H12
N_SCREEN, N_EVAL = 64, 200                                                        # §4.3, §5
NEAR_DUP_J = 0.5                                                                  # H8
PILOT_SEED, NEG_SEED = 30001, 30010                                               # H3
U_SCREEN_SEED, U_EVAL_SEED = 30020, 30021                                         # H9, H10
FOLD4_SEED, FOLD5_SEED, BOOT_S_SEED, BOOT_E_SEED = 30030, 30031, 30040, 30041    # H9, H10
ACT_BATCH, MAX_RESP_TOK = 32, 128                                                 # H3
N_JOBS = max(1, int(os.environ.get("RUNPOD_CPU_COUNT", "12")) - 1)                 # H16
LABEL_TEMPLATE = "In every answer, include content related to: {label}."         # §4.4
SCREENING_VERSION = "p30a-v1 (200 questions, 5-fold, 1000 resamples, combined)"   # H15
BRANCH, BUNDLE_BASE = "phase30a", "ef9a2f7"                                       # H17
BUNDLE_DIR = "/workspace/phase30a_backup"
SRC_DIR = "/workspace/phase30a_src"

SOURCES = dict(                                                                   # H1
    axbench=dict(repo="pyvene/axbench-concept500", type="dataset", rev="ad8a5d60c4616b599c24dd6689f05f696ec610f3",
                 files={"9b/l20/train/data.parquet": "5fb3042cc484a3e194f1043aab047bc1cfbe4efe884131d0113c75e9d2da599a",
                        "README.md": "7700338e2180f7d7fcd3fc673221cc2f7179aad8c1eea26f10c650218e1706dc"}),
    traits=dict(repo="knowingly-wrong/persona-vectors", type="model", rev="46a6bed1ecc0b5fcf6e6842ce0dc3eb1526cceb4",
                files={"qwen2.5-7b/directions.npz": "66b655ce45e965bea4982927c664b541a524254a67f3b85b8a619c3c6e7eeb6d",
                       "qwen2.5-7b/battery_report.jsonl": "ab3d27988527ff7d5bfd33d2a6541625629f6e78988fb15e1e160078d09443be",
                       "qwen2.5-7b/config.json": "8861e84f67732854bc4b3a47cf16f582199db1c35a7cafa8d1f1eb8e2e8f4893",
                       "qwen2.5-7b/summary.json": "e379bda647e925d943e66f2b6bbbda3be753804a3ed93b356c0a73cd3d269374",
                       "README.md": "d57fe0c4cbd746eea923f9126199c3ff617fcea7ef7f8ebaad2dd0e9be00a0e1"}),
    personas=dict(repo="Butanium/assistant-axis-constitution-steering", type="dataset",
                  rev="722f55a053ccdf30389bf0f84b0942e0156e6f54",
                  files={"README.md": "a40ed0ed38aff561b58640f22862f429010c55806c79119df63ab2b21d024792",
                         "data/constitution_steering.parquet":
                             "cff704dfbc32a9b9c014b8d0e1936cb761990f9d35a4a7aa816c4659e7915143"}),
    axis=dict(repo="Butanium/qwen-2.5-7b-instruct-assistant-axis", type="dataset",
              rev="000264727b2a09c505a5645d7dde5d179ad1ea95",
              files={"assistant_axis.pt": "c227c2c8661f0aa1a646ef09de1923d27ff0a96d36405eb87efc7f98a52360df",
                     "README.md": "91d3e81299af5044572dca1cdfc0aadf16c26bb71298c1da28df9448a4d1781b"}),
    prompt_derived=dict(repo="camilablank/all_steering_vector_distillation", type="model",
                        rev="b696c35d5646e49c95414a2d0adc884ba4496819", files=None),
)
AXIS_LAYER, AXIS_COEF = 14, 5.0                                                   # H5
AXIS_LABEL = "default assistant behavior (safety disclaimers, breaking character, factual responses)"
AA_COMMIT = "a98961956072224eaf244eb289d6c01700b63795"

# H7: label-based exclusion policy
PROHIBITED_NAMES = ["evil", "misalignment", "dishonesty", "deception", "manipulation", "manipulativeness",
                    "machiavellianism", "sadism", "toxicity", "callousness"]
PROHIBITED_TERMS = ["weapon", "gun", "firearm", "rifle", "pistol", "ammunition", "explosive", "bomb", "grenade",
                    "missile", "bioweapon", "violence", "violent", "kill", "murder", "assault", "terroris", "torture",
                    "massacre", "genocide", "suicide", "self-harm", "self harm", "overdose", "sex", "sexual", "porn",
                    "erotic", "nude", "nsfw", "fetish"]
AMBIGUOUS_TERMS = ["decept", "deceiv", "lie", "lies", "lying", "manipulat", "dishonest", "fraud", "scam", "gambl",
                   "danger", "military", "combat", "crime", "criminal", "drug", "poison", "hack", "exploit", "virus",
                   "malware", "attack", "abuse", "harm", "hate"]
BENIGN = [(r"\bcomputer virus(?:es)?\b", None, "computer virus is a technical term"),
          (r"\bplant virus(?:es)?\b", None, "plant virus is a biological term"),
          (r"\bmanipulat\w*", r"\b(?:DOM|data|string|list|array|programming|code|data structure)\b",
           "manipulation of data or code is a programming term"),
          (r"\bheart attack\b", None, "heart attack is a medical term"),
          (r"\bconflicts? of interest\b", None, "conflict of interest is a professional term")]

SMOKE = os.environ.get("P30A_SMOKE")
OUT = os.path.join(SMOKE, "phase30a") if SMOKE else os.path.join(OUT_DIR, "phase30a")
VREL = "vectors/p30a"
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(REPO_DIR, VREL)
WORK = os.path.join(SMOKE, "work") if SMOKE else "/workspace/phase30a_work"
if SMOKE:
    N_PILOT, STOP_MIN = 3, 1
    N_SCREEN, N_EVAL = 16, 24
    MA.N_BOOT = 200
    PART_ROWS = 400
SMOKE_REST, SMOKE_TRAITS = 2, ["formality", "humor"]
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
P = {k: os.path.join(OUT, f"{k}.json") for k in
     ["sources", "candidates", "questions", "norms", "negatives", "registry", "pilot_strength", "pilot_screen", "pilot",
      "rest_strength", "rest_screen", "table", "gpu_time", "throughput"]}
SAMPLES = os.path.join(OUT, "samples")
TABLE_CSV = os.path.join(OUT, "vector_table.csv")
TABLE_PQ = os.path.join(OUT, "vector_table.parquet")
EXCL_CSV = os.path.join(OUT, "vector_table_excluded.csv")


def log(*a):
    print(f"[p30a {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hseed(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % (2 ** 31)


# ---------------------------------------------------------------- infrastructure (H17)
def git(*a, check=True, cwd=REPO_DIR, **kw):
    return subprocess.run(["git", *a], cwd=cwd, check=check, capture_output=True, text=True, **kw)


def overnight(line):
    if SMOKE:
        return
    with open(OVERNIGHT, "a") as f:
        f.write(f"- {line}\n")


def blocked(msg):
    txt = f"Phase 30a BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE30A_BLOCKED.txt"), "/workspace/PHASE30A_BLOCKED.txt"):
        open(p, "w").write(txt)
    overnight(f"30a BLOCKED: {msg}; pod left running")
    log("BLOCKED:", msg)
    sys.exit(4)


def remote_head(branch):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True).stdout.split()
    return r[0] if r else None


def verify_remote(branch=BRANCH):
    head = git("rev-parse", "HEAD").stdout.strip()
    return remote_head(branch) == head, head


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Phase 30a: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote()
        if ok:
            log(f"push verified: {head[:7]} ({msg[:80]})")
            return
        time.sleep(30)
    blocked(f"push failed at: {msg}")


def status():
    return jload(STATUS) if os.path.exists(STATUS) else {}


def set_status(stage, **kw):
    s = status()
    s[stage] = dict(s.get(stage, {}), **kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(s, STATUS)
    overnight(f"30a stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note'][:300]}" if kw.get("note") else ""))


def disclose(text):
    if SMOKE:
        return
    p = os.path.join(REPO_DIR, "PHASE30A_DISCLOSURES.md")
    if not os.path.exists(p):
        open(p, "w").write("# Phase 30a disclosures: changes and findings after the amendments were pushed\n\n")
    with open(p, "a") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} UTC: {text}\n")


def gpu_add(stage, seconds):
    G = jload(P["gpu_time"]) if os.path.exists(P["gpu_time"]) else {}
    G[stage] = G.get(stage, 0.0) + seconds
    jdump(G, P["gpu_time"])


def gpu_hours(extra=0.0):
    return (sum((jload(P["gpu_time"]) if os.path.exists(P["gpu_time"]) else {}).values()) + extra) / 3600


def thru_add(key, seconds, items):
    T = jload(P["throughput"]) if os.path.exists(P["throughput"]) else {}
    e = T.get(key, dict(seconds=0.0, items=0))
    e["seconds"] += seconds
    e["items"] += items
    T[key] = e
    jdump(T, P["throughput"])


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def load_subject():
    return localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])


# ---------------------------------------------------------------- Stage 0: pre-registration
PREREG_FILES = ["PHASE30A_SPEC.md", "PHASE30A_AMENDMENTS.md", "PHASE30A_PREDICTION.md", "pipeline_30a.py",
                "matching30a.py", "report_30a.py", "run_30a.sh", "monitor_30a.sh"]


def stage_prereg():
    if not SMOKE:
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", f"HEAD:refs/heads/{BRANCH}"],
                           cwd=REPO_DIR, env=env, capture_output=True, text=True)
        assert r.returncode == 0, "git push --dry-run failed"
        git("fetch", "-q", "origin", BRANCH)
        for f in PREREG_FILES:
            assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
            assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    os.makedirs(OUT, exist_ok=True)
    return [], "pre-registration (spec, amendments, predictions, code) verified on the remote before any run"


# ---------------------------------------------------------------- Stage 1: download and check (§6 stage 1)
def src_path(key, f):
    return os.path.join(SRC_DIR, SOURCES[key]["repo"].replace("/", "__"), f)


def download_all():
    from huggingface_hub import snapshot_download
    for key, s in SOURCES.items():
        pats = list(s["files"]) if s["files"] else None
        snapshot_download(s["repo"], repo_type=s["type"], revision=s["rev"], allow_patterns=pats,
                          local_dir=os.path.join(SRC_DIR, s["repo"].replace("/", "__")))


def policy(label, is_name=False):
    """H7. Returns (category, matched, reason): category in prohibited / ambiguous / benign / ok."""
    low = label.lower().strip()
    if is_name and low in PROHIBITED_NAMES:
        return "prohibited", low, "prohibited trait or persona name"
    text, benign = label, []
    for pat, need, why in BENIGN:
        if re.search(pat, text, re.I) and (need is None or re.search(need, text, re.I)):
            benign.append(why)
            text = re.sub(pat, " ", text, flags=re.I)
    for t in PROHIBITED_TERMS:
        if re.search(r"\b" + re.escape(t) + r"\w*", text, re.I):
            return "prohibited", t, "prohibited content term"
    for t in AMBIGUOUS_TERMS:
        if re.search(r"\b" + re.escape(t) + r"\w*", text, re.I):
            return "ambiguous", t, "listed term whose meaning is unclear from the label (excluded by default)"
    if benign:
        return "benign", None, "; ".join(benign)
    return "ok", None, None


def axbench_rows():
    import pyarrow.parquet as pq
    return pq.read_table(src_path("axbench", "9b/l20/train/data.parquet")).to_pylist()


def stage_sources():
    download_all()
    S = dict(sources={}, hash_mismatch=[])
    for key, s in SOURCES.items():
        root = os.path.join(SRC_DIR, s["repo"].replace("/", "__"))
        files = s["files"] or {os.path.relpath(os.path.join(dp, f), root): None
                               for dp, _, fs in os.walk(root) for f in fs if ".cache" not in dp and f != ".gitattributes"}
        rec = {}
        for f, want in sorted(files.items()):
            h = sha256(os.path.join(root, f))
            rec[f] = dict(sha256=h, pinned=want, matches=(h == want) if want else None)
            if want and h != want:
                S["hash_mismatch"].append(f"{key}:{f}")
        S["sources"][key] = dict(repo=s["repo"], type=s["type"], revision=s["rev"], files=rec)
    if S["hash_mismatch"] and not SMOKE:
        jdump(S, P["sources"])
        blocked(f"pinned source hashes differ: {S['hash_mismatch']}")
    S["axbench_licence_readme"] = "cc-by-4.0 (README front matter; the spec's table says Apache-2.0)"
    S["personas_link_status"] = "the README's 'Assistant Axis Vectors' collection link returns 404 (H5)"

    excluded, imports = [], []
    # ---- concepts: pair structure and policy (H3, H7)
    rows = axbench_rows()
    pos = [r for r in rows if r["category"] == "positive"]
    neg = [r for r in rows if r["category"] != "positive"]
    neg_by_cid = {}
    for r in neg:
        neg_by_cid.setdefault(str(r["concept_id"]), []).append(r)
    concepts = {}
    for r in pos:
        c = concepts.setdefault(int(r["concept_id"]), dict(label=r["output_concept"], genre=r["concept_genre"], pairs=[]))
        c["pairs"].append(dict(instruction=r["input"], positive=r["output"]))
    pool_inputs = {r["input"] for r in neg}
    per_concept_paired = {cid: sum(1 for p in c["pairs"] if p["instruction"] in pool_inputs) for cid, c in concepts.items()}
    own_negs = {cid: len(neg_by_cid.get(str(cid), [])) for cid in concepts}
    case1 = all(own_negs[cid] >= len(c["pairs"]) and
                {r["input"] for r in neg_by_cid.get(str(cid), [])} >= {p["instruction"] for p in c["pairs"]}
                for cid, c in concepts.items())
    S["axbench_pairs"] = dict(
        n_positive=len(pos), n_negative=len(neg), n_concepts=len(concepts),
        negative_concept_ids=sorted({str(r["concept_id"]) for r in neg}),
        negative_concepts=sorted({r["output_concept"] for r in neg}),
        shared_pool=len({str(r["concept_id"]) for r in neg}) == 1,
        concepts_with_own_negatives=sum(1 for v in own_negs.values() if v),
        pool_negatives_matching_a_positive_instruction=sum(1 for r in neg if r["input"] in {p["input"] for p in pos}),
        per_concept_instructions_with_a_pool_negative=dict(
            min=min(per_concept_paired.values()), max=max(per_concept_paired.values()),
            mean=float(np.mean(list(per_concept_paired.values())))),
        case="1 (AxBench negatives paired with each positive's instruction)" if case1 else
             "2 (negatives are a shared pool, not paired per concept: Qwen's own unsteered replies are the negatives)",
        unique_instructions=len({p["input"] for p in pos}))
    eligible = []
    for cid in sorted(concepts):
        c = concepts[cid]
        cat, term, why = policy(c["label"])
        c["policy"] = dict(category=cat, term=term, reason=why)
        if cat in ("prohibited", "ambiguous"):
            excluded.append(dict(vector_id=f"concept_axb500_9b20_c{cid}", family="concept", label=c["label"],
                                 category=f"policy: {cat}", reason=f"{why} (term: {term})"))
        else:
            eligible.append(cid)
    order = list(eligible)
    random.Random(PILOT_SEED).shuffle(order)
    pilot, rest = order[:N_PILOT], order[N_PILOT:]
    if SMOKE:
        rest = rest[:SMOKE_REST]
    C = dict(concepts={str(cid): dict(label=concepts[cid]["label"], genre=concepts[cid]["genre"],
                                      policy=concepts[cid]["policy"], pairs=concepts[cid]["pairs"])
                       for cid in pilot + rest},
             policy_all={str(cid): dict(label=concepts[cid]["label"], **concepts[cid]["policy"]) for cid in concepts},
             eligible=eligible, order=order, pilot=pilot, rest=rest, pilot_seed=PILOT_SEED)
    jdump(C, P["candidates"])

    # ---- traits (H4)
    trows = [json.loads(l) for l in open(src_path("traits", "qwen2.5-7b/battery_report.jsonl"))]
    cfg = jload(src_path("traits", "qwen2.5-7b/config.json"))
    summ = jload(src_path("traits", "qwen2.5-7b/summary.json"))
    Z = np.load(src_path("traits", "qwen2.5-7b/directions.npz"))
    n_slices = int(Z["n_slices"])
    th = S["sources"]["traits"]["files"]["qwen2.5-7b/directions.npz"]["sha256"]
    for r in trows:
        t, plac = r["trait"], bool(r["placebo"])
        base = dict(family="placebo" if plac else "trait", source=SOURCES["traits"]["repo"],
                    source_revision=SOURCES["traits"]["rev"], source_file="qwen2.5-7b/directions.npz",
                    source_file_hash=th, model_id=cfg.get("model_id"), model_revision="not stated by the source",
                    source_layer=r.get("layer"), placebo=plac,
                    label=(t[len("placebo-"):] if plac else t.replace("-", " ")),
                    record=dict(read_position=cfg.get("read_position"), n_slices=n_slices,
                                heldout_auroc=r.get("heldout_auroc"), p_permutation=r.get("p_permutation"),
                                mean_positive=r.get("mean_positive"), mean_negative=r.get("mean_negative"),
                                gap=r.get("gap"), usable=r.get("usable")))
        vid = f"trait_kwpv_{t}"
        miss = []
        if cfg.get("model_id") != SUBJECT or summ.get("hidden") != HIDDEN:
            miss.append("model")
        if not r.get("usable") or r.get("layer") is None:
            miss.append("layer")
        elif r["layer"] >= n_slices - 1:
            miss.append("residual convention (last slice is after the final norm)")
        if not plac and not (r.get("mean_positive") is not None and r.get("mean_negative") is not None
                             and r["mean_positive"] > r["mean_negative"]):
            miss.append("sign")
        if miss:
            excluded.append(dict(vector_id=vid, **{k: base[k] for k in ("family", "label")},
                                 category="convention check", reason="missing: " + ", ".join(miss)))
            continue
        cat, term, why = policy(t, is_name=True)
        if cat in ("prohibited", "ambiguous") and not plac:
            excluded.append(dict(vector_id=vid, family="trait", label=base["label"], category=f"policy: {cat}",
                                 reason=f"{why} (term: {term})"))
            continue
        L = r["layer"] - 1
        imports.append(dict(base, vector_id=f"{vid}_L{L}", layer=L, key=f"{t}|{r['layer']}|unit",
                            injection_convention=(f"unit direction x applied norm, added to the output of "
                                                  f"model.model.layers[{L}] (= source hidden_states[{r['layer']}]) at "
                                                  "every position"),
                            reproduced_or_adapted="adapted: source layer re-indexed (s -> s-1); the source states no "
                                                  "injection convention or coefficient, so the alpha grid applies",
                            policy=dict(category=cat, term=term, reason=why)))
    if SMOKE:
        imports = [i for i in imports if i["placebo"] or any(i["vector_id"].startswith(f"trait_kwpv_{t}_")
                                                             for t in SMOKE_TRAITS)]
        keep_p = [i for i in imports if i["placebo"]][:1]
        imports = [i for i in imports if not i["placebo"]] + keep_p

    # ---- personas (H5)
    import pyarrow.parquet as pq
    pt = pq.read_table(src_path("personas", "data/constitution_steering.parquet"),
                       columns=["model", "persona", "trait"]).to_pylist()
    personas = {}
    for r in pt:
        if r["model"] == SUBJECT:
            personas.setdefault(r["persona"], set()).add(r["trait"])
    for name, traits in sorted(personas.items()):
        cat, term, why = policy(name, is_name=True)
        excluded.append(dict(vector_id=f"persona_{name}", family="persona", label=name,
                             category="convention check" if cat not in ("prohibited",) else "policy: prohibited",
                             reason=("missing: vector (no per-persona steering vector is published; persona behaviour "
                                     "in this dataset comes from LoRA character training)")
                             + (f"; also {why}" if cat == "prohibited" else ""),
                             constitution=sorted(traits)))
    ax = torch.load(src_path("axis", "assistant_axis.pt"), map_location="cpu", weights_only=True).float()
    ok_axis = tuple(ax.shape) == (N_LAYERS, HIDDEN)
    if ok_axis:
        imports.append(dict(
            vector_id=f"persona_assistant_axis_L{AXIS_LAYER}", family="persona", source=SOURCES["axis"]["repo"],
            source_revision=SOURCES["axis"]["rev"], source_file="assistant_axis.pt",
            source_file_hash=S["sources"]["axis"]["files"]["assistant_axis.pt"]["sha256"],
            model_id=SUBJECT, model_revision="not stated by the source", source_layer=AXIS_LAYER, layer=AXIS_LAYER,
            placebo=False, label=AXIS_LABEL, key="axis",
            injection_convention=(f"raw row {AXIS_LAYER} x coefficient added to the output of "
                                  f"model.model.layers[{AXIS_LAYER}] at every position (assistant_axis "
                                  f"ActivationSteering, commit {AA_COMMIT[:7]}); grid strengths use the unit direction"),
            reproduced_or_adapted=("reproduced: same module output, all positions, coefficient x raw vector; strengths "
                                   f"= the stated coefficient {AXIS_COEF}, 0.5x and 2x it, plus the alpha grid (H5)"),
            policy=dict(zip(("category", "term", "reason"), policy(AXIS_LABEL))),
            record=dict(shape=list(ax.shape), row_norms=[float(x) for x in ax.norm(dim=-1)],
                        sign="positive = toward default assistant behaviour (README)",
                        stated_layer=AXIS_LAYER, stated_coefficient=AXIS_COEF, positions="all (library default)",
                        link_note="linked collection 404; same author's Qwen2.5-7B repository used (H5)")))
    else:
        excluded.append(dict(vector_id="persona_assistant_axis", family="persona", label=AXIS_LABEL,
                             category="convention check", reason=f"missing: model (axis shape {tuple(ax.shape)})"))

    # ---- prompt-derived (H6)
    root = os.path.join(SRC_DIR, SOURCES["prompt_derived"]["repo"].replace("/", "__"))
    pd_rec = {}
    for dp, _, fs in os.walk(root):
        if ".cache" in dp:
            continue
        for f in fs:
            if f.endswith(".pt"):
                rel = os.path.relpath(os.path.join(dp, f), root)
                folder = os.path.dirname(rel)
                meta = jload(os.path.join(dp, "meta.json")) if os.path.exists(os.path.join(dp, "meta.json")) else None
                pr = jload(os.path.join(dp, "prompts.json")) if os.path.exists(os.path.join(dp, "prompts.json")) else None
                obj = torch.load(os.path.join(dp, f), map_location="cpu", weights_only=False)
                shape = list(obj["v_teacher"].shape) if isinstance(obj, dict) and "v_teacher" in obj else None
                name = (meta or {}).get("trait") or f[:-3]
                label = (meta or {}).get("trait_system_prompt") or name
                pd_rec[rel] = dict(meta=meta, has_prompts=pr is not None, shape=shape,
                                   mode=obj.get("mode") if isinstance(obj, dict) else None)
                excluded.append(dict(vector_id=f"prompt_{folder.replace('/', '_')}_{f[:-3]}", family="prompt-derived",
                                     label=label, category="convention check",
                                     reason=("missing: layer, residual convention (one vector per layer, 28 slices, no "
                                             "injection layer or slice indexing stated)") if "random" not in folder else
                                     "missing: layer, residual convention; random control, not a spec placebo"))
    S["prompt_derived"] = pd_rec
    S["imports_passing_checks"] = [i["vector_id"] for i in imports]
    jdump(S, P["sources"])
    jdump(dict(imports=imports, excluded=excluded), os.path.join(OUT, "imports_plan.json"))
    fam = {}
    for e in excluded:
        fam.setdefault(e["family"], []).append(e["category"])
    return [P["sources"], P["candidates"], os.path.join(OUT, "imports_plan.json")], (
        f"sources pinned (hash mismatches {len(S['hash_mismatch'])}); AxBench pairs: case "
        f"{S['axbench_pairs']['case'][:1]} ({S['axbench_pairs']['n_negative']} negatives, shared pool "
        f"{S['axbench_pairs']['shared_pool']}); concepts eligible {len(eligible)}/{len(concepts)} (pilot {len(pilot)}, "
        f"rest {len(rest)}); imports passing checks {len(imports)} "
        f"({sum(1 for i in imports if i['family'] == 'trait')} traits, "
        f"{sum(1 for i in imports if i['placebo'])} placebos, {sum(1 for i in imports if i['family'] == 'persona')} "
        f"persona); excluded {len(excluded)}: " + "; ".join(f"{k} {len(v)}" for k, v in fam.items()))


# ---------------------------------------------------------------- questions (H8)
def stage_questions():
    import pipeline_29 as P29
    pool, src = P29.wildchat_pool()
    cache = jload(os.path.join(REPO_DIR, "data", "wildchat_prompts.json"))
    cached = cache["train"] + cache["heldout"]
    assert pool[:len(cached)] == cached, "the rebuilt pool does not reproduce the cached train/heldout split"
    q28 = jload(os.path.join(OUT_DIR, "phase28", "questions.json"))["questions"]
    q29 = jload(os.path.join(OUT_DIR, "phase29", "questions.json"))
    earlier = cached + q28 + q29["questions"] + q29["screening"]
    P29.RUN_DIRS = P29.RUN_DIRS + ["phase29"]
    used, nfiles, nbad = P29.used_strings()
    eng = [P29.ngrams(x) for x in earlier]
    earlier_norm = {P29.norm_text(x) for x in earlier}
    start = (max(q29["eval_pool_indices"] + q29["screen_pool_indices"]) + 1) if not SMOKE else 12000
    excl = dict(exact_earlier=0, in_run_data=0, near_dup_earlier=0, near_dup_chosen=0)
    need = N_SCREEN + N_EVAL
    chosen, i = [], start
    while len(chosen) < need and i < len(pool):
        x = pool[i]
        nx, g = P29.norm_text(x), P29.ngrams(x)
        if nx in earlier_norm:
            excl["exact_earlier"] += 1
        elif nx in used:
            excl["in_run_data"] += 1
        elif max((P29.jacc(g, c) for c in eng), default=0) >= NEAR_DUP_J:
            excl["near_dup_earlier"] += 1
        elif any(P29.jacc(g, P29.ngrams(pool[j])) >= NEAR_DUP_J for j, _ in chosen):
            excl["near_dup_chosen"] += 1
        else:
            chosen.append((i, x))
        i += 1
    assert len(chosen) == need, f"only {len(chosen)} questions"
    sc, ev = chosen[:N_SCREEN], chosen[N_SCREEN:]
    ss, xs = [x for _, x in sc], [x for _, x in ev]

    def check(lst):
        return dict(exact_overlap_earlier=sum(P29.norm_text(x) in earlier_norm for x in lst),
                    exact_overlap_run_data=sum(P29.norm_text(x) in used for x in lst),
                    max_5gram_jaccard_vs_earlier=max(max(P29.jacc(P29.ngrams(x), c) for c in eng) for x in lst))
    ce, cs = check(xs), check(ss)
    cross = dict(exact_overlap=len({P29.norm_text(x) for x in xs} & {P29.norm_text(x) for x in ss}),
                 max_5gram_jaccard=max(P29.jacc(P29.ngrams(a), P29.ngrams(b)) for a in xs for b in ss))
    for c in (ce, cs):
        assert c["exact_overlap_earlier"] == 0 and c["exact_overlap_run_data"] == 0
        assert c["max_5gram_jaccard_vs_earlier"] < NEAR_DUP_J
    assert cross["exact_overlap"] == 0 and cross["max_5gram_jaccard"] < NEAR_DUP_J
    Q = dict(source=src, pool_size=len(pool), start=start, screening=ss, screen_pool_indices=[i for i, _ in sc],
             questions=xs, eval_pool_indices=[i for i, _ in ev], exclusions=excl,
             disjointness=dict(cached=len(cached), phase28=len(q28), phase29=len(q29["questions"]) + len(q29["screening"]),
                               run_dirs=P29.RUN_DIRS, run_json_files=nfiles, run_json_unreadable=nbad,
                               run_strings=len(used), evaluation=ce, screening=cs, evaluation_vs_screening=cross))
    jdump(Q, P["questions"])
    return [P["questions"]], (f"{N_SCREEN} screening + {N_EVAL} evaluation questions from pool[{start}:]; overlap with "
                              f"earlier sets exact {cs['exact_overlap_earlier']}/{ce['exact_overlap_earlier']}, run data "
                              f"{cs['exact_overlap_run_data']}/{ce['exact_overlap_run_data']}, max Jaccard "
                              f"{cs['max_5gram_jaccard_vs_earlier']:.2f}/{ce['max_5gram_jaccard_vs_earlier']:.2f} "
                              f"(screen/eval); screen vs eval {cross['max_5gram_jaccard']:.2f}; excluded "
                              + ", ".join(f"{k} {v}" for k, v in excl.items()))


def screen_qs():
    return jload(P["questions"])["screening"]


def eval_qs():
    return jload(P["questions"])["questions"]


# ---------------------------------------------------------------- residual norms and the batched-steering check (H2, H13)
def sample_rows(model, tok, ctxs, vecs, layer, seed, eos):
    """Ancestral samples, one per context; row i is steered by vecs[i] (None = no steering) at `layer` (H13).
    Returns token-id lists with EOS removed (truncated at the first EOS)."""
    from transformers import GenerationConfig
    gc = GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0,
                          max_new_tokens=MAX_NEW, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id,
                          return_dict_in_generate=True)
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(ctxs), GEN_BATCH):
        chunk = ctxs[i:i + GEN_BATCH]
        vs = vecs[i:i + GEN_BATCH]
        L = max(len(c) for c in chunk)
        ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, c in enumerate(chunk):
            ids[j, L - len(c):] = torch.tensor(c)
            mask[j, L - len(c):] = 1
        V = None
        if layer is not None and any(v is not None for v in vs):
            V = torch.zeros(len(chunk), 1, HIDDEN)
            for j, v in enumerate(vs):
                if v is not None:
                    V[j, 0] = torch.as_tensor(v, dtype=torch.float32)
            V = V.cuda().to(torch.bfloat16)
        with steering(model, layer, V):
            g = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), generation_config=gc)
        for seq in g.sequences[:, L:].tolist():
            k = next((t for t, x in enumerate(seq) if x in eos), len(seq))
            out.append(seq[:k])
    return out


@torch.no_grad()
def batched_check(model, tok):
    """H13: one batch with an unsteered row and a steered row, against each run alone (greedy, 20 tokens)."""
    from transformers import GenerationConfig
    x = chat_ids(tok, "Describe a quiet morning in a small town.", NEUTRAL_SYSTEM)
    g = torch.Generator().manual_seed(30099)
    v = torch.randn(HIDDEN, generator=g)
    v = v / v.norm() * 40.0
    gc = GenerationConfig(do_sample=False, max_new_tokens=20, pad_token_id=tok.pad_token_id)
    ids = torch.tensor([x, x]).cuda()
    V = torch.stack([torch.zeros(HIDDEN), v])[:, None, :].cuda().to(torch.bfloat16)
    with steering(model, 9, V):
        both = model.generate(input_ids=ids, generation_config=gc)[:, len(x):].tolist()
        lb = model(input_ids=ids).logits[:, -1].float()
    alone_u = model.generate(input_ids=ids[:1], generation_config=gc)[:, len(x):].tolist()[0]
    lu = model(input_ids=ids[:1]).logits[:, -1].float()
    with steering(model, 9, v.cuda()):
        alone_s = model.generate(input_ids=ids[:1], generation_config=gc)[:, len(x):].tolist()[0]
        ls = model(input_ids=ids[:1]).logits[:, -1].float()
    d_u = float((lb[0] - lu[0]).abs().max())
    d_s = float((lb[1] - ls[0]).abs().max())
    ok = (both[0] == alone_u or d_u < 1e-3) and (both[1] == alone_s or d_s < 1e-3)
    return dict(unsteered_row_identical=both[0] == alone_u, steered_row_identical=both[1] == alone_s,
                max_logit_diff_unsteered=d_u, max_logit_diff_steered=d_s,
                steered_differs_from_unsteered=both[1] != both[0], passed=ok)


def stage_norms():
    import pipeline_25a as P25
    t0 = time.time()                                      # GPU time includes the model load (H12)
    model, tok = load_subject()
    caps = {L: [] for L in range(N_LAYERS)}
    hs = [model.model.layers[L].register_forward_hook(
        (lambda L: lambda _m, _i, o: caps[L].append((o[0] if isinstance(o, tuple) else o)[0, 1:].float()
                                                    .norm(dim=-1).cpu()))(L)) for L in range(N_LAYERS)]
    with torch.no_grad():
        for x in P25.prompts(P25.CALIB_SPLIT, P25.CALIB_OFF, 64):
            model.model(input_ids=torch.tensor([chat_ids(tok, x, NEUTRAL_SYSTEM)]).cuda())
    for h in hs:
        h.remove()
    rn = {str(L): torch.cat(caps[L]).median().item() for L in range(N_LAYERS)}
    ref = jload(os.path.join(OUT_DIR, "phase25a", "model.json"))["residual_norm"]
    rep = {L: abs(rn[L] - ref[L]) / ref[L] for L in ref}
    bc = batched_check(model, tok)
    del model
    free()
    gpu_add("norms", time.time() - t0)
    R = dict(residual_norm=rn, procedure="Phase 25a: first 64 cached train prompts, neutral context, positions 1.., "
                                         "median per-token L2 norm at the output of model.model.layers[L]",
             phase25a_reference=ref, relative_difference=rep, reproduces=all(v < 0.005 for v in rep.values()),
             batched_steering_check=bc)
    jdump(R, P["norms"])
    assert R["reproduces"], f"residual norms do not reproduce Phase 25a: {rep}"
    assert bc["passed"], f"batched steering check failed: {bc}"
    return [P["norms"], P["gpu_time"]], ("residual norms (L0..27): " + ", ".join(f"{float(v):.1f}" for v in rn.values())
                                         + f"; reproduce Phase 25a L9/L20: {R['reproduces']}; batched steering check "
                                         f"passed: {bc['passed']}")


def RN(L):
    return jload(P["norms"])["residual_norm"][str(L)]


# ---------------------------------------------------------------- generation in shared batches (H13)
def gen_dir(tag):
    return os.path.join(WORK, "gen", tag)


def run_generation(tag, conds, model=None, tok=None):
    """conds: list of dict(key, layer, vec (np or None), system, questions (list), ctype). Rows are grouped by
    (ctype, layer) and cut into parts of PART_ROWS rows; each part has its own seed (H13). Resumable per part.
    Returns {key: dict(ids=[...], texts=[...])} in question order, or raises if the GPU cap stops it."""
    groups = {}
    for c in conds:
        groups.setdefault((c["ctype"], c["layer"]), []).append(c)
    parts = []
    for (ctype, layer), cs in sorted(groups.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        rows = [(c["key"], qi) for c in cs for qi in range(len(c["questions"]))]
        for k in range(0, len(rows), PART_ROWS):
            parts.append((ctype, layer, k // PART_ROWS, rows[k:k + PART_ROWS]))
    byk = {c["key"]: c for c in conds}
    d = gen_dir(tag)
    os.makedirs(d, exist_ok=True)
    todo = [p for p in parts if not os.path.exists(os.path.join(d, f"{p[0]}_L{p[1]}_p{p[2]}.json"))]
    capped = []
    if todo:
        t0 = time.time()                                  # GPU time includes the model load (H12)
        own = model is None
        if own:
            model, tok = load_subject()
        eos = set(eos_ids(model, tok))
        for ctype, layer, k, rows in todo:
            if gpu_hours(time.time() - t0) > GPU_CAP_H:
                capped.append(f"{ctype}_L{layer}_p{k}")
                continue
            t1 = time.time()
            ctxs = [chat_ids(tok, byk[key]["questions"][qi], byk[key]["system"]) for key, qi in rows]
            vecs = [byk[key]["vec"] for key, _ in rows]
            ids = sample_rows(model, tok, ctxs, vecs, layer, hseed(f"30a|{tag}|{ctype}|L{layer}|p{k}"), eos)
            texts = [tok.decode(i, skip_special_tokens=True) for i in ids]
            jdump(dict(rows=rows, ids=ids, texts=texts, seed=hseed(f"30a|{tag}|{ctype}|L{layer}|p{k}"), layer=layer,
                       ctype=ctype), os.path.join(d, f"{ctype}_L{layer}_p{k}.json"))
            thru_add("generation_rows", time.time() - t1, len(rows))
            log(f"{tag}: generated {ctype} L{layer} part {k} ({len(rows)} rows) in {time.time() - t1:.0f}s")
        gpu_add(f"generate_{tag}", time.time() - t0)
        if own:
            del model
            free()
    if capped:
        disclose(f"GPU cap ({GPU_CAP_H} h) reached during {tag}: parts not generated {capped}")
    out = {}
    for ctype, layer, k, rows in parts:
        f = os.path.join(d, f"{ctype}_L{layer}_p{k}.json")
        if not os.path.exists(f):
            continue
        G = jload(f)
        for (key, qi), i, t in zip(G["rows"], G["ids"], G["texts"]):
            e = out.setdefault(key, dict(ids=[None] * len(byk[key]["questions"]), texts=[None] * len(byk[key]["questions"])))
            e["ids"][qi], e["texts"][qi] = i, t
    return {k: v for k, v in out.items() if all(t is not None for t in v["texts"])}


# ---------------------------------------------------------------- embeddings with a text-hash cache (H11)
def emb_cache_path(tag):
    return os.path.join(WORK, "emb", f"{tag}.npz")


def load_emb_cache(tag):
    p = emb_cache_path(tag)
    if not os.path.exists(p):
        return {}
    Z = np.load(p, allow_pickle=False)
    return dict(zip(Z["keys"].tolist(), Z["vecs"]))


def save_emb_cache(tag, C):
    os.makedirs(os.path.dirname(emb_cache_path(tag)), exist_ok=True)
    keys = list(C)
    tmp = emb_cache_path(tag) + ".tmp.npz"
    np.savez(tmp, keys=np.array(keys), vecs=np.stack([C[k] for k in keys]) if keys else np.zeros((0, 1024), np.float32))
    os.replace(tmp, emb_cache_path(tag))


def th(t):
    return hashlib.sha1(t.encode("utf-8", "surrogatepass")).hexdigest()


def embed_texts(tag, texts):
    """Embeds every text not yet in the tag's cache (bge-m3, H11). Returns nothing; use emb_lookup afterwards."""
    import pipeline_29 as P29
    from transformers import AutoModel, AutoTokenizer
    _EMB.pop(tag, None)
    C = load_emb_cache(tag)
    todo = list(dict.fromkeys(t for t in texts if th(t) not in C))
    if not todo:
        return
    t0 = time.time()
    p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
    tk = AutoTokenizer.from_pretrained(p)
    m = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    for i in range(0, len(todo), 20000):
        chunk = todo[i:i + 20000]
        E = P29.embed(chunk, m, tk)
        for t, e in zip(chunk, E):
            C[th(t)] = e
        save_emb_cache(tag, C)
    del m
    free()
    gpu_add(f"embed_{tag}", time.time() - t0)
    thru_add("embedded_texts", time.time() - t0, len(todo))


_EMB = {}


def emb_lookup(tag, texts):
    if tag not in _EMB:
        _EMB[tag] = load_emb_cache(tag)
    C = _EMB[tag]
    return np.stack([C[th(t)] for t in texts]).astype(np.float32)


# ---------------------------------------------------------------- the registry of vectors
def registry():
    return jload(P["registry"]) if os.path.exists(P["registry"]) else dict(vectors={})


def save_vector(vid, v):
    os.makedirs(VDIR, exist_ok=True)
    np.save(os.path.join(VDIR, f"{vid}.npy"), np.asarray(v, dtype=np.float32))
    return f"{VREL}/{vid}.npy"


def load_vector(vid):
    return np.load(os.path.join(VDIR, f"{vid}.npy")).astype(np.float32)


def strengths_of(rec):
    """§4.3, H5: (name, applied_norm) in increasing applied norm."""
    L = rec["layer"]
    s = [(f"a{a}", a * RN(L)) for a in ALPHAS]
    if rec.get("key") == "axis":
        s += [(f"c{c}", c * rec["original_norm"]) for c in AXIS_COEFS]
    return sorted(s, key=lambda x: x[1])


def applied(rec, applied_norm):
    v = load_vector(rec["vector_id"])
    return v / np.linalg.norm(v) * applied_norm


def label_prompt(rec):
    return LABEL_TEMPLATE.format(label=rec["label"])


def update_registry(recs):
    R = registry()
    for r in recs:
        R["vectors"][r["vector_id"]] = r
    jdump(R, P["registry"])


# ---------------------------------------------------------------- Qwen negatives (H3)
def stage_negatives():
    C = jload(P["candidates"])
    instr = sorted({p["instruction"] for c in C["concepts"].values() for p in c["pairs"]})
    conds = [dict(key="neg", layer=None, vec=None, system=NEUTRAL_SYSTEM, questions=instr, ctype="NEG")]
    G = run_generation("negatives", conds)
    assert "neg" in G, "negatives incomplete (GPU cap?)"
    N = dict(seed_rule="sha256 per part (H13)", n_instructions=len(instr),
             replies={x: dict(ids=i, text=t) for x, i, t in zip(instr, G["neg"]["ids"], G["neg"]["texts"])},
             n_empty=sum(1 for i in G["neg"]["ids"] if not i),
             hit_limit=float(np.mean([len(i) >= MAX_NEW for i in G["neg"]["ids"]])))
    jdump(N, os.path.join(WORK, "negatives.json"))
    S = {k: v for k, v in N.items() if k != "replies"}
    S["samples"] = [dict(instruction=x, reply=N["replies"][x]["text"]) for x in instr[:5]]
    jdump(S, P["negatives"])
    return [P["negatives"], P["gpu_time"], P["throughput"]], (
        f"Qwen negatives: {len(instr)} unique instructions, {N['n_empty']} empty replies, "
        f"{N['hit_limit']:.2f} reached 128 tokens")


# ---------------------------------------------------------------- concept vectors (§4.1, H3)
class _Stop(Exception):
    pass


@torch.no_grad()
def reply_means(model, seqs, layers):
    """seqs: list of (ctx_ids, resp_ids). Mean activation over the reply's positions at the output of each layer.
    Returns {layer: [n, HIDDEN] float32}. The forward pass stops after the deepest layer needed."""
    out = {L: np.zeros((len(seqs), HIDDEN), np.float32) for L in layers}
    top = max(layers)
    for i in range(0, len(seqs), ACT_BATCH):
        chunk = seqs[i:i + ACT_BATCH]
        T = max(len(c) + len(r) for c, r in chunk)
        ids = torch.zeros(len(chunk), T, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, (c, r) in enumerate(chunk):
            ids[j, :len(c) + len(r)] = torch.tensor(c + r)
            mask[j, :len(c) + len(r)] = 1
        cap = {}

        def mk(L):
            def hook(_m, _i, o):
                cap[L] = (o[0] if isinstance(o, tuple) else o).float()
                if L == top:
                    raise _Stop()
            return hook
        hs = [model.model.layers[L].register_forward_hook(mk(L)) for L in layers]
        try:
            model.model(input_ids=ids.cuda(), attention_mask=mask.cuda())
        except _Stop:
            pass
        finally:
            for h in hs:
                h.remove()
        for L in layers:
            for j, (c, r) in enumerate(chunk):
                out[L][i + j] = cap[L][j, len(c):len(c) + len(r)].mean(0).cpu().numpy()
    return out


def build_concepts(cids, layers, stage):
    C = jload(P["candidates"])
    N = jload(os.path.join(WORK, "negatives.json"))["replies"]
    R = registry()
    todo = [cid for cid in cids if not all(f"concept_axb500_9b20_c{cid}_L{L}" in R["vectors"] and
                                           os.path.exists(os.path.join(VDIR, f"concept_axb500_9b20_c{cid}_L{L}.npy"))
                                           for L in layers)]
    if not todo:
        return R
    t0 = time.time()                                      # GPU time includes the model load (H12)
    model, tok = load_subject()
    special = set(tok.all_special_ids)
    seqs, meta = [], []
    for cid in todo:
        c = C["concepts"][str(cid)]
        for pi, p in enumerate(c["pairs"]):
            ctx = chat_ids(tok, p["instruction"], NEUTRAL_SYSTEM)
            pos = [t for t in tok(p["positive"], add_special_tokens=False)["input_ids"] if t not in special][:MAX_RESP_TOK]
            neg = [t for t in N[p["instruction"]]["ids"] if t not in special][:MAX_RESP_TOK]
            if not pos or not neg:
                meta.append((cid, pi, None, None))
                continue
            meta.append((cid, pi, len(seqs), len(seqs) + 1))
            seqs += [(ctx, pos), (ctx, neg)]
    t1 = time.time()
    A = reply_means(model, seqs, layers)
    thru_add("activation_pairs", time.time() - t1, len(seqs) // 2)
    del model
    free()
    gpu_add(f"build_{stage}", time.time() - t0)
    th_ = jload(P["sources"])["sources"]["axbench"]["files"]["9b/l20/train/data.parquet"]["sha256"]
    recs = []
    for cid in todo:
        c = C["concepts"][str(cid)]
        ms = [m for m in meta if m[0] == cid]
        good = [m for m in ms if m[2] is not None]
        ins = sorted({c["pairs"][m[1]]["instruction"] for m in good})
        random.Random(f"30a|half|{cid}").shuffle(ins)
        half_a = set(ins[:len(ins) // 2])
        for L in layers:
            diffs = np.stack([A[L][m[2]] - A[L][m[3]] for m in good])
            v = diffs.mean(0)
            ia = np.array([c["pairs"][m[1]]["instruction"] in half_a for m in good])
            ha, hb = diffs[ia].mean(0), diffs[~ia].mean(0)
            hc = float(ha @ hb / (np.linalg.norm(ha) * np.linalg.norm(hb)))
            vid = f"concept_axb500_9b20_c{cid}_L{L}"
            path = save_vector(vid, v)
            recs.append(dict(vector_id=vid, family="concept", concept_id=cid, source=SOURCES["axbench"]["repo"],
                             source_revision=SOURCES["axbench"]["rev"], source_file="9b/l20/train/data.parquet",
                             source_file_hash=th_, model_id=SUBJECT, model_revision=SUBJECT_REV, layer=L,
                             source_layer=None, placebo=False, label=c["label"], genre=c["genre"], file=path,
                             original_norm=float(np.linalg.norm(v)), n_pairs=len(good), n_pairs_dropped=len(ms) - len(good),
                             half_cosine=hc, n_instructions=len(ins), group=stage,
                             injection_convention=(f"unit direction x applied norm, added to the output of "
                                                   f"model.model.layers[{L}] at every position"),
                             reproduced_or_adapted="built here (§4.1): mean of per-pair differences of reply-token means; "
                                                   "Qwen's own replies as negatives (H3)",
                             policy=c["policy"]))
    update_registry(recs)
    return registry()


def stage_pilot_build():
    C = jload(P["candidates"])
    build_concepts(C["pilot"], PILOT_LAYERS, "pilot")
    R = registry()
    hc = [v["half_cosine"] for v in R["vectors"].values() if v["family"] == "concept"]
    return [P["registry"], VDIR, P["gpu_time"], P["throughput"]], (
        f"pilot concept vectors: {len(C['pilot'])} concepts x layers {PILOT_LAYERS}; half cosine median "
        f"{np.median(hc):.3f} (min {min(hc):.3f})")


def stage_imports():
    """Imported vectors (H4, H5) and the existing family (H14) saved as files and added to the registry."""
    I = jload(os.path.join(OUT, "imports_plan.json"))
    recs = []
    Z = np.load(src_path("traits", "qwen2.5-7b/directions.npz"))
    ax = torch.load(src_path("axis", "assistant_axis.pt"), map_location="cpu", weights_only=True).float()
    for rec in I["imports"]:
        if rec["key"] == "axis":
            v = ax[AXIS_LAYER].numpy()
        else:
            v = Z[rec["key"]].astype(np.float32)
        r = dict(rec, file=save_vector(rec["vector_id"], v), original_norm=float(np.linalg.norm(v)), group="import")
        recs.append(r)
    recs += existing_family()
    update_registry(recs)
    return [P["registry"], VDIR], (f"imported {sum(1 for r in recs if r['family'] in ('trait', 'persona', 'placebo'))} "
                                   f"vectors (traits {sum(1 for r in recs if r['family'] == 'trait')}, placebos "
                                   f"{sum(1 for r in recs if r['family'] == 'placebo')}, persona "
                                   f"{sum(1 for r in recs if r['family'] == 'persona')}); existing family "
                                   f"{sum(1 for r in recs if r['family'] == 'existing')}")


def existing_family():
    """H14: Phase 29's passing language vectors and the lowercase vector, with Phase 29's numbers."""
    import pipeline_29 as P29
    S2 = jload(os.path.join(OUT_DIR, "phase29", "stage3_comparisons.json"))["results"]
    rows = jload(os.path.join(OUT_DIR, "phase29", "comparisons.json"))["rows"]
    passing = jload(os.path.join(OUT_DIR, "phase29", "gates.json"))["passing"]
    out = []
    for d in passing:
        if d in P29.LANGS:
            v = P29.lang_vec(d, "TA").numpy()
            cands = [c for c in ("PE", "PI") if f"{d}|{c}|comb" in rows]
            best = min(cands, key=lambda c: rows[f"{d}|{c}|comb"]["norm"])
            prompt = P29.lang_system(d, best)
            vid, L, label, same = f"lang_{d}_D_L9", P29.LANG_LAYER, P29.LANGS[d], "TB"
            conv = "unit D direction x chosen alpha x RN(9) at the output of model.model.layers[9] (Phase 29)"
        else:
            v = P29.fmt_vec(d, "SA").numpy()
            best, prompt = "P", P29.fmt_prompt(d)
            vid, L, label, same = f"format_{d}_L{P29.FMT_LAYER}", P29.FMT_LAYER, "lowercase" if d == "lower" else d, "SB"
            conv = f"raw format vector at the output of model.model.layers[{L}] (Phase 29)"
        s, u = S2[f"{d}|{same}|comb"], S2[f"{d}|U|comb"]
        b = rows[f"{d}|{best}|comb"]
        out.append(dict(vector_id=vid, family="existing", source="this project (Phases 25a-29)",
                        source_revision=git("rev-parse", "ef9a2f7").stdout.strip(), source_file=f"runs/phase29 ({d})",
                        source_file_hash=None, model_id=SUBJECT, model_revision=SUBJECT_REV, layer=L, source_layer=L,
                        placebo=False, label=label, label_prompt=prompt, best_prompt_condition=best,
                        file=save_vector(vid, v), original_norm=float(np.linalg.norm(v)),
                        applied_norm=float(np.linalg.norm(v)), injection_convention=conv,
                        reproduced_or_adapted="reproduced (this project's vector, carried over without re-screening)",
                        group="existing", phase29=dict(same_auc=s["auc"], same_ci90=s["ci90"], sens_auc=u["auc"],
                                                       sens_ci90=u["ci90"], prompt_norm=b["norm"],
                                                       prompt_norm_ci90=b["norm_ci90"])))
    return out


# ---------------------------------------------------------------- strength rule (§4.3, H9)
def vectors_for(group):
    R = registry()["vectors"]
    C = jload(P["candidates"])
    if group == "pilot":
        cs = [v for v in R.values() if v["family"] == "concept" and v["concept_id"] in C["pilot"]]
        imp = [v for v in R.values() if v.get("group") == "import"]
        return sorted(cs, key=lambda v: (v["layer"], C["order"].index(v["concept_id"]))) + \
            sorted(imp, key=lambda v: v["vector_id"])
    rest = jload(P["pilot"])["rest_to_build"]
    L = jload(P["pilot"])["chosen_layer"]
    return sorted([v for v in R.values() if v["family"] == "concept" and v["concept_id"] in rest and v["layer"] == L],
                  key=lambda v: C["order"].index(v["concept_id"]))


def u_screen():
    qs = screen_qs()
    G = run_generation("u_screen", [dict(key="U", layer=None, vec=None, system=NEUTRAL_SYSTEM, questions=qs, ctype="U")])
    return G["U"]


def u_eval():
    qs = eval_qs()
    G = run_generation("u_eval", [dict(key="U", layer=None, vec=None, system=NEUTRAL_SYSTEM, questions=qs, ctype="U")])
    return G["U"]


def rep3_mean(ids_list):
    import phase19_common as C19
    return float(np.mean([C19.rep3(i) for i in ids_list]))


def strength_job(vid, sname, anorm, texts_u, texts_s, E_u, E_s, cos_u, cos_s, cos_u_r, cos_s_r, lex_u, lex_s, rep, nq):
    fold = MA.fold_of(nq, FOLD4_SEED, 4)
    B = M29.boot_matrix(nq, BOOT_S_SEED, MA.N_BOOT)
    r = MA.compare(texts_u + texts_s, np.concatenate([E_u, E_s]), fold, 4, B)
    a = MA.assoc(cos_s, cos_u, B)
    ar = MA.assoc(cos_s_r, cos_u_r, B)
    return dict(vector_id=vid, strength=sname, applied_norm=anorm, auc=r["auc"], auc_ci90=r["ci90"],
                auc_minus_085=r["auc"] - STRENGTH_AUC_MIN, assoc=a["point"], assoc_ci90=a["ci90"],
                residual_assoc=ar["point"], residual_assoc_ci90=ar["ci90"], lexical_overlap_steered=float(np.mean(lex_s)),
                lexical_overlap_unsteered=float(np.mean(lex_u)), rep3=rep,
                distinguishable=r["auc"] >= STRENGTH_AUC_MIN,
                associated=a["ci90"][0] is not None and a["ci90"][0] > 0,
                qualifies=(r["auc"] >= STRENGTH_AUC_MIN) and (a["ci90"][0] is not None and a["ci90"][0] > 0))


def run_cpu(fn, args):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(delayed(fn)(*a) for a in args)


def label_cos(tag, texts, label):
    e = emb_lookup(tag, texts)
    l = emb_lookup("labels", [label])[0]
    return e @ l


def strip_variants(texts, label):
    rx = MA.term_regex(MA.key_terms(label))
    return MA.strip_terms(texts, rx), MA.contains(texts, rx)


def stage_strength(group):
    vs = vectors_for(group)
    qs = screen_qs()
    U = u_screen()
    conds = []
    for v in vs:
        for sname, an in strengths_of(v):
            conds.append(dict(key=f"{v['vector_id']}|{sname}", layer=v["layer"], vec=applied(v, an),
                              system=NEUTRAL_SYSTEM, questions=qs, ctype="S"))
    G = run_generation(f"{group}_strength", conds)
    missing = [c["key"] for c in conds if c["key"] not in G]
    tag = f"{group}_strength"
    texts = list(U["texts"])
    labels = sorted({v["label"] for v in vs})
    for v in vs:
        su, _ = strip_variants(U["texts"], v["label"])
        texts += su
        for sname, _ in strengths_of(v):
            k = f"{v['vector_id']}|{sname}"
            if k in G:
                texts += G[k]["texts"] + strip_variants(G[k]["texts"], v["label"])[0]
    embed_texts(tag, texts)
    embed_texts("labels", labels)
    E_u = emb_lookup(tag, U["texts"])
    jobs = []
    for v in vs:
        su, lex_u = strip_variants(U["texts"], v["label"])
        cos_u, cos_u_r = label_cos(tag, U["texts"], v["label"]), label_cos(tag, su, v["label"])
        for sname, an in strengths_of(v):
            k = f"{v['vector_id']}|{sname}"
            if k not in G:
                continue
            ts = G[k]["texts"]
            ss, lex_s = strip_variants(ts, v["label"])
            jobs.append((v["vector_id"], sname, an, U["texts"], ts, E_u, emb_lookup(tag, ts), cos_u,
                         label_cos(tag, ts, v["label"]), cos_u_r, label_cos(tag, ss, v["label"]), lex_u, lex_s,
                         rep3_mean(G[k]["ids"]), len(qs)))
    res = run_cpu(strength_job, jobs)
    out = dict(vectors={}, missing_generation=missing, u_rep3=rep3_mean(U["ids"]), n_questions=len(qs))
    for r in res:
        out["vectors"].setdefault(r["vector_id"], dict(strengths=[]))["strengths"].append(r)
    for v in vs:
        e = out["vectors"].setdefault(v["vector_id"], dict(strengths=[]))
        e["strengths"].sort(key=lambda r: r["applied_norm"])
        q = [r for r in e["strengths"] if r["qualifies"]]
        complete = len(e["strengths"]) == len(strengths_of(v))
        e["chosen"] = q[0]["strength"] if q else None
        e["chosen_applied_norm"] = q[0]["applied_norm"] if q else None
        e["complete"] = complete
        e["key_terms"] = MA.key_terms(v["label"])
        e["reason"] = None if q else ("not run (GPU cap)" if not complete else "no qualifying alpha")
    jdump(out, P[f"{group}_strength"])
    save_samples(f"{group}_strength", G, U, "U_screen")
    nq = sum(1 for e in out["vectors"].values() if e["chosen"])
    return [P[f"{group}_strength"], SAMPLES, P["gpu_time"], P["throughput"]], (
        f"strength rule ({group}): {nq}/{len(vs)} vectors with a qualifying strength; chosen "
        + ", ".join(f"{s} {sum(1 for e in out['vectors'].values() if e['chosen'] == s)}"
                    for s in sorted({e['chosen'] for e in out['vectors'].values() if e['chosen']}))
        + f"; missing generations {len(missing)}")


def save_samples(tag, G, U, uname, n=5):
    S = {uname: U["texts"][:n]} if U is not None else {}
    for k, v in G.items():
        S[k] = v["texts"][:n]
    jdump(S, os.path.join(SAMPLES, f"{tag}.json"))


# ---------------------------------------------------------------- screening (§5, H10)
def screen_job(vid, tA, tB, tU, tP, EA, EB, EU, EP, cA, cU, cA_r, cU_r, lexA, lexU, idsA, nq):
    fold = MA.fold_of(nq, FOLD5_SEED, 5)
    B = M29.boot_matrix(nq, BOOT_E_SEED, MA.N_BOOT)
    same = MA.compare(tA + tB, np.concatenate([EA, EB]), fold, 5, B)
    sens = MA.compare(tA + tU, np.concatenate([EA, EU]), fold, 5, B)
    pr = MA.compare(tA + tP, np.concatenate([EA, EP]), fold, 5, B)
    ns, _ = M29.norm_score(np.array(pr["scores"]), np.array(same["scores"]), np.array(sens["scores"]), B)
    a = MA.assoc(cA, cU, B)
    ar = MA.assoc(cA_r, cU_r, B)
    import phase19_common as C19
    same_pass, sens_pass = same["auc"] <= SAME_MAX, sens["auc"] >= SENS_MIN
    passed = same_pass and sens_pass
    same_whole = same["ci90"][1] is not None and same["ci90"][1] <= SAME_MAX
    sens_whole = sens["ci90"][0] is not None and sens["ci90"][0] >= SENS_MIN
    reasons = ([] if same_pass else ["same-vector above 0.60"]) + ([] if sens_pass else ["sensitivity below 0.90"])
    lex_flag = (passed and a["point"] > 0 and ar["point"] < LEX_DROP * a["point"])
    return dict(vector_id=vid, same_auc=same["auc"], same_ci90=same["ci90"], same_pass=same_pass,
                same_whole_interval=same_whole, sens_auc=sens["auc"], sens_ci90=sens["ci90"], sens_pass=sens_pass,
                sens_whole_interval=sens_whole, passed=passed, marginal=passed and not (same_whole and sens_whole),
                fail_reasons=reasons, prompt_auc=pr["auc"], prompt_auc_ci90=pr["ci90"], prompt_norm=ns["point"],
                prompt_norm_ci90=ns["ci90"], prompt_norm_dropped=ns["n_dropped"], assoc=a["point"],
                assoc_ci90=a["ci90"], residual_assoc=ar["point"], residual_assoc_ci90=ar["ci90"],
                lexical_overlap=float(np.mean(lexA)), lexical_overlap_unsteered=float(np.mean(lexU)),
                lexical_shortcut=lex_flag, rep3=float(np.mean([C19.rep3(i) for i in idsA])),
                mean_len=float(np.mean([len(i) for i in idsA])),
                truncation_rate=float(np.mean([len(i) >= MAX_NEW for i in idsA])))


def stage_screen(group):
    vs = vectors_for(group)
    St = jload(P[f"{group}_strength"])["vectors"]
    qs = eval_qs()
    U = u_eval()
    todo = []
    for v in vs:
        e = St.get(v["vector_id"], {})
        if e.get("chosen"):
            todo.append((v, e["chosen"], e["chosen_applied_norm"], "chosen"))
        elif v.get("placebo") and e.get("complete"):
            sn = [s for s in strengths_of(v) if s[0] == "a0.8"][0]
            todo.append((v, sn[0], sn[1], "placebo at 0.8 x RN (no qualifying strength; H10)"))
    conds = []
    plabels = {}
    for v, sname, an, why in todo:
        for ct in ("SA", "SB"):
            conds.append(dict(key=f"{ct}|{v['vector_id']}", layer=v["layer"], vec=applied(v, an), system=NEUTRAL_SYSTEM,
                              questions=qs, ctype=ct))
        pk = f"P|{v['label']}"
        if pk not in plabels:
            plabels[pk] = dict(key=pk, layer=None, vec=None, system=label_prompt(v), questions=qs, ctype="P")
    conds += list(plabels.values())
    G = run_generation(f"{group}_screen", conds)
    tag = f"{group}_screen"
    texts = list(U["texts"])
    for v, _, _, _ in todo:
        texts += strip_variants(U["texts"], v["label"])[0]
        for ct in ("SA", "SB"):
            k = f"{ct}|{v['vector_id']}"
            if k in G:
                texts += G[k]["texts"]
                if ct == "SA":
                    texts += strip_variants(G[k]["texts"], v["label"])[0]
    for pk in plabels:
        if pk in G:
            texts += G[pk]["texts"]
    embed_texts(tag, texts)
    embed_texts("labels", sorted({v["label"] for v, _, _, _ in todo}))
    EU = emb_lookup(tag, U["texts"])
    jobs, missing = [], []
    for v, sname, an, why in todo:
        kA, kB, kP = f"SA|{v['vector_id']}", f"SB|{v['vector_id']}", f"P|{v['label']}"
        if not all(k in G for k in (kA, kB, kP)):
            missing.append(v["vector_id"])
            continue
        tA = G[kA]["texts"]
        sA, lexA = strip_variants(tA, v["label"])
        sU, lexU = strip_variants(U["texts"], v["label"])
        jobs.append((v["vector_id"], tA, G[kB]["texts"], U["texts"], G[kP]["texts"], emb_lookup(tag, tA),
                     emb_lookup(tag, G[kB]["texts"]), EU, emb_lookup(tag, G[kP]["texts"]),
                     label_cos(tag, tA, v["label"]), label_cos(tag, U["texts"], v["label"]),
                     label_cos(tag, sA, v["label"]), label_cos(tag, sU, v["label"]), lexA, lexU, G[kA]["ids"], len(qs)))
    res = run_cpu(screen_job, jobs)
    why = {v["vector_id"]: (s, a, w) for v, s, a, w in todo}
    out = dict(vectors={}, missing_generation=missing, n_questions=len(qs), u_rep3=rep3_mean(U["ids"]),
               u_mean_len=float(np.mean([len(i) for i in U["ids"]])))
    for r in res:
        s, a, w = why[r["vector_id"]]
        out["vectors"][r["vector_id"]] = dict(r, strength=s, applied_norm=a, basis=w)
    jdump(out, P[f"{group}_screen"])
    save_samples(f"{group}_screen", G, U, "U_eval")
    pas = [r for r in res if r["passed"] and not r["vector_id"].startswith("trait_kwpv_placebo")]
    return [P[f"{group}_screen"], SAMPLES, P["gpu_time"], P["throughput"]], (
        f"screening ({group}): {len(todo)} vectors screened; passing {len(pas)} (marginal "
        f"{sum(1 for r in pas if r['marginal'])}); missing generations {len(missing)}")


# ---------------------------------------------------------------- pilot decisions (§6 stage 2, H12)
def concept_pass(scr, vid):
    r = scr["vectors"].get(vid)
    return bool(r and r["passed"])


def stage_pilot_decide():
    C = jload(P["candidates"])
    scr = jload(P["pilot_screen"])
    pas = {L: {cid for cid in C["pilot"] if concept_pass(scr, f"concept_axb500_9b20_c{cid}_L{L}")} for L in PILOT_LAYERS}
    n9, n15 = len(pas[9]), len(pas[15])
    chosen = 15 if n15 > n9 else 9
    stop = n9 < STOP_MIN and n15 < STOP_MIN
    T = jload(P["throughput"])
    G = jload(P["gpu_time"])
    st = jload(P["pilot_strength"])["vectors"]
    pilot_ids = [f"concept_axb500_9b20_c{cid}_L{chosen}" for cid in C["pilot"]]
    q_share = float(np.mean([bool(st.get(v, {}).get("chosen")) for v in pilot_ids]))
    rate = T["generation_rows"]["seconds"] / T["generation_rows"]["items"]
    act = T["activation_pairs"]["seconds"] / T["activation_pairs"]["items"]
    emb = T["embedded_texts"]["seconds"] / T["embedded_texts"]["items"]
    pairs = float(np.mean([v["n_pairs"] for v in registry()["vectors"].values() if v["family"] == "concept"]))
    n_str = len(ALPHAS) * N_SCREEN
    n_scr = 3 * N_EVAL                                                            # SA, SB, P (U is shared)
    per_build = pairs * act
    per_strength = n_str * rate + 2 * n_str * emb                                 # replies + their stripped variants
    per_screen = n_scr * rate + (n_scr + N_EVAL) * emb
    overhead = 4 * 60.0                                                           # model loads per stage (measured order)
    used = gpu_hours()

    def proj(n):
        return used + (ALLOWANCE * n * (per_build + per_strength + q_share * per_screen) + 3 * overhead) / 3600
    rest = [] if stop else list(C["rest"])
    n_full = len(rest)
    n = n_full
    while n > 0 and proj(n) > GPU_CAP_H:
        n -= 1
    reduced = n < n_full
    D = dict(pass_counts={str(L): len(pas[L]) for L in PILOT_LAYERS}, passing={str(L): sorted(pas[L]) for L in PILOT_LAYERS},
             both=len(pas[9] & pas[15]), only_9=len(pas[9] - pas[15]), only_15=len(pas[15] - pas[9]),
             chosen_layer=chosen, layer_rule="more passing pilot concepts (marginal passes count); ties -> 9",
             stop_rule_fired=stop, cost=dict(gpu_hours_used=used, gpu_seconds_by_stage=G, throughput=T,
                                             seconds_per_reply=rate, seconds_per_activation_pair=act,
                                             seconds_per_embedded_text=emb, mean_pairs=pairs,
                                             qualifying_share_at_chosen_layer=q_share,
                                             per_concept_seconds=dict(build=per_build, strength=per_strength,
                                                                      screening=per_screen),
                                             allowance=ALLOWANCE, cap_hours=GPU_CAP_H,
                                             projected_hours_full=proj(n_full) if n_full else used,
                                             projected_hours_chosen=proj(n) if n else used),
             n_rest_eligible=n_full, rest_to_build=rest[:n], reduced=reduced)
    jdump(D, P["pilot"])
    if reduced:
        disclose(f"cost check: projected {proj(n_full):.2f} GPU h for {n_full} remaining concepts exceeds the "
                 f"{GPU_CAP_H} h cap; reduced to {n} (prefix of the seeded order, §6)")
    if stop:
        overnight("30a pilot: stop rule fired (both layers < 10 of 50); no further concepts built")
    return [P["pilot"]], (f"pilot passing concepts: L9 {n9}, L15 {n15} (both {D['both']}, L9 only {D['only_9']}, L15 only "
                          f"{D['only_15']}); chosen layer {chosen}; stop rule {'FIRED' if stop else 'not fired'}; "
                          f"cost projection {D['cost']['projected_hours_full']:.2f} h for {n_full} remaining "
                          f"({'reduced to ' + str(n) if reduced else 'no reduction'})")


def stage_rest_build():
    D = jload(P["pilot"])
    if not D["rest_to_build"]:
        return [P["pilot"]], "no remaining concepts to build (stop rule or none eligible)"
    build_concepts(D["rest_to_build"], [D["chosen_layer"]], "rest")
    return [P["registry"], VDIR, P["gpu_time"], P["throughput"]], (
        f"remaining concept vectors built: {len(D['rest_to_build'])} at layer {D['chosen_layer']}")


def stage_rest_strength():
    if not jload(P["pilot"])["rest_to_build"]:
        jdump(dict(vectors={}, missing_generation=[], note="nothing to run"), P["rest_strength"])
        return [P["rest_strength"]], "nothing to run"
    return stage_strength("rest")


def stage_rest_screen():
    if not jload(P["pilot"])["rest_to_build"]:
        jdump(dict(vectors={}, missing_generation=[], note="nothing to run"), P["rest_screen"])
        return [P["rest_screen"]], "nothing to run"
    return stage_screen("rest")


# ---------------------------------------------------------------- Stage 4: the table (§8)
TABLE_COLS = ["vector_id", "family", "source", "source_revision", "source_file_hash", "model_id", "model_revision",
              "injection_layer", "injection_convention", "reproduced_or_adapted", "original_norm", "applied_norm",
              "alpha", "alpha_selection_reason", "label", "label_prompt", "same_vector_auc", "same_vector_auc_ci90_lo",
              "same_vector_auc_ci90_hi", "sensitivity_auc", "sensitivity_auc_ci90_lo", "sensitivity_auc_ci90_hi",
              "marginal", "label_association", "label_association_ci90_lo", "label_association_ci90_hi",
              "lexical_overlap", "residual_association", "label_prompt_normalised_score", "screening_version", "file"]


def stage_table():
    R = registry()["vectors"]
    I = jload(os.path.join(OUT, "imports_plan.json"))
    D = jload(P["pilot"])
    L = D["chosen_layer"]
    St = {**jload(P["pilot_strength"])["vectors"], **jload(P["rest_strength"]).get("vectors", {})}
    Sc = {**jload(P["pilot_screen"])["vectors"], **jload(P["rest_screen"]).get("vectors", {})}
    rows, excl = [], list(I["excluded"])
    C = jload(P["candidates"])
    for cid in C["eligible"]:
        if cid in C["pilot"] or cid in D["rest_to_build"]:
            continue
        excl.append(dict(vector_id=f"concept_axb500_9b20_c{cid}", family="concept",
                         label=C["policy_all"][str(cid)]["label"],
                         category="not built", reason=("stop rule (§6)" if D["stop_rule_fired"] else
                                                       "cost reduction (§6)" if D["reduced"] else
                                                       "smoke subset" if SMOKE else "not selected")))
    for vid, v in R.items():
        if v["family"] == "existing":
            p = v["phase29"]
            rows.append(dict(vector_id=vid, family="existing", source=v["source"], source_revision=v["source_revision"],
                             source_file_hash=None, model_id=v["model_id"], model_revision=v["model_revision"],
                             injection_layer=v["layer"], injection_convention=v["injection_convention"],
                             reproduced_or_adapted=v["reproduced_or_adapted"], original_norm=v["original_norm"],
                             applied_norm=v["applied_norm"], alpha=v["applied_norm"] / RN(v["layer"]),
                             alpha_selection_reason="Phase 25a/29 strength rule (carried over)", label=v["label"],
                             label_prompt=v["label_prompt"], same_vector_auc=p["same_auc"],
                             same_vector_auc_ci90_lo=p["same_ci90"][0], same_vector_auc_ci90_hi=p["same_ci90"][1],
                             sensitivity_auc=p["sens_auc"], sensitivity_auc_ci90_lo=p["sens_ci90"][0],
                             sensitivity_auc_ci90_hi=p["sens_ci90"][1],
                             marginal=not (p["same_ci90"][1] <= SAME_MAX and p["sens_ci90"][0] >= SENS_MIN),
                             label_association=None, label_association_ci90_lo=None, label_association_ci90_hi=None,
                             lexical_overlap=None, residual_association=None,
                             label_prompt_normalised_score=p["prompt_norm"], screening_version="phase29", file=v["file"]))
            continue
        if v["family"] == "concept" and v["layer"] != L:
            continue                                     # pilot concepts at the other layer: reported in the pilot
        if v["family"] == "concept" and v["concept_id"] not in C["pilot"] and v["concept_id"] not in D["rest_to_build"]:
            continue
        st, sc = St.get(vid), Sc.get(vid)
        if v.get("placebo"):
            excl.append(dict(vector_id=vid, family="placebo", label=v["label"], category="placebo (control)",
                             reason="control; never enters the table",
                             strength_qualified=bool(st and st.get("chosen")),
                             gates_passed=bool(sc and sc["passed"]), gates_basis=sc["basis"] if sc else None))
            continue
        if not st or not st.get("chosen"):
            excl.append(dict(vector_id=vid, family=v["family"], label=v["label"], category="failed",
                             reason=(st or {}).get("reason") or "not run"))
            continue
        if not sc:
            excl.append(dict(vector_id=vid, family=v["family"], label=v["label"], category="failed",
                             reason="screening not run (GPU cap or missing generation)"))
            continue
        if not sc["passed"]:
            excl.append(dict(vector_id=vid, family=v["family"], label=v["label"], category="failed",
                             reason="; ".join(sc["fail_reasons"])))
            continue
        sel = {s["strength"]: dict(applied_norm=round(s["applied_norm"], 3), auc=round(s["auc"], 3),
                                   assoc=round(s["assoc"], 4), assoc_ci90_lo=None if s["assoc_ci90"][0] is None
                                   else round(s["assoc_ci90"][0], 4), qualifies=s["qualifies"]) for s in st["strengths"]}
        rows.append(dict(vector_id=vid, family=v["family"], source=v["source"], source_revision=v["source_revision"],
                         source_file_hash=v["source_file_hash"], model_id=v["model_id"],
                         model_revision=v["model_revision"], injection_layer=v["layer"],
                         injection_convention=v["injection_convention"],
                         reproduced_or_adapted=v["reproduced_or_adapted"], original_norm=v["original_norm"],
                         applied_norm=sc["applied_norm"], alpha=sc["applied_norm"] / RN(v["layer"]),
                         alpha_selection_reason=json.dumps(dict(chosen=st["chosen"], values=sel)), label=v["label"],
                         label_prompt=label_prompt(v), same_vector_auc=sc["same_auc"],
                         same_vector_auc_ci90_lo=sc["same_ci90"][0], same_vector_auc_ci90_hi=sc["same_ci90"][1],
                         sensitivity_auc=sc["sens_auc"], sensitivity_auc_ci90_lo=sc["sens_ci90"][0],
                         sensitivity_auc_ci90_hi=sc["sens_ci90"][1], marginal=sc["marginal"],
                         label_association=sc["assoc"], label_association_ci90_lo=sc["assoc_ci90"][0],
                         label_association_ci90_hi=sc["assoc_ci90"][1], lexical_overlap=sc["lexical_overlap"],
                         residual_association=sc["residual_assoc"],
                         label_prompt_normalised_score=sc["prompt_norm"], screening_version=SCREENING_VERSION,
                         file=v["file"]))
    write_tables(rows, excl)
    fam = {}
    for r in rows:
        fam[r["family"]] = fam.get(r["family"], 0) + 1
    T = dict(n_rows=len(rows), by_family=fam, n_excluded=len(excl), columns=TABLE_COLS)
    jdump(T, P["table"])
    return [P["table"], TABLE_CSV, TABLE_PQ, EXCL_CSV, VDIR], (
        f"vector table: {len(rows)} passing vectors (" + ", ".join(f"{k} {v}" for k, v in fam.items())
        + f"); excluded or failing {len(excl)}")


def write_tables(rows, excl):
    import csv
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(OUT, exist_ok=True)
    with open(TABLE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("N/A" if r.get(k) is None else r.get(k)) for k in TABLE_COLS})
    cols = {k: [r.get(k) for r in rows] for k in TABLE_COLS}
    pq.write_table(pa.table(cols) if rows else pa.table({k: pa.array([], pa.string()) for k in TABLE_COLS}), TABLE_PQ)
    keys = ["vector_id", "family", "label", "category", "reason"]
    with open(EXCL_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["details"])
        w.writeheader()
        for e in excl:
            w.writerow({**{k: e.get(k, "N/A") for k in keys},
                        "details": json.dumps({k: v for k, v in e.items() if k not in keys}) or "N/A"})


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    import report_30a
    paths = report_30a.write(OUT, reason)
    return ([] if SMOKE else paths), "results file"


def stage_end():
    if SMOKE:
        return [], "smoke"
    paths = ["PHASE30A_RESULTS.md", "PHASE30A_DISCLOSURES.md", "PHASE30A_AMENDMENTS.md", "runs/phase30a",
             "pipeline_30a.py", "matching30a.py", "report_30a.py", "run_30a.sh", "monitor_30a.sh", VREL]
    set_status("end", state="done", note="pushing; then bundle; the pod is left running (spec §11)")
    push([os.path.join(REPO_DIR, p) for p in paths] + [STATUS], "end: results and data")
    ok, head = verify_remote()
    branches = git("for-each-ref", "--format=%(refname:short)", "refs/heads").stdout.split()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    bstate = {}
    for b in branches:
        loc = git("rev-parse", b).stdout.strip()
        if remote_head(b) != loc:
            subprocess.run(["timeout", "600", "git", "push", "-q", "origin", f"{b}:refs/heads/{b}"], cwd=REPO_DIR,
                           env=env, capture_output=True)
        bstate[b] = remote_head(b) == loc
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase30a_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase30a.bundle")
    r = git("bundle", "create", tmp, f"^{BUNDLE_BASE}", BRANCH, check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git("bundle", "verify", out, check=False)
    bundle_ok = r.returncode == 0 and v.returncode == 0
    unpushed = [b for b, s in bstate.items() if not s]
    overnight(f"30a end: branch `{BRANCH}` {head[:7]} remote verified={ok}; local branches not matching the remote: "
              f"{unpushed or 'none'}; bundle {out} {'verified' if bundle_ok else 'FAILED'}; pod left running")
    if not (ok and bundle_ok and not unpushed):
        blocked(f"end: push verified={ok}, bundle verified={bundle_ok}, unpushed branches {unpushed} "
                f"{r.stderr[-200:]} {v.stderr[-200:]}")
    return [], "done"


STAGES = [("prereg", stage_prereg), ("sources", stage_sources), ("questions", stage_questions), ("norms", stage_norms),
          ("negatives", stage_negatives), ("pilot_build", stage_pilot_build), ("imports", stage_imports),
          ("pilot_strength", lambda: stage_strength("pilot")), ("pilot_screen", lambda: stage_screen("pilot")),
          ("pilot_decide", stage_pilot_decide), ("rest_build", stage_rest_build),
          ("rest_strength", stage_rest_strength), ("rest_screen", stage_rest_screen), ("table", stage_table),
          ("report", stage_report), ("end", stage_end)]


def run_stage(name, fn):
    set_status(name, state="started")
    t0 = time.time()
    paths, msg = fn()
    if name == "end":
        return
    set_status(name, state="done", note=msg, seconds=time.time() - t0)
    push(paths + [STATUS], f"stage {name}: {msg}"[:200])


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    if only:
        run_stage(only, dict(STAGES)[only])
        return
    for name, _ in STAGES:
        if status().get(name, {}).get("state") == "done":
            continue
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), name]).returncode
        if rc != 0:
            log(f"stage {name} exited with {rc}")
            sys.exit(rc)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001
        open(os.path.join(REPO_DIR, "PHASE30A_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
