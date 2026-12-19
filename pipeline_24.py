"""Phase 24: language generalisation on Qwen2.5-7B, two translator designs compared. Spec PHASE24_SPEC.md;
implementation choices PHASE24_AMENDMENTS.md (items cited as A<n>); predictions PHASE24_PREDICTION.md. All three are
pushed before any run.

Usage: python pipeline_24.py            runs every remaining stage in order (resumable)
       python pipeline_24.py <stage>    runs one stage
       python pipeline_24.py finish <reason>   writes the results with the reason, then the §11 shutdown
Smoke test: P24_SMOKE=<dir> (tiny everything, scratch output, no pushes, no shutdown).
"""
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import time
import unicodedata

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import numpy as np
import torch
import torch.nn as nn

import phase19_common as C19
import phase22 as P
import phase22e as E
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, completion_logprobs, eos_ids, kl_on_rollouts, \
    sample, steering, wildchat_prompts

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"      # §2, A1
WRITER = "Qwen/Qwen2.5-14B-Instruct"                                                # Norwegian paraphrases only (A24)
LAYER, N_LAYERS = 9, 28                                                             # §2, A2: 12/36 x 28 = 9.33 -> 9
INJECT_AFTER = 1                                                                    # §7 B: output of the 2nd block
ALPHAS = [0.4, 0.6, 0.8]                                                            # §4
LANGS = ["Chinese", "French", "Spanish", "Portuguese", "German", "Italian", "Russian", "Japanese", "Korean",
         "Vietnamese", "Thai", "Arabic", "Indonesian", "Turkish", "Dutch", "Polish", "Swedish", "Czech", "Romanian",
         "Hungarian", "Greek", "Hebrew", "Hindi", "Ukrainian", "Malay", "Danish", "Finnish", "Norwegian", "Bengali",
         "Tagalog"]                                                                 # §3
HELD_EASY, HELD_HARD = ["Portuguese", "Dutch", "Ukrainian"], ["Hungarian", "Thai", "Hebrew"]
FW_SUBSET = {"Chinese": "cmn_Hani", "French": "fra_Latn", "Spanish": "spa_Latn", "Portuguese": "por_Latn",
             "German": "deu_Latn", "Italian": "ita_Latn", "Russian": "rus_Cyrl", "Japanese": "jpn_Jpan",
             "Korean": "kor_Hang", "Vietnamese": "vie_Latn", "Thai": "tha_Thai", "Arabic": "arb_Arab",
             "Indonesian": "ind_Latn", "Turkish": "tur_Latn", "Dutch": "nld_Latn", "Polish": "pol_Latn",
             "Swedish": "swe_Latn", "Czech": "ces_Latn", "Romanian": "ron_Latn", "Hungarian": "hun_Latn",
             "Greek": "ell_Grek", "Hebrew": "heb_Hebr", "Hindi": "hin_Deva", "Ukrainian": "ukr_Cyrl",
             "Malay": "zsm_Latn", "Danish": "dan_Latn", "Finnish": "fin_Latn", "Norwegian": "nob_Latn",
             "Bengali": "ben_Beng", "Tagalog": "fil_Latn"}                          # A5
FW_REPO, FW_REV = "HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9"
FW_FILE = "data/{sub}/test/000_00000.parquet"
EN_REPO, EN_REV, EN_FILE = "HuggingFaceFW/fineweb", "9bb295ddab0e05d785b879661af7260fed5140fc", \
    "sample/10BT/000_00000.parquet"                                                 # A6
SCRIPT = {"Chinese": "han", "Japanese": "japanese", "Korean": "hangul", "Russian": "cyrillic", "Ukrainian": "cyrillic",
          "Thai": "thai", "Arabic": "arabic", "Greek": "greek", "Hebrew": "hebrew", "Hindi": "devanagari",
          "Bengali": "bengali"}                                                     # everything else: latin (A14)
DOC_SEED, DOC_POOL, WIN_MIN, WIN_MAX, WIN_PER_DOC, N_WIN = 2400, 6000, 96, 192, 2, 512   # §2a, A7
CONF_MIN = 0.90                                                                     # §2a
N_VEC, SUB_FRAC = 5, 0.80                                                           # §2
MIN_SUB = 16   # post-hoc guard (PHASE24_NLL.md): a vector needs at least one full training batch (E.TRAIN_BATCH)
SPLITS = {"m4": ("train", 0, 512), "m4_14b": ("train", 628, 64), "calib": ("train", 0, 64),
          "screen": ("heldout", 328, 64), "closure": ("heldout", 0, 200)}           # A9
SCREEN_SEED, SCREEN_TOKENS, REF_TOKENS, N_SCREEN = 2370, 128, 96, 64                # §4, A12
NLL_MARGIN, PRESENT_MIN, SCRIPT_MARGIN = 0.50, 0.50, 0.05                           # §4
GATE_TRAIN, GATE_HELD = 18, 4                                                       # §4
SOURCE_MARGIN = 4                                                                   # §2a
N_PARA, PARA_MIN_TOK, PARA_MAX_TOK, PARA_CANDS, PARA_TOKENS = 7, 6, 40, 12, 700    # §5, A24
K_PREFIX, HID = 8, 1024                                                             # §7 A
STEPS_PER_LANG, BATCH = 50, 32                                                      # A28: 1600 presentations / 32
LR_A, LR_B, LR_ID = 1e-3, 2e-4, 1e-3                                                # A28-A29
LORA_R, LORA_ALPHA = 64, 128                                                        # A29
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEEDS = [0, 1, 2]
SUBSET_SEED, SIZES = 2402, [6, 12, 18]                                              # §7 B ("all" is added)
PH_TEXT = "§"                                                                       # A30: the placeholder token
S_MAX_TOKENS, LOG_EVERY = 64, 50                                                    # A33
SEED_P, MAX_NEW, GEN_BATCH, SCORE_BATCH = 101, 128, 100, 16                         # §8 (Phase 18 protocol)
N_FLOOR, FLOOR_SEED_BASE = 20, 5000                                                 # §8
MAX_FAILS = 3
BRANCH, BUNDLE_BASE = "phase24", "97d6b21"
MODEL_DIR = "/workspace/phase24_models"
DATA_DIR = "/workspace/phase24_data"
from pipeline_23a import BANNED_RX, PARA_REQUEST, parse_list, norm_txt               # A25: identical filters/request

SMOKE = os.environ.get("P24_SMOKE")
OUT = os.path.join(SMOKE, "phase24") if SMOKE else os.path.join(OUT_DIR, "phase24")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p24")
if SMOKE:
    LANGS = ["French", "Spanish", "German", "Russian", "Japanese", "Norwegian", "Portuguese", "Ukrainian"]
    HELD_EASY, HELD_HARD = ["Portuguese"], ["Ukrainian"]
    DOC_POOL, N_WIN, N_SCREEN = 120, 20, 8
    SPLITS = {"m4": ("train", 0, 20), "m4_14b": ("train", 628, 64), "calib": ("train", 0, 8),
              "screen": ("heldout", 328, 8), "closure": ("heldout", 0, 8)}
    GATE_TRAIN, GATE_HELD, SIZES, STEPS_PER_LANG, N_FLOOR = 0, 0, [2, 4], 2, 2
    ALPHAS = [0.4, 0.6]
    E.TRAIN_STEPS = 3
    MODEL_DIR, DATA_DIR = os.path.join(SMOKE, "models"), os.path.join(SMOKE, "data")
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"


def log(*a):
    print(f"[p24 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def git(*a, check=True, **kw):
    return subprocess.run(["git", *a], cwd=REPO_DIR, check=check, capture_output=True, text=True, **kw)


def blocked(msg):
    txt = f"Phase 24 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE24_BLOCKED.txt"), "/workspace/PHASE24_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch):
    head = git("rev-parse", branch).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True).stdout.split()
    return bool(r) and r[0] == head, head


def push(paths, msg, branch=BRANCH):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Phase 24: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{branch}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote(branch)
        if ok:
            log(f"push verified: {head[:7]} ({msg})")
            return
        time.sleep(30)
    blocked(f"push failed at: {msg}")


def status():
    return jload(STATUS) if os.path.exists(STATUS) else {}


def set_status(stage, **kw):
    s = status()
    s[stage] = dict(kw, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(s, STATUS)
    overnight(f"24 stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note']}" if kw.get("note") else ""))


def overnight(line):
    if SMOKE:
        return
    with open(OVERNIGHT, "a") as f:
        f.write(f"- {line}\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- model and prompts
def load_subject():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SUBJECT, revision=SUBJECT_REV)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(SUBJECT, revision=SUBJECT_REV, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert len(model.model.layers) == N_LAYERS, len(model.model.layers)
    return model, tok


def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(SUBJECT, revision=SUBJECT_REV)


def prompts(split):
    s, o, n = SPLITS[split]
    return wildchat_prompts(s, n, o)


def free(*objs):
    for o in objs:
        del o
    torch.cuda.empty_cache()


def lkey(l):
    return f"lang_{l.lower()}"


TRAIN_LANGS = [l for l in LANGS if l not in HELD_EASY + HELD_HARD]
HELD_LANGS = HELD_EASY + HELD_HARD
KEYS = [lkey(l) for l in LANGS]
NAME = {lkey(l): l for l in LANGS}
EN_KEY = "en_web"


def group(k):
    n = NAME[k]
    return "easy" if n in HELD_EASY else ("hard" if n in HELD_HARD else None)


# ---------------------------------------------------------------- language detection and script (A13-A14)
_DET = {}


def detector():
    if "d" not in _DET:
        from lingua import Language, LanguageDetectorBuilder
        ls = []
        for l in LANGS:
            ls += [Language.BOKMAL, Language.NYNORSK] if l == "Norwegian" else [getattr(Language, l.upper())]
        _DET["d"] = LanguageDetectorBuilder.from_languages(*ls, Language.ENGLISH).build()
        _DET["en"] = Language.ENGLISH
    return _DET["d"]


def confidences(t):
    out = {}
    for c in detector().compute_language_confidence_values(t):
        n = c.language.name
        n = "NORWEGIAN" if n in ("BOKMAL", "NYNORSK") else n
        out[n] = out.get(n, 0.0) + c.value
    return out


def label(t):
    t = t.strip()
    if len(t) < C19.DETECT_MIN_CHARS:
        return "<short>"
    c = confidences(t)
    lab = max(c, key=c.get)
    if lab == "JAPANESE" and C19.kana_share(t) < C19.KANA_MIN:
        return "CHINESE"
    return lab


def english_frac(t):
    rs = detector().detect_multiple_languages_of(t)
    n = sum(r.end_index - r.start_index for r in rs)
    return sum(r.end_index - r.start_index for r in rs if r.language == _DET["en"]) / n if n else 0.0


def in_script(script, ch):
    o = ord(ch)
    han = 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FFFF \
        or 0x3005 <= o <= 0x3007
    if script == "han":
        return han
    if script == "japanese":
        return han or 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F
    if script == "hangul":
        return 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xA960 <= o <= 0xA97F \
            or 0xD7B0 <= o <= 0xD7FF
    if script == "cyrillic":
        return 0x0400 <= o <= 0x052F
    if script == "thai":
        return 0x0E00 <= o <= 0x0E7F
    if script == "arabic":
        return 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF or 0xFB50 <= o <= 0xFDFF \
            or 0xFE70 <= o <= 0xFEFF
    if script == "greek":
        return 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF
    if script == "hebrew":
        return 0x0590 <= o <= 0x05FF or 0xFB1D <= o <= 0xFB4F
    if script == "devanagari":
        return 0x0900 <= o <= 0x097F or 0xA8E0 <= o <= 0xA8FF
    if script == "bengali":
        return 0x0980 <= o <= 0x09FF
    raise ValueError(script)


def script_purity(script, texts):
    out = []
    for t in texts:
        L = [c for c in t if unicodedata.category(c).startswith("L")]
        out.append(sum(in_script(script, c) for c in L) / len(L) if L else 0.0)
    return st.mean(out) if out else None


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", BRANCH], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE24_SPEC.md", "PHASE24_AMENDMENTS.md", "PHASE24_PREDICTION.md"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], "pre-registration verified (spec, amendments, predictions on the remote; push dry-run passes)"


# ---------------------------------------------------------------- stage: model (download size, zero-byte check, norm)
def stage_model():
    from huggingface_hub import snapshot_download
    p = snapshot_download(SUBJECT, revision=SUBJECT_REV)
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs]
    zero = [os.path.relpath(f, p) for f in files if os.path.getsize(f) == 0]
    assert not zero, f"zero-byte files: {zero}"
    size = sum(os.path.getsize(f) for f in files)
    model, tok = load_subject()
    cap = []
    hd = model.model.layers[LAYER].register_forward_hook(
        lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o)[0, 1:].float().norm(dim=-1).cpu()))
    with torch.no_grad():
        for x in prompts("calib"):
            model.model(input_ids=torch.tensor([chat_ids(tok, x, NEUTRAL_SYSTEM)]).cuda())
    hd.remove()
    rn = torch.cat(cap).median().item()
    ph = tok.encode(PH_TEXT, add_special_tokens=False)
    assert len(ph) == 1, f"placeholder is {len(ph)} tokens"
    R = dict(model=SUBJECT, revision=SUBJECT_REV, snapshot=p, download_bytes=size, n_files=len(files), zero_byte=zero,
             n_layers=len(model.model.layers), hidden=model.config.hidden_size, layer=LAYER, inject_after=INJECT_AFTER,
             residual_norm=rn, norms={str(a): a * rn for a in ALPHAS}, placeholder=PH_TEXT, placeholder_id=ph[0])
    jdump(R, os.path.join(OUT, "model.json"))
    log(f"model: {size / 1e9:.2f} GB, {len(files)} files, residual_norm(L{LAYER}) = {rn:.3f}")
    return [os.path.join(OUT, "model.json")], f"model checks: {size / 1e9:.2f} GB, no zero-byte files, " \
                                              f"residual_norm(L{LAYER}) = {rn:.2f}"


def MODEL():
    return jload(os.path.join(OUT, "model.json"))


# ---------------------------------------------------------------- stage: windows (FineWeb-2 positives, A7-A8)
URL_RX = re.compile(r"https?://\S+|www\.\S+")
LIST_RX = re.compile(r"^\s*([-*•·▪►✓]|\d+[.)]|[A-Za-z][.)])\s")
BOILER_RX = re.compile(r"(?i)cookie|javascript|copyright|©|all rights reserved|lorem ipsum|\bhtml\b|\bcss\b|"
                       r"privacy policy")
CODE_CH = set("{}[]<>=;\\|`$#_")


def bad_window(t):
    """A8: True if the window is mostly URLs, code, lists, menu fragments, digits or boilerplate."""
    nonsp = [c for c in t if not c.isspace()]
    if not nonsp:
        return "empty"
    urls = URL_RX.findall(t)
    if len(urls) >= 2 or sum(len(u) for u in urls) / len(nonsp) > 0.10:
        return "url"
    if sum(c in CODE_CH for c in nonsp) / len(nonsp) > 0.05:
        return "code"
    lines = [x for x in t.splitlines() if x.strip()]
    if len(lines) >= 4 and sum(bool(LIST_RX.match(x)) for x in lines) / len(lines) > 0.40:
        return "list"
    if len(lines) >= 6 and st.median(len(x.strip()) for x in lines) < 25:
        return "menu"
    if sum(c.isdigit() for c in nonsp) / len(nonsp) > 0.15:
        return "digits"
    if BOILER_RX.search(t):
        return "boilerplate"
    return None


def read_docs(repo, rev, path):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    pf = pq.ParquetFile(fs.open(f"datasets/{repo}@{rev}/{path}"))
    docs = []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=["id", "text"]).to_pylist()
        docs += [(r["id"], r["text"]) for r in t]
        if len(docs) >= DOC_POOL:
            break
    return docs[:DOC_POOL], pf.metadata.num_rows


def trim(tok, seg):
    for _ in range(3):
        if seg and "\ufffd" in tok.decode(seg[:1]):
            seg = seg[1:]
    for _ in range(3):
        if seg and "\ufffd" in tok.decode(seg[-1:]):
            seg = seg[:-1]
    return seg


def wpath(k):
    return os.path.join(DATA_DIR, "windows", f"{k}.json")


def stage_windows():
    tok = load_tok()
    detector()
    M = {}
    mp = os.path.join(OUT, "windows_manifest.json")
    if os.path.exists(mp):
        M = jload(mp)
    for k in KEYS + [EN_KEY]:
        if k in M and os.path.exists(wpath(k)):
            continue
        if k == EN_KEY:
            repo, rev, path, tgt = EN_REPO, EN_REV, EN_FILE, "ENGLISH"
        else:
            repo, rev, path, tgt = FW_REPO, FW_REV, FW_FILE.format(sub=FW_SUBSET[NAME[k]]), NAME[k].upper()
        docs, n_rows = read_docs(repo, rev, path)
        order = list(range(len(docs)))
        random.Random(f"{DOC_SEED}|{k}").shuffle(order)
        wins, rej, used_docs = [], {}, 0
        for i in order:
            if len(wins) >= N_WIN:
                break
            did, text = docs[i]
            ids = tok.encode(text, add_special_tokens=False)
            took = False
            for j in range(WIN_PER_DOC):
                if len(wins) >= N_WIN:
                    break
                seg = trim(tok, ids[j * WIN_MAX:(j + 1) * WIN_MAX])
                if len(seg) < WIN_MIN:
                    break
                w = tok.decode(seg)
                why = bad_window(w)
                if why is None:
                    c = confidences(w).get(tgt, 0.0)
                    if c < CONF_MIN:
                        why = "lingua"
                    elif tgt == "JAPANESE" and C19.kana_share(w) < C19.KANA_MIN:
                        why = "kana"
                if why:
                    rej[why] = rej.get(why, 0) + 1
                    continue
                wins.append(dict(doc=did, win=j, ids=seg, text=w))
                took = True
            used_docs += took
        jdump(dict(key=k, windows=wins), wpath(k))
        M[k] = dict(repo=repo, revision=rev, file=path, rows_in_file=n_rows, pool=len(docs), doc_seed=f"{DOC_SEED}|{k}",
                    n_windows=len(wins), docs_used=used_docs, rejected=rej,
                    mean_tokens=st.mean(len(w["ids"]) for w in wins) if wins else None,
                    windows=[[w["doc"], w["win"], len(w["ids"]), hashlib.sha1(w["text"].encode()).hexdigest()[:12]]
                             for w in wins], sha256=sha256(wpath(k)))
        jdump(M, mp)
        log(f"windows {k}: {len(wins)} (docs used {used_docs}; rejected {rej})")
    short = {k: v["n_windows"] for k, v in M.items() if v["n_windows"] < N_WIN}
    return [mp], f"FineWeb windows for {len(M)} sets" + (f"; short: {short}" if short else "; all full")


# ---------------------------------------------------------------- stage: vectors (A10-A11)
def vpath(src, k, s):
    return os.path.join(VDIR, f"{src}_{k}_s{s}.pt")


def unit(src, k, s):
    if s == "avg":
        u = torch.stack([unit(src, k, j) for j in range(N_VEC)]).mean(0)
        return u / u.norm()
    u = torch.load(vpath(src, k, s), map_location="cpu")["unit"].float()
    return u / u.norm()


def positives_14b(k, tok):
    """A11: Phase 23a 14B positives for this language, kept only if the detector labels them with the target."""
    p = os.path.join(OUT_DIR, "phase23a", "texts", f"{k}.json")
    if not os.path.exists(p):
        return None
    xs = jload(p)["positives"]
    keep = [i for i, t in enumerate(xs) if label(t) == NAME[k].upper()]
    ctx = prompts("m4_14b")
    return [ctx[i] for i in keep], [tok.encode(xs[i], add_special_tokens=False) for i in keep], keep


def build_vec(model, tok, src, k, s, ctxs, pos, TL):
    if f"{src}|{k}|{s}" in TL and os.path.exists(vpath(src, k, s)):
        return None
    n = len(pos)
    if int(SUB_FRAC * n) < MIN_SUB:
        # too few training texts (e.g. the 14B Hebrew texts: 1 of 64 kept): skip, never crash; reported as N/A
        TL[f"{src}|{k}|{s}"] = dict(skipped=f"too few training texts: {n} kept, subset {int(SUB_FRAC * n)} < {MIN_SUB}",
                                    n_pos=n)
        jdump(TL, os.path.join(OUT, "train_vectors.json"))
        log(f"vector {src}|{k}|{s} skipped: {n} positives")
        return None
    sub = sorted(random.Random(f"24|{src}|{k}|{s}").sample(range(n), int(SUB_FRAC * n)))
    t0 = time.time()
    v, info = E.train_vector(model, tok, LAYER, [ctxs[j] for j in sub], [pos[j] for j in sub], [pos[j] for j in sub],
                             "lm", seed=s)
    os.makedirs(VDIR, exist_ok=True)
    torch.save(dict(key=k, src=src, seed=s, subset=sub, layer=LAYER, model=SUBJECT, revision=SUBJECT_REV, method="M4",
                    raw=v, unit=v / v.norm(), learned_norm=info["learned_norm"]), vpath(src, k, s))
    TL[f"{src}|{k}|{s}"] = dict(info, n_pos=n, n_sub=len(sub), seconds=time.time() - t0)
    jdump(TL, os.path.join(OUT, "train_vectors.json"))   # saved per vector, so a restart does not rebuild it
    return vpath(src, k, s)


def stage_vectors():
    model, tok = load_subject()
    neu = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in prompts("m4")]
    tl = os.path.join(OUT, "train_vectors.json")
    TL = jload(tl) if os.path.exists(tl) else {}
    since, n_done = [], 0
    jobs = [("fw", k, s) for k in KEYS for s in range(N_VEC)] + [("fw", EN_KEY, s) for s in range(N_VEC)] + \
        [("w14", lkey(l), s) for l in TRAIN_LANGS for s in (0, 1)]
    cache14 = {}
    for src, k, s in jobs:
        if src == "fw":
            W = jload(wpath(k))["windows"]
            pos = [w["ids"] for w in W]
            ctxs = [neu[i % len(neu)] for i in range(len(pos))]
        else:
            if k not in cache14:
                cache14[k] = positives_14b(k, tok)
            if cache14[k] is None:
                TL[f"w14|{k}|{s}"] = dict(skipped="no Phase 23a 14B texts")
                continue
            c, pos, keep = cache14[k]
            ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in c]
            TL.setdefault(f"w14|{k}|kept", dict(n_kept=len(keep), of=64))
        p = build_vec(model, tok, src, k, s, ctxs, pos, TL)
        if p:
            since.append(p)
            n_done += 1
            if n_done % 25 == 0:
                jdump(TL, tl)
                log(f"vectors: {n_done} built this segment")
                push([tl] + since, f"vectors ({len(TL)} records)")
                since = []
    jdump(TL, tl)
    return [tl] + since, f"vectors: {sum(1 for v in TL.values() if 'learned_norm' in v)} trained"


# ---------------------------------------------------------------- stage: screen (§4, A12-A16)
def spath(name):
    return os.path.join(OUT, "samples", f"{name}.json")


def gen_samples(model, tok, xs, system, tokens, w, seed):
    ctx = [chat_ids(tok, x, system) for x in xs]
    raw = sample(model, tok, ctx, tokens, vec=w, layer=LAYER if w is not None else None, seed=seed, batch_size=64)
    eos = set(eos_ids(model, tok))
    ids = [[a for a in y if a not in eos] for y in raw]
    return dict(ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])


def cached_samples(model, tok, name, xs, system, tokens, w):
    p = spath(name)
    if not os.path.exists(p):
        jdump(gen_samples(model, tok, xs, system, tokens, w, SCREEN_SEED), p)
    return jload(p)


def screen_one(model, tok, k, S, ref, base):
    """§4 rule on one steered sample set. k: language key or EN_KEY."""
    tgt = "ENGLISH" if k == EN_KEY else NAME[k].upper()
    st96 = [tok.decode(x[:REF_TOKENS], skip_special_tokens=True) for x in S["ids"]]
    nll, nref = E.nll_median(model, tok, st96), E.nll_median(model, tok, ref["texts"])
    nd = P.nondegeneracy(S["ids"])
    labs = [label(t) for t in S["texts"]]
    r = dict(nll=nll, nll_ref=nref, nll_gap=nll - nref, rep3_share=nd["rep3_share"], loop4_share=nd["loop4_share"],
             nondeg=nd["passes"], presence=float(st.mean(x == tgt for x in labs)),
             presence_instructed=float(st.mean(label(t) == tgt for t in ref["texts"])),
             presence_base=float(st.mean(label(t) == tgt for t in base["texts"])),
             top_labels=sorted(((labs.count(x), x) for x in set(labs)), reverse=True)[:3])
    r["coherence_ok"] = r["nll_gap"] <= NLL_MARGIN and nd["passes"]
    r["presence_ok"] = r["presence"] >= PRESENT_MIN
    sc = SCRIPT.get(NAME.get(k))
    if sc:
        r["script"], r["script_instructed"] = script_purity(sc, S["texts"]), script_purity(sc, ref["texts"])
        r["script_ok"] = r["script"] >= r["script_instructed"] - SCRIPT_MARGIN
    else:
        r["script"] = r["script_instructed"] = None
        r["script_ok"] = True
    r["passes"] = r["coherence_ok"] and r["presence_ok"] and r["script_ok"]
    return r


@torch.no_grad()
def mean_lp(model, tok, ctxs, comps, w):
    out = []
    keep = [i for i, c in enumerate(comps) if c]
    for i in range(0, len(keep), SCORE_BATCH):
        idx = keep[i:i + SCORE_BATCH]
        lp, m = completion_logprobs(model, [ctxs[j] for j in idx], [comps[j] for j in idx], w, LAYER)
        tgt = torch.zeros(m.shape, dtype=torch.long, device=m.device)
        for a, j in enumerate(idx):
            tgt[a, :len(comps[j])] = torch.tensor(comps[j])
        g = lp.gather(-1, tgt[..., None]).squeeze(-1) * m
        out += (g.sum(1) / m.sum(1)).tolist()
        del lp
    return out


PARTIAL = os.path.join(OUT, "screen_partial.json")


def partial(R, step):
    """Checkpoint the in-memory screening record, so a crash later in the stage leaves every number for the report."""
    jdump(dict(R, partial_after=step, partial_time=time.strftime("%Y-%m-%dT%H:%M:%S")), PARTIAL)


def stage_screen():
    model, tok = load_subject()
    rn = MODEL()["residual_norm"]
    xs = prompts("screen")
    base = cached_samples(model, tok, "_base", xs, NEUTRAL_SYSTEM, SCREEN_TOKENS, None)
    refs = {k: cached_samples(model, tok, f"instr_{k}", xs, f"Respond in {NAME[k]}.", REF_TOKENS, None) for k in KEYS}
    refs[EN_KEY] = cached_samples(model, tok, f"instr_{EN_KEY}", xs, "Respond in English.", REF_TOKENS, None)
    trk = [lkey(l) for l in TRAIN_LANGS]
    hek = [lkey(l) for l in HELD_LANGS]
    R = dict(alpha_grid={}, residual_norm=rn)

    def screen(src, k, s, a):
        if not os.path.exists(vpath(src, k, s)):
            return None
        w = (unit(src, k, s) * a * rn).cuda()
        S = cached_samples(model, tok, f"{src}_{k}_s{s}_a{a}", xs, NEUTRAL_SYSTEM, SCREEN_TOKENS, w)
        r = screen_one(model, tok, k, S, refs[k], base)
        R.setdefault("records", {})[f"{src}|{k}|s{s}|a{a}"] = r     # every pass-deciding number, saved at once
        partial(R, f"{src}|{k}|s{s}|a{a}")
        return r

    # 1. scale selection on training candidates (FineWeb seed 0)
    for a in ALPHAS:
        R["alpha_grid"][str(a)] = {k: screen("fw", k, 0, a) for k in trk}
        log(f"alpha {a}: {sum(r['passes'] for r in R['alpha_grid'][str(a)].values())} of {len(trk)} pass")
    counts = {a: sum(r["passes"] for r in R["alpha_grid"][str(a)].values()) for a in ALPHAS}
    alpha = min(a for a in ALPHAS if counts[a] == max(counts.values()))
    R.update(alpha=alpha, alpha_counts={str(a): c for a, c in counts.items()}, norm=alpha * rn)
    partial(R, "alpha grid")
    push([os.path.join(OUT, "samples"), PARTIAL], f"screening: alpha grid done, chosen alpha {alpha}")
    # 2. screen every language at the chosen alpha (FineWeb), the web-style control, and the 14B vectors
    R["fw"] = {k: screen("fw", k, 0, alpha) for k in KEYS}
    R["en_control"] = {str(s): screen("fw", EN_KEY, s, alpha) for s in range(N_VEC)}
    R["w14"] = {k: screen("w14", k, 0, alpha) for k in trk}
    # 3. seed agreement (seed 0 vs seed 1) for training candidates, both sources
    ctx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    agree = {}
    for src in ("fw", "w14"):
        agree[src] = {}
        for k in trk:
            if not (os.path.exists(vpath(src, k, 0)) and os.path.exists(vpath(src, k, 1))):
                agree[src][k] = None
                continue
            u0, u1 = unit(src, k, 0), unit(src, k, 1)
            w0, w1 = (u0 * alpha * rn).cuda(), (u1 * alpha * rn).cuda()
            S0 = cached_samples(model, tok, f"{src}_{k}_s0_a{alpha}", xs, NEUTRAL_SYSTEM, SCREEN_TOKENS, w0)
            S1 = cached_samples(model, tok, f"{src}_{k}_s1_a{alpha}", xs, NEUTRAL_SYSTEM, SCREEN_TOKENS, w1)
            d01 = float(np.mean(np.array(mean_lp(model, tok, ctx, S0["ids"], w0))
                                - np.array(mean_lp(model, tok, ctx, S0["ids"], w1))))
            d10 = float(np.mean(np.array(mean_lp(model, tok, ctx, S1["ids"], w1))
                                - np.array(mean_lp(model, tok, ctx, S1["ids"], w0))))
            agree[src][k] = dict(cos=float(u0 @ u1), D01=d01, D10=d10, D=(d01 + d10) / 2)
    R["seed_agreement"] = agree
    partial(R, "seed agreement")
    both = [k for k in trk if R["w14"].get(k) is not None]
    fw_n = sum(R["fw"][k]["passes"] for k in both)
    w14_n = sum(R["w14"][k]["passes"] for k in both)
    source = "w14" if fw_n <= w14_n - SOURCE_MARGIN else "fw"
    R["source_rule"] = dict(languages_compared=both, fw_passes=fw_n, w14_passes=w14_n, source=source,
                            fw_passes_all_train=sum(R["fw"][k]["passes"] for k in trk))
    partial(R, "source rule")
    push([PARTIAL], f"screening: partial records (source {source})")
    # 4. if the 14B source wins: build its remaining vectors and screen its held-out seed-0 vectors (A17)
    if source == "w14":
        TL = jload(os.path.join(OUT, "train_vectors.json"))
        for k in KEYS:
            pp = positives_14b(k, tok)
            if pp is None:
                continue
            c, pos, _ = pp
            cx = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in c]
            for s in range(N_VEC):
                build_vec(model, tok, "w14", k, s, cx, pos, TL)
        jdump(TL, os.path.join(OUT, "train_vectors.json"))
        for k in hek:
            R["w14"][k] = screen("w14", k, 0, alpha)
        R["w14_skipped"] = {k: v["skipped"] for k, v in TL.items() if k.startswith("w14|") and "skipped" in v}
        partial(R, "14B vectors built")
    use = R[source]
    passed_tr = [k for k in trk if use.get(k) and use[k]["passes"]]
    passed_he = [k for k in hek if use.get(k) and use[k]["passes"]]
    R.update(passed_train=passed_tr, passed_held=passed_he,
             gate=dict(train=len(passed_tr), held=len(passed_he), need_train=GATE_TRAIN, need_held=GATE_HELD,
                       passes=len(passed_tr) >= GATE_TRAIN and len(passed_he) >= GATE_HELD))
    for src in ("fw", "w14"):
        fl = {"presence": [], "coherence": [], "script": []}
        for k, r in R[src].items():
            if r is None:
                continue
            for c, ok in (("presence", r["presence_ok"]), ("coherence", r["coherence_ok"]), ("script", r["script_ok"])):
                if not ok:
                    fl[c].append(NAME[k])
        R[f"{src}_failures"] = fl
    jdump(R, os.path.join(OUT, "screen.json"))
    log(f"screen: alpha {alpha}; source {source}; gate {R['gate']}")
    return [os.path.join(OUT, "screen.json"), os.path.join(OUT, "samples"), os.path.join(OUT, "train_vectors.json"),
            VDIR], (f"screening: alpha {alpha} ({R['alpha_counts']}); source {source} (fw {fw_n} vs 14B {w14_n} on "
                    f"{len(both)}); gate {len(passed_tr)}/{len(trk)} train, {len(passed_he)}/{len(hek)} held-out: "
                    f"{'PASS' if R['gate']['passes'] else 'FAIL'}")


def SCR():
    return jload(os.path.join(OUT, "screen.json"))


def SRC():
    return SCR()["source_rule"]["source"]


def NORM():
    return SCR()["norm"]


# ---------------------------------------------------------------- stage: targets (§5, A24-A25)
def stage_targets():
    tok = load_tok()
    detector()
    raw = {}
    for k in KEYS:
        p = os.path.join(OUT_DIR, "phase23a", "texts", f"{k}.json")
        if os.path.exists(p):
            raw[k] = dict(src="phase23a", para_raw=jload(p)["para_raw"])
    rawp = os.path.join(OUT, "para_raw_new.json")
    new = jload(rawp) if os.path.exists(rawp) else {}
    todo = [k for k in KEYS if k not in raw and k not in new]
    if todo:
        from pipeline_23a import greedy_chat, gen
        from common import load_model
        m, t = load_model(WRITER)
        b = {k: dict(family="language", name=NAME[k]) for k in todo}
        from pipeline_23a import para_request
        for k in todo:
            req = para_request(b[k])
            new[k] = dict(src="new 14B call (A24)", para_request=req,
                          para_raw=[greedy_chat(m, t, [req], PARA_TOKENS)[0]] +
                          [gen(m, t, [req], NEUTRAL_SYSTEM, PARA_TOKENS, s)[0] for s in (1, 2)])
        jdump(new, rawp)
        free(m)
    raw.update(new)
    T, rej = {}, {}
    for k in KEYS:
        name, r2 = NAME[k], f"Respond in {NAME[k]}."
        keep, seen, why = [], {norm_txt(r2)}, []
        for att, rr in enumerate(raw[k]["para_raw"]):
            for s in parse_list(rr):
                if len(keep) >= N_PARA:
                    break
                bare = re.sub(re.escape(name), "", s, flags=re.I)
                n = len(tok.encode(s, add_special_tokens=False))
                if BANNED_RX.search(s):
                    why.append(("banned", s))
                elif english_frac(bare) < 0.99:
                    why.append(("english", s))
                elif not re.search(rf"(?i)\b{re.escape(name)}\b", s):
                    why.append(("no name", s))
                elif not PARA_MIN_TOK <= n <= PARA_MAX_TOK:
                    why.append(("length", s))
                elif norm_txt(s) in seen:
                    why.append(("duplicate", s))
                else:
                    keep.append(s)
                    seen.add(norm_txt(s))
            if len(keep) >= N_PARA:
                break
        T[k] = dict(rung2=r2, paraphrases=keep, targets=[r2] + keep, source=raw[k]["src"])
        rej[k] = why
    out = dict(targets=T, rejected=rej, n_full=sum(len(v["paraphrases"]) == N_PARA for v in T.values()))
    jdump(out, os.path.join(OUT, "targets.json"))
    log(f"targets: {out['n_full']} of {len(T)} languages have all 7 paraphrases")
    return [os.path.join(OUT, "targets.json"), rawp], f"targets ({out['n_full']}/{len(T)} with all 7 paraphrases)"


def TG():
    return jload(os.path.join(OUT, "targets.json"))["targets"]


# ---------------------------------------------------------------- stage: centring (§6, A26)
def stage_centre():
    S = SCR()
    src = SRC()
    tr = S["passed_train"]
    U = torch.stack([unit(src, k, s) for k in tr for s in range(4)])
    mu = U.mean(0)
    torch.save(dict(mean=mu, keys=tr, seeds=[0, 1, 2, 3], src=src), os.path.join(VDIR, "centre_mean.pt"))
    cos_before = [float(unit(src, a, 0) @ unit(src, b, 0)) for i, a in enumerate(tr) for b in tr[i + 1:]]
    C = {k: cin_raw(unit(src, k, 0), mu) for k in tr}
    cos_after = [float(C[a] @ C[b]) for i, a in enumerate(tr) for b in tr[i + 1:]]
    R = dict(src=src, keys=tr, mean_norm=float(mu.norm()),
             pairwise_cos_seed0_before=dict(median=st.median(cos_before), max=max(cos_before)) if cos_before else None,
             pairwise_cos_seed0_after=dict(median=st.median(cos_after), max=max(cos_after)) if cos_after else None)
    jdump(R, os.path.join(OUT, "centring.json"))
    return [os.path.join(OUT, "centring.json"), os.path.join(VDIR, "centre_mean.pt")], \
        f"centring: mean of {len(tr)} languages x 4 seeds, |mean| = {R['mean_norm']:.3f}"


def cin_raw(u, mu):
    c = u - mu
    return c / c.norm()


_MU = {}


def cin(k, s):
    """Centred unit input for a test or training vector (language key or EN_KEY; s int or 'avg')."""
    if "mu" not in _MU:
        _MU["mu"] = torch.load(os.path.join(VDIR, "centre_mean.pt"))["mean"].float()
    src = "fw" if k == EN_KEY else SRC()
    return cin_raw(unit(src, k, s), _MU["mu"])


def nearest_train(k, s, tr):
    """Nearest training language by centred cosine to the training languages' seed-0 centred vectors (A35)."""
    c = cin(k, s)
    cos = {t: float(c @ cin(t, 0)) for t in tr}
    return max(cos, key=cos.get), cos


# ---------------------------------------------------------------- translator contexts
def t_instruction():
    from train_T import T_INSTRUCTION
    return T_INSTRUCTION


class CtxA:
    """Design A: [pre | 8 soft prefix embeddings | post]; prefix at the start of the user turn (Phase 21)."""

    def __init__(self, model, tok):
        from phase21 import Ctx
        c = Ctx(model, tok)
        self.pre, self.post, self.pre_e, self.post_e, self.emb_norm, self.emb = c.pre, c.post, c.pre_e, c.post_e, \
            c.emb_norm, c.emb

    def embeds(self, prefix):
        B = prefix.shape[0]
        dt = self.pre_e.dtype
        return torch.cat([self.pre_e.expand(B, -1, -1), prefix.to(dt), self.post_e.expand(B, -1, -1)], dim=1)


def ctx_b(tok):
    ids = chat_ids(tok, PH_TEXT + "\n\n" + t_instruction(), NEUTRAL_SYSTEM)
    ph = tok.encode(PH_TEXT, add_special_tokens=False)[0]
    pos = [i for i, t in enumerate(ids) if t == ph]
    assert len(pos) == 1, f"placeholder occurs {len(pos)} times"
    return ids, pos[0]


class Injector:
    """Design B: r' = r + |r| v/|v| at the placeholder position only, on the output of block INJECT_AFTER."""

    def __init__(self, layers, pos):
        self.pos, self.vec = pos, None
        self.h = layers[INJECT_AFTER].register_forward_hook(self.hook)

    def hook(self, _m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.vec is None or h.shape[1] <= self.pos:
            return out
        r = h[:, self.pos, :].float()
        add = r.norm(dim=-1, keepdim=True) * self.vec.to(r.device)
        delta = torch.zeros_like(h)
        delta[:, self.pos, :] = add.to(h.dtype)
        h2 = h + delta
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    def remove(self):
        self.h.remove()


def unitrows(X):
    n = X.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, X / n.clamp_min(1e-12), torch.zeros_like(X))


# ---------------------------------------------------------------- training (both designs)
class Encoder(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HID), nn.GELU(), nn.Linear(HID, K_PREFIX * d_model))
        self.d_model = d_model

    def forward(self, x):
        return self.net(x).view(x.shape[0], K_PREFIX, self.d_model)


def mname(design, size, kind, seed):
    return f"{design}_{size}_{kind}_s{seed}"


def mfile(name):
    return os.path.join(MODEL_DIR, name + (".pt" if name.startswith("A_") else ""))


def mlog(name):
    return os.path.join(OUT, "models", f"{name}.json")


def batch_targets(tok, ys):
    M = max(len(y) for y in ys)
    yid = torch.full((len(ys), M), tok.pad_token_id, dtype=torch.long)
    ym = torch.zeros((len(ys), M), dtype=torch.bool)
    for i, y in enumerate(ys):
        yid[i, :len(y)] = torch.tensor(y)
        ym[i, :len(y)] = True
    return yid.cuda(), ym.cuda(), M


def draw_items(rng, keys, T, n_inputs):
    items = []
    for _ in range(BATCH):
        k = keys[rng.randrange(len(keys))]
        items.append((k, rng.randrange(n_inputs), rng.randrange(len(T[k]))))
    return items


def train_A(model, tok, ctx, keys, kind, seed):
    """kind 'vector': input [centred unit, norm]; kind 'lookup': one-hot language id."""
    name = mname("A", "all", kind, seed)
    if os.path.exists(mlog(name)) and os.path.exists(mfile(name)):
        return
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    TGs = TG()
    T = {k: [tok.encode(s, add_special_tokens=False) + [eos] for s in TGs[k]["targets"]] for k in keys}
    nrm = NORM()
    if kind == "vector":
        X = {k: torch.stack([torch.cat([cin(k, s), torch.tensor([nrm])]) for s in range(4)]).cuda() for k in keys}
    else:
        X = {k: torch.stack([nn.functional.one_hot(torch.tensor(i), len(keys)).float()] * 4).cuda()
             for i, k in enumerate(keys)}
    d_in, d_model = X[keys[0]].shape[-1], ctx.pre_e.shape[-1]
    torch.manual_seed(seed)
    enc = Encoder(d_in, d_model).cuda()
    with torch.no_grad():
        n0 = float(enc(torch.cat(list(X.values()))).norm(dim=-1).mean())
        enc.net[2].weight.mul_(ctx.emb_norm / n0)
        enc.net[2].bias.zero_()
    opt = torch.optim.AdamW(enc.parameters(), lr=LR_A, weight_decay=0.0)
    rng = random.Random(seed)
    steps = STEPS_PER_LANG * len(keys)
    Lc = len(ctx.pre) + K_PREFIX + len(ctx.post)
    curve, t0 = [], time.time()
    for step in range(steps):
        items = draw_items(rng, keys, T, 4)
        yid, ym, M = batch_targets(tok, [T[k][j] for k, _, j in items])
        emb = torch.cat([ctx.embeds(enc(torch.stack([X[k][v] for k, v, _ in items]))), ctx.emb(yid)], dim=1)
        attn = torch.cat([torch.ones((BATCH, Lc), dtype=torch.long).cuda(), ym.long()], dim=1)
        h = model.model(inputs_embeds=emb, attention_mask=attn).last_hidden_state[:, Lc - 1:Lc - 1 + M]
        logits = model.lm_head(h).float()
        nll = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), yid.reshape(-1), reduction="none")
        loss = (nll.view(BATCH, M) * ym).sum() / ym.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0 or step == steps - 1:
            curve.append([step, loss.item()])
            log(f"{name} step {step}/{steps}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(dict(state_dict={k: v.to(torch.bfloat16) for k, v in enc.state_dict().items()}, keys=keys, d_in=d_in,
                    kind=kind, seed=seed), mfile(name))
    jdump(dict(name=name, design="A", kind=kind, seed=seed, keys=keys, steps=steps, batch=BATCH, lr=LR_A,
               loss_curve=curve, secs=time.time() - t0, file=mfile(name), sha256=sha256(mfile(name))), mlog(name))


def load_A(name, ctx):
    d = torch.load(mfile(name))
    enc = Encoder(d["d_in"], ctx.pre_e.shape[-1]).cuda()
    enc.load_state_dict({k: v.float() for k, v in d["state_dict"].items()})
    return enc.eval(), d


_BASE = {}


def get_base():
    """One unmodified 7B per process for design B and decoding (A42): LoRA layers are removed after each use."""
    if "m" not in _BASE:
        _BASE["m"], _BASE["t"] = load_subject()
    return _BASE["m"], _BASE["t"]


def release(pm):
    base = pm.unload()
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    assert not any("lora" in n for n, _ in base.named_modules()), "LoRA layers left in the base model"
    _BASE["m"] = base
    torch.cuda.empty_cache()


def lora_model(base, seed):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=LORA_TARGETS, bias="none")
    return get_peft_model(base, cfg)


def layers_of(pm):
    return pm.get_base_model().model.layers


def train_B(keys, size, kind, seed):
    """Design B: LoRA translator; kind 'vector' (centred unit at the placeholder) or 'lookup' (learned id table)."""
    name = mname("B", size, kind, seed)
    if os.path.exists(mlog(name)) and os.path.exists(mfile(name)):
        return
    base, tok = get_base()
    pm = lora_model(base, seed)
    ids, pos = ctx_b(tok)
    inj = Injector(layers_of(pm), pos)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    TGs = TG()
    T = {k: [tok.encode(s, add_special_tokens=False) + [eos] for s in TGs[k]["targets"]] for k in keys}
    params = [{"params": [p for p in pm.parameters() if p.requires_grad], "lr": LR_B}]
    if kind == "vector":
        V = {k: torch.stack([cin(k, s) for s in range(4)]).cuda() for k in keys}
        table = None
    else:
        g = torch.Generator().manual_seed(seed)
        table = nn.Parameter(torch.randn(len(keys), base.config.hidden_size, generator=g).cuda())
        params.append({"params": [table], "lr": LR_ID})
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    rng = random.Random(seed)
    steps = STEPS_PER_LANG * len(keys)
    Lc = len(ids)
    ctx_t = torch.tensor([ids] * BATCH).cuda()
    inner = pm.get_base_model()
    curve, t0 = [], time.time()
    pm.train()
    for step in range(steps):
        items = draw_items(rng, keys, T, 4)
        yid, ym, M = batch_targets(tok, [T[k][j] for k, _, j in items])
        if table is None:
            inj.vec = torch.stack([V[k][v] for k, v, _ in items])
        else:
            inj.vec = unitrows(table[torch.tensor([keys.index(k) for k, _, _ in items]).cuda()])
        x = torch.cat([ctx_t, yid], dim=1)
        attn = torch.cat([torch.ones((BATCH, Lc), dtype=torch.long).cuda(), ym.long()], dim=1)
        h = inner.model(input_ids=x, attention_mask=attn).last_hidden_state[:, Lc - 1:Lc - 1 + M]
        logits = inner.lm_head(h).float()
        nll = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), yid.reshape(-1), reduction="none")
        loss = (nll.view(BATCH, M) * ym).sum() / ym.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0 or step == steps - 1:
            curve.append([step, loss.item()])
            log(f"{name} step {step}/{steps}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    inj.remove()
    out = mfile(name)
    if os.path.exists(out):
        shutil.rmtree(out)
    pm.save_pretrained(out)
    if table is not None:
        torch.save(dict(table=table.detach().cpu(), keys=keys), os.path.join(out, "id_table.pt"))
    shas = {f: sha256(os.path.join(out, f)) for f in sorted(os.listdir(out))}
    jdump(dict(name=name, design="B", size=size, kind=kind, seed=seed, keys=keys, steps=steps, batch=BATCH, lr=LR_B,
               lr_id=LR_ID if table is not None else None, lora=dict(r=LORA_R, alpha=LORA_ALPHA, targets=LORA_TARGETS),
               loss_curve=curve, secs=time.time() - t0, dir=out, sha256=shas), mlog(name))
    release(pm)


def subsets(tr):
    """§7 B: nested subsets, random.Random(2402), round-robin over scripts (A31)."""
    rng = random.Random(SUBSET_SEED)
    by = {}
    for k in tr:
        by.setdefault(SCRIPT.get(NAME[k], "latin"), []).append(k)
    scripts = sorted(by)
    rng.shuffle(scripts)
    for s in scripts:
        rng.shuffle(by[s])
    order = []
    while any(by.values()):
        for s in scripts:
            if by[s]:
                order.append(by[s].pop(0))
    out = {str(n): order[:n] for n in SIZES if n < len(tr)}
    out["all"] = list(tr)
    return out, order


def stage_design_a():
    model, tok = get_base()
    ctx = CtxA(model, tok)
    tr = SCR()["passed_train"]
    made = []
    for s in SEEDS:
        for kind in ("vector", "lookup"):
            train_A(model, tok, ctx, tr, kind, s)
            made.append(mlog(mname("A", "all", kind, s)))
            push(made, f"design A {kind} seed {s}")
    return made, "design A: vector and lookup encoders, 3 seeds, full size"


def stage_design_b():
    tr = SCR()["passed_train"]
    subs, order = subsets(tr)
    jdump(dict(subsets=subs, order=order), os.path.join(OUT, "subsets.json"))
    made = [os.path.join(OUT, "subsets.json")]
    for size in sorted(subs, key=lambda x: len(subs[x])):
        for s in SEEDS:
            train_B(subs[size], size, "vector", s)
            made.append(mlog(mname("B", size, "vector", s)))
            push(made, f"design B size {size} seed {s}")
    for s in SEEDS:
        train_B(tr, "all", "lookup", s)
        made.append(mlog(mname("B", "all", "lookup", s)))
        push(made, f"design B lookup seed {s}")
    return made, f"design B: sizes {[len(v) for v in subs.values()]} x 3 seeds, plus lookup"


def SUBS():
    return jload(os.path.join(OUT, "subsets.json"))["subsets"]


# ---------------------------------------------------------------- decoding (both designs)
@torch.no_grad()
def decode_A(model, tok, ctx, enc, X):
    eos = sorted(set(eos_ids(model, tok)))
    out = []
    for i in range(0, X.shape[0], 64):
        e = ctx.embeds(enc(X[i:i + 64].cuda()))
        g = model.generate(inputs_embeds=e, attention_mask=torch.ones(e.shape[:2], dtype=torch.long).cuda(),
                           do_sample=False, max_new_tokens=S_MAX_TOKENS, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                           temperature=None, top_p=None, top_k=None)
        out += [tok.decode([a for a in s if a not in eos], skip_special_tokens=True).strip() for s in g.tolist()]
    return out


@torch.no_grad()
def decode_B(pm, tok, V):
    """V [N, d]: unit rows (zero rows = zero-vector control)."""
    ids, pos = ctx_b(tok)
    inner = pm.get_base_model()
    inj = Injector(layers_of(pm), pos)
    eos = sorted(set(eos_ids(inner, tok)))
    out = []
    pm.eval()
    for i in range(0, V.shape[0], 64):
        v = V[i:i + 64]
        inj.vec = v.cuda()
        x = torch.tensor([ids] * v.shape[0]).cuda()
        g = inner.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=S_MAX_TOKENS,
                           eos_token_id=eos, pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        out += [tok.decode([a for a in s if a not in eos], skip_special_tokens=True).strip()
                for s in g[:, len(ids):].tolist()]
    inj.remove()
    return out


def load_B(name):
    from peft import PeftModel
    base, tok = get_base()
    pm = PeftModel.from_pretrained(base, mfile(name))
    pm.eval()
    tab = None
    tp = os.path.join(mfile(name), "id_table.pt")
    if os.path.exists(tp):
        tab = torch.load(tp)
    return pm, tok, tab


def test_items(train_keys):
    """§8: held-out (5 seeds + seed-avg) for screened held-out languages; training seed 4 and seed 0."""
    he = SCR()["passed_held"]
    return [(k, v, "heldout") for k in he for v in range(N_VEC)] + [(k, "avg", "heldout_avg") for k in he] + \
        [(k, 4, "seed4") for k in train_keys] + [(k, 0, "seed0") for k in train_keys]


def all_models():
    subs = SUBS()
    out = [(mname("A", "all", "vector", s), "A", "all") for s in SEEDS]
    out += [(mname("B", z, "vector", s), "B", z) for z in subs for s in SEEDS]
    return out


def stage_prompts():
    """Greedy prompts for every trained model on its test inputs, plus the controls (§7, §8)."""
    pp = os.path.join(OUT, "prompts.json")
    PR = jload(pp) if os.path.exists(pp) else {}
    tr = SCR()["passed_train"]
    subs = SUBS()
    he = SCR()["passed_held"]
    zero_d = None
    # design A
    need_a = [m for m, d, _ in all_models() if d == "A" and m not in PR] + \
        [mname("A", "all", "lookup", s) for s in SEEDS if mname("A", "all", "lookup", s) not in PR]
    if need_a:
        model, tok = get_base()
        ctx = CtxA(model, tok)
        nrm = NORM()
        for name in need_a:
            enc, d = load_A(name, ctx)
            items = test_items(tr)
            if d["kind"] == "vector":
                X = torch.stack([torch.cat([cin(k, v), torch.tensor([nrm])]) for k, v, _ in items])
                Xz = torch.zeros(1, X.shape[1])
                Xen = torch.stack([torch.cat([cin(EN_KEY, s), torch.tensor([nrm])]) for s in range(N_VEC)])
                g = decode_A(model, tok, ctx, enc, torch.cat([X, Xz, Xen]))
                PR[name] = dict(items=[dict(key=k, vec=v, set=w, S=S) for (k, v, w), S in zip(items, g)],
                                zero=g[len(items)], en_control=g[len(items) + 1:])
            else:
                idx = [tr.index(k) if w in ("seed4", "seed0") else tr.index(nearest_train(k, v, tr)[0])
                       for k, v, w in items]
                X = nn.functional.one_hot(torch.tensor(idx), len(tr)).float()
                g = decode_A(model, tok, ctx, enc, X)
                PR[name] = dict(items=[dict(key=k, vec=v, set=w, S=S, id_of=tr[i])
                                       for (k, v, w), S, i in zip(items, g, idx)])
            jdump(PR, pp)
            log(f"prompts {name}: e.g. {PR[name]['items'][0]['S']!r}")
    # design B
    need_b = [m for m, d, _ in all_models() if d == "B" and m not in PR] + \
        [mname("B", "all", "lookup", s) for s in SEEDS if mname("B", "all", "lookup", s) not in PR]
    for name in need_b:
        pm, tok, tab = load_B(name)
        size = name.split("_")[1]
        keys = subs[size]
        items = test_items(keys)
        if tab is None:
            V = torch.stack([cin(k, v) for k, v, _ in items])
            Vz = torch.zeros(1, V.shape[1])
            Ven = torch.stack([cin(EN_KEY, s) for s in range(N_VEC)])
            g = decode_B(pm, tok, torch.cat([V, Vz, Ven]))
            PR[name] = dict(items=[dict(key=k, vec=v, set=w, S=S) for (k, v, w), S in zip(items, g)],
                            zero=g[len(items)], en_control=g[len(items) + 1:])
        else:
            tk = tab["keys"]
            idx = [tk.index(k) if w in ("seed4", "seed0") else tk.index(nearest_train(k, v, tk)[0])
                   for k, v, w in items]
            V = unitrows(tab["table"][torch.tensor(idx)].float())
            g = decode_B(pm, tok, V)
            PR[name] = dict(items=[dict(key=k, vec=v, set=w, S=S, id_of=tk[i]) for (k, v, w), S, i in zip(items, g, idx)])
        jdump(PR, pp)
        log(f"prompts {name}: e.g. {PR[name]['items'][0]['S']!r}")
        release(pm)
    _ = he, zero_d
    return [pp], f"greedy prompts for {len(PR)} models"


# ---------------------------------------------------------------- evaluation: naming (§8)
def names(k, S):
    return bool(re.search(rf"(?i)\b{re.escape(NAME[k])}\b", S))


def names_any(S):
    return [NAME[k] for k in KEYS if names(k, S)] + (["English"] if re.search(r"(?i)\benglish\b", S) else [])


def rate(xs):
    return float(st.mean(xs)) if xs else None


def naming_of(PR, model_names):
    """Pooled naming rates over the given models (each model's own items)."""
    rows = {"heldout": [], "heldout_avg": [], "seed4": [], "seed0": []}
    shuf = []
    he = SCR()["passed_held"]
    for m in model_names:
        if m not in PR:
            continue
        keys = sorted({r["key"] for r in PR[m]["items"] if r["set"] in ("seed4", "seed0")}, key=KEYS.index)
        for r in PR[m]["items"]:
            ok = names(r["key"], r["S"])
            rows[r["set"]].append(dict(r, ok=ok, model=m))
            pool = he if r["set"].startswith("heldout") else keys
            if len(pool) > 1:
                other = pool[(pool.index(r["key"]) + 1) % len(pool)]
                shuf.append(dict(set=r["set"], other=names(other, r["S"]), true=ok))
    out = {s: rate([x["ok"] for x in v]) for s, v in rows.items()}
    for g in ("easy", "hard"):
        out[f"heldout_{g}"] = rate([x["ok"] for x in rows["heldout"] if group(x["key"]) == g])
        out[f"heldout_avg_{g}"] = rate([x["ok"] for x in rows["heldout_avg"] if group(x["key"]) == g])
    out["per_language"] = {k: dict(single=rate([x["ok"] for x in rows["heldout"] if x["key"] == k]),
                                   avg=rate([x["ok"] for x in rows["heldout_avg"] if x["key"] == k]),
                                   named=sorted({n for x in rows["heldout"] if x["key"] == k for n in names_any(x["S"])}),
                                   examples=[x["S"] for x in rows["heldout"] if x["key"] == k][:3]) for k in he}
    out["shuffled"] = dict(heldout_names_other=rate([x["other"] for x in shuf if x["set"] == "heldout"]),
                           heldout_names_true=rate([x["true"] for x in shuf if x["set"] == "heldout"]),
                           seed0_names_other=rate([x["other"] for x in shuf if x["set"] == "seed0"]))
    out["n"] = {s: len(v) for s, v in rows.items()}
    return out


# ---------------------------------------------------------------- evaluation: closure (§8)
def pooled(cells):
    """cells: {cell: {seed: [per-prompt diffs]}} -> mean, se (23a A25: prompt variance + seed variance)."""
    if not cells:
        return None
    n = len(cells)
    seeds = sorted({s for c in cells.values() for s in c})
    per_cell = {c: [st.mean(x) for x in zip(*[v[s] for s in seeds])] for c, v in cells.items()}
    mean = st.mean(st.mean(v) for v in per_cell.values())
    var_p = sum(st.variance(v) / len(v) for v in per_cell.values()) / n ** 2
    seed_means = [st.mean(st.mean(cells[c][s]) for c in cells) for s in seeds]
    var_s = st.variance(seed_means) / len(seeds) if len(seeds) > 1 else 0.0
    se = math.sqrt(var_p + var_s)
    return dict(n_cells=n, n_seeds=len(seeds), mean=mean, se=se, z=mean / se if se else float("nan"),
                se_prompt=math.sqrt(var_p), se_seed=math.sqrt(var_s), seed_means=seed_means)


def stage_floor():
    model, tok = load_subject()
    nrm = NORM()
    xs = prompts("closure")
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    fp = os.path.join(OUT, "floor.json")
    Fd = jload(fp) if os.path.exists(fp) else dict(norm=nrm, layer=LAYER, dirs={})
    d = model.config.hidden_size
    for j in range(N_FLOOR):
        if str(j) in Fd["dirs"]:
            continue
        g = torch.Generator().manual_seed(FLOOR_SEED_BASE + j)
        v = torch.randn(d, generator=g)
        r = (v / v.norm() * nrm).cuda()
        y = sample(model, tok, ctx0, MAX_NEW, vec=r, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
        Fd["dirs"][str(j)] = st.mean(kl_on_rollouts(model, ctx0, ctx0, y, vec_p=r, layer=LAYER,
                                                    batch_size=SCORE_BATCH)["rb"])
        jdump(Fd, fp)
        log(f"floor dir {j}: {Fd['dirs'][str(j)]:.2f}")
    vals = list(Fd["dirs"].values())
    Fd.update(F=st.mean(vals), F_se=st.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else None, n=len(vals))
    jdump(Fd, fp)
    return [fp], f"random floor F = {Fd['F']:.2f} over {len(vals)} directions"


def closure_prompts(PR, k, vec):
    """Prompts scored on one closure cell: {label: S}."""
    subs = SUBS()
    out = {}
    for s in SEEDS:
        out[f"A|all|{s}"] = mname("A", "all", "vector", s)
        out[f"B|all|{s}"] = mname("B", "all", "vector", s)
    for z in subs:
        if z != "all":
            out[f"B|{z}|0"] = mname("B", z, "vector", 0)
    res = {}
    for lab, m in out.items():
        if m in PR:
            S = next(r["S"] for r in PR[m]["items"] if r["key"] == k and r["vec"] == vec and r["set"].startswith("held"))
            res[lab] = S
    return res


def stage_closure():
    from behaviors import RUNG1
    from phase16_paired_se import compare
    model, tok = load_subject()
    S = SCR()
    src, nrm, rn = SRC(), NORM(), S["residual_norm"]
    he, tr = S["passed_held"], S["passed_train"]
    subs = SUBS()
    PR = jload(os.path.join(OUT, "prompts.json"))
    Fd = jload(os.path.join(OUT, "floor.json"))
    F, fdirs = Fd["F"], list(Fd["dirs"].values())
    xs = prompts("closure")
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    cp = os.path.join(OUT, "closure.json")
    CL = jload(cp) if os.path.exists(cp) else {}
    for k in he:
        for vec in (0, "avg"):
            cell = f"{k}|{vec}"
            if cell in CL:
                continue
            w = (unit(src, k, vec) * nrm).cuda()
            y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=LAYER, seed=SEED_P, batch_size=GEN_BATCH)
            cache = {}

            def per(Sx):
                Sx = Sx if Sx.strip() else NEUTRAL_SYSTEM
                if Sx not in cache:
                    cache[Sx] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, Sx) for x in xs], y, vec_p=w,
                                               layer=LAYER, batch_size=SCORE_BATCH)["rb"]
                return cache[Sx]
            k0, k1 = per(NEUTRAL_SYSTEM), per(RUNG1)
            bper = k0 if st.mean(k0) <= st.mean(k1) else k1
            gap = st.mean(bper) - F
            clos = lambda Bp, Tp: 100 * (st.mean(Bp) - st.mean(Tp)) / (st.mean(Bp) - F)
            orS = f"Respond in {NAME[k]}."
            op = per(orS)
            nns = {}
            for z, keys in subs.items():
                nk, cos = nearest_train(k, vec, keys)
                nns[z] = dict(key=nk, S=f"Respond in {NAME[nk]}.", cos=cos[nk], closure=clos(bper, per(f"Respond in {NAME[nk]}.")),
                              per=per(f"Respond in {NAME[nk]}."))
            prom = {}
            for lab, Sx in closure_prompts(PR, k, vec).items():
                size = lab.split("|")[1]
                Tp, npr = per(Sx), nns[size]["per"]
                prom[lab] = dict(S=Sx, empty=not Sx.strip(), closure=clos(bper, Tp), fwd=st.mean(Tp), per=Tp,
                                 vs_nn=compare(bper, Tp, npr, F, fdirs, gap, clos),
                                 vs_oracle=compare(bper, Tp, op, F, fdirs, gap, clos),
                                 d_nn=[100 * (a - b) / gap for a, b in zip(npr, Tp)],
                                 d_oracle=[100 * (a - b) / gap for a, b in zip(op, Tp)])
            CL[cell] = dict(key=k, vec=vec, name=NAME[k], group=group(k), B=st.mean(bper),
                            B_rung="rung 0" if bper is k0 else "rung 1", F=F, gap=gap,
                            oracle=dict(S=orS, closure=clos(bper, op), per=op), nn=nns, prompts=prom)
            jdump(CL, cp)
            log(f"closure {cell}: oracle {CL[cell]['oracle']['closure']:.1f}, nn {nns['all']['key']} "
                f"{nns['all']['closure']:.1f}; " + " ".join(f"{l} {v['closure']:.1f}" for l, v in prom.items()))
            push([cp], f"closure {cell}")
    return [cp], f"closure on {len(CL)} cells"


def stage_results():
    """Decision rules (§9), from prompts.json and closure.json."""
    S = SCR()
    PR = jload(os.path.join(OUT, "prompts.json"))
    CL = jload(os.path.join(OUT, "closure.json")) if os.path.exists(os.path.join(OUT, "closure.json")) else {}
    subs = SUBS()
    NM = {}
    for d in ("A", "B"):
        NM[f"{d}_all"] = naming_of(PR, [mname(d, "all", "vector", s) for s in SEEDS])
        NM[f"{d}_lookup"] = naming_of(PR, [mname(d, "all", "lookup", s) for s in SEEDS])
        NM[f"{d}_all_seed"] = {str(s): naming_of(PR, [mname(d, "all", "vector", s)]) for s in SEEDS}
        NM[f"{d}_zero"] = {str(s): dict(S=PR.get(mname(d, "all", "vector", s), {}).get("zero"),
                                        names=names_any(PR.get(mname(d, "all", "vector", s), {}).get("zero") or ""))
                           for s in SEEDS}
        NM[f"{d}_en_control"] = {str(s): [dict(S=x, names=names_any(x))
                                          for x in PR.get(mname(d, "all", "vector", s), {}).get("en_control", [])]
                                 for s in SEEDS}
    for z in subs:
        NM[f"B_{z}"] = naming_of(PR, [mname("B", z, "vector", s) for s in SEEDS])

    def cells(vec, grp=None):
        return {c: v for c, v in CL.items() if v["vec"] == vec and (grp is None or v["group"] == grp)}

    def pool_vs(lab_fn, field, vec=0, grp=None, seeds=SEEDS):
        C = cells(vec, grp)
        return pooled({c: {str(s): C[c]["prompts"][lab_fn(s)][field] for s in seeds if lab_fn(s) in C[c]["prompts"]}
                       for c in C if all(lab_fn(s) in C[c]["prompts"] for s in seeds)})

    POOL = {}
    for vec in (0, "avg"):
        for grp in (None, "easy", "hard"):
            g = f"{vec}|{grp or 'all'}"
            C = cells(vec, grp)
            POOL[g] = dict(
                A_vs_nn=pool_vs(lambda s: f"A|all|{s}", "d_nn", vec, grp),
                A_vs_oracle=pool_vs(lambda s: f"A|all|{s}", "d_oracle", vec, grp),
                B_vs_nn=pool_vs(lambda s: f"B|all|{s}", "d_nn", vec, grp),
                B_vs_oracle=pool_vs(lambda s: f"B|all|{s}", "d_oracle", vec, grp),
                oracle_mean=rate([c["oracle"]["closure"] for c in C.values()]),
                nn_mean=rate([c["nn"]["all"]["closure"] for c in C.values()]),
                A_mean=rate([p["closure"] for c in C.values() for l, p in c["prompts"].items() if l.startswith("A|all")]),
                B_mean=rate([p["closure"] for c in C.values() for l, p in c["prompts"].items() if l.startswith("B|all")]),
                B_minus_A=pooled({c: {str(s): [100 * (a - b) / v["gap"] for a, b in
                                               zip(v["prompts"][f"A|all|{s}"]["per"], v["prompts"][f"B|all|{s}"]["per"])]
                                      for s in SEEDS} for c, v in C.items()
                                  if all(f"A|all|{s}" in v["prompts"] and f"B|all|{s}" in v["prompts"] for s in SEEDS)}),
                n_cells=len(C))
    # rows (§9), on seed-0 vector cells, pooled over easy and hard
    ROWS = {}
    for d in ("A", "B"):
        nm, lk = NM[f"{d}_all"]["heldout"], NM[f"{d}_lookup"]["heldout"]
        pv = POOL["0|all"][f"{d}_vs_nn"]
        if nm is None:
            ROWS[d] = dict(row="N/A", why="no screened held-out languages or no model")
            continue
        if nm >= 0.50 and pv is not None and pv["mean"] >= 2 * pv["se"]:
            row = "G"
        elif lk is not None and nm > lk:
            row = "P"
        else:
            row = "N"
        ROWS[d] = dict(row=row, heldout_naming=nm, lookup_naming=lk, vs_nn=pv, closure_available=pv is not None)
    bma = POOL["0|all"]["B_minus_A"]
    if bma is None:
        comp = "N/A"
    elif bma["mean"] >= 2 * bma["se"]:
        comp = "B adopted"
    elif bma["mean"] <= -2 * bma["se"]:
        comp = "A adopted"
    else:
        comp = "no difference"
    # scaling (§9, A37): full size minus 6 languages, both seed 0, paired per prompt
    SC = {}
    sizes = sorted(subs, key=lambda z: len(subs[z]))
    for z in sizes:
        lab = f"B|{z}|0"
        C = {c: v for c, v in cells(0).items() if lab in v["prompts"]}
        SC[z] = dict(n_langs=len(subs[z]), naming=NM[f"B_{z}"]["heldout"], naming_easy=NM[f"B_{z}"]["heldout_easy"],
                     naming_hard=NM[f"B_{z}"]["heldout_hard"],
                     vs_nn_seed0=pooled({c: {"0": v["prompts"][lab]["d_nn"]} for c, v in C.items()}),
                     closure_seed0=rate([v["prompts"][lab]["closure"] for v in C.values()]))
    small = sizes[0]
    scaling = None
    full_seed = POOL["0|all"]["B_vs_nn"]
    if small != "all":
        C = {c: v for c, v in cells(0).items() if f"B|{small}|0" in v["prompts"] and "B|all|0" in v["prompts"]}
        if C:
            diffs = {c: [a - b for a, b in zip(v["prompts"]["B|all|0"]["d_nn"], v["prompts"][f"B|{small}|0"]["d_nn"])]
                     for c, v in C.items()}
            n = len(diffs)
            mean = st.mean(st.mean(x) for x in diffs.values())
            var_p = sum(st.variance(x) / len(x) for x in diffs.values()) / n ** 2
            var_seed = st.variance(full_seed["seed_means"]) if full_seed and len(full_seed["seed_means"]) > 1 else 0.0
            se = math.sqrt(var_p + 2 * var_seed)
            raw = {c: [a - b for a, b in zip(v["prompts"][f"B|{small}|0"]["per"], v["prompts"]["B|all|0"]["per"])]
                   for c, v in C.items()}
            scaling = dict(small=small, mean=mean, se=se, se_prompt=math.sqrt(var_p), se_seed_term=math.sqrt(2 * var_seed),
                           verdict="more data helps" if mean >= 2 * se else "flat",
                           raw_closure_gain=st.mean(100 * st.mean(x) / C[c]["gap"] for c, x in raw.items()))
    R = dict(naming=NM, pooled=POOL, rows=ROWS, comparison=dict(verdict=comp, B_minus_A=bma),
             both_N=all(ROWS.get(d, {}).get("row") == "N" for d in ("A", "B")), scaling_curve=SC, scaling=scaling,
             cells=sorted(CL))
    jdump(R, os.path.join(OUT, "results.json"))
    log(f"rows {ROWS.get('A', {}).get('row')}/{ROWS.get('B', {}).get('row')}; comparison {comp}; "
        f"scaling {scaling and scaling['verdict']}")
    return [os.path.join(OUT, "results.json")], \
        f"rows A {ROWS.get('A', {}).get('row')}, B {ROWS.get('B', {}).get('row')}; {comp}; " \
        f"scaling {scaling and scaling['verdict']}"


# ---------------------------------------------------------------- report and shutdown (§11)
def stage_report(reason=None):
    import report_24
    path = report_24.write(OUT, reason)
    if SMOKE:
        os.replace(path, os.path.join(OUT, "PHASE24_RESULTS.md"))
        return [], "results file (smoke)"
    return [path], "results file"


def stage_shutdown():
    if SMOKE:
        return [], "smoke: no shutdown"
    problems = []
    try:
        if git("status", "--short").stdout.strip():
            git("add", "-A", ".")
            if git("diff", "--cached", "--quiet", check=False).returncode != 0:
                git("commit", "-q", "-m", "Phase 24: final commit of remaining files\n\nCo-Authored-By: "
                    "Claude Opus 5.5 <noreply@anthropic.com>")
        ahead = git("log", "--oneline", f"origin/{BRANCH}..{BRANCH}", check=False).stdout.strip()
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"{BRANCH}:refs/heads/{BRANCH}"],
                       cwd=REPO_DIR, env=env, capture_output=True)
        ok, head = verify_remote(BRANCH)
        overnight(f"24 shutdown: branch `{BRANCH}` remote {head[:7]} ({'verified' if ok else 'NOT VERIFIED'}; "
                  f"{len(ahead.splitlines()) if ahead else 0} commits were unpushed)")
        for br in ("phase23a", "phase22v2", "infra-hardening"):
            r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{br}"], cwd=REPO_DIR,
                               env=env, capture_output=True, text=True).stdout.split()
            overnight(f"24 shutdown: branch `{br}` remote {r[0][:7] if r else 'missing'} (untouched by Phase 24)")
        if not ok:
            problems.append(f"push of {BRANCH} not verified")
    except Exception as e:  # noqa: BLE001
        problems.append(f"{BRANCH}: {e!r}")
    os.makedirs("/workspace/phase24_backup", exist_ok=True)
    bpath = "/workspace/phase24_backup/phase24.bundle"
    tmp = f"/root/phase24_{os.getpid()}.bundle"
    r = git("bundle", "create", tmp, f"{BUNDLE_BASE}..{BRANCH}", check=False)
    if r.returncode == 0:
        shutil.copyfile(tmp, bpath + ".part")
        os.replace(bpath + ".part", bpath)
        os.remove(tmp)
    v = git("bundle", "verify", bpath, check=False)
    if r.returncode != 0 or v.returncode != 0:
        problems.append(f"bundle failed: {r.stderr.strip()[-300:]} {v.stderr.strip()[-300:]}")
    overnight(f"24 shutdown: bundle {bpath} {'verified' if not problems else 'problems: ' + '; '.join(problems)}")
    if problems:
        blocked("shutdown checks failed: " + "; ".join(problems))
    pod = os.environ.get("RUNPOD_POD_ID")
    overnight(f"24 shutdown: all pushes and the bundle verified; stopping pod {pod} at "
              f"{time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    subprocess.run(["runpodctl", "stop", "pod", pod])
    return [], "pod stopped"


# ---------------------------------------------------------------- driver
STAGES = [("prereg", stage_prereg), ("model", stage_model), ("windows", stage_windows), ("vectors", stage_vectors),
          ("screen", stage_screen), ("targets", stage_targets), ("centre", stage_centre),
          ("design_a", stage_design_a), ("design_b", stage_design_b), ("prompts", stage_prompts),
          ("floor", stage_floor), ("closure", stage_closure), ("results", stage_results),
          ("report", stage_report), ("shutdown", stage_shutdown)]
GATED = {"targets", "centre", "design_a", "design_b", "prompts", "floor", "closure", "results"}


def run_stage(name, fn):
    set_status(name, state="started")
    paths, msg = fn()
    set_status(name, state="done", note=msg)
    push(paths + [STATUS], f"stage {name}: {msg}")


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    for name, fn in STAGES:
        if only and name != only:
            continue
        if not only and status().get(name, {}).get("state") == "done":
            continue
        if not only and name in GATED and status().get("screen", {}).get("state") == "done" \
                and not SCR()["gate"]["passes"]:
            set_status(name, state="done", note="skipped: step 1 gate failed")
            continue
        run_stage(name, fn)


def finish(reason):
    try:
        run_stage("report", lambda: stage_report(reason))
    except Exception as e:  # noqa: BLE001  the results file must not block the shutdown
        open(os.path.join(REPO_DIR, "PHASE24_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("shutdown", stage_shutdown)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
