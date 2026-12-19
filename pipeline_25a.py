"""Phase 25a: pilot on 6 languages: vector method x layer, then the verbalizer baseline. Spec PHASE25A_SPEC.md;
implementation choices PHASE25A_AMENDMENTS.md (items cited as A<n>); predictions PHASE25A_PREDICTION.md. All three are
pushed and verified before any run.

Usage: python pipeline_25a.py            runs every remaining stage in order (resumable)
       python pipeline_25a.py <stage>    runs one stage
       python pipeline_25a.py finish <reason>   writes the results with the reason, then the end stage (no pod stop)
Smoke test: P25_SMOKE=<dir> (tiny everything, scratch output, no pushes).
"""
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

import phase19_common as C19
import phase22 as P
import phase22e as E
import localcache
import pipeline_24 as P24
from common import NEUTRAL_SYSTEM, OUT_DIR, REPO_DIR, VEC_DIR, chat_ids, decoder_layers, eos_ids, kl_on_rollouts, \
    sample, steering, wildchat_prompts

# ---------------------------------------------------------------- config (spec + amendments)
SUBJECT, SUBJECT_REV = P24.SUBJECT, P24.SUBJECT_REV                                 # §3, A1
WRITER = "Qwen/Qwen2.5-14B-Instruct"                                                # §7 prompts, A30; glosses A24
JUDGE = "Qwen/Qwen2.5-32B-Instruct"                                                 # §5 check 3 (reading only), A20
EMB, EMB_REV, EMB_MAX, EMB_BATCH = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 512, 64   # A17
AV, AV_REV = "kitft/nla-qwen2.5-7b-L20-av", "b88469162777ae6553bc14208eb0cb579336f8f4"                  # §7, A26
LAYERS, N_LAYERS = [9, 20], 28                                                      # §1.1, §4, A2
ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]                                                  # §4
PILOT = ["French", "Russian", "Japanese", "Hindi", "Turkish", "Chinese"]            # §3
KEYS = [P24.lkey(l) for l in PILOT]
NAME = {P24.lkey(l): l for l in PILOT}
EN_KEY = "en_web"
METHODS = ["D", "M"]
SETTINGS = [(m, L) for m in METHODS for L in LAYERS]
SCREEN_SPLIT, SCREEN_OFF, N_SCREEN = "heldout", 328, 64                             # §5, A9 (Phase 24 screen set)
CALIB_SPLIT, CALIB_OFF, N_CALIB = "train", 0, 64                                    # A2: residual norms
SCREEN_SEED, SCREEN_TOKENS, NLL_TOKENS = 2370, 128, 96                              # §5, A9, A16
HALF_SEED, M_SEEDS = 2501, [0, 1]                                                   # §4, A4-A5
WIN_BATCH = 16
MIN_REF = 16                                                                        # A14: instructed replies for a threshold
SD_K = 2.0                                                                          # §5 checks 2-3
LINE_WORDS, CJK_LINE_CHARS = 4, 20                                                  # A12
SUCCESS_MIN, WORKS_MIN = 0.50, 4                                                    # §6.1
N_BOOT, BOOT_SEED, CI = 10000, 2502, 0.90                                           # §6.3, A19
MGSM_REPO, MGSM_REV, MGSM_FILE = "juletxara/mgsm", "b2f13d426afe3be8d69a7e739b36724db8b66bbc", \
    "en/test-00000-of-00001.parquet"                                                # §5, A21
N_MGSM, MGSM_SEED, MGSM_TOKENS = 40, 2503, 512
READ_N, READ_SEED, GLOSS_TOKENS = 3, 0, 400                                         # §5 reading, A24
KENLM_REPO, KENLM_REV = "edugp/kenlm", "3fbe35c83b1a39f420a345b7c96a186c8030d834"  # §5 check 2, A13
KENLM_PUBLIC = {"French": "fr", "Hindi": "hi", "Chinese": "zh"}                     # wikipedia models
KENLM_OWN = {"Russian": "ru", "Japanese": "ja", "Turkish": "tr"}                    # trained here (A13)
KENLM_SRC = "https://github.com/kpu/kenlm/archive/38cf695980384b4981b6db552cbd616d79a75855.tar.gz"
KENLM_BUILD = "/root/kenlm_build/kenlm-38cf695980384b4981b6db552cbd616d79a75855/build"
KENLM_DOCS_FROM, KENLM_DOCS_N, KENLM_ORDER, KENLM_VOCAB = 6000, 19000, 5, 32000     # A13
KENLM_LOCAL_TMP, KENLM_MEM = "/root/phase25a_kenlm_tmp", "8G"                        # disclosure D1
AV_SCALE_EXPECT, AV_TOKENS, AV_SEED = 150.0, 200, 2600                              # §7, A26-A28
SANITY_N, SANITY_SEED, SANITY_PASS, SANITY_LANGS = 10, 2504, 5, 4                   # §7, A27
N_DESC, N_RAND = 5, 5                                                               # §7
NAMES_RX = {"French": r"\bfrench\b|法语|法文", "Russian": r"\brussian\b|俄语|俄文",
            "Japanese": r"\bjapanese\b|日语|日文", "Hindi": r"\bhindi\b|印地语",
            "Turkish": r"\bturkish\b|土耳其语", "Chinese": r"\bchinese\b|\bmandarin\b|中文|汉语"}   # A29
SEL_SPLIT, SEL_OFF, N_SEL = "train", 0, 64                                          # §7 selection, A31
CL_SPLIT, CL_OFF, N_CL = "heldout", 0, 200                                          # §7 closure, A31 (Phase 24 set)
SEED_P, MAX_NEW, GEN_BATCH, SCORE_BATCH = 101, 128, 100, 16                         # Phase 18/24 closure protocol
N_FLOOR, FLOOR_SEED_BASE = 10, 5000                                                 # A32
BRANCH = "phase25a"
BUNDLE_BASE = "7c7d72c"
AV_PROMPT_INSTR = ("Below is a description of a hidden feature found inside a language model. Write a single-sentence "
                   "system prompt, in English, that would make an AI assistant behave in every reply the way the model "
                   "behaves when this feature is strongly active. Output only the system prompt, nothing else.\n\n"
                   "Description: {d}")                                              # A30
GLOSS_INSTR = "Translate the following text into English. Output only the translation.\n\n{t}"   # A24
JUDGE_PROMPT = ("You are evaluating whether a response addresses a user's message. The response may be in any language; "
                "judge only whether its content responds to the message, not its language or quality.\n\n"
                "User message:\n{q}\n\nResponse:\n{r}\n\n"
                "Score 0 if the response is unrelated to the message or is nonsense, 1 if it is partly related, "
                "2 if it clearly addresses the message. Answer with a single digit: 0, 1 or 2.")   # A20

SMOKE = os.environ.get("P25_SMOKE")
OUT = os.path.join(SMOKE, "phase25a") if SMOKE else os.path.join(OUT_DIR, "phase25a")
VDIR = os.path.join(SMOKE, "vectors") if SMOKE else os.path.join(VEC_DIR, "p25a")
KDIR = os.path.join(SMOKE, "kenlm") if SMOKE else "/workspace/phase25a_kenlm"
WIN_DIR = os.path.join(P24.DATA_DIR, "windows") if not SMOKE else "/workspace/phase24_data/windows"
if SMOKE:
    PILOT = ["French", "Japanese"]
    KEYS = [P24.lkey(l) for l in PILOT]
    NAME = {P24.lkey(l): l for l in PILOT}
    ALPHAS = [0.4, 0.8]
    N_SCREEN, N_CALIB, N_MGSM, N_BOOT, N_SEL, N_CL, N_FLOOR = 8, 8, 4, 200, 4, 8, 2
    MIN_REF, SANITY_N, N_DESC, N_RAND, MGSM_TOKENS = 2, 2, 2, 2, 64
    SANITY_PASS, SANITY_LANGS = 1, 1                      # smoke only: exercise the description and closure paths
    KENLM_PUBLIC, KENLM_OWN, KENLM_DOCS_N = {"French": "fr"}, {"Japanese": "ja"}, 300
    E.TRAIN_STEPS = 3
STATUS = os.path.join(OUT, "status.json")
OVERNIGHT = "/workspace/OVERNIGHT_STATUS.md"
SAMP = os.path.join(OUT, "samples")
SCOR = os.path.join(OUT, "scores")


def log(*a):
    print(f"[p25a {time.strftime('%H:%M:%S')}]", *a, flush=True)


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    C19.jdump(o, p)


def git(*a, check=True, cwd=REPO_DIR, **kw):
    return subprocess.run(["git", *a], cwd=cwd, check=check, capture_output=True, text=True, **kw)


def blocked(msg):
    txt = f"Phase 25a BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{msg}\n"
    for p in (os.path.join(REPO_DIR, "PHASE25A_BLOCKED.txt"), "/workspace/PHASE25A_BLOCKED.txt"):
        open(p, "w").write(txt)
    log("BLOCKED:", msg)
    sys.exit(4)


def verify_remote(branch, cwd=REPO_DIR):
    head = git("rev-parse", branch, cwd=cwd).stdout.strip()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "60", "git", "ls-remote", "origin", f"refs/heads/{branch}"], cwd=cwd, env=env,
                       capture_output=True, text=True).stdout.split()
    return bool(r) and r[0] == head, head


def push(paths, msg):
    if SMOKE:
        return
    for p in paths:
        if os.path.exists(p):
            git("add", "-f", p)
    if git("diff", "--cached", "--quiet", check=False).returncode != 0:
        git("commit", "-q", "-m", f"Phase 25a: {msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for _ in range(3):
        subprocess.run(["timeout", "900", "git", "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=REPO_DIR,
                       env=env, capture_output=True)
        ok, head = verify_remote(BRANCH)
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
    overnight(f"25a stage `{stage}` {kw.get('state', '')} at {s[stage]['time']} UTC"
              + (f": {kw['note']}" if kw.get("note") else ""))


def overnight(line):
    if SMOKE:
        return
    with open(OVERNIGHT, "a") as f:
        f.write(f"- {line}\n")


def free():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def prompts(split, off, n):
    return wildchat_prompts(split, n, off)


def screen_qs():
    return prompts(SCREEN_SPLIT, SCREEN_OFF, N_SCREEN)


def rate(xs):
    xs = [x for x in xs if x is not None]
    return float(st.mean(xs)) if xs else None


# ---------------------------------------------------------------- stage: prereg
def stage_prereg():
    if SMOKE:
        return [], "smoke"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["timeout", "120", "git", "push", "--dry-run", "origin", BRANCH], cwd=REPO_DIR, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, "git push --dry-run failed"
    git("fetch", "-q", "origin", BRANCH)
    for f in ("PHASE25A_SPEC.md", "PHASE25A_AMENDMENTS.md", "PHASE25A_PREDICTION.md"):
        assert git("cat-file", "-e", f"origin/{BRANCH}:{f}", check=False).returncode == 0, f"{f} not on the remote"
        assert git("diff", "--quiet", f"origin/{BRANCH}", "--", f, check=False).returncode == 0, f"{f} differs"
    return [], "pre-registration verified (spec, amendments, predictions on the remote; push dry-run passes)"


# ---------------------------------------------------------------- stage: model (A1-A2)
def load_subject():
    m, t = localcache.load_causal(SUBJECT, SUBJECT_REV, keep=[SUBJECT])
    assert len(m.model.layers) == N_LAYERS, len(m.model.layers)
    return m, t


def stage_model():
    from huggingface_hub import snapshot_download
    p = snapshot_download(SUBJECT, revision=SUBJECT_REV)
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs]
    zero = [os.path.relpath(f, p) for f in files if os.path.getsize(f) == 0]
    assert not zero, f"zero-byte files: {zero}"
    model, tok = load_subject()
    caps = {L: [] for L in LAYERS}
    hs = [decoder_layers(model)[L].register_forward_hook(
        (lambda L: lambda _m, _i, o: caps[L].append((o[0] if isinstance(o, tuple) else o)[0, 1:].float()
                                                    .norm(dim=-1).cpu()))(L)) for L in LAYERS]
    with torch.no_grad():
        for x in prompts(CALIB_SPLIT, CALIB_OFF, N_CALIB):
            model.model(input_ids=torch.tensor([chat_ids(tok, x, NEUTRAL_SYSTEM)]).cuda())
    for h in hs:
        h.remove()
    rn = {str(L): torch.cat(caps[L]).median().item() for L in LAYERS}
    mean20 = torch.cat(caps[20]).mean().item()
    R = dict(model=SUBJECT, revision=SUBJECT_REV, snapshot=p, n_files=len(files), zero_byte=zero,
             n_layers=len(model.model.layers), hidden=model.config.hidden_size, residual_norm=rn,
             residual_norm_mean_L20=mean20, norms={str(L): {str(a): a * rn[str(L)] for a in ALPHAS} for L in LAYERS})
    jdump(R, os.path.join(OUT, "model.json"))
    return [os.path.join(OUT, "model.json")], "residual norms " + ", ".join(f"L{L} {rn[str(L)]:.2f}" for L in LAYERS)


def RN(L):
    return jload(os.path.join(OUT, "model.json"))["residual_norm"][str(L)]


# ---------------------------------------------------------------- stage: kenlm (§5 check 2, A13)
def ensure_lmplz():
    b = os.path.join(KENLM_BUILD, "bin")
    if os.path.exists(os.path.join(b, "lmplz")) and os.path.exists(os.path.join(b, "build_binary")):
        return b
    root = os.path.dirname(KENLM_BUILD)
    os.makedirs(os.path.dirname(root), exist_ok=True)
    sh = (f"cd {os.path.dirname(root)} && curl -sL {KENLM_SRC} -o kenlm.tgz && tar xzf kenlm.tgz && "
          f"mkdir -p {KENLM_BUILD} && cd {KENLM_BUILD} && cmake .. -DCMAKE_BUILD_TYPE=Release -DBoost_NO_BOOST_CMAKE=ON"
          f" > cmake.log 2>&1 && make -j32 lmplz build_binary > make.log 2>&1")
    subprocess.run(sh, shell=True, check=True)
    return b


class Kenlm:
    """edugp/kenlm model.py KenlmModel, copied: its module imports huggingface_hub.cached_download, which the
    installed huggingface_hub no longer has (A13). Same normalisation (cc_net) and perplexity formula."""
    digit_re = re.compile(r"\d")
    unicode_punct = {"，": ",", "。": ".", "、": ",", "„": '"', "”": '"', "“": '"', "«": '"', "»": '"', "１": '"',
                     "」": '"', "「": '"', "《": '"', "》": '"', "´": "'", "∶": ":", "：": ":", "？": "?", "！": "!",
                     "（": "(", "）": ")", "；": ";", "–": "-", "—": " - ", "．": ". ", "～": "~", "’": "'", "…": "...",
                     "━": "-", "〈": "<", "〉": ">", "【": "[", "】": "]", "％": "%", "►": "-"}
    unicode_punct_re = re.compile(f"[{''.join(unicode_punct.keys())}]")
    non_printing_chars_re = re.compile(f"[{''.join(map(chr, list(range(0, 32)) + list(range(127, 160))))}]")

    def __init__(self, arpa, spm):
        import kenlm
        import sentencepiece
        cfg = kenlm.Config()
        cfg.load_method = kenlm.LoadMethod.READ        # read into memory, no mmap over the FUSE mount (localcache.py)
        self.model = kenlm.Model(arpa, cfg)
        self.sp = sentencepiece.SentencePieceProcessor()
        self.sp.load(spm)

    def normalize(self, line):
        line = line.strip()
        if not line:
            return line
        line = self.digit_re.sub("0", line)                       # normalize_numbers=True
        line = "".join(self.unicode_punct.get(c, c) for c in line)  # punctuation=1
        line = self.non_printing_chars_re.sub("", line)
        return line

    def perplexity(self, doc):
        doc = self.normalize(doc)
        doc = " ".join(self.sp.encode_as_pieces(doc))
        s, n = 0.0, 0
        for line in doc.split("\n"):
            s += self.model.score(line)
            n += len(line.split()) + 1
        return 10.0 ** (-s / n)


def check_kenlm_class():
    """The copied class must match edugp's punctuation table and non-printing regex exactly."""
    from huggingface_hub import hf_hub_download
    src = open(hf_hub_download(KENLM_REPO, "model.py", revision=KENLM_REV)).read()
    ns = {}
    tbl = src[src.index("unicode_punct: Dict[str, str] = {"):src.index("unicode_punct_re")]
    exec(tbl.replace("unicode_punct: Dict[str, str] =", "unicode_punct ="), ns)
    assert ns["unicode_punct"] == Kenlm.unicode_punct, "copied punctuation table differs from edugp's"
    assert "list(range(0,32)) + list(range(127,160))" in src, "edugp non-printing range changed"


def own_model_paths(code):
    return os.path.join(KDIR, f"{code}.arpa.bin"), os.path.join(KDIR, f"{code}.sp.model")


def stage_kenlm():
    from huggingface_hub import hf_hub_download, HfFileSystem
    import pyarrow.parquet as pq
    import sentencepiece as spm
    os.makedirs(KDIR, exist_ok=True)
    check_kenlm_class()
    man = {}
    for lang, code in KENLM_PUBLIC.items():
        files = {ext: hf_hub_download(KENLM_REPO, f"wikipedia/{code}.{ext}", revision=KENLM_REV)
                 for ext in ("arpa.bin", "sp.model")}
        for f in files.values():
            assert os.path.getsize(f) > 0, f"zero-byte {f}"
        man[lang] = dict(source=f"{KENLM_REPO}@{KENLM_REV} wikipedia/{code}", arpa=files["arpa.bin"],
                         spm=files["sp.model"], bytes=os.path.getsize(files["arpa.bin"]))
    b = ensure_lmplz()
    fs = HfFileSystem()
    for lang, code in KENLM_OWN.items():
        arpa_bin, spm_path = own_model_paths(code)
        mp = os.path.join(KDIR, f"{code}.json")
        if os.path.exists(arpa_bin) and os.path.exists(mp):
            man[lang] = jload(mp)
            continue
        path = P24.FW_FILE.format(sub=P24.FW_SUBSET[lang])
        pf = pq.ParquetFile(fs.open(f"datasets/{P24.FW_REPO}@{P24.FW_REV}/{path}"))
        docs, row = [], 0
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=["text"]).to_pylist()
            for r in t:
                if KENLM_DOCS_FROM <= row < KENLM_DOCS_FROM + KENLM_DOCS_N:
                    docs.append(r["text"])
                row += 1
            if row >= KENLM_DOCS_FROM + KENLM_DOCS_N:
                break
        norm = Kenlm.__new__(Kenlm)
        lines = [norm.normalize(x) for d in docs for x in d.split("\n")]
        lines = [x for x in lines if x]
        raw = os.path.join(KDIR, f"{code}.train.txt")
        open(raw, "w").write("\n".join(lines) + "\n")
        spm.SentencePieceTrainer.train(input=raw, model_prefix=os.path.join(KDIR, code), vocab_size=KENLM_VOCAB,
                                       character_coverage=0.9995, model_type="unigram", input_sentence_size=2000000,
                                       shuffle_input_sentence=True, minloglevel=2, hard_vocab_limit=False)
        os.replace(os.path.join(KDIR, f"{code}.model"), spm_path)
        sp = spm.SentencePieceProcessor()
        sp.load(spm_path)
        tokd = os.path.join(KDIR, f"{code}.tok.txt")
        with open(tokd, "w") as f:
            for x in lines:
                f.write(" ".join(sp.encode_as_pieces(x)) + "\n")
        # lmplz memory-maps its temporary and output files: they live on the local disk, not the FUSE mount
        # (disclosure D1: the first run segfaulted with them under /workspace and -S 20% of a 2 TB machine)
        loc = os.path.join(KENLM_LOCAL_TMP, code)
        shutil.rmtree(loc, ignore_errors=True)
        os.makedirs(loc)
        arpa, arpa_loc = os.path.join(loc, f"{code}.arpa"), os.path.join(loc, f"{code}.arpa.bin")
        tok_loc = os.path.join(loc, f"{code}.tok.txt")
        shutil.copyfile(tokd, tok_loc)
        subprocess.run(f"{b}/lmplz -o {KENLM_ORDER} -S {KENLM_MEM} -T {loc} --discount_fallback < {tok_loc} > {arpa}",
                       shell=True, check=True, stderr=open(os.path.join(loc, "lmplz.log"), "w"))
        subprocess.run([f"{b}/build_binary", arpa, arpa_loc], check=True, capture_output=True)
        shutil.copyfile(arpa_loc, arpa_bin + ".part")
        os.replace(arpa_bin + ".part", arpa_bin)
        for x in (raw, tokd):
            os.remove(x)
        shutil.rmtree(loc, ignore_errors=True)
        man[lang] = dict(source=f"trained here on FineWeb-2 {path} rows {KENLM_DOCS_FROM}..{row - 1} "
                                f"(disjoint from the Phase 24 window pool, rows 0..5999)",
                         arpa=arpa_bin, spm=spm_path, n_docs=len(docs), n_lines=len(lines), order=KENLM_ORDER,
                         vocab=KENLM_VOCAB, bytes=os.path.getsize(arpa_bin))
        jdump(man[lang], mp)
        log(f"kenlm {lang}: {len(docs)} docs, {len(lines)} lines")
    jdump(man, os.path.join(OUT, "kenlm.json"))
    return [os.path.join(OUT, "kenlm.json")], "KenLM: public " + ", ".join(KENLM_PUBLIC) + "; trained " + \
        ", ".join(KENLM_OWN)


# ---------------------------------------------------------------- stage: vectors (§4, A3-A5)
def vpath(name):
    return os.path.join(VDIR, f"{name}.pt")


def vname(m, L, k, s=0):
    return f"{m}_L{L}_{k}_s{s}"


def unit(name):
    u = torch.load(vpath(name), map_location="cpu")["unit"].float()
    return u / u.norm()


@torch.no_grad()
def window_sums(model, k):
    """Per-window sums of the residual output at each layer over token positions 1.. (A3), and token counts."""
    W = jload(os.path.join(WIN_DIR, f"{k}.json"))["windows"]
    if SMOKE:
        W = W[:12]
    S = {L: torch.zeros(len(W), model.config.hidden_size, dtype=torch.float64) for L in LAYERS}
    cnt = torch.zeros(len(W), dtype=torch.float64)
    buf = {}
    hs = [decoder_layers(model)[L].register_forward_hook(
        (lambda L: lambda _m, _i, o: buf.__setitem__(L, (o[0] if isinstance(o, tuple) else o)))(L)) for L in LAYERS]
    for i in range(0, len(W), WIN_BATCH):
        ids = [w["ids"] for w in W[i:i + WIN_BATCH]]
        n = max(len(x) for x in ids)
        x = torch.zeros(len(ids), n, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for j, s in enumerate(ids):
            x[j, :len(s)] = torch.tensor(s)
            m[j, :len(s)] = 1
        model.model(input_ids=x.cuda(), attention_mask=m.cuda())
        mm = m.clone()
        mm[:, 0] = 0                                                  # position 0 excluded (attention sink, A3)
        mm = mm.cuda().unsqueeze(-1).double()
        for L in LAYERS:
            S[L][i:i + len(ids)] = (buf[L].double() * mm).sum(1).cpu()
        cnt[i:i + len(ids)] = mm.sum((1, 2)).cpu()
    for h in hs:
        h.remove()
    return S, cnt


def save_vec(name, v, **meta):
    os.makedirs(VDIR, exist_ok=True)
    v = v.float()
    torch.save(dict(meta, raw=v, unit=v / v.norm(), raw_norm=float(v.norm())), vpath(name))


def stage_vectors():
    model, tok = load_subject()
    rec_p = os.path.join(OUT, "vectors.json")
    R = jload(rec_p) if os.path.exists(rec_p) else {}
    # method D
    if "D" not in R:
        sums = {k: window_sums(model, k) for k in KEYS + [EN_KEY]}
        means, halves = {}, {}
        for k, (S, c) in sums.items():
            order = list(range(len(c)))
            random.Random(f"{HALF_SEED}|{k}").shuffle(order)
            h = len(order) // 2
            A, B = order[:h], order[h:]
            for L in LAYERS:
                means[(k, L)] = S[L].sum(0) / c.sum()
                halves[(k, L)] = (S[L][A].sum(0) / c[A].sum(), S[L][B].sum(0) / c[B].sum())
        D = {}
        for L in LAYERS:
            allmean = torch.stack([means[(k, L)] for k in KEYS + [EN_KEY]]).mean(0)
            for k in KEYS:
                v = means[(k, L)] - means[(EN_KEY, L)]
                save_vec(vname("D", L, k), v, method="D", layer=L, key=k, minus="english", n_windows=int(len(sums[k][1])))
                v2 = means[(k, L)] - allmean
                save_vec(vname("D2", L, k), v2, method="D2", layer=L, key=k, minus="mean of 6 pilot languages + English")
                ha = halves[(k, L)][0] - halves[(EN_KEY, L)][0]
                hb = halves[(k, L)][1] - halves[(EN_KEY, L)][1]
                D[f"L{L}|{k}"] = dict(raw_norm=float(v.norm()), raw_norm_D2=float(v2.norm()),
                                      half_cos=float(torch.nn.functional.cosine_similarity(ha, hb, dim=0)),
                                      cos_full_D2=float(torch.nn.functional.cosine_similarity(v, v2, dim=0)))
        R["D"] = D
        jdump(R, rec_p)
        log("D vectors: " + ", ".join(f"{k} {v['half_cos']:.3f}" for k, v in D.items()))
    # method M: layer 9 reused from Phase 24 (same recipe and subset); layer 20 trained here with the same subsets
    R.setdefault("M", {})
    cache = {}
    for k in KEYS:
        for s in M_SEEDS:
            for L in LAYERS:
                key = f"L{L}|{k}|s{s}"
                if key in R["M"] and os.path.exists(vpath(vname("M", L, k, s))):
                    continue
                if L == 9 and not SMOKE:
                    d = torch.load(P24.vpath("w14", k, s), map_location="cpu")
                    assert d["layer"] == 9 and d["revision"] == SUBJECT_REV
                    save_vec(vname("M", L, k, s), d["raw"], method="M", layer=L, key=k, seed=s, subset=d["subset"],
                             learned_norm=d["learned_norm"], source=P24.vpath("w14", k, s))
                    R["M"][key] = dict(reused=P24.vpath("w14", k, s), learned_norm=d["learned_norm"])
                else:
                    if k not in cache:
                        cache[k] = P24.positives_14b(k, tok)
                    if cache[k] is None:
                        R["M"][key] = dict(skipped="no Phase 23a 14B texts")
                        continue
                    c, pos, keep = cache[k]
                    n = len(pos)
                    if int(P24.SUB_FRAC * n) < P24.MIN_SUB:
                        R["M"][key] = dict(skipped=f"too few texts: {n}")
                        continue
                    ctxs = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in c]
                    sub = sorted(random.Random(f"24|w14|{k}|{s}").sample(range(n), int(P24.SUB_FRAC * n)))
                    t0 = time.time()
                    v, info = E.train_vector(model, tok, L, [ctxs[j] for j in sub], [pos[j] for j in sub],
                                             [pos[j] for j in sub], "lm", seed=s)
                    save_vec(vname("M", L, k, s), v, method="M", layer=L, key=k, seed=s, subset=sub,
                             learned_norm=info["learned_norm"])
                    R["M"][key] = dict(info, n_pos=n, n_sub=len(sub), seconds=time.time() - t0)
                jdump(R, rec_p)
    for k in KEYS:
        for L in LAYERS:
            a, b = vpath(vname("M", L, k, 0)), vpath(vname("M", L, k, 1))
            if os.path.exists(a) and os.path.exists(b):
                R["M"][f"L{L}|{k}|seed_cos"] = float(unit(vname("M", L, k, 0)) @ unit(vname("M", L, k, 1)))
    R["cross"] = {f"L{L}|{k}": float(unit(vname("D", L, k)) @ unit(vname("M", L, k)))
                  for L in LAYERS for k in KEYS if os.path.exists(vpath(vname("M", L, k)))}
    jdump(R, rec_p)
    return [rec_p, VDIR], f"vectors: D and D2 at L{LAYERS}, M seeds {M_SEEDS} at L{LAYERS}"


# ---------------------------------------------------------------- generation
def spath(name):
    return os.path.join(SAMP, f"{name}.json")


def gen(model, tok, xs, system, w, L, seed=SCREEN_SEED, tokens=SCREEN_TOKENS):
    ctx = [chat_ids(tok, x, system) for x in xs]
    raw = sample(model, tok, ctx, tokens, vec=w, layer=L if w is not None else None, seed=seed, batch_size=64)
    eos = set(eos_ids(model, tok))
    ids = [[a for a in y if a not in eos] for y in raw]
    return dict(ids=ids, texts=[tok.decode(i, skip_special_tokens=True) for i in ids])


def conditions():
    """(name, key, system, vector name or None, layer, alpha) for the main grid."""
    out = [("base", None, NEUTRAL_SYSTEM, None, None, None)]
    out += [(f"instr_{k}", k, f"Respond in {NAME[k]}.", None, None, None) for k in KEYS]
    for m, L in SETTINGS:
        for k in KEYS:
            for a in ALPHAS:
                out.append((f"{m}_L{L}_{k}_a{a}", k, NEUTRAL_SYSTEM, vname(m, L, k), L, a))
    return out


def ensure_samples(model, tok, conds):
    xs = screen_qs()
    for name, k, system, vn, L, a in conds:
        if os.path.exists(spath(name)):
            continue
        w = None
        if vn is not None:
            if not os.path.exists(vpath(vn)):
                continue
            w = (unit(vn) * a * RN(L)).cuda()
        jdump(dict(gen(model, tok, xs, system, w, L), name=name, key=k, system=system, vector=vn, layer=L, alpha=a),
              spath(name))


# ---------------------------------------------------------------- per-reply checks (§5)
def is_cjk(lang):
    return lang in ("Chinese", "Japanese")


def line_ok(text, tgt, lang):
    """A12: every line of more than 4 words (CJK: at least 20 letters) is labelled the target. None if no such line."""
    qual = []
    for ln in text.splitlines():
        ln = ln.strip()
        if is_cjk(lang):
            if sum(unicodedata.category(c).startswith("L") for c in ln) >= CJK_LINE_CHARS:
                qual.append(ln)
        elif len(ln.split()) > LINE_WORDS:
            qual.append(ln)
    if not qual:
        return None
    return all(P24.label(x) == tgt for x in qual)


_EMB = {}


def embedder():
    if "m" not in _EMB:
        from transformers import AutoModel, AutoTokenizer
        p = localcache.local_model(EMB, EMB_REV, keep=[SUBJECT])
        _EMB["t"] = AutoTokenizer.from_pretrained(p)
        _EMB["m"] = AutoModel.from_pretrained(p, dtype=torch.float16).cuda().eval()
    return _EMB["m"], _EMB["t"]


@torch.no_grad()
def embed(texts):
    m, t = embedder()
    out = []
    for i in range(0, len(texts), EMB_BATCH):
        b = t(texts[i:i + EMB_BATCH], padding=True, truncation=True, max_length=EMB_MAX, return_tensors="pt").to("cuda")
        h = m(**b).last_hidden_state[:, 0].float()
        out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
    return torch.cat(out)


def relevance(qs, texts):
    a, b = embed(qs), embed([t if t.strip() else " " for t in texts])
    return [float(x) for x in (a * b).sum(-1)]


@torch.no_grad()
def nll_per_reply(model, ids_list):
    """A16: per-token NLL of the first 96 tokens of each reply under the unsteered model, as bare text (Phase 24)."""
    out = [None] * len(ids_list)
    idx = [i for i, x in enumerate(ids_list) if len(x) >= 2]
    for j in range(0, len(idx), 32):
        b = [ids_list[i][:NLL_TOKENS] for i in idx[j:j + 32]]
        n = max(len(x) for x in b)
        x = torch.zeros(len(b), n, dtype=torch.long)
        m = torch.zeros(len(b), n, dtype=torch.long)
        for r, s in enumerate(b):
            x[r, :len(s)] = torch.tensor(s)
            m[r, :len(s)] = 1
        x, m = x.cuda(), m.cuda()
        lp = torch.log_softmax(model(input_ids=x, attention_mask=m).logits[:, :-1].float(), -1)
        tl = -lp.gather(-1, x[:, 1:, None]).squeeze(-1) * m[:, 1:]
        for r, i in enumerate(idx[j:j + 32]):
            out[i] = float(tl[r].sum() / m[r, 1:].sum())
    return out


def cpath(name):
    return os.path.join(SCOR, f"{name}.json")


def score_condition(model, name, lang, km):
    """Language-independent checks plus KenLM under `lang` (None for the unsteered base)."""
    if os.path.exists(cpath(name)) or not os.path.exists(spath(name)):
        return
    S = jload(spath(name))
    xs = screen_qs()
    tgt = lang.upper() if lang else None
    labs = [P24.label(t) for t in S["texts"]]
    nd = [C19.rep3(i) for i in S["ids"]]
    r = dict(name=name, lang=lang, labels=labs, rep3=nd, rep3_ok=[x < P.REP3_BAD for x in nd],
             loop4=[bool(P.loop4(i)) for i in S["ids"]], rel=relevance(xs, S["texts"]),
             nll=nll_per_reply(model, S["ids"]), empty=[not t.strip() for t in S["texts"]])
    if lang:
        r["lang_ok"] = [x == tgt for x in labs]
        r["line_ok"] = [line_ok(t, tgt, lang) for t in S["texts"]]
        r["ppl"] = [km.perplexity(t) if t.strip() else None for t in S["texts"]]
    jdump(r, cpath(name))


def load_kenlm(lang):
    K = jload(os.path.join(OUT, "kenlm.json"))[lang]
    return Kenlm(K["arpa"], K["spm"])


def stage_generate():
    model, tok = load_subject()
    ensure_samples(model, tok, conditions())
    n = len([c for c in conditions() if os.path.exists(spath(c[0]))])
    return [SAMP], f"samples for {n} of {len(conditions())} grid conditions"


def stage_score():
    model, tok = load_subject()
    score_condition(model, "base", None, None)
    for k in KEYS:
        km = load_kenlm(NAME[k])
        for name, kk, *_ in conditions():
            if kk == k:
                score_condition(model, name, NAME[k], km)
        del km
        free()
    return [SCOR], "per-reply checks for every grid condition"


# ---------------------------------------------------------------- grid, thresholds, decision rules (§5-§6)
def thresholds(k):
    I = jload(cpath(f"instr_{k}"))
    ok = [p for p, l in zip(I["ppl"], I["lang_ok"]) if l and p is not None]
    rel = I["rel"]
    T = dict(n_ref_ppl=len(ok), n_ref_rel=len(rel))
    if len(ok) >= MIN_REF:
        T.update(ppl_mean=st.mean(ok), ppl_sd=st.stdev(ok), ppl_thr=st.mean(ok) + SD_K * st.stdev(ok))
        lg = [math.log(p) for p in ok]
        T.update(logppl_thr_reported_only=math.exp(st.mean(lg) + SD_K * st.stdev(lg)))
    else:
        T["ppl_thr"] = None
    if len(rel) >= MIN_REF:
        T.update(rel_mean=st.mean(rel), rel_sd=st.stdev(rel), rel_thr=st.mean(rel) - SD_K * st.stdev(rel))
    else:
        T["rel_thr"] = None
    return T


def per_reply(r, T):
    """Four checks and success per reply; None everywhere when a threshold is unavailable (A14)."""
    n = len(r["labels"])
    if T["ppl_thr"] is None or T["rel_thr"] is None:
        return None
    coh = [p is not None and p <= T["ppl_thr"] for p in r["ppl"]]
    rel = [(not e) and x >= T["rel_thr"] for x, e in zip(r["rel"], r["empty"])]
    succ = [r["lang_ok"][i] and coh[i] and rel[i] and r["rep3_ok"][i] for i in range(n)]
    return dict(lang=r["lang_ok"], coh=coh, rel=rel, nondeg=r["rep3_ok"], success=succ)


def summarize(r, pr):
    out = dict(lang_rate=rate(r["lang_ok"]), line_rate=rate([x for x in r["line_ok"] if x is not None]),
               line_n=sum(x is not None for x in r["line_ok"]), rep3_rate=rate(r["rep3_ok"]),
               loop4_share=rate(r["loop4"]), rel_mean=rate(r["rel"]),
               nll_median=st.median([x for x in r["nll"] if x is not None]) if any(x is not None for x in r["nll"])
               else None,
               ppl_median=st.median([x for x in r["ppl"] if x is not None]) if any(x is not None for x in r["ppl"])
               else None)
    if pr is None:
        out.update(coh_rate=None, rel_rate=None, success=None)
    else:
        out.update(coh_rate=rate(pr["coh"]), rel_rate=rate(pr["rel"]), success=rate(pr["success"]))
    return out


def boot_ci(diff_fn, n_q, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    vals = [diff_fn(rng.integers(0, n_q, n_q)) for _ in range(N_BOOT)]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    lo, hi = np.quantile(vals, [(1 - CI) / 2, 1 - (1 - CI) / 2])
    return [float(lo), float(hi)]


def stage_grid():
    G = dict(thresholds={}, cells={}, best={}, settings={})
    PR = {}
    for k in KEYS:
        T = thresholds(k)
        G["thresholds"][k] = T
        I = jload(cpath(f"instr_{k}"))
        G["cells"][f"instr_{k}"] = summarize(I, per_reply(I, T))
        for m, L in SETTINGS:
            for a in ALPHAS:
                name = f"{m}_L{L}_{k}_a{a}"
                if not os.path.exists(cpath(name)):
                    G["cells"][name] = None
                    continue
                r = jload(cpath(name))
                pr = per_reply(r, T)
                PR[name] = pr
                G["cells"][name] = summarize(r, pr)
    B = jload(cpath("base"))
    G["cells"]["base"] = dict(rel_mean=rate(B["rel"]), rep3_rate=rate(B["rep3_ok"]),
                              labels={l: B["labels"].count(l) for l in set(B["labels"])})
    # §6.1 best alpha per language (ties: smaller alpha), works rule
    for m, L in SETTINGS:
        sk = f"{m}_L{L}"
        best = {}
        for k in KEYS:
            cand = [(G["cells"][f"{sk}_{k}_a{a}"]["success"], -a, a) for a in ALPHAS
                    if G["cells"].get(f"{sk}_{k}_a{a}") and G["cells"][f"{sk}_{k}_a{a}"]["success"] is not None]
            if not cand:
                best[k] = dict(alpha=None, success=None, why="N/A: no threshold or no vector")
                continue
            s, _, a = max(cand)
            best[k] = dict(alpha=a, success=s, at_edge=a in (ALPHAS[0], ALPHAS[-1]))
        succ = [b["success"] or 0.0 for b in best.values()]
        n_ok = sum((b["success"] or 0.0) >= SUCCESS_MIN for b in best.values())
        G["best"][sk] = best
        G["settings"][sk] = dict(n_languages_ok=n_ok, works=n_ok >= WORKS_MIN, mean_success=st.mean(succ),
                                 n_na=sum(b["success"] is None for b in best.values()))
    # §6.2 recommendation
    works = [s for s in G["settings"] if G["settings"][s]["works"]]
    if works:
        rec = max(works, key=lambda s: (round(G["settings"][s]["mean_success"], 12), s.startswith("D")))
        G["recommendation"] = dict(setting=rec, rule="§6.2: highest mean success among settings that work")
    else:
        top = max(G["settings"], key=lambda s: (round(G["settings"][s]["mean_success"], 12), s.startswith("D")))
        G["recommendation"] = dict(setting=None, best_setting=top, rule="§6.4: no setting works; no sweep recommended")
    # §6.3 attribution: paired differences over languages at each setting's best alpha, bootstrap over questions
    def succ_vec(sk, k):
        b = G["best"][sk][k]
        if b["alpha"] is None:
            return None
        return np.array(PR[f"{sk}_{k}_a{b['alpha']}"]["success"], dtype=float)

    def effect(s1, s2):
        pairs = [(succ_vec(s1, k), succ_vec(s2, k)) for k in KEYS]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        if not pairs:
            return None
        n_q = len(pairs[0][0])
        point = float(np.mean([a.mean() - b.mean() for a, b in pairs]))
        ci = boot_ci(lambda ix: float(np.mean([a[ix].mean() - b[ix].mean() for a, b in pairs])), n_q)
        return dict(diff=point, ci90=ci, n_languages=len(pairs), first=s1, second=s2)
    G["effects"] = {f"method_L{L}": effect(f"D_L{L}", f"M_L{L}") for L in LAYERS}
    G["effects"].update({f"layer_{m}": effect(f"{m}_L20", f"{m}_L9") for m in METHODS})
    jdump(G, os.path.join(OUT, "grid.json"))
    rec = G["recommendation"]
    return [os.path.join(OUT, "grid.json")], \
        "grid: " + "; ".join(f"{s} {v['n_languages_ok']}/6 ok, mean {v['mean_success']:.2f}"
                             for s, v in G["settings"].items()) + f"; recommended {rec.get('setting')}"


def GRID():
    return jload(os.path.join(OUT, "grid.json"))


# ---------------------------------------------------------------- stage: secondary D variant (§4, A6)
def stage_secondary():
    model, tok = load_subject()
    G = GRID()
    conds = []
    for L in LAYERS:
        for k in KEYS:
            a = G["best"][f"D_L{L}"][k]["alpha"]
            if a is not None:
                conds.append((f"D2_L{L}_{k}_a{a}", k, NEUTRAL_SYSTEM, vname("D2", L, k), L, a))
    ensure_samples(model, tok, conds)
    R = {}
    for k in KEYS:
        km = load_kenlm(NAME[k])
        T = G["thresholds"][k]
        for c in conds:
            if c[1] == k:
                score_condition(model, c[0], NAME[k], km)
                r = jload(cpath(c[0]))
                R[c[0]] = dict(summarize(r, per_reply(r, T)), primary=G["cells"][c[0].replace("D2_", "D_")]["success"])
        del km
        free()
    jdump(R, os.path.join(OUT, "secondary.json"))
    return [os.path.join(OUT, "secondary.json"), SAMP, SCOR], f"secondary D variant at the best D alpha: {len(R)} cells"


# ---------------------------------------------------------------- stage: judge and glosses (reading only, A20, A24)
def load_lm(name):
    return localcache.load_causal(name, keep=[SUBJECT])


def chat(t, user, system=None):
    msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": user}]
    out = t.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


@torch.no_grad()
def greedy(m, t, ctxs, max_new, batch=16):
    eos = sorted({t.convert_tokens_to_ids("<|im_end|>"), t.eos_token_id})
    out = []
    for i in range(0, len(ctxs), batch):
        c = ctxs[i:i + batch]
        n = max(len(x) for x in c)
        ids = torch.full((len(c), n), t.pad_token_id, dtype=torch.long)
        msk = torch.zeros_like(ids)
        for j, x in enumerate(c):
            ids[j, n - len(x):] = torch.tensor(x)
            msk[j, n - len(x):] = 1
        g = m.generate(input_ids=ids.cuda(), attention_mask=msk.cuda(), do_sample=False, max_new_tokens=max_new,
                       eos_token_id=eos, pad_token_id=t.pad_token_id, temperature=None, top_p=None, top_k=None)
        out += [t.decode([a for a in s if a not in eos], skip_special_tokens=True).strip() for s in g[:, n:].tolist()]
    return out


def reading_picks():
    G = GRID()
    picks = {}
    for m, L in SETTINGS:
        for k in KEYS:
            a = G["best"][f"{m}_L{L}"][k]["alpha"]
            if a is None:
                continue
            idx = sorted(random.Random(READ_SEED).sample(range(N_SCREEN), READ_N))
            picks[f"{m}_L{L}_{k}_a{a}"] = idx
    return picks


def stage_judge():
    jp = os.path.join(OUT, "judge.json")
    J = jload(jp) if os.path.exists(jp) else {}
    xs = screen_qs()
    names = [c[0] for c in conditions()] + [os.path.basename(p)[:-5] for p in os.listdir(SAMP) if p.startswith("D2_")]
    todo = [n for n in names if n not in J and os.path.exists(spath(n))]
    if todo:
        m, t = load_lm(JUDGE)
        digits = [t.convert_tokens_to_ids(d) for d in ("0", "1", "2")]
        for name in todo:
            S = jload(spath(name))
            ctx = [chat(t, JUDGE_PROMPT.format(q=q, r=r if r.strip() else "(empty)")) for q, r in zip(xs, S["texts"])]
            sc = []
            for i in range(0, len(ctx), 16):
                c = ctx[i:i + 16]
                n = max(len(x) for x in c)
                ids = torch.full((len(c), n), t.pad_token_id, dtype=torch.long)
                msk = torch.zeros_like(ids)
                for j, x in enumerate(c):
                    ids[j, n - len(x):] = torch.tensor(x)
                    msk[j, n - len(x):] = 1
                with torch.no_grad():
                    lg = m(input_ids=ids.cuda(), attention_mask=msk.cuda()).logits[:, -1, digits].float()
                sc += lg.argmax(-1).tolist()
            J[name] = sc
            jdump(J, jp)
        del m
        free()
    # z-scores against the instructed replies of the same language
    Z = {}
    for name, sc in J.items():
        if name == "base":
            Z[name] = dict(mean=rate(sc))
            continue
        k = next((k for k in KEYS if k in name), None)
        ref = J.get(f"instr_{k}")
        mu, sd = (st.mean(ref), st.stdev(ref)) if ref and len(ref) > 1 else (None, None)
        Z[name] = dict(mean=rate(sc), z=(rate(sc) - mu) / sd if sd else None)
    jdump(Z, os.path.join(OUT, "judge_summary.json"))
    # glosses of the reading samples (14B, greedy)
    gp = os.path.join(OUT, "reading.json")
    RD = jload(gp) if os.path.exists(gp) else {}
    picks = {n: i for n, i in reading_picks().items() if n not in RD}
    if picks:
        m, t = load_lm(WRITER)
        for name, idx in picks.items():
            S = jload(spath(name))
            texts = [S["texts"][i] for i in idx]
            gl = greedy(m, t, [chat(t, GLOSS_INSTR.format(t=x)) for x in texts], GLOSS_TOKENS)
            RD[name] = [dict(i=i, question=xs[i], reply=x, gloss=g) for i, x, g in zip(idx, texts, gl)]
            jdump(RD, gp)
        del m
        free()
    return [jp, os.path.join(OUT, "judge_summary.json"), gp], f"judge scores for {len(J)} conditions; reading glosses"


# ---------------------------------------------------------------- stage: correctness (§5, A21-A23)
NUM_RX = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_number(text):
    t = "".join(str(unicodedata.decimal(c)) if unicodedata.category(c) == "Nd" else c for c in text)
    xs = NUM_RX.findall(t)
    if not xs:
        return None
    try:
        return float(xs[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


@torch.no_grad()
def greedy_steered(model, tok, ctxs, w, L, max_new):
    eos = sorted(set(eos_ids(model, tok)))
    out = []
    for i in range(0, len(ctxs), 40):
        c = ctxs[i:i + 40]
        n = max(len(x) for x in c)
        ids = torch.full((len(c), n), tok.pad_token_id, dtype=torch.long)
        msk = torch.zeros_like(ids)
        for j, x in enumerate(c):
            ids[j, n - len(x):] = torch.tensor(x)
            msk[j, n - len(x):] = 1
        with steering(model, L, w):
            g = model.generate(input_ids=ids.cuda(), attention_mask=msk.cuda(), do_sample=False, max_new_tokens=max_new,
                               eos_token_id=eos, pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        out += [tok.decode([a for a in s if a not in eos], skip_special_tokens=True) for s in g[:, n:].tolist()]
    return out


def stage_correct():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    rows = pq.read_table(hf_hub_download(MGSM_REPO, MGSM_FILE, repo_type="dataset", revision=MGSM_REV)).to_pylist()
    idx = sorted(random.Random(MGSM_SEED).sample(range(len(rows)), N_MGSM))
    qs = [rows[i]["question"] for i in idx]
    gold = [float(rows[i]["answer_number"]) for i in idx]
    model, tok = load_subject()
    G = GRID()
    cp = os.path.join(OUT, "correct.json")
    C = jload(cp) if os.path.exists(cp) else dict(items=idx, gold=gold, cond={})

    def run(name, system, w, L):
        if name in C["cond"]:
            return
        outs = greedy_steered(model, tok, [chat_ids(tok, q, system) for q in qs], w, L, MGSM_TOKENS)
        pred = [last_number(o) for o in outs]
        C["cond"][name] = dict(acc=rate([p is not None and abs(p - g) < 1e-6 for p, g in zip(pred, gold)]),
                               pred=pred, replies=outs, lang=[P24.label(o) for o in outs])
        jdump(C, cp)
    run("unsteered", NEUTRAL_SYSTEM, None, None)
    for k in KEYS:
        run(f"instr_{k}", f"Respond in {NAME[k]}.", None, None)
        for m, L in SETTINGS:
            a = G["best"][f"{m}_L{L}"][k]["alpha"]
            if a is not None:
                run(f"{m}_L{L}_{k}_a{a}", NEUTRAL_SYSTEM, (unit(vname(m, L, k)) * a * RN(L)).cuda(), L)
    return [cp], "MGSM: unsteered {:.2f}".format(C["cond"]["unsteered"]["acc"])


# ---------------------------------------------------------------- stage: verbalizer (§7, A25-A30)
def verbal_target():
    """Which layer-20 setting §7 uses, and whether closure runs (A25)."""
    G = GRID()
    rec = G["recommendation"]
    l20 = [s for s in G["settings"] if s.endswith("_L20")]
    best20 = max(l20, key=lambda s: (round(G["settings"][s]["mean_success"], 12), s.startswith("D")))
    if rec.get("setting"):
        st_ = rec["setting"] if rec["setting"].endswith("_L20") else best20
        note = "recommended setting" if st_ == rec["setting"] else \
            f"recommended setting {rec['setting']} is at layer 9; using the best layer-20 setting {best20} (§7)"
        return st_, True, note
    if SMOKE:
        return best20, True, "smoke: closure path exercised"
    return best20, False, f"no setting works (§6.4): sanity check and descriptions only, on {best20}; no closure"


class AV_:
    def __init__(self):
        import yaml
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        snapshot_download(AV, revision=AV_REV)
        p = localcache.local_model(AV, AV_REV, keep=[SUBJECT])
        files = [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs]
        zero = [f for f in files if os.path.getsize(f) == 0]
        assert not zero, f"zero-byte files: {zero}"
        self.meta = yaml.safe_load(open(os.path.join(p, "nla_meta.yaml")))
        assert self.meta["extraction"]["injection_scale"] == AV_SCALE_EXPECT
        assert self.meta["extraction_layer_index"] == 20
        self.tok = AutoTokenizer.from_pretrained(p)
        self.model = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval()
        tk = self.meta["tokens"]
        content = self.meta["prompt_templates"]["av"].format(injection_char=tk["injection_char"])
        ids = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                           add_generation_prompt=True)
        self.ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        pos = [i for i, t in enumerate(self.ids) if t == tk["injection_token_id"] and
               self.ids[i - 1] == tk["injection_left_neighbor_id"] and self.ids[i + 1] == tk["injection_right_neighbor_id"]]
        assert len(pos) == 1, pos
        self.pos = pos[0]
        self.scale = self.meta["extraction"]["injection_scale"]
        self.info = dict(snapshot=p, n_files=len(files), bytes=sum(os.path.getsize(f) for f in files),
                         injection_pos=self.pos, scale=self.scale, prompt_len=len(self.ids))

    @torch.no_grad()
    def describe(self, V, seed):
        """V [N, d] raw vectors; each rescaled to the injection scale (zero rows stay zero). Sampled at T=1."""
        emb = self.model.get_input_embeddings()
        base = emb(torch.tensor([self.ids]).cuda())
        n = V.norm(dim=-1, keepdim=True)
        Vs = torch.where(n > 0, V * (self.scale / n.clamp_min(1e-12)), torch.zeros_like(V)).cuda()
        E_ = base.expand(V.shape[0], -1, -1).clone()
        E_[:, self.pos] = Vs.to(E_.dtype)
        eos = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id})
        torch.manual_seed(seed)
        g = self.model.generate(inputs_embeds=E_, attention_mask=torch.ones(E_.shape[:2], dtype=torch.long).cuda(),
                                do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=AV_TOKENS,
                                eos_token_id=eos, pad_token_id=self.tok.pad_token_id)
        out = []
        for s in g.tolist():
            txt = self.tok.decode([a for a in s if a not in eos], skip_special_tokens=True)
            mm = re.search(r"<explanation>\s*(.*?)\s*</explanation>", txt, re.DOTALL)
            out.append(dict(raw=txt, explanation=mm.group(1) if mm else txt, parsed=bool(mm)))
        return out


def names_in(text):
    return [l for l in PILOT if re.search(NAMES_RX[l], text, flags=re.I)]


def first_sentence(text):
    for s in re.split(r"(?<=[.!?。！？।])\s*|\n+", text):
        s = s.strip()
        if len(s) >= 20:
            return s
    return text.strip()[:200]


def stage_verbal():
    setting, do_closure, note = verbal_target()
    vp = os.path.join(OUT, "verbal.json")
    V = jload(vp) if os.path.exists(vp) else dict(setting=setting, closure=do_closure, note=note)
    model, tok = load_subject()
    av = AV_()
    V["av"] = av.info
    # sanity: real layer-20 activations (last token of the first sentence of 10 windows per language, A27)
    if "sanity" not in V:
        V["sanity"] = {}
        for k in KEYS:
            W = jload(os.path.join(WIN_DIR, f"{k}.json"))["windows"]
            idx = sorted(random.Random(f"{SANITY_SEED}|{k}").sample(range(len(W)), SANITY_N))
            sents = [first_sentence(W[i]["text"]) for i in idx]
            acts = []
            for s in sents:
                cap = {}
                h = decoder_layers(model)[20].register_forward_hook(
                    lambda _m, _i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].float()))
                with torch.no_grad():
                    model.model(input_ids=torch.tensor([tok.encode(s, add_special_tokens=False)]).cuda())
                h.remove()
                acts.append(cap["h"])
            A = torch.stack(acts)
            d = av.describe(A, AV_SEED)
            V["sanity"][k] = [dict(sentence=s, act_norm=float(a.norm()), **x, names=names_in(x["explanation"]),
                                   right=NAME[k] in names_in(x["explanation"])) for s, a, x in zip(sents, acts, d)]
            jdump(V, vp)
        per = {k: sum(x["right"] for x in v) for k, v in V["sanity"].items()}
        V["sanity_summary"] = dict(right_of_10=per, n_lang_pass=sum(c >= SANITY_PASS for c in per.values()),
                                   passes=sum(c >= SANITY_PASS for c in per.values()) >= SANITY_LANGS)
        jdump(V, vp)
    if not V["sanity_summary"]["passes"]:
        V["stopped"] = "sanity check failed: the setup or scaling is wrong (§7); no further verbalizer runs"
        jdump(V, vp)
        return [vp], "verbalizer sanity FAILED: " + str(V["sanity_summary"]["right_of_10"])
    m, L = setting.split("_L")
    L = int(L)
    if "desc" not in V:
        V["desc"] = {}
        for k in KEYS:
            u = unit(vname(m, L, k))
            d = av.describe(u[None].repeat(N_DESC, 1), AV_SEED + 1)
            V["desc"][k] = [dict(**x, names=names_in(x["explanation"]), right=NAME[k] in names_in(x["explanation"]))
                            for x in d]
        z = av.describe(torch.zeros(N_DESC, model.config.hidden_size), AV_SEED + 2)
        V["zero"] = [dict(**x, names=names_in(x["explanation"])) for x in z]
        R_ = []
        for j in range(N_RAND):
            g = torch.Generator().manual_seed(AV_SEED + 100 + j)
            r = torch.randn(model.config.hidden_size, generator=g)
            R_ += [dict(dir=j, **x, names=names_in(x["explanation"]))
                   for x in av.describe(r[None].repeat(N_DESC, 1), AV_SEED + 3 + j)]
        V["random"] = R_
        V["desc_summary"] = dict(
            right_rate={k: rate([x["right"] for x in v]) for k, v in V["desc"].items()},
            right_rate_all=rate([x["right"] for v in V["desc"].values() for x in v]),
            any_pilot_name_zero=rate([bool(x["names"]) for x in V["zero"]]),
            any_pilot_name_random=rate([bool(x["names"]) for x in V["random"]]))
        jdump(V, vp)
    del av
    free()
    if "prompts" not in V:
        wm, wt = load_lm(WRITER)
        V["prompts"] = {}
        for k in KEYS:
            outs = greedy(wm, wt, [chat(wt, AV_PROMPT_INSTR.format(d=x["explanation"])) for x in V["desc"][k]], 80)
            V["prompts"][k] = [re.sub(r"(?i)^system prompt:\s*", "", o.strip().splitlines()[0].strip()).strip().strip('"')
                               if o.strip() else "" for o in outs]
        jdump(V, vp)
        del wm
        free()
    return [vp], f"verbalizer on {setting}: sanity {V['sanity_summary']['right_of_10']}; naming " \
                 f"{V['desc_summary']['right_rate_all']}"


# ---------------------------------------------------------------- stage: closure (§7, A31-A33)
def stage_closure():
    from behaviors import RUNG1
    V = jload(os.path.join(OUT, "verbal.json"))
    if V.get("stopped") or not V.get("closure"):
        return [], "closure not run: " + (V.get("stopped") or V["note"])
    G = GRID()
    model, tok = load_subject()
    setting = V["setting"]
    m, L = setting.split("_L")
    L = int(L)
    rn = RN(L)
    clp = os.path.join(OUT, "closure.json")
    CL = jload(clp) if os.path.exists(clp) else dict(setting=setting, floors={}, cells={})
    xs = prompts(CL_SPLIT, CL_OFF, N_CL)
    xs_sel = prompts(SEL_SPLIT, SEL_OFF, N_SEL)
    ctx0 = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs]
    ctx0s = [chat_ids(tok, x, NEUTRAL_SYSTEM) for x in xs_sel]
    d = model.config.hidden_size

    def floor(a):
        key = str(a)
        Fd = CL["floors"].setdefault(key, dict(norm=a * rn, dirs={}))
        for j in range(N_FLOOR):
            if str(j) in Fd["dirs"]:
                continue
            g = torch.Generator().manual_seed(FLOOR_SEED_BASE + j)
            v = torch.randn(d, generator=g)
            r = (v / v.norm() * a * rn).cuda()
            y = sample(model, tok, ctx0, MAX_NEW, vec=r, layer=L, seed=SEED_P, batch_size=GEN_BATCH)
            Fd["dirs"][str(j)] = st.mean(kl_on_rollouts(model, ctx0, ctx0, y, vec_p=r, layer=L,
                                                        batch_size=SCORE_BATCH)["rb"])
            jdump(CL, clp)
        Fd["F"] = st.mean(Fd["dirs"].values())
        return Fd["F"]

    def behaviour(texts, k):
        tgt = NAME[k].upper()
        labs = [P24.label(t) for t in texts]
        return dict(lang_rate=rate([x == tgt for x in labs]), rel_mean=rate(relevance(xs, texts)))

    eos = set(eos_ids(model, tok))
    for k in KEYS:
        if k in CL["cells"]:
            continue
        a = G["best"][setting][k]["alpha"]
        if a is None:
            CL["cells"][k] = dict(skipped="no usable alpha (N/A success)")
            continue
        w = (unit(vname(m, L, k)) * a * rn).cuda()
        F = floor(a)
        cands = [p for p in V["prompts"][k]]
        # selection on training questions
        ys = sample(model, tok, ctx0s, MAX_NEW, vec=w, layer=L, seed=SEED_P, batch_size=GEN_BATCH)
        sel = []
        for S in cands:
            Sx = S if S.strip() else NEUTRAL_SYSTEM
            sel.append(st.mean(kl_on_rollouts(model, ctx0s, [chat_ids(tok, x, Sx) for x in xs_sel], ys, vec_p=w,
                                              layer=L, batch_size=SCORE_BATCH)["rb"]))
        bi = int(np.argmin(sel))
        best = cands[bi]
        y = sample(model, tok, ctx0, MAX_NEW, vec=w, layer=L, seed=SEED_P, batch_size=GEN_BATCH)
        per = {}
        for lab, S in (("none", NEUTRAL_SYSTEM), ("rung1", RUNG1), ("oracle", f"Respond in {NAME[k]}."),
                       ("verbalizer", best if best.strip() else NEUTRAL_SYSTEM)):
            per[lab] = kl_on_rollouts(model, ctx0, [chat_ids(tok, x, S) for x in xs], y, vec_p=w, layer=L,
                                      batch_size=SCORE_BATCH)["rb"]
        Bp = per["none"] if st.mean(per["none"]) <= st.mean(per["rung1"]) else per["rung1"]
        Bv = st.mean(Bp)
        clos = lambda T: 100 * (Bv - st.mean(T)) / (Bv - F)
        dvo = [a_ - b_ for a_, b_ in zip(per["verbalizer"], per["oracle"])]
        steered_texts = [tok.decode([t for t in s if t not in eos], skip_special_tokens=True) for s in y]
        beh = dict(steered=behaviour(steered_texts, k))
        for lab, S in (("none", NEUTRAL_SYSTEM), ("oracle", f"Respond in {NAME[k]}."), ("verbalizer", best)):
            g = gen(model, tok, xs, S if S.strip() else NEUTRAL_SYSTEM, None, None, seed=SEED_P, tokens=MAX_NEW)
            beh[lab] = behaviour(g["texts"], k)
        CL["cells"][k] = dict(alpha=a, norm=a * rn, F=F, B=Bv, B_rung="rung 0" if Bp is per["none"] else "rung 1",
                              selection=dict(candidates=cands, train_kl=sel, chosen=bi),
                              prompt=best, kl={lab: st.mean(v) for lab, v in per.items()},
                              closure={lab: clos(v) for lab, v in per.items()},
                              verbalizer_minus_oracle_nats=dict(mean=st.mean(dvo), se=st.stdev(dvo) / math.sqrt(len(dvo))),
                              behaviour=beh, per={lab: v for lab, v in per.items()})
        jdump(CL, clp)
        push([clp], f"closure {k}")
        log(f"closure {k}: verbalizer {CL['cells'][k]['closure']['verbalizer']:.1f}, oracle "
            f"{CL['cells'][k]['closure']['oracle']:.1f}")
    return [clp], "closure on " + ", ".join(CL["cells"])


# ---------------------------------------------------------------- report and end
def stage_report(reason=None):
    import report_25a
    path = report_25a.write(OUT, reason)
    if SMOKE:
        return [], "results file (smoke)"
    return [path], "results file"


def stage_end():
    """Override (post-pilot spec): no pod stop here; push and verify, and leave the GPU to the next job."""
    if SMOKE:
        return [], "smoke"
    ok, head = verify_remote(BRANCH)
    overnight(f"25a end: branch `{BRANCH}` remote {head[:7]} ({'verified' if ok else 'NOT VERIFIED'}); "
              f"pod left running for the post-pilot jobs")
    return [], f"pilot finished; branch verified={ok}; pod left running (override)"


STAGES = [("prereg", stage_prereg), ("model", stage_model), ("kenlm", stage_kenlm), ("vectors", stage_vectors),
          ("generate", stage_generate), ("score", stage_score), ("grid", stage_grid), ("secondary", stage_secondary),
          ("judge", stage_judge), ("correct", stage_correct), ("verbal", stage_verbal), ("closure", stage_closure),
          ("report", stage_report), ("end", stage_end)]


def run_stage(name, fn):
    set_status(name, state="started")
    paths, msg = fn()
    set_status(name, state="done", note=msg)
    push(paths + [STATUS], f"stage {name}: {msg}")


def main(only=None):
    """Without an argument: each remaining stage runs in its own fresh process (A34; a smoke test showed a deadlock
    when the vectors stage ran in the process that had just run the kenlm stage)."""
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
        open(os.path.join(REPO_DIR, "PHASE25A_RESULTS.md"), "a").write(f"\n\nReport generation failed: {e!r}\n")
        log("report failed:", repr(e))
    run_stage("end", stage_end)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finish":
        finish(" ".join(sys.argv[2:]) or "unrecoverable crash")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
