"""Load model weights from RAM (/dev/shm), not from /workspace.

/workspace is a geesefs (S3-backed FUSE) mount. In the Phase 25a smoke test, two processes hung for good with a thread
in the kernel's FUSE wait (`request_wait_answer`) and no open file: a page fault on memory-mapped safetensors weights
that the mount never answered. Plain sequential reads of the same files work. So each snapshot is copied once, with
plain reads, into /dev/shm (tmpfs; the pod has ~2 TB of RAM and a 117 GB /dev/shm), and loaded from there.
"""
import os
import shutil
import time

SHM = "/dev/shm/hf"
SLACK = 4 << 30


def _size(d):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs)


def local_model(repo, revision=None, keep=()):
    """Path of a RAM copy of the snapshot of `repo` at `revision` (downloaded to the HF cache first if needed).
    Other copies are evicted, oldest first, when space is short; names in `keep` are never evicted."""
    from huggingface_hub import snapshot_download
    src = snapshot_download(repo, revision=revision)
    rev = revision or os.path.basename(src)
    name = f"{repo.replace('/', '--')}@{rev}"
    dst = os.path.join(SHM, name)
    if os.path.exists(os.path.join(dst, ".complete")):
        return dst
    os.makedirs(SHM, exist_ok=True)
    files = [os.path.relpath(os.path.join(dp, f), src) for dp, _, fs in os.walk(src) for f in fs]
    need = sum(os.path.getsize(os.path.join(src, f)) for f in files)
    keep = {f"{r.replace('/', '--')}@" for r in keep}
    while shutil.disk_usage(SHM).free < need + SLACK:
        old = sorted((d for d in os.listdir(SHM) if not any(d.startswith(k) for k in keep) and d != name
                      and not (d.endswith(".part") and time.time() - os.path.getmtime(os.path.join(SHM, d)) < 1800)),
                     key=lambda d: os.path.getmtime(os.path.join(SHM, d)))   # a copy in progress is never evicted
        if not old:
            raise RuntimeError(f"/dev/shm too small for {repo}: need {need >> 30} GB")
        shutil.rmtree(os.path.join(SHM, old[0]), ignore_errors=True)
    tmp = dst + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    for f in files:
        os.makedirs(os.path.dirname(os.path.join(tmp, f)), exist_ok=True)
        with open(os.path.join(src, f), "rb") as a, open(os.path.join(tmp, f), "wb") as b:
            shutil.copyfileobj(a, b, 64 << 20)
        assert os.path.getsize(os.path.join(tmp, f)) == os.path.getsize(os.path.join(src, f)), f
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)
    open(os.path.join(dst, ".complete"), "w").write(src)
    return dst


def load_causal(repo, revision=None, keep=(), padding_side="left"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = local_model(repo, revision, keep)
    tok = AutoTokenizer.from_pretrained(p)
    tok.padding_side = padding_side
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m, tok
