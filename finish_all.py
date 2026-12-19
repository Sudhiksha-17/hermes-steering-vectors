"""Post-pilot spec §4: push and verify every branch, write and verify the incremental bundle, update
/workspace/OVERNIGHT_STATUS.md, and stop the pod only if all of that succeeded; otherwise write PHASE25_BLOCKED.txt."""
import os
import shutil
import subprocess
import time

MAIN = "/root/hermes-steering-vectors"
BRANCHES = {"phase25a": MAIN, "phase18-control": "/root/wt/phase18-control", "distill-pilot": "/root/wt/distill-pilot"}
BASE = "7c7d72c"                                     # phase24-nll head, the parent of phase25a
BUNDLE_DIR = "/workspace/phase25_backup"
OVN = "/workspace/OVERNIGHT_STATUS.md"
ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0")


def ov(line):
    with open(OVN, "a") as f:
        f.write(f"- {line}\n")


def git(cwd, *a, timeout=900):
    return subprocess.run(["timeout", str(timeout), "git", *a], cwd=cwd, env=ENV, capture_output=True, text=True)


HOLD = "/workspace/FINISH_HOLD"                       # created by the monitoring session so the hand-written
HOLD_MAX = 3 * 3600                                  # report sections can be pushed first; never waits > 3 h


def main():
    t0 = time.time()
    if os.path.exists(HOLD):
        ov(f"25 finish: waiting for {HOLD} to be removed (at most {HOLD_MAX // 3600} h)")
        while os.path.exists(HOLD) and time.time() - t0 < HOLD_MAX:
            time.sleep(60)
        ov(f"25 finish: hold {'released' if not os.path.exists(HOLD) else 'timed out'} after {(time.time() - t0) / 60:.0f} min")
    problems = []
    ov(f"25 finish started at {time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    for br, wt in BRANCHES.items():
        if not os.path.isdir(wt):
            problems.append(f"{br}: worktree {wt} missing")
            ov(f"25 finish: branch `{br}`: worktree missing")
            continue
        head = git(wt, "rev-parse", br).stdout.strip()
        for _ in range(3):
            git(wt, "push", "-q", "origin", f"{br}:refs/heads/{br}")
            r = git(wt, "ls-remote", "origin", f"refs/heads/{br}", timeout=60).stdout.split()
            if r and r[0] == head:
                break
            time.sleep(30)
        ok = bool(r) and r[0] == head
        ov(f"25 finish: branch `{br}` local {head[:7]}, remote {r[0][:7] if r else 'missing'} "
           f"({'verified' if ok else 'NOT VERIFIED'})")
        if not ok:
            problems.append(f"{br}: push not verified")
    os.makedirs(BUNDLE_DIR, exist_ok=True)
    tmp = f"/root/phase25_{os.getpid()}.bundle"
    out = os.path.join(BUNDLE_DIR, "phase25.bundle")
    refs = [b for b in BRANCHES if git(MAIN, "rev-parse", "--verify", b).returncode == 0]
    r = git(MAIN, "bundle", "create", tmp, f"^{BASE}", *refs)
    if r.returncode == 0:
        shutil.copyfile(tmp, out + ".part")
        os.replace(out + ".part", out)
        os.remove(tmp)
    v = git(MAIN, "bundle", "verify", out)
    if r.returncode != 0 or v.returncode != 0:
        problems.append(f"bundle failed: {r.stderr.strip()[-300:]} {v.stderr.strip()[-300:]}")
    ov(f"25 finish: bundle {out} with {refs} since {BASE}: "
       f"{'verified' if r.returncode == 0 and v.returncode == 0 else 'FAILED'}")
    if problems:
        msg = f"Phase 25 BLOCKED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\n" + "\n".join(problems) + "\n"
        for p in (os.path.join(MAIN, "PHASE25_BLOCKED.txt"), "/workspace/PHASE25_BLOCKED.txt"):
            open(p, "w").write(msg)
        ov("25 finish: problems, pod left running: " + "; ".join(problems))
        return 4
    pod = os.environ.get("RUNPOD_POD_ID")
    ov(f"25 finish: all pushes and the bundle verified; stopping pod {pod} at {time.strftime('%Y-%m-%dT%H:%M:%S')} UTC")
    subprocess.run(["runpodctl", "stop", "pod", pod])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
