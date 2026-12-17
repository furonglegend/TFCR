#!/usr/bin/env python3
"""Iterate the TRACE-ALLOC experiment campaign on the ZJU A100 server.

One invocation does a single SSH round trip to read GPU state, our running
jobs, the server-side queue directories and the result inventory.  It then
launches at most one pending job per free GPU, pulls every new result JSON,
detects jobs that died with an error, and appends exactly one status line to
results/iterate.log.  The loop that calls this script stops when the status
line reports ALL_DONE.

Server-side layout:
  /97/fr/tracealloc/queue/{pending,running,done,failed}   job shell scripts
  /97/fr/tracealloc/results/                               result JSONs
  /98/fr_orbit_x_v2/tracealloc_runs/<tag>/                 adapters, big caches
A job script is self-contained: it exports its environment, cd's into the
project root, runs one training or one evaluation, and writes its JSON into
the results directory.  iterate.py only schedules and collects.
"""
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"E:\pyproject\rldata"
LOCAL_RESULTS = os.path.join(ROOT, "tracealloc", "results")
KEY = os.path.join(ROOT, "tools", "ssh", "id_capg161_use")
HOST = "fr@10.130.142.21"
PORT = "6303"
REMOTE_ROOT = "/97/fr/tracealloc"
REMOTE_RESULTS = REMOTE_ROOT + "/results"
REMOTE_QUEUE = REMOTE_ROOT + "/queue"
BAD_GPUS = (0, 2)
FLAKY_GPUS = (2,)
SSH = ["ssh", "-p", PORT, "-i", KEY, "-o", "StrictHostKeyChecking=no",
       "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=15", HOST]


def ssh(cmd, timeout=120):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, encoding="utf-8",
                          errors="replace", timeout=timeout)


def free_gpus(head):
    out = []
    for line in head.splitlines():
        if "MiB" in line:
            parts = [p.strip() for p in line.split(",")]
            idx, mem = int(parts[0]), int(parts[1].split()[0])
            if mem < 2000 and idx not in BAD_GPUS:
                out.append(idx)
    return out


def main():
    os.makedirs(LOCAL_RESULTS, exist_ok=True)
    probe = ssh("hostname; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; "
                "echo PS; for f in " + REMOTE_QUEUE + "/running/*.pid; do [ -f \"$f\" ] || continue; p=$(cat \"$f\"); kill -0 \"$p\" 2>/dev/null && basename \"$f\" .pid; done; "
                f"echo Q; ls {REMOTE_QUEUE}/pending 2>/dev/null; echo R; ls {REMOTE_QUEUE}/running 2>/dev/null; "
                f"echo F; ls {REMOTE_QUEUE}/failed 2>/dev/null; echo J; ls {REMOTE_RESULTS} 2>/dev/null | grep -c json; "
                f"echo A; test -f {REMOTE_QUEUE}/CAMPAIGN_ACTIVE && echo yes || echo no")
    if probe.returncode != 0:
        line = f"{time.strftime('%m-%d_%H:%M')} SSH_FAIL {probe.stderr[:200].strip()}"
        print(line)
        return 3
    head = probe.stdout
    lines = head.splitlines()
    mark = {}
    for i, l in enumerate(lines):
        if l in ("PS", "Q", "R", "F", "J", "A") and l not in mark:
            mark[l] = i

    def section(a, b):
        if a not in mark:
            return []
        end = mark.get(b, len(lines))
        return [x for x in lines[mark[a] + 1:end] if x.strip()]

    running = "\n".join(section("PS", "Q"))
    pending = section("Q", "R")
    inrun = section("R", "F")
    failed = section("F", "J")
    n_remote = lines[mark["J"] + 1].strip() if "J" in mark and mark["J"] + 1 < len(lines) else "0"
    active = ("A" in mark and mark["A"] + 1 < len(lines)
              and lines[mark["A"] + 1].strip() == "yes")

    free = free_gpus(head)
    launched = []
    for job in sorted(pending):
        if not free:
            break
        g = free.pop(0)
        extra = ""
        if g in FLAKY_GPUS:
            extra = "export CUBLAS_WORKSPACE_CONFIG=:4096:8; export TRACEALLOC_BATCH=4; "
        cmd = (f"mkdir -p {REMOTE_QUEUE}/running; mv {REMOTE_QUEUE}/pending/{job} "
               f"{REMOTE_QUEUE}/running/{job} && cd {REMOTE_ROOT} && "
               f"{extra}export tracealloc_job={job} CUDA_VISIBLE_DEVICES={g} && "
               f"nohup bash {REMOTE_QUEUE}/running/{job} > {REMOTE_ROOT}/logs/{job}.log 2>&1 "
               f"< /dev/null & exit 0")
        try:
            ssh(cmd, timeout=30)
        except subprocess.TimeoutExpired:
            pass
        launched.append(f"{job}@gpu{g}")

    pulled = 0
    inv = ssh(f"ls {REMOTE_RESULTS} 2>/dev/null")
    names = [x for x in inv.stdout.split() if x.endswith(".json")]
    have = set(os.listdir(LOCAL_RESULTS))
    new = [n for n in names if n not in have]
    for chunk in range(0, len(new), 15):
        part = new[chunk:chunk + 15]
        subprocess.run(["scp", "-P", PORT, "-i", KEY, "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null"] +
                       [f"{HOST}:{REMOTE_RESULTS}/{n}" for n in part] + [LOCAL_RESULTS],
                       capture_output=True, timeout=120)
        pulled += len(part)

    died = []
    launched_names = {x.split('@')[0] for x in launched}
    for job in list(inrun):
        if job in launched_names:
            continue
        if job in set(section("PS", "Q")):
            continue
        log = ssh(f"tail -n 20 {REMOTE_ROOT}/logs/{job}.log 2>/dev/null")
        bad = any(k in log.stdout for k in ("Traceback", "CUDA error", "RuntimeError", "command not found"))
        mv = (f"mv {REMOTE_QUEUE}/running/{job} {REMOTE_QUEUE}/{'failed' if bad else 'done'}/{job}")
        ssh(mv, timeout=30)
        if bad:
            died.append(job)
            device = any(k in log.stdout for k in
                         ("CUBLAS_STATUS_NOT_SUPPORTED", "unspecified launch failure",
                          "CUDA error"))
            mk = f"{REMOTE_ROOT}/logs/.relaunch_{job}"
            has = ssh(f"test -f {mk} && echo yes", timeout=20).stdout.strip() == "yes"
            if device and not has:
                ssh(f"sed -i 's/--batch 8/--batch 4/' {REMOTE_QUEUE}/failed/{job} && "
                    f"mv {REMOTE_QUEUE}/failed/{job} {REMOTE_QUEUE}/pending/{job} && "
                    f"touch {mk}", timeout=30)

    if not active:
        status = "NO_JOBS"
    elif not pending and not inrun and not died and not launched:
        status = "ALL_DONE"
    else:
        status = "RUNNING"
    line = (f"{time.strftime('%m-%d_%H:%M')} {status} remote_json={n_remote} pulled={pulled} "
            f"running={inrun} launched={launched} failed={died} pending={len(pending)}")
    print(line)
    with open(os.path.join(LOCAL_RESULTS, "iterate.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return 0 if status == "ALL_DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
