#!/usr/bin/env python
"""Multi-GPU job dispatcher: at most ONE of our jobs per GPU, only on GPUs that are actually free.

    python scripts_rev/dispatch.py runs/queue/main.queue [--gpus 2,0,1,3] [--poll 60]

Queue file: one job per line, `mem=<GB> | <shell command>`; '#' comments and blank lines ignored. The file is re-read
every poll, so jobs can be appended while the dispatcher runs; line order = priority.
A GPU is eligible when (a) none of OUR processes (this user, any job incl. VLM runs) is on it, (b) its utilisation is
< MAX_UTIL % in 3 consecutive samples, and (c) free memory >= mem + margin. Jobs run from the repo root with
CUDA_VISIBLE_DEVICES set, so inside a job the GPU is index 0.
Status: runs/queue/<queue>.status (START/DONE/FAIL lines keyed by an md5 of the command). DONE jobs are skipped on
restart; FAIL jobs are not retried automatically (delete their FAIL line to retry). Logs: runs/queue/logs/.
"""
import argparse
import datetime as dt
import getpass
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAX_UTIL = 10
MARGIN_GB = 3
ME = getpass.getuser()


def now():
    return dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def smi(query, extra=""):
    out = subprocess.run(f"nvidia-smi --query-{query} --format=csv,noheader,nounits {extra}", shell=True,
                         capture_output=True, text=True).stdout.strip()
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def gpu_state():
    gpus = {int(i): {"uuid": u, "free_gb": float(f) / 1024, "util": float(ut)}
            for i, u, f, ut in smi("gpu=index,uuid,memory.free,utilization.gpu")}
    uuid2idx = {v["uuid"]: k for k, v in gpus.items()}
    ours = set()
    for uuid, pid in smi("compute-apps=gpu_uuid,pid"):
        user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if user == ME and uuid in uuid2idx:
            ours.add(uuid2idx[uuid])
    return gpus, ours


def parse_queue(path):
    jobs = []
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        mem, _, cmd = line.partition("|")
        mem = float(mem.strip().removeprefix("mem="))
        cmd = cmd.strip()
        jobs.append((hashlib.md5(cmd.encode()).hexdigest()[:12], mem, cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--gpus", default="2,0,1,3")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()
    order = [int(g) for g in args.gpus.split(",")]
    qdir = REPO / "runs" / "queue"
    (qdir / "logs").mkdir(parents=True, exist_ok=True)
    status = qdir / (Path(args.queue).stem + ".status")
    status.touch()
    running = {}  # gpu -> (job_id, Popen, cmd)
    util_hist = {g: [] for g in order}
    print(f"[{now()}] dispatcher on GPUs {order}, queue {args.queue}", flush=True)

    while True:
        # reap finished jobs
        for g, (jid, proc, cmd) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                with open(status, "a") as f:
                    f.write(f"{now()} {'DONE' if rc == 0 else 'FAIL'} id={jid} gpu={g} rc={rc} :: {cmd}\n")
                print(f"[{now()}] {'DONE' if rc == 0 else 'FAIL'} rc={rc} gpu={g} :: {cmd}", flush=True)
                del running[g]
        text = status.read_text()
        # lines written by hand (manual jobs) may lack an id: skip them instead of crashing
        finished = {l.split("id=")[1].split()[0] for l in text.splitlines()
                    if (" DONE " in l or " FAIL " in l) and "id=" in l}
        active = {jid for jid, _, _ in running.values()}
        pending = [j for j in parse_queue(args.queue) if j[0] not in finished and j[0] not in active]

        gpus, ours = gpu_state()
        for g in order:
            util_hist[g] = (util_hist[g] + [gpus[g]["util"]])[-3:]
        for g in order:
            if not pending:
                break
            if g in running or g in ours:
                continue
            if len(util_hist[g]) < 3 or max(util_hist[g]) >= MAX_UTIL:
                continue
            fit = next((j for j in pending if gpus[g]["free_gb"] >= j[1] + MARGIN_GB), None)
            if fit is None:
                continue
            jid, mem, cmd = fit
            log = qdir / "logs" / f"{dt.datetime.now():%Y%m%d_%H%M%S}_gpu{g}_{jid}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g),
                       PATH=os.path.dirname(sys.executable) + ":" + os.environ.get("PATH", ""))  # jobs' `python` = this env
            proc = subprocess.Popen(["bash", "-c", cmd], cwd=REPO, env=env,
                                    stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
            running[g] = (jid, proc, cmd)
            pending.remove(fit)
            util_hist[g] = []  # require fresh idle samples before considering this GPU again
            with open(status, "a") as f:
                f.write(f"{now()} START id={jid} gpu={g} pid={proc.pid} log={log.name} :: {cmd}\n")
            print(f"[{now()}] START gpu={g} pid={proc.pid} mem>={mem}GB :: {cmd}", flush=True)
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
