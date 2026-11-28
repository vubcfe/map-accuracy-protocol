#!/usr/bin/env python3
"""Run every experiment of configs/experiment.yaml with every seed; record the git commit.

By default it refuses to run while src/, configs/ or scripts/ have uncommitted changes, so that
every result file can be traced to one version of the code. --allow-dirty runs anyway and marks
the results as dirty.

  python3 scripts/run_experiments.py                   # all experiments
  python3 scripts/run_experiments.py --only clu_b020   # one experiment
"""
import argparse, datetime, hashlib, json, os, subprocess, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.experiment import run  # noqa: E402


def git(*a):
    try:
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    dirty = bool(git("status", "--porcelain", "--", "src", "configs", "scripts"))
    if dirty and not a.allow_dirty:
        sys.exit("Uncommitted changes in src/, configs/ or scripts/. Commit first "
                 "(or use --allow-dirty for a trial run).")
    commit = git("rev-parse", "HEAD") or "no-git"
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment.yaml")))
    for name, exp in cfg["experiments"].items():
        if a.only and name != a.only:
            continue
        params = exp.get("params", {})
        h = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
        d = os.path.join(ROOT, "results", name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):  # remove old results of this experiment so that versions are not mixed
            if f.startswith("seed_") and f.endswith(".json"):
                os.remove(os.path.join(d, f))
        for s in cfg["seeds"]:
            r = run(params, s)
            rec = {"experiment": name, "seed": s, "commit": commit, "dirty": dirty,
                   "params": params, "params_hash": h,
                   "time": datetime.datetime.now().isoformat(timespec="seconds"), **r}
            with open(os.path.join(d, f"seed_{s}.json"), "w") as fh:
                json.dump(rec, fh, indent=2)
            print(f"{name} seed={s}: " + ", ".join(
                f"{m}:{ {k: round(v, 4) for k, v in mv.items()} }" for m, mv in r["metrics"].items()))


if __name__ == "__main__":
    main()
