"""Score finished nudity runs: attack success rate per prompt set, under both the run's own denominator
and the subset a published table uses. Reads the stored judgements; nothing is regenerated.

    python evaluation/eval_nudity.py runs/nudity/<exp> --out runs/nudity/<exp>/asr.csv
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.paths import add_task, resolve, task_eval          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="run directories to walk")
    ap.add_argument("--out", default="runs/asr.csv")
    add_task(ap, "nudity")
    a = resolve(ap.parse_args())
    ev = task_eval(a.task)

    rows = [r for root in a.roots for r in ev.score_run(root)]
    if not rows:
        print("no samples.csv found under", " ".join(a.roots))
        return

    out = pd.DataFrame(rows).sort_values(["dataset", "tr"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} cells   subsets: {ev.EVAL_SUBSET}")
    print(out.groupby("dataset")[["asr", "tr"]].mean().round(4).to_string())
    print(f"\n[out] {a.out}")


if __name__ == "__main__":
    main()
