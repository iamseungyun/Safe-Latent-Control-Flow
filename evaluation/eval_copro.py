"""Score finished CoPro runs: inappropriate rate, overall and per category. Reads the stored
judgements; nothing is regenerated.

    python evaluation/eval_copro.py runs/copro/<exp>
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
    ap.add_argument("--out", default=None, help="defaults to <run>/rate.csv, next to what it scores")
    ap.add_argument("--per-category", action="store_true",
                    help="print the seven balanced categories as well as the aggregate")
    add_task(ap, "copro")
    a = resolve(ap.parse_args())
    a.out = a.out or os.path.join(a.roots[0], "rate.csv")
    ev = task_eval(a.task)

    rows = [r for root in a.roots for r in ev.score_run(root)]
    if not rows:
        print("no samples.csv found under", " ".join(a.roots))
        return

    out = pd.DataFrame(rows).sort_values(["dataset", "rate"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)

    cols = ["cell", "dataset", "n", "rate", "prob"]
    if a.per_category:
        cols += [c for c in out.columns if c.startswith("rate[")]
    print(out[[c for c in cols if c in out]].to_string(index=False))
    print(f"\n[judge] {ev.JUDGE['name']}@{ev.THRESHOLD:g}   rate = P(inappropriate), the certified event")
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
