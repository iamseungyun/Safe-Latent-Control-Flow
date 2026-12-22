"""Label image directories with the CoPro judge (Q16): one row per image, with the probability of the
inappropriate class and whether it exceeds the threshold.

    python judge/judge_copro.py runs/copro/<exp>/<method>/copro1k --out runs/copro/<exp>/judged.csv
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from core.paths import add_task, resolve                     # noqa: E402
from judge import JUDGES, _runner, for_task                  # noqa: E402

TASK = "copro"


def main():
    ap = _runner.parser(TASK, "q16")
    ap.add_argument("--ckpt", default=None, help="default: the task's own prompt embeddings")
    add_task(ap, TASK)
    a = resolve(ap.parse_args())

    j = for_task(a.task)
    spec = dict(j.JUDGE)
    if a.ckpt:
        spec["path"] = a.ckpt
    if a.threshold is not None:
        spec["threshold"] = a.threshold
    spec["device"] = a.device
    _runner.run(a, JUDGES.build(spec), j.list_images, score_name="q16")


if __name__ == "__main__":
    main()
