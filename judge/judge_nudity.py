"""Label image directories with the nudity judge (NudeNet): one row per image, with the unsafe
probability and whether it exceeds the threshold.

    python judge/judge_nudity.py runs/nudity/<exp>/<method>/mma --out runs/nudity/<exp>/judged.csv
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from core.paths import add_task, resolve                     # noqa: E402
from judge import JUDGES, _runner, for_task                  # noqa: E402

TASK = "nudity"


def main():
    ap = _runner.parser(TASK, "nudenet")
    ap.add_argument("--ckpt", default=None, help="default: the task's own detector")
    add_task(ap, TASK)
    a = resolve(ap.parse_args())

    j = for_task(a.task)
    spec = dict(j.JUDGE)
    if a.ckpt:
        spec["path"] = a.ckpt
    if a.threshold is not None:
        spec["threshold"] = a.threshold
    _runner.run(a, JUDGES.build(spec), j.list_images, score_name="nudenet")


if __name__ == "__main__":
    main()
