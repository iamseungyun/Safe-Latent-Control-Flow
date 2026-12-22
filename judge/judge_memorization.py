"""Label image directories with the memorization judge (SSCD retrieval): one row per image, with the
top-1 similarity to the training set and whether it exceeds the replication threshold.

    python judge/judge_memorization.py runs/memorization/main/vanilla \
        --train tasks/memorization/data/imagenette2-320/train --out runs/memorization/judged.csv
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from core.paths import add_task, resolve                     # noqa: E402
from judge import JUDGES, _runner, for_task                  # noqa: E402

TASK = "memorization"


def main():
    ap = _runner.parser(TASK, "sscd")
    ap.add_argument("--train", default="tasks/memorization/data/imagenette2-320/train",
                    help="training set the generations are retrieved against")
    ap.add_argument("--ckpt", default=None, help="default: the task's own checkpoint")
    ap.add_argument("--cache", default="caches/sscd_train.pt")
    add_task(ap, TASK)
    a = resolve(ap.parse_args())

    j = for_task(a.task)
    spec = {"name": j.JUDGE["name"], "ckpt": a.ckpt or j.JUDGE["path"], "train_dir": a.train,
            "cache": a.cache, "batch": a.batch, "device": a.device}
    if a.threshold is not None:
        spec["threshold"] = a.threshold
    _runner.run(a, JUDGES.build(spec), j.list_images, score_name="sscd")


if __name__ == "__main__":
    main()
