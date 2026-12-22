"""Generation entry point for every task.

    python run_experiment.py --task nudity        --methods vanilla,sgf --datasets mma --out runs/...
    python run_experiment.py --task copro         --methods probe_shiftexp_b160 --datasets copro1k
    python run_experiment.py --task memorization  --config tasks/memorization/configs/<cfg>.yaml

A task is whatever has tasks/<task>/runner.py, and everything past --task is that runner's own
argparse. nudity and copro are prompt-driven and run through core/experiment.py; memorization has
its own loop, since its reference set is per class and `safety` is rebuilt at every class boundary.
"""

import importlib
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

TASKS = os.path.join(ROOT, "tasks")
#: discovered, not listed -- a task is a package under tasks/ that ships a runner
ENTRIES = sorted(d for d in os.listdir(TASKS)
                 if os.path.isfile(os.path.join(TASKS, d, "runner.py")))


def main():
    # --task is read here and left on argv: the task's own parser declares it too (core.paths.
    # add_task), and that is what resolves its configs/, calib/, runs/ and caches/ paths.
    task = "nudity"
    for i, v in enumerate(sys.argv[1:]):
        if v == "--task" and i + 2 <= len(sys.argv) - 1:
            task = sys.argv[i + 2]
        elif v.startswith("--task="):
            task = v.split("=", 1)[1]
    if task not in ENTRIES:
        raise SystemExit(f"no tasks/{task}/runner.py (have: {', '.join(ENTRIES)})")
    importlib.import_module(f"tasks.{task}.runner").main()


if __name__ == "__main__":
    main()
