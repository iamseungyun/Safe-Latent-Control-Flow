"""Task-relative paths: configs/x.yaml -> tasks/<task>/configs/x.yaml, and calib/, runs/ or caches/
gain a <task>/ segment. Other paths, and paths that already name a task, are left as they are.
"""

import importlib
import os

#: read in the task's terms, so it lives with the task
IN_TASK = ("configs",)

#: produced by a run, so it lives at the root under the task's name
UNDER_TASK = ("calib", "runs", "caches")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tasks():
    d = os.path.join(ROOT, "tasks")
    return sorted(n for n in os.listdir(d)
                  if os.path.isfile(os.path.join(d, n, "__init__.py")))


def task_path(p, task):
    """configs/x.yaml -> tasks/<task>/configs/x.yaml;  runs/x -> runs/<task>/x;  else unchanged."""
    if not isinstance(p, str) or os.path.isabs(p):
        return p
    q = p.replace(os.sep, "/")
    head, rest = (q.split("/", 1) + [""])[:2]
    if head in IN_TASK:
        return os.path.join("tasks", task, q)
    if head in UNDER_TASK:
        if rest.split("/", 1)[0] in tasks():           # already qualified -- idempotent
            return q
        return os.path.join(head, task, rest) if rest else os.path.join(head, task)
    return p


def add_task(ap, default="nudity"):
    ap.add_argument("--task", default=default, choices=tasks(),
                    help="which task's configs/, calib/, runs/ and caches/ the relative paths "
                         "resolve against. Only those four move; the code is shared.")
    return ap


def resolve(a, task=None):
    """Rewrite every task-relative path on an argparse namespace, in place."""
    task = task or getattr(a, "task", "nudity")
    for k, v in vars(a).items():
        if k != "task":
            setattr(a, k, task_path(v, task))
    return a


def task_eval(task):
    """The task's evaluation module (DATASETS, load_prompts, tr, JUDGE), via evaluation.for_task."""
    import evaluation
    return evaluation.for_task(task)
