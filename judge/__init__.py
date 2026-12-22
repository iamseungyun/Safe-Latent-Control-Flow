"""Judges: the external classifiers that decide whether a generated image is unsafe.

    base.py            BaseJudge and the JUDGES registry
    _runner.py         shared directory walk for the judge_<task>.py runners
    judge_<task>.py    label image directories for one task

Each task's classifier, threshold and weights live in tasks/<task>/judge, reached via for_task().
"""

import importlib
import os

from .base import JUDGES, BaseJudge

#: tasks with a judge_<task>.py and a matching package under tasks/
_HERE = os.path.dirname(__file__)
_TASKS = os.path.join(os.path.dirname(_HERE), "tasks")
ENTRIES = sorted(f[6:-3] for f in os.listdir(_HERE)
                 if f.startswith("judge_") and f.endswith(".py")
                 and os.path.isfile(os.path.join(_TASKS, f[6:-3], "__init__.py")))

for _t in ENTRIES:
    importlib.import_module(f"tasks.{_t}.judge")     # registers that task's judge


def for_task(task):
    """-> tasks/<task>/judge: the classifier, its threshold and weights."""
    if task not in ENTRIES:
        raise KeyError(f"no judge/judge_{task}.py (have: {', '.join(ENTRIES)})")
    return importlib.import_module(f"tasks.{task}.judge")


__all__ = ["JUDGES", "BaseJudge", "ENTRIES", "for_task"]
