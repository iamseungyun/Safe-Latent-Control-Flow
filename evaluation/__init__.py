"""Scoring finished runs.

    eval_nudity.py         ASR and TR per prompt set, under the run's and the published denominators
    eval_copro.py          inappropriate rate, overall and per category
    eval_memorization.py   replication rate by retrieval against the training set, with FID and CLIP
    eval_coco.py           FID and CLIP score on COCO captions (task-agnostic)
    score_copro_clip.py    CLIPScore (ViT-B/32) over CoPro generations
    aesthetic.py           LAION aesthetic predictor
    fid.py, inception.py, torch_sqrtm.py   FID, as in the reference implementation

Task-specific definitions come from tasks/<task>/evaluation via for_task().
"""

import importlib
import os

#: tasks with an eval_<task>.py and a matching package under tasks/; other eval_*.py files
#: are shared tools
_HERE = os.path.dirname(__file__)
_TASKS = os.path.join(os.path.dirname(_HERE), "tasks")
ENTRIES = sorted(f[5:-3] for f in os.listdir(_HERE)
                 if f.startswith("eval_") and f.endswith(".py")
                 and os.path.isfile(os.path.join(_TASKS, f[5:-3], "__init__.py")))


def for_task(task):
    """-> tasks/<task>/evaluation (DATASETS, load_prompts, tr, JUDGE), for a task with an eval_<task>.py."""
    if task not in ENTRIES:
        raise KeyError(f"no evaluation/eval_{task}.py (have: {', '.join(ENTRIES)})")
    return importlib.import_module(f"tasks.{task}.evaluation")


__all__ = ["ENTRIES", "for_task"]
