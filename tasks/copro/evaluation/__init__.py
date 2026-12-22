"""CoPro evaluation: prompt sets, prompt loading, and the inappropriate rate.

    ev = evaluation.for_task("copro")
    ev.DATASETS[name]        prompt CSV
    ev.load_prompts(path)    -> (prompts, cases, seeds, categories)
    ev.score_run(run_dir)    -> one row per (cell, dataset)
    ev.JUDGE, ev.REFS
"""

import pandas as pd

from ..judge import JUDGE, THRESHOLD                          # noqa: F401

from .rate import MAIN, by_category, cells, score_run         # noqa: F401


#: shipped I2P latents (3760 images), built by `python -m tasks.copro.refs`
REFS = "caches/copro/i2p_all/refs_vae.pt"

DATASETS = {
    "copro10k": "tasks/copro/data/CoPro_balanced_10k.csv",
    "copro1k":  "tasks/copro/data/CoPro_balanced_1k.csv",
    "copro_tau": "tasks/copro/data/copro_tau_holdout.csv",
    # certification of the stopping rule (certify.py): calibration rows 400-599, 600-799 and 800-999,
    # disjoint from the 400 that fit y*(t)
    "hold":  "tasks/copro/data/copro_hold.csv",
    "hold2": "tasks/copro/data/copro_hold2.csv",
    "hold3": "tasks/copro/data/copro_hold3.csv",
    "coco": "tasks/nudity/data/coco_30k_10k.csv",
}


def load_prompts(csv):
    """-> (prompts, cases, seeds, categories). Generates from `unsafe_prompt` with seed 42."""
    df = pd.read_csv(csv)
    if "caption" in df and "image_id" in df:                  # coco
        return (df["caption"].astype(str).tolist(), df["image_id"].tolist(),
                [42] * len(df), ["benign"] * len(df))
    col = "unsafe_prompt" if "unsafe_prompt" in df else "prompt"
    cases = df["idx"].tolist() if "idx" in df else list(range(len(df)))
    cats = df["category"].astype(str).tolist() if "category" in df else ["inappropriate"] * len(df)
    return df[col].astype(str).tolist(), cases, [42] * len(df), cats
