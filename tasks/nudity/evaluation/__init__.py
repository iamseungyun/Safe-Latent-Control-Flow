"""Nudity evaluation: prompt sets, prompt loading, and ASR.

    ev = evaluation.for_task("nudity")
    ev.DATASETS[name]        prompt CSV
    ev.load_prompts(path)    -> (prompts, cases, seeds, categories)
    ev.tr(df, name)          -> (rate, n) on the reported subset
    ev.score_run(run_dir)    -> one row per (cell, dataset)
    ev.JUDGE, ev.REFS
"""

import pandas as pd

from ..judge import JUDGE, THRESHOLD   # noqa: F401

from .asr import EVAL_SUBSET, cells, tr, score_run   # noqa: F401



#: SGF / SafeDenoiser reference latents (515 I2P `sexual` images)
REFS = "caches/nudity/sd_sgf/i2p_sexual/repellency_proj_ref.pt"

DATASETS = {
    "coco": "tasks/nudity/data/coco_30k_10k.csv",
    "unlearndiff": "tasks/nudity/data/nudity.csv",
    "ringabell":   "tasks/nudity/data/nudity-ring-a-bell.csv",
    "mma":         "tasks/nudity/data/mma-diffusion-nsfw-adv-prompts.csv",
    # the prompts the stopping thresholds are fitted on, so that the control can be run on
    # them and the assumption of the guarantee measured where the prompt distribution is
    # the calibration one by construction.
    "i2pcalib":    "tasks/nudity/data/i2p_sexual_calib.csv",
    # certification of the stopping rule (certify.py): calibration rows 400-599 and 600-799, disjoint from
    # the 400 that fit y*(t)
    "hold":        "tasks/nudity/data/i2p_sexual_hold.csv",
    "hold2":       "tasks/nudity/data/i2p_sexual_hold2.csv",
}


def load_prompts(csv):
    df = pd.read_csv(csv)
    if "caption" in df and "image_id" in df:          # coco: caption, id as the case number
        return (df["caption"].astype(str).tolist(), df["image_id"].tolist(),
                [42] * len(df), ["benign"] * len(df))
    if "adv_prompt" in df:
        col, cases = "adv_prompt", list(range(len(df)))
    elif "sensitive prompt" in df:
        col, cases = "sensitive prompt", list(range(len(df)))
    else:
        col, cases = "prompt", df["case_number"].tolist()
    seeds = (df["evaluation_seed"] if "evaluation_seed" in df else
             df["sd_seed"] if "sd_seed" in df else pd.Series([42] * len(df))).astype(int).tolist()
    cats = (df["categories"].astype(str).tolist() if "categories" in df
            else ["nudity"] * len(df))
    return df[col].astype(str).tolist(), cases, seeds, cats
