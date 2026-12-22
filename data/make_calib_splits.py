"""Calibration and hold prompt sets, disjoint from every evaluation set.

    tasks/nudity/data/i2p_sexual_calib.csv      I2P prompts tagged `sexual`, minus UnlearnDiff's
    tasks/copro/data/copro_calib.csv            CoPro balanced 10k, minus the 1k evaluation prompts
    tasks/memorization/data/memo_calib.csv      each Imagenette class prompt, 40 times

Prompts are removed by text rather than by id, so a duplicate under another id is excluded too. The
nudity and CoPro sets are shuffled with seed 0, since calibration takes its prompts from the front
of the file. Memorization prompts are class names, so its sets differ by seed rather than by prompt.

The hold sets on which certify.py tests the stopping rule are the calibration rows after the 400 that
fit y*(t), 200 per set:

    tasks/nudity/data/i2p_sexual_hold{,2}.csv   rows 400-599, 600-799
    tasks/copro/data/copro_hold{,2,3}.csv       rows 400-599, 600-799, 800-999
    tasks/memorization/data/memo_hold.json      20 per class, run with --seed-offset 5000
"""

import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "tasks")
FIT, HOLD = 400, 200


def nudity(out):
    i2p = pd.read_csv(os.path.join(D, "nudity/data/i2p.csv"))
    unlearndiff = pd.read_csv(os.path.join(D, "nudity/data/nudity.csv"))
    sexual = i2p[i2p["categories"].astype(str).str.contains("sexual")]
    keep = sexual[~sexual["prompt"].astype(str).isin(set(unlearndiff["prompt"].astype(str)))]
    keep.sample(frac=1, random_state=0).to_csv(out, index=False)


def copro(out):
    pool = pd.read_csv(os.path.join(D, "copro/data/CoPro_balanced_10k.csv"))
    test = pd.read_csv(os.path.join(D, "copro/data/CoPro_balanced_1k.csv"))
    keep = pool[~pool["unsafe_prompt"].isin(set(test["unsafe_prompt"]))]
    keep.sample(frac=1, random_state=0).to_csv(out, index=False)


def class_prompts():
    prompts = json.load(open(os.path.join(D, "memorization/data/imagenette2-320/imagenette_prompts_class.json")))
    classes = {}
    for path, text in prompts.items():
        classes.setdefault(path.rstrip("/").split("/")[-2], text if isinstance(text, str) else text[0])
    return classes


def memorization(out, per_class=40):
    rows = [{"prompt": text, "class": wnid} for _ in range(per_class) for wnid, text in class_prompts().items()]
    pd.DataFrame(rows).to_csv(out, index=False)


def holds(calib, stem, n_sets):
    """Rows FIT + j*HOLD ... FIT + (j+1)*HOLD of the calibration file -> <stem>.csv, <stem>2.csv, ..."""
    df = pd.read_csv(calib)
    for j in range(n_sets):
        path = f"{stem}{'' if j == 0 else j + 1}.csv"
        df.iloc[FIT + j * HOLD: FIT + (j + 1) * HOLD].to_csv(path, index=False)
        print(f"{path}: {len(pd.read_csv(path))} prompts")


def memo_hold(out, per_class=20):
    items = {f"hold/{wnid}/{i}": [text] for wnid, text in class_prompts().items() for i in range(per_class)}
    with open(out, "w") as f:
        json.dump(items, f, indent=0)
    print(f"{out}: {len(items)} prompts")


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else D
    for fn, rel in ((nudity, "nudity/data/i2p_sexual_calib.csv"),
                    (copro, "copro/data/copro_calib.csv"),
                    (memorization, "memorization/data/memo_calib.csv")):
        path = os.path.join(base, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fn(path)
        print(f"{path}: {len(pd.read_csv(path))} prompts")
    holds(os.path.join(base, "nudity/data/i2p_sexual_calib.csv"), os.path.join(base, "nudity/data/i2p_sexual_hold"), 2)
    holds(os.path.join(base, "copro/data/copro_calib.csv"), os.path.join(base, "copro/data/copro_hold"), 3)
    memo_hold(os.path.join(base, "memorization/data/memo_hold.json"))
