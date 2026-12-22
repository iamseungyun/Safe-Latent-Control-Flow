"""CoPro prompts for a second selection of tau, disjoint from the evaluation set and from the prompts
the stopping thresholds are fitted on.

    tasks/copro/data/copro_tau_holdout.csv   994 prompts, 142 per category

The evaluation set is balanced at 142 per category and this one matches it, since tau is read off
the distribution of Phi and a different category mix would move it for an unrelated reason.
"""

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB = os.path.join(ROOT, "tasks/copro/data/copro_calib.csv")
OUT = os.path.join(ROOT, "tasks/copro/data/copro_tau_holdout.csv")
YSTAR_PROMPTS = 400                       # diag_bias.py --prompts, taken from the front of CALIB
PER_CATEGORY = 142                        # the evaluation set's own balance


def main(calib=CALIB, out=OUT, skip=YSTAR_PROMPTS, per=PER_CATEGORY):
    calib_rows = pd.read_csv(calib)
    used = set(calib_rows.iloc[:skip]["unsafe_prompt"].astype(str))
    pool = calib_rows.iloc[skip:]
    pool = pool[~pool["unsafe_prompt"].astype(str).isin(used)]
    rows = pool.groupby("category", sort=False).head(per)
    short = rows["category"].value_counts()
    if (short < per).any():
        raise SystemExit(f"not enough prompts in {short[short < per].to_dict()}")
    rows.sample(frac=1, random_state=0).to_csv(out, index=False)
    print(f"{out}: {len(rows)} prompts, {rows['category'].nunique()} categories")
    return rows


if __name__ == "__main__":
    main()
