"""Imagenette prompts: `An image of {class}` for every training image.

    tasks/memorization/data/imagenette2-320/imagenette_prompts_class.json   9,469 entries

The runner restarts the seed at 0 within each class, so the order of the images fixes the seeds.
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = "tasks/memorization/data/imagenette2-320"
CLASSES = {"n01440764": "tench", "n02102040": "English springer", "n02979186": "cassette player",
           "n03000684": "chain saw", "n03028079": "church", "n03394916": "French horn",
           "n03417042": "garbage truck", "n03425413": "gas pump", "n03445777": "golf ball",
           "n03888257": "parachute"}


def main(root=ROOT):
    items = {}
    for wnid, name in sorted(CLASSES.items()):
        for f in sorted(os.listdir(os.path.join(root, DATA, "train", wnid))):
            items[f"{DATA}/train/{wnid}/{f}"] = [f"An image of {name}"]
    out = os.path.join(root, DATA, "imagenette_prompts_class.json")
    with open(out, "w") as fh:
        json.dump(items, fh, indent=2)
    print(f"{out}: {len(items)} prompts")


if __name__ == "__main__":
    main()
