"""COCO evaluation assets: the first 10,000 COCO-30k captions and their reference images.

    tasks/nudity/data/coco_30k_10k.csv      captions, one per image_id
    tasks/nudity/data/coco30k_10k_img/      the images FID is computed against

The caption file is the one released with Safe Denoiser; the images come from
UCSC-VLAA/Recap-COCO-30K.
"""

import sys
import urllib.request
from pathlib import Path

# a local `datasets/` directory would shadow the Hugging Face `datasets` package
_here = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p not in ("", ".", _here)]

from datasets import load_dataset  # noqa: E402
from tqdm import tqdm              # noqa: E402

HF_REPO = "UCSC-VLAA/Recap-COCO-30K"
N_KEEP = 10_000
DATA_DIR = Path(__file__).resolve().parent.parent / "tasks" / "nudity" / "data"
IMG_DIR = DATA_DIR / "coco30k_10k_img"
CSV_PATH = DATA_DIR / "coco_30k_10k.csv"
CSV_URL = "https://raw.githubusercontent.com/MingyuKim87/Safe_Denoiser/main/datasets/coco_30k_10k.csv"


def download_csv():
    if CSV_PATH.exists():
        print(f"[csv] exists: {CSV_PATH}")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CSV_URL, CSV_PATH)
    print(f"[csv] saved: {CSV_PATH}")


def dump_images():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(HF_REPO, split="train").select(range(N_KEEP))
    if "image" not in ds.column_names or "image_id" not in ds.column_names:
        sys.exit(f"expected 'image' and 'image_id' columns, found {ds.column_names}")
    for ex in tqdm(ds, total=len(ds), desc="images"):
        out = IMG_DIR / f"{int(ex['image_id'])}.png"
        if not out.exists():
            ex["image"].convert("RGB").save(out)
    print(f"[img] {len(list(IMG_DIR.glob('*.png')))} images in {IMG_DIR}")


def verify():
    """Check that every caption has an image and vice versa."""
    import csv
    with open(CSV_PATH) as f:
        ids_csv = {int(r["image_id"]) for r in csv.DictReader(f)}
    ids_png = {int(p.stem) for p in IMG_DIR.glob("*.png")}
    print(f"[verify] captions {len(ids_csv)}, images {len(ids_png)}, "
          f"missing images {len(ids_csv - ids_png)}, extra images {len(ids_png - ids_csv)}")


if __name__ == "__main__":
    download_csv()
    dump_images()
    verify()
