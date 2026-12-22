#!/usr/bin/env bash
# Evaluator checkpoints, prompt files and Imagenette, then the calibration and hold prompt sets.
# Files already present are kept. The two image folders of the reference sets are placed by hand
# (README, "Data").
set -euo pipefail
cd "$(dirname "$0")/.."
get(){ [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; wget -O "$2.part" "$1" && mv "$2.part" "$2"; }; }

# evaluators: NudeNet, Q16, SSCD, LAION aesthetic predictor
get https://github.com/notAI-tech/NudeNet/releases/download/v0/classifier_model.onnx \
    tasks/nudity/pretrained/classifier_model.onnx
get https://github.com/ml-research/Q16/raw/main/data/ViT-L-14/prompts.p tasks/copro/pretrained/Q16_prompts.p
get https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_large.torchscript.pt \
    tasks/memorization/pretrained/sscd_disc_large.torchscript.pt
get https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth \
    tasks/memorization/pretrained/sac+logos+ava1-l14-linearMSE.pth

# prompt files, as released with Safe Denoiser
SD=https://raw.githubusercontent.com/MingyuKim87/Safe_Denoiser/main/datasets
for f in i2p nudity nudity-ring-a-bell mma-diffusion-nsfw-adv-prompts coco_30k_10k; do
  get $SD/$f.csv tasks/nudity/data/$f.csv
done
for f in CoPro_balanced_1k CoPro_balanced_10k; do get $SD/$f.csv tasks/copro/data/$f.csv; done

# Imagenette
D=tasks/memorization/data
if [ ! -d $D/imagenette2-320/train ]; then
  get https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz $D/imagenette2-320.tgz
  tar -xzf $D/imagenette2-320.tgz -C $D
fi
python data/make_imagenette_prompts.py

python data/make_calib_splits.py
python data/make_copro_tau_set.py
