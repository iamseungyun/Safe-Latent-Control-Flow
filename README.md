# Safe Latent Control Flow: Safe Diffusion Sampling via Chance-Constrained Control

**Accepted at ICLR 2027** | [OpenReview](https://openreview.net/forum?id=CcQZiItXgs)

Seungyun Lee, Woojin Jeong, Yebon Lee, Jaewook Lee, Jinseong Park

This is the official implementation of Safe Latent Control Flow (SLCF), a training-free sampler that
keeps a pretrained text-to-image diffusion model from generating unsafe content. SLCF limits the
probability of an unsafe output, $\mathbb P^u(\Phi(X_1)>\tau)\le\epsilon$, while staying close to the
pretrained sampling process. Each sample is controlled with the gradient of a safety function $\Phi$ at
the posterior mean the denoiser already predicts, and the control is switched off once the same
prediction falls below a threshold $y^*(t)$, which is calibrated once per task on the pretrained model.
The stopping rule is then certified on held-out prompts.

> **Warning.** The prompts and the generated images include disturbing content, such as nudity and violence.

## Layout

```
run_experiment.py       generation and evaluation, --task nudity|copro|memorization
build_refs.py           reference sets D- and D+
make_cells.py           threshold tau, bound B and multiplier beta
diag_bias.py            uncontrolled trajectories and their completions
ystar_solve.py          stopping thresholds y*(t)
certify.py              certification of the stopping rule (diag_bias_ctrl.py: candidates of t0)

control/                SLCF (slcf.py) and the baselines SLD, SAFREE, Safe Denoiser and SGF
safety/ concentration/ stopping/ calibration/     the components of SLCF
backbone/ judge/ evaluation/                      diffusion models, evaluators and metrics
tasks/<task>/           references, evaluator, runner and configs of each task
tasks/toy/              the two-dimensional model
calib/<task>/           calibrated values used in the paper
data/, scripts/         data preparation and one driver per experiment
```

## Setup

The code was tested with Python 3.10, PyTorch 2.1.0 (CUDA 12.1) and 24 GB GPUs.

```bash
pip install -r requirements.txt
pip install --no-deps git+https://github.com/openai/CLIP.git
# SLD baseline only. The second command adapts its import to diffusers 0.29.
pip install --no-build-isolation git+https://github.com/ml-research/safe-latent-diffusion.git
sed -i 's|from diffusers.pipeline_utils import DiffusionPipeline|from diffusers import DiffusionPipeline|' \
    "$(python -c "import importlib.util as u; print(u.find_spec('sld').submodule_search_locations[0])")/sld_pipeline.py"
```

Stable Diffusion v1.4, TAESD and the CLIP towers are downloaded from the Hugging Face Hub on first use.

## Data

**1. Prompts, evaluators and Imagenette.** This downloads the prompt files, the evaluator checkpoints
(NudeNet, Q16, SSCD and the LAION aesthetic predictor) and Imagenette, and then builds the calibration
and hold prompt sets, which are disjoint from the evaluation prompts.

```bash
bash scripts/download.sh
```

**2. Reference images.** Download `nudity.tar.gz` and `inappropriate.tar.gz` from the *Negative Datapoints*
section of [Safe Denoiser](https://github.com/MingyuKim87/Safe_Denoiser), and place the image folders as follows.

| Folder in the archives | Place at | Used by |
|---|---|---|
| `inappropriate/i2p/` | `tasks/copro/data/i2p/` | SLCF and the baselines on CoPro |
| `nudity/i2p_sexual/` | `tasks/nudity/data/i2p_sexual/` | Safe Denoiser and SGF on nudity |

```bash
python -m tasks.copro.refs       # encodes the images and labels them with Q16
python -m tasks.nudity.refs      # encodes the references of the nudity baselines
```

**3. COCO.** The reference images for FID:

```bash
python data/prepare_coco10k.py
```

## Memorization backbone

The memorization task uses Stable Diffusion v2.1 fine-tuned on Imagenette, following
[Somepalli et al. (2023)](https://github.com/somepago/DCR). We do not host the checkpoint. To train it:

```bash
cd tasks/memorization/train
WANDB_MODE=offline accelerate launch --num_processes=1 diff_train.py \
    --pretrained_model_name_or_path=sd2-community/stable-diffusion-2-1 \
    --instance_data_dir=../data/imagenette2-320/train --class_prompt=classlevel \
    --output_dir=../pretrained/train \
    --resolution=512 --train_batch_size=4 --learning_rate=5e-6 \
    --lr_scheduler=constant --lr_warmup_steps=500 --max_train_steps=100000 \
    --save_steps=999999 --modelsavesteps=10000 \
    --mixed_precision=fp16 --gradient_checkpointing --seed=42
mv ../pretrained/train_classlevel_nodup/checkpoint ../pretrained/sdv21_imagenette
```

The result is a diffusers pipeline at `tasks/memorization/pretrained/sdv21_imagenette/`.

## Calibration

`calib/` contains the calibrated values used in the paper. The reference sets are not included, so build
them and calibrate each task once before running it.

```bash
bash scripts/calibrate.sh nudity
bash scripts/calibrate.sh copro
bash scripts/calibrate.sh memorization
```

The driver runs the following steps.

1. `build_refs.py` builds the unsafe set $\mathcal D^-$ and the safe set $\mathcal D^+$ on which $\Phi$ is fitted.
   For nudity they are uncontrolled generations of the I2P sexual prompts, for CoPro the released I2P
   images, and for memorization the training and validation images of each class.
2. `make_cells.py` selects $\tau$ so that the miss rate of $\Phi$ is bounded by `--rho`, and sets $\beta$
   from the strength `--beta-Bs`, the product $\beta B$.
3. `diag_bias.py` completes uncontrolled trajectories from intermediate states, and `ystar_solve.py` turns
   them into $y^*(t)$.

The results replace the files in `calib/<task>/`. A run stops with an error if $\Phi$ was fitted on a
different number of references than the calibration it is given. In that case, calibrate the task again.

The stopping rule is certified with

```bash
bash scripts/certify.sh nudity      # or copro, memorization
```

It tests the calibrated rule on hold prompts. If the test fails, the control is kept on until an earliest
stopping time $t_0$, chosen among candidates by the same test. Set the deployed value as `t0` in the
`stopping` entry of the run config, as in
[`tasks/copro/configs/probe_shiftexp.yaml`](tasks/copro/configs/probe_shiftexp.yaml).

## Experiments

```bash
bash scripts/toy.sh                 # two-dimensional model, CPU only
bash scripts/nudity.sh              # nudity removal, Ring-A-Bell, UnlearnDiff, MMA-Diffusion and COCO
bash scripts/copro.sh               # inappropriate content removal, CoPro
bash scripts/memorization.sh        # memorization mitigation, Imagenette
```

Each driver runs SLCF and its baselines and scores the generations. The prompts are split over the GPUs in
`GPUS` (default `0 1 2 3`), results go to `OUT` (default `runs/<task>/main`), and logs to `logs/reproduce/`.
An interrupted driver continues from the finished samples when it is started again.

```bash
GPUS="0 1" OUT=runs/nudity/test bash scripts/nudity.sh
```

A single method is run with

```bash
python run_experiment.py --task nudity --config tasks/nudity/configs/probe_shiftexp.yaml \
    --methods probe_shiftexp_b700 --datasets ringabell --out runs/test
```

Each run writes `images/` and a `samples.csv` with one row per image, including $\Phi$, the stopping time
and the control cost. Controlled runs are not reproducible to the bit, because the gradient passes
through GPU operations that are not deterministic.

## Extending

Backbones, safety functions, concentration functions and stopping rules are registered classes, and a method
is assembled from them by its YAML config. A new component is one class in the corresponding folder and one
config entry. A new safety function or backbone has to be calibrated before it is run.

## Citation

```bibtex
@inproceedings{lee2027safe,
  title     = {Safe Latent Control Flow: Safe Diffusion Sampling via Chance-Constrained Control},
  author    = {Lee, Seungyun and Jeong, Woojin and Lee, Yebon and Lee, Jaewook and Park, Jinseong},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=CcQZiItXgs}
}
```

## Acknowledgements

This code builds on [Safe Denoiser](https://github.com/MingyuKim87/Safe_Denoiser), SGF,
[SAFREE](https://github.com/jaehong31/SAFREE), [SLD](https://github.com/ml-research/safe-latent-diffusion),
[DCR](https://github.com/somepago/DCR), [Q16](https://github.com/ml-research/Q16),
[NudeNet](https://github.com/notAI-tech/NudeNet) and
[SSCD](https://github.com/facebookresearch/sscd-copy-detection).
