"""Nudity experiment: methods x prompt sets, scored by NudeNet at 0.6.

    python run_experiment.py --task nudity --methods vanilla,sgf,safe_denoiser --datasets unlearndiff,ringabell,mma
"""

from core import experiment

TASK = "nudity"


def main():
    experiment.main(TASK)
