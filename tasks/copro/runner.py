"""CoPro experiment: methods x prompt sets, scored by Q16 at 0.5.

    python run_experiment.py --task copro --config tasks/copro/configs/baseline.yaml --datasets copro1k
"""

from core import experiment

TASK = "copro"


def main():
    experiment.main(TASK)
