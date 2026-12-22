"""Memorization task: SSCD retrieval against the training set, on SD v2.1 fine-tuned on Imagenette.

    runner.py      run_experiment.py entry (per-class references)
    cells.py       calibration sample for make_cells.py
    phi_npz.py     Phi values and SSCD labels on the vanilla generations
    class_refs.py  per-class D- (train) / D+ (val) embeddings
    refs.py        build_refs.py entry
    evaluation/    retrieval rate and quality metrics
    judge/         SSCD
    train/         fine-tuning script for the memorized checkpoint
"""
