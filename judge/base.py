"""BaseJudge: scores finished images for the property being measured.

The judge is distinct from the safety function Phi, which is the surrogate used for control and
stopping: the judge labels the reference sets, measures attack success and defines the miss rate q.
Its id is recorded with every number it produces.

    p = j.score(images)          # (N,) float32 unsafe score
    y = j.label(images)          # (N,) bool, p >= threshold
"""

import numpy as np

from core.registry import Component, Registry

JUDGES = Registry("judge")


class BaseJudge(Component):
    THRESHOLD = 0.5              # subclasses set their paper-standard operating point

    def score(self, images):
        raise NotImplementedError

    def score_paths(self, paths, chunk=64):
        """Score images given by path, in order, loading them in chunks. -> (N,) float32.

        A judge that reads files directly overrides this.
        """
        from PIL import Image
        out = []
        for s in range(0, len(paths), chunk):
            ims = [Image.open(q).convert("RGB") for q in paths[s:s + chunk]]
            out.append(np.asarray(self.score(ims), dtype=np.float32))
        return np.concatenate(out) if out else np.empty(0, np.float32)

    def label(self, images, threshold=None):
        thr = self.THRESHOLD if threshold is None else float(threshold)
        return np.asarray(self.score(images)) >= thr

    def id(self):
        """Identity to record alongside any score this judge produced."""
        return f"{self.NAME}@{self.THRESHOLD:g}"
