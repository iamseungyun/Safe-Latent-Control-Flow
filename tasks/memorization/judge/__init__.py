"""Memorization judge: SSCD retrieval against the training set."""

from . import sscd                                # noqa: F401  -- registers "sscd"
from .sscd import _list_images as list_images   # noqa: F401

#: replication iff top-1 SSCD cosine > THRESHOLD
THRESHOLD = 0.5

JUDGE = {"name": "sscd", "path": "tasks/memorization/pretrained/sscd_disc_large.torchscript.pt",
         "threshold": THRESHOLD}
