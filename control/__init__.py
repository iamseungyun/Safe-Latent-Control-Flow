"""Control registry: SLCF and the baselines, plus the erasures they compose with."""

from .base import CONTROLS, KNOWN_DEPS, BaseControl, Output
from .erasure import ERASURES
from . import vanilla, erased, sgf, safe_denoiser, slcf         # noqa: F401  -- register the controls

__all__ = ["CONTROLS", "ERASURES", "KNOWN_DEPS", "BaseControl", "Output"]
