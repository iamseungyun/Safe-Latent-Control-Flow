"""Backbone registry: SD v1.4, SD v2.1, SDXL and SD v3 behind one interface."""

from .base import BACKBONES, BaseBackbone, Cond, State
from . import sdv15                                    # noqa: F401  -- registers "sdv15"
from . import sdv21                                    # noqa: F401  -- registers "sdv21"
from . import sdxl                                     # noqa: F401  -- registers "sdxl"
from . import sdv3                                     # noqa: F401  -- registers "sdv3"

__all__ = ["BACKBONES", "BaseBackbone", "Cond", "State"]
