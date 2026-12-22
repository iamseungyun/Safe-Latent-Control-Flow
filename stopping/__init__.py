"""Stopping-rule registry."""

from .base import STOPPINGS, BaseStopping
from . import direct, schedule, ystar      # noqa: F401  -- register the stopping rules

__all__ = ["STOPPINGS", "BaseStopping"]
