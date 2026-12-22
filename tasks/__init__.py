"""Task packages: everything true of one hazard and not transferable to another.

A task owns its judge, how its runs are scored, its reference sets, configs, checkpoints and data.
It does not own the backbone, the control, the safety function, the concentration function, the
solver or the stopping rule, which are shared.

Nothing is imported here. The entry points are judge/judge_<task>.py and evaluation/eval_<task>.py.
"""
