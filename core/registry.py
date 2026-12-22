"""Name -> class registry, shared by every component family (backbone, safety, control, judge, ...).

The "name" key selects the class and the remaining keys become constructor arguments, so a
misspelled key raises a TypeError.

    bb = BACKBONES.build({"name": "sdv15", "steps": 50})
    ctrl = CONTROLS.build(cfg["control"], backbone=bb)          # dependencies as keywords
"""


class Registry:
    def __init__(self, kind):
        self.kind = kind                          # "backbone" | "control" | ... -- messages only
        self._classes = {}

    # ---- registration ----
    def register(self, name):
        def deco(cls):
            if name in self._classes:
                raise KeyError(f"{self.kind} '{name}' already registered by "
                               f"{self._classes[name].__module__}")
            cls.NAME = name
            self._classes[name] = cls
            return cls
        return deco

    # ---- lookup ----
    def __contains__(self, name):
        return name in self._classes

    def __getitem__(self, name):
        return self.get(name)

    def names(self):
        return sorted(self._classes)

    def get(self, name):
        if name not in self._classes:
            raise KeyError(f"unknown {self.kind} '{name}'. registered: {self.names()}")
        return self._classes[name]

    # ---- construction from a config block ----
    def build(self, cfg, **deps):
        """cfg -> instance. Accepts a dict with a 'name' key, or a bare string when there are no
        options to set ("vanilla" == {"name": "vanilla"})."""
        if isinstance(cfg, str):
            cfg = {"name": cfg}
        if not isinstance(cfg, dict) or "name" not in cfg:
            raise ValueError(f"{self.kind} config needs a dict with a 'name' key (or a string); got {cfg!r}")
        kw = {k: v for k, v in cfg.items() if k != "name"}
        return self.get(cfg["name"]).build(kw, **deps)


class Component:
    """Base for anything a Registry holds -- exists so every axis shares one build() convention."""

    NAME = None                                   # set by Registry.register

    @classmethod
    def build(cls, cfg, **deps):
        """Default: config keys become keyword arguments. Override when a key needs a cast or a
        rename, or when a dependency belongs somewhere other than __init__."""
        return cls(**deps, **cfg)

    def __repr__(self):
        return f"{type(self).__name__}(name={self.NAME!r})"
