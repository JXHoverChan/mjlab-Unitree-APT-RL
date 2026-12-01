"""Minimal MDP exports forwarding mjlab velocity primitives and shared Go2 helpers."""

from importlib import import_module as _import_module

_MODULES = ("observations", "rewards", "terminations")


def __getattr__(name: str):
  if name in _MODULES:
    module = _import_module(f"{__name__}.{name}")
    globals()[name] = module
    return module
  if name.startswith("__") and name != "__all__":
    raise AttributeError(name)
  modules = [
    _import_module("mjlab.envs.mdp"),
    _import_module("mjlab.tasks.velocity.mdp"),
  ]
  modules += [_import_module(f"{__name__}.{module}") for module in _MODULES]
  for module in modules:
    for key in getattr(module, "__all__", vars(module)):
      if not key.startswith("_"):
        globals()[key] = getattr(module, key)
  for module_name, module in zip(_MODULES, modules[2:]):
    globals()[module_name] = module
  globals()["__all__"] = [key for key in globals() if not key.startswith("_")]
  if name in globals():
    return globals()[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
