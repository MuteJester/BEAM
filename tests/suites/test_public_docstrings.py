"""Everything a user can reach says what it is.

`help(model.pseq)` is the documentation most users read first, and a public
method without a docstring answers it with a signature and nothing else. This
holds every exported function and class, and every public method and property
those classes define, to having one: in the package itself and in the public
modules that are imported by their own name.
"""
import importlib
import inspect

#: `BEAM` itself, and the modules a user imports by name.
MODULES = ("BEAM", "BEAM.advanced", "BEAM.analytics.distance",
           "BEAM.analytics.exact_occupancy", "BEAM.insights", "BEAM.likelihood",
           "BEAM.pretrained")


def _public(module):
    listed = getattr(module, "__all__", None)
    for name, obj in vars(module).items():
        if name.startswith("_") or (listed is not None and name not in listed):
            continue
        if not getattr(obj, "__module__", "").startswith("BEAM"):
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj):
            yield name, obj


def _undocumented():
    missing = set()
    for module_name in MODULES:
        for name, obj in _public(importlib.import_module(module_name)):
            if not (obj.__doc__ or "").strip():
                missing.add(f"{obj.__module__}.{name}")
            if not inspect.isclass(obj) or issubclass(obj, BaseException):
                continue
            for member, value in vars(obj).items():
                if member.startswith("_"):
                    continue
                target = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
                if callable(target) and not (getattr(target, "__doc__", "") or "").strip():
                    missing.add(f"{obj.__module__}.{name}.{member}")
    return sorted(missing)


def test_every_public_name_has_a_docstring():
    assert _undocumented() == []
