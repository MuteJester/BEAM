"""Everything a user can reach from `import BEAM` says what it is.

`help(model.pseq)` is the documentation most users read first, and a public
method without a docstring answers it with a signature and nothing else. This
holds every exported function and class, and every public method and property
those classes define, to having one.
"""
import inspect

import BEAM


def _undocumented():
    missing = []
    for name in sorted(n for n in BEAM.__all__ if not n.startswith("_")):
        obj = getattr(BEAM, name)
        if not (inspect.isclass(obj) or callable(obj)):
            continue
        if not (obj.__doc__ or "").strip():
            missing.append(name)
        if not inspect.isclass(obj):
            continue
        for member, value in vars(obj).items():
            if member.startswith("_"):
                continue
            target = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
            if callable(target) and not (getattr(target, "__doc__", "") or "").strip():
                missing.append(f"{name}.{member}")
    return missing


def test_every_public_name_has_a_docstring():
    assert _undocumented() == []
