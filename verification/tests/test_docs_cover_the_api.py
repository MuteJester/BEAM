"""Everything public is on a reference page.

The reference pages are written by hand, so nothing makes a new method appear
on one. This reads the package and the pages and fails on any public name the
pages never write as code: every name `import BEAM` exports, every public
method, property and field of the classes among them, and the same for the
public modules that are imported by their own name.

It checks presence, not quality: a name counts once it appears inside inline
code or a code block on some reference page.
"""
import dataclasses
import importlib
import inspect
import re
from pathlib import Path

import BEAM

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs" / "src" / "content" / "docs" / "reference"

#: Public modules a user imports by name, beside the package itself.
MODULES = ("BEAM.advanced", "BEAM.analytics.distance",
           "BEAM.analytics.exact_occupancy", "BEAM.insights", "BEAM.likelihood",
           "BEAM.pretrained")


def _code_on_the_pages():
    code = []
    for page in sorted(PAGES.glob("*.md*")):
        text = page.read_text(encoding="utf-8")
        code += re.findall(r"```.*?```", text, flags=re.S)
        code += re.findall(r"`[^`\n]+`", re.sub(r"```.*?```", "", text, flags=re.S))
    return "\n".join(code)


def _members(cls):
    """The public methods, properties and fields a class itself defines."""
    names = set()
    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        target = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
        if isinstance(value, property) or callable(target):
            names.add(name)
    if dataclasses.is_dataclass(cls):
        names |= {f.name for f in dataclasses.fields(cls)}
    names |= {f for f in getattr(cls, "_fields", ())}
    slots = getattr(cls, "__slots__", ())
    names |= {s for s in ((slots,) if isinstance(slots, str) else slots) if not s.startswith("_")}
    return names


def _public_names():
    """`Class.member` for members, the bare name for everything else."""
    wanted = {}
    owners = [(BEAM, [n for n in BEAM.__all__ if not n.startswith("_")])]
    for name in MODULES:
        module = importlib.import_module(name)
        listed = getattr(module, "__all__", None) or [
            n for n, v in vars(module).items()
            if not n.startswith("_") and getattr(v, "__module__", "").startswith("BEAM")
            and (inspect.isclass(v) or inspect.isfunction(v))]
        owners.append((module, listed))
    for owner, listed in owners:
        for name in listed:
            obj = getattr(owner, name)
            if not (inspect.isclass(obj) or callable(obj)):
                continue
            wanted[name] = name
            if inspect.isclass(obj) and not issubclass(obj, BaseException):
                for member in _members(obj):
                    wanted[f"{name}.{member}"] = member
    return wanted


def test_every_public_name_is_written_on_a_reference_page():
    code = _code_on_the_pages()
    missing = sorted(
        label for label, word in _public_names().items()
        if not re.search(r"(?<![A-Za-z0-9_])" + re.escape(word) + r"(?![A-Za-z0-9_])", code))
    assert missing == [], f"{len(missing)} public names on no reference page:\n" + "\n".join(missing)
