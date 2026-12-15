"""Write the compact API index: every public name, its signature, one line each.

    python docs/tools/build_llms_api.py            # rewrite src/BEAM/llms.txt
    python docs/tools/build_llms_api.py --check    # fail if it is out of date

The index is for a language model that has to use BEAM and needs to know what
exists and how to call it, without reading the whole documentation. It is
generated from the package itself, so a method cannot be missing from it or
carry a stale signature: `verification/tests` re-generates it and compares.

One file, two homes. It ships inside the package, where `BEAM.llms_txt()`
returns it to a model working without network access, and the documentation
site serves the same file as `/llms-api.txt`.

The text must not depend on the interpreter that wrote it, since the check
runs on another one. So signatures are rendered here, from parameter names,
kinds and plain default values, and never by `str(inspect.signature(...))`,
whose spelling of annotations changes between Python versions.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "src" / "BEAM" / "llms.txt"
SITE = "https://mutejester.github.io/BEAM/"

#: The package, then the public modules a user imports by their own name.
MODULES = (
    ("BEAM", "import BEAM"),
    ("BEAM.analytics.exact_occupancy", "from BEAM.analytics.exact_occupancy import ExactOccupancy"),
    ("BEAM.analytics.distance", "from BEAM.analytics.distance import compare"),
    ("BEAM.likelihood", "from BEAM import repertoire_likelihood, pair_likelihood, abundance_spectrum"),
    ("BEAM.insights", "model.insights"),
    ("BEAM.pretrained", "import BEAM.pretrained"),
    ("BEAM.advanced", "from BEAM import advanced"),
)

HEADER = f"""# BEAM API

> BEAM is a probability model of biological sequences (amino acid or nucleotide), learned from the sequences alone, with their abundances if available. This file lists every public class, method and function of the Python package with its signature and one line on what it does. Install with `pip install beam-model`; the import name is `BEAM`.

- Guides, explanations and worked examples with their output: {SITE}llms-full.txt
- Index of the documentation pages: {SITE}llms.txt
- This file is also returned by `BEAM.llms_txt()`.

Conventions: signatures are Python, and `*` separates the parameters that must be passed by keyword. Probabilities are natural logs wherever a name starts with `log_`. The surprisal of a sequence is `-ln P(s)`, in nats. A model is built once and then only read, so every method below is a query unless its line says it changes the model.

## Start here

```python
from BEAM import BeamModel

model = BeamModel(sequences, abundances=counts)     # build from strings and their counts
model.log_pseq("CASSLGQGNTEAFF")                    # ln P of one sequence
model.log_pseq_batch(sequences)                     # ln P of many, as an array
model.sample(5, seed=1)                             # draw sequences
model.entropy()                                     # Shannon entropy, in nats
model.hill_number(2)                                # effective number of sequences
model.save("repertoire.beam")                       # reload with BeamModel.from_file
```

`sequences` is a list of strings over the 20 amino acids (`alphabet="aa"`, the default) or over `ACGTN` (`alphabet="nt"`); `counts` is one positive number per sequence.
"""


def _default(value) -> str:
    """A default as it would be typed, or `...` for one with no stable spelling."""
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (tuple, list)) and all(
            v is None or isinstance(v, (bool, int, float, str)) for v in value):
        inner = ", ".join(_default(v) for v in value)
        return f"({inner})" if isinstance(value, tuple) else f"[{inner}]"
    return "..."


def signature(obj) -> str:
    """`(a, b=1, *, c=None)` from parameter names, kinds and defaults only."""
    try:
        params = list(inspect.signature(obj).parameters.values())
    except (TypeError, ValueError):
        return "(...)"
    if params and params[0].name in ("self", "cls"):
        params = params[1:]
    parts, star = [], False
    for index, p in enumerate(params):
        if p.kind is p.VAR_POSITIONAL:
            parts.append(f"*{p.name}")
            star = True
            continue
        if p.kind is p.VAR_KEYWORD:
            parts.append(f"**{p.name}")
            continue
        if p.kind is p.KEYWORD_ONLY and not star:
            parts.append("*")
            star = True
        parts.append(p.name if p.default is p.empty else f"{p.name}={_default(p.default)}")
        if p.kind is p.POSITIONAL_ONLY and (
                index + 1 == len(params) or params[index + 1].kind is not p.POSITIONAL_ONLY):
            parts.append("/")
    return "(" + ", ".join(parts) + ")"


def summary(obj, limit: int = 260) -> str:
    """The first paragraph of a docstring on one line, in plain Markdown."""
    doc = inspect.getdoc(obj) or ""
    first = " ".join(doc.split("\n\n")[0].split())
    first = re.sub(r":\w+:`~?([^`]+)`", r"`\1`", first)          # :meth:`x` -> `x`
    first = first.replace("``", "`")
    if len(first) > limit:
        cut = first[:limit]
        stop = max(cut.rfind(". "), cut.rfind("; "))
        first = (cut[:stop + 1] if stop > limit // 3 else cut.rstrip() + " ...")
    return first


def _fields(cls) -> list[str]:
    if dataclasses.is_dataclass(cls):
        return [f.name for f in dataclasses.fields(cls)]
    if hasattr(cls, "_fields"):
        return list(cls._fields)
    slots = getattr(cls, "__slots__", ())
    slots = (slots,) if isinstance(slots, str) else slots
    return [s for s in slots if not s.startswith("_")]


def _is_record(cls) -> bool:
    """A class a call returns, as opposed to one the user constructs."""
    return dataclasses.is_dataclass(cls) or hasattr(cls, "_fields")


def describe_class(name: str, cls) -> list[str]:
    lines = [f"### {name}", ""]
    if issubclass(cls, BaseException):
        return [f"- `{name}`: {summary(cls)}"]
    if _is_record(cls):
        lines.append(summary(cls))
    else:
        lines.append(f"`{name}{signature(cls)}`: {summary(cls)}")
    fields = _fields(cls)
    if fields:
        lines += ["", "Fields: " + ", ".join(f"`{f}`" for f in fields) + "."]
    members = []
    for member, value in vars(cls).items():
        if member.startswith("_"):
            continue
        if isinstance(value, property):
            members.append(f"- `{member}` (property): {summary(value.fget)}")
            continue
        target = getattr(value, "__func__", value)
        if not callable(target):
            continue
        kind = ""
        if isinstance(value, classmethod):
            kind = f"`{name}.{member}{signature(getattr(cls, member))}` (class method)"
        elif isinstance(value, staticmethod):
            kind = f"`{name}.{member}{signature(target)}` (static method)"
        else:
            kind = f"`{member}{signature(target)}`"
        members.append(f"- {kind}: {summary(target)}")
    if members:
        lines += [""] + members
    return lines + [""]


def _public(module):
    listed = getattr(module, "__all__", None)
    names = listed if listed is not None else [n for n in vars(module) if not n.startswith("_")]
    for name in names:
        obj = getattr(module, name)
        if name.startswith("_") or not getattr(obj, "__module__", "").startswith("BEAM"):
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj):
            yield name, obj


def build() -> str:
    out = [HEADER]
    seen = set()
    for module_name, how in MODULES:
        module = importlib.import_module(module_name)
        functions, classes, errors = [], [], []
        for name, obj in _public(module):
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            if inspect.isfunction(obj):
                functions.append(f"- `{name}{signature(obj)}`: {summary(obj)}")
            elif issubclass(obj, BaseException):
                errors += describe_class(name, obj)
            else:
                classes += describe_class(name, obj)
        if not (functions or classes or errors):
            continue
        out += [f"## {module_name}", "", f"`{how}`", ""]
        if functions:
            out += ["### Functions", ""] + functions + [""]
        out += classes
        if errors:
            out += ["### Errors", ""] + errors + [""]
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).rstrip("\n") + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare, change nothing")
    a = ap.parse_args(argv)
    text = build()
    if a.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print(f"{OUT.relative_to(ROOT)} is out of date; run docs/tools/build_llms_api.py")
            return 1
        print(f"{OUT.relative_to(ROOT)} is current")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text):,} characters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
