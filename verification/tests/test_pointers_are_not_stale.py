"""A path named in a comment has to exist.

This branch renamed `tests/python` to `tests/suites` and swept the references
by grepping for the string. Three times that sweep missed one, each time
because the reference was spelled differently from the grep: `from beam_model
import ...` where the grep said `import beam_model`, `root / "tests" /
"python"` where it said `tests/python`, and four pointers in `.c` and `.h`
files where the grep looked only at `.py`, `.md`, `.ini`, `.toml` and the
Makefile. One of those four is in a PUBLIC header.

A grep for a spelling finds what you thought of. This finds what is there:
every `tests/...` path mentioned in a source file, checked against the disk.
`verification/check.py` already does the same for `.c` pointers in headers
(its `header pointers` check); this covers the other direction.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Where a stale pointer would mislead someone: sources and the files that
#: describe them. Not the baselines or REORGANIZATION.md, which are dated
#: records of states that no longer exist and are supposed to name them.
SEARCHED = ("src", "include", "tests", "tools", "verification", "docs/src")
SKIPPED = ("verification/baseline", "verification/REORGANIZATION.md",
           "__pycache__", ".venv",
           # These tests invent ids like `tests/a.py` as DATA, and the real
           # paths they name -- the file a probe runs, the suite a copy
           # collects -- fail loudly by themselves when they go stale, which
           # is how two of the three misses above were caught.
           "verification/tests")

SUFFIXES = {".c", ".h", ".py", ".md", ".ini", ".toml", ".cfg", ".txt", ".yml"}

#: A path under tests/ with no glob or placeholder in it: `tests/native/*.h`
#: and `tests/suites/<domain>/` are patterns, not pointers.
# Not `\btests/`: that matches the tail of "build/tests/roundtrip.beam"
# and of "verification/tests/x.py", neither of which is a pointer into
# the suite.
POINTER = re.compile(r"(?<![\w/])tests/[A-Za-z0-9_./-]+")


def _files():
    for where in SEARCHED:
        base = ROOT / where
        if not base.exists():
            continue
        for path in base.rglob("*"):
            rel = path.relative_to(ROOT).as_posix()   # SKIPPED uses /
            if (path.is_file() and path.suffix in SUFFIXES
                    and not any(skip in rel for skip in SKIPPED)):
                yield path


def test_every_path_under_tests_that_a_source_names_exists():
    stale = []
    for path in sorted(_files()):
        for number, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for hit in POINTER.findall(line):
                # `tests/harness/beam_test.{h,c}` names two files, not one.
                if f"{hit}{{" in line:
                    continue
                pointer = hit.rstrip(".,;:)`'\"")
                if not (ROOT / pointer).exists():
                    stale.append(
                        f"{path.relative_to(ROOT).as_posix()}:{number}: {pointer}")
    assert stale == [], "\n".join(stale)


#: The code and documentation that ship or are read as part of the package,
#: and the verification scripts that run on it.
PUBLISHED = ("src", "include", "tests", "docs/src", "benchmarks")

#: Working folders that `.gitignore` keeps out of the repository. A reader
#: cannot open a path under one, so a comment that sends them there sends them
#: nowhere, and code that reads one runs on the author's machine only. What is
#: worth pointing at is worth writing where the pointer is, or publishing.
#:
#: Not covered: the dated records under `verification/` (`*.md`), which are
#: accounts of how the project was worked on and say where, and
#: `tools/runtime_profile`, whose scripts read their input data from one of
#: these folders by design.
IGNORED_POINTER = re.compile(r"(?<![\w)\]])\.(?:private|dev|research)/")


def _published_files():
    for where in PUBLISHED:
        base = ROOT / where
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if (path.is_file() and (path.suffix in SUFFIXES or path.suffix == "")
                    and "__pycache__" not in rel and "node_modules" not in rel
                    and "/runs/" not in rel):
                yield path
    # The gate's own scripts, but not its tests (which quote these folders as
    # data, this file included) and not its records.
    for path in sorted((ROOT / "verification").iterdir()):
        if path.is_file() and path.suffix in (".py", ""):
            yield path


def test_no_published_source_points_into_an_ignored_working_folder():
    found = []
    for path in _published_files():
        rel = path.relative_to(ROOT).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue                      # a binary without a suffix
        for number, line in enumerate(lines, 1):
            if IGNORED_POINTER.search(line):
                found.append(f"{rel}:{number}: {line.strip()[:90]}")
    assert found == [], "\n".join(found)


#: BEAM is described in its own terms. Some of its text used to explain a
#: name, a default or a convention by what an earlier project did, which tells
#: a reader of this repository nothing they can look up.
OTHER_PROJECT = re.compile(r"flashback|lzgraph", re.IGNORECASE)


def test_no_published_source_explains_itself_by_another_project():
    found = []
    paths = list(_published_files()) + [ROOT / "README.md", ROOT / "CONTRIBUTING.md",
                                        ROOT / "CHANGELOG.md"]
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(lines, 1):
            if OTHER_PROJECT.search(line):
                found.append(f"{rel}:{number}: {line.strip()[:90]}")
    assert found == [], "\n".join(found)
