"""No libm function whose result depends on how libm was compiled.

`hypot` is accurate to under a unit in the last place and that is all glibc
promises: its algorithm is chosen when the library is compiled, by whether the
target has a fused multiply-add. The GitHub runner's Ubuntu 26.04 image
installs the x86-64-v3 build of glibc 2.43, a developer's machine the baseline
build of the same version, and the two return different doubles for the same
arguments. `log_mellin_line` took a modulus with it, the gate hashes that
array bit for bit, and the gate went red on a tree that had not changed.

The C core takes a modulus with `beam_modulus` (beam/modulus.h) instead. This
keeps `hypot` from coming back.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Functions whose result differs between builds of one libm version.
BUILD_DEPENDENT = ("hypot", "hypotf", "hypotl", "cabs", "cabsf", "cabsl")

_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_CALL = re.compile(r"(?<![A-Za-z0-9_])(%s)\s*\(" % "|".join(BUILD_DEPENDENT))


def calls(source: str) -> list[str]:
    """The build-dependent functions `source` calls, comments aside."""
    return _CALL.findall(_COMMENT.sub(" ", source))


def test_the_c_core_calls_none_of_them():
    found = {}
    files = sorted((ROOT / "src" / "native").rglob("*.[ch]"))
    assert len(files) > 80, f"only {len(files)} sources found; the scan lost its way"
    for path in files:
        hit = calls(path.read_text(encoding="utf-8"))
        if hit:
            found[str(path.relative_to(ROOT))] = sorted(set(hit))
    assert found == {}, f"use beam_modulus (beam/modulus.h) instead: {found}"


def test_a_call_is_seen_and_a_mention_is_not():
    assert calls("double a = hypot(x, y);") == ["hypot"]
    assert calls("a = cabs (z);") == ["cabs"]
    assert calls("/* was hypot(x, y) */ a = beam_modulus(x, y);") == []
    assert calls("// hypot(x, y)\n") == []
    assert calls("a = my_hypot(x, y); b = hypothesis(1);") == []
