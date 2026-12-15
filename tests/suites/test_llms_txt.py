"""`BEAM.llms_txt()`: the API index a language model reads, from the package.

It has to be there without a network and without the repository, so these run
against the installed package alone. That the text matches the code it
describes is checked where the generator lives, in `verification/tests`.
"""
import re

import BEAM


def test_it_returns_the_index_that_shipped_with_the_package():
    text = BEAM.llms_txt()
    assert isinstance(text, str)
    assert text.startswith("# BEAM API\n")
    assert text == BEAM.llms_txt()


def test_it_names_everything_the_package_exports():
    text = BEAM.llms_txt()
    missing = [name for name in BEAM.__all__
               if not re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", text)]
    assert missing == []


def test_the_opening_example_runs_as_written(tmp_path, monkeypatch):
    """The first code a model copies has to work, so it is run here."""
    text = BEAM.llms_txt()
    block = re.search(r"## Start here\n\n```python\n(.*?)```", text, flags=re.S)
    assert block, "the index has no opening example"
    monkeypatch.chdir(tmp_path)          # the example saves a model
    scope = {"sequences": ["CASSLGQGNTEAFF", "CASSPDRGYEQYF", "CASSLAGGTDTQYF", "CASSQETQYF"],
             "counts": [5, 3, 2, 4]}
    exec(block.group(1), scope)
    assert (tmp_path / "repertoire.beam").exists()
