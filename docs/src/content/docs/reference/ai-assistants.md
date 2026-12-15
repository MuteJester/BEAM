---
title: Documentation for AI assistants
description: "Where an AI assistant or language model reads BEAM's documentation as plain text: an index of the pages, each page as Markdown, a compact index of every class and function, and the whole documentation in one file."
sidebar:
  order: 25
---

BEAM's documentation is published a second time as plain text, following the
[llms.txt](https://llmstxt.org) convention, so that an AI assistant can read it without the
website around it.

| Address | What it holds |
|---|---|
| [`llms.txt`](https://mutejester.github.io/BEAM/llms.txt) | The index: one line per page, each linking to that page as Markdown. The place to start. |
| [`llms-api.txt`](https://mutejester.github.io/BEAM/llms-api.txt) | Every public class, method and function, with its signature and one line on what it does. |
| a page's address followed by `index.html.md` | That page as Markdown, with each example's code and the output it printed. For instance [`reference/beammodel/index.html.md`](https://mutejester.github.io/BEAM/reference/beammodel/index.html.md). |
| [`llms-full.txt`](https://mutejester.github.io/BEAM/llms-full.txt) | Every page in one file. |

The API index answers "what exists and how do I call it"; the guides answer "how do I get this
result, and what does it mean". An assistant writing code usually needs the first and one or two
of the second.

## From the installed package

```python
import BEAM

print(BEAM.llms_txt())
```

`BEAM.llms_txt()` returns the API index as a string. It is the copy that shipped with the
installed version, so it needs no network access and describes exactly the methods that version
has. `help(BEAM)` gives the same pointers.

## How the files are kept current

The index of pages, the Markdown copies and the full text are produced from the pages each time
the site is built. The API index is generated from the package's own signatures and docstrings,
and a test fails when a method is added or changed without regenerating it.
