"""The prototype demo notebook still runs against today's einheit.form.

``notebooks/einheit-form-showcase.ipynb`` is maintained as einheit_form's prototype demo: a
proposal gets a section there first, and switches to the real API when it lands. Executing every
code cell in order, in one namespace, is what keeps it from drifting away from the code.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
from pathlib import Path
from typing import cast

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "einheit-form-showcase.ipynb"


def test_every_cell_of_the_showcase_notebook_runs() -> None:
    cells = cast("list[dict[str, object]]", json.loads(NOTEBOOK.read_text())["cells"])
    # A registered module, as a kernel's __main__ is: dataclasses resolve string annotations
    # through sys.modules[cls.__module__].
    module = types.ModuleType("einheit_form_showcase")
    sys.modules[module.__name__] = module
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for number, cell in enumerate(cells):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cast("list[str]", cell["source"]))
                exec(compile(source, f"{NOTEBOOK.name} cell {number}", "exec"), module.__dict__)
    finally:
        del sys.modules[module.__name__]
