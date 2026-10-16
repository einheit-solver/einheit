"""The session's user plugin folder, which every test runs against instead of the developer's.

``EINHEIT_HOME`` is set for the whole session to a fresh directory before any test runs, so the
user plugin folder is ``$EINHEIT_HOME/plugins``. :func:`install` puts a plugin library there as
``cargo einheit install`` does, in a directory named after its plugin.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_HOME = Path(tempfile.mkdtemp(prefix="einheit-py-tests-home-"))
os.environ["EINHEIT_HOME"] = str(_HOME)

PLUGINS = _HOME / "plugins"
"""The user plugin folder every test sees."""


def install(library: Path, plugin: str) -> Path:
    """Copy ``library`` into the user plugin folder as the plugin ``plugin``; return the copy."""
    own = PLUGINS / plugin
    own.mkdir(parents=True, exist_ok=True)
    copy = own / library.name
    _ = shutil.copy2(library, copy)
    return copy
