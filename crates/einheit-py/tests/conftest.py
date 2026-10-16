"""Every test runs against a user plugin folder of its own (``plugin_home``), never the
developer's: importing it here sets ``EINHEIT_HOME`` before any test runs."""

import plugin_home  # noqa: F401  # pyright: ignore[reportUnusedImport]
