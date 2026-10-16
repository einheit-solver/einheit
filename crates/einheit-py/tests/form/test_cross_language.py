"""The committed cross-language fixtures are what this frontend writes today.

The Rust reader's tests (``crates/einheit-form/tests/fixtures.rs``) check its flattener against
files this frontend produced. If the frontend's encoding or flattening changes, those files go
stale and the Rust tests would be checking against an old frontend — so this test fails until they
are regenerated::

    EINHEIT_FORM_REGEN=1 uv run pytest tests/test_cross_language.py
"""

from __future__ import annotations

import os

import pytest

from cross_language import FIXTURE_ROOT, FIXTURES, INVALID_ROOT, Fixture, render, render_invalid


@pytest.mark.parametrize("fixture", FIXTURES, ids=[f.name for f in FIXTURES])
def test_the_committed_fixture_is_current(fixture: Fixture) -> None:
    files = render(fixture)
    folder = FIXTURE_ROOT / fixture.name
    if os.environ.get("EINHEIT_FORM_REGEN") == "1":
        folder.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (folder / name).write_bytes(content)
    for name, content in files.items():
        path = folder / name
        assert path.exists(), f"{path} is missing; regenerate with EINHEIT_FORM_REGEN=1"
        assert path.read_bytes() == content, (
            f"{path} is stale; regenerate with EINHEIT_FORM_REGEN=1"
        )


def test_every_fixture_folder_is_a_fixture() -> None:
    # A fixture removed here must not linger there, checked against a frontend that no longer
    # produces it.
    on_disk = {p.name for p in FIXTURE_ROOT.iterdir() if p.is_dir()}
    assert on_disk == {f.name for f in FIXTURES}


def test_the_committed_invalid_files_are_current() -> None:
    for folder_name, files in render_invalid().items():
        folder = INVALID_ROOT / folder_name
        if os.environ.get("EINHEIT_FORM_REGEN") == "1":
            folder.mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                (folder / name).write_bytes(content)
        for name, content in files.items():
            path = folder / name
            assert path.exists() and path.read_bytes() == content, f"{path}: regenerate"
