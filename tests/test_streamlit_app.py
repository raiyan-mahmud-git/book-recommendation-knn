"""Streamlit AppTest checks for app/streamlit_app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "app" / "artifacts"


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "matrix.npz").exists(),
    reason="Precomputed artifacts missing in app/artifacts/",
)
def test_streamlit_app_loads_and_recommends_five() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at.exception
    assert len(at.info) == 1  # Friendly empty state prompt

    # Set slider k=5 and select a book
    at.slider[0].set_value(5)
    at.selectbox[0].select("Where the Heart Is (Oprah's Book Club (Paperback))").run()

    assert not at.exception
    assert "Top 5 recommendations" in at.subheader[0].value
    assert len(at.progress) == 5


def test_streamlit_app_handles_missing_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("BOOKREC_ARTIFACTS_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Precomputed artifacts not found" in at.error[0].value
