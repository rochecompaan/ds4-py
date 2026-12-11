"""The ds4py entrypoint brands Pax before the first welcome is printed."""

import io

import pydantic_ai_pax.__main__ as pax_main
import pytest
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.ui.rendering import welcome
from rich.console import Console


def test_entrypoint_prints_ds4py_before_delegating_to_pax(monkeypatch: pytest.MonkeyPatch) -> None:
    output = io.StringIO()
    console = Console(file=output, width=20, color_system=None)
    monkeypatch.setattr(pax_main, "main", lambda: welcome.print_welcome(ProjectSettings(), console))

    from ds4py.pax_entrypoint import main

    main()

    rendered = output.getvalue()
    assert "ds4py\n" in rendered
    assert "Pax\n" not in rendered
