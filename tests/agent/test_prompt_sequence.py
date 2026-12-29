import re
from pathlib import Path

import pytest

from ds4py.agent_cli import _read_prompt_sequence
from ds4py.errors import Ds4pyError


def test_read_prompt_sequence_preserves_whitespace(tmp_path: Path) -> None:
    path = tmp_path / "prompts.json"
    path.write_text('["  first \\n", "\\tsecond  "]', encoding="utf-8")

    assert _read_prompt_sequence(path) == ("  first \n", "\tsecond  ")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[]", "must be a non-empty JSON list of non-empty strings"),
        ("{}", "must be a non-empty JSON list of non-empty strings"),
        ('["ok", ""]', "item 2 must be a non-empty string"),
        ('["ok", " \\n\\t"]', "item 2 must be a non-empty string"),
        ('["ok", 3]', "item 2 must be a non-empty string"),
        ('["ok", true]', "item 2 must be a non-empty string"),
        (f'["ok", {"1" * 4301}]', "item 2 must be a non-empty string"),
        ('["ok", "bad\\u0000prompt"]', "item 2 must not contain a NUL character"),
        ("not json", "Cannot read prompt sequence"),
    ],
)
def test_read_prompt_sequence_rejects_invalid_content(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "prompts.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(Ds4pyError, match=re.escape(str(path))) as caught:
        _read_prompt_sequence(path)

    assert message in str(caught.value)


@pytest.mark.parametrize("content", [None, b'["ok", "' + bytes([0xFF]) + b'"]'])
def test_read_prompt_sequence_reports_file_and_utf8_errors(tmp_path: Path, content: bytes | None) -> None:
    path = tmp_path / "prompts.json"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(Ds4pyError, match=re.escape(f"Cannot read prompt sequence {path}")):
        _read_prompt_sequence(path)
