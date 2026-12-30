import json
import re
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from test_runtime import fake_engine, scripted_rounds

import ds4py
from ds4py import agent_cli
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


def test_prompt_sequence_deep_nesting_reports_path_error(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Python 3.14's C scanner uses a stack guard above sys.getrecursionlimit().
    depth = sys.getrecursionlimit() * 500
    sequence = tmp_path / "prompts.json"
    sequence.write_text("[" * depth + "]" * depth, encoding="utf-8")

    with pytest.raises(Ds4pyError, match=re.escape(f"Cannot read prompt sequence {sequence}")):
        _read_prompt_sequence(sequence)

    code = agent_cli.main(["--non-interactive", "--prompt-sequence-file", str(sequence)])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"ds4py: Cannot read prompt sequence {sequence}: ")
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([], "--prompt-sequence-file requires --non-interactive"),
        (["--prompt", "hello"], "not allowed with argument"),
        (["--prompt-file", "prompt.txt"], "not allowed with argument"),
    ],
)
def test_prompt_sequence_rejects_invalid_option_combinations(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    extra: list[str],
    message: str,
) -> None:
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first"]', encoding="utf-8")
    argv = ["--prompt-sequence-file", str(sequence), *extra]
    if extra:
        argv.insert(0, "--non-interactive")

    def fail_pax(*args: Any, **kwargs: Any) -> int:
        raise AssertionError("Pax must not launch for a prompt sequence")

    monkeypatch.setattr(agent_cli, "_run_pax", fail_pax)
    with pytest.raises(SystemExit) as caught:
        agent_cli.main(argv)

    assert caught.value.code == 2
    assert message in capsys.readouterr().err


def test_prompt_sequence_accepts_pax_ui_when_launcher_supports_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The local Pax launcher supports sequences in one conversation."""
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", "second"]', encoding="utf-8")
    calls: list[tuple[Any, tuple[str, ...]]] = []

    def fake_run_pax(args: Any, *, extension: Any = None, argv: Any = ()) -> int:
        calls.append((args, tuple(argv)))
        return 0

    monkeypatch.setattr(agent_cli, "_run_pax", fake_run_pax)
    code = agent_cli.main(["--ui", "pax", "--non-interactive", "--prompt-sequence-file", str(sequence)])
    assert code == 0
    assert len(calls) == 1
    assert calls[0][0].ui == "pax"


def test_noninteractive_requires_any_prompt_source(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        agent_cli.main(["--non-interactive"])

    assert caught.value.code == 2
    assert "--non-interactive requires --prompt, --prompt-file, or --prompt-sequence-file" in capsys.readouterr().err


def test_prompt_sequence_stops_at_first_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", "second", "third"]', encoding="utf-8")
    runtime = object()
    opened = []
    calls = []
    codes = {"first": 0, "second": 130, "third": 0}

    @contextmanager
    def fake_open_runtime(*args: Any, **kwargs: Any) -> Generator[object]:
        opened.append((args, kwargs))
        yield runtime

    async def fake_run(actual_runtime: object, prompt: str, *, program: str) -> int:
        calls.append((actual_runtime, prompt, program))
        if prompt == "first":
            print("first answer")
        return codes[prompt]

    monkeypatch.setattr(agent_cli, "open_runtime", fake_open_runtime)
    monkeypatch.setattr("ds4py.noninteractive.run_noninteractive", fake_run)

    code = agent_cli.main(["--non-interactive", "--prompt-sequence-file", str(sequence)])

    assert code == 130
    assert len(opened) == 1
    assert calls == [(runtime, "first", "ds4py"), (runtime, "second", "ds4py")]
    captured = capsys.readouterr()
    assert captured.out == "first answer\n"
    assert captured.err == "ds4py: prompt 2 of 3 failed\n"


def test_prompt_sequence_validation_precedes_runtime_open(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", ""]', encoding="utf-8")
    opened = []

    def fail_open_runtime(*args: Any, **kwargs: Any) -> object:
        opened.append(True)
        raise AssertionError("invalid sequences must not open a runtime")

    monkeypatch.setattr(agent_cli, "open_runtime", fail_open_runtime)

    code = agent_cli.main(["--non-interactive", "--prompt-sequence-file", str(sequence)])

    assert code == 1
    assert opened == []
    assert capsys.readouterr().err == (f"ds4py: Prompt sequence {sequence} item 2 must be a non-empty string\n")


def test_prompt_sequence_loads_prefix_once_and_traces_all_prompts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sequence = tmp_path / "prompts.json"
    sequence.write_text('["first", "second"]', encoding="utf-8")
    prefix = tmp_path / "prefix.txt"
    prefix.write_text("USER: earlier\nASSISTANT: answer\n", encoding="utf-8")
    events = []

    class Runtime:
        def __init__(self) -> None:
            self.model = SimpleNamespace(session=SimpleNamespace(engine=SimpleNamespace(think=0)))
            self.loaded = []

        def load_prefix(self, turns: Any) -> None:
            self.loaded.append(turns)
            events.append("prefix")

    runtime = Runtime()

    @contextmanager
    def fake_open_runtime(*args: Any, **kwargs: Any) -> Generator[Runtime]:
        events.append("runtime-enter")
        yield runtime
        events.append("runtime-exit")

    class Trace:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> Self:
            events.append("trace-enter")
            return self

        def __exit__(self, *args: object) -> None:
            events.append("trace-exit")

    async def fake_run(actual_runtime: object, prompt: str, *, program: str) -> int:
        events.append(f"run:{prompt}")
        return 0

    monkeypatch.setattr(agent_cli, "open_runtime", fake_open_runtime)
    monkeypatch.setattr("ds4py.noninteractive.run_noninteractive", fake_run)
    monkeypatch.setattr("ds4py.prefill_trace.PrefillTraceWriter", Trace)

    code = agent_cli.main(
        [
            "--non-interactive",
            "--prompt-sequence-file",
            str(sequence),
            "--prefix-file",
            str(prefix),
            "--trace",
            str(tmp_path / "trace.jsonl"),
        ]
    )

    assert code == 0
    assert len(runtime.loaded) == 1
    assert [(turn.role, turn.content) for turn in runtime.loaded[0]] == [
        ("user", "earlier"),
        ("assistant", "answer"),
    ]
    assert events == [
        "runtime-enter",
        "prefix",
        "trace-enter",
        "run:first",
        "run:second",
        "trace-exit",
        "runtime-exit",
    ]


@pytest.mark.parametrize("prompts", [("first", "second"), ("repeat", "repeat")])
def test_prompt_sequence_runs_one_real_runtime_and_session(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    prompts: tuple[str, str],
) -> None:
    engine = fake_engine(script=scripted_rounds("one", "two"))
    opened = []

    def open_fake(*args: Any, **kwargs: Any) -> Any:
        opened.append((args, kwargs))
        return engine

    monkeypatch.setattr(ds4py, "open", open_fake)
    monkeypatch.setenv("DS4PY_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    sequence = tmp_path / "prompts.json"
    sequence.write_text(json.dumps(prompts), encoding="utf-8")

    code = agent_cli.main(["--non-interactive", "--prompt-sequence-file", str(sequence)])

    assert code == 0
    assert capsys.readouterr().out == "one\ntwo\n"
    assert len(opened) == 1
    sessions = list((tmp_path / "home" / "sessions").iterdir())
    assert len(sessions) == 1
    records = [json.loads(line) for line in (sessions[0] / "events.jsonl").read_text().splitlines()]
    kinds = [record["kind"] for record in records]
    assert kinds.count("run_start") == 2
    assert kinds.count("run_end") == 2
    snapshots = sorted(
        (json.loads(path.read_text()) for path in (sessions[0] / "steps").glob("*/snapshots/*.json")),
        key=lambda snapshot: snapshot["timestamp"],
    )
    contents = [
        part["content"]
        for message in snapshots[-1]["messages"]
        for part in message["parts"]
        if isinstance(part.get("content"), str)
    ]
    assert contents == [prompts[0], "one", prompts[1], "two"]
