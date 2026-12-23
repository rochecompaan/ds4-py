import asyncio
import builtins
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast

import pytest
from pydantic_ai.messages import ToolReturnPart, UserPromptPart
from test_runtime import fake_engine, fixed_clock, make_model, project_dir, scripted_rounds

import ds4py
from ds4py import cli
from ds4py.engine.sampling import SamplingPolicy
from ds4py.noninteractive import run_noninteractive
from ds4py.runtime import AgentRuntime
from ds4py.store import SessionStore


class FakeRunRuntime:
    def __init__(self, *, output: Any = "answer", run_error: Any = None, save_error: Any = None) -> None:
        self.output = output
        self.run_error = run_error
        self.save_error = save_error
        self.saves = 0

    def refresh_context_paging(self) -> None:
        pass

    async def run(self, prompt: Any) -> Any:
        if self.run_error is not None:
            raise self.run_error
        return SimpleNamespace(output=self.output)

    async def save(self) -> None:
        self.saves += 1
        if self.save_error is not None:
            raise self.save_error


def invoke(runtime: Any) -> Any:
    out, err = io.StringIO(), io.StringIO()
    code = asyncio.run(run_noninteractive(runtime, "prompt", out=out, err=err))
    return code, out.getvalue(), err.getvalue()


def test_noninteractive_prints_only_the_final_answer_and_saves() -> None:
    runtime = FakeRunRuntime()
    assert invoke(runtime) == (0, "answer\n", "")
    assert runtime.saves == 1


def test_noninteractive_success_finishes_with_a_stripped_save(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "store")
    with fake_engine(script=scripted_rounds("answer"), payload_support=False) as engine:
        runtime = AgentRuntime(make_model(engine), project_dir(tmp_path), store=store, clock=fixed_clock)
        try:
            code, out, err = invoke(runtime)
            session_id = runtime.session_id
        finally:
            asyncio.run(runtime.close())

    record = store.read_record(store.session_dir(session_id) / "save.json")
    assert (code, out, err) == (0, "answer\n", "")
    assert record.payload_bytes == 0
    assert record.tokens > 0
    assert not (store.session_dir(session_id) / "session.kv").exists()


def test_noninteractive_terminal_failure_finishes_with_a_stripped_save(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "store")
    with fake_engine(script=scripted_rounds("ab"), payload_support=False) as engine:
        runtime = AgentRuntime(
            make_model(engine, max_tokens=1),
            project_dir(tmp_path),
            store=store,
            clock=fixed_clock,
        )
        out, err = io.StringIO(), io.StringIO()
        try:
            code = asyncio.run(run_noninteractive(runtime, "prompt", out=out, err=err))
            session_id = runtime.session_id
        finally:
            asyncio.run(runtime.close())

    record = store.read_record(store.session_dir(session_id) / "save.json")
    assert code == 1
    assert "max_tokens" in err.getvalue()
    assert record.payload_bytes == 0
    assert record.tokens > 0
    assert not (store.session_dir(session_id) / "session.kv").exists()


def test_default_noninteractive_compacts_without_printing_private_summary(tmp_path: Path) -> None:
    with fake_engine(script=scripted_rounds("answer", "answer", "private summary", "final answer")) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            system="",
            store=SessionStore(tmp_path / "store"),
            clock=fixed_clock,
        )
        out, err = io.StringIO(), io.StringIO()

        async def scenario() -> int:
            await runtime.run("x" * 40000)
            await runtime.run("r" * (56000 - len(runtime.model.session.transcript)))
            code = await run_noninteractive(runtime, "finish", out=out, err=err)
            await runtime.close()
            return code

        assert asyncio.run(scenario()) == 0
        assert out.getvalue() == "final answer\n"
        assert err.getvalue() == ""
        part = runtime.messages[0].parts[0]
        assert isinstance(part, UserPromptPart)
        assert part.content == "private summary"


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (RuntimeError("run failed"), 1, "run failed"),
        (asyncio.CancelledError(), 130, "interrupted"),
        (KeyboardInterrupt(), 130, "interrupted"),
    ],
)
def test_noninteractive_saves_on_run_failure_and_interruption(error: Any, code: Any, message: Any) -> None:
    runtime = FakeRunRuntime(run_error=error)
    actual, out, err = invoke(runtime)
    assert actual == code and out == "" and message in err
    assert runtime.saves == 1


@pytest.mark.parametrize(
    ("call", "tool_name"),
    [
        ("<tool_call><function=missing></function></tool_call>", "missing"),
        ("<tool_call><function=read_file></function></tool_call>", "read_file"),
    ],
)
def test_noninteractive_two_bad_tool_calls_exit_zero(tmp_path: Path, call: str, tool_name: str) -> None:
    with fake_engine(script=scripted_rounds(call, call, "done"), payload_support=False) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            store=SessionStore(tmp_path / "store"),
            clock=fixed_clock,
        )
        try:
            code, out, err = invoke(runtime)
        finally:
            asyncio.run(runtime.close())

    assert (code, out, err) == (0, "done\n", "")
    returns = [
        part
        for message in runtime.messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name and part.outcome != "retried"
    ]
    assert len(returns) == 1
    assert isinstance(returns[0].content, str)
    assert returns[0].content.startswith("Tool error: ")


def test_noninteractive_repeated_bad_tool_calls_continue(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("actual\n")
    call = (
        "<tool_call><function=edit_file><parameter=path>app.py</parameter>"
        "<parameter=old_text>missing</parameter><parameter=new_text>replacement</parameter>"
        "</function></tool_call>"
    )
    with fake_engine(script=scripted_rounds(call, call, call, "done"), payload_support=False) as engine:
        runtime = AgentRuntime(
            make_model(engine),
            project_dir(tmp_path),
            store=SessionStore(tmp_path / "store"),
            clock=fixed_clock,
        )
        try:
            code, out, err = invoke(runtime)
        finally:
            asyncio.run(runtime.close())

    assert (code, out, err) == (0, "done\n", "")
    assert (tmp_path / "app.py").read_text() == "actual\n"


def test_noninteractive_save_failure_is_nonzero() -> None:
    assert invoke(FakeRunRuntime(save_error=OSError("disk full"))) == (
        1,
        "answer\n",
        "ds4py: save failed: disk full\n",
    )


def test_noninteractive_uses_extension_program_for_run_and_save_diagnostics() -> None:
    runtime = FakeRunRuntime(run_error=RuntimeError("run failed"), save_error=OSError("disk full"))
    err = io.StringIO()

    code = asyncio.run(run_noninteractive(cast("Any", runtime), "prompt", err=err, program="companion-agent"))

    assert code == 1
    assert err.getvalue() == "companion-agent: run failed\ncompanion-agent: save failed: disk full\n"


def test_noninteractive_saves_and_reports_save_failure_after_output_failure() -> None:
    class BrokenOutput:
        def write(self, text: Any) -> Never:
            raise BrokenPipeError("closed pipe")

    runtime = FakeRunRuntime(save_error=OSError("disk full"))
    err = io.StringIO()
    code = asyncio.run(
        run_noninteractive(
            cast("Any", runtime),
            "prompt",
            out=cast("Any", BrokenOutput()),
            err=err,
        )
    )

    assert code == 1
    assert runtime.saves == 1
    assert "output failed: closed pipe" in err.getvalue()
    assert "save failed: disk full" in err.getvalue()


def test_noninteractive_reports_both_run_and_save_failures() -> None:
    code, out, err = invoke(
        FakeRunRuntime(
            run_error=RuntimeError("run failed"),
            save_error=OSError("disk full"),
        )
    )
    assert code == 1 and out == ""
    assert "run failed" in err and "save failed: disk full" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["--non-interactive"],
        ["--non-interactive", "--prompt", "x", "--prompt-file", "x.txt"],
        ["--non-interactive", "--prompt", "x", "--edit-upto", "1"],
    ],
)
def test_agent_cli_validates_noninteractive_prompt_and_supported_flags(
    argv: Any,
) -> None:
    with pytest.raises(SystemExit):
        cli.main(argv)


def test_agent_cli_reports_value_errors_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from ds4py import agent_cli

    def fail(_args: Any, **kwargs: Any) -> Never:
        raise ValueError("invalid prefix")

    monkeypatch.setattr(agent_cli, "command", fail)

    assert cli.main([]) == 1
    assert capsys.readouterr().err == "ds4py: invalid prefix\n"


def test_agent_cli_maps_engine_sampling_policy_history_and_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ds4py.model as model_module
    import ds4py.noninteractive as noninteractive_module
    import ds4py.prefill_trace as prefill_trace_module
    import ds4py.runtime as runtime_module

    created = []

    class Engine:
        def __init__(self, think: Any) -> None:
            self.info = SimpleNamespace(is_glm_dsa=False, model_id=0, is_mistral5=False)
            self.think = think
            self.exited = False

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            self.exited = True
            created.append(SimpleNamespace(kind="engine-close"))

        def session(self) -> object:
            return SimpleNamespace(engine=self)

        def configure_sampling(self, **kwargs: Any) -> SamplingPolicy:
            self.sampling_defaults = SamplingPolicy.for_engine(cast("Any", self.info), **kwargs)
            return self.sampling_defaults

    class Runtime:
        def __init__(self, model: Any, project_dir: Any, **kwargs: Any) -> None:
            self.model = model
            self.project_dir = project_dir
            self.kwargs = kwargs
            self.loaded = None
            self.closed = False
            created.append(self)

        def load_prefix(self, turns: Any) -> None:
            self.loaded = turns

        async def close(self) -> None:
            self.closed = True
            created.append(SimpleNamespace(kind="runtime-close"))

    def open_fake(model: Any, **kwargs: Any) -> Any:
        created.append(SimpleNamespace(kind="open", model=model, kwargs=kwargs))
        engine = Engine(kwargs["think"])
        created.append(SimpleNamespace(kind="engine", engine=engine))
        return engine

    def model_fake(session: Any, **kwargs: Any) -> Any:
        value = SimpleNamespace(session=session, kwargs=kwargs)
        created.append(SimpleNamespace(kind="model", model=value))
        return value

    async def run_fake(runtime: Any, prompt: Any, **kwargs: Any) -> int:
        created.append(SimpleNamespace(kind="run", runtime=runtime, prompt=prompt))
        return 0

    monkeypatch.setattr(ds4py, "open", open_fake)
    monkeypatch.setattr(model_module, "DS4Model", model_fake)
    monkeypatch.setattr(runtime_module, "AgentRuntime", Runtime)
    monkeypatch.setattr(noninteractive_module, "run_noninteractive", run_fake)

    class Trace:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> Any:
            created.append(SimpleNamespace(kind="trace-enter"))
            return self

        def __exit__(self, *args: object) -> None:
            created.append(SimpleNamespace(kind="trace-exit"))

    monkeypatch.setattr(prefill_trace_module, "PrefillTraceWriter", Trace)
    prefix = tmp_path / "prefix.txt"
    prefix.write_text("USER: earlier\nASSISTANT: answer\n")

    assert (
        cli.main(
            [
                "--non-interactive",
                "--prompt",
                "hello",
                "--model",
                "m.gguf",
                "--ctx",
                "100000",
                "--tokens",
                "123",
                "--temp",
                "0",
                "--top-k",
                "0",
                "--top-p",
                "0.8",
                "--min-p",
                "0",
                "--seed",
                "1",
                "--think-level",
                "25",
                "--cpu",
                "--threads",
                "2",
                "--lib",
                str(tmp_path / "libds4.dylib"),
                "--system",
                "persistent rules",
                "--prefix-file",
                str(prefix),
                "--read-only",
                "--trace",
                str(tmp_path / "trace.jsonl"),
            ]
        )
        == 0
    )

    opened = next(item for item in created if item.kind == "open")
    assert opened.model == "m.gguf"
    assert opened.kwargs == {
        "ctx": 100000,
        "backend": "cpu",
        "think": 1025,
        "seed": 1,
        "threads": 2,
        "lib": tmp_path / "libds4.dylib",
        "mtp": False,
        "vision_path": None,
        "prefill_chunk": 0,
        "ssd_streaming": False,
        "ssd_streaming_cold": False,
        "ssd_cache_experts": 0,
        "ssd_cache_bytes": 0,
        "ssd_full_layers": None,
        "ssd_preload_experts": 0,
        "tp": None,
    }
    made = next(item for item in created if item.kind == "model").model
    assert made.kwargs["sampling"] == SamplingPolicy(temperature=0.0, top_k=0, top_p=0.8, min_p=0.0, seed=1)
    assert made.kwargs["max_tokens"] == 123
    assert made.kwargs["sampling_provider"]() == made.kwargs["sampling"]
    runtime = next(item for item in created if isinstance(item, Runtime))
    assert runtime.kwargs == {
        "store": None,
        "read_only": True,
        "system": "persistent rules",
        "interactive": False,
        "question_answerer": None,
        "request_limit": 100,
        "tool_profile": "auto",
        "context": None,
        "project_trusted": False,
        "before_identity_change": None,
        "after_identity_change": None,
    }
    assert [(turn.role, turn.content) for turn in cast("Any", runtime.loaded)] == [
        ("user", "earlier"),
        ("assistant", "answer"),
    ]
    run = next(item for item in created if getattr(item, "kind", None) == "run")
    assert run.runtime is runtime and run.prompt == "hello"
    assert runtime.closed
    assert next(item for item in created if getattr(item, "kind", None) == "engine").engine.exited
    kinds = [getattr(item, "kind", None) for item in created]
    assert kinds.index("trace-enter") < kinds.index("run") < kinds.index("trace-exit")
    assert kinds.index("trace-exit") < kinds.index("runtime-close") < kinds.index("engine-close")


def test_agent_cli_forwards_embedded_mtp_to_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ds4py.model as model_module
    import ds4py.noninteractive as noninteractive_module
    import ds4py.runtime as runtime_module

    created = []

    class Engine:
        info = SimpleNamespace(is_glm_dsa=False, model_id=0, is_mistral5=False)

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            created.append("engine-closed")

        def session(self) -> object:
            return SimpleNamespace(engine=self)

        def configure_sampling(self, **kwargs: Any) -> SamplingPolicy:
            return SamplingPolicy.for_engine(cast("Any", self.info), **kwargs)

    class Runtime:
        def __init__(self, model: Any, project_dir: Any, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def close(self) -> None:
            pass

    def open_fake(model: Any, **kwargs: Any) -> Any:
        created.append(SimpleNamespace(kind="open", kwargs=kwargs))
        return Engine()

    async def run_fake(runtime: Any, prompt: Any, **kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(ds4py, "open", open_fake)
    monkeypatch.setattr(model_module, "DS4Model", lambda session, **kwargs: SimpleNamespace(session=session))
    monkeypatch.setattr(runtime_module, "AgentRuntime", Runtime)
    monkeypatch.setattr(noninteractive_module, "run_noninteractive", run_fake)

    assert (
        cli.main(
            [
                "--non-interactive",
                "--prompt",
                "hello",
                "--model",
                "m.gguf",
                "--nothink",
                "--embedded-mtp",
            ]
        )
        == 0
    )
    opened = next(item for item in created if item.kind == "open")
    assert opened.kwargs["mtp"] is True


def test_agent_cli_forwards_memory_and_ssd_options_to_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ds4py.model as model_module
    import ds4py.noninteractive as noninteractive_module
    import ds4py.runtime as runtime_module

    created = []

    class Engine:
        info = SimpleNamespace(is_glm_dsa=False, model_id=0, is_mistral5=False)

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            created.append("engine-closed")

        def session(self) -> object:
            return SimpleNamespace(engine=self)

        def configure_sampling(self, **kwargs: Any) -> SamplingPolicy:
            return SamplingPolicy.for_engine(cast("Any", self.info), **kwargs)

    class Runtime:
        def __init__(self, model: Any, project_dir: Any, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def close(self) -> None:
            pass

    def open_fake(model: Any, **kwargs: Any) -> Any:
        created.append(SimpleNamespace(kind="open", kwargs=kwargs))
        return Engine()

    async def run_fake(runtime: Any, prompt: Any, **kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(ds4py, "open", open_fake)
    monkeypatch.setattr(model_module, "DS4Model", lambda session, **kwargs: SimpleNamespace(session=session))
    monkeypatch.setattr(runtime_module, "AgentRuntime", Runtime)
    monkeypatch.setattr(noninteractive_module, "run_noninteractive", run_fake)

    assert (
        cli.main(
            [
                "--non-interactive",
                "--prompt",
                "hello",
                "--model",
                "m.gguf",
                "--nothink",
                "--vision",
                "vision.gguf",
                "--prefill-chunk",
                "2048",
                "--ssd-streaming",
                "--ssd-streaming-cold",
                "--ssd-streaming-cache-experts",
                "4",
                "--ssd-streaming-cache-bytes",
                "1073741824",
                "--ssd-streaming-full-layers",
                "0",
                "--ssd-streaming-preload-experts",
                "6",
            ]
        )
        == 0
    )
    opened = next(item for item in created if item.kind == "open")
    assert opened.kwargs["vision_path"] == Path("vision.gguf")
    assert opened.kwargs["prefill_chunk"] == 2048
    assert opened.kwargs["ssd_streaming"] is True
    assert opened.kwargs["ssd_streaming_cold"] is True
    assert opened.kwargs["ssd_cache_experts"] == 4
    assert opened.kwargs["ssd_cache_bytes"] == 1073741824
    assert opened.kwargs["ssd_full_layers"] == 0
    assert opened.kwargs["ssd_preload_experts"] == 6


def test_agent_cli_interactive_constructs_and_runs_tui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ds4py.model as model_module
    import ds4py.runtime as runtime_module
    import ds4py.tui as tui_module

    created = []

    class Engine:
        info = SimpleNamespace(is_glm_dsa=False, model_id=0, is_mistral5=False)

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            created.append("engine-closed")

        def session(self) -> object:
            return object()

        def configure_sampling(self, **kwargs: Any) -> SamplingPolicy:
            return SamplingPolicy.for_engine(cast("Any", self.info), **kwargs)

    class Runtime:
        def __init__(self, model: Any, project_dir: Any, **kwargs: Any) -> None:
            self.kwargs = kwargs
            created.append(self)

        async def close(self) -> None:
            created.append("runtime-closed")

    class FakeTUI:
        def __init__(self, runtime: Any, *, configure_commands: Any = None) -> None:
            self.runtime = runtime
            created.append(self)

        async def run(self) -> int:
            created.append("tui-ran")
            return 0

    monkeypatch.setattr(ds4py, "open", lambda *args, **kwargs: Engine())
    monkeypatch.setattr(model_module, "DS4Model", lambda session, **kwargs: object())
    monkeypatch.setattr(runtime_module, "AgentRuntime", Runtime)
    monkeypatch.setattr(tui_module, "TUI", FakeTUI)

    assert cli.main([]) == 0
    runtime = next(item for item in created if isinstance(item, Runtime))
    tui = next(item for item in created if isinstance(item, FakeTUI))
    assert tui.runtime is runtime
    assert runtime.kwargs["interactive"] is True
    assert "yolo" not in runtime.kwargs
    assert "approval_answerer" not in runtime.kwargs
    assert callable(runtime.kwargs["question_answerer"])
    assert "tui-ran" in created
    assert created[-2:] == ["runtime-closed", "engine-closed"]


def test_agent_cli_rejects_removed_yolo_flag() -> None:
    from ds4py import agent_cli

    with pytest.raises(SystemExit):
        agent_cli.parser().parse_args(["--yolo"])


def test_agent_cli_question_answerer_returns_a_typed_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai_harness.ask_user import (
        AskUserRequest,
        AskUserResponse,
        Question,
        QuestionOption,
    )

    from ds4py import agent_cli

    request = AskUserRequest(
        questions=(
            Question(
                header="next",
                question="What next?",
                options=(QuestionOption(label="one"), QuestionOption(label="two")),
            ),
        )
    )
    monkeypatch.setattr(sys.stdin, "readline", lambda: "2\n")

    response = asyncio.run(agent_cli._question_answerer(request))

    assert isinstance(response, AskUserResponse)
    assert response.answers[0].header == "next"
    assert response.answers[0].selected == ("two",)


def test_run_tui_binds_questions_to_the_tui(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic_ai_harness import AskUser

    from ds4py import agent_cli

    questions = AskUser(answerer=None)
    runtime = SimpleNamespace(components=SimpleNamespace(components=[questions]))
    created = []

    class FakeTUI:
        def __init__(self, actual_runtime: Any, *, configure_commands: Any = None) -> None:
            assert actual_runtime is runtime
            created.append(self)

        async def ask(self, request: Any) -> Any:
            return request

        async def run(self, prompt: Any = None) -> int:
            return 0

    monkeypatch.setattr("ds4py.tui.TUI", FakeTUI)
    assert asyncio.run(agent_cli._run_tui(cast("Any", runtime), None)) == 0
    assert questions.answerer == created[0].ask


def test_raw_alias_and_core_commands_do_not_import_the_harness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import ds4py.raw as raw_module

    calls = []
    monkeypatch.setattr(raw_module, "command", lambda args: calls.append(args.command) or 0)
    monkeypatch.setattr(cli, "build_library", lambda *args, **kwargs: tmp_path / "libds4.so")
    monkeypatch.setattr(cli, "check_library", lambda lib: SimpleNamespace(manifest=None, error=None))
    monkeypatch.setattr(cli, "format_report", lambda report: "ABI ok")
    real_import = builtins.__import__

    def guarded_import(name: Any, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(("pydantic_ai", "pydantic_ai_harness")):
            raise AssertionError(f"core command imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert cli.main(["raw", "hello"]) == 0
    assert cli.main(["--raw", "hello"]) == 0
    assert cli.main(["build", "--src", str(tmp_path)]) == 0
    assert cli.main(["check"]) == 0
    assert calls == ["raw", "raw"]
    assert "ABI ok" in capsys.readouterr().out
