"""Opt-in native Pax acceptance with the configured model and library."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic_ai_pax.config.settings_store import SettingsStore

from ds4py.abi.manifest import Manifest, manifest_path

PROMPT = (
    "Use write_file to create pax-native.txt with exactly pax-native-ok, "
    "then use read_file to read it. Finish by replying with only the file contents."
)


def _stop_group(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()


@pytest.mark.live
def test_pax_native_tools_and_persistence(live_lib: Path, tmp_path: Path) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    home.mkdir()
    workspace.mkdir()
    pax_home = tmp_path / "pax-home"
    backend = Manifest.read(manifest_path(live_lib)).backend
    settings = SettingsStore(pax_home / "config" / "pydantic-ai-pax" / "config.db")
    settings.set_workspace_trust(workspace, trusted=True)
    env = os.environ.copy()
    env.update({"DS4_PAX_HOME": str(pax_home), "HOME": str(home)})
    command = [
        sys.executable,
        "-m",
        "ds4py",
        "--ui",
        "pax",
        "--non-interactive",
        "--model",
        os.environ["DS4_TEST_MODEL"],
        "--lib",
        str(live_lib),
        "--backend",
        backend,
        "--ctx",
        os.environ.get("DS4_TEST_CTX", "32768"),
        "--tokens",
        os.environ.get("DS4_TEST_TOKENS", "1024"),
        "--temp",
        "0",
        "--seed",
        "1",
        "--prompt",
        PROMPT,
    ]
    process = subprocess.Popen(
        command,
        cwd=workspace,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=int(os.environ.get("DS4_TEST_TIMEOUT", "900")))
    except subprocess.TimeoutExpired as error:
        _stop_group(process)
        pytest.fail(f"native Pax acceptance timed out:\n{error.stdout or ''}\n{error.stderr or ''}")

    (tmp_path / "pax.stdout").write_text(stdout)
    (tmp_path / "pax.stderr").write_text(stderr)
    assert process.returncode == 0, stdout + stderr
    assert "pax-native-ok" in stdout
    assert (workspace / "pax-native.txt").read_text() == "pax-native-ok"

    native_home = pax_home / "ds4-native"
    records = list((native_home / "sessions").glob("*/save.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["tokens"] > 0
    assert record["payload_bytes"] > 0
    assert (records[0].parent / "session.kv").stat().st_size > 0

    snapshot_path = records[0].parent / "steps" / record["run_id"] / "snapshots" / "0.json"
    snapshot = json.loads(snapshot_path.read_text())
    assert snapshot["state"] == "complete"
    parts = [part for message in snapshot["messages"] for part in message["parts"]]
    calls = {part["tool_call_id"]: part["tool_name"] for part in parts if part["part_kind"] == "tool-call"}
    returns = {part["tool_call_id"] for part in parts if part["part_kind"] == "tool-return"}
    selected = {call_id for call_id, name in calls.items() if name in {"write_file", "read_file"}}
    assert {calls[call_id] for call_id in selected} == {"write_file", "read_file"}
    assert selected <= returns
