# Ordered Prompt Sequences Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a stock-agent CLI option that validates a JSON prompt list and runs it in order through one runtime, session, prefix setup, and trace.

**Architecture:** Keep file validation and sequence orchestration in `src/ds4py/agent_cli.py`. Reuse `run_noninteractive()` for each prompt so its output, error, interruption, and save behavior remains unchanged, and keep the loop inside the existing `command()` runtime/prefix/trace contexts.

**Tech Stack:** Python 3.14, argparse, asyncio, JSON, pytest, the existing fake native engine and real `AgentRuntime`.

**Spec:** `docs/specs/2026-12-29-prompt-sequence-design.md`

## Global Constraints

- Base the branch on `59b2be9`, which includes PR #94 for repeated identical prompts.
- The file is UTF-8 JSON containing a nonempty list of non-whitespace strings without NUL characters.
- Validate the whole file before the runtime opens; preserve valid prompt strings unchanged.
- Bad items report the path and 1-based position. Option misuse exits 2; file and runtime failures use existing CLI status conventions.
- `--prompt-sequence-file` requires `--non-interactive`, excludes `--prompt` and `--prompt-file`, and is refused by `--ui pax`.
- Stop at the first nonzero prompt status and return that exact status. stdout contains only answers.
- Load the prefix once, trace the whole sequence, and preserve single-prompt and interactive behavior.
- Enter devenv for project commands and use the locked `uv` environment.

## Review Focus

- Huge JSON numbers can trigger Python's integer-digit limit; Task 1 pins a 4301-digit item to the required item-position diagnostic.
- Missing files, malformed JSON, and invalid UTF-8 must fail before engine creation; Tasks 1 and 2 pin path-bearing errors and the no-open guarantee.
- Whitespace-only and NUL-containing prompts must be rejected while valid surrounding whitespace survives; Task 1 pins both sides.
- A run or save failure can return a nonzero status after producing output; Task 2 pins immediate stopping and exact status propagation through the shared helper.
- Repeated identical prompts must retain distinct message keys and both exchanges; Task 2 runs the real runtime with PR #94's behavior as a regression case.

---

### Task 1: Prompt Sequence File Validation

**Files:**
- Modify: `src/ds4py/agent_cli.py`
- Create: `tests/agent/test_prompt_sequence.py`

**Interfaces:**
- Consumes: `pathlib.Path`, `json.loads`, and `Ds4pyError`.
- Produces: `_read_prompt_sequence(path: Path) -> tuple[str, ...]`, returning validated prompts without modifying them.

- [x] **Step 1: Write failing validation tests**

Add `test_read_prompt_sequence_preserves_whitespace`, asserting that a file containing `["  first \\n", "\\tsecond  "]` returns exactly those two strings.

Add parameterized `test_read_prompt_sequence_rejects_invalid_content` cases for:

- `[]` and `{}`: nonempty-list error naming the path.
- `["ok", ""]`, `["ok", " \\n\\t"]`, `["ok", 3]`, and `["ok", true]`: item 2 nonempty-string error naming the path.
- A 4301-digit JSON integer at item 2: the same item-position error, not an integer conversion error.
- `["ok", "bad\\u0000prompt"]`: item 2 NUL error naming the path.
- Malformed JSON: read/parse error naming the path.

Add `test_read_prompt_sequence_reports_file_and_utf8_errors` for a missing path and bytes `b'["ok", "' + bytes([0xFF]) + b'"]'`; both diagnostics must name the path.

- [x] **Step 2: Run the tests and verify they fail**

Run:

```bash
devenv shell -- bash -lc 'uv run --frozen --extra agent pytest tests/agent/test_prompt_sequence.py -q'
```

Expected: collection fails because `ds4py.agent_cli._read_prompt_sequence` does not exist.

- [x] **Step 3: Implement complete-file validation**

In `src/ds4py/agent_cli.py`, add `json` as a standard-library import and implement:

```python
def _read_prompt_sequence(path: Path) -> tuple[str, ...]:
```

Use `path.read_text(encoding="utf-8")` and `json.loads`. Supply a `parse_int` callback returning `None` so arbitrarily large JSON numbers reach item validation. Wrap `OSError`, `UnicodeError`, and `json.JSONDecodeError` in `Ds4pyError` with `Cannot read prompt sequence {path}: ...`.

Reject a non-list or empty list with a path-bearing nonempty-list message. Iterate the whole list before returning; reject non-strings and whitespace-only strings with their 1-based positions, then reject NUL-containing strings with their positions. Return a tuple of the original strings.

- [x] **Step 4: Run the validation tests and verify they pass**

Run the Task 1 test command. Expected: all validation tests pass.

- [x] **Step 5: Commit the validation unit**

```bash
git add src/ds4py/agent_cli.py tests/agent/test_prompt_sequence.py
git commit -m "feat(cli): validate prompt sequence files"
```

### Task 2: CLI Execution, Lifecycle, and Real-Runtime Persistence

**Files:**
- Modify: `src/ds4py/agent_cli.py`
- Modify: `tests/agent/test_prompt_sequence.py`

**Interfaces:**
- Consumes: `_read_prompt_sequence(path: Path) -> tuple[str, ...]`, `open_runtime()`, `run_noninteractive()`, and the existing `AgentExtension` composition path.
- Produces: parser option `--prompt-sequence-file PATH` and `_run_prompt_sequence(runtime: AgentRuntime, prompts: Sequence[str], *, program: str) -> int`.

- [x] **Step 1: Write failing option and execution tests**

Add parameterized `test_prompt_sequence_rejects_invalid_option_combinations` for:

- Sequence without `--non-interactive`: status 2 and `requires --non-interactive`.
- Sequence with `--prompt` or `--prompt-file`: status 2 and mutual-exclusion diagnostic.
- Sequence with `--ui pax --non-interactive`: status 2, `not supported with --ui pax`, and no Pax launch.

Update the existing noninteractive-no-prompt expectation through a new assertion in this module: status 2 and `--non-interactive requires --prompt, --prompt-file, or --prompt-sequence-file`.

Add `test_prompt_sequence_stops_at_first_failure`. Use a three-item file, a fake `open_runtime()` context, and a fake `run_noninteractive()` that prints `first answer` for `first`, then returns 0 for `first`, 130 for `second`, and 0 for `third`. Assert status 130, one runtime open, calls only for `first` and `second`, stdout exactly `first answer\n`, and stderr exactly `ds4py: prompt 2 of 3 failed\n`.

Add `test_prompt_sequence_validation_precedes_runtime_open` using a valid first item and invalid second item. Make `open_runtime()` raise if entered; assert status 1, no open, and the path/item-2 diagnostic.

Add `test_prompt_sequence_loads_prefix_once_and_traces_all_prompts`. Record composition events with the existing fake-runtime style from `test_noninteractive.py`; provide both `--prefix-file` and `--trace`. Assert one prefix load before `trace-enter`, both prompt runs between `trace-enter` and `trace-exit`, and runtime/engine close after tracing.

- [x] **Step 2: Write the failing real-runtime regression test**

Add parameterized `test_prompt_sequence_runs_one_real_runtime_and_session`, with prompt pairs `("first", "second")` and `("repeat", "repeat")`.

Use `fake_engine(script=scripted_rounds("one", "two"))`, a counted `ds4py.open` replacement, `DS4PY_HOME` under `tmp_path`, and the real `agent_cli.main()`/`AgentRuntime` path. Assert:

- Return status 0 and stdout exactly `one\ntwo\n`.
- Exactly one engine open and one saved session directory.
- Two `run_start` and two `run_end` records in that session's `events.jsonl`.
- The final step snapshot's string contents are the first prompt, `one`, second prompt, and `two`, proving the second request retained the first exchange and repeated prompts keep both exchanges.

- [x] **Step 3: Run the new tests and verify they fail**

Run:

```bash
devenv shell -- bash -lc 'uv run --frozen --extra agent pytest tests/agent/test_prompt_sequence.py -q'
```

Expected: validation tests still pass; new tests fail at argparse because `--prompt-sequence-file` is unrecognized.

- [x] **Step 4: Wire parser guards and sequence execution**

In `parser()`, add `prompts.add_argument("--prompt-sequence-file", type=Path)` to the existing prompt mutual-exclusion group.

In `main()`, before Pax routing:

- If a sequence is present with `--ui pax`, call `arg_parser.error("--prompt-sequence-file is not supported with --ui pax")`.
- If a sequence is present without `--non-interactive`, call `arg_parser.error("--prompt-sequence-file requires --non-interactive")`.
- Accept the sequence in the existing noninteractive prompt-presence check and use the three-option diagnostic specified by the tests.

Add:

```python
async def _run_prompt_sequence(
    runtime: AgentRuntime,
    prompts: Sequence[str],
    *,
    program: str,
) -> int:
```

Import `Sequence` under `TYPE_CHECKING` and quote the runtime annotation if needed. Await `run_noninteractive()` for each prompt. On the first nonzero code, print `{program}: prompt {index} of {len(prompts)} failed` to stderr and return that code; otherwise return 0.

In `command()`, read the sequence into `tuple[str, ...] | None` before `open_runtime()`. Keep single-prompt decoding unchanged. Inside the existing trace context and noninteractive branch, call `_run_prompt_sequence()` when a sequence was supplied; otherwise keep the current single `asyncio.run(run_noninteractive(...))` call. Do not alter interactive routing.

- [x] **Step 5: Run focused tests and verify they pass**

Run the Task 2 test command plus the existing noninteractive and composition tests:

```bash
devenv shell -- bash -lc 'uv run --frozen --extra agent pytest tests/agent/test_prompt_sequence.py tests/agent/test_noninteractive.py tests/agent/test_agent_composition.py -q'
```

Expected: all tests pass, including both real-runtime prompt pairs.

- [x] **Step 6: Commit the CLI feature and regression coverage**

```bash
git add src/ds4py/agent_cli.py tests/agent/test_prompt_sequence.py
git commit -m "feat(cli): run ordered prompt sequences"
```

### Task 3: Documentation, Live Evidence, and Delivery

**Files:**
- Modify: `README.md`
- Modify: `docs/plans/2026-12-29-prompt-sequences.md` only to check off completed steps
- Review: `docs/specs/2026-12-29-prompt-sequence-design.md`

**Interfaces:**
- Consumes: the completed `ds4py --non-interactive --prompt-sequence-file PATH` CLI.
- Produces: user documentation, live dependent-prompt evidence, required check results, a pushed branch, and a reviewed pull request.

- [x] **Step 1: Document the option**

In the README's agent examples, add a UTF-8 JSON example containing two prompts and a command using `--non-interactive --prompt-sequence-file prompts.json`. State that prompts share one runtime/session, run in order, preserve whitespace, stop at the first failure, and that `--prefix-file` loads once while `--trace` covers the sequence. State the mutual exclusions and Pax refusal briefly.

Do not add a documentation-text test; the Testing Value Gate excludes static documentation assertions. Verify the example through the live run below.

- [ ] **Step 2: Run and record dependent live evidence**

With the project's native model available through `DS4_TEST_MODEL`, create a temporary JSON file equivalent to:

```json
[
  "Remember the code word SATYRN-96. Reply with only OK.",
  "What code word did I ask you to remember? Reply with only the code word."
]
```

Run:

```bash
devenv shell -- bash -lc 'uv run --frozen --extra agent ds4py --non-interactive --prompt-sequence-file /tmp/ds4py-prompt-sequence.json --model "$DS4_TEST_MODEL" --nothink'
```

Expected: exit 0, first answer `OK`, and second answer containing `SATYRN-96`. Save the exact command, status, stdout, and any stderr for the PR body. If no live model is available, report the blocker instead of claiming this criterion is met.

- [x] **Step 3: Run the complete required verification**

Run:

```bash
devenv shell -- bash -lc 'uv run --frozen --extra agent prek run --all-files --show-diff-on-failure'
devenv shell -- bash -lc 'uv run --frozen --extra agent pytest -m "not build and not live" -q'
```

Expected: the complete static gate passes and the portable suite has no failures. Packaging and CI checks are not required because this branch changes neither.

- [x] **Step 4: Commit documentation and plan evidence**

Review `git status` and `git diff`, stage only the README and completed plan checkboxes, then commit:

```bash
git add README.md docs/plans/2026-12-29-prompt-sequences.md
git commit -m "docs(cli): document prompt sequences"
```

- [ ] **Step 5: Push, open the PR, and complete the review loop**

Push `feat/prompt-sequences` to `origin` and open a GitHub PR for issue #96. Include the implementation summary, full check results, live command/output, and a note that the branch includes PR #94. Run the required `pr-review-loop` skill before requesting human review, address in-scope findings, rerun affected checks, and ensure the PR's **Evidence head** matches its final head commit.
