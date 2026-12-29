# Ordered Prompt Sequence Design

## Intent

Add `--prompt-sequence-file PATH` to the stock agent CLI so callers such as
Satyrn Evals can run ordered prompts in one conversation without reloading the
model or losing earlier exchanges. The base is `main` at `59b2be9`, including
PR #94's handling of repeated identical prompts.

## Goals

- Read a UTF-8 JSON list containing at least one prompt.
- Validate the complete file before opening the runtime or engine.
- Preserve every valid prompt exactly, including surrounding whitespace.
- Open one runtime and one session, then run each prompt in order.
- Print only model answers to stdout, in prompt order.
- Stop at the first nonzero prompt status, report its 1-based position on
  stderr, and return that status.
- Load `--prefix-file` once before the first prompt and keep `--trace` active
  for the whole sequence.
- Write one `run_start`/`run_end` pair for each prompt that runs.
- Preserve existing single-prompt and interactive behavior.

## Non-goals and anti-goals

- Pax prompt-sequence support is out of scope; `--ui pax` must refuse the
  option clearly.
- Session resume, parallel prompts, and sequence-file formats other than JSON
  are out of scope.
- The implementation must not open an engine per prompt, create a session per
  prompt, print diagnostics to stdout, or run later prompts after a failure.

## Constraints and validation

- `--prompt-sequence-file` requires `--non-interactive` and is mutually
  exclusive with `--prompt` and `--prompt-file`.
- The JSON value must be a nonempty list. Every item must be a string with at
  least one non-whitespace character and no NUL character.
- Read, UTF-8, and JSON syntax errors name the path. Invalid items name the
  path and their 1-based position. Large JSON numbers must still produce an
  item-position error rather than an integer-conversion error.
- Option misuse remains an argparse error with status 2. File validation
  failures use the existing top-level diagnostic path and return status 1.
- Each prompt continues through `run_noninteractive()`, preserving its output,
  error handling, interruption handling, and save behavior.

## Approaches

1. **Selected: extend `agent_cli.command()`.** The command already owns runtime
   composition, prefix loading, tracing, and cleanup. A sequence loop inside
   those contexts gives the required lifecycle without duplication.
2. **Rejected: keep a downstream stock-sequence wrapper.** Satyrn-agent PR #112
   proves the execution pattern, but its wrapper duplicates extension setup and
   cannot support prefix files or traces.
3. **Rejected: move sequencing into `run_noninteractive()`.** That helper owns
   one prompt's output and save semantics; JSON input and CLI option policy do
   not belong there.

## Implementation design

Add a private `_read_prompt_sequence(path: Path) -> tuple[str, ...]` helper in
`src/ds4py/agent_cli.py`, reusing the validation approach from satyrn-agent PR
#112. Add an asynchronous `_run_prompt_sequence()` helper that calls
`run_noninteractive()` in order and stops on the first nonzero result.

`command()` reads and validates the sequence before `open_runtime()`. It keeps
the existing prefix and trace contexts unchanged and selects the sequence loop
only when `args.prompt_sequence_file` is set. `main()` accepts the new option
in its noninteractive prompt check and rejects missing `--non-interactive` and
`--ui pax` before routing.

Add focused tests in `tests/agent/test_prompt_sequence.py`. Use a fake native
engine with the real runtime to prove one engine open, one saved session,
retained conversation history, and per-prompt run events. Include repeated
identical prompts to protect PR #94's message-key behavior. Document the option
in `README.md` and record a live dependent two-prompt run in the pull request.

## Builder discretion

The builder may choose local test fixture names and small refactoring details,
but must keep the public option, validation rules, lifecycle, output streams,
and exit behavior above unchanged.
