# Pax agent extension design

Date: 2026-12-16
Issue: #58
Status: Approach selected. Design pending approval

## Intent

Let downstream agent commands use their existing `AgentExtension` with `--ui pax`.
Pax must compose the same custom native session, configuration, and identity hooks as the stock frontend.
The change must keep ds4-py independent of Satyrn.

A downstream extension is a Python adapter that customizes the agent command.
The Pax frontend runs in a child process, so the child must reconstruct that adapter.
The parent cannot transfer live Python objects or a native session to the child.

## Goals

- Accept an extension in `agent_cli.main(..., extension=...)` when `--ui pax` is active.
- Resolve downstream configuration from the original invocation and project directory.
- Construct the downstream native session in the Pax child through `open_session()`.
- Pass extension configuration and identity hooks to `compose_runtime()`.
- Run identity hooks for startup, new, cleared, resumed, restored, and foreground-forked Pax conversations.
- Let a downstream extension add Pax commands and status segments.
- Test composition through the real launcher and plugin child process.
- Preserve extension-free Pax, extension-free stock, and downstream stock behavior.
- Document the downstream contract and its remaining limits.

## Non-goals and anti-goals

- Do not add Satyrn names, configuration, or behavior to ds4-py.
- Do not make Pax the default frontend.
- Do not replace the launcher, isolated Pax home, or packaged `DS4Plugin` declaration.
- Do not serialize native sessions, extension instances, or arbitrary Python objects.
- Do not move native engine work into the parent process.
- Do not add an interprocess proxy for model calls or extension hooks.
- Do not change the existing Pax option restrictions or single-session limits.
- Do not require stock-only extensions to implement a Pax hook.
- Do not claim live native inference evidence from fake-engine integration tests.

## Constraints

- Keep the devenv and uv workflow canonical.
- Keep Pax, Harness, and Pydantic AI at their existing pinned versions.
- Keep `AgentExtension.resolve_extension_config()` and `open_session()` unchanged.
- Reuse `compose_runtime()` and `AgentRuntime.adopt_host_conversation()`.
- Keep test-only fake-native injection outside production modules.
- Preserve the fixed `ds4py.pax_plugin:DS4Plugin` factory in Pax configuration.
- Keep the original invocation out of persistent Pax configuration.
- Require a downstream Pax extension class to support import without constructor arguments.

## Approaches

### Importable class and invocation handoff, selected

The parent derives an importable `module:Class` name from the extension instance.
The launcher passes that name and the original argument list to the child through environment values.
The child imports the class and constructs it without arguments.
It then parses the original arguments with the extension parser and resolves the extension configuration.

This approach reuses the existing extension interface and runtime composition.
It also avoids a serialization contract for opaque extension configuration objects.
The environment handoff does not add invocation data to the Pax database.

The approach has two limits.
An extension that exists only in memory cannot cross the process seam.
A direct internal `ds4py.pax_entrypoint` launch cannot reconstruct a downstream extension without the launcher environment.

### Serialized extension configuration, rejected

The parent would resolve configuration and encode it into `DS4Settings` for the child.
This would require encoding and decoding methods for currently opaque configuration values.
It can also store sensitive values in persistent Pax configuration.
The extra interface and persistence cost do not provide enough benefit.

### Downstream-owned Pax plugin, rejected

The launcher would accept a downstream plugin factory instead of `DS4Plugin`.
Each downstream would then need to reproduce or subclass runtime composition and lifecycle behavior.
This would weaken the shared contract and increase the cost of future Pax changes.

## Process handoff

The launcher uses these internal environment values:

- `DS4_PAX_EXTENSION_FACTORY` contains the extension class name in `module:Class` form.
- `DS4_PAX_EXTENSION_ARGV` contains the original argument list as a JSON array of strings.

`agent_cli.main()` passes its original `argv` list to the Pax launcher.
The launcher validates that the extension class is top-level and importable before it starts the child.
Local classes, nested classes, and classes from `__main__` produce a clear `Ds4pyError`.
The error must explain that Pax needs a top-level importable class with a no-argument constructor.

For an extension launch, the child environment replaces both handoff values.
For an extension-free launch, the launcher removes both values from the child environment.
This prevents a stale parent environment from changing plain `ds4py --ui pax` behavior.

The child requires both values when `DS4_PAX_EXTENSION_FACTORY` is present.
A missing or malformed handoff raises an explicit error.
The plugin must never fall back to the default extension after a downstream handoff fails.

The launcher keeps the existing process arguments, signal handling, isolated home, and option validation.
`DS4Settings` and the stored plugin declaration remain unchanged.

## Child composition

A private Pax composition helper imports the extension class and constructs one instance.
It imports `agent_cli` lazily and calls `parser(extension).parse_args(original_argv)`.
It then calls `extension.resolve_extension_config(args, project_dir)` exactly once in the child.

The helper builds `EngineOpenOptions` from `DS4Settings` as it does today.
It calls `compose_runtime()` with these additional values:

- The reconstructed extension.
- The resolved extension configuration.
- `extension.before_identity_change` as the before hook.
- `extension.after_identity_change` as the after hook.

The extension therefore opens its configured session in the process that owns the Pax model.
Its wrapper and controller remain available to its command and identity hooks.
The existing `ConfiguredSession` cleanup remains tied to the runtime lifetime.

For plain Pax, the helper passes no extension or identity hooks, as it does today.
Stock CLI dispatch remains unchanged and resolves extension configuration in the parent.

## Identity lifecycle

The plugin already routes `SessionStart` and `ConversationChanged` through `adopt_host_conversation()`.
That runtime method covers new, cleared, resumed, and foreground-forked host conversations.
Its fresh-render path and native-record restore path both run configured identity hooks.

The implementation must pass the extension hooks into this existing path.
It must not add a second identity lifecycle in the plugin.
An unchanged conversation adoption can return without an identity change and does not require duplicate hooks.

Tests must cover a new conversation, a cleared conversation, a resumed native record, and a foreground fork.
Each test must record the order of before and after hooks around the host identity change.

## Pax commands and status

`agent_composition.py` gains two public types:

```python
@dataclass(frozen=True)
class PaxContributions:
    commands: Sequence[Command] = ()
    status_segments: Sequence[StatusSegment] = ()


@runtime_checkable
class PaxAgentExtension(Protocol):
    def configure_pax(
        self,
        host: PluginHost,
        runtime: AgentRuntime,
    ) -> PaxContributions: ...
```

The Pax-only imports remain under `TYPE_CHECKING` in the core composition module.
The stock frontend does not import Pax through this contract.
`AgentExtension` and `DefaultAgentExtension` remain unchanged.

During plugin initialization, the plugin checks for `PaxAgentExtension`.
If the reconstructed extension implements it, the plugin calls `configure_pax()` once with its host and runtime.
Otherwise, the plugin uses empty contributions.

`DS4Plugin.get_commands()` appends contributed commands to the existing native commands.
A contributed command must not replace `/compact`, `/context`, `/engine`, or `/interrupt`.
A duplicate command name raises `UserError` instead of selecting one command silently.
`DS4Plugin.get_status_segments()` appends contributed status segments to the native ds4 segment.

Command closures and status callables read the same runtime and host as the native adapters.
Plugin reload constructs a new extension and new contributions with the new runtime.

## Failure behavior

An invalid class handoff fails before the child starts when the parent can detect it.
Import, construction, argument parsing, and configuration failures inside the child remain visible to the user.
No failure can silently select the default engine.

If extension composition fails, `compose_runtime()` retains its current cleanup behavior.
If a Pax contribution hook fails, plugin construction fails and the native engine closer runs.
Duplicate command detection also fails visibly rather than changing an existing command.

## Maintained evidence

Add focused launcher tests for the factory and JSON argument handoff.
Cover replacement of stale environment values and their removal for plain Pax.
Retain the existing tests for option restrictions, isolated state, prompts, signals, and exit statuses.

Add plugin tests with a downstream-style extension and fake native engine.
Prove that project configuration and downstream CLI values reach `resolve_extension_config()`.
Prove that `open_session()` supplies the custom session and sampling policy.
Record identity hooks across the existing real Pax conversation operations.
Prove that contributed commands and status segments coexist with native ones.
Cover duplicate command rejection and stock-only extension compatibility.

Add one maintained child-process integration test through `agent_cli.main(..., extension=...)` and the real Pax entrypoint.
Use an importable test extension and test-only fake-native injection in the child.
Assert the resolved project value, custom session construction, command and status registration, identity events, and process result.
This test must not replace the real launcher with an in-process plugin call.

Run the focused agent and Pax tests after each behavior change.
Run the complete static gate and portable suite before delivery.
No live model run is required because the change does not alter native inference or replay code.

## Documentation

Update the experimental Pax section in `README.md` with downstream extension support.
Document the no-argument importable class requirement and the internal-entrypoint limit.
State that stock-only extensions need no Pax hook.
Show the optional `configure_pax()` contract for commands and status segments.
Retain the existing experimental, single-session, and disabled-feature limits.

## Delivery

Implement the approved plan on `feat/pax-agent-extensions` in `.worktrees/pax-agent-extensions`.
Use test-driven development for runtime behavior and maintain focused commits.
Run the author-side `pr-review-loop` before human review.
Push the branch and open a pull request that closes #58 after all required checks pass.
