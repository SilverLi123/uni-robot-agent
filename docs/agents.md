# Agent integration

Experimental OpenCode and Gemini CLI adapters are described in
[External CLI backends](external-cli-backends.md), including Qwen conversion,
runtime requirements, tool identity and outstanding live validation.

The optional [Antigravity SDK backend](antigravity.md) uses the same executor and
Qwen gateway with its own lifecycle and pinned GenerateContent dialect.
The `--agent agy_cli` backend runs an external logged-in `agy` CLI process directly
over the harness's authenticated HTTP MCP server without requiring a separate model
gateway.

`uni_robot_agent/agents/` owns agent-specific configuration, SDK lifecycle,
tool dispatch, event interpretation and native artifact export. `session.py`
invokes a registered agent without switching on its name. Robot tools and
resource scheduling remain in `tools/` and `execution/`.

## Codex calculation interpreter

`--agent-python /path/to/compute-venv/bin/python` (Python API:
`AgentConfig(agent_python=...)`) prepends that interpreter's directory to the
Codex built-in shell PATH. Use an environment containing both `python` and
`python3` and the calculation libraries the agent needs. The executable is
validated before startup and its absolute path is recorded in resolved config;
venv symlinks are preserved. This option does not select the uni-robot-agent, simulator,
or perception-service interpreter and does not install packages.

When set, Codex login shells, shell profiles and environment snapshots are
disabled so they cannot restore another Python PATH. An explicit `login=true`
tool call is rejected; omitted or false login uses a non-login shell. Explicit
absolute interpreter paths or commands that change PATH can still bypass this
selection. Without the option, existing SDK environment behavior is unchanged.
This setting requires the Codex backend; Claude Code rejects it.

## Local computation cancellation

Every tool profile, including Clean and Code as Policy, receives the shared
`runtime/process_control.md` guidance. Cancel local calculations through their
exact terminal session/job handle, or a recorded PID verified to belong to that
calculation. Broad process-name matches and signals to shared process groups,
harness services or other tasks are prohibited. Cancelling a calculation does
not establish that already-submitted robot actions stopped.

This is model guidance, not operating-system process isolation. It does not
change native shell availability, SDK sandbox settings or process permissions.
Deployments sharing a host must enforce their required process boundary in the
launcher or container configuration; a working directory is not such a boundary.

## Adding an agent

1. Add a package under `agents/<name>/` with `__init__.py`.
2. Declare `model_protocol` (`responses`, `messages` or `gemini`) on the agent configuration
   and implement the synchronous, single-task contract in `agents/contracts.py`. An SDK may
   use an event loop internally; it must finish cleanup before `run` returns.
3. Add its lazy import path to `agents/registry.py`. SDK imports belong in
   the run path, so configuration validation remains offline.
4. Add lifecycle and protocol tests. New SDK dependencies require a dependency
   declaration; new upstream vendor conversions are separate provider work.

Configuration methods are `add_cli_arguments`, `resolve_defaults`,
`validate_config`, and `config_options`. Shared model transport flags are
registered by `agents/runtime.py`. Use distinct names for SDK-only options;
reject unsupported settings before connecting to robot or model services.

`model_runtime(profile, event_bus)` returns a `ModelRuntime` containing:

- `trace_directory`: the agent's native model record directory;
- `adapter`: the upstream URL and request/response codec;
- `protocol`: request matching, generation controls, context preparation,
  complete-response error detection, usage extraction and error encoding;
- `binding`: request identity and response prepare/delivery/revocation hooks;
- `finalize_records`: diagnosis/export of immutable model records.

Standard protocols live in `provider/protocols/`. An agent can provide a
private protocol implementation from its own package using the same methods.
The gateway does not need another agent-name branch. A protocol conversion
must explicitly support both its input and upstream wire formats.

`run` receives the assembled `Prompt`, executor, event bus, budgets, output
directory and model endpoint. Tool execution must go through that executor.
The provider may register proposed calls, but must never execute them in
addition to SDK tool callbacks. `cancel` requests termination; `close` must
report unfinished cleanup. `finalize_without_provider` handles runs without
model recording. The environment remains authoritative for task success.

## Codex compatibility

The Codex plugin configures SDK options and prompt modes, runs its synchronous
worker, and translates SDK events and results. Native provider records use
`codex_responses/`; validated SFT exports use `train.jsonl`.

Provider names and registration are documented in [Model providers](providers.md).
Agent configuration declares `model_protocol`; profile selection and validation
use the common registry rather than vendor branches in the planner.
Context selection precedes adapter
encoding. DeepSeek Files preparation remains scoped to the model client.
Complete responses are buffered before retry/delivery; tool batches commit
only after the final response send, and failed delivery revokes them.

## Claude Code

Select `--agent claude_code --model <provider-model>` and supply
`--provider-url <native-messages-api-root>`. `ANTHROPIC_BASE_URL` is a fallback
when no uni-robot-agent provider URL is configured. The URL may end in `/v1`.
Credentials come from the configured uni-robot-agent API key, `ANTHROPIC_AUTH_TOKEN`,
or the SDK's `ANTHROPIC_API_KEY`; keep them outside command arguments and Git.

Claude runs through the uni-robot-agent gateway using native Anthropic Messages.
Use `--provider-profile passthrough.messages` or `aliyun.messages`; Responses-to-Chat adapters are not Messages
adapters. Shared provider timeout/retry flags apply. The SDK retry count is
set to zero so uni-robot-agent owns full-exchange retries.

The SDK receives the robot system prompt and user input separately. Native file,
shell and Agent tools are enabled alongside the robot MCP tools. Hooks approve
native tools automatically, including access outside the working directory, and
the SDK sandbox is disabled. The MCP allowed-tools list is not a filesystem
boundary. Ambient MCP configuration, settings and SDK skill discovery are disabled;
robot skills remain available through the harness tools. Claude state is isolated
under the run's `.claude/` directory.
The SDK JSON buffer remains 64 MiB for large image tool results. Claude Code
may itself transform images before its subsequent model request; the gateway
records those actual requests.

`--claude-effort` configures the SDK effort. `--claude-max-budget-usd` optionally
sets a cost ceiling. Codex-specific
MCP controls and non-`none` `--reasoning-effort` are rejected for Claude.
`--no-model-parallel-tool-calls` maps to native `disable_parallel_tool_use`.

The model binding records tool-use IDs and batch order. A pre-tool hook carries
that exact ID to MCP outside the model-visible schema. Calls wait for response
delivery and the previous call's executor acknowledgement. Background jobs
can overlap under the common resource scheduler; immediate calls retain their
waiting semantics. Duplicate, revoked or unidentified callbacks cannot execute.
Cancelling the SDK waiter does not claim that a running robot action stopped.

The bridge isolates one private dependency in `sdk_compat.py`: the server
builder from the pinned `claude-agent-sdk==0.2.165`. It supports the SDK's MCP
1.x/2.x transport boundary while allowing removal of hook metadata before
schema validation. Revalidate this boundary on SDK upgrades.

Claude success requires an actual successful `finish` result and normal SDK
termination. Plain text, a proposed finish, or an SDK error is insufficient.
Records use `claude_messages/`. Native requests/responses and usage are retained;
provider-faithful SFT export is explicitly unsupported. The Messages
implementation supports only `identity` context policy and single-run SDK
sessions. Each TUI accepts one task; start another TUI for a new task.

Validate SDK changes against the pinned Claude CLI and a local scripted Messages
provider, including large image round trips, multiple tool calls, finish, retries
and cancellation. These checks can run without a commercial model or robot.

## Antigravity CLI (`agy_cli`)

Select `--agent agy_cli --model <agy-model-id>` (for example `gemini-4-neon-medium`
or any model listed by `agy models`) to run a locally authenticated external `agy`
CLI process directly against the harness's `HttpMcpServer` and shared executor,
without configuring `--provider-url` or a separate provider API key.

- **Options**: `--agy-binary` (default `agy`), `--agy-print-timeout-s` (0 inherits
  `--episode-timeout-s`), and `--agy-effort` (`low|medium|high|xhigh|max`).
  `--provider-url`, `--provider-profile`, non-`identity` context policies, and
  `code_as_policy` are rejected at config validation time.
- **MCP lifecycle**: Each run starts an authenticated loopback `HttpMcpServer`
  (`NO_PROXY` enforces local bypass while preserving outbound proxies for `agy`),
  registers a unique temporary server (`ura_<id>`) under a local file lock, and
  removes it in `finally`/`close()`.
- **Events & Dashboard**: MCP calls and results publish directly to `EventBus`;
  the adapter streams `agy --output-format stream-json` into `agy_cli/stream.jsonl`
  and incrementally mirrors reasoning summaries from the AGY conversation
  transcript into `ReasoningSummary` events for the live Web Dashboard.
- **Completion**: Agent success requires an actual accepted `finish` call
  (`submitted: true`), normal process exit, and clean teardown. Official task
  success remains owned by the environment service.

## Program-driven control

Both adapters accept the optional `CodePolicyContext` supplied by Session in
`code_as_policy` mode. Native processes inherit its cwd/environment. The direct
MCP tool list exposes registered skill listing and reading; robot observations,
actions and completion remain in programs. Cancellation revokes new calls through
either entry, and completion
requires its executed finish receipt plus normal SDK termination. See
[Code as Policy](code-as-policy.md) for the program API and lifecycle.
