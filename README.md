# kt-claude-code

A [KohakuTerrarium](https://github.com/Kohaku-Lab/KohakuTerrarium) LLM backend
that runs each model step through **your own, already signed-in Claude Code**
(via the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview)).

It is also a small, complete example of a package-provided backend
(`llm_backends:` in `kohaku.yaml`).

## No login, by design

This package has **no login method of any kind**. It never reads, copies or
stores Claude credentials, never sets `CLAUDE_CONFIG_DIR`, and never calls the
Messages API itself. You sign in to Claude Code yourself:

```bash
claude auth login
```

Without a `claude` on your PATH, the error of a creature that is not signed in names
the CLI that came with the SDK. That bundled, unmodified CLI uses the same sign-in
either way. Besides
model steps, the package only reads the CLI's own `claude auth status` (for
`kt doctor`) and the model list the CLI reports when it starts (for the model
list below).

Use it for your own, personal work. Anthropic's terms apply to how you use
your plan; see [Legal and compliance](https://code.claude.com/docs/en/legal-and-compliance).

## Install

Requires KohakuTerrarium `>=2.2.0,<4.0.0` (`framework:` in `kohaku.yaml`). Version 0.3.0
targets the 2.2 module layout; earlier KohakuTerrarium releases need 0.2.x.

```bash
kt install @kt-claude-code      # from TerrariumMarket
# or: kt install https://github.com/Kohaku-Lab/kt-claude-code
kt doctor --llm claude-code/claude-code-sonnet --ping
```

`kt install` installs the `claude-agent-sdk` dependency into KohakuTerrarium's
environment. The SDK ships its own `claude` CLI.

## Use

Presets (all `claude-code/…`):

| Preset | Model |
|---|---|
| `claude-code-opus` / `-fable` / `-sonnet` / `-haiku` | Newest version of that family (CLI alias) |
| `claude-code-opus-5.5`, `-opus-5`, `-fable-5.1`, `-fable-5`, `-sonnet-5.5`, `-sonnet-5`, `-haiku-5.5` | That exact version |

Each preset has two variation groups:

| Group | Options | Default |
|---|---|---|
| `reasoning` | the effort levels the model supports (`low` … `max`) | `high` |
| `context` | `200k`, `400k`, `700k`, `1m` | `1m` |

`context` sets KT's own `max_context`, which decides when KT compacts the
conversation; the models' window is 1M either way. Example:
`claude-code/claude-code-opus-5.5@reasoning=max,context=400k`.

Pick a preset in Settings, with `/model`, or:

```yaml
# creature config.yaml
controller:
  llm: claude-code/claude-code-sonnet
  tool_format: native        # bracket / xml also work
```

Profile options:

| Field | Effect |
|---|---|
| `reasoning_effort` | Passed as the CLI `effort` (`low` … `max`). |
| `extra_body.thinking` | Thinking config; default `{type: adaptive, display: summarized}`. |
| `extra_body.cli_path` | Use another `claude` binary instead of the bundled one. |
| `extra_body.max_concurrency` | Parallel CLI processes (default 4). |
| `extra_body.keep_alive` | Seconds an idle CLI process waits for the next step of its conversation (default 300). `0` starts one process per step. |
| `extra_body.max_idle_sessions` | Idle CLI processes kept at once, oldest closed first (default 2). |

### Model list

In KohakuTerrarium 2.2.3 or later, the `claude-code` provider has a model
list in Settings (provider models / model discovery). The package fills it
from the CLI's start-up handshake: it starts the CLI in its working directory
and reads the models the CLI reports, with no model call. The list shows:

- the family aliases `opus`, `fable`, `sonnet`, `haiku` (the newest version
  of that family; named like "Opus (newest)"), then
- each exact version id the CLI lists, newest first (`claude-opus-5-5`, …).

Only Opus, Fable, Sonnet and Haiku at version 5 or later are listed, the same
models the shipped presets cover. Each model carries the effort levels the CLI
reports for it and a 1M context window. When the KohakuTerrarium build accepts
preset suggestions from a package, a new preset made from the list starts at
`reasoning_effort: high` (or the top level when `high` is not offered), with a
`reasoning` variation group over the reported levels and `context_window`
1M; a model that already has a preset copies that preset.

Starting the CLI takes a few seconds, so the list is kept for 10 minutes in
the KohakuTerrarium process, and requests at the same time share one start.
When the CLI is missing or not signed in, the list fails with that reason in
KohakuTerrarium's log. Earlier 2.2 releases have no model list and ignore the
`model_discovery` flag in `kohaku.yaml`.

## How it works

Each `chat()` step is stateless, which matches what KohakuTerrarium expects
(a step that continues a running process skips 1 and 2; see *Live
processes* below):

1. KT's history is brought into a Claude Code session file under a KT-owned
   working directory (see *Session files* below). Turns this backend produced
   are replayed from the
   entries the CLI saved for them (see *Prompt cache* below); other turns are
   converted (thinking dropped, tool ids made API-safe).
2. The CLI resumes it with the system prompt the conversation began with (see
   *A changed system prompt* below), no built-in tools and no
   user settings. KT's tools are offered through an in-process MCP server.
3. The model's text streams back; any tool calls are returned to KT and
   **deferred** by a `PreToolUse` hook, so the CLI never runs a tool. KT runs
   them (plugins, sandbox and permission gates included).
4. The result of a single tool call is sent back as the next step's input,
   answering the deferred call. Results of parallel calls go into the
   transcript instead, followed by a `(continue)` prompt, because the CLI
   defers a call only when it is alone: it answers the others itself with an
   error asking the model to repeat them. The package leaves those errors out
   of the transcript, so the model sees KT's result for every call. A call to a
   tool the step does not have goes the same way: the CLI refuses to resume it.
5. The prompt file is deleted when the process exits, the session file when
   KT closes the provider.

Because KT's history is the only state that matters between steps, edit /
regenerate / rewind / branch / compaction / resume all work unchanged.

### Live processes

Starting the CLI costs about a second of CPU and ~250 MB each time, and an
agent's tool loop runs many steps. So after a step the CLI process is not
closed: it is parked for `keep_alive` seconds. When the next step's history is
exactly what that process holds plus its own answer and one new user message
(a tool result, or the user's next message), only that message is sent to
it. A tool loop and the following turns then run on one process.

After a step with parallel tool calls the process is closed instead: it holds
the CLI's own errors for those calls and ignores later results for them. The
next step starts a fresh process, which still reads the prompt cache.

Anything else (an edited or regenerated turn, compaction, another model, a tool
the list does not have) also starts a fresh process as described above,
and the parked one is closed. A parked process that has died is replaced
transparently. `close()` (which KT calls when an agent stops) closes them;
they also exit on their own when Python exits.

### Images

An image goes to the CLI like text: once, in the message that holds it. Every
image is held to 2000 px a side (the API's limit once a request has more than
20 images) and 5 MB. A larger one is resized before it is sent, always to the
same bytes, so nothing the process already holds has to change later.

### Session files

A conversation has one session file in the CLI's project folder for as long as
its provider lives. The CLI saves each step to it. When a new process has to
take over, it resumes the same file, and the package writes only what differs
from KT's history, at the end of the file: usually nothing, after parallel
calls their results, after an edit whatever comes from the edited message on.

The whole conversation is written only when no file has its beginning:

- the first step of a conversation that already has a history (KT was
  restarted, the session was resumed or forked, the model was switched);
- compaction, or an edit of the very first message, when messages come after
  it;
- the file was removed or changed by someone else;
- the process before is still running on the file: an interrupted one that
  takes more than a second to exit, or one parked with a shorter tool list.

Files are removed when KT closes the provider. A provider keeps at most three
files besides those a process is using. After a crash, the package removes its
own files a day later and never touches any other file in that folder.

The process is the CLI as shipped with the SDK, started and driven through
the SDK's own `ClaudeSDKClient`; it keeps using your own sign-in.

The CLI is started with `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` and
`CLAUDE_CODE_DISABLE_TERMINAL_TITLE`, so it does not check for updates, send
telemetry or request a session title on every start.

### Prompt cache

The CLI caches the prompt up to the end of each request, so the next step
only reads that cache when it sends the same bytes again. The CLI adds its
own context to a session (environment, model, date, account context) and
keeps signed thinking, so a plain conversion never matches. After each step
the package reads back the entries the CLI saved and stores them on the
assistant message (`_kt_claude_code_turn`, kept in the KT session). Pictures
and long texts of the message that began the turn are not stored again: the
entries name them by their hash, and KT's own message supplies them. The next
step replays them exactly, as long as the turn and the prompt before it are
unchanged; an edited turn falls back to a plain conversion. With this, each
step after the first reads almost all of its prompt from the cache.

The CLI decides how long that cache lasts (an hour within a subscription's
included usage, else five minutes) and every answer tells it. Versions newer
than 0.4.10 pass it on (`cache_promise`), so that KohakuTerrarium 3.0 can
compact a long conversation while it is idle, shortly before the cache runs
out (Settings → Models → **Compact while idle**).

These stored entries include what the CLI added, such as the working
directory and the account context it shows the model.

### A changed system prompt

The system prompt and the tools stand at the start of every request, so a change
there would make the whole conversation uncached. The CLI also saves the prompt
in its session and prefers that one to the current. So a conversation keeps the
prompt and the tool list it began with, and the package tells the model what
changed in front of the next message, or behind the tool results of the step:
the sections (`## ` headings) that are new or say something else, the names of
those that ended, and the tools that are gone or back. Each change is told once.
What the model was told is stored with the turn, so it holds after a restart, an
edit or a fork.

The current prompt and tools become the new beginning when the cache is lost
anyway, or when the old text has to go:

- the turn the conversation began with is no longer in the history (compaction,
  an edit of the first message);
- another model;
- a tool the list does not have, or one whose description or parameters changed;
- the conversation was saved by a version before 0.4.6;
- a system prompt that replaces the former one: no line is left of the part
  before its first heading, as after `update_system_prompt(..., replace=True)`.

The CLI's own notes (working folder, model, date) need none of this: it adds a
new one at the end when they change.

KT's own (non-blocking) compaction is the only one that runs: it fires at
`max_context × threshold`. The CLI's own auto-compact is turned off
(`DISABLE_AUTO_COMPACT`), whatever your Claude Code settings say. Left on, it
starts at about 400k tokens, far below the 1M window: the CLI then replaces
the history with a summary before the step, which takes minutes on a long
conversation, loses the prompt cache, and happens again on every later step
because KT still sends its full history. If a CLI compacts anyway, the package
logs a warning and reports the pre-compaction prompt size.

### The working folder

The CLI adds a note "# Environment" to every conversation. The "Primary working
directory" in it is the folder the package runs the CLI in, not the one the
creature works in, and the Agent SDK has no option that changes or removes the
note. So the package ends every system prompt it sends with this text:

> The "Primary working directory" of the "# Environment" note belongs to the
> program that carries this conversation. It is not your working folder: your
> tools start in the one KohakuTerrarium gave them.

## Limits

- About 1 s of CLI start-up for a step that needs a fresh process, and ~1k
  extra prompt tokens the CLI adds.
- Each idle process holds ~250 MB until `keep_alive` runs out; lower
  `max_idle_sessions` (or set `keep_alive: 0`) on a tight machine.
- After parallel tool calls, the model reads a short `(continue)` behind the
  results: the CLI needs a prompt to go on.
- A step without tools has a different tool list, so it does not share the
  cache with steps that have tools.
- `temperature`, `top_p`, stop sequences and provider-native tools are not
  supported.
- The transcript file format is internal to the CLI. The SDK pins the CLI
  version; run the live tests (they check the cache too) before upgrading
  `claude-agent-sdk`.
- Showing cache reads in KT's token totals, and keeping the stored entries
  away from OpenAI-compatible providers after a model switch, need a
  KohakuTerrarium build that counts `cached_tokens` for Anthropic usage and
  strips every `_kt_*` message field.

## Core modules consumed

The package imports these `kohakuterrarium` modules directly; a core change to
any of them must be checked against `kt_claude_code`.

| Core module | Symbols | Used by |
|---|---|---|
| `llm.anthropic.format` | `KT_CONTENT_KEY`, `apply_delta`, `block_to_dict`, `merge_usage`, `normalise_started_block`, `ordered_blocks`, `tool_calls_from_blocks`, `prepare_messages` | `stream`, `transcript` |
| `llm.openai.sanitize` | `strip_surrogates` | `stream` |
| `llm.recovery.errors` | `ErrorClass`, `RetryPolicy`, `classify_openai_error`, `backoff_delay` | `errors`, `provider` |
| `llm.stream.replay` | `ReplayFilter` | `provider` |
| `llm.stream.segments` | `inject_anthropic_segments` | `stream` |
| `llm.base` | `BaseLLMProvider`, `ChatResponse`, `LLMConfig`, `NativeToolCall`, `OverflowRecoveryState`, `ToolSchema` | `provider`, `stream`, `options`, `tool_bridge` |
| `errors`, `utils.logging`, `utils.config_dir` | `LLMNotConfiguredError`, `get_logger`, `config_dir` | `errors`, `provider`, `workspace`, `discovery` |
| `llm.discovery` (2.2.3+, imported only when KT asks for the model list) | `DiscoveredModel` (its `preset` field when present) | `discovery` |

Registration goes through the `llm_backends:` and `llm_presets:` slots of
`kohaku.yaml` (loaded by `llm.profiles.backends` and `llm.profiles.resolve`;
the integration test installs the package and resolves every preset through
`resolve_controller_llm`). The backend entry sets `model_discovery: true`,
and `ClaudeCodeProvider.discover_models(backend)` answers KT's
`llm.discovery.discover_models`.

## Development

```bash
uv venv && uv pip install -e ../KohakuTerrarium -e ".[dev]"   # dev extra brings claude-agent-sdk
pytest                          # unit + integration (no network)
KT_CLAUDE_LIVE=1 pytest tests/live   # real CLI, uses a little of your plan
```

The presets in `kohaku.yaml` are generated from the model list the signed-in
CLI reports, read the same way as the model list above (`catalog.py`). Refresh them after a new model ships (or an SDK upgrade):

```bash
python scripts/sync_models.py           # rewrite llm_presets in kohaku.yaml
python scripts/sync_models.py --check   # exit 1 if it is out of date
```

## License

Apache-2.0. See [LICENSE](LICENSE).
