# oxagen-stella-agent

An agent ran a shell command nobody approved, and the run left no record of it. Oxagen can check each tool call before it runs and record each step afterward, but only for an agent that asks Oxagen at every step.

This repo is example code that makes the Stella coding agent ask. It starts Stella as a custom agent under Oxagen and wires Stella's hooks to `oxagen hook`. Copy it to wrap a coding agent of your own.

## What this does

Oxagen starts `oxagen-stella-agent run`. That command starts `stella run` and gives Stella a settings file that registers a hook shim for seven events. The hook shim is a small command that Stella runs once for each event. The shim asks `oxagen hook` and passes Oxagen's answer back to Stella.

```text
Oxagen
  |  starts
  v
oxagen-stella-agent run
  |  starts, with a settings file that names the hook shim
  v
stella run --output-format stream-json
  |  runs the hook once per event
  v
oxagen-stella-agent hook      (the hook shim)
  |  runs the command in OXAGEN_HOOK
  v
oxagen hook  ---->  Oxagen    (a rule answers: allow, deny, or ask a person)
```

Four files do most of the work:

| File | What it does |
|---|---|
| `src/oxagen_stella_agent/run.py` | The runner. Reads the prompt, starts Stella, reads its event stream, prints the final text. |
| `src/oxagen_stella_agent/hook.py` | The hook shim. One process per Stella hook event. |
| `src/oxagen_stella_agent/stella_format.py` | Pure functions that translate between Stella's hook format and the format `oxagen hook` reads. |
| `src/oxagen_stella_agent/oxagen_hook.py` | Runs the command in `OXAGEN_HOOK` and reads its answer. |

## Requirements

- An Oxagen account and the Oxagen CLI. Install it with `npm i -g @oxagen/cli`, then run `oxagen login`. The machine needs an enrollment: run `oxagen agent enroll --all`, or use any enrollment already on the machine.
- Stella, the coding agent. Install it with `brew install oxageninc/stella/stella`, and put a model API key in `~/.stella/credentials.toml`. Homebrew's own `stella` is an Atari emulator. The runner reads `stella --version` and stops with an install hint when the program is not the coding agent.
- Python 3.11 or later and [uv](https://docs.astral.sh/uv/).
- macOS or Linux. The hook shim locks a file with `fcntl`.

## Install

Install the command from GitHub:

```sh
uv tool install git+https://github.com/oxageninc/oxagen-stella-agent
```

To work from a clone instead:

```sh
git clone https://github.com/oxageninc/oxagen-stella-agent
cd oxagen-stella-agent
uv sync
```

## Run one task under Oxagen

Pipe a task to `oxagen agent run`. Oxagen starts `oxagen-stella-agent run` as the agent named `stella-py`:

```sh
echo "add a test for parse_date" | oxagen agent run --name stella-py -- oxagen-stella-agent run
```

The runner reads the whole prompt from stdin, runs Stella, and prints Stella's final text on stdout. It writes one summary line to stderr with the model, the cost in US dollars, and the number of tool calls.

`oxagen-stella-agent run` takes these options:

| Option | What it does |
|---|---|
| `--cwd DIR` | Run Stella in `DIR`. The default is the current directory. |
| `--model provider/id` | Pass `--model` to Stella for this run. |
| `--spend-limit USD` | Pass `--spend-limit` to Stella. Stella stops the run once it passes that spend. |
| `--stella PATH` | Use this Stella binary. The default is `$STELLA_BIN`, then `stella` on `PATH`. |
| `-v`, `--verbose` | Log the lines and events the runner ignores. |

Oxagen sets `OXAGEN_AGENT`, `OXAGEN_SESSION_ID`, and `OXAGEN_HOOK` in the agent's environment, and usually `OXAGEN_RUN_ID`. `OXAGEN_HOOK` is the full hook command, for example `/path/oxagen hook --enrollment tch_x --agent stella-py`. Without `OXAGEN_HOOK`, the runner warns on stderr and starts Stella with no hooks, so Oxagen records nothing about the steps.

The command exits with Stella's exit code:

| Exit code | Meaning |
|---|---|
| 0 | Stella finished and sent its `run_complete` event. |
| 1 | Stella failed, or exited 0 without sending `run_complete`. |
| 2 | The runner did not start Stella: an empty prompt, a missing or wrong `stella`, or a settings file it cannot read. |
| 3 | Stella stopped on purpose. |
| 128 + N | Stella ended on signal N. A SIGTERM gives 143. |

The runner forwards SIGINT and SIGTERM to Stella and waits for it to exit.

## Take assigned work

Enroll the runner as a custom agent, and Oxagen starts it when someone assigns work to it:

If you installed the command with `uv tool install`, enroll the command itself:

```sh
oxagen agent enroll --harness custom --name stella-py -- "$(command -v oxagen-stella-agent)" run
```

From a clone, enroll the Python that has this package installed:

```sh
oxagen agent enroll --harness custom --name stella-py -- "$(uv run python -c 'import sys; print(sys.executable)')" -m oxagen_stella_agent run
```

`--name` on a custom enroll needs an Oxagen CLI that lists it under `oxagen agent enroll --help` ([oxageninc/product#10429](https://github.com/oxageninc/product/pull/10429)). With an older CLI, leave `--name` out: the machine then holds one custom agent, and a second enroll replaces the first one's command.

Three things differ from `oxagen agent run`:

- The path to Python must be absolute. Oxagen starts the command without a shell.
- The prompt arrives on stdin, and the runner reads it until stdin closes. The result goes to stdout, and the command exits 0 on success.
- The agent gets only a small set of operating system variables. Model API keys in your environment do not reach it, so Stella must read its key from `~/.stella/credentials.toml`.

## Check the run landed

When Oxagen knows the run's ID, it sets `OXAGEN_RUN_ID`, and the runner prints the command that shows the run on stderr:

```text
oxagen-stella-agent: show the run with `oxagen run show run_...`
```

Oxagen can answer "not found" for a few seconds while the run's first events ship. You can also open the Runs page at [app.oxagen.sh](https://app.oxagen.sh), where the run lists the tool calls the hooks reported.

## What Oxagen sees and decides

Stella runs the hook once per event and waits for a decision. Oxagen sees each event the hook reports, and it decides on the events where Stella honors a decision.

| Stella event | What Oxagen gets | What Oxagen can decide |
|---|---|---|
| `SessionStart` | The session and its directory | Add text to Stella's system prompt, or stop the start |
| `UserPromptSubmit` | The prompt | Deny the prompt |
| `PreToolUse` | The tool name and input, before the tool runs | Allow, deny, or ask a person |
| `PostToolUse` | The same call and its result | Nothing. This event is observe-only. |
| `Stop` | The end of the turn | Deny, which holds the turn open once |
| `SubagentStart`, `SubagentStop` | The event name | Nothing. These events are observe-only. |

Observe-only means Stella ignores any decision the hook returns on that event.

When Oxagen denies a step, Stella gets a deny with Oxagen's reason, so the agent can read why. When Oxagen asks a person, Stella gets `require_approval` with the reason.

No model-call frames reach Oxagen on this path. A frame is one recorded event in a run. The run holds the steps the hooks report, and it does not hold each model call Stella makes.

If Oxagen cannot answer, the shim fails closed on tool calls and prompts, which means it denies them instead of letting them through. Stella gets a deny with the reason `Oxagen could not check this step: <why>`, and the shim exits 1. Any non-zero exit is a deny to Stella. The causes are a missing `OXAGEN_HOOK` or `OXAGEN_SESSION_ID`, a command that cannot start, a timeout, a non-zero exit, and an answer that is not JSON. On the other events, the shim exits 0 and writes the reason to stderr.

## Wrap your own agent

Any agent can ask Oxagen the same way. The steps are the same for a Python agent, a shell script, or a Rust binary.

1. Start your agent from a process that Oxagen launches. Use `oxagen agent run --name <name> -- <your command>`, or enroll the command with `oxagen agent enroll --harness custom --name <name> -- <absolute path> <args>`. Oxagen then sets `OXAGEN_AGENT`, `OXAGEN_SESSION_ID`, `OXAGEN_HOOK`, and usually `OXAGEN_RUN_ID` for your agent.

2. Before each step, run the command in `OXAGEN_HOOK`. Split it into arguments without a shell, write one JSON object to its stdin, and read one JSON object from its stdout. The object uses the shape Claude Code hooks use:

   ```json
   {
     "session_id": "<OXAGEN_SESSION_ID>",
     "hook_event_name": "PreToolUse",
     "cwd": "/work/repo",
     "tool_name": "bash",
     "tool_input": { "command": "git push origin main" },
     "tool_use_id": "toolu_01"
   }
   ```

   Send the same `tool_use_id` again on `PostToolUse`, with `"tool_response": { "output": "..." }`, so Oxagen pairs the result with the call. Set a timeout on the command.

3. Map the answer back to your agent. `oxagen hook` exits 0 and prints JSON. An empty object means Oxagen has no objection.

   | Oxagen prints | Your agent does |
   |---|---|
   | `{}` | Continue. |
   | `{"hookSpecificOutput": {"permissionDecision": "allow"}}` | Run the tool. |
   | `{"hookSpecificOutput": {"permissionDecision": "deny", "permissionDecisionReason": "..."}}` | Skip the tool and show the reason. |
   | `{"hookSpecificOutput": {"permissionDecision": "ask", "permissionDecisionReason": "..."}}` | Wait for a person. |
   | `{"decision": "block", "reason": "..."}` on a prompt or a stop | Reject the prompt, or keep working. |
   | `{"hookSpecificOutput": {"additionalContext": "..."}}` on `SessionStart` | Add the text to your system prompt. |
   | `{"continue": false, "stopReason": "..."}` | End the run. |

   If the command cannot start, times out, exits non-zero, or prints something that is not JSON, decide what your agent does. This repo denies the tool call or prompt.

Two files hold the parts to copy:

- `src/oxagen_stella_agent/oxagen_hook.py` runs `OXAGEN_HOOK` and raises one error type for every way the check can fail.
- `src/oxagen_stella_agent/stella_format.py` holds `to_oxagen_payload` and `to_stella_decision`. They translate Stella's hook format to the Claude-Code-shaped payload and back. Replace the Stella half with your own agent's format.

Newer Oxagen CLIs translate Stella's format themselves. When `oxagen hook --help` lists `--format`, use `oxagen hook --agent <name> --format stella` as Stella's hook command, and you do not need `stella_format.py`.

The full contract is in the docs: [Wrap an agent](https://docs.oxagen.sh/docs/cli/wrap-an-agent).

## Limits

- Hooks are voluntary. Oxagen checks a step only when the agent calls the hook for it. A step that skips the hook is not checked and not recorded.
- Do not also enroll Stella itself with `oxagen agent enroll --harness stella` on the same machine. Each task would record two runs.
- Stella's own model calls do not go through Oxagen here. Stella calls its model provider directly, and Oxagen does not see those calls.
- The runner replaces `STELLA_MANAGED_SETTINGS` for the Stella child. When you set that variable yourself, the runner copies your file, adds its hooks after yours, and points Stella at the copy. Your file does not change.
- Each hook event starts a Python process, which adds that start-up time to every step.
- A `continue: false` answer stops a session only at `SessionStart`. On `PreToolUse` and `UserPromptSubmit`, Stella gets a deny. On the observe-only events, Stella ignores it.
- Stella gives hooks no tool call ID. The shim keeps a file under `$TMPDIR/oxagen-stella-agent/` that pairs each `PostToolUse` with its `PreToolUse`. When Oxagen routes a call to a person and the person declines it, no `PostToolUse` arrives. The call's ID stays in the file until `Stop` clears it, and the next identical call pairs its result with that older ID.

## Development

```sh
uv sync
uv run pytest
uv run ruff check
```

The tests need no network, no Stella, and no Oxagen. They run a fake `stella` and a fake `oxagen hook`, both small Python scripts in `tests/fixtures`.

## License

This repo is MIT licensed. See `LICENSE`.

Stella is licensed under AGPL-3.0. It runs as a separate program, and this repo does not include or link to its code.
