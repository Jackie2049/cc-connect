# DeepSeek Harness (DSH) Agent

Drive [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) from cc-connect — locally or on a remote host — through its official SDK runtime protocol. No DSH code is modified: the agent speaks the same newline-delimited JSON-RPC stdio protocol the [Python SDK](https://github.com/deepseek-ai/deepseek-harness/blob/main/python/sdk/README.md) uses (`dsh-sdk-protocol`).

## How it works

```
Feishu/Telegram/... ── cc-connect ── spawn ──> dsh-jsonrpc-agent (JSON-RPC over stdio)
                                                ├── initialize (cwd, provider, model)
                                                ├── session/prompt (sessionId, contentBlocks)
                                                ├── session.event   → tool_use / tool_result / text
                                                └── session.status  → idle = turn done
```

- **One cc-connect session = one DSH sessionId.** Conversation state persists in the runtime's JSONL session log (`session_root`), so multi-turn chat works, and a crashed or restarted runtime transparently resumes the same session on the next message.
- **The runtime process stays alive across turns**, keeping DSH's persistent bash state (cwd, exported variables, shell functions) intact.
- Because the protocol is plain stdio, `command`/`args` can be any launcher — including `ssh`, which puts the whole agent on a remote machine.

## Setup

1. Install the SDK runtime (bundles its own Node runtime; no system Node needed):

   ```sh
   pip install deepseek-harness-sdk
   ```

2. Find the binary (the exact name is platform-specific):

   ```sh
   python -c "from deepseek_harness_runtime import resolve_bundled_launch_args; print(resolve_bundled_launch_args()[0])"
   ```

3. Configure a project:

   ```toml
   [[projects]]
   name = "my-dsh-project"

   [projects.agent]
   type = "dsh"

   [projects.agent.options]
   work_dir = "/path/to/project"
   command = "/path/to/dsh-jsonrpc-agent-pkg-macos-arm64"
   session_root = "/path/to/sessions"   # where JSONL transcripts are stored

   [projects.agent.options.env]
   DEEPSEEK_API_KEY = "sk-..."
   # DEEPSEEK_BASE_URL = "http://your-vllm:8000/v1"  # any OpenAI-compatible endpoint
   ```

`DSH_CORDIS_CONFIG` is picked up automatically when a `cordis.yml` sits next to the binary (the bundled layout); set it explicitly only for custom compositions.

## Remote host (SSH)

Run the agent on a GPU server while cc-connect stays on your laptop:

```toml
[[projects]]
name = "gpu1-dsh"

[projects.agent]
type = "dsh"

[projects.agent.options]
work_dir = "/home/user/rollout"          # path on the remote host
command = "ssh"
args = ["gpu1", "/opt/dsh/dsh-jsonrpc-agent-pkg-linux-x64"]
session_root = "/home/user/.dsh-sessions"

[projects.agent.options.env]
DEEPSEEK_API_KEY = "sk-..."
DSH_CORDIS_CONFIG = "/opt/dsh/cordis.yml"
```

Requirements on the remote host:

- Key-based SSH auth (`ssh gpu1` must work without a password prompt).
- The runtime binary + its `cordis.yml` (copy them from `site-packages/deepseek_harness_runtime/runtime/`).
- Outbound access to the model endpoint.

Keep long sessions alive across SSH hiccups with `ServerAliveInterval` in `~/.ssh/config`; if the connection drops mid-turn the turn fails loudly, and the next message respawns the runtime and resumes the session from its JSONL log.

## Options

| Option | Default | Description |
|---|---|---|
| `work_dir` | `.` | Workspace for the agent (remote path when using an ssh launcher) |
| `command` | `dsh-jsonrpc-agent` | Runtime binary or launcher (`ssh`, absolute path, wrapper script) |
| `args` | `[]` | Extra launcher arguments |
| `provider` | `deepseek-official` | DSH provider route passed to `initialize` |
| `model` | `deepseek-v4-flash` | Model id passed to `initialize` |
| `max_tokens` | — | Optional per-request output cap (positive integer) |
| `session_root` | — | `DSH_SESSION_ROOT`; required for `/ls` session listing and cross-restart resume |
| `env` | — | Env vars for the runtime process (`DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL`, `DSH_CORDIS_CONFIG`, ...) |

Providers configured via cc-connect's `[[providers]]` mechanism are mapped to `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` automatically.

## Behavior notes

- **Permissions**: the approval policy is baked into the runtime's cordis composition; the default SDK composition ships no interactive approval UI, so `/mode` is not applicable.
- **Attachments**: images and files sent from the chat app are saved under `work_dir/.cc-connect/attachments/` and referenced by path in the prompt. With an ssh launcher they land on the cc-connect host — put files on the agent host yourself or extend the launcher with an rsync step if you need true cross-machine attachment transfer.
- **Streaming**: committed assistant messages, tool calls, and tool results are shown as they happen (per DSH step). Token-level `assistant/chunk` deltas are intentionally not forwarded to avoid double-rendering.
- **Subagents**: DSH subagent activity is shown as thinking-style updates; subagent replies never replace the root answer.
