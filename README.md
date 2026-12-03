# BORROW - Brain On Remote, Run On Workstation

Autonomous terminal coding agent (**Claude Code & agy style**) powered by a self-hosted open model (**Inkling 2 Mini by default; Qwen coder presets remain available**).
The model runs for free on Kaggle's dual Tesla T4 GPUs and connects to your local workstation through a Cloudflare quick tunnel.

No local GPU, no API subscription fees, and no closed-source vendor lock-in.

```
 Your workstation (terminal)            Internet                     Kaggle notebook (2x T4 GPUs)
┌────────────────────────┐   HTTPS + API key   ┌────────────────┐    ┌───────────────────────────────┐
│ borrow                 │ ──────────────────► │ Cloudflare     │───►│ engine chosen by profile      │
│ (Autonomous Agent CLI) │ ◄────────────────── │ quick tunnel   │◄───│ model chosen by profile       │
└────────────────────────┘   streamed tokens   └────────────────┘    └───────────────────────────────┘
```

## Contents

- [What you get](#what-you-get)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Using the CLI](#using-the-cli)
- [Autonomous Agent Workflows](#autonomous-agent-workflows)
- [Talking to the model](#talking-to-the-model)
- [Commands](#commands)
- [Attaching files](#attaching-files)
- [One-shot mode](#one-shot-mode)
- [Automated Testing & QA](#automated-testing--qa)
- [Settings and saved data](#settings-and-saved-data)
- [Choosing a model](#choosing-a-model)
- [Limits and honest expectations](#limits-and-honest-expectations)
- [Security and privacy](#security-and-privacy)
- [Troubleshooting](#troubleshooting)
- [Files and log locations](#files-and-log-locations)

## What you get

| File | Runs on | Purpose |
|---|---|---|
| `borrow_serv.py` | Kaggle notebook | Drop-in profiles select engine + model; prepares runtime/model, starts an OpenAI-compatible API server, opens Cloudflare tunnel |
| `borrow.py` + `pyproject.toml` | Your workstation | The `borrow` CLI: Autonomous agent loop, tool execution (read/edit/write/search/run), interactive colored diffs, live streaming spinners, command menu, and chat memory |

Speeds observed on my run (Kaggle 2x Tesla T4):
- **Qwen3-Coder-30B-A3B (MoE):** ~58–68 tokens/second (3.3B active parameters per token; community llama.cpp result, not re-measured in the Strata tests).
- **Qwen2.5-Coder-32B-Instruct (Dense):** ~14–18 tokens/second (highest accuracy on multi-file coding and subtle bugs).

## Requirements

**Kaggle side**
- A Kaggle account with a **verified phone number** (needed for Internet access).
- In the notebook's right sidebar under **Session options**:
  - **Accelerator: GPU T4 x2**
  - **Internet: On**

**Your computer**
- Python 3.8 or newer.
- `prompt_toolkit` powers the `/` menu (automatically installed by `pipx` or `pip`).
- Optional: `git` (for `/diff`, `/revert`, `/commit`).

## Quick start

### 1. Start the model on Kaggle

1. Create a new Kaggle notebook and set **Accelerator: GPU T4 x2** and **Internet: On**.
2. Paste the **entire** contents of `borrow_serv.py` into a single code cell and click **Run**.
3. The cell downloads Inkling 2 Mini and a compatible prebuilt CUDA runtime automatically. The downloads run in parallel; startup time depends on Kaggle's download speed and model loading.
4. Once ready, the cell prints a connection code:

   ```
   https://some-random-words.trycloudflare.com YOUR_KEY
   ```

5. **Leave the cell running.** Stopping the cell shuts down the server.

### 2. Install `borrow` on your computer

In the project directory, run:

```bash
pipx install --editable .     # Recommended: isolated, puts `borrow` on your PATH, auto-syncs edits
```

Or with `pip`:

```bash
pip install -e .
```

Verify the installation:

```bash
borrow --version
```

### 3. Connect and code

Launch the interactive CLI:

```bash
borrow
```

Paste the connection code (or type `/connect <url> <key>`):

```
https://some-random-words.trycloudflare.com YOUR_KEY
```

The CLI saves your credentials to `~/.borrow.json`, verifies the connection, and reports `saved. server reachable.`

Now you can chat with the agent or request code edits:

```
> build a simple flask app in app.py and add a test in test_app.py
```

### 4. Next time

Kaggle sessions are ephemeral. When you start a new Kaggle notebook session, run `borrow_serv.py` and run `/connect` with the newly generated URL and key.

## Using the CLI

If no server is reachable, `borrow` first opens a **connect screen**: the BORROW logo and a panel that walks you through it. Press **Connect** (or Enter) to open your Kaggle notebook (asked once, change it later with `/notebook`), run `borrow_serv.py` there, then paste the connection code it prints. It connects on paste, shows **✔ Connected** and moves on. Esc skips the screen.

Once connected, `borrow` opens a full-screen start page in pale lemon and charcoal: the centered **BORROW** logo, a prompt box showing the agent mode, the connected **model** and its **context size**, key hints, a tip, and a status bar (connection, folder, version). After your first message the page clears and the conversation scrolls normally, with the same prompt box under each reply showing how full the context window is (for example `9.8K / 32K context (30%)`).

- **Interactive Autonomous Agent:** Simply type instructions in plain English (e.g. `refactor auth.py to use JWT` or `fix the failing pytest`).
- Type **`/`** to open the interactive command dropdown menu. Filter by typing and navigate with arrow keys or Tab.
- Type **`-`** after any command to view supported flags.
- Type **`@`** to attach files with Tab autocomplete (e.g. `@app.py`).
- **Confirmation Prompts:** The agent previews exact unified diffs and command runs, asking `[Y/n/a(ll)]`. Press `a` to auto-approve remaining actions for that session.
- **Shift+Tab** toggles auto-approve (the prompt box shows an `AUTO` badge while it is on).
- **Ctrl+J** or **Alt+Enter** adds a new line to your message; **Enter** sends it (or picks the highlighted menu item).
- **Ctrl+C** stops current generation or running command, or clears the prompt; press it twice on an empty prompt to quit. **Ctrl+D** or `/exit` exits the agent.

## Autonomous Agent Workflows

BORROW separates planning from execution. `/plan` always asks the model for a
structured sequence of tasks; `/autoplan on` applies a lightweight heuristic to
ordinary requests. Small requests can run directly through the agent loop.
The [agent architecture](ARCHITECTURE.md) defines the planner, dependency
scheduler, read-only Explorer and Verifier, Coder, context store, and resumable
task store.

For a planned request, the orchestrator assigns one ready task at a time to a
focused worker. Tasks have explicit dependencies and acceptance criteria.
The agent returns an explicit result (`completed`, `incomplete`, `interrupted`,
or `error`) with its actions and explanation. The orchestrator then runs the
task's verification command, asks the agent to correct changing failures, and
replans corrective work when verification stalls. A repair must pass the
original check before the failed task counts as recovered. Original pending
tasks remain in the plan. Once all steps finish, a fresh review reads the produced files
against the exact original request. Findings go back to the agent for correction
and another review; repeated findings stop the cycle and mark the plan **needs
work** even if every step claimed success. An explicit standard-library-only
requirement also checks Python imports directly. An interruption or server
error stops the plan and reports which tasks did not run. Progress is saved in
`.borrow/active_plan.json`; repeating the same `/plan` request resumes it.

Planned tasks and corrective passes have no fixed tool-turn limit. When the
same tool calls return the same output twice, the agent stops before repeating
them a third time. An unchanged verification failure also stalls correction;
Ctrl+C remains available to interrupt execution.

Like Claude Code and `agy`, `borrow` operates as a true autonomous software engineer:

```
 User Request ──► Agent ReAct Loop ──► Tool Call (read/edit/search/exec)
      ▲                     │                         │
      │                     ▼                         ▼
      └────────── Response / Final Answer ◄── Confirmation & Tool Output
```

### Native Tool Suite
1. **`read_file(path, start_line, end_line)`**: Inspects workspace files with optional line slicing.
2. **`edit_file(path, target, replacement)`**: Applies surgical, exact in-place string replacements.
3. **`write_file(path, content)`**: Creates new files or overwrites existing files atomically.
4. **`list_directory(path)`**: Explores folder structures, skipping ignored directories (`.git`, `__pycache__`, etc.).
5. **`search_files(query, path)`**: Regex-powered workspace search across text files.
6. **`run_command(command)`**: Executes shell commands (e.g. `pytest`, `python app.py`, `npm test`) with output capture and 120s timeout.

### Safety & Control
- **Interactive Colored Diffs**: Every file modification displays an ANSI unified diff preview (`+added`, `-removed`, `@@hunk@@`).
- **Confirmation Guard**: Interactive prompt `[Y/n/a(ll)]` protects your filesystem and terminal.
- **Auto-Approve Toggle**: Use the `/auto` command or the CLI `-y` / `--yes` flag to run completely autonomously.
- **Git Revert & Diff**: Inspect workspace git state with `/diff` or undo file changes with `/revert <file>`.
- **Greeting & Intent Guard**: Conversational greetings (`hi`, `hello`, `who are you?`) are handled naturally without unprompted file creations or unsolicited directory scans.

### Live Visual Feedback
- **Remote signal line**: While the model works, a small traveling signal shows the current activity, elapsed time, and token count. When reasoning finishes, the line collapses to a short summary; `/think` still prints the full reasoning:
  ```
  ╶━  Model working… 3.4s · 182 tokens
  ⌁ Remote reasoning · 3.4s · 182 tokens
  ```
- **Tool lines**: Each tool call shows as one line, e.g. `● Read borrow.py` or `● Run pytest -q`; while arguments stream in you see `╶━  Preparing write_file… 1.2s · 214 tokens`.
- **Reply footer**: Every reply ends with `⌁ Agent · <model> · 4.2s · 61 tok/s`.

## Talking to the model

**Natural Coding Prompts:**
```
> inspect index.html and style.css and make the layout responsive for mobile
> run the unit tests and fix whatever fails
> add type annotations to utils.py
```

**Task Modes:**
Prefixing prompts with a command sends specialized system instructions:
```
/code a python script that scrapes hacker news headlines -o hn.py
/review @app.py focus on security vulnerabilities and race conditions
/test @borrow.py -o tests/test_borrow.py
/fix @app.py --run "pytest tests/test_api.py"
```

## Commands

| Command | What it does | Flags |
|---|---|---|
| `/plan <instructions>` | Decompose a complex task into sequential sub-tasks and orchestrate with isolated contexts | `-t TEMP` `-m N` |
| `/autoplan [on\|off]` | Toggle or view automatic task planning and decomposition for complex prompts | |
| `/edit <instructions>` | Autonomous agent task: inspects, edits files, and runs verification | `-t TEMP` `-m N` |
| `/auto` | Toggle auto-approving file edits and shell commands | |
| `/diff` | Display `git diff` of uncommitted changes across workspace | |
| `/revert [file]` | Revert uncommitted changes in a file (`git checkout -- <file>`) | |
| `/code <what to build>` | Generate pure code without conversational filler | `-o FILE` `-t TEMP` `-m N` |
| `/explain [@file ...] [q]` | Explain code, architecture, or an error in plain language | `-o` `-t` `-m` |
| `/review [@file ...] [focus]` | Strict, prioritized code review | `-o` `-t` `-m` |
| `/test [@file ...] [notes]` | Generate unit test suites (pytest by default) | `-o` `-t` `-m` |
| `/fix [@file ...] [error]` | Fix bugs from an error trace or command output | `-o` `-t` `-m` `--run CMD` |
| `/doc [@file ...]` | Add type hints and docstrings without modifying logic | `-o` `-t` `-m` |
| `/commit` | Generate conventional commit messages from git diff | `--staged` `-o` `-t` |
| `/shell <what you want>` | Translate natural language into a shell command with confirmation | `-t` |
| `/connect [<url> <key>]` | Configure or view the active Cloudflare endpoint and API key | |
| `/notebook [<notebook URL>]` | Set or show the Kaggle notebook the **Connect** button opens | |
| `/status` | Verify remote server connectivity and model health | |
| `/session [on\|off]` | Toggle or view folder-level session persistence and auto-save | |
| `/autocompact [on\|off]` | Toggle or view auto-compaction when reaching context window threshold | |
| `/context [MAX\|<number>]` | Set or show context window size (`MAX` or custom token limit) | |
| `/think` | Show the model's full reasoning for the last reply | |
| `/clear` | Reset chat history and delete the local folder session | |
| `/help [command]` | Display detailed command reference and examples | |
| `/exit` | Exit the CLI (or press `Ctrl+D`) | |

### Flags

| Flag | Description |
|---|---|
| `-y`, `--yes` | Global flag: Auto-approve all file edits and commands without confirmation |
| `-o FILE` | Save generated code or output directly to `FILE` |
| `-t TEMP` | Sampling temperature between `0.0` and `1.0` (default `0.2` for code precision) |
| `-m N` | Maximum tokens to generate (default: `8192`) |
| `--run CMD` | (`/fix`) Execute `CMD` on workstation and pass stdout/stderr to the agent |
| `--staged` | (`/commit`) Inspect only git staged changes (`git diff --cached`) |

## Attaching files

Attach local files to any query using `@`:

```
> why does @utils.py fail when passed None?
/review @src/auth.py @src/models.py focus on SQL injection
/fix @app.py --run "pytest"
```

- Attach multiple files in a single turn.
- Paths are relative to the current working directory.
- Autocomplete file names with Tab. Wrap paths containing spaces in quotes (`"@my file.py"`).
- Attached files are cached in conversation memory for subsequent follow-up questions.

## One-shot mode

Execute autonomous tasks or queries directly from your shell or CI/CD pipelines without entering the interactive REPL:

```bash
# Autonomous edit with auto-approval
borrow -y "add docstrings and type annotations to utils.py"

# Review code piped from stdin
git diff | borrow /review -

# Fix bugs using test runner output
borrow /fix @app.py --run "pytest"
```

## Automated Testing & QA

`borrow` contains an independent QA suite and unit tests:

```bash
# Run the test suite
pytest -v
```

Features tested:
- Tool execution: `tool_read_file`, `tool_edit_file`, `tool_write_file`, `tool_list_directory`, `tool_search_files`, `tool_run_command`.
- Workspace protection and directory boundary confinement.
- Unified colored diff generation and fallback behavior.
- Argument parsing, flag validation, and non-zero exit codes on errors.
- Mock OpenAI-compatible streaming server and tool-call SSE streaming chunks.

## Settings and saved data

- Configuration is persisted at `~/.borrow.json` (URL and bearer key saved as plain text with restricted `0600` permissions).
- Prompt history is stored in `~/.borrow_history`.
- Set environment variables `ASK_URL` and `ASK_KEY` to override saved configuration (ideal for CI/CD).

```bash
export ASK_URL=https://your-tunnel.trycloudflare.com
export ASK_KEY=YOUR_SESSION_KEY
```

## Choosing a profile

`borrow_serv.py` is engine- and model-agnostic. A profile picks both:

```python
PROFILE = "inkling-mini"   # or "auto" to try every profile that fits VRAM
```

Profiles live in `PROFILES` at the top of the file. To drop in a new model, add one
`Profile(engine=..., model=..., ctx=..., min_vram_gb=...)`; no launcher changes needed.
Select with `PROFILE` or `BORROW_PROFILE`; drop in external profiles via `BORROW_PROFILES_JSON`.

| Profile | Engine | Model | Context | Required VRAM |
|---|---|---|---|---|
| `inkling-mini` | llamacpp | Inkling 2 Mini (UD-Q4_K_M) | 32768 | 2 × T4 recommended |
| `inkling-mini-strata` | strata | Inkling 2 Mini SQ-10 | 32768 | 2 × T4 recommended |
| `inkling-mini-sq15-strata` | strata | Inkling 2 Mini SQ-15 | 32768 | 16 GB |
| `inkling-mini-sq20-strata` | strata | Inkling 2 Mini SQ-20 | 32768 | 24 GB |
| `qwen-coder-32b` | llamacpp | Qwen2.5-Coder-32B (Q4_K_M) | 65536 | ~26 GB |
| `qwen-coder-30b` | llamacpp | Qwen3-Coder-30B-A3B (Q4_K_M) | 65536 | ~26 GB |
| `qwen-coder-14b` | llamacpp | Qwen2.5-Coder-14B (Q4_K_M) | 65536 | ~12 GB |
| `qwen-flash-coder-strata` | strata | Qwen3.8-Flash-Next Coder IQ1_M | 32768 | 24 GB |
| `qwen-flash-q2-strata` | strata | Qwen3.8-Flash-Next Q2_0 | 32768 | 24 GB |
| `qwen-flash-iq2-xs-strata` | strata | Qwen3.8-Flash-Next IQ2_XS | 32768 | 24 GB |
| `qwen36-35b-strata` | strata | Qwen3.6-35B-A3B UD-Q4_K_XL | 32768 | 24 GB |

Inkling 2 Mini on llama.cpp uses an [Inkling-compatible prebuilt CUDA runtime](https://github.com/unslothai/llama.cpp/releases/tag/b12631-mix-acc0843), avoiding source compilation. Strata installs from the official release and manages its own Cloudflare tunnel.

For T4 testing, the Strata source defaults to [`Ninnix/sok`](https://github.com/Ninnix/sok): its Qwen3.8 Coder benchmark measured 27–33 tok/s on 2×T4 and validated OpenCode tool calls. It tracks upstream Strata, so the install is the official release; Inkling measured 17.9–20.2 tok/s here. Use `BORROW_STRATA_INSTALL_URL` to point at a patched fork's installer. First runs may exceed five minutes if the network is slow.

### Tuned for 2×T4 (2×16 GB VRAM, ~31 GB RAM)

| Profile | Context | Engine args | KV cost |
|---|---:|---|---:|
| `inkling-mini-128k` / `-200k` / `-256k` | 128K / 200K / 256K | `-b 512 -ub 128 -np 1` (256K: `-b 256 -ub 64`) | q4_0 KV, ~1.1 / 1.7 / 2.2 GB |
| `inkling-mini-strata-128k` / `-200k` / `-256k` | 128K / 200K / 256K | `--vision off --parallel 1` | default KV, 2.2 / 3.4 / 4.4 GB |
| `inkling-mini-sq15-strata-200k` / `sq20-...-200k` | 200K | same | default KV, 3.4 GB |
| `inkling-mini-strata-32k-split` / `-200k-split` | 32K / 200K | `--gpu 0,1 --split-engine on --vision off --parallel 1` | default KV |
| `qwen36-35b-strata-128k` / `-split` | 128K | `--vision off --parallel 1` / add `--gpu 0,1 --split-engine on` | default KV, ~5.9 GB |
| `qwen-flash-coder-strata-64k` | 64K | `--vision off --parallel 1` | default KV, ~3 GB |

Inkling FP8 KV is 16 KiB/token over its 8 global attention layers, so 256K is cheap. Qwen3.6 uses ~45 KB/token (10 full-attention layers), so 128K is the safe ceiling. Qwen3.8-Flash-Next Coder keeps 29.6 GB of experts in RAM; 64K is the stable ceiling on a 31 GB Kaggle box.

KV stays at each engine's default: Strata picks FP8 on CUDA for Inkling, int8 elsewhere. No `q4_0`/`q8_0` overrides, so answers stay comparable. `engine_args` is part of a `Profile`, so any drop-in profile can carry its own tuning flags.

## Limits and honest expectations

- **Scratchpad, not an oracle**: Always review code changes before committing. While the agent features diff confirmation and verification loops, large multi-repo architecture tasks still benefit from human oversight.
- **Ephemeral Kaggle Sessions**: Sessions are limited by Kaggle weekly quotas and idle timeouts. When a session terminates, restart the Kaggle cell and run `/connect` with the fresh URL.
- **Context Limits**: The default context is 32K tokens. Keep attachments focused on relevant files.

## Security and privacy

- **Bearer Key Protection**: The random bearer key generated on Kaggle prevents unauthorized access to your tunnel. Never share your `/connect` string publicly.
- **Workstation Isolation**: Files are edited only within your active workspace. Diffs require user confirmation unless explicit auto-approval (`-y` or `/auto`) is granted.
- **Traffic & Infrastructure**: Traffic goes through Cloudflare (quick tunnel) and Kaggle (running your private llama-server instance). The random bearer key prevents unauthorized access to your endpoint.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| `Not connected` in CLI | Run `/connect <url> <key>` using the output from your Kaggle notebook |
| `HTTP 401 Unauthorized` | Invalid key. Copy the fresh `/connect` command printed at the end of `borrow_serv.py` |
| `HTTP 530 / 1033` or tunnel drops | Kaggle cell timed out or notebook stopped. Re-run `borrow_serv.py` on Kaggle |
| `No / dropdown menu` | Install prompt toolkit: `pip install prompt_toolkit` and ensure you are in a real terminal |
| Python command blocks in agent | Commands that start daemon/web servers (like `flask run` or `python app.py`) will run until the 120s timeout unless stopped |

## Files and log locations

**On Kaggle:**
- Server log: `/tmp/borrow_server/server.log`
- Tunnel log: `/tmp/borrow_server/tunnel.log`
- Model files: `/tmp/borrow_server/models/`

**On your workstation:**
- Config: `~/.borrow.json`
- REPL history: `~/.borrow_history`
