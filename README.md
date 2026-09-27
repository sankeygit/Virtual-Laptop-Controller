# Qwen Computer Agent

A general-purpose Windows 11 computer-use agent. You speak a goal in plain
language; it plans the steps, looks at the screen, clicks, types, and verifies
that each step actually worked before moving on.

```
VOICE -> COMMAND MANAGER -> GEMINI PLANNER -> TASK ENGINE
      -> SCREEN OBSERVER -> QWEN3-VL DECISION -> ACTION VALIDATOR
      -> WINDOWS EXECUTOR -> SCREEN VERIFIER -> (next step / recover / finish)
```

Two models are involved, deliberately:

- **Gemini** does the high-level *planning* — turning "organise my downloads"
  into an ordered list of concrete subgoals.
- **Qwen3-VL (local)** does the *per-step perception and decision* — looking at
  a screenshot and choosing the next validated action.

The model never emits Python. It picks from a fixed, validated action
vocabulary, and every screen-changing action is verified before the agent
proceeds.

## Requirements

- Windows 11
- Python 3.12 (tested on 3.12.10, 64-bit)
- A GPU is strongly recommended. The vision model is loaded in 4-bit via
  `bitsandbytes`.
- Microphone, if you want voice commands

## Install

```powershell
pip install -r requirements.txt
```

### 1. Download the local vision model

The agent expects **Qwen3-VL-2B-Instruct** in your Hugging Face cache. Either
pre-download it with `huggingface-cli download Qwen/Qwen3-VL-2B-Instruct`, or
let `transformers` fetch it on first run.

The resolved path is printed by the environment check:

```powershell
python agent_step28.py --check
```

If you keep the snapshot somewhere else, set `QWEN_AGENT_MODEL` to its folder.

### 2. Set the planner credential

```powershell
$env:GEMINI_API_KEY = "your-key"
```

`GOOGLE_API_KEY` and `GOOGLE_GENAI_API_KEY` are also accepted. The key is
never printed or written to a log — all output passes through a redactor that
strips anything key-shaped.

`google-genai` is optional. Without it the agent cannot plan with Gemini and
falls back to a built-in rule-based planner, which handles simple
single-app tasks but nothing ambitious.

## Run

```powershell
python agent_step28.py            # start the agent (voice loop)
python agent_step28.py --check    # environment diagnostic, no voice loop
python agent_step28.py --selftest # offline self test
```

`--check` is the one to run first. It answers, in a single command: is the
credential usable, will the model load, can the hotkeys be registered, is the
microphone there, is the action table wired. It exits `0` only if every check
passes.

`--selftest` runs a few hundred offline assertions — the action registry, the
plan parser, the verifier, loop detection, the timeouts, the log sinks. It
touches no UI and is the fastest way to confirm a change did not break
anything. Run it after every change.

## Controlling it

**Voice.** Say `Wake up` to activate, `Go to sleep` to deactivate. While the
agent is working, the microphone keeps listening: **speak a new command and it
interrupts the current task.** Newest command always wins.

**Global hotkeys.** These work whether or not the agent is awake, and are
registered through the Win32 `RegisterHotKey` API — no pip package, no
administrator rights.

| Key | Action |
|---|---|
| `F8` | Stop the current task and go to sleep |
| `F9` | Wake up |
| `Ctrl+F8` | Shut the agent down |

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | — | Planner credential. Also `GOOGLE_API_KEY`, `GOOGLE_GENAI_API_KEY`. |
| `QWEN_AGENT_MODEL` | this machine's HF cache | Folder holding the Qwen3-VL snapshot. |
| `QWEN_AGENT_MAX_STEPS` | `20` | Maximum steps for one task. |
| `QWEN_AGENT_MAX_RETRIES` | `3` | Retries for a single action. |
| `QWEN_AGENT_MAX_RECOVERY` | `3` | Recovery attempts after a failed step. |
| `QWEN_AGENT_TASK_TIMEOUT` | `600` | Wall-clock seconds for one whole task. |
| `QWEN_AGENT_LOG_LEVEL` | `info` | Set `debug` for per-step detail. |
| `QWEN_AGENT_CONFIRM_ALL` | off | Ask before *every* action, not just sensitive ones. |

Example — a cautious run with verbose logging and a short leash:

```powershell
$env:QWEN_AGENT_LOG_LEVEL = "debug"
$env:QWEN_AGENT_CONFIRM_ALL = "1"
$env:QWEN_AGENT_TASK_TIMEOUT = "180"
python agent_step28.py
```

## Safety

The agent drives your real desktop, so it is deliberately conservative:

- `pyautogui.FAILSAFE` is on. Slam the mouse into any screen corner to abort
  immediately.
- Destructive actions ask first: `LOCK_PC`, `RUN_COMMAND`, `SHUTDOWN_PC`,
  `RESTART_PC`, and every file create / rename / copy / move / delete. Set
  `QWEN_AGENT_CONFIRM_ALL=1` to be asked about everything.
- Nothing runs forever. Every task has a step budget, a retry budget, a
  recovery budget and a wall-clock timeout.
- If the screen stops changing, or the same action repeats with no effect, or
  the model starts flip-flopping between two actions, the agent stops and
  reports rather than continuing.
- An unproven `DONE` is not accepted. The agent must show the goal is
  actually achieved before it claims success.

## Logs

| File | Contents |
|---|---|
| `logs/agent_<timestamp>.log` | Session-wide events. |
| `logs/tasks/<timestamp>_<goal>.log` | One full transcript per task. |

Secrets are redacted before anything is written.

## Layout

| File | Responsibility |
|---|---|
| `agent_step28.py` | Entry point: config, planning, action registry, decision loop, verification, recovery, voice, hotkeys, `--check` / `--selftest`. |
| `agent_state.py` | The task data model — `TaskStatus`, `Subgoal`, `ScreenState`, `TaskState`. Pure state, no dependencies. |
| `agent_windows.py` | Win32 layer — window list/activate/move/snap, clipboard, volume, power, recycle bin. |
| `agent_files.py` | File operations — list, glob and content search, newest/oldest, create, copy, move, delete. |
| `agent_browser.py` | Browser control — detect browsers, open URL/search/private window, navigation and page shortcuts. |
| `agent_hotkeys.py` | `GlobalHotkeys`, a thread-based `RegisterHotKey` wrapper. |
| `backups/` | Pre-Phase-1 snapshot, kept as a reference. |

Each of the four capability modules publishes its own actions when imported, so
adding a capability does not mean editing the main file's action table. Every
action — core or module — dispatches through one registry, so a rename cannot
leave an action registered but unreachable.
