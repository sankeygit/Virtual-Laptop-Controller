# Qwen Computer Agent

A general-purpose Windows 11 computer-use agent. You speak a goal in plain
language; it plans the steps, looks at the screen, clicks, types, and verifies
that each step actually worked before moving on.

```
VOICE -> COMMAND MANAGER -> PLANNER -> TASK ENGINE
      -> SCREEN OBSERVER -> VISION DECISION -> ACTION VALIDATOR
      -> WINDOWS EXECUTOR -> SCREEN VERIFIER -> (next step / recover / finish)
```

Two models are involved, deliberately:

- **Groq** does both the high-level *planning* — turning "organise my downloads"
  into an ordered list of concrete subgoals — and the *per-step perception and
  decision*, looking at a screenshot and choosing the next validated action.
  One key and one provider serve both, which is why there is no second
  credential to manage.
- **Qwen3-VL (local, optional)** is the fallback for vision, kept so a network
  outage costs accuracy rather than the whole task.

The model never emits Python. It picks from a fixed, validated action
vocabulary, and every screen-changing action is verified before the agent
proceeds.

## Requirements

- Windows 11
- Python 3.12 (tested on 3.12.10, 64-bit)
- Microphone, if you want voice commands (typed commands work without one)

A GPU is optional. It is only needed for the local vision fallback, which is
loaded in 4-bit via `bitsandbytes`. With the default cloud vision backend no
local model is loaded at all, which also makes startup about 22 seconds faster.

## Install

The core install is small: it can plan, see and speak through Groq without any
local model, GPU or multi-gigabyte download.

```powershell
pip install -r requirements.txt
```

Or run the installer, which creates `.venv`, installs the core, offers the
extras, stores the key and runs `--check`:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Local
```

| Extra file | What it adds | Install with |
|---|---|---|
| `requirements-local.txt` | Local Qwen3-VL fallback (`torch`, `transformers`, `bitsandbytes`) | `pip install -r requirements-local.txt` |
| `requirements-uia.txt` | Six control-level `UIA_*` actions | `pip install -r requirements-uia.txt` |
| `requirements-wake.txt` | On-device "hey jarvis" wake word | `pip install -r requirements-wake.txt` |
| `requirements-vad.txt` | WebRTC voice activity detector (Silero needs `requirements-local.txt`) | `pip install -r requirements-vad.txt` |
| `requirements-shell.txt` | Tray icon for running hidden | `pip install -r requirements-shell.txt` |

None of the extras is required. Nothing breaks without them. `--check` reports
what is present and what is missing.

The UIA pair is optional. Without it the six `UIA_*` actions are not registered,
no COM worker starts, and the rest of the agent is unchanged. `--check` reports
whether the lane is available.

### 1. Configure with `.env`

Copy the template and fill in the key you need:

```powershell
Copy-Item .env.example .env
```

`.env` is read automatically before any configuration value. Real environment
variables always win over `.env`, so a shell export still overrides the file.
`QWEN_AGENT_ENV_FILE` points at a different file. `.env` is git-ignored; the
template is committed.

### 2. Download the local vision model (optional)

Only needed as a fallback for when the cloud vision call fails, or if you set
`QWEN_AGENT_VISION=local`. The agent expects **Qwen3-VL-2B-Instruct** in your
Hugging Face cache. Either pre-download it with
`huggingface-cli download Qwen/Qwen3-VL-2B-Instruct`, or let `transformers`
fetch it on first run.

The resolved path is printed by the environment check:

```powershell
python agent_step28.py --check
```

The snapshot is found in the Hugging Face cache automatically; `--check` also
prints whether the path came from the cache or from an explicit override. If you
keep the snapshot somewhere else, set `QWEN_AGENT_MODEL` to its folder.

### 3. Set the cloud credential

Everything cloud runs on **one key**, in `.env` or the environment:

```powershell
$env:GROQ_API_KEY = "gsk_..."
```

That single key serves all three jobs — planning, vision and speech — and the
free tier needs no card:

| Job | Model | Free allowance |
|---|---|---|
| Planning | `qwen/qwen3.8-27b` | ~1,000 requests/day |
| Vision | `qwen/qwen3.8-27b` | ~1,000 requests/day |
| Speech | `whisper-large-v3` | 2,000 requests/day |

This replaced Gemini, which allowed only 20 requests per day per model. At
roughly three calls per step, one task could exhaust a day's budget; Groq's
allowance is the difference between one task a day and dozens.

The key is never printed or written to a log — all output passes through a
redactor that strips anything key-shaped.

Without it the agent still starts: it falls back to the local Qwen3-VL model for
vision and a built-in rule-based planner. Speech falls back to Whisper only if a
key is present; without a key the agent prints a warning naming exactly what was
lost and keeps running (typed commands still work).

## Run

```powershell
python agent_step28.py            # start the agent (voice loop)
python agent_step28.py --check    # environment diagnostic, no voice loop
python agent_step28.py --selftest # offline self test
python agent_step28.py --stats    # latency p50/p95 per stage (add --reset to clear)
```

After `pip install -e .` the same commands are available as `qwen-agent`,
`qwen-agent --check`, `qwen-agent --selftest` and `qwen-agent --stats`.

Four launchers are included:

| Launcher | What it does |
|---|---|
| `run-agent.bat` | Starts the agent in a console, using `.venv` when present. |
| `run-agent-silent.vbs` | Starts it with no console window (`pythonw`). |
| `install.ps1` | Creates `.venv`, installs dependencies, writes `.env`, runs `--check`. |
| `start-at-login.ps1` | Adds a Startup shortcut to the silent launcher; `-Remove` deletes it. |

```powershell
.\run-agent.bat
wscript .\run-agent-silent.vbs
powershell -ExecutionPolicy Bypass -File .\start-at-login.ps1
```

`--check` is the one to run first. It answers, in a single command: is the
credential usable, will the model load, can the hotkeys be registered, is the
microphone there, is the action table wired. It exits `0` only if every check
passes.

`--selftest` runs a few hundred offline assertions — the action registry, the
plan parser, the verifier, loop detection, the timeouts, the log sinks, the
direct fast path and the instant answers. It touches no UI and is the fastest
way to confirm a change did not break anything. Run it after every change.

**Typed commands.** The agent reads commands from the console as well as the
microphone. Type a line and press Enter. Typing is an explicit action, so it
wakes a sleeping agent, works when the microphone is dead, and is never dropped
as stale audio. Set `QWEN_AGENT_STDIN=0` to disable it. Under `pythonw` /
`run-agent-silent.vbs` there is no console, so this lane is absent by design.

**Files by voice.** Ask about a file and the answer comes from the disk, with
the real path, in milliseconds:

```
"does report.pdf exist"            -> Yes, the file C:\Users\...\report.pdf, 12 KB exists.
"kya downloads me report.pdf hai"  -> searches Downloads and speaks the path
"find invoice 2026"                -> top matches, exact names first
```

A bare name is searched in Desktop, Downloads and Documents (bounded by depth,
time and result count), or in the folder you named. After a lookup:

```
"open it"     -> opens the found file or folder
"delete it"   -> asks for confirmation first, then moves it to the Recycle Bin
```

Both work in English and Hinglish (`khol do`, `delete kar do`). The lookup
itself needs no model and no Groq key.

**Apps, media and volume.** The same controls in English and Hinglish; the
media keys drive whichever player is in front (browser, Spotify, VLC):

```
"open chrome" / "chrome kholo"          launch or focus it
"close notepad" / "notepad band karo"   close that window
"switch to calculator" / "calculator pe switch karo"
"pause" / "gaana chalao" / "agli gaana" / "pichla gaana"
"volume up" / "awaaz kam karo" / "mute"
"play arijit singh"                    opens a YouTube search for it
```

**Multitasking.** While a task is working, three things still answer
immediately instead of waiting in the queue: questions, media/volume controls
(they press global keys, never the mouse), and job commands. Everything that
touches the mouse or keyboard is queued and runs in order.

```
"what are you doing" / "kya kar rahe ho"     speaks the running task and queue
"cancel job 2" / "job 2 cancel karo"          drops that queued command
"urgent open calculator"                     jumps to the front of the queue
```

**Tray icon (optional).** With `requirements-shell.txt` installed, a tray icon
provides the controls when the agent runs hidden: mute, stop, an opt-in
"Start at login" toggle, and quit. Only one copy can run at a time; a second
launch exits with a message. A watchdog restarts the listening thread if it
ever stops.

**Undo.** Deleting moves items to the Recycle Bin, and `"undo the delete"`
(or `"hata hua file wapas lao"`) restores the last item the agent deleted.

## Speed: what does not need a model

Two paths deliberately bypass the planner, the vision model and the screen
verifier, because in each case the answer is knowable from the machine itself
and asking a model is both slower and less reliable.

**`agent_apps.py` — the direct app fast path.** "Open calculator" used to cost a
planner call, a vision call to decide `OPEN_APP`, and a vision call to confirm a
calculator icon appeared: roughly 7-12 seconds wrapped around a launch that
takes 50 ms. It now resolves the name against a registry of 75 applications and
confirms the result by asking Windows for a window titled `Calculator`, which
takes milliseconds and cannot be fooled by a similar-looking icon.

It is deliberately narrow. Only a curated exact name is accepted, and anything
it does not recognise falls through to the full agent loop unchanged, so it is
an accelerator and never a decision maker. Add an application with one
`register_app(...)` call.

**`agent_assistant.py` — instant answers.** Ten questions answered from the
machine: time, date, day, arithmetic, battery, open windows, the front window,
the clipboard, screen size, volume. No model call, so no quota and no delay. A
model asked the time is usually right and occasionally wrong, and a wrong time
is worse than none, because there is no text to double-check what you were told.
Add a question with one `@register_query(...)` function.

**Planner emits actions, not prose.** A plan step can carry a validated action
(`{"action": "OPEN_APP", "params": {"APP": "chrome"}}`). The validator checks
it against the real action registry — unknown actions, missing parameters and
`DONE`/`STEP_DONE` markers are all rejected — and the engine executes a valid
one directly with no vision call. Anything the validator rejects becomes a
normal vision subgoal, so a bad plan degrades to the old behaviour, never to a
wrong action. "open chrome and search youtube play music" now plans as 4 direct
actions plus one genuinely visual step, instead of 8 prose steps that each cost
a full vision cycle.

**Polling instead of sleeping.** Waiting for a UI used to mean sleeping 0.5s,
looking, sleeping 0.9s and looking again, and for a launch sleeping a further
2.5s. A screen comparison costs about 3 ms, so the agent now watches every 100 ms
and stops at the first difference. The total budget is unchanged, so the worst
case is as patient as before; only the good case got faster.

**Launching no longer blocks on its own output.** `cmd /c start` hands the
program it launches the standard handles, and a GUI program holds them for its
whole life. With those handles on a captured pipe, Python waits to read a pipe
that will not close until the application exits, the 5-second timeout fires, and
a launch that actually worked is reported as refused. It was costing over a
minute per attempt and silently falling back to the slower Windows Search path.
Sending the handles to the null device fixed it: a launch now returns in about
0.1 s.

**A launch is only reported after it is seen.** `OPEN_APP` used to type a name
into Windows Search, press Enter and return success without checking anything.
It now confirms a registry entry by its window or process, and an unregistered
name only becomes success when a matching window or process actually appears.
The raw-target launch is still preserved for unknown names, but an accepted
command is not called a launch. Spoken forms such as "notebook" resolve to
Notepad instead of being searched for literally.

## Controlling it

**Voice.** With the optional local wake word installed, the agent sleeps behind
the on-device model **"hey jarvis"**. Say it and the agent wakes in well under a
second, with nothing uploaded. The acknowledgement is a short local chime, not a
spoken "Yes?", so the microphone is free for the command that follows. While it
is asleep the wake model is the only thing listening: no capture, no
transcription, and no speech request to Groq. Say `Go to sleep` to return to that
state.

Without `openwakeword`, or if the model cannot start, the agent falls back to
transcribing speech and matching a text wake phrase: `Wake up`, `hey jarvis`,
`jarvis`, `hey qwen`, `computer`, `qwen`. Common mishearings (`javis`, `jovis`,
`jervis`) are accepted too, and a single leading word within one edit of
`jarvis` still wakes it. That fallback also costs a Whisper request for every
utterance it hears while asleep.

The bundled openWakeWord model is **"hey jarvis"**, not "hey qwen". A trained
"hey qwen" ONNX model can be supplied through `QWEN_AGENT_WAKE_MODEL_PATH`.

The wake model itself expects 16 kHz audio. The agent asks PyAudio for the real
stream rate and converts other standard hardware rates (44.1 kHz, 48 kHz, and
the other rates listed in `agent_wakeword.SUPPORTED_INPUT_RATES`) to 16 kHz
before scoring. It never relabels a 44.1 kHz buffer as 16 kHz. The converter is
stdlib `audioop` with a NumPy fallback; if neither is usable, or the device
reports an unknown rate, the local wake lane disables itself and the existing
text wake phrase takes over. No model download is involved either way.

While the agent is working, the microphone keeps listening. A genuinely new
command is **queued** behind the task in progress, so a slow plan is never
thrown away by a second request. Up to three commands wait; the oldest is
dropped if the queue fills. Repeating the command that is already running is
ignored for 8 seconds, and a repeat that is already queued is not added twice.
Only an explicit `stop`/`cancel`, `go to sleep`, `F8`, or shutdown interrupts a
task.

The agent answers out loud by default: a beep and “Okay.” when a command
starts, “Queued.” when one waits, and a short spoken result when it finishes.
Questions are answered too. Ask about the time, battery, windows, or what is on
screen and the answer comes from the machine in milliseconds. Other questions
are answered by the chat model, but only when the utterance is addressed to the
assistant (wake word) or within the follow-up window after a wake or an answer,
so ordinary room conversation is not uploaded. Say `my name is ...` once and it
is remembered in `agent_profile.json`.

**If it never hears you.** `--check` reports the input device and a capture
level for `microphone capture`. An open device is not proof of audio: if that
level is near `0.00000`, Windows is delivering silence. Check the laptop's
mic-mute key (F4 on many Lenovo models), Settings → Privacy & security →
Microphone, and the Realtek/Nahimic input controls. The startup line names the
actual default endpoint, and every no-speech decision logs the VAD engine, input
level, frames read, read failures and the last stream error, so a quiet room can
be told apart from a gate set too high or a device that delivered nothing.
`QWEN_AGENT_MIC_DEVICE` pins a different input; list the indexes with
`python -c "import speech_recognition as sr; print(list(enumerate(sr.Microphone.list_microphone_names())))"`.

**When the microphone dies.** A `stream.read` exception is counted as a device
failure, not as silence. The listener reopens the device with capped backoff.
If every retry fails, it publishes `UNHEALTHY`, prints a clear
`VOICE INPUT IS UNAVAILABLE` message and says so aloud; the agent keeps running
for hotkeys, typed input and shutdown, but it stops claiming to listen and will
not execute commands that were queued before the failure. Typing a command in
the console is still accepted, because it does not depend on the microphone.
A recovered stream returns the state to `LISTENING` automatically.

**Global hotkeys.** These work whether or not the agent is awake, and are
registered through the Win32 `RegisterHotKey` API — no pip package, no
administrator rights.

| Key | Action |
|---|---|
| `F7` | Mute or unmute the microphone |
| `F8` | Stop the current task and go to sleep |
| `F9` | Wake up |
| `Ctrl+F8` | Shut the agent down |

`F7` is the privacy switch. The microphone is always open so a new command can
interrupt a running task, and a hotkey is the only way to be *certain* of
silence without closing the program. Mute is enforced at the single point where
audio is captured, so no other route can bypass it.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | — | The one cloud key: planning, vision and speech. Put it in `.env` or the environment. Set `QWEN_AGENT_VISION=local` to keep screenshots on this machine. Without the key everything falls back to local, and speech is unavailable. |
| `QWEN_AGENT_ENV_FILE` | `.env` | Path to the configuration file read at startup. Real environment variables always override it. |
| `QWEN_AGENT_TTS` | `on` | `on` lets the agent speak its answers through Windows SAPI. Offline, no key. Set `0` for silent operation. |
| `QWEN_AGENT_TTS_RATE` | `175` | Speech rate, in the SAPI scale. |
| `QWEN_AGENT_TTS_VOLUME` | `100` | Speech volume, 0-100. |
| `QWEN_AGENT_TTS_VOICE` | `0` | Index into the installed SAPI voices. `--check` lists them. |
| `QWEN_AGENT_COMMAND_DEDUP` | `8` | Seconds during which repeating the running command is ignored instead of queued. |
| `QWEN_AGENT_PENDING_COMMANDS` | `3` | Maximum commands waiting behind the running task. The oldest is dropped when the queue is full. |
| `QWEN_AGENT_CHAT` | `1` | Answer addressed questions with the chat model. `0` keeps only the instant local answers. |
| `QWEN_AGENT_CHAT_MODEL` | planner model | Model used for conversational replies. Defaults to `QWEN_AGENT_PLANNER_MODEL`. |
| `QWEN_AGENT_CHAT_TIMEOUT` | `20` | Soft timeout in seconds for one chat reply. |
| `QWEN_AGENT_CHAT_HISTORY` | `8` | Conversation turns kept for follow-up questions. |
| `QWEN_AGENT_PROFILE` | `agent_profile.json` | Where the remembered user name is stored. |
| `QWEN_AGENT_USER_NAME` | — | Sets the user's name directly, overriding the profile file. |
| `QWEN_AGENT_VOICE_PAUSE` | `1.2` | Seconds of quiet before the listener decides you stopped talking. Must be at least `QWEN_AGENT_VOICE_SILENCE`. |
| `QWEN_AGENT_VOICE_SILENCE` | `1.0` | Seconds of silence kept on each side of the recording. Clamped to `QWEN_AGENT_VOICE_PAUSE`; SpeechRecognition asserts that ordering. |
| `QWEN_AGENT_MIC_DEVICE` | `-1` | Input device index; `-1` uses the system default. Set a PyAudio index to pin a headset or USB microphone. `--check` reports the device and its capture level, including digital silence. |
| `QWEN_AGENT_MIC_RETRIES` | `5` | Consecutive microphone reopen attempts before the listener reports `UNHEALTHY`. |
| `QWEN_AGENT_MIC_ERROR_LIMIT` | `5` | Consecutive microphone read/device failures inside one session before the stream is treated as dead and reopened. Transcription-service failures use a separate counter and never reopen the microphone. |
| `QWEN_AGENT_TRANSCRIPTION_BACKOFF_MAX` | `30` | Maximum seconds between retries when the transcription service is unavailable. Service failures are reported as `DEGRADED` but do not exhaust the microphone recovery budget. |
| `QWEN_AGENT_WAKE_PHRASE` | `wake up` | Primary spoken name that wakes the agent when the local wake stack is unavailable. |
| `QWEN_AGENT_WAKE_ALIASES` | `wake up,wake-up,wakeup,hey jarvis,jarvis,javis,jovis,jervis,hey qwen,hey assistant,computer,qwen` | Spoken aliases (comma separated) that also wake the agent on the text path. |
| `QWEN_AGENT_START_AWAKE` | `0` | Start awake (`1`) instead of waiting for the wake phrase. |
| `QWEN_AGENT_LOCAL_WAKE` | `auto` | `auto`/`on` run the on-device wake word while asleep; `off` keeps the text wake phrase. |
| `QWEN_AGENT_WAKE_MODEL` | `hey jarvis` | Bundled openWakeWord model name. `hey qwen` is not bundled. |
| `QWEN_AGENT_WAKE_MODEL_PATH` | — | Path to a custom ONNX wake model, for example a trained "hey qwen". |
| `QWEN_AGENT_WAKE_SENSITIVITY` | `0.5` | Score that fires the wake word; lower is more eager. |
| `QWEN_AGENT_WAKE_FRAME_MS` | `80` | Audio block fed to the wake model. 80 ms is exactly 1280 samples at 16 kHz. |
| `QWEN_AGENT_WAKE_VAD_THRESHOLD` | `0.5` | openWakeWord's own VAD threshold. |
| `QWEN_AGENT_WAKE_FOLLOWUP` | `8` | Seconds a follow-up command remains acceptable after waking. |
| `QWEN_AGENT_VAD_ENGINE` | `auto` | `auto`, `energy`, `webrtc`, `silero`, or `off`. `auto` uses every engine it can load. |
| `QWEN_AGENT_VAD_VOTE` | `or` | How disagreeing engines combine: `or`, `and`, `quorum2`, `priority`. `or` is deliberate — a wasted transcription is cheap, a missed command is not. |
| `QWEN_AGENT_VAD_THRESHOLD` | `0.5` | Silero's speech probability threshold. |
| `QWEN_AGENT_VAD_ENERGY_THRESHOLD` | `0.02` | The level gate in front of the models, as a fraction of full scale (0.02 ≈ −34 dBFS). |
| `QWEN_AGENT_VAD_FLOOR_FACTOR` | `2.5` | Multiplied by the ambient level measured at startup, so a machine next to a fan gets a higher floor. Clamped at 0.05. |
| `QWEN_AGENT_VAD_MIN_SPEECH_MS` | `250` | Minimum speech length before transcription. |
| `QWEN_AGENT_VAD_MIN_SILENCE_MS` | `700` | Trailing silence that ends capture. |
| `QWEN_AGENT_VAD_ONSET_FRAMES` | `2` | Consecutive positive frames before speech is declared to have started. |
| `QWEN_AGENT_VAD_PREROLL_MS` | `96` | Audio kept before speech onset, fed to the models and kept in the capture so the first word is not clipped. |
| `QWEN_AGENT_VAD_HANGOVER_MS` | `200` | Continued feeding after speech ends, so the model's state decays instead of being cut. |
| `QWEN_AGENT_VAD_WEBRTC_MODE` | `1` | WebRTC aggressiveness, 0 (lenient) to 3 (strict). |
| `QWEN_AGENT_VAD_WEBRTC_FRAME_MS` | `20` | WebRTC requires exactly 10, 20 or 30 ms. |

The three engines answer different questions, which is why the level gate runs
in front of them rather than being one of them. Measured on this machine:

| | digital silence | white noise ±5 to ±300 | a voice |
|---|---|---|---|
| level gate (`energy`) | rejects | rejects | accepts |
| WebRTC | rejects | **accepts** | accepts |
| Silero | rejects | rejects | accepts |
| cost per frame | 40 µs | 12 µs | 1.6 ms |

WebRTC is a *voice* detector, not a noise gate — its GMM was trained on speech
and broadband noise resembles it enough spectrally that it reports "voiced".
It is excellent at telling a person from a machine, and it is the cheapest
engine here, but it is never what decides silence.
| `QWEN_AGENT_VAD_SILERO_REF` | — | Pin Silero to a tag. Unset follows the default branch, which is fetched and executed with `trust_repo=True`. |
| `QWEN_AGENT_CAPTURE_RATE` | `16000` | Microphone rate. Silero and WebRTC refuse anything outside 8/16/32/48 kHz; at 44100 Hz — this machine's hardware default — both switch themselves off. |
| `QWEN_AGENT_CAPTURE_ENGINE` | `auto` | Which engines drive capture. `off` or `sr` hands the decision to SpeechRecognition. |
| `QWEN_AGENT_CAPTURE_FRAME_MS` | `32` | Frame size for the capture loop. 32 ms is Silero's native window. |
| `QWEN_AGENT_CAPTURE_TIMEOUT` | `1.0` | Seconds to wait for speech to begin before giving up. |
| `QWEN_AGENT_CAPTURE_MAX_SECONDS` | `20` | Hard ceiling on one utterance. |
| `QWEN_AGENT_FAST_PATH` | `1` | Set `0` to disable the local fast paths: open/close/focus a known app or window, open a URL, and web search. |
| `QWEN_AGENT_CONFIRM_TIMEOUT` | `15` | Seconds a spoken confirmation waits before **cancelling**. Silence means no. The clock starts after the prompt finishes, so a long prompt does not consume the answer window. |
| `QWEN_AGENT_CONFIRM_PROMPT_WAIT` | `30` | Maximum seconds to wait for the spoken prompt to finish before starting the answer clock. Bounded so a stalled TTS device cannot hang the confirmation. |
| `QWEN_AGENT_VISION` | `cloud` | `cloud` sends screenshots to Groq; `local` uses the bundled Qwen3-VL-2B. See the privacy note below. |
| `QWEN_AGENT_VISION_MODEL` | `qwen/qwen3.8-27b` | Vision model. The fallback chain is tried when a name is retired or unavailable. |
| `QWEN_AGENT_VISION_TIMEOUT` | `60` | Seconds allowed for one cloud vision call. |
| `QWEN_AGENT_VISION_RETRY` | `1` | After a vision timeout, retry once at a smaller image before using the local fallback. Set `0` to skip the retry. |
| `QWEN_AGENT_PLANNER_MODEL` | `qwen/qwen3.8-27b` | Planner model. Uses no reasoning tokens, so it answers in ~0.2s. |
| `QWEN_AGENT_WHISPER_MODEL` | `whisper-large-v3` | Speech model. `whisper-large-v3-turbo` is faster and cheaper but less accurate. |
| `QWEN_AGENT_MODEL` | this machine's HF cache | Folder holding the Qwen3-VL snapshot. |
| `QWEN_AGENT_MAX_STEPS` | `20` | Maximum steps for one task. |
| `QWEN_AGENT_MAX_RETRIES` | `3` | Retries for a single action. |
| `QWEN_AGENT_MAX_UNKNOWNS` | `3` | Re-observations of an UNKNOWN outcome before the task stops as `UNVERIFIED`. |
| `QWEN_AGENT_MAX_RECOVERY` | `3` | Recovery attempts after a failed step. |
| `QWEN_AGENT_TASK_TIMEOUT` | `600` | Wall-clock seconds for one whole task. |
| `QWEN_AGENT_LOG_LEVEL` | `info` | Set `debug` for per-step detail. |
| `QWEN_AGENT_LOG_DIR` | `logs` | Where the daily log and task transcripts are written. |
| `QWEN_AGENT_LOG_MAX_BYTES` | `5000000` | Rotate the daily log before a write would take it past this size. `0` disables rotation. |
| `QWEN_AGENT_LOG_BACKUPS` | `5` | Rotated daily-log files kept (`.1` … `.N`). |
| `QWEN_AGENT_TASK_LOG_KEEP_DAYS` | `14` | Delete task transcripts older than this. `0` disables age pruning. |
| `QWEN_AGENT_TASK_LOG_KEEP_COUNT` | `200` | Keep at most this many task transcripts. `0` disables count pruning. |
| `QWEN_AGENT_STDIN` | `1` | Read typed commands from the console as a fallback for a dead microphone. `0` disables it. |
| `QWEN_AGENT_PERMANENT_DELETE` | `0` | **Unsafe override.** `DELETE_FILE` / `DELETE_PATH` move items to the Recycle Bin by default; set `1` to erase permanently. |
| `QWEN_AGENT_GOOGLE_FALLBACK` | `0` | **Opt-in.** Allow the unofficial, unencrypted Google speech endpoint when Whisper fails. Off by default. |
| `QWEN_AGENT_AUDIT` | `1` | Write one JSON line per executed action to `logs/audit.jsonl` (params redacted). `0` disables it. |
| `QWEN_AGENT_CONFIRM_ALL` | off | Ask before *every* action, not just sensitive ones. This includes the local fast paths (open/close/focus an app, open a URL, web search). |
| `QWEN_AGENT_SKIP_CONFIRMATION` | off | **Unsafe testing override.** Disable all confirmation prompts, including sensitive actions and terminal/Run-dialog input. Takes precedence over `QWEN_AGENT_CONFIRM_ALL` if both are set. |

Example — a cautious run with verbose logging and a short leash:

```powershell
$env:QWEN_AGENT_LOG_LEVEL = "debug"
$env:QWEN_AGENT_CONFIRM_ALL = "1"
$env:QWEN_AGENT_TASK_TIMEOUT = "180"
python agent_step28.py
```

## Privacy: what leaves this machine

`QWEN_AGENT_VISION` defaults to `cloud`, and this is worth reading once before
you rely on it.

- **`cloud` (default).** A screenshot of the real desktop is uploaded to Groq
  on every decision, every verification and every recovery. Whatever is on
  screen goes with it — open email, files, browser tabs, private messages. The
  planner has always sent your command text; this extends that to pixels.
- **`local`.** Screenshots stay on this machine and the bundled Qwen3-VL-2B
  answers. Nothing is uploaded. Accuracy is lower, which is why it is no longer
  the default, but the images never move.

In both modes a cloud failure falls back to the local model, so a network
outage costs accuracy rather than the task. To keep images local but still fix
malformed actions, run `local` and consider raising
`QWEN_AGENT_DECISION_TOKENS` if answers are being cut short.

### Voice

Audio is handled separately from pixels, and by default it is *not* local.

| What | Where it goes |
|---|---|
| The recording of every utterance you speak | `https://api.groq.com/openai/v1/audio/transcriptions` (Whisper), sent on every command |
| The recording, again, on fallback — **only if you opt in** | `http://www.google.com/speech-api/v2/recognize` — **plain HTTP**, using a key hardcoded inside SpeechRecognition |
| The Silero model, once | `https://github.com/snakers4/silero-vad` — fetched by `torch.hub` and executed with `trust_repo=True` |

The Google fallback is **off by default**. When Whisper fails, the agent reports
that speech is unavailable rather than silently sending your audio to an
unencrypted endpoint with someone else's key. Set `QWEN_AGENT_GOOGLE_FALLBACK=1`
only if you accept that trade-off. `--check` states which mode is active.

Voice activity detection itself is entirely local — no audio leaves the machine
to decide whether you are speaking.

## Reliable control (Phase 3)

Every action now ends in one of three states, not two:

- **SUCCESS** — the result is proven, either by reading Windows/filesystem state
  or by a corroborated screen check.
- **FAILURE** — reliable evidence contradicts the expected result.
- **UNKNOWN** — the result cannot be established. A missing screenshot, a vision
  timeout or an unreadable verifier answer is UNKNOWN, never FAILURE.

An UNKNOWN outcome is re-observed without re-running the action. If it stays
unknown, the task stops as `UNVERIFIED` rather than repeating a click, a
keystroke or a form submission that may already have happened. Automatic
recovery is only offered for actions marked repeatable, and never for an action
whose outcome was UNKNOWN.

The cheap automatic repairs are context-aware. Escape is offered only when the
foreground window is identified and is not a terminal, because Escape there is
a command, not a dismissal. Refresh and Go Back are offered only in a browser.
Wait, retry, window switching and Windows Search remain general repairs.

A planner `WAIT` is a one-shot settle hint, not a permanent plan. It runs once,
counts against the subgoal's step budget, and the engine then asks the model for
a real action. A step that can only wait fails on that budget instead of
consuming the whole task's steps.

**Programmatic evidence.** File creation/deletion/rename/copy/move, folder
creation, application windows, closed windows and `UIA_SET_TEXT` are checked
against the operating system first. A screenshot is only used when the answer
cannot be read directly.

**Optional UI Automation.** With `uiautomation` installed, six extra actions are
available: `UIA_LIST_CONTROLS`, `UIA_FIND_CONTROL`, `UIA_GET_CONTROL`,
`UIA_WAIT_FOR_CONTROL`, `UIA_CLICK_CONTROL` and `UIA_SET_TEXT`. They address a
control by `NAME` or `AUTOMATION_ID`, so the agent does not have to guess a
coordinate. Mutating actions require a meaningful locator and refuse ambiguous,
disabled, offscreen or password targets. `UIA_SET_TEXT` never reads or logs a
password value.

UIA is not a replacement for vision: some applications expose few controls, and
browser pages are not driven through DOM/CDP. Browser window lookup keeps the
existing title-safety rule, so a normal tab's page title is not treated as a
window locator; target the browser window (or an app-mode window) instead, and
in-page controls are available only when the browser exposes them through UIA.
If the package is absent, the actions are hidden and the agent starts normally.
All UIA calls run on one dedicated daemon worker. A call that overruns its
budget marks the backend wedged; the agent does not start a second worker beside
a call that may still be touching the desktop.

**Password-field gate for `TYPE` and `PASTE`.** Before either action, the
currently focused control is classified through UIA. A password field is refused
outright. When the status cannot be determined, the action is treated as unsafe:
it needs an explicit confirmation, and is refused when confirmations are
disabled. The focused control is checked again immediately before the keys are
sent, so a focus change while a prompt is open cannot bypass the decision. This
covers applications that expose focus and `IsPassword` through UI Automation. A
terminal password prompt is a text control, not a UIA password field, so this
gate cannot identify it; such input stays covered by the existing terminal/Run-
dialog confirmation rule. An application that exposes neither focus nor
`IsPassword` is UNKNOWN and follows the confirmation/refusal path rather than
being assumed safe. `Ctrl+V` sent through `HOTKEY` is not the `PASTE` action and
is outside this gate.

The agent never elevates itself. It runs with the permissions you started it
with, and Windows will still show its own UAC prompt for anything that needs
administrator rights.

## Safety

The agent drives your real desktop, so it is deliberately conservative:

- `pyautogui.FAILSAFE` is on. Slam the mouse into any screen corner to abort
  immediately.
- Destructive actions ask first: `LOCK_PC`, `SHUTDOWN_PC`, `RESTART_PC`, and
  every file create / rename / copy / move / delete. Set
  `QWEN_AGENT_CONFIRM_ALL=1` to be asked about everything, including the local
  fast paths. `QWEN_AGENT_SKIP_CONFIRMATION=1` disables the prompts for testing;
  it is unsafe, and it wins if both variables are set.
- There is no unrestricted model-visible shell action. `RUN_COMMAND` is not in
  the registry and is not advertised to the model. If the agent types into a
  terminal or the Run dialog, that input is confirmed first, because text there
  becomes a command. A foreground window that cannot be identified is treated
  as unsafe, not as harmless.
- Mutating UIA actions are confirmed when the resolved target is a terminal, the
  Run dialog, a password field, a destructive-looking control, or a window that
  cannot be identified. The prompt names the real window and control, and the
  target is pinned by fingerprint so a control that changes after approval is
  refused. Password fields are never filled and their values are never read or
  logged.
- `TYPE` and `PASTE` refuse a focused password field. If the focused control's
  password status cannot be determined, the action requires an explicit
  confirmation and is refused under `QWEN_AGENT_SKIP_CONFIRMATION`. The status is
  checked again immediately before input, so moving focus during a prompt cannot
  bypass the decision. Terminal password prompts are not UIA password fields and
  remain covered only by the existing terminal/Run-dialog confirmation rule.
  `HOTKEY` with `ctrl+v` is not covered by the `PASTE` gate.
- **A spoken confirmation is spoken aloud, and silence cancels.** The prompt
  used to be printed only, which is useless to a user who is not looking at the
  screen, and the wait used to be unbounded. It is now spoken, and bounded by
  `QWEN_AGENT_CONFIRM_TIMEOUT` after which the action is **refused**. The
  timeout starts after the prompt has finished playing (or after a bounded wait
  if TTS stalls), because capture shares the speaker's lock and the user cannot
  answer over the prompt. Failing towards "no" is the only safe direction when
  nobody answered.
- **A confirmation can actually be answered.** "yes" and "no" are single words
  with no verb, so the intent gate refused them as instructions, and no answer
  could ever reach a pending prompt. Every destructive action therefore hung
  forever and could be neither approved nor cancelled by voice. An answer is
  now recognised as an answer, while outside a pending confirmation "yes" is
  still correctly ignored as chatter.
- **The agent cannot hear itself.** The microphone is always open, so speech
  output and audio capture share a lock. Without it the agent would transcribe
  its own voice and could approve its own deletion.
- Nothing runs forever. Every task has a step budget, a retry budget, a
  recovery budget and a wall-clock timeout.
- If the screen stops changing, or the same action repeats with no effect, or
  the model starts flip-flopping between two actions, the agent stops and
  reports rather than continuing.
- An unproven `DONE` is not accepted. The agent must show the goal is
  actually achieved before it claims success.
- An `UNKNOWN` outcome is not treated as a failure and is not automatically
  retried. The agent re-observes within a bound, then stops as `UNVERIFIED`
  rather than risk applying a side effect twice.
- The agent never auto-elevates. It runs at the permissions it was started with;
  Windows still controls any UAC prompt.

## Known limitations

- **Windows 11 and Python 3.12 only.** The Win32 layer, DPI handling, SAPI
  speech and the launchers are Windows-specific.
- **Cloud vision sends pixels.** That is the default because it is far more
  accurate; use `QWEN_AGENT_VISION=local` to keep screenshots on the machine.
- **Coordinates are estimates.** The model reads a downscaled screenshot; the
  executor scales and offsets it to the real virtual desktop, but a very small
  target on a very large multi-monitor span can still be missed. UIA actions
  avoid this where an application exposes controls.
- **Mixed-DPI multi-monitor is best-effort.** Windows reports the virtual
  desktop in physical pixels once the process is per-monitor DPI aware; a
  monitor with unusual scaling can still shift a click by a few pixels.
- **UIA coverage varies.** Some apps expose few controls, and browser pages are
  not driven through DOM/CDP. Missing controls fall back to vision.
- **No general shell.** This is deliberate. Terminal and Run-dialog input is
  confirmed, and there is no model-visible `RUN_COMMAND`.
- **Speech needs a key** unless the Google fallback is explicitly enabled. The
  local wake word is optional; without it, waking costs a transcription.

## Logs

| File | Contents |
|---|---|
| `logs/agent_<timestamp>.log` | Session-wide events. |
| `logs/tasks/<timestamp>_<goal>.log` | One full transcript per task. |
| `logs/latency.json` | Bounded stage timings behind `--stats`. |
| `logs/audit.jsonl` | One JSON line per executed action, with sensitive parameters redacted. |

Both live under `QWEN_AGENT_LOG_DIR`. The daily log rotates at
`QWEN_AGENT_LOG_MAX_BYTES` and keeps `QWEN_AGENT_LOG_BACKUPS` older files; task
transcripts are pruned after `QWEN_AGENT_TASK_LOG_KEEP_DAYS` days or
`QWEN_AGENT_TASK_LOG_KEEP_COUNT` files. Neither can grow without bound.

Secrets are redacted before anything is written. Dictated text payloads such as
`type ...` and `paste ...` are replaced with a length marker in command logs,
action descriptions, confirmation previews and model-answer debug output; the
action still receives the original text. Password values are never read or
logged, and a `TYPE` failure reports the action without quoting the text.

## Layout

| File | Responsibility |
|---|---|
| `agent_step28.py` | Entry point: config, planning, action registry, decision loop, verification, recovery, voice, hotkeys, `--check` / `--selftest`. |
| `agent_state.py` | The task data model — `TaskStatus`, `Subgoal`, `ScreenState`, `TaskState`. Pure state, no dependencies. |
| `agent_evidence.py` | Three-valued evidence read from Windows/filesystem/UIA before asking a vision model. |
| `agent_uia.py` | Optional UI Automation adapter, one bounded daemon worker, fake backend for tests, and the six `UIA_*` actions. |
| `agent_windows.py` | Win32 layer — window list/activate/move/snap, clipboard, volume, power, recycle bin, terminal/Run-dialog risk classification. |
| `agent_files.py` | File operations — list, glob and content search, newest/oldest, create, copy, move, delete. |
| `agent_browser.py` | Browser control — detect browsers, open URL/search/private window, navigation and page shortcuts. |
| `agent_hotkeys.py` | `GlobalHotkeys`, a thread-based `RegisterHotKey` wrapper. |
| `agent_vad.py` | Voice activity detection: the energy gate plus WebRTC and Silero when available, with vote/priority fusion. |
| `agent_wakeword.py` | On-device openWakeWord lane, 16 kHz conversion, and graceful fallback to the text wake phrase. |
| `agent_apps.py` | The direct app fast path: a registry of 75 launchable applications and window/process confirmation. Contributes no action of its own — it reuses `OPEN_APP`. |
| `agent_assistant.py` | Instant answers answered from the machine, with no model call. |
| `agent_speech.py` | Speech output via Windows SAPI: a background queue, barge-in, and the lock that stops the agent hearing itself. |
| `agent_tray.py` | Optional tray icon: mute, stop, opt-in start-at-login toggle, quit. |

Packaging and delivery live alongside the code: `pyproject.toml` (package
metadata and the `qwen-agent` entry point), `install.ps1`, `start-at-login.ps1`,
`run-agent.bat`, `run-agent-silent.vbs`, `.env.example`, the split
`requirements*.txt` files, the offline suite behind `--selftest`, and a Windows
GitHub Actions workflow in `.github/workflows/ci.yml`.

Each capability module publishes its own actions when imported, so adding a
capability does not mean editing the main file's action table. Every action —
core or module — dispatches through one registry, so a rename cannot leave an
action registered but unreachable.

## License

MIT. See `LICENSE`.
