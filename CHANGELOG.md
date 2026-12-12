# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Latency metrics: speech-to-text, planning and whole-task durations are
  recorded per command, and `--stats` prints p50/p95/max per stage next to its
  budget (`--stats --reset` clears them). Samples are bounded and stored in
  `logs/latency.json`.
- Spoken file lookup: "does report.pdf exist" (or "kya downloads me
  report.pdf hai") answers from the disk with the real path, in milliseconds.
  Bare names are searched in Desktop, Downloads and Documents with a bounded
  depth, time and result count.
- File follow-ups after a lookup: "open it" opens the found item, and
  "delete it" is rewritten to an explicit path so the normal confirmation and
  Recycle Bin rules still apply. English and Hinglish forms are accepted.
- Generic media, volume and app fast paths in English and Hinglish: pause /
  next / previous, volume up / down / mute, and `kholo` / `band karo` /
  `switch karo` for any app. Media keys are app-agnostic. "Play X" opens a
  YouTube search for X.
- Multitasking: while a task runs, media/volume controls and job commands
  answer immediately instead of queueing. `"what are you doing"` lists the
  running task and queue, `"cancel job N"` drops a queued command, and an
  `urgent ...` prefix jumps to the front.
- Assistant shell: a single-instance mutex, a listening-thread watchdog, and
  an optional tray icon (mute, stop, opt-in start-at-login, quit) via
  `requirements-shell.txt`.
- Audit trail: one JSON line per executed action in `logs/audit.jsonl`, with
  dictated text redacted (`QWEN_AGENT_AUDIT=0` disables it).
- Undo: `"undo the delete"` restores the last item the agent moved to the
  Recycle Bin.

## [1.0.0] - 2026-12-11

First portable release. The agent plans with Groq, sees the screen with Groq
or a local Qwen3-VL fallback, and verifies every screen-changing action.

### Added

- `.env` configuration, read before any setting; real environment variables
  still win. `.env.example` documents every supported option.
- Typed console commands as a fallback when the microphone is unavailable.
  Typing is deliberate input, so it wakes a sleeping agent and is never
  dropped as stale audio (`QWEN_AGENT_STDIN`).
- `qwen-agent` console entry point and `pyproject.toml` packaging.
- Windows launchers: `run-agent.bat`, `run-agent-silent.vbs`, `install.ps1`
  and `start-at-login.ps1`.
- Windows GitHub Actions CI, and a self-describing failure annotation for
  each failed self-test check.
- Split optional dependencies: core `requirements.txt`, plus
  `requirements-local.txt`, `requirements-uia.txt`, `requirements-wake.txt`
  and `requirements-vad.txt`.
- MIT `LICENSE`.
- `QWEN_AGENT_LOG_DIR`, log rotation (`QWEN_AGENT_LOG_MAX_BYTES`,
  `QWEN_AGENT_LOG_BACKUPS`) and task-transcript retention
  (`QWEN_AGENT_TASK_LOG_KEEP_DAYS`, `QWEN_AGENT_TASK_LOG_KEEP_COUNT`).
- `QWEN_AGENT_VISION_RETRY`: one smaller-image retry after a vision timeout.
- Doctor checks for the virtual desktop, DPI awareness, PyAudio, the resolved
  model source and the Google speech fallback state.

### Changed

- Coordinates are now DPI-aware and mapped from the screenshot the model
  saw to the full virtual desktop, so multi-monitor and scaled displays work.
  Mouse actions use Win32 `SetCursorPos` + `mouse_event`; PyAutoGUI is the
  fallback. Planner-chosen coordinate actions are rejected so the vision loop
  must look at the screen first.
- `pyaudio` is an explicit core dependency; SpeechRecognition does not install
  it.
- The local vision model path is resolved from the Hugging Face cache
  (`huggingface_hub`, with a cache scan fallback) instead of a hardcoded path.
- `torch`, `transformers` and `bitsandbytes` are imported lazily, so a
  cloud-only install starts without the local model stack.
- Default vision timeout raised from 30 s to 60 s.
- PyAudio is imported only for real capture, so the wake-word lane's
  conversion path is testable without a microphone stack.

### Fixed

- Self-tests are independent of the host screen size, of an unset Groq key,
  and of an installed microphone stack.
- Self-tests redirect logs to a temporary root, so CI runs leave no
  transcripts behind.

### Security

- The Google speech fallback is now **opt-in** (`QWEN_AGENT_GOOGLE_FALLBACK=1`,
  default off). When Whisper fails, the agent reports speech as unavailable
  instead of silently sending audio to an unencrypted endpoint with a
  hardcoded third-party key.
- `DELETE_FILE` and `DELETE_PATH` move items to the Recycle Bin by default.
  Permanent erasure requires the explicit `QWEN_AGENT_PERMANENT_DELETE=1`
  override, and a failed Recycle Bin operation is reported as a failure
  rather than silently retried as a permanent delete.
- Password-field gating for `TYPE`/`PASTE`, terminal/Run-dialog confirmation,
  and spoken confirmations that fail towards "no" remain in force.

[Unreleased]: https://github.com/sankeygit/Virtual-Laptop-Controller/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/sankeygit/Virtual-Laptop-Controller/releases/tag/v1.0.0
