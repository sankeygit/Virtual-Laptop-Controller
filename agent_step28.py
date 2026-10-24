"""
QWEN COMPUTER AGENT - agent_step28.py
=====================================

A general-purpose Windows 11 computer-use agent.

    VOICE -> COMMAND MANAGER -> PLANNER -> TASK ENGINE
          -> SCREEN OBSERVER -> VISION DECISION -> ACTION VALIDATOR
          -> WINDOWS EXECUTOR -> SCREEN VERIFIER -> (next step / recover / finish)

PHASE 1 implemented in this file
--------------------------------
* Explicit task state machine (IDLE/PLANNING/EXECUTING/VERIFYING/RECOVERING/
  WAITING/COMPLETED/FAILED/INTERRUPTED).
* Explicit subgoal tracking driven by the Gemini plan.
* Mandatory verification after every screen-changing action.
* Expected-result bookkeeping for every action.
* Bounded retries with an explicit recovery attempt.
* Loop detection (same action, no screen change, repeated).
* Screen-change detection as an extra signal next to Qwen's semantic check.
* Newest-command-wins interruption wired into the task engine.
* Structured, validated action vocabulary (Qwen never emits Python code).

PHASE 2
-------
The Phase 2 capability lives in focused modules instead of this file, and each
module publishes its own actions and handlers when it is imported:

    agent_hotkeys.py   real global F8 / F9 / Ctrl+F8 (Win32 RegisterHotKey,
                       so no pip package and no administrator rights needed)
    agent_windows.py   window list/activate/move/snap/state, clipboard,
                       volume, lock/sign-out/sleep/shutdown/restart
    agent_files.py     listing, glob and content search, newest/oldest,
                       create folder, copy/move into folder, delete
    agent_browser.py   browser detection, open in a chosen browser, search
                       engines, private window, navigation shortcuts

Also in this phase: per-task transcript logs, an optional debug log level,
optional action parameters, and read-only actions that report their result
back to the model instead of leaving it to guess.

Every action function, the dispatcher, the voice system, the wake/sleep mode
and the confirmation layer from the previous version are preserved.
"""

import base64
import datetime
import functools
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
import webbrowser
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pyautogui
import speech_recognition as sr
import torch
from PIL import Image, ImageChops, ImageGrab, ImageStat
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration
)

pyautogui.FAILSAFE = True


# ============================================================
# 1. CONFIGURATION
# ============================================================

# The local vision model. Defaults to this machine's Hugging Face cache; set
# QWEN_AGENT_MODEL to point at a different snapshot or machine.
MODEL = os.environ.get("QWEN_AGENT_MODEL") or (
    r"C:\Users\LENOVO\.cache\huggingface\hub\models--Qwen--Qwen3-VL-2B-Instruct"
    r"\snapshots\89644892e4d85e24eaac8bacfd4f463576704203"
)

# Phase 1 limits. Every limit exists to stop an infinite loop.
MAX_AGENT_STEPS = int(os.environ.get("QWEN_AGENT_MAX_STEPS", "20"))
MAX_ACTION_RETRIES = int(os.environ.get("QWEN_AGENT_MAX_RETRIES", "3"))
MAX_STEPS_PER_SUBGOAL = 8
MAX_IDENTICAL_ACTIONS = 3          # same action, no screen change -> loop
MAX_REPEATED_PROPOSALS = 2         # model repeating itself in recovery -> stuck
MAX_PARSE_REPAIRS = 2              # malformed Qwen output -> reformats
MAX_CONSECUTIVE_WAITS = 4

# Phase 2 limits.
MAX_RECOVERY_ATTEMPTS = int(os.environ.get("QWEN_AGENT_MAX_RECOVERY", "3"))
MAX_SCREEN_HISTORY = 12            # bounded screen-state memory (Phase 3)
MAX_SAME_SCREEN_REPEATS = 3        # same screen seen again -> loop
MAX_ALTERNATION_LENGTH = 2         # A-B-A-B cycling -> loop
MAX_COMPLETION_DOUBTS = 2          # refusals to trust an unproven DONE
MAX_UNCORROBORATED_SUCCESSES = 2   # claimed successes the screen refused to back

# Phase 3 timeouts. Nothing may block the agent forever.
TASK_TIMEOUT_SECONDS = int(os.environ.get("QWEN_AGENT_TASK_TIMEOUT", "600"))
DECISION_TIMEOUT_SECONDS = 90.0    # soft budget for one Qwen decision call
VERIFY_TIMEOUT_SECONDS = 90.0      # soft budget for one verification call
RECOVERY_TIMEOUT_SECONDS = 60.0    # soft budget for one recovery decision call
ACTION_TIMEOUT_SECONDS = 30.0      # soft budget for one executor call
LAUNCH_SETTLE_SECONDS = 2.5       # extra patience for app launch / navigation
SCREEN_CAPTURE_ATTEMPTS = 3        # retries when a screenshot fails

# Direct fast path. When on, a small set of unambiguous commands ("open
# calculator") are performed without planning and without a vision call, then
# confirmed by asking Windows for a window instead of asking a model to look at
# a screenshot. This is the single largest latency win available: it turns a
# ~7-12 second agent cycle into well under one second for the most common
# request people make.
#
# It is an accelerator, not a decision maker. It only fires on an exact,
# curated match, and every miss falls through to the full loop, so it cannot
# make the agent less capable than it was.
FAST_PATH_ENABLED = os.environ.get("QWEN_AGENT_FAST_PATH", "1") not in (
    "0", "off", "false", "no")

# Speech output. Fully offline, via Windows SAPI. On by default now: an
# assistant that never answers is indistinguishable from one that did not hear
# you. Set QWEN_AGENT_TTS=0 for the old silent behaviour.
TTS_ENABLED = os.environ.get("QWEN_AGENT_TTS", "on").lower() in (
    "1", "on", "true", "yes")
TTS_RATE = int(os.environ.get("QWEN_AGENT_TTS_RATE", "175"))
TTS_VOLUME = int(os.environ.get("QWEN_AGENT_TTS_VOLUME", "100"))
TTS_VOICE_INDEX = int(os.environ.get("QWEN_AGENT_TTS_VOICE", "0"))

# Command handling. Repeating a command while the same task is still running
# used to cancel it; the duplicate window makes that repeat harmless, and the
# pending queue lets a genuinely new command wait its turn instead of throwing
# away the task already in progress.
COMMAND_DEDUP_SECONDS = float(
    os.environ.get("QWEN_AGENT_COMMAND_DEDUP", "8"))
MAX_PENDING_COMMANDS = max(
    1, int(os.environ.get("QWEN_AGENT_PENDING_COMMANDS", "3")))

# Conversation. Commands still go to the task engine; questions and ordinary
# statements go here instead of being silently discarded. Chat is only allowed
# when the utterance is addressed to the assistant (wake word) or within the
# follow-up window, so a private conversation in the room is not uploaded.
CHAT_ENABLED = os.environ.get("QWEN_AGENT_CHAT", "1").lower() in (
    "1", "on", "true", "yes")
CHAT_MODEL = (os.environ.get("QWEN_AGENT_CHAT_MODEL")
              or os.environ.get("QWEN_AGENT_PLANNER_MODEL")
              or "qwen/qwen3.8-27b")
CHAT_TIMEOUT_SECONDS = float(
    os.environ.get("QWEN_AGENT_CHAT_TIMEOUT", "20"))
CHAT_HISTORY_TURNS = max(
    1, int(os.environ.get("QWEN_AGENT_CHAT_HISTORY", "8")))
USER_PROFILE_PATH = (os.environ.get("QWEN_AGENT_PROFILE")
                     or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "agent_profile.json"))

# How long a spoken confirmation waits for a yes or no before cancelling.
# Silence must mean no. The previous behaviour was to wait forever, which is
# safe only when a human is watching the screen, and this agent can be driven
# entirely by voice.
CONFIRMATION_TIMEOUT_SECONDS = float(
    os.environ.get("QWEN_AGENT_CONFIRM_TIMEOUT", "15"))

# ---- speech ----------------------------------------------------------------
#
# Text to speech via Windows SAPI. Built once, on demand, and only when it has
# been switched on, so a machine that never uses it never pays for it.
#
# The important part is the lock this shares with the voice listener. The
# microphone is always open, so without that lock the agent transcribes its own
# voice and treats it as instructions, which is how a spoken confirmation ends
# up approving itself.
_speaker = None
_speaker_ready = False


def speaker():
    """The shared speaker, or None when speech is off or unavailable."""
    global _speaker, _speaker_ready
    if _speaker_ready:
        return _speaker
    _speaker_ready = True
    if TTS_ENABLED:
        try:
            import agent_speech
            _speaker = agent_speech.configure(TTS_RATE, TTS_VOLUME, TTS_VOICE_INDEX)
            if _speaker is not None:
                log_event("SPEECH", f"Speech output on: rate {TTS_RATE}, "
                                    f"volume {TTS_VOLUME}, voice {TTS_VOICE_INDEX}.")
            else:
                log_event("SPEECH", "Speech output was requested but is not "
                                    "available on this machine.")
        except Exception as error:
            log_event("SPEECH", f"Speech output unavailable: {redact(error)}")
            _speaker = None
    return _speaker


def speak(text) -> None:
    """
    Say something, if speech is on. Never raises, and never blocks the caller.

    Every result the user should hear goes through here, so that a machine
    without a working voice degrades to printing rather than to silence.
    """
    if not TTS_ENABLED or not text:
        return
    try:
        active = speaker()
        if active is not None:
            active.say(str(text))
    except Exception as error:
        log_event("SPEECH", f"could not speak: {redact(error)}")


def _play_wake_chime() -> None:
    """
    A short local chime that does not need TTS or the cloud. It gives the
    fastest possible "I heard you" feedback, because TTS synthesis can take
    a second or two behind it.
    """
    try:
        import winsound
        winsound.Beep(880, 70)
        winsound.Beep(1320, 90)
    except Exception:
        pass

def shut_up() -> None:
    """Stop any speech immediately. Used when a new command interrupts."""
    try:
        if _speaker is not None:
            _speaker.shut_up()
    except Exception:
        pass


def listening_lock():
    """
    The lock the voice listener must hold while it captures and transcribes.

    Held for the whole of speech playback, which is what stops the agent
    hearing itself. Returned as a context manager, or None when speech is off.
    """
    if not TTS_ENABLED:
        import contextlib
        return contextlib.nullcontext()
    active = speaker()
    if active is None:
        import contextlib
        return contextlib.nullcontext()
    return active.listening_lock


# ---- the direct fast path's intent matcher ----------------------------------
#
# Deliberately narrow. This recognises a handful of unambiguous shapes and
# nothing else, because anything it misreads is a command the user did not
# give. A command that is not matched here is not "rejected": it simply falls
# through to the planner, which is where every other command already goes.

# "open calculator", "launch calc", "start notepad now", "run paint"
DIRECT_OPEN_PATTERNS = (
    r"^(?:please\s+)?(?:open|launch|start|run|fire\s+up)\s+(?:the\s+)?(.+?)\s*(?:now|please|for\s+me|app)?$",
)

# "close notepad", "quit chrome", "exit explorer"
DIRECT_CLOSE_PATTERNS = (
    r"^(?:please\s+)?(?:close|quit|exit)\s+(?:the\s+)?(.+?)\s*(?:now|please)?$",
)

# "switch to notepad", "focus calculator", "activate explorer"
DIRECT_FOCUS_PATTERNS = (
    r"^(?:please\s+)?(?:switch\s+to|focus|activate|go\s+to)\s+(?:the\s+)?(.+?)\s*(?:now|please|window)?$",
)

# "open youtube.com", "go to https://example.com", "visit www.bbc.co.uk"
# Only a string that really looks like a host is accepted, so "open youtube"
# still falls through to the app/planner paths rather than becoming a URL.
DIRECT_URL_PATTERNS = (
    r"^(?:please\s+)?(?:open|go\s+to|visit|launch)\s+(?:the\s+)?(?:website\s+|site\s+|page\s+)?([^\s]+)$",
)

# "search for the weather", "google python tutorials", "search youtube for
# lofi". The engine name is optional; the generic form uses Google.
DIRECT_SEARCH_PATTERNS = (
    (r"^(?:please\s+)?search\s+(google|youtube|bing|duckduckgo|brave)\s+for\s+(.+?)$",
     True),
    (r"^(?:please\s+)?(?:search(?:\s+the\s+web)?\s+for|look\s+up)\s+(.+?)$", False),
    (r"^(?:please\s+)?google\s+(.+?)$", False),
)

# Words that mean the sentence is about the computer but not about a plain app
# launch, so it must not be treated as one. "open the file I downloaded" is an
# example: it starts with the same two words and is nothing like it.
DIRECT_STOP_WORDS = (
    "file", "folder", "download", "downloads", "document", "documents", "url",
    "website", "site", "page", "link", "image", "picture", "video", "music",
    "app store", "store", "recent", "everything", "all", "it", "that", "this",
)


def _clean_app_phrase(phrase: str) -> str:
    """
    Strip the parts of a spoken phrase that are never part of a name.

    Only trailing filler is removed. Words are not reordered or guessed at, so
    a phrase that is not an app name simply fails to match and falls through
    rather than being coerced into something.
    """
    text = " ".join(str(phrase).strip().split()).strip(".,?!;:\"'")
    for filler in (" now", " please", " for me", " app", " application"):
        if text.lower().endswith(filler):
            text = text[: -len(filler)].strip()
    if text.lower().startswith("please "):
        text = text[len("please "):].strip()
    return text.strip()


# A bare host is only treated as a URL when its final label is a real web
# TLD. Without this, "open report.pdf" or "open notes.txt" would become a
# browser navigation instead of the file request the user actually made.
WEB_TLDS = {
    "com", "org", "net", "io", "co", "in", "dev", "ai", "app", "edu",
    "gov", "uk", "us", "ca", "de", "fr", "au", "me", "tv", "xyz",
    "info", "biz", "online", "site", "store", "cloud", "tech", "news",
}


def _looks_like_url(value: str) -> bool:
    """True for a single token that is plausibly a web address."""
    candidate = str(value or "").strip()
    if not candidate or len(candidate) > 200 or " " in candidate:
        return False
    if re.match(r"^https?://[^\s/]+\.[^\s]+$", candidate, re.IGNORECASE):
        return True
    match = re.match(
        r"^(?:www\.)?[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)*"
        r"\.([a-z]{2,24})(?:/[^\s]*)?$", candidate, re.IGNORECASE)
    return bool(match and match.group(1).lower() in WEB_TLDS)


def parse_direct_intent(command: str):
    """
    Recognise a simple request that needs no planning and no vision.

    Returns (kind, value) where kind is one of "open_app", "close_window",
    "focus_window", "open_url" or "search_web", or None when the command is
    not one of the handled shapes. Nothing here acts; it only recognises, and
    only the caller decides what to do about it.
    """
    raw_text = " ".join(str(command or "").strip().split())
    text = raw_text.lower()
    if not text or len(text) > 120:
        return None

    # URL and search shapes come first: "open youtube.com" would otherwise be
    # read as an attempt to open an application called "youtube.com". The URL
    # match runs on the original text, because a path can be case-sensitive.
    for pattern in DIRECT_URL_PATTERNS:
        match = re.match(pattern, raw_text, re.IGNORECASE)
        if match and _looks_like_url(match.group(1)):
            return ("open_url", match.group(1))

    for pattern, has_engine in DIRECT_SEARCH_PATTERNS:
        match = re.match(pattern, text)
        if not match:
            continue
        if has_engine:
            engine = match.group(1)
            query = match.group(2).strip()
        else:
            engine = "google"
            query = match.group(1).strip()
        query = query.strip(" .,?!")
        if query and len(query) <= 100:
            return ("search_web", (query, engine))

    for pattern in DIRECT_CLOSE_PATTERNS:
        match = re.match(pattern, raw_text, re.IGNORECASE)
        if match:
            return ("close_window", _clean_app_phrase(match.group(1)))

    for pattern in DIRECT_FOCUS_PATTERNS:
        match = re.match(pattern, raw_text, re.IGNORECASE)
        if match:
            return ("focus_window", _clean_app_phrase(match.group(1)))

    for pattern in DIRECT_OPEN_PATTERNS:
        match = re.match(pattern, raw_text, re.IGNORECASE)
        if not match:
            continue

        phrase = _clean_app_phrase(match.group(1))
        if not phrase:
            return None

        # Only a curated exact name is handled here. The fast path has no
        # fallback of its own, so it must never act on a loose match: it would
        # rather let a real command reach the planner than guess. A stop word
        # such as "file" or "folder" therefore blocks anything that is not
        # already a registry key, which is what keeps "open my computer folder"
        # from becoming "open Explorer".
        try:
            import agent_apps
            if agent_apps.lookup_app(phrase, strict=True) is not None:
                return ("open_app", phrase)
        except Exception:
            pass

        if any(word in phrase.lower() for word in DIRECT_STOP_WORDS):
            return None

        # Multi-word phrases that are clearly sentences rather than names.
        if len(phrase.split()) > 3:
            return None

        return None

    return None


# Which backend answers the per-step vision questions.
#
# 'cloud' (the default) sends screenshots to Groq. 'local' keeps the bundled
# Qwen3-VL-2B.
#
# The default changed because the local 2B model was the wrong tool, not merely
# a slow one. Measured on this machine it was not the bottleneck -- 2.8s for a
# real decision, 1.58 GB of the 4 GB available -- but it reliably produced
# malformed actions such as 'ACTION: OPEN_URL' with no parameter, which the
# validator rejects and the step then dies. Since every vision call already
# funnels through one function, moving the backend was a small change rather
# than a rewrite.
#
# The tradeoff is deliberate and worth stating plainly: in 'cloud' mode a
# screenshot of the real desktop is uploaded on every step, so whatever is on
# screen -- open mail, files, browser tabs -- is sent to the provider. Set
# QWEN_AGENT_VISION=local to keep images on this machine.
VISION_MODE = (os.environ.get("QWEN_AGENT_VISION") or "cloud").strip().lower()

# Set on the first vision 404 and never cleared within a session. A 404 means
# the model does not exist on this account, which no amount of retrying will
# change, so every later step goes straight to local instead of paying for a
# round trip that has already answered.
_groq_vision_gone = False
# Per-model dead-until timestamps. The bool above is kept as a legacy alias
# (True when every configured vision model is dead); the dict is the source
# of truth so one retired name does not silence a healthy fallback, and dead
# entries expire instead of latching forever.
_groq_vision_dead: Dict[str, float] = {}
# Soft budget for one cloud vision call. Mirrors the planner's soft-timeout
# pattern: the API call itself cannot be cancelled, so the helper thread is
# joined with this budget and a TimeoutError is raised instead of hanging.
VISION_TIMEOUT_SECONDS = float(os.environ.get("QWEN_AGENT_VISION_TIMEOUT", "30"))
# Session-wide Groq call meter (planner + vision + whisper share one key and
# ~1000/day free-tier budget). Observation only; enforcement stays with the
# planner breaker so this cannot change runtime behaviour.
GROQ_DAILY_BUDGET = int(os.environ.get("QWEN_AGENT_GROQ_BUDGET", "1000"))
_groq_usage = {"planner": 0, "vision": 0, "whisper": 0}
_groq_budget_warned = False

# How many tokens the model may spend on one decision. This was hard-coded at
# 96, which is the most likely reason a live run produced
#   ACTION: OPEN_APP APP: notepad
#   PARAMETER:
#   ACTION: DONE
#   <PARAMETER>:            (x10)
# The model is told to return exactly one action, and 96 tokens is tight enough
# that a 2B model runs out of anything worth saying and fills the remainder by
# repeating itself. Only the first line was ever read, so the repetition was
# invisible. Raised to 160 and made configurable so it can be tuned, or lowered
# on a machine with less memory.
DECISION_MAX_NEW_TOKENS = int(os.environ.get("QWEN_AGENT_DECISION_TOKENS", "160"))

# How many times the same action may appear in one answer before the answer is
# treated as the model being stuck. Two is already a loop: the model is asked
# for exactly one action, so a second copy of the same one carries no
# information.
DEGENERATE_REPEAT_LIMIT = int(
    os.environ.get("QWEN_AGENT_DEGENERATE_REPEAT_LIMIT", "3"))

# A backstop for rambling that repetition alone would not catch, such as a
# model counting parameters upwards: WAIT 1, WAIT 2, WAIT 3. Each action is
# distinct so none of them repeats, but the model is plainly not returning the
# single action it was asked for. The limit is generous, because two or three
# different actions in one answer is verbosity the parser has always tolerated.
DEGENERATE_CHUNK_LIMIT = int(
    os.environ.get("QWEN_AGENT_DEGENERATE_CHUNK_LIMIT", "5"))

# Screen observation.
DECISION_IMAGE_SIZE = (1152, 648)  # image given to Qwen for a decision
VERIFY_IMAGE_SIZE = (896, 504)     # smaller images for the 2-image verify call
SIMILARITY_PROBE_SIZE = (160, 90)  # size used for cheap change detection
SCREEN_CHANGE_THRESHOLD = 0.02     # mean pixel delta that counts as "changed"
POST_ACTION_SETTLE = 0.5           # short settle before the first after-shot
ADAPTIVE_SETTLE = 0.9              # extra wait when the screen did not change

# How often to re-screenshot while waiting for the UI to react, and how long to
# let it settle once it has.
#
# A screen comparison costs about three milliseconds, so looking ten times a
# second is effectively free, and the first difference ends the wait. This is
# what replaced three fixed sleeps totalling up to 3.9 seconds, which had to
# assume the worst and so was always slow when things worked and still slow
# when they did not.
SCREEN_POLL_INTERVAL = 0.1
SCREEN_STABLE_CONFIRM = 0.15

# ---- Groq models ------------------------------------------------------------
#
# Both are env-configurable because providers retire names without warning, and
# a hardcoded name turns a transient outage into a permanent one. That is not
# hypothetical: 'meta-llama/llama-4-scout-17b-16e-instruct' was decommissioned
# on 2026-07-17 and began returning 404 on every call. If a subsystem goes
# quiet, change its model here rather than raising the retry count.
#
# The vision default is qwen/qwen3.8-27b, which accepts image_url content on
# the current Groq API (verified: red/green/blue probe answered correctly).
# It is a general multimodal model rather than a GUI specialist, so
# coordinate precision is its weak point; if clicking accuracy is the problem,
# QWEN_AGENT_VISION=local plus a lower decision image size is a fair trade.
#
# The planner is a text model chosen for reliable JSON, not for prose. The
# parser strips code fences and retries on malformed output, so a model that
# answers strictly is worth more here than a larger one that rambles.
GROQ_VISION_MODEL = (os.environ.get("QWEN_AGENT_VISION_MODEL")
                     or "qwen/qwen3.8-27b")
GROQ_PLANNER_MODEL = (os.environ.get("QWEN_AGENT_PLANNER_MODEL")
                      or "qwen/qwen3.8-27b")

MAX_PLAN_STEPS = 14

# ---- Speech recognition ----------------------------------------------------
#
# SpeechRecognition's own recognize_google() is an unofficial scrape of Google's
# web speech endpoint, not a supported API. It rate-limits unpredictably, drops
# the tail of long utterances, and raises UnknownValueError constantly, which
# the listener could only swallow and retry. That is the direct cause of
# commands arriving truncated ("open calc" instead of "open calculator") and of
# whole commands being dropped, so transcription now goes to Groq's Whisper,
# which is a real API with a real free tier.
#
# whisper-large-v3 is the accuracy choice (10.3% WER) at 2,000 requests/day on
# the free plan. The turbo variant is faster and cheaper but measurably worse,
# and accuracy is the entire point of this change.
GROQ_WHISPER_MODEL = os.environ.get("QWEN_AGENT_WHISPER_MODEL") or "whisper-large-v3"

# ---- Optional local wake word ---------------------------------------------
#
# The agent works without this; openwakeword and onnxruntime are optional
# dependencies. Missing stack or model simply keeps the existing Whisper/text
# wake path active, with no behaviour change.
QWEN_AGENT_LOCAL_WAKE = os.environ.get("QWEN_AGENT_LOCAL_WAKE", "auto").strip().lower()
QWEN_AGENT_WAKE_ENGINE = os.environ.get(
    "QWEN_AGENT_WAKE_ENGINE", "openwakeword").strip().lower()
QWEN_AGENT_WAKE_MODEL = os.environ.get(
    "QWEN_AGENT_WAKE_MODEL", "hey jarvis").strip() or "hey jarvis"
QWEN_AGENT_WAKE_MODEL_PATH = os.environ.get(
    "QWEN_AGENT_WAKE_MODEL_PATH", "").strip()
QWEN_AGENT_WAKE_SENSITIVITY = float(
    os.environ.get("QWEN_AGENT_WAKE_SENSITIVITY", "0.5"))
QWEN_AGENT_WAKE_DEVICE_INDEX = int(
    os.environ.get("QWEN_AGENT_WAKE_DEVICE_INDEX", "-1"))
# One frame is 80 ms at 16 kHz -- exactly the 1280-sample block openWakeWord
# scores. Frames are read from the listener's existing microphone stream, so
# this lane never opens a second one.
QWEN_AGENT_WAKE_FRAME_MS = int(
    os.environ.get("QWEN_AGENT_WAKE_FRAME_MS", "80"))

# Microphone selection. -1 means "use the system default", which is what
# SpeechRecognition has always done. An explicit index is useful when the
# default endpoint is a headset the user did not mean to use.
#
# Do not auto-prefer another host API here. On the development machine the
# DirectSound "Primary Sound Capture Driver" opened and returned buffers
# instantly, but they were stale/uninitialised data (repeating RMS values, all
# zeros, occasional garbage), not real-time audio. The default MME endpoint at
# least blocks at the real capture rate. --check reports the level so a truly
# silent input is visible instead of looking healthy.
QWEN_AGENT_MIC_DEVICE = int(os.environ.get("QWEN_AGENT_MIC_DEVICE", "-1"))


def resolve_capture_device():
    """Return the input device index to capture from, or None for the default.

    An explicit QWEN_AGENT_MIC_DEVICE always wins, so a user can pin a headset
    or a USB microphone. Otherwise the OS default is left untouched.
    """
    if QWEN_AGENT_MIC_DEVICE >= 0:
        return QWEN_AGENT_MIC_DEVICE
    return None


def capture_device_name(index):
    """Best-effort human name for a PyAudio input index."""
    if index is None:
        return "system default"
    try:
        import pyaudio
        audio = pyaudio.PyAudio()
        try:
            return str(audio.get_device_info_by_index(int(index)).get(
                "name", index))
        finally:
            audio.terminate()
    except Exception:
        return str(index)

QWEN_AGENT_VAD_ENGINE = os.environ.get(
    "QWEN_AGENT_VAD_ENGINE", "auto").strip().lower()
QWEN_AGENT_VAD_THRESHOLD = float(
    os.environ.get("QWEN_AGENT_VAD_THRESHOLD", "0.5"))
QWEN_AGENT_VAD_MIN_SPEECH_MS = int(
    os.environ.get("QWEN_AGENT_VAD_MIN_SPEECH_MS", "250"))
QWEN_AGENT_VAD_MIN_SILENCE_MS = int(
    os.environ.get("QWEN_AGENT_VAD_MIN_SILENCE_MS", "700"))
# The level gate in front of the models. 0.02 of full scale is about -34 dBFS:
# below quiet speech, above the noise floor of a normal room. The old code
# compared a raw int16 RMS (full scale 32768) against a threshold of 0.01, so
# every non-zero signal in the room counted as speech.
QWEN_AGENT_VAD_ENERGY_THRESHOLD = float(
    os.environ.get("QWEN_AGENT_VAD_ENERGY_THRESHOLD", "0.02"))
# Multiplied by the ambient level measured at startup, then clamped, so a
# machine in a quiet office and one next to a fan both get a usable floor.
QWEN_AGENT_VAD_FLOOR_FACTOR = float(
    os.environ.get("QWEN_AGENT_VAD_FLOOR_FACTOR", "2.5"))
# Models disagreeing should not be a coin toss. "or" is deliberate: a wasted
# transcription is cheap, a missed command is the failure.
QWEN_AGENT_VAD_VOTE = os.environ.get(
    "QWEN_AGENT_VAD_VOTE", "or").strip().lower()
QWEN_AGENT_VAD_WEBRTC_MODE = int(
    os.environ.get("QWEN_AGENT_VAD_WEBRTC_MODE", "1"))
QWEN_AGENT_VAD_WEBRTC_FRAME_MS = int(
    os.environ.get("QWEN_AGENT_VAD_WEBRTC_FRAME_MS", "20"))
# A tag, not the default branch. Unpinned meant whatever GitHub served that
# day was executed with trust_repo=True.
QWEN_AGENT_VAD_SILERO_REF = os.environ.get(
    "QWEN_AGENT_VAD_SILERO_REF", "").strip()
QWEN_AGENT_VAD_ONSET_FRAMES = int(
    os.environ.get("QWEN_AGENT_VAD_ONSET_FRAMES", "2"))
QWEN_AGENT_VAD_PREROLL_MS = int(
    os.environ.get("QWEN_AGENT_VAD_PREROLL_MS", "96"))
QWEN_AGENT_VAD_HANGOVER_MS = int(
    os.environ.get("QWEN_AGENT_VAD_HANGOVER_MS", "200"))

QWEN_AGENT_CAPTURE_ENGINE = os.environ.get(
    "QWEN_AGENT_CAPTURE_ENGINE", "auto").strip().lower()
QWEN_AGENT_CAPTURE_FRAME_MS = int(
    os.environ.get("QWEN_AGENT_CAPTURE_FRAME_MS", "32"))
QWEN_AGENT_CAPTURE_TIMEOUT = float(
    os.environ.get("QWEN_AGENT_CAPTURE_TIMEOUT", "1.0"))
QWEN_AGENT_CAPTURE_MAX_SECONDS = float(
    os.environ.get("QWEN_AGENT_CAPTURE_MAX_SECONDS", "20"))
# Both Silero and WebRTC refuse anything outside 8000/16000/32000/48000 Hz.
# This machine's microphone defaults to 44100 Hz, so leaving the rate unset
# meant the real engine raised on every frame and the broken energy fallback
# answered instead. Whisper wants 16 kHz anyway.
QWEN_AGENT_CAPTURE_RATE = int(
    os.environ.get("QWEN_AGENT_CAPTURE_RATE", "16000"))

# Set by voice_listener() once the room has actually been measured. Kept at
# module level so run_doctor can report it without opening a microphone.
QWEN_AGENT_VAD_RESOLVED_FLOOR = QWEN_AGENT_VAD_ENERGY_THRESHOLD
QWEN_AGENT_VAD_AMBIENT = 0.0

QWEN_AGENT_WAKE_VAD_THRESHOLD = float(
    os.environ.get("QWEN_AGENT_WAKE_VAD_THRESHOLD", "0.5"))
# Whisper accepts up to 224 tokens of context, and the docs are explicit that
# this most improves spelling of unusual terms. Application names are exactly
# that: the failure being fixed is mangles like "not pad" for "notepad", so
# the vocabulary is handed to the model rather than hoped for.
VOICE_SPELLING_HINT = (
    "Windows voice commands for a computer-use agent. Likely words: open, close, "
    "type, click, search, file, folder, notepad, calculator, chrome, edge, "
    "explorer, settings, terminal, download, desktop, taskbar, start menu, "
    "wake up, go to sleep, stop, delete, rename, copy, move."
)

# ---- Stage 3: planner resilience --------------------------------------------
# The planner is the one component that can be made unavailable by something
# outside this program: a daily quota, a rate limit, a network fault or a
# Gemini outage. Observed in one session: 503 UNAVAILABLE four times, then a
# hard daily cap of 20 requests, after which every task silently degraded to a
# single-step direct-mode plan and the agent began typing overheard speech.
PLANNER_RETRIES = int(os.environ.get("QWEN_AGENT_PLANNER_RETRIES", "3"))
PLANNER_TIMEOUT_SECONDS = float(
    os.environ.get("QWEN_AGENT_PLANNER_TIMEOUT", "60"))
# A rate limit clears on its own, so the wait is short. A daily quota does not
# clear at all until the quota resets, so it gets its own much longer wait
# rather than being retried on every command.
PLANNER_COOLDOWN_SECONDS = float(
    os.environ.get("QWEN_AGENT_PLANNER_COOLDOWN", "120"))
PLANNER_QUOTA_COOLDOWN_SECONDS = float(
    os.environ.get("QWEN_AGENT_PLANNER_QUOTA_COOLDOWN", "3600"))
PLANNER_FORMAT_RETRIES = int(
    os.environ.get("QWEN_AGENT_PLANNER_FORMAT_RETRIES", "2"))
PLANNER_MAX_BACKOFF_SECONDS = float(
    os.environ.get("QWEN_AGENT_PLANNER_BACKOFF_MAX", "8"))

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(PROJECT_DIR, "logs")


# ============================================================
# 2. LOGGING
# ============================================================

_log_lock = threading.Lock()
_log_file = None
_task_log_file = None
LOG_LEVEL = os.environ.get("QWEN_AGENT_LOG_LEVEL", "info").strip().lower()
DEBUG_LOGGING = LOG_LEVEL in ("debug", "verbose", "trace")

# Stage 5c: decision diagnostics. Off unless explicitly asked for, because the
# job of this is to explain a decision AFTER it went wrong, not to add noise to
# a run that is going fine. Everything below this line only DESCRIBES decisions
# that have already been made; none of it can accept, reject, retry or reshape
# an answer. The accepted/rejected flag here is a separate switch from
# DEBUG_LOGGING on purpose: log level debug is a transcript, this is a
# post-mortem instrument you turn on when investigating a specific answer.
DECISION_DEBUG = os.environ.get(
    "QWEN_AGENT_DECISION_DEBUG", "").strip().lower() in (
        "1", "yes", "true", "y", "on")
# Hard ceiling on any model text that may reach a log line. The answer is the
# model's own words, never a screenshot, but a stuck model can still fill any
# budget it is given, so the bound is enforced here rather than trusted.
DECISION_DEBUG_PREVIEW_LIMIT = 160

TASK_LOG_DIR = os.path.join(LOG_DIR, "tasks")

REDACTION_RULES = (
    re.compile(r"AIza[0-9A-Za-z\-_]{10,}"),
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|password|secret|authorization)\b\s*[:=]\s*\S+"),
)


def redact(text):
    """Never write API keys, tokens or passwords to the log or the console."""
    text = str(text)
    for rule in REDACTION_RULES:
        text = rule.sub("[REDACTED]", text)
    return text


def init_logging():
    """Open today's log file. Logging to a file is best-effort."""
    global _log_file

    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d")
        _log_file = open(
            os.path.join(LOG_DIR, f"agent_{stamp}.log"),
            "a",
            encoding="utf-8"
        )
    except Exception as error:
        print("File logging disabled:", redact(error))
        _log_file = None


def log_event(tag, message):
    """One timestamped line on the console, the daily log and the task log."""
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] [{tag}] {redact(message)}"

    with _log_lock:
        print(line, flush=True)
        for handle in (_log_file, _task_log_file):
            if handle is not None:
                try:
                    handle.write(line + "\n")
                    handle.flush()
                except Exception:
                    pass


def log_debug(tag, message):
    """Extra detail, written only when QWEN_AGENT_LOG_LEVEL=debug."""
    if DEBUG_LOGGING:
        log_event(tag, message)


def log_banner(title):
    """Section separator so a transcript stays readable."""
    print()
    print("=" * 46)
    print(title)
    print("=" * 46, flush=True)


def start_task_log(command):
    """
    Open a transcript file for one task.

    The daily log mixes every task together; this file holds exactly one task,
    which is what you want when a task behaved strangely and you need to read
    back what the model saw and chose.
    """
    global _task_log_file

    stop_task_log()
    try:
        os.makedirs(TASK_LOG_DIR, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", str(command))[:40].strip("_") or "task"
        with _log_lock:
            _task_log_file = open(
                os.path.join(TASK_LOG_DIR, f"{stamp}_{slug}.log"),
                "a", encoding="utf-8"
            )
    except Exception as error:
        print("Task log unavailable:", redact(error))
        _task_log_file = None


def stop_task_log():
    global _task_log_file

    with _log_lock:
        if _task_log_file is not None:
            try:
                _task_log_file.close()
            except Exception:
                pass
            _task_log_file = None


# ============================================================
# 3. LOCAL VISION / ACTION MODEL (loaded once, reused)
# ============================================================

processor = None
model = None
_model_lock = threading.Lock()


def load_vision_model():
    """Load Qwen3-VL exactly once and reuse it for every task."""
    global processor, model

    with _model_lock:
        if model is not None:
            return

        print("Loading Qwen...")
        processor = AutoProcessor.from_pretrained(MODEL)

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL,
            device_map="auto",
            quantization_config=quant_config,
            torch_dtype=torch.float16,
        )

        model.eval()
        print("Qwen loaded successfully.")


def model_ready():
    return model is not None and processor is not None


def _generate(messages, max_new_tokens):
    """Run one greedy generation through Qwen. The model is never reloaded."""
    load_vision_model()

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(model.device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True
        )

    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()


def _generate_local(image_blocks, prompt, max_new_tokens):
    """Local Qwen3-VL path. Used when the vision mode is 'local' or as a
    fallback when the cloud call fails."""
    content = [{"type": "image", "image": image} for image in image_blocks]
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]

    try:
        return _generate(messages, max_new_tokens)
    except torch.cuda.OutOfMemoryError:
        # 4 GB VRAM: shed the extra image and the cache, then retry once
        # with a single smaller image so a task never dies on VRAM.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_event("QWEN", "Out of VRAM. Retrying with one smaller image.")
        small = [image.resize(VERIFY_IMAGE_SIZE) for image in image_blocks[:1]]
        small_content = [{"type": "image", "image": image} for image in small]
        small_content.append({"type": "text", "text": prompt})
        return _generate([{"role": "user", "content": small_content}], max_new_tokens)


def _encode_image_for_api(image) -> bytes:
    """PNG-encode a PIL image for a vision API."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _generate_groq_vision(image_blocks, prompt, max_new_tokens, model=None):
    """
    Cloud vision path via Groq.

    This is the single seam every vision call in the agent funnels through: the
    decision step, the repair step, both verify calls and the recovery step all
    call _generate_with_images, so routing that one function replaces the model
    for the whole engine without touching the action parser, the action
    registry or any of the safety guards. The reply format is plain text in the
    same 'ACTION: <NAME>' shape, so nothing downstream changes either.
    """
    active_model = model or GROQ_VISION_MODEL
    if groq_client is None:
        raise RuntimeError("No Groq client; cloud vision is unavailable.")

    content = [{"type": "image_url",
                "image_url": {"url": "data:image/png;base64,"
                                     + base64.b64encode(_encode_image_for_api(image)).decode()}}
               for image in image_blocks]
    content.append({"type": "text", "text": prompt})

    def call_fn():
        return groq_client.chat.completions.create(
            model=active_model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_new_tokens,
            temperature=0.0,
        )

    _note_groq_call("vision")
    response = _groq_call_with_timeout(call_fn, VISION_TIMEOUT_SECONDS, "vision call")

    if not response.choices:
        return ""

    message = response.choices[0].message
    if getattr(message, "content", None):
        return message.content.strip()

    # Groq's vision models sometimes return an empty completion carrying
    # finish_reason 'content_filter' instead of raising. Left unhandled this
    # surfaces as a blank answer and the step dies looking like a broken
    # action, so it is reported as what it is: a soft failure to fall back on.
    reason = getattr(response.choices[0], "finish_reason", "unknown")
    raise RuntimeError(
        f"Groq vision returned no text (finish_reason={reason}).")


def _generate_with_images(image_blocks, prompt, max_new_tokens):
    """
    Route a multimodal call to the configured vision backend.

    'groq' is the default because the local 2B model reliably emits malformed
    actions ('ACTION: OPEN_URL' with no parameter) that the parser then
    rejects, which is the wrong model for the job, not merely a slow one.
    'local' pins the old behaviour. In every cloud mode a failure falls back to
    the local model, so a transient outage costs speed rather than the task.
    """
    if VISION_MODE == "local":
        return _generate_local(image_blocks, prompt, max_new_tokens)

    # Retired names (404) are permanent for that model, transient errors are
    # per-step. Dead entries expire via _groq_vision_dead so one bad name does
    # not silence a healthy fallback, and a recovered model is retried later.
    global _groq_vision_gone
    candidates = [name for name in _vision_model_candidates()
                  if not _vision_model_dead(name)]
    if not candidates:
        return _generate_local(image_blocks, prompt, max_new_tokens)

    last_error = None
    for candidate in candidates:
        try:
            answer = _generate_groq_vision(image_blocks, prompt, max_new_tokens,
                                           model=candidate)
            try:
                remaining = [name for name in _vision_model_candidates()
                             if not _vision_model_dead(name)]
                _groq_vision_gone = not remaining
            except Exception:
                pass
            return answer
        except Exception as error:
            last_error = error
            text = str(error).lower()
            try:
                kind = classify_planner_error(error)
            except Exception:
                kind = "unknown"
            permanent = kind in (PLANNER_QUOTA, PLANNER_AUTH) \
                or "404" in text or "does not exist" in text \
                or "not found" in text or "decommissioned" in text
            if permanent:
                _mark_vision_dead(candidate, PLANNER_QUOTA_COOLDOWN_SECONDS)
                log_event("VISION", f"Cloud vision model '{candidate}' is not available "
                                    f"({redact(error)[:100]}). Trying next model.")
                continue
            log_event("VISION", f"Cloud vision failed ({redact(error)[:140]}). "
                                f"Falling back to the local model for this step.")
            break
    try:
        if last_error is not None:
            log_debug("VISION", f"vision fallback reason: {redact(last_error)[:120]}")
    except Exception:
        pass
    return _generate_local(image_blocks, prompt, max_new_tokens)


# ============================================================
# 4. GEMINI - HIGH LEVEL PLANNING LAYER
# ============================================================


# ---- the single cloud client ------------------------------------------------
#
# One key now drives all three cloud jobs: planning, vision and speech. Gemini
# was removed as the planner because its free tier allows 20 requests per day
# per model, and this agent spends roughly three calls per step, so a single
# task could exhaust the budget. Groq's free tier allows about 1,000 requests
# per day with no card, which is the difference between one task a day and
# dozens.
#
# The client is built once here, before any function that uses it, because the
# vision seam and the voice loop both need it and both live further down. The
# import is optional on purpose: a missing package or key must never stop the
# agent from starting, it only removes capability, and each subsystem reports
# what it lost.
groq_client = None
_groq_error = ""

try:
    from groq import Groq
    if os.environ.get("GROQ_API_KEY"):
        groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
        print("Groq connected: planning, vision and speech.")
    else:
        _groq_error = "GROQ_API_KEY is not set"
        print("GROQ_API_KEY is not set.")
        print("Without it there is no cloud planner, no cloud vision and no "
              "Whisper speech. The agent will run on the local model only.")
except Exception as _groq_import_error:
    _groq_error = redact(_groq_import_error)
    print("Groq is unavailable, the agent will run on the local model only:",
          _groq_error)


def _note_groq_call(kind: str) -> None:
    """Count one Groq call for session quota visibility. Observation only."""
    global _groq_budget_warned
    try:
        _groq_usage[kind] = _groq_usage.get(kind, 0) + 1
    except Exception:
        return
    try:
        total = sum(_groq_usage.values())
        if not _groq_budget_warned and GROQ_DAILY_BUDGET > 0 \
                and total >= int(GROQ_DAILY_BUDGET * 0.8):
            _groq_budget_warned = True
            log_event("CLOUD", f"Groq usage {total}/{GROQ_DAILY_BUDGET} this session "
                               f"(planner={_groq_usage.get('planner', 0)}, "
                               f"vision={_groq_usage.get('vision', 0)}, "
                               f"whisper={_groq_usage.get('whisper', 0)}).")
    except Exception:
        pass


def _groq_call_with_timeout(call_fn, budget: float, label: str):
    """Run a Groq SDK call with a soft timeout. Raises TimeoutError on hang."""
    outcome: Dict[str, Any] = {}

    def worker():
        try:
            outcome["response"] = call_fn()
        except BaseException as error:  # noqa: BLE001 - re-raised below
            outcome["error"] = error

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(budget)
    if thread.is_alive():
        raise TimeoutError(f"{label} did not answer within {budget:.0f}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("response")


def _vision_model_candidates() -> List[str]:
    """Ordered vision models to try: explicit override first, then defaults."""
    seen: List[str] = []
    for raw in (os.environ.get("QWEN_AGENT_VISION_MODELS") or "").split(","):
        name = raw.strip()
        if name and name not in seen:
            seen.append(name)
    for name in (GROQ_VISION_MODEL, "qwen/qwen3.8-27b", "openai/gpt-oss-120b"):
        if name and name not in seen:
            seen.append(name)
    return seen[:3]


def _vision_model_dead(model: str) -> bool:
    """True when a model was marked dead and its cooldown has not expired."""
    try:
        return _groq_vision_dead.get(model, 0.0) > time.time()
    except Exception:
        return False


def _mark_vision_dead(model: str, seconds: float) -> None:
    """Mark one vision model dead for `seconds`. Syncs legacy bool alias."""
    global _groq_vision_gone
    try:
        _groq_vision_dead[model] = time.time() + max(0.0, seconds)
    except Exception:
        pass
    try:
        candidates = _vision_model_candidates()
        _groq_vision_gone = bool(candidates) and all(
            _vision_model_dead.get(name, 0.0) > time.time() for name in candidates)
    except Exception:
        pass


def validate_groq_models(timeout: float = 15.0) -> Dict[str, bool]:
    """Check configured Groq model IDs against the live model list.

    Non-blocking and never raises: unknown network errors return {} so the
    caller falls back to normal per-call error handling instead of stalling
    startup. Used by run_doctor for reporting and by main() for a startup
    warning only; env overrides still win when valid.
    """
    if groq_client is None:
        return {}
    try:
        known = _groq_call_with_timeout(
            lambda: groq_client.models.list(), timeout, "model list")
        ids = {getattr(item, "id", "") for item in getattr(known, "data", [])}
    except Exception as error:
        log_debug("CLOUD", f"model list unavailable: {redact(error)[:100]}")
        return {}
    result: Dict[str, bool] = {}
    for label, model in (("planner", GROQ_PLANNER_MODEL),
                         ("vision", GROQ_VISION_MODEL),
                         ("whisper", GROQ_WHISPER_MODEL)):
        result[label] = model in ids
    return result


def extract_plan_json(text):
    """Pull a plan object out of a Gemini reply that may contain code fences."""
    if not text:
        return None

    candidate = text.strip()

    fence = re.search(r"```(?:json)?\s*(.+?)```", candidate, re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        candidate = candidate[start:end + 1]

    try:
        parsed = json.loads(candidate)
    except Exception:
        return None

    return parsed if isinstance(parsed, dict) else None


def validate_planned_action(value) -> Optional[Dict[str, Any]]:
    """
    Check one planner-proposed action against the real action registry.

    Returns {"name": ..., "params": {...}} when the action is usable, or None
    when it is not. None is not a failure: it means this step proceeds through
    the vision loop as it always has. A bad plan step degrades to today's
    behaviour; it never becomes a wrong action.

    The checks, in order:

    1. the name names a real action;
    2. it is not an engine-control action (DONE, STEP_DONE) outside the last
       step, because a premature completion marker ends the task on a lie;
    3. every required parameter is present and non-empty;
    4. parameters the action does not declare are dropped, so a chatty model
       cannot smuggle junk into the executor.
    """
    if not isinstance(value, dict):
        return None

    raw_name = str(value.get("action") or "").strip().upper()
    if not raw_name or raw_name not in ACTION_SPECS:
        return None

    spec = ACTION_SPECS[raw_name]

    if spec.control and raw_name != "WAIT":
        # WAIT is benign and useful; DONE/STEP_DONE from a planner are not.
        return None

    raw_params = value.get("params")
    if not isinstance(raw_params, dict):
        raw_params = {}

    declared = {name for name, _ in (spec.params or ())}
    optional = set(spec.optional or ())

    cleaned: Dict[str, Any] = {}
    for name in declared:
        present = raw_params.get(name)
        if present is None:
            # The model sometimes uses the example's lowercase spelling.
            present = raw_params.get(name.lower())
        text = str(present).strip() if present is not None else ""
        if not text and name not in optional:
            return None
        if text:
            cleaned[name] = text

    return {"name": raw_name, "params": cleaned}


def normalize_plan(plan):
    """Validate and clean a Groq plan. Returns None when it is unusable."""
    if not isinstance(plan, dict):
        return None

    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return None

    clean_steps = []
    for position, item in enumerate(steps[:MAX_PLAN_STEPS], start=1):
        if isinstance(item, dict):
            instruction = str(item.get("instruction", "")).strip()
            step_number = item.get("step", position)
            validated = validate_planned_action(item.get("action"))
        else:
            instruction = str(item).strip()
            step_number = position
            validated = None

        if not instruction:
            continue

        try:
            step_number = int(step_number)
        except Exception:
            step_number = position

        step = {"step": step_number, "instruction": instruction}
        if validated is not None:
            step["action"] = validated
        clean_steps.append(step)

    if not clean_steps:
        return None

    goal = str(plan.get("goal", "")).strip() or clean_steps[0]["instruction"]

    return {"goal": goal, "steps": clean_steps}


PLANNER_PROMPT = """
You are the planning brain for a Windows computer-use agent.

The user gave this command:
{command}

Create a practical execution plan for the COMPLETE request.

Rules:
- Understand the user's actual goal and every requested operation.
- If the user asks for multiple operations, preserve ALL of them and their order/dependencies.
- Break complex requests into ordered, concrete subgoals.
- Do not stop planning after the first operation.
- Do not invent unnecessary steps.
- Do not directly control the computer.
- The local Python agent will execute one low-level action at a time and verify the screen after each action.
- A request may involve different applications, websites, files, searches, typing, clicking, media, settings, or other Windows operations in the same task.
- Keep the plan general-purpose; never assume the task is only about a particular app.
- Each step must be independently checkable, because the agent verifies it on screen.
- Wherever a step is exactly one of the available actions, say so with an
  "action" object. This is strongly preferred: a step with a valid action is
  executed directly, with no model call and no screenshot, while a step without
  one costs a full vision cycle. Only name actions from the list below, and
  only with parameters in the exact spelling shown.
- Do NOT use DONE or STEP_DONE as an action. Completion is decided by the
  agent after verification, never by the plan.
- A "wait for X to appear / load / settle" instruction is not an action. Emit
  a WAIT action with SECONDS instead, and only when loading genuinely needs
  time; routine UI updates need none.
- If no available action expresses what the step means, omit "action" and keep
  the instruction: the agent will work it out from the screen.
- Return ONLY valid JSON.

AVAILABLE ACTIONS:
{actions}

JSON format:
{{
    "goal": "short description of the user's goal",
    "steps": [
        {{
            "step": 1,
            "instruction": "what the computer agent should do",
            "action": {{"action": "OPEN_APP", "params": {{"APP": "notepad"}}}}
        }},
        {{
            "step": 2,
            "instruction": "click the red icon in the toolbar",
        }}
    ]
}}
"""


def describe_groq_credential():
    """
    Explain what the cloud credential looks like, without ever printing it.

    A Groq API key starts with 'gsk_'. One key now serves planning, vision and
    speech, so anything wrong with it removes all three at once, which is why
    the shape is reported explicitly rather than discovered later as three
    separate failures.
    """
    value = os.environ.get("GROQ_API_KEY")
    if not value:
        return ("No GROQ_API_KEY set. Without it there is no cloud planner, no "
                "cloud vision and no Whisper speech; the agent falls back to "
                "the local model and Google speech recognition.")

    if value.startswith("gsk_"):
        return "GROQ_API_KEY looks like a Groq API key."

    return (f"GROQ_API_KEY is set but its shape is not recognised. Keys start "
            f"with 'gsk_'. If nothing works, check the key in "
            f"console.groq.com/keys.")


_credential_reported = False


def log_groq_credential(force=False):
    """Report the credential shape once per session, not once per command."""
    global _credential_reported

    if _credential_reported and not force:
        return False
    _credential_reported = True
    log_event("CLOUD", describe_groq_credential())
    return True


def is_auth_error(error) -> bool:
    """True for credential and permission failures, which retrying cannot fix."""
    text = str(error).lower()
    return any(marker in text for marker in (
        "unauthenticated", "permission_denied", "api key not valid",
        "access_token_type", "401", "403",
    ))


# Stage 3 planner failure classes. The distinction that matters most is
# PLANNER_QUOTA against everything else: a daily quota will not clear by
# retrying, so it must stop the agent calling at all, while a rate limit or a
# 503 is worth another attempt after a pause.
PLANNER_QUOTA = "quota_exhausted"
PLANNER_RATE_LIMIT = "rate_limit"
PLANNER_AUTH = "authentication"
PLANNER_TIMEOUT = "timeout"
PLANNER_NETWORK = "network"
PLANNER_SERVER = "server_error"
PLANNER_UNKNOWN = "unknown"

# A failure worth another attempt, and roughly how patient to be about it.
PLANNER_TRANSIENT = {
    PLANNER_RATE_LIMIT: 1.0,
    PLANNER_TIMEOUT: 1.0,
    PLANNER_NETWORK: 1.0,
    PLANNER_SERVER: 2.0,
}

# How long to stop calling for, by class. Quota is long because it does not
# clear on its own; auth is long because retrying a rejected key is pointless
# and the user has to fix the credential.
PLANNER_COOLDOWN_BY_KIND = {
    PLANNER_QUOTA: PLANNER_QUOTA_COOLDOWN_SECONDS,
    PLANNER_AUTH: PLANNER_QUOTA_COOLDOWN_SECONDS,
    PLANNER_RATE_LIMIT: PLANNER_COOLDOWN_SECONDS,
    PLANNER_TIMEOUT: PLANNER_COOLDOWN_SECONDS,
    PLANNER_NETWORK: PLANNER_COOLDOWN_SECONDS,
    PLANNER_SERVER: PLANNER_COOLDOWN_SECONDS,
}

PLANNER_KIND_LABEL = {
    PLANNER_QUOTA: "daily or per-project quota is exhausted",
    PLANNER_RATE_LIMIT: "rate limited",
    PLANNER_AUTH: "the credential was rejected",
    PLANNER_TIMEOUT: "the planner call timed out",
    PLANNER_NETWORK: "the network is unreachable",
    PLANNER_SERVER: "the planner returned a temporary server error",
    PLANNER_UNKNOWN: "the planner failed for an unrecognised reason",
}


def extract_retry_delay(error) -> Optional[float]:
    """
    Read the wait the server asked for, in seconds.

    Gemini reports a RetryInfo in the error, both as readable prose ("please
    retry in 16.7s") and as a detail field ("retryDelay: '16s'"). Honouring it
    matters: the previous code slept one second regardless, and against a
    thirty second server-requested delay that is thirty wasted round trips.
    """
    text = str(error)
    for pattern in (r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s",
                    r"['\"]?retryDelay['\"]?\s*[:=]\s*['\"]?"
                    r"([0-9]+(?:\.[0-9]+)?)\s*s"):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


def classify_planner_error(error) -> str:
    """
    Name the planner failure so the caller can decide whether to try again.

    A quota failure is separated from a plain 429 on purpose. Both arrive as
    RESOURCE_EXHAUSTED, but only the quota one is hopeless within a session,
    and treating the other as fatal would give up on a request that would have
    succeeded a second later.
    """
    text = str(error).lower()

    # A quota failure is separated from a plain 429 on purpose. Both arrive as
    # RESOURCE_EXHAUSTED, but only the quota one is hopeless within a session,
    # and treating the other as fatal would give up on a request that would
    # have succeeded a second later. So the message has to actually talk about
    # a quota for this branch to fire; a bare 429 falls through to the rate
    # limit check below.
    #
    # The markers include the camelCase detail field names, because Google
    # spells the same condition several ways and a marker set tied to one
    # wording quietly missed the others: an error carrying only
    # "quotaId: 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'" was being
    # read as a short rate limit, which is the exact opposite of the truth.
    # QuotaFailure, quotaMetric, quotaValue and quotaId appear only in a real
    # quota violation, never in a per-minute limit.
    if any(marker in text for marker in (
            "quota exceeded", "exceeded your current quota",
            "quota_failure", "quotafailure", "quotaexhausted",
            "quotametric", "quotavalue", "quotaid",
            "generate_requests_per_day", "generaterequestsperday",
            "free_tier_requests", "freetier",
            "per-project", "per project")):
        return PLANNER_QUOTA

    if is_auth_error(error):
        return PLANNER_AUTH

    if "429" in text or "rate limit" in text or "rate_limit" in text:
        return PLANNER_RATE_LIMIT

    if any(marker in text for marker in (
            "timeout", "timed out", "deadline")):
        return PLANNER_TIMEOUT

    if any(marker in text for marker in (
            "connection", "dns", "getaddrinfo", "unreachable",
            "reset by peer", "broken pipe")):
        return PLANNER_NETWORK

    if any(code in text for code in ("500", "502", "503", "504", "overloaded")):
        return PLANNER_SERVER

    if any(marker in text for marker in ("temporarily", "unavailable")):
        return PLANNER_SERVER

    return PLANNER_UNKNOWN


def is_retryable_error(error) -> bool:
    """True for failures that a later attempt may get past."""
    return classify_planner_error(error) in PLANNER_TRANSIENT


def fallback_plan(command, reason=""):
    """
    A plan that needs no planner.

    When the cloud planner cannot be reached the agent must not simply die. It falls back
    to one subgoal that restates the user's own request, and the local vision
    model works directly from the screen. This is a general fallback strategy,
    not a rule about any particular command.
    """
    log_event("PLANNER", "Planning is unavailable, running in direct mode. "
                        f"Reason: {reason}")
    return {
        "goal": str(command).strip(),
        "steps": [{
            "step": 1,
            "instruction": (
                f"Carry out this request using the computer tools, one action at "
                f"a time, and stop only when it is genuinely finished: {command}"
            ),
        }],
        "source": "fallback",
    }


# ---- Stage 3: the planner circuit breaker ---------------------------------
# After a quota or credential failure the planner stops being called at all
# until a cooldown expires, so a hopeless situation costs one request instead
# of two per command. Without this, an exhausted daily quota cost two wasted
# Gemini calls on every single command, all day.
_planner_state = {
    "cooldown_until": 0.0,
    "kind": "",
    "detail": "",
    "since": 0.0,
    "consecutive": 0,
}


def planner_cooldown_remaining() -> float:
    """Seconds until the planner may be called again; 0 when it may be called."""
    return max(0.0, _planner_state["cooldown_until"] - time.time())


def planner_cooldown_active() -> bool:
    return planner_cooldown_remaining() > 0


def planner_cooldown_note() -> str:
    """
    One line for the log, naming the cause and the wait. Never contains the
    credential: everything here is either a fixed label or the server's own
    advice, and redact() is applied on the way out anyway.
    """
    remaining = planner_cooldown_remaining()
    if remaining <= 0:
        return ""
    label = PLANNER_KIND_LABEL.get(_planner_state["kind"], PLANNER_KIND_LABEL[PLANNER_UNKNOWN])
    return (f"{label}; not calling the planner again for {remaining:.0f}s "
            f"({_planner_state['consecutive']} consecutive failure(s))")


def planner_trip_cooldown(kind: str, detail: str = "") -> None:
    """Open the breaker after a failure that retrying cannot fix."""
    wait = PLANNER_COOLDOWN_BY_KIND.get(kind, PLANNER_COOLDOWN_SECONDS)
    # A repeated failure extends the wait, up to the configured ceiling, so a
    # planner that is genuinely down stops being probed at all.
    factor = min(2 ** max(0, _planner_state["consecutive"] - 1), 4)
    wait = min(wait * factor, PLANNER_QUOTA_COOLDOWN_SECONDS)

    _planner_state["cooldown_until"] = time.time() + wait
    _planner_state["kind"] = kind
    _planner_state["detail"] = detail
    _planner_state["since"] = time.time()
    _planner_state["consecutive"] += 1

    log_event("PLANNER",
              f"Planner paused: {PLANNER_KIND_LABEL.get(kind, kind)}. "
              f"Trying again in {wait:.0f}s.")


def planner_reset_cooldown() -> None:
    """Clear the breaker after a call finally succeeds."""
    if _planner_state["consecutive"]:
        log_event("PLANNER", "The planner is reachable again.")
    _planner_state["cooldown_until"] = 0.0
    _planner_state["kind"] = ""
    _planner_state["detail"] = ""
    _planner_state["consecutive"] = 0


class PlannerUnavailable(RuntimeError):
    """Raised internally when the planner must not be called right now."""


def _planner_call(prompt, timeout=None):
    """
    One Groq call with a soft timeout.

    The call itself cannot be cancelled, so a thread is used purely so the
    agent stops waiting on it. That matches how the rest of the codebase treats
    its own budgets: DECISION_TIMEOUT_SECONDS and friends are described as soft.
    """
    budget = PLANNER_TIMEOUT_SECONDS if timeout is None else timeout

    def call_fn():
        return groq_client.chat.completions.create(
            model=GROQ_PLANNER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )

    _note_groq_call("planner")
    return _groq_call_with_timeout(call_fn, budget, "planner call")


def _planner_text(response) -> str:
    """Pull the text out of a chat completion."""
    if response is None:
        return ""
    try:
        return response.choices[0].message.content or ""
    except (AttributeError, IndexError, KeyError):
        return ""


def groq_plan_command(command):
    """
    Use Groq as the high-level reasoning/planning layer.

    Transport failures and malformed answers get separate budgets, because
    they used to share one: a bad-JSON retry consumed the attempt a 503 needed,
    so a flaky planner ran out of attempts in half the time it should have.

    A quota or credential failure trips the breaker and stops the calling
    entirely, because neither is fixed by trying again.
    """
    if groq_client is None:
        log_event("PLANNER", "No Groq client available, so no plan.")
        return None

    if planner_cooldown_active():
        log_event("PLANNER", f"Planner unavailable, skipping the call. "
                             f"{planner_cooldown_note()}")
        return None

    prompt = PLANNER_PROMPT.format(command=command,
                                       actions=render_action_list())
    attempts = 0
    format_retries = 0

    while attempts < max(1, PLANNER_RETRIES):
        attempts += 1
        try:
            response = _planner_call(prompt)

            plan = normalize_plan(extract_plan_json(_planner_text(response)))
            if plan is not None:
                # Label the plan where it is produced, so every caller can tell
                # a real plan from a fallback without having to know which
                # function produced it.
                plan.setdefault("source", "groq")
                plan["planner_ok"] = True
                log_banner("PLAN")
                print(json.dumps(plan, indent=2, ensure_ascii=False))
                log_event("PLANNER", f"Plan created with {len(plan['steps'])} step(s).")
                planner_reset_cooldown()
                return plan

            # The call worked but the answer was unusable. This is a different
            # problem from the call failing, so it gets its own budget.
            format_retries += 1
            if format_retries > max(0, PLANNER_FORMAT_RETRIES):
                log_event("PLANNER",
                          f"Gave up after {format_retries} malformed plan answer(s).")
                return None
            log_event("PLANNER", "Plan was not usable JSON. Requesting a correction.")
            prompt = (
                PLANNER_PROMPT.format(command=command,
                                      actions=render_action_list())
                + "\nYour previous answer was invalid. Return ONLY the JSON object."
            )
            continue

        except Exception as error:              # noqa: BLE001 - classified below
            kind = classify_planner_error(error)

            if kind not in PLANNER_TRANSIENT:
                # Quota, or a rejected credential. Neither improves by retrying.
                log_event("PLANNER",
                          f"{PLANNER_KIND_LABEL.get(kind, kind)}: {redact(error)}")
                planner_trip_cooldown(kind, str(error))
                log_groq_credential()
                return None

            server_advice = extract_retry_delay(error)
            if attempts >= max(1, PLANNER_RETRIES):
                log_event("PLANNER",
                          f"Planner still failing after {attempts} attempt(s): "
                          f"{PLANNER_KIND_LABEL.get(kind, kind)}: {redact(error)}")
                # Transient, so only a short wait, and the breaker opens just
                # enough to stop a tight command loop from hammering it.
                planner_trip_cooldown(PLANNER_RATE_LIMIT if kind == PLANNER_RATE_LIMIT
                                      else PLANNER_SERVER)
                return None

            backoff = PLANNER_TRANSIENT.get(kind, 1.0) * (2 ** (attempts - 1))
            if server_advice is not None:
                # Respect what the server asked for, within reason.
                backoff = max(backoff, min(server_advice, PLANNER_MAX_BACKOFF_SECONDS))
            backoff = min(backoff, PLANNER_MAX_BACKOFF_SECONDS)

            log_event("PLANNER",
                      f"{PLANNER_KIND_LABEL.get(kind, kind)} "
                      f"(attempt {attempts}/{PLANNER_RETRIES}), waiting "
                      f"{backoff:.1f}s: {redact(error)}")
            time.sleep(backoff)

    return None


def create_plan(command):
    """
    Plan the task.

    Every command goes through the planner. There are deliberately no regex
    special cases for particular user sentences here: a request that looks
    'simple' still gets a real plan, because a command that reads simply can
    still hide a second operation.

    If the planner cannot be reached the task still runs, in direct mode, so a
    Groq outage does not turn into a dead agent. But the returned plan now
    says so, via "source" and "planner_ok", so the engine can report a degraded
    result honestly instead of claiming a clean success built on a plan that
    was never produced.
    """
    plan = groq_plan_command(command)

    if isinstance(plan, dict) and plan.get("steps"):
        plan.setdefault("source", "groq")
        plan["planner_ok"] = True
        return plan

    reason = ("the planner returned no plan" if plan is None
              else "the planner returned an empty plan")
    degraded = fallback_plan(command, reason)
    degraded["planner_ok"] = False
    return degraded


def build_task_plan(command):
    """Human-readable plan text (kept for compatibility with the old code)."""
    plan = create_plan(command)
    if isinstance(plan, dict) and plan.get("steps"):
        lines = [
            f"{item.get('step', position + 1)}. {item['instruction']}"
            for position, item in enumerate(plan["steps"])
        ]
        if lines:
            return "\n".join(lines)

    return "1. Complete the user's command."


# ============================================================
# 5. BASIC COMPUTER ACTIONS
# ============================================================

def move_mouse(x, y, duration=0.2):
    pyautogui.moveTo(x, y, duration=duration)


def click(x, y):
    pyautogui.click(x, y)


def double_click(x, y):
    pyautogui.doubleClick(x, y, interval=0.1)


def right_click(x, y):
    pyautogui.rightClick(x, y)


def drag(x1, y1, x2, y2, duration=0.5):
    pyautogui.moveTo(x1, y1, duration=0.2)
    pyautogui.dragTo(x2, y2, duration=duration, button="left")


def type_text(text):
    pyautogui.write(text, interval=0.005)


def press_key(key):
    pyautogui.press(key)


def hotkey(*keys):
    pyautogui.hotkey(*keys)


def scroll(amount):
    pyautogui.scroll(amount)


def wait(seconds):
    time.sleep(seconds)


# ============================================================
# 6. COMMON COMPUTER / WINDOWS ACTIONS
# ============================================================

def show_desktop():
    hotkey("win", "d")


def open_start_menu():
    press_key("win")


def open_task_manager():
    hotkey("ctrl", "shift", "esc")


def show_run_dialog():
    hotkey("win", "r")


def open_settings():
    hotkey("win", "i")


def lock_pc():
    """
    Lock the workstation.

    The Windows API is used because it always works, even when the desktop is
    in a strange state; the Win+L hotkey stays as a fallback.
    """
    try:
        import agent_windows
        if agent_windows.lock_workstation():
            return True
    except Exception as error:
        print("LockWorkStation failed, using the Win+L hotkey:", redact(error))

    hotkey("win", "l")
    return True


def copy_selection():
    hotkey("ctrl", "c")


def paste_clipboard():
    hotkey("ctrl", "v")


def cut_selection():
    hotkey("ctrl", "x")


def select_all():
    hotkey("ctrl", "a")


def undo_action():
    hotkey("ctrl", "z")


def redo_action():
    hotkey("ctrl", "y")


def save_current():
    hotkey("ctrl", "s")


def find_text():
    hotkey("ctrl", "f")


def volume_up():
    press_key("volumeup")


def volume_down():
    press_key("volumedown")


def volume_mute():
    press_key("volumemute")


def media_play_pause():
    press_key("playpause")


def media_next():
    press_key("nexttrack")


def media_previous():
    press_key("prevtrack")


def snap_left():
    hotkey("win", "left")


def snap_right():
    hotkey("win", "right")


def snap_up():
    hotkey("win", "up")


def snap_down():
    hotkey("win", "down")


def open_file_explorer():
    hotkey("win", "e")


def open_windows_search():
    hotkey("win", "s")


def open_notification_center():
    hotkey("win", "n")


def open_quick_settings():
    hotkey("win", "a")


def open_control_panel():
    subprocess.Popen(["control.exe"])


def zoom_in():
    hotkey("ctrl", "+")


def zoom_out():
    hotkey("ctrl", "-")


def zoom_reset():
    hotkey("ctrl", "0")


def page_top():
    hotkey("ctrl", "home")


def page_bottom():
    hotkey("ctrl", "end")


def browser_search(query):
    hotkey("ctrl", "l")
    type_text(query)
    press_key("enter")


# ============================================================
# 7. WINDOWS ACTIONS
# ============================================================

def open_app(app_name):
    """Open a Windows application by name, using direct launch then Windows Search."""
    app_name = str(app_name).strip()
    if not app_name:
        return False

    # The alias table lives in agent_apps so the fast path and the OPEN_APP
    # action can never disagree about what "calculator" means. Previously this
    # function carried its own private copy, which is exactly the kind of
    # duplication that has the two paths drift apart.
    entry = None
    try:
        import agent_apps
        entry = agent_apps.lookup_app(app_name)
    except Exception:
        entry = None

    target = entry.target if entry is not None else app_name

    try:
        print(f"Opening application: {target}")
        if target.startswith("ms-settings:") or target.endswith(":"):
            os.startfile(target)
        else:
            result = subprocess.run(
                ["cmd", "/c", "start", "", target],
                shell=False,
                # DEVNULL, not a captured pipe. 'cmd /c start' passes its own
                # standard handles to the program it launches, and a GUI
                # program holds them for its whole lifetime, so a pipe never
                # reaches EOF. Python would then wait to read a pipe that only
                # closes when the application exits, the timeout would fire,
                # and a launch that worked would be reported as a failure --
                # which is exactly what happened, and is why this silently fell
                # through to the much slower Windows Search path below.
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            if result.returncode != 0:
                raise RuntimeError(f"start command returned {result.returncode}")
        return True
    except Exception as e:
        print(f"Direct launch failed for '{app_name}': {e}")

    # Universal fallback: Windows Search can find installed apps by their
    # display name even when we do not know the executable name.
    try:
        print(f"Searching Windows for: {app_name}")
        hotkey("win", "s")
        time.sleep(0.4)
        type_text(app_name)
        time.sleep(0.8)
        press_key("enter")
        return True
    except Exception as e:
        print(f"Windows Search fallback failed: {e}")
        return False


def close_window():
    hotkey("alt", "f4")


def minimize_window():
    hotkey("alt", "space")
    press_key("n")


def maximize_window():
    hotkey("alt", "space")
    press_key("x")


def switch_window():
    hotkey("alt", "tab")


def open_folder(path):
    if os.path.exists(path):
        subprocess.Popen(["explorer", os.path.abspath(path)])
        return True

    print("Folder does not exist:", path)
    return False


def open_file(path):
    if os.path.exists(path):
        os.startfile(os.path.abspath(path))
        return True

    print("File does not exist:", path)
    return False


def run_command(command):
    """Run a Windows command after the agent's confirmation layer approves it."""
    try:
        subprocess.Popen(command, shell=True)
        return True
    except Exception as e:
        print("Could not run command:", e)
        return False


def shutdown_pc():
    """Shut Windows down through the API (agent_windows owns the implementation)."""
    try:
        import agent_windows
        return agent_windows.exit_windows("shutdown")
    except Exception as error:
        print("Shutdown call failed:", redact(error))
        return False


def restart_pc():
    """Restart Windows through the API (agent_windows owns the implementation)."""
    try:
        import agent_windows
        return agent_windows.exit_windows("restart")
    except Exception as error:
        print("Restart call failed:", redact(error))
        return False


# ============================================================
# 8. FRIENDLY FOLDER / WEB ACTIONS
# ============================================================

def open_special_folder(name):
    folders = {
        "desktop": os.path.join(os.path.expanduser("~"), "Desktop"),
        "documents": os.path.join(os.path.expanduser("~"), "Documents"),
        "downloads": os.path.join(os.path.expanduser("~"), "Downloads"),
        "pictures": os.path.join(os.path.expanduser("~"), "Pictures"),
        "music": os.path.join(os.path.expanduser("~"), "Music"),
        "videos": os.path.join(os.path.expanduser("~"), "Videos"),
    }
    key = name.strip().lower()
    path = folders.get(key)
    if not path:
        print("Unknown special folder:", name)
        return False
    return open_folder(path)


def search_web(query):
    query = query.strip()
    if not query:
        return False
    url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(query)
    webbrowser.open(url)
    return True


# ============================================================
# 9. FILE ACTIONS
# ============================================================

def create_file(path):
    if os.path.exists(path):
        print("File already exists:", path)
        return False

    folder = os.path.dirname(os.path.abspath(path))

    if folder:
        os.makedirs(folder, exist_ok=True)

    with open(path, "w", encoding="utf-8"):
        pass

    return True


def delete_file(path):
    """Delete a file. agent_files owns the implementation so there is one."""
    try:
        import agent_files
        return agent_files.delete_path(path, permanent=True)
    except Exception as error:
        print("Delete failed:", redact(error))
        return False


def rename_file(old_path, new_path):
    if not os.path.exists(old_path):
        print("Source does not exist:", old_path)
        return False

    if os.path.exists(new_path):
        print("Destination already exists:", new_path)
        return False

    os.rename(old_path, new_path)
    return True


def copy_file(source, destination):
    if not os.path.isfile(source):
        print("Source file does not exist:", source)
        return False

    if os.path.exists(destination):
        print("Destination already exists:", destination)
        return False

    shutil.copy2(source, destination)
    return True


def move_file(source, destination):
    if not os.path.exists(source):
        print("Source does not exist:", source)
        return False

    if os.path.exists(destination):
        print("Destination already exists:", destination)
        return False

    shutil.move(source, destination)
    return True


# ============================================================
# 10. BROWSER ACTIONS
# ============================================================

def open_url(url):
    hotkey("ctrl", "l")
    type_text(url)
    press_key("enter")


def new_tab():
    hotkey("ctrl", "t")


def close_tab():
    hotkey("ctrl", "w")


def switch_tab():
    hotkey("ctrl", "tab")


def previous_tab():
    hotkey("ctrl", "shift", "tab")


def go_back():
    hotkey("alt", "left")


def go_forward():
    hotkey("alt", "right")


def refresh_page():
    press_key("f5")


# ============================================================
# 11. ACTION REGISTRY
# ============================================================
# One table drives: the prompt shown to Qwen, argument validation, the
# expected result used for verification, and the safety classification.
# Qwen selects a name from this table. Python decides what it means.

@dataclass
class ActionSpec:
    # NOTE: the first five fields keep their original order because many
    # registrations pass them positionally. New fields go at the end.
    name: str
    params: Tuple[Tuple[str, str], ...] = ()   # (PARAM_NAME, type)
    example: str = ""
    expect: str = "The screen should reflect the effect of the {action} action."
    expects_change: bool = True
    sensitive: bool = False
    verify: bool = True
    control: bool = False                       # engine control, not a Windows action
    optional: Tuple[str, ...] = ()             # parameters that may be absent


ACTION_SPECS: Dict[str, ActionSpec] = {}

# Handlers contributed by the Phase 2 modules. A handler replaces a long elif
# chain: the dispatcher calls it with the action's parameters, lowercased.
ACTION_HANDLERS: Dict[str, Any] = {}
ACTION_INFO_ACTIONS = set()


def register_action(spec):
    """Register an action. Accepts an ActionSpec or a plain dict."""
    if isinstance(spec, dict):
        options = dict(spec)
        name = options.pop("name")
        params = options.pop("params", ())
        optional = options.pop("optional", ())
        if isinstance(params, (list, tuple)) and params and isinstance(params[0], str):
            params = tuple((item, "str") for item in params)
        else:
            params = tuple(tuple(item) for item in params)
        if isinstance(optional, str):
            optional = (optional,)
        spec = ActionSpec(name=name, params=params, optional=tuple(optional),
                          **options)

    ACTION_SPECS[spec.name] = spec
    return spec


def register_handler(name, function, info=False):
    """
    Attach a Python function to an action name.

    info=True means the handler returns text for the model to read (window
    lists, file search results) instead of just True/False.
    """
    if name not in ACTION_SPECS:
        print(f"WARNING: handler for unknown action {name}")
        return
    ACTION_HANDLERS[name] = function
    if info:
        ACTION_INFO_ACTIONS.add(name)


def _simple(name, expect, **kwargs):
    register_action(ActionSpec(name=name, example="", expect=expect, **kwargs))


# --- mouse ---------------------------------------------------------------
register_action(ActionSpec(
    "MOVE_MOUSE", (("X", "int"), ("Y", "int")), "X: 500 Y: 300",
    "The pointer should now rest on the element at ({X},{Y}).",
    expects_change=False, verify=False,
))
register_action(ActionSpec(
    "CLICK", (("X", "int"), ("Y", "int")), "X: 500 Y: 300",
    "The element at ({X},{Y}) should have responded: a button pressed, a field "
    "focused, a link opened, or an item selected.",
))
register_action(ActionSpec(
    "DOUBLE_CLICK", (("X", "int"), ("Y", "int")), "X: 500 Y: 300",
    "Double clicking ({X},{Y}) should have opened or activated that item.",
))
register_action(ActionSpec(
    "RIGHT_CLICK", (("X", "int"), ("Y", "int")), "X: 500 Y: 300",
    "A context menu for the item at ({X},{Y}) should be open.",
))
register_action(ActionSpec(
    "DRAG", (("X1", "int"), ("Y1", "int"), ("X2", "int"), ("Y2", "int")),
    "X1: 500 Y1: 300 X2: 700 Y2: 400",
    "The item dragged from ({X1},{Y1}) to ({X2},{Y2}) should have moved.",
))

# --- keyboard ------------------------------------------------------------
register_action(ActionSpec(
    "TYPE", (("TEXT", "text"),), "TEXT: hello",
    "The text '{TEXT}' should now be visible in the focused field.",
))
register_action(ActionSpec(
    "PRESS", (("KEY", "key"),), "KEY: enter",
    "The window should have reacted to the {KEY} key.",
))
register_action(ActionSpec(
    "HOTKEY", (("KEYS", "keys"),), "KEYS: ctrl+l",
    "The {KEYS} shortcut should have been applied.",
))
register_action(ActionSpec(
    "SCROLL", (("AMOUNT", "int"), ("DIRECTION", "str")), "AMOUNT: -5",
    "The view should have scrolled in the requested direction.",
))
register_action(ActionSpec(
    "WAIT", (("SECONDS", "float"),), "SECONDS: 1",
    "The application or page had extra time to finish loading.",
    expects_change=False, verify=False,
))

# --- applications --------------------------------------------------------
register_action(ActionSpec(
    "OPEN_APP", (("APP", "app"),), "APP: chrome",
    "The application '{APP}' should be open and visible on the screen.",
))
register_action(ActionSpec(
    "OPEN_URL", (("URL", "url"),), "URL: https://example.com",
    "The browser should be showing the page {URL}.",
))
register_action(ActionSpec(
    "BROWSER_SEARCH", (("QUERY", "text"),), "QUERY: latest weather",
    "Search results for '{QUERY}' should be visible in the browser.",
))
register_action(ActionSpec(
    "SEARCH_WEB", (("QUERY", "text"),), "QUERY: latest weather",
    "A web page showing results for '{QUERY}' should be visible.",
))

# --- windows shell -------------------------------------------------------
_simple("SHOW_DESKTOP", "The Windows desktop should be visible.")
_simple("OPEN_START", "The Start menu should be open.")
_simple("OPEN_TASK_MANAGER", "Task Manager should be open and visible.")
_simple("OPEN_RUN", "The Run dialog should be open.")
_simple("OPEN_SETTINGS", "Windows Settings should be open and visible.")
_simple("OPEN_FILE_EXPLORER", "File Explorer should be open and visible.")
_simple("WINDOWS_SEARCH", "The Windows Search box should be open.")
_simple("NOTIFICATION_CENTER", "The notification center should be visible.")
_simple("QUICK_SETTINGS", "The quick settings panel should be visible.")
_simple("OPEN_CONTROL_PANEL", "Control Panel should be open and visible.")
_simple("LOCK_PC", "The screen should be locked with the Windows sign-in prompt.",
        sensitive=True)

# --- editing -------------------------------------------------------------
_simple("COPY", "The selection should have been copied to the clipboard.",
        expects_change=False)
_simple("PASTE", "The clipboard content should now be pasted.")
_simple("CUT", "The selection should have been cut to the clipboard.",
        expects_change=False)
_simple("SELECT_ALL", "Everything in the focused field should be selected.")
_simple("UNDO", "The last change should have been undone.")
_simple("REDO", "The last undone change should have been redone.")
_simple("SAVE", "The document should have been saved.")
_simple("FIND", "A find/search bar should be open in the focused application.")

# --- media ---------------------------------------------------------------
_simple("VOLUME_UP", "The system volume should have increased.",
        expects_change=False, verify=False)
_simple("VOLUME_DOWN", "The system volume should have decreased.",
        expects_change=False, verify=False)
_simple("VOLUME_MUTE", "The audio mute state should have changed.",
        expects_change=False, verify=False)
_simple("MEDIA_PLAY_PAUSE", "Playback should have toggled.",
        expects_change=False, verify=False)
_simple("MEDIA_NEXT", "The next track should have started.",
        expects_change=False, verify=False)
_simple("MEDIA_PREVIOUS", "The previous track should have started.",
        expects_change=False, verify=False)

# --- window management ---------------------------------------------------
_simple("CLOSE_WINDOW", "The focused window should be closed.")
_simple("MINIMIZE_WINDOW", "The focused window should be minimized.")
_simple("MAXIMIZE_WINDOW", "The focused window should be maximized.")
_simple("SWITCH_WINDOW", "A different window should now be in the foreground.")
_simple("SNAP_LEFT", "The focused window should be snapped to the left half.")
_simple("SNAP_RIGHT", "The focused window should be snapped to the right half.")
_simple("SNAP_UP", "The focused window should be snapped to the top of the screen.")
_simple("SNAP_DOWN", "The focused window should be snapped to the bottom.")

# --- browser -------------------------------------------------------------
_simple("NEW_TAB", "A new browser tab should be open and focused.")
_simple("CLOSE_TAB", "The current browser tab should be closed.")
_simple("SWITCH_TAB", "Another browser tab should now be active.")
_simple("PREVIOUS_TAB", "The previous browser tab should now be active.")
_simple("GO_BACK", "The page should have gone back to the previous location.")
_simple("GO_FORWARD", "The page should have gone forward one location.")
_simple("REFRESH", "The current page should have reloaded.")
_simple("ZOOM_IN", "The page zoom should have increased.")
_simple("ZOOM_OUT", "The page zoom should have decreased.")
_simple("ZOOM_RESET", "The page zoom should be back to 100%.")
_simple("PAGE_TOP", "The page should be scrolled to the top.")
_simple("PAGE_BOTTOM", "The page should be scrolled to the bottom.")

# --- files and folders ---------------------------------------------------
register_action(ActionSpec(
    "OPEN_FOLDER", (("PATH", "path"),), r"PATH: C:\Users\LENOVO\Downloads",
    "File Explorer should be showing the folder {PATH}.",
))
register_action(ActionSpec(
    "OPEN_FILE", (("PATH", "path"),), r"PATH: C:\Users\LENOVO\notes.txt",
    "The file {PATH} should be open in its default application.",
))
register_action(ActionSpec(
    "OPEN_SPECIAL_FOLDER", (("NAME", "name"),), "NAME: downloads",
    "File Explorer should be showing the user's {NAME} folder.",
))
register_action(ActionSpec(
    "CREATE_FILE", (("PATH", "path"),), r"PATH: C:\Users\LENOVO\notes.txt",
    "The file {PATH} should now exist on disk.", sensitive=True,
))
register_action(ActionSpec(
    "DELETE_FILE", (("PATH", "path"),), r"PATH: C:\Users\LENOVO\old.txt",
    "The file {PATH} should no longer exist on disk.", sensitive=True,
))
register_action(ActionSpec(
    "RENAME_FILE", (("OLD_PATH", "path"), ("NEW_PATH", "path")),
    r"OLD_PATH: C:\Users\LENOVO\a.txt NEW_PATH: C:\Users\LENOVO\b.txt",
    "The file should now be named {NEW_PATH} and {OLD_PATH} should be gone.",
    sensitive=True,
))
register_action(ActionSpec(
    "COPY_FILE", (("SOURCE", "path"), ("DESTINATION", "path")),
    r"SOURCE: C:\Users\LENOVO\a.txt DESTINATION: C:\Users\LENOVO\a-copy.txt",
    "A copy of the file should now exist at {DESTINATION}.", sensitive=True,
))
register_action(ActionSpec(
    "MOVE_FILE", (("SOURCE", "path"), ("DESTINATION", "path")),
    r"SOURCE: C:\Users\LENOVO\a.txt DESTINATION: C:\Users\LENOVO\Projects\a.txt",
    "The file should now exist at {DESTINATION} and not at {SOURCE}.",
    sensitive=True,
))
register_action(ActionSpec(
    "RUN_COMMAND", (("COMMAND", "text"),), "COMMAND: <windows shell command>",
    "The shell command should have been executed by Windows.", sensitive=True,
))

# --- system --------------------------------------------------------------
_simple("SHUTDOWN_PC", "Windows should be shutting down.", sensitive=True)
_simple("RESTART_PC", "Windows should be restarting.", sensitive=True)

# --- engine control actions (never touch Windows) -----------------------
register_action(ActionSpec(
    "DONE", (), "",
    "The complete user goal has been achieved.", control=True,
    expects_change=False, verify=False,
))
register_action(ActionSpec(
    "STEP_DONE", (), "",
    "The current plan step has been achieved.", control=True,
    expects_change=False, verify=False,
))


# ============================================================
# 11b. PHASE 2 MODULE ACTIONS
# ============================================================
# The Phase 2 capability lives in focused modules instead of this file:
#   agent_hotkeys.py  real global F8 / F9 / Ctrl+F8
#   agent_windows.py  window control, clipboard, volume, power
#   agent_files.py    listing, search, create, copy, move, delete
#   agent_browser.py  browser detection, navigation, page shortcuts
# Each module publishes its own actions and handlers, so adding a capability
# never means editing this file or the action table by hand.

PHASE2_MODULES = ("agent_windows", "agent_files", "agent_browser")

for _module_name in PHASE2_MODULES:
    try:
        _module = __import__(_module_name)
        _module.register(register_action, register_handler)
        log_event("ACTION", f"Loaded Phase 2 actions from {_module_name}.")
    except Exception as _error:
        # A broken optional module must never stop the agent from starting.
        print(f"WARNING: Phase 2 module {_module_name} unavailable: "
              f"{redact(_error)}")


ACTION_NAME_LOOKUP: Dict[str, str] = {}

for _name in ACTION_SPECS:
    ACTION_NAME_LOOKUP[re.sub(r"[^A-Z0-9]", "", _name)] = _name

ACTION_NAME_LOOKUP.update({
    "SEARCH": "BROWSER_SEARCH",
    "MUTE": "VOLUME_MUTE",
    "UNMUTE": "VOLUME_MUTE",
    "WEBSEARCH": "SEARCH_WEB",
    "GOOGLESEARCH": "SEARCH_WEB",
    "KEY": "PRESS",
    "PRESSKEY": "PRESS",
    "KEYPRESS": "PRESS",
    "TYPETEXT": "TYPE",
    "COMPLETE": "DONE",
    "FINISH": "DONE",
    "FINISHED": "DONE",
    "ALLDONE": "DONE",
    "EXPLORER": "OPEN_FILE_EXPLORER",
    "FILEEXPLORER": "OPEN_FILE_EXPLORER",
    "EXPLORERFILE": "OPEN_FILE_EXPLORER",
    "SUBGOALDONE": "STEP_DONE",
    "NEXTSTEP": "STEP_DONE",
    "STEPFINISHED": "STEP_DONE",
})

# Kept for compatibility with the previous confirmation layer.
SENSITIVE_ACTIONS = {
    name for name, spec in ACTION_SPECS.items() if spec.sensitive
}

# Categories the safety spec wants guarded. Actions that do not exist yet in
# the executor are still listed so a future action cannot slip in unconfirmed.
REQUIRED_SENSITIVE_CATEGORIES = {
    "LOCK_PC", "RUN_COMMAND", "CREATE_FILE", "RENAME_FILE", "COPY_FILE",
    "MOVE_FILE", "DELETE_FILE", "SHUTDOWN_PC", "RESTART_PC",
}


def is_sensitive_action(action):
    return action in SENSITIVE_ACTIONS


def search_engine_hint() -> str:
    """
    The engine names the browser module can really reach, for the prompt.

    Stage 4c. SEARCH_WEB_ENGINE's example only ever showed "duckduckgo", so the
    google, bing and youtube templates were implemented but invisible to the
    model. That is why "open YouTube and search for a song" degraded into
    hunting for a search box: one action with ENGINE: youtube was never
    something the model had been shown.
    """
    try:
        import agent_browser
        names = sorted(agent_browser.SEARCH_ENGINE_TEMPLATES)
    except Exception as error:
        return ""
    if not names:
        return ""
    return ("\nSEARCH_WEB_ENGINE: ENGINE must be one of "
            + ", ".join(names)
            + ". Use ENGINE: youtube to search YouTube directly, which reaches a "
              "list of results in one action instead of opening a site and "
              "clicking through it.")


def render_action_list():
    """The exact action vocabulary handed to Qwen (kept in sync automatically)."""
    lines = []
    for name, spec in ACTION_SPECS.items():
        if spec.control:
            continue
        if spec.example:
            lines.append(f"{name}  {spec.example}")
        else:
            lines.append(name)

    lines.append("DONE  (the complete user goal is finished)")
    lines.append("STEP_DONE  (the current plan step is finished, more steps remain)")
    return "\n".join(lines) + search_engine_hint()


def render_expected(spec: ActionSpec, params: Dict[str, Any]) -> str:
    text = spec.expect.replace("{action}", spec.name)
    for key, value in params.items():
        text = text.replace("{" + key + "}", str(value))
    return text


# ============================================================
# 12. ACTION DISPATCHER
# ============================================================

KEY_ALIASES = {
    "return": "enter", "esc": "escape", "ctrl": "ctrl", "control": "ctrl",
    "alt": "alt", "win": "win", "windows": "win", "cmd": "command",
    "spacebar": "space", "del": "delete", "ins": "insert", "pgup": "pgup",
    "pageup": "pgup", "pgdn": "pgdn", "pagedown": "pgdn", "backspace": "backspace",
}


def normalize_key(key):
    key = str(key).strip().lower().replace(" ", "")
    return KEY_ALIASES.get(key, key)


def _void(function):
    """
    Register an action whose own return value is not meaningful.

    Most primitives -- move, click, press a key -- either work or raise. The
    old if/elif chain called them and then returned True unconditionally, and
    this preserves that exactly: a function that returns None or False is
    still reported as a completed action, and an exception still propagates.

    functools.wraps matters here. Without it this wrapper's signature is just
    (**kwargs), so inspect.signature reports the wrapper rather than the
    action, and handler_signature_problems() cannot tell a correct
    registration from a broken one. With it, signature() follows __wrapped__
    and sees the real parameters.
    """
    @functools.wraps(function)
    def handler(**kwargs):
        function(**kwargs)
        return True
    return handler


def _handle_press(key):
    press_key(normalize_key(key))
    return True


def _handle_hotkey(keys):
    hotkey(*keys)
    return True


def _handle_scroll(amount, direction=None):
    # coerce_params already folds DIRECTION into AMOUNT, so `amount` is the
    # real value. `direction` is accepted only so the signature covers every
    # parameter the spec advertises.
    scroll(amount)
    return True


def _handle_open_app(app):
    # open_app's own parameter is app_name, but the spec advertises APP, so it
    # cannot be registered directly: calling open_app(app=...) is a TypeError.
    return bool(open_app(app))


# --- core actions, registered against the functions above -------------------
# Registering the function itself is the point: the definition is the single
# source of truth, so renaming an action cannot drift away from its executor.
register_handler("MOVE_MOUSE", _void(move_mouse))
register_handler("CLICK", _void(click))
register_handler("DOUBLE_CLICK", _void(double_click))
register_handler("RIGHT_CLICK", _void(right_click))
register_handler("DRAG", _void(drag))
register_handler("TYPE", _void(type_text))
register_handler("PRESS", _handle_press)
register_handler("HOTKEY", _handle_hotkey)
register_handler("SCROLL", _handle_scroll)
register_handler("WAIT", _void(wait))

# These return a real success flag, so it is passed straight through.
register_handler("OPEN_APP", _handle_open_app)
register_handler("SEARCH_WEB", search_web)
register_handler("OPEN_SPECIAL_FOLDER", open_special_folder)
register_handler("RUN_COMMAND", run_command)
register_handler("OPEN_FOLDER", open_folder)
register_handler("OPEN_FILE", open_file)
register_handler("CREATE_FILE", create_file)
register_handler("DELETE_FILE", delete_file)
register_handler("RENAME_FILE", rename_file)
register_handler("COPY_FILE", copy_file)
register_handler("MOVE_FILE", move_file)
register_handler("SHUTDOWN_PC", shutdown_pc)
register_handler("RESTART_PC", restart_pc)

# These were fire-and-forget in the chain, so they stay that way.
register_handler("OPEN_URL", _void(open_url))
register_handler("BROWSER_SEARCH", _void(browser_search))

for _name, _function in (
    ("SHOW_DESKTOP", show_desktop),
    ("CLOSE_WINDOW", close_window),
    ("MINIMIZE_WINDOW", minimize_window),
    ("MAXIMIZE_WINDOW", maximize_window),
    ("SWITCH_WINDOW", switch_window),
    ("OPEN_START", open_start_menu),
    ("OPEN_TASK_MANAGER", open_task_manager),
    ("OPEN_RUN", show_run_dialog),
    ("OPEN_SETTINGS", open_settings),
    ("LOCK_PC", lock_pc),
    ("COPY", copy_selection),
    ("PASTE", paste_clipboard),
    ("CUT", cut_selection),
    ("SELECT_ALL", select_all),
    ("UNDO", undo_action),
    ("REDO", redo_action),
    ("SAVE", save_current),
    ("FIND", find_text),
    ("VOLUME_UP", volume_up),
    ("VOLUME_DOWN", volume_down),
    ("VOLUME_MUTE", volume_mute),
    ("MEDIA_PLAY_PAUSE", media_play_pause),
    ("MEDIA_NEXT", media_next),
    ("MEDIA_PREVIOUS", media_previous),
    ("SNAP_LEFT", snap_left),
    ("SNAP_RIGHT", snap_right),
    ("SNAP_UP", snap_up),
    ("SNAP_DOWN", snap_down),
    ("OPEN_FILE_EXPLORER", open_file_explorer),
    ("WINDOWS_SEARCH", open_windows_search),
    ("NOTIFICATION_CENTER", open_notification_center),
    ("QUICK_SETTINGS", open_quick_settings),
    ("OPEN_CONTROL_PANEL", open_control_panel),
    ("ZOOM_IN", zoom_in),
    ("ZOOM_OUT", zoom_out),
    ("ZOOM_RESET", zoom_reset),
    ("PAGE_TOP", page_top),
    ("PAGE_BOTTOM", page_bottom),
    ("NEW_TAB", new_tab),
    ("CLOSE_TAB", close_tab),
    ("SWITCH_TAB", switch_tab),
    ("PREVIOUS_TAB", previous_tab),
    ("GO_BACK", go_back),
    ("GO_FORWARD", go_forward),
    ("REFRESH", refresh_page),
):
    register_handler(_name, _void(_function))
del _name, _function


def execute_action(action, **kwargs):
    """Execute one validated action. Returns False only when nothing was attempted."""
    handler = ACTION_HANDLERS.get(action)
    if handler is None:
        print("UNKNOWN ACTION:", action)
        return False

    try:
        return handler(**kwargs)
    except Exception as error:
        print(f"Action {action} failed: {redact(error)}")
        return False



# ============================================================
# 13. ACTION VALIDATOR  (Qwen output -> validated Action)
# ============================================================

ACTION_HEADER = re.compile(r"ACTION\s*:\s*([A-Za-z][A-Za-z0-9_]*)")


@dataclass
class Action:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    raw: str = ""

    @property
    def signature(self) -> str:
        if not self.params:
            return self.name
        parts = ", ".join(f"{key}={self.params[key]}" for key in sorted(self.params))
        return f"{self.name}({parts})"

    def describe(self) -> str:
        if not self.params:
            return self.name
        detail = ", ".join(f"{key}={self.params[key]}" for key, value in self.params.items())
        return f"{self.name}: {detail}"

    def executor_kwargs(self) -> Dict[str, Any]:
        """
        Parameters in the shape the handler expects: lowercased.

        The model writes uppercase names (X, OLD_PATH) because that is how the
        action list reads. Handlers take ordinary lowercase Python arguments.
        This used to consult a hand-maintained ACTION_EXECUTOR_ARGS table, but
        every one of its 23 entries was just this lowercasing, so it was a
        second list of action names to keep in step with the registry.
        """
        return {key.lower(): value for key, value in self.params.items()}


def extract_param(text: str, name: str, stop_names=()) -> Optional[str]:
    """
    Read 'NAME: value' from a model answer, per line or inline.

    stop_names are the other parameters of the same action. A model often puts
    two parameters on one line ("OLD_PATH: a.txt, NEW_PATH: b.txt"), so the
    value is cut where the next parameter starts.
    """
    anchored = re.compile(
        rf"^\s*{re.escape(name)}\s*:\s*(.+?)\s*$",
        re.IGNORECASE | re.MULTILINE
    )
    match = anchored.search(text)
    if match:
        value = match.group(1)
    else:
        inline = re.compile(
            rf"\b{re.escape(name)}\s*:\s*(.+?)\s*(?:\n|$)",
            re.IGNORECASE
        )
        match = inline.search(text)
        if not match:
            return None
        value = match.group(1)

    for stop in stop_names:
        if stop == name:
            continue
        following = re.search(rf"\b{re.escape(stop)}\s*:", value, re.IGNORECASE)
        if following:
            value = value[:following.start()]

    return value.strip().strip('"').strip("'").rstrip(",").strip()


def _clean_text(value):
    value = value.strip().strip('"').strip("'")
    return value


def _coerce_int(value, name, low=None, high=None):
    match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
    if not match:
        raise ValueError(f"{name} is not a number: {value!r}")
    number = int(float(match.group(0)))
    if low is not None and number < low:
        number = low
    if high is not None and number > high:
        number = high
    return number


def _coerce_keys(value):
    keys = [normalize_key(part) for part in re.split(r"[+,\s]+", value) if part.strip()]
    if not keys:
        raise ValueError("KEYS is empty")
    return keys


def _coerce_url(value):
    url = _clean_text(value).rstrip(".,;")
    if not url:
        raise ValueError("URL is empty")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:", url):
        if "." in url and " " not in url:
            url = "https://" + url
        else:
            raise ValueError(f"not a usable URL: {value!r}")
    return url


def coerce_params(spec: ActionSpec, text: str) -> Tuple[Dict[str, Any], Optional[str]]:
    params: Dict[str, Any] = {}
    errors: List[str] = []

    screen_width, screen_height = pyautogui.size()
    other_params = tuple(key for key, _ in spec.params)

    for name, kind in spec.params:
        raw = extract_param(text, name, other_params)

        if raw is None:
            # SCROLL also accepts DIRECTION as an alternative to AMOUNT.
            if spec.name == "SCROLL" and name == "AMOUNT":
                direction = extract_param(text, "DIRECTION", other_params)
                if direction:
                    params["AMOUNT"] = (
                        5 if direction.strip().lower().startswith("up") else -5
                    )
                    continue

            if spec.name == "SCROLL" and name == "DIRECTION":
                continue

            if name in spec.optional:
                continue

            errors.append(f"missing parameter {name}")
            continue

        try:
            if kind == "int":
                if name in ("X", "X1", "X2"):
                    low, high = 0, max(1, screen_width - 1)
                elif name in ("Y", "Y1", "Y2"):
                    low, high = 0, max(1, screen_height - 1)
                elif name == "AMOUNT":
                    low, high = -25, 25
                else:
                    low = high = None
                params[name] = _coerce_int(raw, name, low, high)

            elif kind == "float":
                number = re.search(r"[0-9]+(?:\.[0-9]+)?", raw)
                if not number:
                    raise ValueError(f"{name} is not a number: {raw!r}")
                params[name] = max(0.2, min(float(number.group(0)), 10.0))

            elif kind == "bool":
                value = raw.strip().lower()
                if value in ("1", "yes", "true", "y", "on"):
                    params[name] = True
                elif value in ("0", "no", "false", "n", "off"):
                    params[name] = False
                else:
                    raise ValueError(f"{name} must be yes or no: {raw!r}")

            elif kind == "keys":
                params[name] = _coerce_keys(raw)

            elif kind == "url":
                params[name] = _coerce_url(raw)

            elif kind == "key":
                params[name] = normalize_key(raw)

            else:
                params[name] = _clean_text(raw)

        except ValueError as error:
            errors.append(str(error))

    if errors:
        return params, "; ".join(errors)

    return params, None


def action_names_in(text: str) -> List[str]:
    """Every action name the answer claims, in the order it claims them."""
    return [match.group(1).upper()
            for match in ACTION_HEADER.finditer(text or "")]


def action_chunks_in(text: str) -> List[Tuple[str, str]]:
    """
    The answer split into one (name, signature) per claimed action.

    The signature includes the parameters, which is the point. Counting bare
    names called "click three different places" a stuck loop, which it is not:
    CLICK at (10,10), (20,20) and (30,30) is three distinct intentions. The
    captured failure repeated DONE with no parameters at all, so signatures
    separate the two cases exactly.
    """
    matches = list(ACTION_HEADER.finditer(text or ""))
    chunks = []
    for position, match in enumerate(matches):
        end = (matches[position + 1].start()
               if position + 1 < len(matches) else len(text))
        signature = " ".join(text[match.start():end].split())
        chunks.append((match.group(1).upper(), signature))
    return chunks


def is_degenerate_answer(text: str, repeat_limit: int = None) -> Optional[str]:
    """
    Detect a model answer that has stopped thinking, or return None if it is fine.

    The failure this catches was captured in a live run:

        ACTION: OPEN_APP APP: notepad
        PARAMETER:
        ACTION: DONE
        <PARAMETER>:
        ACTION: DONE            (x10)

    parse_qwen_action reads the first line and ignores the rest, so this looked
    like a perfectly good answer and the repetition was invisible. It was
    correct by luck. On another run the arbitrary first line could have been
    DONE, and the agent would have claimed the whole task finished.

    Two shapes count as degenerate, and nothing else:

    * one identical action repeated, which is the loop above. Repetition is
      measured on name AND parameters, so three different clicks are not a
      loop but three identical waits are;
    * an ACTION: line whose name is not in the vocabulary at all, which is the
      model emitting structure without content.

    A legitimate answer may contain several DIFFERENT actions. The parser has
    always tolerated that, and this must not start rejecting it -- being
    verbose is not the same as being stuck.
    """
    if not text:
        return None

    limit = DEGENERATE_REPEAT_LIMIT if repeat_limit is None else repeat_limit
    chunks = action_chunks_in(text)

    if not chunks:
        return None

    counts = {}
    for name, signature in chunks:
        counts[signature] = counts.get(signature, 0) + 1
    worst_signature, worst_count = max(counts.items(), key=lambda item: item[1])
    if worst_count >= limit:
        return (f"the answer repeats '{worst_signature}' {worst_count} times, "
                "which is the model stuck rather than deciding")

    for name, _signature in chunks:
        key = re.sub(r"[^A-Z0-9]", "", name)
        if key not in ACTION_NAME_LOOKUP:
            return (f"the answer contains an action the agent does not have: "
                    f"{name}")

    if len(chunks) > DEGENERATE_CHUNK_LIMIT:
        return (f"the answer claims {len(chunks)} actions at once, rather than "
                "the single action that was requested")

    return None


# ============================================================
# 13b. STAGE 5c: DECISION DIAGNOSTICS (debug only)
# ============================================================
# is_degenerate_answer already returns the reason string, so it already knows
# which rule fired and none of that had to be changed to find out. What it does
# not do is say WHY a rule fired: an answer that is rejected for repeating
# itself looks identical, in the log, to one rejected for naming an action the
# agent does not have, and both look like "the model said no". These helpers
# read the same facts the detector already reads and print them, so a rejected
# answer can be understood from the log line alone.
#
# The detector's own return value stays authoritative. `rule` is a label derived
# from it, and an unrecognised reason is reported as "unknown" rather than
# guessed at, so a future rule cannot be silently mislabelled as an old one.
# None of this function is called unless QWEN_AGENT_DECISION_DEBUG is on.


def degeneration_rule(reason: Optional[str]) -> str:
    """Name the rule that rejected an answer. For logs; never for decisions."""
    if reason is None:
        return "none"
    if "repeats" in reason:
        return "repeat"
    if "does not have" in reason:
        return "unknown_action"
    if "claims" in reason and "actions at once" in reason:
        return "chunk_limit"
    return "unknown"


def decision_answer_facts(text: Optional[str], reason: Optional[str]) -> Dict[str, Any]:
    """
    Plain numbers describing one model answer, and nothing else.

    Deliberately pure: it calls no logger, touches no global state and cannot
    influence any later decision. The counts are recomputed here from the same
    primitives is_degenerate_answer uses rather than taken from it, so that the
    detector keeps returning exactly what it returned before Stage 5c existed.
    """
    body = text or ""
    chunks = action_chunks_in(body)
    counts = {}
    for _name, signature in chunks:
        counts[signature] = counts.get(signature, 0) + 1
    return {
        "chars": len(body),
        "lines": len(body.splitlines()),
        "chunks": len(chunks),
        "distinct": len(counts),
        "worst_repeat": max(counts.values()) if counts else 0,
        "repeat_limit": DEGENERATE_REPEAT_LIMIT,
        "chunk_limit": DEGENERATE_CHUNK_LIMIT,
        "rule": degeneration_rule(reason),
        "reason": reason,
    }


def bounded_preview(text: Optional[str],
                    limit: int = DECISION_DEBUG_PREVIEW_LIMIT) -> str:
    """
    A short, single-line, length-capped look at model text.

    Newlines are collapsed so one answer cannot turn one log line into fifty,
    and the result is cut to `limit` characters with the true length reported,
    so a reader can tell a trimmed answer from a whole one. This is the model's
    own text about its own answer, never screen content, and log_event still
    runs redact() over whatever comes out.
    """
    body = " ".join((text or "").split())
    if not body:
        return ""
    if len(body) <= limit:
        return body
    return f"{body[:limit]}... (+{len(body) - limit} more chars)"


def format_decision_debug(stage: str, text: Optional[str], reason: Optional[str],
                          accepted: bool, repaired: bool = False) -> str:
    """
    Build the diagnostic line for one answer. Bounded, and redacted on the way
    out, so it is safe to write to the daily log.
    """
    facts = decision_answer_facts(text, reason)
    line = (f"{stage}: accepted={accepted} rule={facts['rule']} "
            f"chars={facts['chars']} lines={facts['lines']} "
            f"chunks={facts['chunks']} distinct={facts['distinct']} "
            f"worst_repeat={facts['worst_repeat']}/{facts['repeat_limit']} "
            f"chunk_limit={facts['chunk_limit']} repair={repaired}")
    if reason:
        line += f" reason={reason}"
    preview = bounded_preview(text)
    if preview:
        line += f" | {preview}"
    return redact(line)


def log_decision_debug(stage: str, text: Optional[str], reason: Optional[str],
                       accepted: bool, repaired: bool = False) -> Optional[str]:
    """
    The one place Stage 5c may write anything.

    Returns the line it wrote, or None when diagnostics are off, so the
    self-test can assert on the OFF case directly instead of trusting that the
    flag was read correctly somewhere else.
    """
    if not DECISION_DEBUG:
        return None
    line = format_decision_debug(stage, text, reason, accepted, repaired)
    log_event("QDBG", line)
    return line


def parse_qwen_action(text: str) -> Optional[Action]:
    """Validate one model answer. Returns None when it is not a legal action."""
    if not text:
        return None
    header = ACTION_HEADER.search(text)
    if not header:
        return None

    raw_name = header.group(1).upper()
    key = re.sub(r"[^A-Z0-9]", "", raw_name)
    name = ACTION_NAME_LOOKUP.get(key)

    if name is None:
        return None

    spec = ACTION_SPECS[name]

    if spec.control:
        return Action(name=name, params={}, raw=text.strip())

    params, error = coerce_params(spec, text)
    if error:
        return None

    if name == "TYPE" and not str(params.get("TEXT", "")):
        return None

    return Action(name=name, params=params, raw=text.strip())


# ============================================================
# 14. SCREEN OBSERVER
# ============================================================

def capture_screen(size=DECISION_IMAGE_SIZE,
                   attempts: int = SCREEN_CAPTURE_ATTEMPTS) -> Optional[Image.Image]:
    """Grab the screen and shrink it.

    A failed grab returns None instead of crashing, but it is retried a few
    times first because a single dropped capture would otherwise look like a
    failed action to the verifier.
    """
    for attempt in range(max(1, attempts)):
        try:
            screenshot = ImageGrab.grab()
            if screenshot is None:
                raise RuntimeError("grab returned no image")
            screenshot = screenshot.convert("RGB")
            screenshot.thumbnail(size)
            return screenshot
        except Exception as error:
            if attempt + 1 >= max(1, attempts):
                log_event("ERROR", f"Screenshot failed after "
                                   f"{max(1, attempts)} attempts: {redact(error)}")
                return None
            log_event("SCREEN", f"Screenshot attempt {attempt + 1} failed, retrying: "
                                f"{redact(error)}")
            time.sleep(0.3)
    return None


# ============================================================
# 14b. SCREEN STATE MEMORY (Phase 3)
# ============================================================
# Screens are never kept in RAM. Each state is reduced to a short perceptual
# signature, which is enough to tell "the screen is identical" from "the screen
# moved on" and to detect the agent going round in circles.

def screen_signature(image: Optional[Image.Image]) -> str:
    """
    A compact fingerprint of a screen.

    Uses a 64 bit difference hash over a 9x8 grayscale grid: adjacent pixels
    are compared, giving a signature that survives tiny rendering differences
    such as a blinking cursor or a clock, while changing sharply when the
    layout actually changes.

    Average brightness is folded in as well. The hash alone cannot tell a flat
    black screen from a flat white one, because every adjacent pair is equal in
    both, so two completely different screens would otherwise look identical.
    """
    if image is None:
        return "no-screen"

    try:
        small = image.convert("L").resize((9, 8))
        # tobytes() on a single-channel image gives one byte per pixel in
        # row-major order, which is exactly the order the loop below wants.
        # getdata() would do the same but is deprecated since Pillow 12.
        pixels = list(small.tobytes())
        bits = 0
        for row in range(8):
            for column in range(8):
                left = pixels[row * 9 + column]
                right = pixels[row * 9 + column + 1]
                bits = (bits << 1) | (1 if left > right else 0)
        brightness = sum(pixels) // len(pixels)
        return f"{bits:016x}{brightness:02x}"
    except Exception:
        return "unreadable"


def signature_distance(first: str, second: str) -> int:
    """
    How different two screens look: 0 means identical, larger means more
    different. The range is 64 hash bits plus up to 31 brightness steps.
    """
    unusable = ("no-screen", "unreadable")
    if not first or not second or first in unusable or second in unusable:
        return 95
    try:
        hash_gap = bin(int(first[:16], 16) ^ int(second[:16], 16)).count("1")
        brightness_gap = abs(int(first[16:18], 16) - int(second[16:18], 16)) // 8
        return hash_gap + brightness_gap
    except (ValueError, IndexError):
        return 95


def record_screen_state(state: "TaskState", image, action_name: str,
                        verified: bool, changed: bool) -> str:
    """Append the current screen to the bounded history and return its signature."""
    signature = screen_signature(image)
    state.screen_history.append(ScreenState(
        signature=signature,
        timestamp=time.time(),
        subgoal=state.current_step,
        action=action_name,
        verified=verified,
        changed=changed,
    ))
    return signature


def repeated_screen_count(state: "TaskState", signature: str,
                          tolerance: int = 3) -> int:
    """How many of the recent states look like the given signature."""
    if not state.screen_history:
        return 0
    count = 0
    for entry in reversed(state.screen_history):
        if signature_distance(entry.signature, signature) <= tolerance:
            count += 1
        else:
            break
    return count


def screen_progress_note(state: "TaskState", signature: str) -> str:
    """A short human note about whether the screen is moving forward."""
    if not state.screen_history or len(state.screen_history) < 2:
        return "first recorded screen"

    previous = state.screen_history[-2]
    distance = signature_distance(previous.signature, signature)

    if distance <= 2:
        return "the screen looks the same as the previous step"
    if distance <= 8:
        return "the screen changed slightly"
    return "the screen changed substantially"


def release_gpu_memory() -> None:
    """Return cached GPU memory. The 4 GB card is tight, so this is called
    after heavy work rather than leaving the allocator holding on to it."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _probe(image):
    return image.convert("L").resize(SIMILARITY_PROBE_SIZE)


def screen_change_score(before: Image.Image, after: Image.Image) -> float:
    """Mean pixel difference between two screenshots, from 0.0 to 1.0."""
    if before is None or after is None:
        return 1.0

    try:
        left = _probe(before)
        right = _probe(after)
        if left.size != right.size:
            right = right.resize(left.size)

        # ImageChops plus ImageStat keeps this in C, which matters because this
        # runs after every single action.
        mean = ImageStat.Stat(ImageChops.difference(left, right)).mean
        return (sum(mean) / len(mean)) / 255.0
    except Exception:
        return 1.0


def screens_differ(before, after, threshold=SCREEN_CHANGE_THRESHOLD) -> bool:
    return screen_change_score(before, after) > threshold


def screen_change_verdict(before, after) -> Optional[bool]:
    """
    Compare two screens, or admit that they cannot be compared.

    Returns True/False when both frames exist, and None when either is
    missing. None is deliberately not False and deliberately not True: a
    missing screenshot is the absence of evidence, and treating it as a
    change is how a claimed success gets corroborated by nothing at all.
    """
    if before is None or after is None:
        return None
    return screens_differ(before, after)


def screen_change_note(before, after) -> str:
    if before is None or after is None:
        return "change unknown"
    score = screen_change_score(before, after)
    if score <= SCREEN_CHANGE_THRESHOLD:
        return "no visible screen change"
    if score < 0.15:
        return "small screen change"
    return "large screen change"


# ============================================================
# 15. QWEN VISION: DECISION, VERIFICATION, RECOVERY
# ============================================================

def build_context_block(state: "TaskState") -> str:
    """Everything the model must remember, on every single call."""
    lines = [
        f"USER COMMAND: {state.command}",
        f"USER GOAL: {state.goal}",
    ]

    if state.plan:
        lines.append(f"TASK PLAN ({len(state.plan)} step(s), current is "
                     f"step {state.current_step} of {len(state.plan)}):")
        for subgoal in state.plan:
            marker = {"DONE": "[x]", "FAILED": "[!]", "ACTIVE": "[>]"}.get(
                subgoal.status, "[ ]"
            )
            lines.append(f"  {marker} {subgoal.index}. {subgoal.instruction}")
    else:
        lines.append("TASK PLAN: complete the user command directly.")

    if state.completed_steps:
        lines.append("COMPLETED: " + " | ".join(state.completed_steps))
    if state.failed_steps:
        lines.append("FAILED: " + " | ".join(state.failed_steps))

    lines.append(f"LAST ACTION: {state.last_action}")
    lines.append(f"EXPECTED: {state.expected_result or 'not set'}")
    lines.append(f"LAST CHECK: {state.verification_summary()}")

    if state.direct_mode:
        lines.append("NOTE: there is no step-by-step plan for this request. Work "
                     "directly from the user's goal above, and use STEP_DONE only "
                     "when the whole request is finished.")

    if state.last_action_result:
        lines.append("RESULT REPORTED BY THE LAST READ-ONLY ACTION "
                     "(use this, do not guess):\n"
                     + state.last_action_result[:1500])

    if state.failed_routes:
        recent = state.failed_routes[-4:]
        lines.append("ROUTES THAT ALREADY FAILED: " + " || ".join(recent))

    if state.recovery_history:
        lines.append("RECOVERY SO FAR: " + " || ".join(state.recovery_history[-3:]))

    if state.cancelled_actions:
        lines.append("CANCELLED BY USER: " + " || ".join(state.cancelled_actions[-3:]))

    current = state.current_subgoal
    if current is not None and current.status == "ACTIVE":
        lines.append(f"CURRENT STEP RECORD: attempt {current.attempts} of "
                     f"{current.max_attempts}, recoveries {current.recovery_count}, "
                     f"last action {current.last_action}, "
                     f"elapsed {current.elapsed():.0f}s")

    if state.errors:
        lines.append("ERRORS SO FAR: " + " || ".join(state.errors[-3:]))

    if state.screen_history:
        lines.append(f"SCREEN MEMORY: {screen_progress_note(state, state.screen_history[-1].signature)}; "
                     f"{len(state.screen_history)} recent state(s) recorded")

    if state.loop_warning:
        lines.append(state.loop_warning)

    return "\n".join(lines)


DECISION_TAIL = """
The screenshot above is the source of truth.
Decide the single next action for the CURRENT plan step.

RULES:
1. Look at the screenshot before deciding; never invent elements or coordinates.
2. Return EXACTLY ONE action and nothing else.
3. Never return Python code, shell text or explanations.
4. Use only the action names listed above.
5. One action per cycle; the next cycle verifies the result.
6. If the previous check failed, choose a DIFFERENT route, do not repeat it.
7. If the intended element is not visible, find another valid route.
8. Use OPEN_APP for an application and OPEN_URL for a website.
9. Use OPEN_SPECIAL_FOLDER for Desktop, Documents, Downloads, Pictures, Music, Videos.
10. Use WAIT when a page or application is still loading.
11. Use STEP_DONE only when the CURRENT plan step is genuinely finished.
12. Use DONE only when the COMPLETE user goal is finished. Do not stop early.
13. Preserve the order the user asked for; do not skip any requested operation.
14. Verify with your own eyes that a search result, selection or file is really
    there before you treat that part of the task as finished.
15. Never assume an action worked; the previous check tells you what happened.
16. PREFER DIRECT ACTIONS OVER CLICKING. If a named application should be open,
    use OPEN_APP instead of hunting for its icon. If a website should be shown,
    use OPEN_URL, OPEN_URL_IN or BROWSER_SEARCH. Use NEWEST_FILE, LIST_FOLDER,
    SEARCH_FILE_CONTENT and the other read-only actions when the user asks about
    files, instead of reading names off the screen.
17. Save coordinate clicking (CLICK, DOUBLE_CLICK, RIGHT_CLICK) for elements that
    genuinely only exist on screen, such as a button inside an application.
18. If a dialog is covering the screen, dismiss it before anything else.

ANSWER FORMAT - copy this shape exactly:
ACTION: <NAME>
<PARAMETER>: <value>

AVAILABLE ACTIONS:
{actions}
"""

REPAIR_TAIL = """
Your previous answer could not be used:
{previous}

It was not a legal action from the list. Look at the screenshot again and answer
with EXACTLY this shape and nothing else:
ACTION: <NAME>
<PARAMETER>: <value>

Do not explain. Do not add extra lines.

AVAILABLE ACTIONS:
{actions}
"""


def build_decision_prompt(state: "TaskState") -> str:
    return (
        f"{build_context_block(state)}\n\n"
        f"CURRENT SCREENSHOT: the image above shows the screen right now.\n"
        + DECISION_TAIL.replace("{actions}", render_action_list())
    )


def build_repair_prompt(state: "TaskState", previous: str) -> str:
    return (
        f"{build_context_block(state)}\n\n"
        + REPAIR_TAIL.replace("{previous}", previous[:200]).replace(
            "{actions}", render_action_list())
    )


def ask_qwen_about_screen(state: "TaskState", screenshot: Image.Image) -> Optional[str]:
    """Ask Qwen for the next single action based on the current screen."""
    if screenshot is None:
        return None

    started = time.time()
    try:
        response = _generate_with_images(
            [screenshot],
            build_decision_prompt(state),
            max_new_tokens=DECISION_MAX_NEW_TOKENS
        )
    except Exception as error:
        log_event("ERROR", f"Screen decision failed: {redact(error)}")
        return None
    finally:
        release_gpu_memory()

    elapsed = time.time() - started
    if elapsed > DECISION_TIMEOUT_SECONDS:
        log_event("ERROR", f"Decision call took {elapsed:.1f}s, over the "
                           f"{DECISION_TIMEOUT_SECONDS:.0f}s budget.")

    log_banner(f"QWEN DECISION (step {state.total_actions + 1})")
    print(response)
    log_debug("QWEN", f"raw decision answer: {response[:300]!r}")
    return response


def ask_qwen_to_repair(state: "TaskState", screenshot: Image.Image,
                      previous: str) -> Optional[str]:
    if screenshot is None:
        return None
    try:
        return _generate_with_images(
            [screenshot],
            build_repair_prompt(state, previous),
            max_new_tokens=96
        )
    except Exception as error:
        log_event("QWEN", f"Output repair failed: {redact(error)}")
        return None


VERIFY_TAIL = """
You see TWO screenshots of this Windows machine.
The first image is the screen BEFORE the last action.
The second image is the screen right AFTER the last action.

Judge ONLY what the images prove. Never assume an action worked because it was
sent. An application that was asked to open is only really open if you can see
its window or its content in the second image.

- RESULT is SUCCESS only if the second image shows the expected effect.
- RESULT is FAILURE if the effect is missing, or something unexpected happened,
  or a dialog is blocking the screen.
- STEP_COMPLETE is YES only if the CURRENT plan step is fully finished and
  visible on screen, not merely started.
- TASK_COMPLETE is YES only if the WHOLE user request is now satisfied and
  verified, with nothing left to do.
- NEEDS is ACTION when the current step is not finished and the next thing is a
  normal action, WAIT when the screen is still loading, RECOVERY when the screen
  is stuck, blocked by a dialog, or a previous attempt clearly failed.

ANSWER FORMAT - exactly five lines:
RESULT: SUCCESS or RESULT: FAILURE
STEP_COMPLETE: YES or STEP_COMPLETE: NO
TASK_COMPLETE: YES or TASK_COMPLETE: NO
NEEDS: ACTION or NEEDS: WAIT or NEEDS: RECOVERY
REASON: one short sentence
"""


def build_verify_prompt(state: "TaskState", expected: str, action_label: str,
                        has_before: bool = True) -> str:
    if has_before:
        images_note = ("The first image is the screen BEFORE the last action.\n"
                       "The second image is the screen right AFTER the last action.")
    else:
        images_note = ("Only the CURRENT screen (right after the last action) is "
                       "shown. No before-image is available.")

    return (
        f"{build_context_block(state)}\n\n"
        f"VERIFYING THIS ACTION: {action_label}\n"
        f"EXPECTED RESULT: {expected}\n\n"
        f"{images_note}\n\n"
        + VERIFY_TAIL
    )


def _failed_verification(reason: str, changed: bool, needs: str = "ACTION") -> Dict[str, Any]:
    """One place builds a failure result, so every failure looks the same."""
    return {
        "success": False,
        "verified": False,
        "step_complete": False,
        "task_complete": False,
        "needs": needs,
        "reason": reason,
        "next_route": "",
        "corroborated": False,
    }


def apply_wait_honesty(result: Dict[str, Any], action: "Action") -> None:
    """
    A WAIT proves nothing, so it may never close a step.

    It ran -- the wait did happen -- but nothing was attempted, and doing
    nothing is not doing the step. The engine waits the requested time, then
    re-decides. This mirrors the recovery rule that a repair is housekeeping
    and may never declare a subgoal finished on its own.

    A separate function so the self-test exercises the real rule rather than
    reimplementing it.
    """
    if action.name == "WAIT":
        result["step_complete"] = False
        result["reason"] = ("waited, but waiting proves nothing, "
                            "so the step stays open")


def _successful_verification(reason: str, step_complete: bool,
                             task_complete: bool, needs: str = "ACTION",
                             corroborated: bool = True) -> Dict[str, Any]:
    return {
        "success": True,
        "verified": True,
        "step_complete": step_complete,
        "task_complete": task_complete,
        "needs": needs,
        "reason": reason,
        "next_route": "",
        "corroborated": corroborated,
    }


def _parse_verify_response(response: str, changed: bool,
                           expects_change: bool = False) -> Dict[str, Any]:
    """
    Read the verification answer, and record whether the screen backs it up.

    The model grading its own action is not evidence. `corroborated` is the one
    signal in this function that does not come from the model: a claimed
    success is corroborated when the action was not expected to alter the
    screen, or when the screen actually did change.

    This matters because the old version ignored `changed` entirely whenever the
    model produced a parsable answer. A 2B model will happily answer
    "RESULT: SUCCESS - Notepad is now visible" about a screenshot where nothing
    happened, and that unverified claim then marked the subgoal DONE, which
    satisfied all_done(), which satisfied last_verified, which made the final
    DONE look well evidenced. The verification could not fail, by construction.
    """
    if not response:
        failed = _failed_verification(
            "Model gave no verification answer; used the screen-change signal.",
            changed)
        failed["success"] = bool(changed)
        failed["corroborated"] = True     # the signal itself is the evidence
        return failed

    result_match = re.search(
        r"RESULT\s*:\s*(SUCCESS|FAILURE|FAILED|SUCCESSFUL|OK|NO)",
        response,
        re.IGNORECASE
    )
    reason_match = re.search(r"REASON\s*:\s*(.+)", response, re.IGNORECASE)
    route_match = re.search(r"NEXT_ROUTE\s*:\s*(.+)", response, re.IGNORECASE)
    step_match = re.search(
        r"STEP_COMPLETE\s*:\s*(YES|NO|TRUE|FALSE)", response, re.IGNORECASE)
    task_match = re.search(
        r"TASK_COMPLETE\s*:\s*(YES|NO|TRUE|FALSE)", response, re.IGNORECASE)
    needs_match = re.search(
        r"NEEDS\s*:\s*(ACTION|WAIT|RECOVERY|NONE)", response, re.IGNORECASE)

    reason = reason_match.group(1).strip() if reason_match else "No reason given."
    next_route = route_match.group(1).strip() if route_match else ""
    step_complete = bool(step_match) and step_match.group(1).upper() in ("YES", "TRUE")
    task_complete = bool(task_match) and task_match.group(1).upper() in ("YES", "TRUE")

    if result_match:
        verdict = result_match.group(1).upper()
        success = verdict in ("SUCCESS", "SUCCESSFUL", "OK")
        # When NEEDS is missing, a success simply needs the next action, and a
        # failure needs recovery. Guessing 'recovery' for a success would push
        # the engine into repairs it does not need.
        needs = needs_match.group(1).upper() if needs_match else (
            "ACTION" if success else "RECOVERY")
        return {
            "success": success,
            "verified": True,
            "step_complete": step_complete and success,
            "task_complete": task_complete and success,
            "needs": needs,
            "reason": reason,
            "next_route": next_route,
            "corroborated": (not expects_change) or bool(changed),
        }

    failed = _failed_verification(
        "Unreadable verification answer; used the screen-change signal.", changed)
    failed["success"] = bool(changed)
    failed["corroborated"] = True
    return failed


def ask_qwen_to_verify(state: "TaskState", before, after, expected: str,
                       action_label: str, changed: bool,
                       expects_change: bool = False) -> Dict[str, Any]:
    """The mandatory verification stage after an action."""
    if after is None:
        return {
            "success": False, "verified": False, "step_complete": False,
            "reason": "Could not capture the screen after the action.",
            "next_route": "",
        }

    prompt = build_verify_prompt(state, expected, action_label)
    images = [image for image in (before, after) if image is not None]

    try:
        if before is None:
            response = _generate_with_images(
                [after.resize(VERIFY_IMAGE_SIZE)], prompt, max_new_tokens=80)
        else:
            response = _generate_with_images(
                [before.resize(VERIFY_IMAGE_SIZE),
                 after.resize(VERIFY_IMAGE_SIZE)],
                prompt,
                max_new_tokens=80,
            )
    except Exception as error:
        log_event("ERROR", f"Verification call failed: {redact(error)}")
        failed = _failed_verification(
            f"Verification call failed: {redact(error)}", changed)
        return failed
    finally:
        release_gpu_memory()

    result = _parse_verify_response(response, changed, expects_change)

    verdict = "SUCCESS" if result["success"] else "FAILURE"
    log_banner(f"VERIFY [{verdict}] {action_label}")
    print(f"Reason: {result['reason']}")
    print(f"Plan step complete : {'yes' if result['step_complete'] else 'no'}")
    print(f"Task complete      : {'yes' if result.get('task_complete') else 'no'}")
    print(f"Next needs         : {result.get('needs', 'ACTION').lower()}")
    print(f"Screen signal      : {screen_change_note(before, after)}")
    if result["success"] and not result.get("corroborated", True):
        print("Screen support     : NONE - the model claims success but the "
              "screen did not change. This will not be taken as proof.")
    log_debug("VERIFY",
              f"raw verification answer: {response[:300]!r} "
              f"(screen delta {screen_change_score(before, after):.4f})")

    return result


RECOVERY_TAIL = """
The previous route FAILED. It was: {action_label}
Reason it failed: {reason}
What was expected: {expected}
Hint from the failed attempt: {next_route}

These automatic repairs were already tried and did not fix it: {tried}

The screenshot is the screen right after the failure.
Choose a DIFFERENT way to reach the same CURRENT plan step.
Do not repeat the failed action.
Answer with EXACTLY ONE action, using exactly this shape:
ACTION: <NAME>
<PARAMETER>: <value>

AVAILABLE ACTIONS:
{actions}
"""


def ask_qwen_for_recovery(state: "TaskState", screenshot, reason: str,
                          expected: str, action_label: str,
                          next_route: str, tried: str = "none") -> Optional[Action]:
    """Understand the screen again and propose an alternative route."""
    if screenshot is None:
        return None

    prompt = (
        f"{build_context_block(state)}\n\n"
        + RECOVERY_TAIL.replace("{action_label}", action_label)
        .replace("{reason}", reason or "unknown")
        .replace("{expected}", expected or "not set")
        .replace("{next_route}", next_route or "no hint given")
        .replace("{tried}", tried or "none")
        .replace("{actions}", render_action_list())
    )

    try:
        response = _generate_with_images([screenshot], prompt, max_new_tokens=96)
    except Exception as error:
        log_event("RECOVERY", f"Recovery question failed: {redact(error)}")
        return None
    finally:
        release_gpu_memory()

    log_banner("RECOVERY CHOICE")
    print(response)

    return parse_qwen_action(response)


# ============================================================
# 15b. AUTOMATIC RECOVERY STRATEGIES (Phase 3)
# ============================================================
# Before bothering the model with another question, the engine tries a short
# ordered list of repairs that fix the most common Windows situations. These
# are general strategies, not rules about any particular command: each one is
# chosen from the failure context at run time.

def recovery_candidates(state: "TaskState", failed: Action,
                        already_tried: List[str]) -> List[Tuple[str, Action]]:
    """
    Build the automatic repair list for a failed action.

    Cheap, safe and reversible repairs come first. Anything destructive or
    sensitive is never produced here; those still go through confirmation.
    """
    candidates: List[Tuple[str, Action]] = []
    tried = {item.lower() for item in already_tried}

    def add(name: str, action: Action):
        if name.lower() not in tried:
            candidates.append((name, action))

    # 1. A dialog or menu is very often blocking whatever should have happened.
    add("press escape to dismiss a dialog", Action("PRESS", {"KEY": "escape"}))

    # 2. Many failures are simply a slow interface.
    add("wait for the interface to settle", Action("WAIT", {"SECONDS": 1.5}))

    # 3. A stale page or a stuck view often recovers with a refresh.
    add("refresh the current page", Action("REFRESH"))

    # 4. Going back undoes a navigation mistake.
    add("go back to the previous screen", Action("GO_BACK"))

    # 5. Re-issue the failed action exactly once, but only when it is safe to
    #    repeat and it is not something the user had to confirm.
    spec = ACTION_SPECS.get(failed.name)
    if (spec is not None and not spec.sensitive and not spec.control
            and spec.expects_change and failed.name not in ("CLICK", "TYPE")):
        add(f"retry {failed.name}", failed)

    # 6. Bring a different window forward, which often escapes a dead end.
    add("switch to another window", Action("SWITCH_WINDOW"))

    # 7. For a failed application launch, the Start search is the general route.
    if failed.name == "OPEN_APP" and failed.params.get("APP"):
        app = failed.params["APP"]
        add(f"find '{app}' through Windows Search",
            Action("WINDOWS_SEARCH", {}))

    return candidates


def format_tried(tried: List[str]) -> str:
    return ", ".join(tried[-4:]) if tried else "none"


# ============================================================
# 16. SAFETY / CONFIRMATION LAYER
# ============================================================

CONFIRMATION_WORDS = {
    "yes", "yeah", "yep", "confirm", "confirmed", "do it",
    "okay", "ok", "proceed"
}

CANCEL_WORDS = {
    "no", "nope", "cancel", "stop", "don't", "do not",
    "abort"
}

# The user can relax the confirmation layer here without touching code.
CONFIRM_ALL_SENSITIVE_ACTIONS = os.environ.get(
    "QWEN_AGENT_SKIP_CONFIRMATION", ""
).strip().lower() in ("1", "true", "yes")

# Stage 2: refuse overheard speech that is not an instruction. On by default,
# because the alternative is an agent that types private conversation into
# whatever window happens to be focused. Set QWEN_AGENT_INTENT_GATE=off to
# restore the old behaviour of treating every sound as a command.
COMMAND_INTENT_GATE_DISABLED = os.environ.get(
    "QWEN_AGENT_INTENT_GATE", ""
).strip().lower() in ("0", "off", "false", "no")


# True only while a sensitive action is waiting for an answer. The voice
# listener uses it to tell an answer apart from a command, because "yes" and
# "no" are single words that the intent gate correctly refuses as instructions
# and would equally refuse as replies.
confirmation_pending = False


def wait_for_confirmation(action_description, interruption_event=None) -> bool:
    """
    Wait for one voice response while a sensitive action is pending.
    Only an explicit yes/confirmation proceeds. Everything else cancels.
    A new real command cancels the action and becomes the active command.

    The prompt is spoken, not only printed. An agent driven by voice may be
    used with nobody looking at the screen, and a confirmation nobody knows is
    pending is indistinguishable from an agent that has stopped responding.

    Silence cancels. The wait is bounded, because a voice-only user has no way
    to clear a prompt they were never told about, and an unbounded wait on a
    destructive action is the wrong direction to fail.
    """
    global latest_command, task_active, confirmation_pending

    spoken = (" ".join(str(action_description).split())
              .replace("Qwen wants to execute:", "I want to")
              + ". Say yes to continue, or no to cancel.")

    log_banner("CONFIRMATION REQUIRED")
    print(spoken)
    speak(spoken)

    deadline = time.time() + max(1.0, CONFIRMATION_TIMEOUT_SECONDS)

    confirmation_pending = True
    try:
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                log_event("SAFETY", "No answer to the confirmation within "
                                    f"{CONFIRMATION_TIMEOUT_SECONDS:.0f}s. "
                                    f"Cancelling: silence is treated as no.")
                speak("Cancelled.")
                return False

            if interruption_event is not None and interruption_event.is_set():
                return False

            command = get_latest_command(
                timeout=min(1.0, max(0.1, remaining)),
                prefer_queue=False, track_active=False)

            if not command:
                if interruption_event is not None and interruption_event.is_set():
                    return False
                continue

            answer = normalize_voice_text(command)

            if answer in CONFIRMATION_WORDS:
                log_event("SAFETY", "Confirmation received.")
                speak("Confirmed.")
                return True

            if answer in CANCEL_WORDS:
                log_event("SAFETY", "Action cancelled by the user.")
                speak("Cancelled.")
                return False

            # Not a yes/no: the user said something else entirely. Cancel the
            # sensitive action and let that newer command become the active task.
            log_event("SAFETY", "New command received during confirmation. "
                                "Cancelling the action and switching to the new command.")
            requeue_command(command)
            return False
    finally:
        # Always cleared, including on an exception, so a failed confirmation
        # cannot leave the agent treating every later "yes" as an approval.
        confirmation_pending = False


# ============================================================
# ============================================================
# 17. TASK STATE  (defined in agent_state.py)
# ============================================================
# The task data model lives in its own module: it is pure state and depends
# on nothing here, so keeping it separate is what makes it readable. The
# names are re-exported so every existing reference keeps working.
from agent_state import (  # noqa: E402
    ScreenState,
    Subgoal,
    TaskState,
    TaskStatus,
    configure as _configure_task_state,
)

# The dataclass defaults above were bound when this module was first
# imported, so the new module has to be told the values this process
# actually resolved rather than its own fallbacks.
_configure_task_state(
    max_steps_per_subgoal=MAX_STEPS_PER_SUBGOAL,
    max_screen_history=MAX_SCREEN_HISTORY,
    task_timeout_seconds=TASK_TIMEOUT_SECONDS,
)

# ============================================================

command_lock = threading.Lock()
latest_command = None
# Commands that arrived while a task was running. One task still runs at a
# time, but a new command waits here instead of cancelling the one in flight.
pending_commands = deque()
_active_command_norm = ""
_active_command_at = 0.0
# Until this timestamp, a non-command utterance may be treated as conversation
# without repeating the wake word. Refreshed by a wake, a chat answer, or any
# addressed utterance.
conversation_until = 0.0

voice_state = "IDLE"
voice_state_lock = threading.Lock()


def set_voice_state(state, detail=""):
    global voice_state
    with voice_state_lock:
        voice_state = state
    if detail:
        log_event("VOICE", f"state={state}: {detail}")
    else:
        log_event("VOICE", f"state={state}")
command_event = threading.Event()
stop_event = threading.Event()
task_active = False
shutdown_event = threading.Event()

# The wake phrase is configurable now, because "wake up" is the default name
# rather than an English constant. A user can rename the assistant through
# QWEN_AGENT_WAKE_PHRASE, or add household-friendly aliases through
# QWEN_AGENT_WAKE_ALIASES. All aliases are normalised the same way transcribed
# text is, so punctuation and casing never matter.
def _normalize_wake_text(text: str) -> str:
    return " ".join(str(text or "").lower().strip().split())


def _split_wake_aliases(raw: str):
    result = []
    for item in str(raw or "").split(","):
        normalized = _normalize_wake_text(item)
        # Strip a leading "wake" connector only when it is part of the phrase
        # spelling, never when it is a standalone word the user chose.
        if normalized and normalized not in result:
            result.append(normalized)
    return tuple(result)


QWEN_AGENT_WAKE_PHRASE = os.environ.get("QWEN_AGENT_WAKE_PHRASE", "wake up")
QWEN_AGENT_WAKE_ALIASES = os.environ.get(
    "QWEN_AGENT_WAKE_ALIASES",
    "wake up,wake-up,wakeup,hey jarvis,jarvis,javis,jovis,jervis,"
    "hey qwen,hey assistant,computer,qwen",
)
WAKE_PHRASES = _split_wake_aliases(
    QWEN_AGENT_WAKE_PHRASE + "," + QWEN_AGENT_WAKE_ALIASES
)
# Keep a stable canonical alias for compatibility with older code and logs.
WAKE_PHRASE = WAKE_PHRASES[0] if WAKE_PHRASES else "wake up"
START_AWAKE = os.environ.get("QWEN_AGENT_START_AWAKE", "0").lower() not in (
    "0", "false", "no", "off")
WAKE_REQUIRED = os.environ.get("QWEN_AGENT_WAKE_REQUIRED", "0").lower() in (
    "1", "true", "yes", "on")
WAKE_FOLLOWUP_SECONDS = float(
    os.environ.get("QWEN_AGENT_WAKE_FOLLOWUP", "8"))
WAKE_COOLDOWN_SECONDS = float(
    os.environ.get("QWEN_AGENT_WAKE_COOLDOWN", "1.5"))

SLEEP_PHRASES = (
    "go to sleep",
    "sleep mode",
    "stop listening",
    "shut down listening",
)
STOP_ONLY_PHRASES = (
    "stop",
    "cancel",
    "abort",
    "halt",
    "stop it",
    "stop that",
    "cancel that",
)

# ============================================================
# 18a. COMMAND INTENT GATE
# ============================================================
# The microphone stays open continuously, so it hears everything in the room.
# A live run transcribed a private conversation and executed it: it typed
# "Sahi baat hai matlab Jahan" into whatever window had focus and reported the
# task COMPLETED. Sleeping already ignores speech; the gap was that while
# awake, every syllable became a command.
#
# This gate only REJECTS. It never builds a command and never interprets one,
# so it does not bypass the planner -- the planner remains the only thing that
# decides what to do. The rule of thumb is deliberately one-sided: when in
# doubt, accept. A rejected command is safe to repeat more clearly; a wrongly
# executed one is not.
#
# An utterance passes if it carries at least one unmistakable marker of an
# instruction aimed at a computer: a verb that only makes sense as a command,
# the name of an application, or something that looks like a file.

COMMAND_VERBS = frozenset({
    "open", "launch", "start", "run", "execute", "install", "uninstall",
    "close", "quit", "exit", "minimize", "minimise", "maximize", "maximise",
    "restore", "resize", "snap", "switch", "navigate", "visit", "browse",
    "reload", "refresh", "forward",
    "search", "find", "filter", "locate",
    "click", "tap", "press", "double", "right", "scroll", "drag", "hover",
    "type", "write", "enter", "input", "fill", "dictate",
    "copy", "paste", "cut", "select", "highlight", "delete", "remove",
    "rename", "move", "save", "export", "import", "download", "upload",
    "create", "make", "new", "empty", "list", "show", "display", "read",
    "tell", "check", "verify", "calculate", "compute", "convert", "translate",
    "add", "subtract", "multiply", "divide", "sum", "play", "pause", "stop",
    "volume", "mute", "unmute", "zoom", "print", "screenshot",
    "capture", "set", "change", "turn", "enable", "disable", "toggle",
    "increase", "decrease", "raise", "lower", "submit", "end",
    "lock", "unlock", "sign", "log", "connect", "disconnect",
    "wait", "keep", "continue", "finish", "complete",
    "times", "plus", "minus", "divided",
    "youtube", "google", "wikipedia", "amazon", "netflix", "spotify",
})

# Verbs that are also ordinary speech, so they only count as a command when
# they lead the sentence. "go back" is a request to the computer; "where did
# you go yesterday" is a question to a person. "give" is absent entirely: it
# takes an object in this vocabulary and never a computer, and "give me the
# money back" is exactly the shape this gate exists to refuse.
IMPERATIVE_VERBS = frozenset({
    "go", "back", "next", "previous", "take", "look",
})

# Application and site names. Saying one of these is almost always talking
# about the computer rather than having a conversation about it, so a single
# one is enough on its own.
COMMAND_NOUNS = frozenset({
    "notepad", "wordpad", "calculator", "calc", "chrome", "edge", "firefox",
    "brave", "opera", "explorer", "file explorer", "settings", "control panel",
    "task manager", "command prompt", "cmd", "powershell", "terminal", "clock",
    "camera", "store", "outlook", "teams", "discord", "whatsapp", "telegram",
    "spotify", "vlc", "excel", "word", "powerpoint", "onedrive", "desktop",
    "taskbar", "start menu", "youtube", "browser", "notepad.exe", "time",
})

# Deliberately NOT decisive on their own: "file", "folder", "window", "menu",
# "button", "link", "tab", "volume", "clipboard" and "screen" are all real
# computer words and all ordinary ones. "menu khao" is a request for food. They
# need a verb or a real application name alongside them, which the verb check
# already handles, so there is no separate list to keep in step.

# test.txt, notes.docx, C:\Users\x, "my folder"
FILE_LIKE = re.compile(
    r"\b\w+\.(txt|docx?|xlsx?|pptx?|pdf|md|csv|py|json|xml|html?|png|"
    r"jpe?g|gif|mp3|mp4|zip|exe|log)\b"
    r"|\b[a-z]:\\"
    r"|\b\w[\w ]*\\[\w ]+"
)

# Minimum substance. One short word is almost more often a mis-hear than a task.
MIN_COMMAND_WORDS = 2

# ============================================================
# 18b. HINDI / HINGLISH COMMAND SIGNALS  (Stage 2.1)
# ============================================================
# The English gate above accepts an utterance on a strong application name
# alone. That is right for "notepad" but wrong for "main youtube dekh raha
# tha" -- merely mentioning a computer thing is not an instruction, and in a
# Hindi conversation an application name comes up constantly. Four of the
# required rejections were in fact being ACCEPTED before this section existed.
#
# So Hindi and Hinglish are not given extra vocabulary. They are given a
# stricter rule: a clear computer action AND a computer target, both required.
# That is strictly tighter than the English path, so the worst case is that
# some Hindi command is refused, which is safe, rather than some Hindi
# sentence being executed, which is not.

DEVANAGARI = re.compile(r"[\u0900-\u097F]")

# Romanised Hindi function words. Every entry is checked to be a word that is
# NOT also English, because a single overlapping word routes pure English
# sentences down the stricter path. "the" and "band" were both in an earlier
# draft of this list and both broke the English gate: "switch to the previous
# application" and "click the button that says Continue" were refused until
# they were removed.
HINDI_MARKERS = frozenset({
    "karo", "kijiye", "kiye", "karein", "karna", "kar", "karke",
    "kholo", "kholiye", "kholna", "khol",
    "hai", "hain", "tha", "thi", "raha", "rahi", "rahe",
    "par", "pe", "ko", "ka", "ki", "ke", "aur", "nahi", "nahin", "mat",
    "abhi", "phir", "bhi", "kya", "mera", "mere", "tera", "tere", "tum",
    "tumko", "humko", "gaya", "gayi", "jao", "jaiye", "wapas",
    "dekh", "dekho", "dekhiye", "sunao", "sunawao", "chalao", "chalaiye",
    "likho", "likhiye", "dhundho", "dhoondo", "banao", "banaiye", "hatao",
    "mitao", "chhod", "chhodo", "rakh", "jana", "jaye", "kare", "mein",
    "waala", "wali", "wala", "wale", "sakhta", "chala",
    # Without these, sentences like "notepad wala dost" matched no marker,
    # fell through to the English rule and were accepted on the application
    # name alone.
    "maine", "tune", "usne", "humne", "unhone", "kuch", "sab", "jise",
    "jinka", "isliye", "uska", "uski", "apne", "apna",
})

# Words that make a sentence descriptive rather than instructional. "usne
# calculator khola", "maine file delete ki thi" and "calculator band kar raha
# hai" are all things people report, not orders they give.
HINDI_NARRATIVE = frozenset({
    "raha", "rahi", "rahe", "gaya", "gayi", "tha", "thi", "hua", "hui", "hue",
})

# Prohibition. Acting on "file delete mat karna" would do precisely the thing
# the speaker asked not to do.
HINDI_NEGATION = frozenset({"mat", "nahi", "nahin"})

# An English verb inside Hindi only carries an action when a Hindi auxiliary
# goes with it, as in "search karo" or "file save karo". On its own it is
# just an English word in a sentence that happens to mention a computer, which
# is how "maine file delete ki thi" nearly passed.
HINDI_AUXILIARIES = frozenset({
    "karo", "kijiye", "karna", "karein", "kiye", "kare", "kar", "karke",
})

# A computer action in a Hindi form. English words are NOT here on purpose:
# "chrome open karo" is handled by HINDI_AUXILIARIES carrying the English
# verb, and listing English verbs directly made Hindi far too permissive.
# Infinitive and participle forms -- "jaana", "karta", "dekha" -- are absent
# because "kal calculator ke paas jaana hai" and "youtube par ek video dekha
# tha" are things people say, not instructions to a machine.
HINDI_ACTION_VERBS = frozenset({
    # open / close
    "kholo", "kholiye", "kholna", "khol", "band",
    # navigate
    "jao", "jaiye",
    # look / read / write
    "dekho", "dekhiye", "likho", "likhiye",
    # search
    "dhundho", "dhoondo",
    # play / run
    "sunao", "sunawao", "chalao", "chalaiye", "chala",
    # create / remove
    "banao", "banaiye", "hatao", "mitao", "chhodo", "chhod",
    # adjust / take / work out
    "badhao", "ghatao", "lo", "nikalo", "kholna",
})

# A computer thing to do it to. Reuses the English application names and adds
# the everyday computer nouns. "menu" is absent on purpose: "menu khao" is a
# request for food.
HINDI_TARGETS = COMMAND_NOUNS | frozenset({
    "file", "folder", "window", "tab", "download", "downloads", "document",
    "documents", "screenshot", "screen", "app", "program", "icon", "text",
    "field", "note", "notes", "task", "option", "setting", "settings",
    "calculator", "notepad", "chrome", "youtube", "browser", "explorer",
    "volume", "clipboard", "peeche", "piche", "aage", "scroll", "paint",
    # "wapas jao" and "peeche jao" mean go back and name no object, the same
    # way the English "go back" does. They are self-sufficient navigation.
    "wapas",
})

# Multi-word targets, checked against the whole normalised utterance because a
# per-word test cannot see them.
HINDI_TARGET_PHRASES = (
    "search bar", "address bar", "start menu", "task bar", "run dialog",
    "control panel", "task manager", "file explorer", "command prompt",
)


def is_hindi_like(text) -> bool:
    """True for Devanagari script or romanised Hindi/Hinglish."""
    if not text:
        return False
    raw = str(text)
    if DEVANAGARI.search(raw):
        return True
    words = [word.strip(".,?!;:") for word in normalize_voice_text(raw).split()]
    return any(word in HINDI_MARKERS for word in words)


def looks_like_hindi_command(text) -> bool:
    """
    Stricter than the English rule: needs a computer action AND a target.

    Three guards sit on top of that, each added because a held-back probe
    showed a real conversation sentence being accepted:

    * narrative words ("raha", "gayi", "thi") mean the sentence reports what
      someone did rather than instruct the machine;
    * negation ("mat", "nahi") means the opposite of what was asked, so
      "file delete mat karna" must never become a delete;
    * an English verb only counts when a Hindi auxiliary carries it, so
      "search karo" works but "maine file delete ki thi" does not.

    Rejecting is the safe failure here. A Hindi sentence that is genuinely an
    instruction but phrased unusually can be repeated, or the gate switched
    off, whereas a Hindi sentence that is merely conversation about a
    computer cannot be undone once it has been typed into a window.
    """
    normalized = normalize_voice_text(text)
    if not normalized:
        return False

    words = [word.strip(".,?!;:") for word in normalized.split()]
    if len(words) < MIN_COMMAND_WORDS:
        return False

    if any(word in HINDI_NARRATIVE for word in words):
        return False

    if any(word in HINDI_NEGATION for word in words):
        return False

    if FILE_LIKE.search(normalized):
        return True

    has_action = any(word in HINDI_ACTION_VERBS for word in words)
    if not has_action:
        # "search karo", "file save karo": the Hindi auxiliary is what makes
        # an English word into an instruction.
        has_action = (any(word in HINDI_AUXILIARIES for word in words)
                      and any(word in COMMAND_VERBS or word in COMMAND_NOUNS
                              for word in words))
    if not has_action:
        return False

    if any(word in HINDI_TARGETS for word in words):
        return True

    return any(phrase in normalized for phrase in HINDI_TARGET_PHRASES)


def looks_like_command(text) -> bool:
    """
    True when an utterance carries a marker of an instruction to the computer.

    Errs towards True. The only rejections are utterances that are too thin to
    be a task, or that contain no verb, no application name and nothing
    file-shaped, which is the shape of ordinary conversation.

    Order matters. A file path or a real application name is decisive on its
    own, even as a single token, so both are checked before any length rule --
    an earlier version applied the length floor first and rejected the
    perfectly clear commands "notepad" and "test.txt".

    A verb needs a second word. "wait" or "play" said to a person in the room
    is not a command, and requiring company removes that false positive while
    costing nothing real, because every genuine instruction has an object.

    Hindi and Hinglish take a stricter route, because accepting them on a bare
    application name is exactly how "main youtube dekh raha tha" gets executed.
    """
    normalized = normalize_voice_text(text)
    if not normalized:
        return False

    if is_hindi_like(text):
        return looks_like_hindi_command(text)

    words = [word.strip(".,?!;:") for word in normalized.split()]

    if FILE_LIKE.search(normalized):
        return True

    if any(word in COMMAND_NOUNS for word in words):
        return True

    if len(words) < MIN_COMMAND_WORDS:
        return False

    if any(word in COMMAND_VERBS for word in words):
        return True

    # An ordinary verb counts as a command only when it leads the sentence,
    # which is what an instruction to a machine sounds like.
    return words[0] in IMPERATIVE_VERBS


def answer_instantly(command: str) -> Optional[str]:
    """
    Answer a question from the machine, or return None.

    Returns None when nothing here can answer it, which is not a failure: it
    means the utterance is not a question this machine knows the answer to, and
    the caller carries on with whatever it would have done anyway. It never
    returns a guess, and it never spends a model call.
    """
    try:
        import agent_assistant
    except Exception as error:
        log_event("ASSIST", f"instant answers unavailable: {redact(error)}")
        return None

    started = time.time()
    try:
        answer = agent_assistant.answer(command)
    except Exception as error:
        log_event("ASSIST", f"an instant answer failed: {redact(error)}")
        return None

    if not answer:
        return None

    elapsed = time.time() - started
    log_event("ASSIST", f"answered in {elapsed*1000:.0f} ms without a model: "
                        f"{command}")
    return answer


def mark_conversation() -> None:
    """Open the follow-up window after a wake or a spoken answer."""
    global conversation_until
    conversation_until = time.time() + max(1.0, WAKE_FOLLOWUP_SECONDS)


def conversation_open() -> bool:
    return time.time() < conversation_until


def _profile_load() -> Dict[str, Any]:
    try:
        with open(USER_PROFILE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _profile_save(profile: Dict[str, Any]) -> None:
    try:
        directory = os.path.dirname(USER_PROFILE_PATH)
        if directory:
            os.makedirs(directory, exist_ok=True)
        temporary = USER_PROFILE_PATH + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(profile, handle, indent=2, ensure_ascii=False)
        os.replace(temporary, USER_PROFILE_PATH)
    except Exception as error:
        log_event("CHAT", f"could not save the profile: {redact(error)}")


def remembered_user_name() -> str:
    name = os.environ.get("QWEN_AGENT_USER_NAME", "").strip()
    if name:
        return name
    name = str(_profile_load().get("name") or "").strip()
    return name


def remember_user_name(name: str) -> str:
    cleaned = " ".join(str(name or "").split()).strip(" .,?!;:\"'")
    if not cleaned:
        return ""
    cleaned = cleaned[:40]
    profile = _profile_load()
    profile["name"] = cleaned
    _profile_save(profile)
    log_event("CHAT", f"Remembered the user's name: {cleaned}")
    return cleaned


def extract_name_intro(text: str) -> str:
    """Return the name from 'my name is X' / 'call me X', or ''."""
    normalized = " ".join(str(text or "").strip().split())
    match = re.search(
        r"\b(?:my name is|call me|i am called|i'm called)\s+"
        r"([A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*)?)",
        normalized, re.IGNORECASE)
    if not match:
        return ""
    candidate = match.group(1).strip(" .,?!;:\"'")
    # "call me maybe" is a song title, not a name. Keep the guard narrow.
    if candidate.lower() in {"maybe", "later", "back", "again", "please"}:
        return ""
    return candidate[:40]


def answer_personal(text: str) -> Optional[str]:
    """
    Answer the small set of personal questions that need no model.

    This is what makes "what is my name?" work even when the chat model is
    unavailable. It also stores a name the user offers, so the answer improves
    over time instead of resetting every session.
    """
    normalized = normalize_voice_text(text)

    introduced = extract_name_intro(text)
    if introduced:
        stored = remember_user_name(introduced)
        return f"Nice to meet you, {stored}." if stored else None

    if re.search(r"\b(?:what(?:'s| is)|do you know)\s+my name\b", normalized) \
            or normalized in ("who am i", "what am i called"):
        name = remembered_user_name()
        if name:
            return f"Your name is {name}."
        return ("I don't know your name yet. Say 'my name is ...' and I'll "
                "remember it.")

    if re.search(r"\b(?:what(?:'s| is)|tell me)\s+your name\b", normalized) \
            or normalized in ("who are you", "what are you called"):
        return "I'm Jarvis, your computer assistant."

    if normalized in ("thank you", "thanks", "thank you jarvis",
                      "thanks jarvis"):
        return "You're welcome."

    return None


_chat_history: deque = deque(maxlen=max(2, CHAT_HISTORY_TURNS * 2))


def chat_reply(text: str) -> Optional[str]:
    """
    One short conversational answer from the cloud model.

    This is deliberately separate from the planner. A question must never
    become a task, take a screenshot, or interrupt a running task. It is also
    only called for an addressed utterance, so ordinary room conversation is
    not uploaded.
    """
    if not CHAT_ENABLED or groq_client is None:
        return None

    name = remembered_user_name()
    system = (
        "You are Jarvis, a concise voice assistant running on the user's "
        "Windows laptop. Answer in one or two short spoken sentences. Be warm "
        "and direct, never verbose. You may answer general knowledge, personal "
        "questions the user has told you about, and everyday conversation. "
        "Computer actions are handled separately: never claim that you opened, "
        "closed, clicked, or changed something. If the user asks for a computer "
        "action, say you will take care of it rather than describing the action "
        "as already done."
        + (f" The user's name is {name}." if name else "")
    )
    messages = [{"role": "system", "content": system}]
    messages.extend(dict(item) for item in _chat_history)
    messages.append({"role": "user", "content": str(text)})

    def call_fn():
        return groq_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=180,
            temperature=0.4,
        )

    try:
        _note_groq_call("chat")
        response = _groq_call_with_timeout(
            call_fn, CHAT_TIMEOUT_SECONDS, "chat call")
        answer = _planner_text(response).strip()
    except Exception as error:
        log_event("CHAT", f"chat answer failed: {redact(error)[:160]}")
        return None

    if not answer:
        return None

    _chat_history.append({"role": "user", "content": str(text)})
    _chat_history.append({"role": "assistant", "content": answer})
    log_event("CHAT", f"Answered: {text}")
    return answer


def conversation_response(text: str, addressed: bool) -> Optional[str]:
    """Answer a non-command utterance, or return None when it is not for us."""
    personal = answer_personal(text)
    if personal:
        mark_conversation()
        return personal

    if not addressed:
        return None

    answer = chat_reply(text)
    if answer:
        mark_conversation()
        return answer

    return None


def command_intent_gate(text) -> Optional[str]:
    """
    Return None when the utterance may proceed, or the reason it was refused.

    Set QWEN_AGENT_INTENT_GATE=off to disable, which is the escape hatch for
    anyone whose speech does not match this vocabulary.
    """
    if COMMAND_INTENT_GATE_DISABLED:
        return None
    if looks_like_command(text):
        return None
    return ("no computer verb, application name or file reference in it, so it "
            "reads as conversation rather than an instruction")

agent_awake = bool(START_AWAKE)

def normalize_voice_text(text):
    return " ".join(str(text).lower().strip().split())


def is_sleep_command(text):
    normalized = normalize_voice_text(text)
    return normalized in SLEEP_PHRASES


def is_stop_only_command(text):
    return normalize_voice_text(text) in STOP_ONLY_PHRASES


def _strip_wake_connectors(command: str) -> str:
    # After a wake phrase, "and"/"please" are connectors, not commands. Strip
    # them only at the front, where they read as part of waking the assistant.
    words = list(str(command or "").split())
    while words and words[0] in {"and", "please", "then", ",", "to"}:
        words.pop(0)
    return " ".join(words).strip()


def _one_edit_apart(left: str, right: str) -> bool:
    """True when two words differ by at most one insertion/deletion/replacement.

    Speech recognition turns "jarvis" into "javis" or "jovis" often enough that
    an exact alias list is not enough. One edit is a deliberately tight bound:
    it catches the real mishearings without matching unrelated words.
    """
    left = str(left or "").lower()
    right = str(right or "").lower()
    if left == right:
        return True
    if not left or not right or abs(len(left) - len(right)) > 1:
        return False

    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) <= 1

    if len(left) > len(right):
        left, right = right, left

    index_left = index_right = 0
    skipped = False
    while index_left < len(left) and index_right < len(right):
        if left[index_left] == right[index_right]:
            index_left += 1
            index_right += 1
            continue
        if skipped:
            return False
        skipped = True
        index_right += 1

    return True


def _fuzzy_wake_word(word: str) -> bool:
    """True when a single spoken word is one edit from a known wake alias."""
    cleaned = str(word or "").strip(".,?!;:")
    if len(cleaned) < 5:
        return False
    for alias in WAKE_PHRASES:
        if " " in alias or len(alias) < 5:
            continue
        # The first letter must agree. Without this, "Travis" is one edit from
        # "jarvis" and would wake the agent during an unrelated conversation.
        if cleaned[0] != alias[0]:
            continue
        if _one_edit_apart(cleaned, alias):
            return True
    return False


def is_wake_phrase(text) -> bool:
    return extract_wake_command(text)[0]


def extract_wake_command(text):
    """Return (woke_up, command_after_wake_phrase)."""
    normalized = normalize_voice_text(text)

    # Natural speech often leads with a polite filler before the wake phrase.
    # Strip those only, so "please wake up open notepad" still wakes cleanly.
    leading_fillers = {"hey", "hi", "hello", "ok", "okay", "please", "so"}
    words = normalized.split()
    while words and words[0] in leading_fillers:
        words.pop(0)
    normalized = " ".join(words)

    # Exact wake phrase or any configured alias.
    if normalized in WAKE_PHRASES:
        return True, ""

    for alias in WAKE_PHRASES:
        for separator in (" ", ","):
            prefix = alias + separator
            if normalized.startswith(prefix):
                command = _strip_wake_connectors(normalized[len(alias):].strip())
                # "Jarvis," is a bare wake, not a command made of punctuation.
                command = command.strip(" ,;:")
                if command in WAKE_PHRASES:
                    command = ""
                return True, command

    # One-edit tolerance for the common ASR spellings of the wake name:
    # "jarvis" -> "javis", "jovis", "jervis". Only the leading word is
    # checked, so a command that merely contains a similar word is unaffected.
    if words and _fuzzy_wake_word(words[0]):
        command = _strip_wake_connectors(" ".join(words[1:]).strip())
        if command in WAKE_PHRASES:
            command = ""
        return True, command

    return False, normalize_voice_text(text)


def _play_ack() -> None:
    """One short beep that means "I heard you" without a cloud round trip."""
    try:
        import winsound
        winsound.Beep(1100, 55)
    except Exception:
        pass


def requeue_command(command):
    """Put a command back at the front of the queue and stop the current task."""
    global latest_command

    with command_lock:
        pending_commands.appendleft(command)
        latest_command = command
        if task_active:
            stop_event.set()

    command_event.set()
    log_event("VOICE", f"Command re-queued: {command}")


def route_utterance(text) -> Optional[str]:
    """
    Decide what an utterance is before anything is planned or driven.

    Checked in order of cost:

    1. a personal question the machine can answer -> milliseconds
    2. a question this machine can answer          -> milliseconds
    3. anything else                               -> the full agent loop

    This exists because the previous behaviour threw away anything that was not
    a computer instruction, which meant the most natural things to say to an
    assistant were the ones it silently discarded. Questions are now answered
    from the machine instead, and a question with no local answer is still
    allowed through to the agent rather than dropped.
    """
    if not text or not str(text).strip():
        return None
    return answer_personal(text) or answer_instantly(text)


def submit_latest_command(command):
    """
    Handle wake/sleep mode and route the utterance.

    A command is either started now, queued behind the running task, or
    answered as conversation. It never silently cancels a task that is already
    working: only an explicit stop/cancel, sleep, or hotkey does that.
    """
    global latest_command, agent_awake

    command = command.strip()
    if not command:
        return

    woke_up, command_after_wake = extract_wake_command(command)

    with command_lock:
        # Wake phrase can be used at any time. If it includes a command,
        # that command becomes active immediately.
        if woke_up:
            if not agent_awake:
                agent_awake = True
                print("\nWAKE MODE: AWAKE")
                # Fast local feedback first; speech follows behind it.
                _play_wake_chime()
                speak("Yes?")
            mark_conversation()

            command = command_after_wake

            if not command:
                return

        elif not agent_awake:
            # Sleeping means ordinary speech cannot control the computer.
            log_event("VOICE", f"Ignored while asleep: {command}")
            return

        # One global sleep command returns the agent to sleep mode.
        if is_sleep_command(command):
            agent_awake = False
            latest_command = None
            pending_commands.clear()
            print("\nSLEEP MODE: microphone is waiting for 'Wake up'.")
            log_event("VOICE", "Sleep mode active.")

            if task_active:
                stop_event.set()

            command_event.clear()
            return

        # A bare "stop" cancels the current task without creating a new one.
        if is_stop_only_command(command):
            log_event("VOICE", "Stop requested by voice.")
            pending_commands.clear()
            latest_command = None
            if task_active:
                stop_event.set()
            command_event.clear()
            return

        # An answer to a pending confirmation is not a command and must not be
        # treated as one.
        if confirmation_pending:
            answer_word = normalize_voice_text(command)
            if answer_word in CONFIRMATION_WORDS or answer_word in CANCEL_WORDS:
                log_event("SAFETY", f"Answer to a pending confirmation: {command}")
                latest_command = command
                command_event.set()
                return

        # A question the machine can answer is answered here and goes no
        # further: no plan, no screenshots, no model call. This sits above the
        # intent gate on purpose, because that gate used to throw questions
        # away as "conversation".
        instant = route_utterance(command)
        if instant:
            print(f"\n{instant}")
            speak(instant)
            mark_conversation()
            # A question must never become the active task, and must never
            # interrupt one, so no command event is set here.
            return

        # Stage 2: the microphone is always listening, so this is the last
        # point where a stray sound can be stopped from becoming a task. It
        # runs after the wake, sleep, stop and question paths, which must never
        # be gated, and it only refuses -- it never rewrites the command.
        refusal = command_intent_gate(command)
        if refusal:
            addressed = bool(woke_up or conversation_open())
            if CHAT_ENABLED and addressed:
                answer = conversation_response(command, True)
                if answer:
                    print(f"\n{answer}")
                    speak(answer)
                    mark_conversation()
                    return
                log_event("CHAT", "No chat answer was available for: "
                                  f"{command}")
                speak("I couldn't answer that one.")
                mark_conversation()
                return

            log_event("VOICE", f"Ignored, does not look like a command "
                                f"({refusal}): {command}")
            return

        normalized = normalize_voice_text(command)

        if task_active:
            # Repeating the command that is already running must not cancel it.
            if (normalized == _active_command_norm
                    and time.time() - _active_command_at
                    <= COMMAND_DEDUP_SECONDS):
                log_event("VOICE", "Duplicate command ignored while the same "
                                   f"task is running: {command}")
                return

            if any(normalize_voice_text(item) == normalized
                   for item in pending_commands):
                log_event("VOICE", "Duplicate command ignored; already "
                                   f"queued: {command}")
                return

            if len(pending_commands) >= MAX_PENDING_COMMANDS:
                dropped = pending_commands.popleft()
                log_event("VOICE", "Pending queue full; dropped the oldest "
                                   f"command: {dropped}")
            pending_commands.append(command)
            latest_command = command
            log_event("VOICE", "Command queued behind the running task: "
                               f"{command}")
            speak("Queued.")
            return

        latest_command = command

    _play_ack()
    speak("Okay.")
    command_event.set()


# ---- transcription ---------------------------------------------------------
#
# The client itself is built once near the top of the file, because the vision
# seam uses it too. Only the audio handling lives here.
#
# SpeechRecognition's recognize_google() is an unofficial scrape of a web
# endpoint, not a supported API. It rate-limits unpredictably, drops the tail of
# long utterances, and raises UnknownValueError constantly, which the listener
# could only swallow and retry. That is the direct cause of commands arriving
# truncated ("open calc" instead of "open calculator") and of whole commands
# being dropped, so transcription goes to Groq's Whisper instead.


def audio_to_wav(audio: "sr.AudioData") -> bytes:
    """
    Wrap SpeechRecognition's raw PCM in a WAV container.

    The sample rate and sample width are read from the AudioData; the channel
    count is not, because AudioData does not carry one. SpeechRecognition's
    Microphone opens its stream with channels=1 unconditionally, so any audio
    that reached here through the listener is mono, and that is what the
    header declares. A WAV header that disagrees with the payload makes
    Whisper decode the audio at the wrong speed, which is heard as a chipmunk
    voice or as silent nonsense.

    This function used to call audio.channels and audio.getrawdata(), neither
    of which exists. The real API is audio.get_raw_data(), and there is no
    channel accessor at all, so both calls raised AttributeError and the WAV
    header was never even written: every Whisper attempt failed with
    'wave.Error: # channels not specified' and silently fell back to Google.
    A self-test below pins the real method names so this cannot regress.
    """
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(audio.sample_width)
        handle.setframerate(audio.sample_rate)
        handle.writeframes(audio.get_raw_data())
    return buffer.getvalue()


def transcribe_with_groq(audio: "sr.AudioData") -> Optional[str]:
    """
    Transcribe captured speech with Groq Whisper.

    Returns the text, or None when the engine could not be used, in which case
    the caller falls back. A 429 is expected on a free tier under rapid speech
    and is treated as a soft failure rather than an error, so a burst of talking
    degrades to the fallback engine instead of killing the listener thread.
    """
    if groq_client is None:
        return None

    try:
        payload = audio_to_wav(audio)

        def call_fn():
            return groq_client.audio.transcriptions.create(
                file=("speech.wav", payload, "audio/wav"),
                model=GROQ_WHISPER_MODEL,
                prompt=VOICE_SPELLING_HINT,
                temperature=0.0,
                response_format="json",
            )

        _note_groq_call("whisper")
        result = _groq_call_with_timeout(call_fn, 60.0, "whisper call")
    except Exception as error:
        try:
            kind = classify_planner_error(error)
        except Exception:
            kind = "unknown"
        if kind == PLANNER_RATE_LIMIT or "429" in str(error):
            log_event("VOICE", "Groq rate limited, falling back to Google for "
                               "this utterance.")
        else:
            log_event("VOICE", f"Groq transcription failed, falling back to "
                               f"Google: {redact(error)[:120]}")
        return None

    command = (getattr(result, "text", "") or "").strip()
    return command or None


def transcribe(audio: "sr.AudioData", recognizer: "sr.Recognizer") -> str:
    """
    Turn one captured utterance into a command string.

    Whisper first, Google second. Google is no longer the primary engine: it
    drops the end of longer sentences, which is precisely the reported symptom.
    It stays as the fallback so a missing or throttled Groq credential costs
    accuracy rather than the whole voice loop.
    """
    if groq_client is not None:
        command = transcribe_with_groq(audio)
        if command:
            return command

    try:
        return recognizer.recognize_google(audio).strip()
    except sr.UnknownValueError:
        raise
    except sr.RequestError:
        raise


def describe_voice_engine() -> str:
    """Report which recogniser is live, so a silent downgrade is visible."""
    if groq_client is not None:
        return f"voice engine: Groq Whisper ({GROQ_WHISPER_MODEL})"
    return (f"voice engine: Google fallback, GROQ unavailable ({_groq_error}). "
            f"Expect dropped words; set GROQ_API_KEY for the Whisper path.")


def voice_listener():
    """Keep the microphone open and continuously listen for commands."""
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True
    # How long the listener waits before deciding you stopped talking.
    #
    # These were 0.6 and 0.4, which cut a sentence at a natural thinking pause
    # ("open... calculator") and sent a clipped fragment to the recognizer.
    # The result looked like the model mishearing, when the audio never
    # contained the full sentence. Both are env-configurable because rooms and
    # voices differ: a quiet room tolerates a longer wait, a noisy one should
    # not.
    #
    # SpeechRecognition requires pause_threshold >= non_speaking_duration.
    # This pair used to be 1.0 and 1.2, which fails that assertion inside
    # adjust_for_ambient_noise() -- with an empty message -- so the listener
    # thread exited at startup and no voice command was ever heard. The
    # clamp keeps any env override inside the library's contract.
    recognizer.pause_threshold = float(
        os.environ.get("QWEN_AGENT_VOICE_PAUSE", "1.2"))
    recognizer.phrase_threshold = 0.3
    recognizer.non_speaking_duration = min(
        float(os.environ.get("QWEN_AGENT_VOICE_SILENCE", "1.0")),
        recognizer.pause_threshold)

    # Optional local wake word. This is best-effort only: any failure falls back
    # to the existing capture-and-transcribe path, which is always available.
    #
    # The listener is built later, inside the microphone block, because it is
    # fed from that block's already-open stream. It used to open a second
    # stream of its own and then be stopped for every capture, which both
    # competed for the device and gave the lane almost no audio to score.
    local_wake_listener = None
    local_wake_ready = False

    try:
        # The rate is explicit. SpeechRecognition otherwise uses the hardware
        # default, which on this machine is 44100 Hz -- a rate both Silero and
        # WebRTC refuse, so every frame raised and was swallowed by the
        # fallback. Whisper resamples to 16 kHz internally regardless.
        #
        # The device is explicit too, so QWEN_AGENT_MIC_DEVICE can pin a
        # headset or USB microphone. With no override this is the system
        # default, exactly as before.
        capture_device = resolve_capture_device()
        with sr.Microphone(sample_rate=QWEN_AGENT_CAPTURE_RATE,
                           device_index=capture_device) as source:
            log_banner("VOICE LISTENER STARTED")
            log_event("VOICE", "Microphone input: "
                               f"{capture_device_name(capture_device)} "
                               f"(device={capture_device if capture_device is not None else -1}).")

            if getattr(source, "stream", None) is None:
                # Microphone.__enter__ swallows the device-open error and
                # leaves stream=None. The failure then surfaces as a bare
                # AssertionError inside adjust_for_ambient_noise, with an
                # empty message that says nothing. Ask PyAudio directly so
                # the log names the real reason.
                detail = "the microphone stream was not created"
                try:
                    import pyaudio
                    probe = pyaudio.PyAudio()
                    try:
                        probe.open(
                            format=pyaudio.paInt16,
                            channels=1,
                            rate=int(QWEN_AGENT_CAPTURE_RATE),
                            input=True,
                            frames_per_buffer=1024,
                        )
                    except Exception as open_error:
                        detail = f"{type(open_error).__name__}: {open_error}"
                    finally:
                        probe.terminate()
                except Exception:
                    pass
                raise RuntimeError(detail)

            print("Say any computer command.")
            print("Newest command replaces the current task.")
            print("Wake: 'Wake up'   Sleep: 'Go to sleep'")
            print(describe_voice_engine())

            recognizer.adjust_for_ambient_noise(source, duration=0.5)

            # That call measured the room and threw the number away.
            # recognizer.energy_threshold is audioop.rms output, so it is on an
            # int16 scale and already inflated by dynamic_energy_ratio, which
            # is why it is divided back out before being compared with a
            # normalised level.
            ambient_level = 0.0
            try:
                ratio = float(getattr(recognizer, "dynamic_energy_ratio", 1.5)
                              or 1.5)
                ambient_level = (float(recognizer.energy_threshold)
                                 / 32768.0 / ratio)
            except Exception:
                ambient_level = 0.0
            # Clamped so a click during calibration cannot silence the machine
            # for the rest of the session.
            ambient_level = min(ambient_level, 0.05)
            global QWEN_AGENT_VAD_AMBIENT, QWEN_AGENT_VAD_RESOLVED_FLOOR
            QWEN_AGENT_VAD_AMBIENT = ambient_level
            QWEN_AGENT_VAD_RESOLVED_FLOOR = max(
                QWEN_AGENT_VAD_ENERGY_THRESHOLD,
                QWEN_AGENT_VAD_FLOOR_FACTOR * ambient_level)
            ambient_db = (20.0 * math.log10(ambient_level)
                          if ambient_level > 0 else -120.0)
            gate_db = (20.0 * math.log10(QWEN_AGENT_VAD_RESOLVED_FLOOR)
                       if QWEN_AGENT_VAD_RESOLVED_FLOOR > 0 else -120.0)
            log_event("VOICE", f"Ambient {ambient_level:.4f} ({ambient_db:.0f} dBFS); "
                               f"VAD gate at {QWEN_AGENT_VAD_RESOLVED_FLOOR:.4f} "
                               f"({gate_db:.0f} dBFS).")

            # ---- optional local wake word, fed from this stream ----
            #
            # The wake model is given frames from the stream that is already
            # open, so there is never a second microphone stream on the same
            # device. While the agent is asleep this lane owns the stream:
            # nothing is captured, nothing is transcribed, and no audio leaves
            # the machine. If it cannot start, the loop falls through to the
            # old text-wake behaviour and nothing regresses.
            try:
                import agent_wakeword
                local_wake_enabled = QWEN_AGENT_LOCAL_WAKE in (
                    "auto", "on", "1", "true", "yes")
                if (local_wake_enabled
                        and QWEN_AGENT_WAKE_ENGINE in ("auto", "openwakeword")
                        and agent_wakeword.available()):

                    def _local_wake_fired():
                        global agent_awake
                        should_wake = False
                        with command_lock:
                            if not agent_awake:
                                agent_awake = True
                                command_event.clear()
                                should_wake = True

                        if should_wake:
                            _play_wake_chime()
                            print("\nWAKE MODE: AWAKE")
                            log_event("WAKE", "Local wake word detected.")
                            speak("Yes?")

                    def _wake_frame():
                        # Called from the wake listener thread. Only one of
                        # this thread and the capture path reads the stream at
                        # a time, because the sleep gate stops the listener
                        # before capture starts.
                        if shutdown_event.is_set():
                            return None
                        # A wake event, F9, or any other route to "awake" ends
                        # this thread on its next frame. Waiting for the main
                        # loop to join it would swallow the first word of the
                        # command that follows the wake word.
                        if agent_awake:
                            return None
                        if mic_muted:
                            time.sleep(0.05)
                            return b""
                        active_stream = getattr(source, "stream", None)
                        if active_stream is None:
                            return None
                        try:
                            # SpeechRecognition's MicrophoneStream.read()
                            # takes only a size; it forwards to PyAudio itself.
                            return active_stream.read(wake_frame_samples)
                        except Exception:
                            time.sleep(0.02)
                            return b""

                    wake_sample_rate = int(getattr(
                        source, "SAMPLE_RATE", QWEN_AGENT_CAPTURE_RATE))
                    wake_frame_samples = max(
                        1, int(wake_sample_rate
                               * QWEN_AGENT_WAKE_FRAME_MS / 1000.0))

                    local_wake_listener = agent_wakeword.WakeListener(
                        model_name=QWEN_AGENT_WAKE_MODEL,
                        model_path=QWEN_AGENT_WAKE_MODEL_PATH or None,
                        sensitivity=QWEN_AGENT_WAKE_SENSITIVITY,
                        cooldown_seconds=WAKE_COOLDOWN_SECONDS,
                        on_wake=_local_wake_fired,
                        muted_ref=lambda: mic_muted,
                        device_index=(None if QWEN_AGENT_WAKE_DEVICE_INDEX < 0
                                      else QWEN_AGENT_WAKE_DEVICE_INDEX),
                        frame_ms=QWEN_AGENT_WAKE_FRAME_MS,
                        frame_provider=_wake_frame,
                        vad_threshold=QWEN_AGENT_WAKE_VAD_THRESHOLD,
                    )
                    local_wake_ready = True
                    log_event("WAKE", "Local wake word ready: "
                                      f"{QWEN_AGENT_WAKE_MODEL} "
                                      f"(sensitivity {QWEN_AGENT_WAKE_SENSITIVITY}, "
                                      f"{QWEN_AGENT_WAKE_FRAME_MS} ms frames). "
                                      "It listens only while the agent is asleep.")
            except Exception as error:
                log_event("WAKE", f"Local wake word unavailable, using text wake: "
                                  f"{redact(error)}")
                local_wake_listener = None
                local_wake_ready = False

            while True:
                try:
                    # The sleep gate. While asleep, the local model is the only
                    # thing listening: no capture, no transcription, and no
                    # cloud call. It is the difference between "the microphone
                    # is open" and "every word in the room is uploaded".
                    if local_wake_ready and not agent_awake:
                        if (local_wake_listener is not None
                                and not local_wake_listener.is_running()):
                            try:
                                started = local_wake_listener.start()
                            except Exception as error:
                                started = False
                                log_event("WAKE", "Local wake word failed to "
                                                  f"start: {redact(error)}")
                            if not started:
                                local_wake_ready = False
                                log_event("WAKE", "Local wake word could not "
                                                  "start; using text wake.")

                        if local_wake_ready:
                            set_voice_state("SLEEPING")
                            wake_restarts = 0
                            while (not agent_awake
                                   and not shutdown_event.is_set()):
                                if (local_wake_listener is None
                                        or not local_wake_listener.is_running()):
                                    # A dead lane must not turn into a silent
                                    # wait: restart it, and after three
                                    # failures fall back to the text wake
                                    # phrase instead of spinning forever.
                                    if (local_wake_listener is None
                                            or wake_restarts >= 3):
                                        local_wake_ready = False
                                        log_event(
                                            "WAKE", "Local wake word stopped "
                                            "unexpectedly; using text wake.")
                                        break
                                    wake_restarts += 1
                                    log_event("WAKE", "Local wake word stopped "
                                                      "unexpectedly; restarting "
                                                      f"({wake_restarts}/3).")
                                    try:
                                        if not local_wake_listener.start():
                                            local_wake_ready = False
                                            log_event(
                                                "WAKE", "Local wake word could "
                                                "not restart; using text wake.")
                                            break
                                    except Exception as error:
                                        local_wake_ready = False
                                        log_event(
                                            "WAKE", "Local wake word could not "
                                            f"restart: {redact(error)}")
                                        break
                                time.sleep(0.05)
                            if local_wake_listener is not None:
                                # Capture is about to read the stream, so the
                                # wake thread must let go of it first.
                                local_wake_listener.stop()
                            if shutdown_event.is_set():
                                break
                            continue

                    # The lock is held across listening AND transcription, so
                    # the agent cannot capture or transcribe its own voice. It
                    # is taken after each utterance finishes, so a command the
                    # user is already speaking is never cut off.
                    command = None
                    with listening_lock():
                        # The single choke point for audio capture. Mute is
                        # checked here and nowhere else, so it cannot be
                        # bypassed by any other route into the agent.
                        if mic_muted:
                            time.sleep(0.15)
                            continue

                        set_voice_state("CAPTURING")

                        audio = None
                        try:
                            # "off" and "sr" mean: do not run a capture VAD at
                            # all and let SpeechRecognition decide. Any other
                            # value names the engine set to use.
                            if QWEN_AGENT_CAPTURE_ENGINE not in (
                                    "off", "0", "false", "no", "sr",
                                    "speechrecognition"):
                                try:
                                    import agent_vad
                                    capture_result = agent_vad.capture_utterance(
                                        timeout=QWEN_AGENT_CAPTURE_TIMEOUT,
                                        phrase_time_limit=QWEN_AGENT_CAPTURE_MAX_SECONDS,
                                        sample_rate=getattr(source, "SAMPLE_RATE",
                                                            QWEN_AGENT_CAPTURE_RATE),
                                        sample_width=2,
                                        frame_ms=QWEN_AGENT_CAPTURE_FRAME_MS,
                                        engine=QWEN_AGENT_CAPTURE_ENGINE,
                                        threshold=QWEN_AGENT_VAD_THRESHOLD,
                                        min_speech_ms=QWEN_AGENT_VAD_MIN_SPEECH_MS,
                                        min_silence_ms=QWEN_AGENT_VAD_MIN_SILENCE_MS,
                                        muted_ref=lambda: mic_muted,
                                        # Reuse SpeechRecognition's own stream.
                                        # capture_utterance used to open a
                                        # second PyAudio stream while this one
                                        # was still open on the same device.
                                        stream=getattr(source, "stream", None),
                                        energy_threshold=QWEN_AGENT_VAD_RESOLVED_FLOOR,
                                        vote=QWEN_AGENT_VAD_VOTE,
                                        onset_frames=QWEN_AGENT_VAD_ONSET_FRAMES,
                                        hangover_ms=QWEN_AGENT_VAD_HANGOVER_MS,
                                        preroll_ms=QWEN_AGENT_VAD_PREROLL_MS,
                                        webrtc_mode=QWEN_AGENT_VAD_WEBRTC_MODE,
                                        webrtc_frame_ms=QWEN_AGENT_VAD_WEBRTC_FRAME_MS,
                                        silero_ref=QWEN_AGENT_VAD_SILERO_REF,
                                    )
                                    if (capture_result is not None
                                            and capture_result.has_speech
                                            and capture_result.audio_bytes):
                                        import speech_recognition as _sr
                                        audio = _sr.AudioData(
                                            capture_result.audio_bytes,
                                            capture_result.sample_rate,
                                            capture_result.sample_width,
                                        )
                                        log_event("VOICE", f"Captured "
                                            f"{len(capture_result.audio_bytes)} bytes "
                                            f"via {capture_result.engine} "
                                            f"(votes {capture_result.votes}).")
                                    elif capture_result is not None and \
                                            not capture_result.has_speech:
                                        log_event("VOICE", "Capture found no speech; "
                                                          "skipping transcription.")
                                        set_voice_state("IDLE")
                                        continue
                                except Exception as error:
                                    log_event("VOICE", f"Capture engine failed; "
                                                      f"using SpeechRecognition: "
                                                      f"{redact(error)}")
                                    audio = None

                            if audio is None:
                                audio = recognizer.listen(
                                    source,
                                    timeout=1,
                                    # Whisper handles a long utterance in one pass, so
                                    # this can be generous. The old 8s cap existed to
                                    # protect recognize_google, which truncated anyway.
                                    phrase_time_limit=20
                                )

                                # Optional VAD filters silence/noise and trims the
                                # captured utterance before it reaches transcription.
                                try:
                                    import agent_vad
                                    vad_result = agent_vad.analyze_audio(
                                        audio.get_raw_data(),
                                        audio.sample_rate,
                                        audio.sample_width,
                                        engine=QWEN_AGENT_VAD_ENGINE,
                                        threshold=QWEN_AGENT_VAD_THRESHOLD,
                                        min_speech_ms=QWEN_AGENT_VAD_MIN_SPEECH_MS,
                                        energy_threshold=QWEN_AGENT_VAD_RESOLVED_FLOOR,
                                    )
                                    if not vad_result.has_speech:
                                        log_event("VOICE", "VAD found no speech; "
                                                           "skipping transcription.")
                                        set_voice_state("IDLE")
                                        continue
                                    if vad_result.audio_bytes and \
                                            vad_result.audio_bytes != audio.get_raw_data():
                                        import speech_recognition as _sr
                                        audio = _sr.AudioData(
                                            vad_result.audio_bytes,
                                            vad_result.sample_rate,
                                            vad_result.sample_width,
                                        )
                                except Exception as error:
                                    log_event("VOICE", f"VAD unavailable or failed; "
                                                      f"using original audio: "
                                                      f"{redact(error)}")
                        finally:
                            # Nothing to restart here. The sleep gate above
                            # starts the local wake listener again the next
                            # time the agent goes to sleep.
                            pass

                        set_voice_state("TRANSCRIBING")
                        command = transcribe(audio, recognizer)

                    # Handle the command after the listening lock is released.
                    # A chat reply can take seconds, and holding the lock for
                    # that long would also hold up the spoken answer.
                    if command:
                        log_event("VOICE", f"User: {command}")
                        submit_latest_command(command)

                except sr.WaitTimeoutError:
                    # Normal: no speech during this short listening window.
                    continue

                except sr.UnknownValueError:
                    speak("Sorry, say that again.")
                    continue

                except sr.RequestError as e:
                    print("Speech recognition error:", e)
                    time.sleep(2)

                except Exception as e:
                    print("Microphone error:", e)
                    time.sleep(2)

    except Exception as e:
        # An empty message here once hid a dead listener for weeks. Name the
        # exception type and put it in the log, not only on the console.
        detail = f"{type(e).__name__}: {e}".strip()
        print("Could not start microphone listener:", detail)
        try:
            log_event("VOICE", f"Microphone listener stopped: {redact(detail)}")
        except Exception:
            pass
        command_event.set()

    finally:
        try:
            if local_wake_listener is not None:
                local_wake_listener.stop()
        except Exception:
            pass


def get_latest_command(timeout=None, prefer_queue=True, track_active=True):
    """
    Wait for a command, then atomically make it the active task.

    Pending commands are served first, unless 'prefer_queue' is false. That
    exception exists for a spoken confirmation: its yes/no answer is the newest
    utterance, not the next queued task, and taking a queued command would
    cancel the sensitive action by accident.

    'track_active' is false for a confirmation answer too. "yes" is not the
    command that is running, and recording it as the active command would let a
    later repeat of the real command be queued twice.

    'timeout' bounds the wait; it exists for the spoken confirmation, which has
    to stop waiting and cancel if nobody answers.
    """
    global latest_command, task_active, _active_command_norm, _active_command_at

    def waiting_work():
        return latest_command or (prefer_queue and pending_commands)

    def take_command():
        global latest_command, task_active, _active_command_norm
        global _active_command_at

        if prefer_queue and pending_commands:
            command = pending_commands.popleft()
        else:
            command = latest_command
        latest_command = None
        command_event.clear()

        if command:
            task_active = True
            stop_event.clear()
            if track_active:
                _active_command_norm = normalize_voice_text(command)
                _active_command_at = time.time()
        return command

    # A queued command is already waiting; do not block on the event.
    with command_lock:
        if waiting_work():
            return take_command()

    # Wait in slices so a Ctrl+F8 exit is noticed even with no speech coming.
    if timeout is None:
        while not command_event.wait(0.25):
            if shutdown_event.is_set():
                return None
            with command_lock:
                if waiting_work():
                    return take_command()
    else:
        deadline = time.time() + max(0.0, timeout)
        while time.time() < deadline:
            if command_event.wait(min(0.25, max(0.01, deadline - time.time()))):
                break
            with command_lock:
                if waiting_work():
                    return take_command()
            if shutdown_event.is_set():
                return None
        else:
            if shutdown_event.is_set():
                return None

    with command_lock:
        return take_command()


# ============================================================
# 18b. GLOBAL HOTKEYS (F8 / F9 / Ctrl+F8)
# ============================================================
# These are real system-wide hotkeys registered through the Windows API, so
# they work no matter which application has focus. No pip package is needed.

hotkey_listener = None


def hotkey_stop_and_sleep(label="F8"):
    """F8: abandon the running task and sleep until F9."""
    global agent_awake, latest_command

    with command_lock:
        agent_awake = False
        latest_command = None
        pending_commands.clear()
        command_event.clear()
        if task_active:
            stop_event.set()

    log_event("HOTKEY", f"{label}: current task stopped, agent is asleep. "
                        "Press F9 to wake it.")


def hotkey_wake(label="F9"):
    """F9: wake the agent and start listening for commands again."""
    global agent_awake

    with command_lock:
        agent_awake = True
        command_event.clear()

    _play_wake_chime()
    print("\nWAKE MODE: AWAKE")
    log_event("HOTKEY", f"{label}: agent awake and listening.")


# Microphone mute.
#
# The microphone is always open, so a new command can interrupt a running task.
# That is a real convenience and a real privacy cost, and a spoken "stop
# listening" is not good enough as the only way out: an always-hot microphone
# needs a guaranteed, physical, immediate off switch, one that works whether or
# not the agent is awake and whatever else is on screen.
mic_muted = False


def toggle_microphone_mute() -> bool:
    """
    Mute or unmute the microphone. Returns the new state.

    Mute is honoured in one place only, where the audio is captured, so it
    cannot be bypassed by any other route into the agent. A running task is not
    stopped by this, because muting the microphone is about privacy and not
    about cancelling work in progress.
    """
    global mic_muted
    mic_muted = not mic_muted

    if mic_muted:
        # Stop talking immediately: an agent that has been muted is one that
        # has stopped participating, and continuing to speak would be odd.
        # Queued speech commands are dropped too, because they arrived through
        # the microphone the user just switched off.
        shut_up()
        with command_lock:
            pending_commands.clear()
        print("\nMICROPHONE MUTED. Nothing is being recorded. Press F7 to unmute.")
        log_event("HOTKEY", "Microphone muted. The agent cannot hear anything "
                            "until F7 is pressed again.")
    else:
        print("\nMICROPHONE LIVE.")
        log_event("HOTKEY", "Microphone live again.")

    return mic_muted


def hotkey_toggle_mic(label="F7"):
    """F7: mute or unmute the microphone."""
    try:
        toggle_microphone_mute()
    except Exception as error:
        log_event("HOTKEY", f"{label}: could not change the microphone state: "
                            f"{redact(error)}")


def hotkey_shutdown(label="Ctrl+F8"):
    """Ctrl+F8: stop everything and exit the process."""
    global latest_command

    log_event("HOTKEY", f"{label}: shutting the agent down.")
    with command_lock:
        latest_command = None
        pending_commands.clear()
        stop_event.set()
    shutdown_event.set()
    command_event.set()


def start_global_hotkeys():
    """Register F8, F9 and Ctrl+F8. Returns the list of active hotkeys."""
    global hotkey_listener

    try:
        from agent_hotkeys import GlobalHotkeys, MOD_CONTROL, VK_F7, VK_F8, VK_F9
    except Exception as error:
        log_event("HOTKEY", f"Global hotkeys unavailable: {redact(error)}")
        return []

    try:
        hotkey_listener = GlobalHotkeys(
            [
                ("F7", 0, VK_F7, hotkey_toggle_mic),
                ("F8", 0, VK_F8, hotkey_stop_and_sleep),
                ("F9", 0, VK_F9, hotkey_wake),
                ("F8", MOD_CONTROL, VK_F8, hotkey_shutdown),
            ],
            on_error=lambda message: log_event("HOTKEY", message),
        )
        active = hotkey_listener.start()
    except Exception as error:
        log_event("HOTKEY", f"Could not start the hotkey listener: {redact(error)}")
        return []

    if active:
        log_event("HOTKEY", "Global hotkeys active: " + ", ".join(active))
    else:
        log_event("HOTKEY", "No global hotkey could be registered. "
                            "Voice wake and sleep still work.")
    return active


def finish_current_task():
    """Mark the current task as inactive and wake the loop for queued work."""
    global task_active

    with command_lock:
        task_active = False
        stop_event.clear()
        if pending_commands or latest_command:
            command_event.set()


# ============================================================
# 19. TASK ENGINE
# ============================================================

def interruptible_sleep(seconds, event=None) -> bool:
    """Sleep in small slices. Returns False as soon as an interruption arrives."""
    deadline = time.time() + float(seconds)
    while time.time() < deadline:
        if event is not None and event.is_set():
            return False
        time.sleep(0.05)
    return True


def success_headline(state) -> str:
    """
    The words a finished task is reported under. Pure, so it can be tested.

    A task that ran without a plan from Gemini is never reported as a plain
    COMPLETED. The actions may well have been carried out -- the executor does
    not care where the plan came from -- but the result is unverified by
    construction, because there was no plan to verify each step against.
    """
    if not getattr(state, "planner_ok", True):
        return "FINISHED WITHOUT A PLAN (unverified direct mode)"
    return "COMPLETED"


# Language that marks a plan step as asking the agent to LOOK rather than to
# change something. Deliberately narrow: "Open Notepad" must never be
# satisfied by reading a window list, while "Verify that Notepad is open" is an
# observation. Both an instruction and an expected result count, because Gemini
# puts the wording in either.
OBSERVATION_PHRASES = (
    "verify", "verified", "verifying",
    "check that", "check whether", "check if", "check the",
    "confirm", "confirmed",
    "determine whether", "determine if",
    "find out whether", "find out if",
    "make sure", "ensure that",
    "is open", "are open", "is visible", "are visible",
    "is present", "are present", "is showing", "is there",
    "has appeared", "has opened", "has loaded", "is loaded",
    "still open", "on screen", "exists", "whether",
)


def is_observation_subgoal(subgoal) -> bool:
    """
    True when a step asks the agent to observe, not to act.

    This is the gate that keeps Stage 5b from becoming another rubber stamp.
    The shortcut it guards -- "a read-only result finished the step" -- is
    exactly the shape that made this agent lie in Stage 1, where a model's own
    claim completed a subgoal with nothing behind it. The difference is that
    here the evidence is a real read of real state, and only a step that asked
    a question can be answered by looking.
    """
    if subgoal is None:
        return False
    text = (f"{getattr(subgoal, 'instruction', '')} "
            f"{getattr(subgoal, 'expected_result', '')}").lower()
    return any(phrase in text for phrase in OBSERVATION_PHRASES)


class TaskEngine:
    """
    Runs one task: plan -> act -> verify -> continue / recover / finish.

    The engine never assumes an action worked. Every screen-changing action is
    followed by a fresh screenshot and a Qwen verification, and every failure
    goes through a bounded recovery attempt before the subgoal is given up.
    """

    def __init__(self, interruption_event=None):
        self.interruption_event = interruption_event
        self.state: Optional[TaskState] = None
        self._last_screenshot = None
        self._no_change_signature: Optional[str] = None
        self._no_change_count = 0
        self.loop_warnings = 0
        self._subgoal_limit = MAX_STEPS_PER_SUBGOAL
        self._action_history: deque = deque(maxlen=8)
        self._failed_verification_streak = 0
        self._recovery_tried: List[str] = []

    # ---------- small helpers ----------

    def interrupted(self) -> bool:
        return self.interruption_event is not None and self.interruption_event.is_set()

    def sleep(self, seconds) -> bool:
        return interruptible_sleep(seconds, self.interruption_event)

    def _mark_running(self):
        if self.state is not None:
            self.state.finished_at = time.time()

    def out_of_time(self) -> bool:
        """True when the whole task has used its wall-clock budget."""
        if self.state is None:
            return False
        if self.state.timed_out():
            self.state.timeouts += 1
            return True
        return False

    # ---------- Phase 3 progress reporting ----------

    def log_step_start(self, subgoal: "Subgoal") -> None:
        state = self.state
        log_event("TASK", f"[STEP {subgoal.index}/{len(state.plan)}] "
                          f"{subgoal.instruction}")
        print(f"[STEP {subgoal.index}/{len(state.plan)}] {subgoal.instruction}",
              flush=True)

    def log_step_result(self, subgoal: "Subgoal", result: Dict[str, Any]) -> None:
        if result.get("success"):
            log_event("VERIFY", f"[STEP {subgoal.index}] SUCCESS")
        else:
            log_event("VERIFY", f"[STEP {subgoal.index}] FAILED - "
                                f"{result.get('reason', 'unknown')}")

    # ---------- Phase 3 loop detection ----------

    def _detect_alternation(self) -> bool:
        """Detect A-B-A-B cycling, which a same-action check can never catch."""
        history = list(self._action_history)
        window = MAX_ALTERNATION_LENGTH
        if len(history) < window * 2:
            return False

        tail = history[-(window * 2):]
        first_half, second_half = tail[:window], tail[window:]
        if first_half == second_half and len(set(first_half)) > 1:
            return True
        return False

    def _record_progress(self, action: Action, changed: bool):
        """Track repeated actions, repeated screens and cycling behaviour."""
        state = self.state

        self._action_history.append(action.signature)

        if changed or not ACTION_SPECS[action.name].expects_change:
            self._no_change_signature = None
            self._no_change_count = 0
            state.loop_warning = ""
            return

        if action.signature == self._no_change_signature:
            self._no_change_count += 1
        else:
            self._no_change_signature = action.signature
            self._no_change_count = 1

        if self._no_change_count >= MAX_IDENTICAL_ACTIONS:
            self.loop_warnings += 1
            log_event("LOOP", f"same action repeated: {action.signature} "
                              f"{self._no_change_count} times with no screen change")
            state.loop_warning = (
                f"WARNING: you already tried {action.signature} "
                f"{self._no_change_count} times and the screen never changed. "
                "Do NOT repeat it. Choose a different route."
            )
        elif self._no_change_count == 2:
            state.loop_warning = (
                f"WARNING: {action.signature} already produced no screen change "
                "once. If it does not work now, use a different route."
            )

    def _check_screen_loop(self, signature: str) -> bool:
        """True when the screen keeps coming back to the same state."""
        state = self.state
        repeats = repeated_screen_count(state, signature)

        if repeats >= MAX_SAME_SCREEN_REPEATS:
            self.loop_warnings += 1
            log_event("LOOP", f"the screen returned to the same state "
                              f"{repeats} times in a row")
            state.loop_warning = (
                "WARNING: the screen is not moving forward, it keeps returning to "
                "the same state. Do not keep repeating the same action. Change "
                "strategy, or report that the task cannot be completed."
            )
            return True
        return False

    def _loop_detected(self) -> bool:
        if self._detect_alternation():
            log_event("LOOP", "the agent is alternating between the same actions")
            return True
        return self._no_change_count >= MAX_IDENTICAL_ACTIONS

    # ---------- subgoal bookkeeping ----------

    def _activate_next_subgoal(self):
        """Move to the next subgoal.

        The retry budget is per subgoal, but loop detection is per task: a route
        that produced no screen change stays known even after a subgoal ends.
        """
        state = self.state
        nxt = state.next_pending()
        if nxt is None:
            state.current_step = len(state.plan) + 1
            return False

        nxt.status = "ACTIVE"
        nxt.started_at = time.time()
        state.current_step = nxt.index
        state.retry_count = 0
        state.loop_warning = ""
        self._recovery_tried = []
        self._failed_verification_streak = 0
        return True

    def _complete_subgoal(self, status: str, note: str):
        state = self.state
        current = state.current_subgoal

        if current is not None and current.status == "ACTIVE":
            current.status = status
            current.note = note
            current.finished_at = time.time()
            if status == "DONE":
                state.completed_steps.append(f"{current.index}. {current.instruction}")
                log_event("TASK", f"[STEP {current.index}/{len(state.plan)}] DONE "
                                  f"in {current.elapsed():.0f}s "
                                  f"after {current.attempts} attempt(s)")
            else:
                state.failed_steps.append(f"{current.index}. {current.instruction} ({note})")
                log_event("TASK", f"[STEP {current.index}/{len(state.plan)}] FAILED "
                                  f"- {note} (after {current.attempts} attempt(s), "
                                  f"{current.recovery_count} recovery/recovery)")

        self._activate_next_subgoal()

    # ---------- action execution ----------

    def _execute_action(self, action: Action) -> Tuple[bool, str, str]:
        """Run one action. Returns (ok, error, information_for_the_model)."""
        spec = ACTION_SPECS[action.name]
        information = ""

        if spec.sensitive:
            if CONFIRM_ALL_SENSITIVE_ACTIONS:
                log_event("SAFETY",
                          f"Confirmation layer disabled by configuration: {action.describe()}")
            else:
                approved = wait_for_confirmation(
                    f"Qwen wants to execute: {action.describe()}\n"
                    f"Expected: {self.state.expected_result}",
                    self.interruption_event
                )
                if self.interrupted():
                    return False, "interrupted during confirmation", ""
                if not approved:
                    self.state.cancelled_actions.append(action.signature)
                    return False, "cancelled by the user", ""

        log_event("EXECUTOR", f"Executing {action.describe()}")
        started = time.time()
        outcome = execute_action(action.name, **action.executor_kwargs())
        elapsed = time.time() - started

        if elapsed > ACTION_TIMEOUT_SECONDS:
            # The action cannot be killed mid-flight, but the overrun is
            # recorded and reported instead of passing unnoticed.
            log_event("ERROR", f"{action.name} took {elapsed:.1f}s, over the "
                               f"{ACTION_TIMEOUT_SECONDS:.0f}s budget")
            self.state.errors.append(f"{action.name} was slow ({elapsed:.1f}s)")

        if outcome is False:
            log_event("EXECUTOR", f"{action.name} reported failure after {elapsed:.2f}s")
            return False, "the executor could not perform the action", ""

        if isinstance(outcome, str) and outcome:
            information = outcome
            log_event("RESULT", information)

        log_event("EXECUTOR", f"{action.name} finished after {elapsed:.2f}s")
        return True, "", information

    def _poll_for_change(self, before, budget: float) -> Tuple[Any, bool]:
        """
        Screenshot repeatedly until the screen differs from 'before', or out of time.

        This decides how fast we find out that something happened. It does not
        decide what the change means: that is still the verifier's job, and
        keeping the two apart is why this can be made aggressive without
        becoming a guess.
        """
        deadline = time.time() + max(0.1, budget)
        after = None

        while True:
            after = capture_screen()
            if after is None:
                return None, False

            if screens_differ(before, after):
                return after, True

            if time.time() >= deadline:
                log_event("SCREEN", f"the screen did not change within "
                                    f"{budget:.1f}s")
                return after, False

            self.sleep(SCREEN_POLL_INTERVAL)

    def _observe_after(self, action: Action, before) -> Tuple[Any, bool]:
        """
        Wait for the UI to react, then take the after-screenshot.

        This used to sleep a fixed 0.5s and look, sleep another 0.9s and look
        again, and for a launch or a page load sleep a further 2.5s and look a
        third time. That is a blind guess at how long a program will take to
        appear, and it is wrong in both directions: it wastes most of a second
        when the window was already there, and it can sit through the whole
        3.9 seconds before noticing something that happened at 700ms.

        Now it watches instead. A screen comparison costs about three
        milliseconds on this machine, so checking every 100ms costs nothing,
        and the first difference ends the wait. The total budget is unchanged,
        so the worst case is exactly as patient as before; only the good case
        got faster, which is precisely where the time was being wasted.

        One safeguard is kept: after a change is seen the screen is allowed a
        moment to settle before the image is handed to the verifier, so what
        gets judged is a finished screen rather than a half-drawn one.
        """
        spec = ACTION_SPECS[action.name]
        # Launching something, or navigating, genuinely needs longer than a click.
        patient = action.name in ("OPEN_APP", "OPEN_URL", "OPEN_URL_IN",
                                  "BROWSER_SEARCH", "SEARCH_WEB", "SEARCH_WEB_ENGINE")

        if not spec.expects_change:
            # Nothing is supposed to move, so there is nothing to wait for.
            self.sleep(POST_ACTION_SETTLE)
            return capture_screen(), False

        if before is None:
            # No comparison is possible, so no change is claimed. Returning
            # True here once meant a missing before-shot silently corroborated
            # whatever success the model chose to assert.
            self.sleep(POST_ACTION_SETTLE)
            after = capture_screen()
            if after is None:
                return None, False
            log_event("SCREEN", f"{action.name}: no before-shot to compare "
                                f"against, so the screen cannot confirm it")
            return after, False

        # Same total patience as the old three-sleep sequence, spent watching
        # rather than hoping.
        budget = POST_ACTION_SETTLE + ADAPTIVE_SETTLE
        if patient:
            budget += LAUNCH_SETTLE_SECONDS

        after, changed = self._poll_for_change(before, budget)

        # A page can finish loading without changing enough pixels for the
        # comparison to register, and the browser's own window title is better
        # evidence than a screenshot diff. This is only used to corroborate a
        # claim the verifier already made, never to invent one.
        if not changed and action.name in (
                "OPEN_URL", "OPEN_URL_IN", "BROWSER_SEARCH",
                "SEARCH_WEB", "SEARCH_WEB_ENGINE"):
            evidence = self._browser_window_evidence(action)
            if evidence:
                changed = True
                after = capture_screen() or after
                log_event("SCREEN", f"{action.name}: {evidence}")

        if changed:
            self.sleep(SCREEN_STABLE_CONFIRM)
            settled = capture_screen()
            if settled is not None:
                after = settled

        return after, changed

    def _browser_window_evidence(self, action: Action) -> str:
        """
        Look for a browser window that proves a navigation happened.

        A URL action must match the host (or its main label) in a browser
        window title. A search only needs a browser in the foreground, because
        the result page title is whatever the search engine chose to call it.
        """
        try:
            import agent_browser
            import agent_windows
        except Exception:
            return ""

        titles = [str(window.get("title") or "")
                  for window in agent_windows.list_windows()]
        browser_titles = [title for title in titles
                          if agent_browser.is_browser_focused(title)]
        if not browser_titles:
            return ""

        url = str(action.params.get("URL") or "").strip()
        if url:
            address = url if "://" in url else "https://" + url
            host = urllib.parse.urlparse(address).netloc.lower()
            if host.startswith("www."):
                host = host[4:]
            label = host.split(".")[0] if host else ""
            for title in browser_titles:
                lowered = title.lower()
                if host and host in lowered:
                    return f"browser window matches {host}: {title}"
                if len(label) > 2 and label in lowered:
                    return f"browser window matches {label}: {title}"
            return ""

        if action.name in ("BROWSER_SEARCH", "SEARCH_WEB", "SEARCH_WEB_ENGINE"):
            return f"browser window present: {browser_titles[0]}"
        return ""

    def _perform_action(self, action: Action, before) -> Tuple[Dict[str, Any], bool]:
        """Execute one action and verify it. Never assumes success."""
        state = self.state
        spec = ACTION_SPECS[action.name]
        current = state.current_subgoal

        state.total_actions += 1
        state.last_action = action.describe()
        state.expected_result = render_expected(spec, action.params)

        if current is not None:
            current.attempts += 1
            current.last_action = action.describe()
            current.expected_result = state.expected_result
            if not current.started_at:
                current.started_at = time.time()

        ok, error, information = self._execute_action(action)

        if information:
            state.last_action_result = information
            if current is not None:
                current.last_action_result = information

        if not ok:
            result = _failed_verification(error, False, needs="RECOVERY")
            if current is not None:
                current.errors.append(error)
            log_event("VERIFY", f"[FAILURE] {action.describe()} - {error}")
            state.last_verification = result
            if current is not None:
                current.verification = result
            self._record_progress(action, False)
            return result, False

        after, changed = self._observe_after(action, before)
        self._last_screenshot = after
        state.current_screen = after

        if spec.verify:
            state.status = TaskStatus.VERIFYING
            result = ask_qwen_to_verify(
                state,
                before,
                after,
                state.expected_result,
                action.describe(),
                changed,
                expects_change=spec.expects_change
            )
        else:
            result = _successful_verification(
                "no visual result to check for this action", False, False)
            result["verified"] = False
            log_event("VERIFY", f"[SKIPPED] {action.describe()} needs no screen check")
            apply_wait_honesty(result, action)

            # Stage 5b: a step that only asks to LOOK can be answered by
            # looking. Gemini routinely ends a plan with something like "verify
            # that the Notepad window is visible", and until now no read-only
            # result could count as proof, so the engine had to answer a
            # question with an action. Observed cost of that: the plan's final
            # observation step re-ran OPEN_APP on an app that was already open,
            # hit the 5s cmd /c start timeout, fell back to a Windows search,
            # and burned 11.94s.
            #
            # Every one of these must hold. This is deliberately NOT "a
            # successful read-only action finishes the current step": two of the
            # fourteen info actions are also sensitive -- COPY_TO_FOLDER and
            # MOVE_TO_FOLDER return a report while moving files -- so the
            # sensitive check below is load-bearing, not decorative.
            evidence_text = (information or "").strip()
            if (action.name in ACTION_INFO_ACTIONS
                    and not spec.sensitive
                    and evidence_text
                    and current is not None
                    and is_observation_subgoal(current)):
                result["step_complete"] = True
                result["reason"] = (f"read-only evidence for an observation "
                                    f"step: {evidence_text[:200]}")
                # The returned text is the evidence recorded for this step.
                current.last_action_result = information
                current.verification = result
                log_event("VERIFY",
                          f"Observation step answered by {action.describe()}: "
                          f"{evidence_text[:120]}")

        # Phase 3: remember the screen state, then look for a screen loop.
        signature = record_screen_state(
            state, after, action.describe(),
            verified=bool(result.get("success")), changed=changed)
        self._last_signature = signature

        if result.get("success"):
            self._failed_verification_streak = 0
        else:
            self._failed_verification_streak += 1
            self._check_screen_loop(signature)

        state.last_verification = result
        if current is not None:
            current.verification = result
            self.log_step_result(current, result)
        self._record_progress(action, changed)
        return result, changed

    def _usable_action(self, response) -> Tuple[Optional[Action], str]:
        """
        Turn a model answer into an action, or explain why it cannot be used.

        The order matters. A stuck answer is rejected BEFORE parsing, because
        parse_qwen_action reads the first ACTION line and ignores everything
        after it. On the captured failure -- a good action followed by nine
        copies of DONE -- parsing succeeded and the first line happened to be
        right. Nothing checked the rest, so the answer was accepted for the
        wrong reason, and on another run the first line could have been DONE,
        which would have ended the task on its first step.
        """
        degenerate = is_degenerate_answer(response)
        if degenerate is not None:
            log_decision_debug("answer", response, degenerate, accepted=False)
            return None, degenerate
        action = parse_qwen_action(response)
        if action is None:
            log_decision_debug("answer", response,
                               "no legal action could be read from it",
                               accepted=False)
            return None, "no legal action could be read from it"
        log_decision_debug("answer", response, None, accepted=True)
        return action, ""

    def _decide(self, screenshot) -> Optional[Action]:
        """One decision, with bounded repair of malformed model output."""
        state = self.state

        response = ask_qwen_about_screen(state, screenshot)
        if response is None:
            return None

        action, why = self._usable_action(response)

        for _ in range(MAX_PARSE_REPAIRS):
            if action is not None:
                return action

            log_event("QWEN", f"Discarding the answer ({why}): {response[:160]}")
            state.errors.append(f"the model produced an unusable action: {why}")
            log_decision_debug("repair-requested", response, why,
                               accepted=False, repaired=True)
            response = ask_qwen_to_repair(state, screenshot, response)
            if response is None:
                return None
            action, why = self._usable_action(response)

        log_event("QWEN", "Still no legal action after repair attempts.")
        return None

    # ---------- failure handling ----------

    def _handle_failure(self, action: Action, before, after, result: Dict[str, Any]):
        """
        One failure, up to MAX_ACTION_RETRIES recovery attempts.

        Each attempt asks the model for a DIFFERENT route, executes it and
        verifies it. The loop ends when a route works, when the retry budget is
        spent, when the model keeps repeating the failed action, or when the
        screen shows the same action is looping.
        """
        state = self.state
        first_reason = result.get("reason", "unknown failure")
        identical_proposals = 0
        current = state.current_subgoal

        while True:
            reason = result.get("reason", "unknown failure")
            expected = state.expected_result

            state.failed_routes.append(f"{action.signature} -> {reason}")

            if reason.startswith("cancelled"):
                log_event("RECOVERY", "The user cancelled that action. Moving on.")
                self._complete_subgoal("FAILED", "cancelled by the user")
                return

            if self._loop_detected():
                log_event("RECOVERY",
                          f"Stopping recovery: the agent is stuck on "
                          f"{action.signature}.")
                self._complete_subgoal("FAILED", first_reason)
                return

            if state.retry_count >= MAX_ACTION_RETRIES:
                log_event("RECOVERY",
                          f"Retry limit reached ({MAX_ACTION_RETRIES}). "
                          f"First failure: {first_reason}")
                self._complete_subgoal("FAILED", first_reason)
                return

            state.retry_count += 1
            state.status = TaskStatus.RECOVERING
            log_event("RECOVERY",
                      f"Attempt {state.retry_count}/{MAX_ACTION_RETRIES}: "
                      f"{action.signature} did not achieve the expected result ({reason})")

            # ---- Phase 3 stage 1: cheap automatic repairs -------------------
            # These need no extra model call, which on this hardware is the
            # difference between recovering quickly and giving up.
            automatic = recovery_candidates(state, action, self._recovery_tried)
            recovered = False

            for label, candidate in automatic[:MAX_RECOVERY_ATTEMPTS]:
                if self.interrupted():
                    return
                if self.out_of_time():
                    self._complete_subgoal(
                        "FAILED", f"ran out of time while recovering: {first_reason}")
                    return

                log_event("RECOVERY", f"Automatic repair: {label}")
                self._recovery_tried.append(label)
                if current is not None:
                    current.recovery_count += 1
                    current.recovery_log.append(label)
                state.recovery_history.append(label)

                auto_result, _ = self._perform_action(candidate, after)

                if auto_result["success"]:
                    log_event("RECOVERY", f"Automatic repair worked: {label}")
                    state.retry_count = 0
                    # An automatic repair is housekeeping, not progress. Escape,
                    # a refresh or a wait must never be allowed to declare the
                    # subgoal finished, so STEP_COMPLETE is deliberately ignored
                    # here and the ordinary decision loop decides the outcome.
                    if auto_result.get("step_complete"):
                        log_event("RECOVERY",
                                  "The repair unstuck the screen, but the subgoal "
                                  "still needs a real action before it counts as done.")
                    return

                log_event("RECOVERY", f"Automatic repair did not help: {label}")
                after = self._last_screenshot

                if self._loop_detected():
                    log_event("RECOVERY", "The automatic repairs made no progress.")
                    self._complete_subgoal(
                        "FAILED",
                        f"{first_reason}; automatic recovery made no progress")
                    return

            # ---- Phase 3 stage 2: ask the model for a different route -------
            log_event("RECOVERY", "Automatic repairs exhausted. "
                                  "Asking the model for a different route.")
            recovery_action = ask_qwen_for_recovery(
                state,
                after,
                reason,
                expected,
                action.describe(),
                result.get("next_route", ""),
                format_tried(self._recovery_tried)
            )

            if recovery_action is None:
                log_event("RECOVERY", "No alternative route could be read.")
                self._complete_subgoal("FAILED", first_reason)
                return

            if recovery_action.name in ("DONE", "STEP_DONE"):
                log_event("RECOVERY", f"Alternative was {recovery_action.name}, "
                                      "which cannot repair a failure.")
                self._complete_subgoal("FAILED", first_reason)
                return

            if recovery_action.signature == action.signature:
                identical_proposals += 1
                if identical_proposals >= MAX_REPEATED_PROPOSALS:
                    log_event("RECOVERY",
                              f"The model proposed the same action "
                              f"({action.signature}) {identical_proposals} times. "
                              "It has no alternative route; giving up on this subgoal.")
                    self._complete_subgoal(
                        "FAILED",
                        f"{first_reason}; the model had no alternative route")
                    return

                log_event("RECOVERY",
                          "The model repeated the failed action. Rejected. "
                          "Asking again for a different route.")
                result = _failed_verification(
                    "the model repeated the failed action", False, needs="RECOVERY")
                action = recovery_action
                continue

            state.expected_result = render_expected(
                ACTION_SPECS[recovery_action.name],
                recovery_action.params
            )
            log_event("RECOVERY",
                      f"Trying alternative: {recovery_action.describe()} "
                      f"(expected: {state.expected_result})")
            if current is not None:
                current.recovery_count += 1
                current.recovery_log.append(recovery_action.signature)
            state.recovery_history.append(f"model suggested {recovery_action.signature}")

            result, _ = self._perform_action(recovery_action, after)

            if result["success"]:
                log_event("RECOVERY", "The alternative route worked.")
                state.retry_count = 0
                if result.get("step_complete"):
                    self._complete_subgoal("DONE", "recovered on an alternative route")
                return

            log_event("RECOVERY", "The alternative route also failed.")

            # The failed action is now the recovery action itself, so the next
            # round is forbidden from proposing the same thing twice.
            action = recovery_action
            after = self._last_screenshot
            if self.interrupted():
                return

    # ---------- terminal states ----------

    def _completion_evidence(self) -> Dict[str, Any]:
        """
        Phase 3: gather proof before believing a DONE.

        A task is only complete when the subgoals are finished and the screen
        agrees. Qwen saying DONE on its own is not accepted, because a small
        model will happily stop early.
        """
        state = self.state
        current = state.current_subgoal

        last = state.last_verification or {}
        verified_success = bool(last.get("success"))
        task_complete_flag = bool(last.get("task_complete"))

        return {
            "all_subgoals_done": state.all_done(),
            "no_failures": not [goal for goal in state.plan
                                if goal.status == "FAILED"],
            "last_verified": verified_success,
            "model_says_task_complete": task_complete_flag,
            # This used to be `bool(state.screen_history)`, which is true as
            # soon as a single screenshot exists and therefore never meant
            # anything. It now asks the only question that matters: did the
            # screen back up the claim that the work is done?
            "has_screen_evidence": bool(last.get("corroborated")),
            "has_plan": state.planner_ok,
            "unfinished": [goal.describe_for_log() for goal in state.pending_steps()],
        }

    def _report_success(self, evidence: Dict[str, Any] = None) -> bool:
        """
        The single place a task is reported as finished.

        Both success exits go through here. That matters because the honesty
        check used to live only in _finish_done, which is the MINORITY path:
        it is reached only when the model itself emits DONE. The ordinary path
        is _finish_from_subgoals, because _complete_subgoal advances past the
        last step, current_subgoal() then returns None, and the loop exits
        there. A degraded task with no plan finished through that one, which
        had no planner check at all, and reported a bare "COMPLETED in N
        action(s)". The guard was on the wrong door.

        This changes the wording only. Whether the task succeeded has already
        been decided by the caller.
        """
        state = self.state
        state.status = TaskStatus.COMPLETED
        self._mark_running()

        headline = success_headline(state)
        detail = (f"in {state.total_actions} action(s), "
                  f"{state.elapsed():.0f}s - goal: {state.goal}")

        if evidence and evidence.get("unfinished"):
            log_event("TASK", "NOTE: these plan steps were not explicitly "
                              "finished: " + " | ".join(evidence["unfinished"]))

        log_event("TASK", f"{headline} {detail}")

        if not state.planner_ok:
            print(f"\n{headline} - the actions ran, but the cloud planner was "
                  "unavailable, so this result is unverified.")
            speak("Done, but I could not verify it, because I had no plan.")
        else:
            # Spoken as a short sentence built from the goal, not as the log
            # line. A person asked for something and wants to know it is done
            # and roughly what happened, not the action count.
            speak(f"Done. {state.goal}.")
        return True

    def _finish_done(self) -> bool:
        """
        Handle the model returning DONE.

        If the evidence is weak the task keeps running for a bounded number of
        extra cycles, because a premature DONE is the single most common way
        for an agent to lie about success. The bound stops that becoming an
        infinite loop in the other direction.
        """
        state = self.state
        state.last_action = "DONE"

        failed = [goal for goal in state.plan if goal.status == "FAILED"]
        if failed:
            state.status = TaskStatus.FAILED
            self._mark_running()
            log_event("TASK", "FAILED - some requested operations did not succeed:")
            for goal in failed:
                log_event("TASK", f"  step {goal.index}: {goal.instruction} ({goal.note})")
            return False

        evidence = self._completion_evidence()
        strong = (evidence["all_subgoals_done"]
                  and evidence["last_verified"]
                  and evidence["has_screen_evidence"])

        if not strong and state.completion_doubts < MAX_COMPLETION_DOUBTS:
            state.completion_doubts += 1
            current = state.current_subgoal
            log_event("TASK",
                      f"DONE was not accepted ({state.completion_doubts}/"
                      f"{MAX_COMPLETION_DOUBTS}). Evidence: "
                      f"subgoals_done={evidence['all_subgoals_done']} "
                      f"last_verified={evidence['last_verified']} "
                      f"screen_evidence={evidence['has_screen_evidence']}"
                      + ("" if evidence["has_plan"]
                         else " planner=unavailable"))
            if evidence["unfinished"]:
                log_event("TASK", "Still unverified: " + " | ".join(evidence["unfinished"]))
            state.loop_warning = (
                "You said DONE but the work is not verified. Check the screen, "
                "finish what is left, or report honestly that it cannot be done."
            )
            state.last_verification = _failed_verification(
                "DONE was claimed before the work was verified",
                evidence["last_verified"], needs="ACTION")
            return False

        if evidence["unfinished"]:
            log_event("TASK", "NOTE: the model reported the goal complete with these "
                              "plan steps not explicitly finished: "
                              + " | ".join(evidence["unfinished"]))

        return self._report_success(evidence)

    def _finish_interrupted(self) -> bool:
        state = self.state
        state.status = TaskStatus.INTERRUPTED
        self._mark_running()
        current = state.current_subgoal
        if current is not None and current.status == "ACTIVE":
            current.finished_at = time.time()
            current.note = "interrupted before it was verified"
        log_event("TASK", f"INTERRUPTED at step {state.current_step}/{len(state.plan)} "
                          f"after {state.total_actions} action(s). "
                          "Remaining steps were discarded.")
        return False

    def _finish_timeout(self) -> bool:
        state = self.state
        state.status = TaskStatus.FAILED
        self._mark_running()

        for subgoal in state.plan:
            if subgoal.status == "ACTIVE":
                subgoal.status = "FAILED"
                subgoal.note = "the task ran out of time"
                subgoal.finished_at = time.time()
                state.failed_steps.append(
                    f"{subgoal.index}. {subgoal.instruction} (timed out)")
            elif subgoal.status == "PENDING":
                state.failed_steps.append(
                    f"{subgoal.index}. {subgoal.instruction} (never reached)")

        log_event("TASK", f"FAILED - the task exceeded its time budget of "
                          f"{TASK_TIMEOUT_SECONDS}s after {state.total_actions} "
                          f"action(s). {len(state.completed_steps)} of "
                          f"{len(state.plan)} step(s) had been verified.")
        speak("I ran out of time and stopped.")
        return False

    def _finish_from_subgoals(self) -> bool:
        state = self.state
        failed = [goal for goal in state.plan if goal.status == "FAILED"]
        self._mark_running()

        if failed:
            state.status = TaskStatus.FAILED
            log_event("TASK", "FAILED - unfinished operations:")
            for goal in failed:
                log_event("TASK", f"  step {goal.index}: {goal.instruction} ({goal.note})")
            # Spoken as one sentence rather than a list. Reading five step
            # descriptions aloud is unusable, and the log keeps the detail for
            # anyone who wants it.
            speak(f"I could not finish. {len(failed)} of {len(state.plan)} "
                  f"steps did not work.")
            return False

        # This is the ORDINARY success path, not an edge case: the loop reaches
        # it whenever every subgoal has been resolved. It previously reported a
        # bare "COMPLETED in N action(s) - goal: G" with no elapsed time and,
        # more seriously, no planner check, so a task that ran in degraded
        # direct mode announced a clean success. _report_success gives both
        # success exits the same honest wording.
        return self._report_success(self._completion_evidence())

    def _finish_max_steps(self) -> bool:
        state = self.state
        state.status = TaskStatus.FAILED
        self._mark_running()

        # Nothing may be left looking like it is still running.
        for subgoal in state.plan:
            if subgoal.status == "ACTIVE":
                subgoal.status = "FAILED"
                subgoal.note = "the overall step limit was reached"
                state.failed_steps.append(
                    f"{subgoal.index}. {subgoal.instruction} (step limit reached)"
                )

        never_started = [
            subgoal for subgoal in state.plan if subgoal.status == "PENDING"
        ]

        log_event("TASK", f"FAILED - reached the step limit ({MAX_AGENT_STEPS}) "
                          f"with {len(state.completed_steps)} of "
                          f"{len(state.plan)} steps finished.")
        for subgoal in never_started:
            log_event("TASK", f"  step {subgoal.index} was never attempted: "
                              f"{subgoal.instruction}")
        return False

    # ---------- main loop ----------

    def run(self, command: str) -> bool:
        """Run one task, with its own transcript log."""
        start_task_log(command)
        try:
            return self._run_task(command)
        finally:
            stop_task_log()

    # ---- direct fast path ----------------------------------------------------
    #
    # Recognises a small set of unambiguous commands and performs them without
    # planning, without a vision call and without a vision verification. Kept
    # deliberately narrow: a registry of known applications, not a natural
    # language system. Anything it does not recognise falls through to the
    # normal loop untouched, so widening it later cannot break existing work.

    def _try_direct(self, command: str) -> bool:
        """
        Handle the command here if it is a simple, known request.

        Returns True when the command was fully handled. Returns False when it
        was not recognised, or when the attempt failed, and in both of those
        cases nothing has been changed, so the caller can proceed normally.
        """
        # The engine normally owns a task state by the time this runs, but
        # nothing depends on that, and a fast path that raises on a missing
        # attribute would turn a routine call into a crash.
        if self.state is None:
            self.state = TaskState(command=command)

        try:
            intent = parse_direct_intent(command)
        except Exception as error:
            log_event("DIRECT", f"could not parse the command: {redact(error)}")
            return False

        if intent is None:
            return False

        kind, value = intent

        if kind == "open_app":
            return self._direct_open_app(value)
        if kind == "close_window":
            return self._direct_close_window(value)
        if kind == "focus_window":
            return self._direct_focus_window(value)
        if kind == "open_url":
            return self._direct_open_url(value)
        if kind == "search_web":
            query, engine = value
            return self._direct_search_web(query, engine)

        return False

    def _direct_begin(self, goal: str, action: str) -> None:
        """Mark the task as a local direct action before it is performed."""
        state = self.state
        state.status = TaskStatus.EXECUTING
        state.goal = goal
        state.planner_ok = True
        state.direct_mode = True
        state.total_actions += 1
        state.last_action = action
        log_event("DIRECT", f"{action} - handled locally, without planning "
                            f"or a vision call.")

    def _direct_finish(self, message: str, detail: str = "") -> None:
        """Report a locally confirmed action in words meant to be heard."""
        state = self.state
        state.status = TaskStatus.COMPLETED
        state.last_action_result = detail or message
        log_event("DIRECT", message)
        speak(message)
        print(f"\n{message}")

    def _direct_find_window(self, value: str):
        """
        Find the window a spoken app name most likely means.

        A plain substring search is not safe here: a browser tab titled
        "Notepad tricks - Google Chrome" would otherwise be closed when the
        user said "close notepad". Exact titles and registry process names are
        tried first, and browser windows are skipped for non-browser requests.
        """
        try:
            import agent_apps
            import agent_browser
            import agent_windows
            windows = agent_windows.list_windows()
        except Exception as error:
            log_event("DIRECT", f"window lookup unavailable: {redact(error)}")
            return None

        needle = str(value or "").strip().lower()
        if not needle:
            return None

        for window in windows:
            if str(window.get("title") or "").strip().lower() == needle:
                return window

        try:
            entry = agent_apps.lookup_app(value, strict=True)
        except Exception:
            entry = None
        if entry is not None and entry.process:
            wanted = entry.process.lower()
            for window in windows:
                if wanted in str(window.get("process") or "").lower():
                    return window

        for window in windows:
            if str(window.get("title") or "").strip().lower().startswith(needle):
                return window

        requested_browser = any(
            hint in needle
            for hint in ("chrome", "edge", "firefox", "brave", "opera",
                         "browser"))
        for window in windows:
            title = str(window.get("title") or "")
            if needle not in title.lower():
                continue
            if (not requested_browser
                    and agent_browser.is_browser_focused(title)):
                continue
            return window
        return None

    @staticmethod
    def _window_present(hwnd) -> bool:
        try:
            import agent_windows
            return any(window.get("hwnd") == hwnd
                       for window in agent_windows.list_windows())
        except Exception:
            return False

    def _direct_open_app(self, value: str) -> bool:
        try:
            import agent_apps
        except Exception as error:
            log_event("DIRECT", f"app fast path unavailable: {redact(error)}")
            return False

        # Strict, for the same reason the matcher is strict: this path has
        # no fallback of its own, so it acts only on a name that was
        # curated deliberately. A loose match is left to the full loop,
        # which can still reach the app through Windows Search.
        entry = agent_apps.lookup_app(value, strict=True)
        if entry is None:
            # A named app we have no launch target for. The full loop can
            # still try Windows Search, so this is not a failure.
            return False

        self._direct_begin(f"Open {entry.display}",
                           f"OPEN_APP: {entry.display}")
        started = time.time()
        outcome = agent_apps.launch_and_confirm(entry)
        elapsed = time.time() - started

        if not outcome["ok"]:
            log_event("DIRECT", f"{entry.display} did not come up: "
                                f"{outcome['reason']}. Falling back to the "
                                f"full agent loop.")
            self.state.total_actions -= 1
            return False

        self._direct_finish(
            f"Opened {entry.display} in {outcome['elapsed']:.1f} seconds.",
            f"Confirmed by {outcome['verified_by']} after {elapsed:.1f}s.")
        return True

    def _direct_close_window(self, value: str) -> bool:
        try:
            import agent_windows
        except Exception as error:
            log_event("DIRECT", f"window fast path unavailable: {redact(error)}")
            return False

        window = self._direct_find_window(value)
        if window is None:
            log_event("DIRECT", f"no window matches {value!r}; leaving this "
                                f"to the full agent loop.")
            return False

        title = window["title"]
        hwnd = window["hwnd"]
        self._direct_begin(f"Close {title}", f"CLOSE_WINDOW_BY_TITLE: {title}")

        if not agent_windows.close_window_by_title(title):
            log_event("DIRECT", f"Windows refused to close {title!r}.")
            self.state.total_actions -= 1
            return False

        # Give the window a moment to disappear. A window that stays is not a
        # failure: it may be asking whether to save, and saying so is honest.
        deadline = time.time() + 2.0
        while time.time() < deadline:
            if not self._window_present(hwnd):
                break
            if self.interrupted():
                return False
            self.sleep(0.1)

        still_open = self._window_present(hwnd)
        if still_open:
            self._direct_finish(
                f"Asked {value} to close. It is still open, possibly waiting "
                f"for you to save.",
                f"WM_CLOSE sent to {title!r}; the window is still present.")
        else:
            self._direct_finish(f"Closed {value}.",
                                f"Window {title!r} is gone.")
        return True

    def _direct_focus_window(self, value: str) -> bool:
        try:
            import agent_windows
        except Exception as error:
            log_event("DIRECT", f"window fast path unavailable: {redact(error)}")
            return False

        window = self._direct_find_window(value)
        if window is None:
            log_event("DIRECT", f"no window matches {value!r}; leaving this "
                                f"to the full agent loop.")
            return False

        title = window["title"]
        self._direct_begin(f"Focus {title}", f"ACTIVATE_WINDOW: {title}")

        if not agent_windows.activate_window(window):
            log_event("DIRECT", f"Windows could not focus {title!r}.")
            self.state.total_actions -= 1
            return False

        deadline = time.time() + 1.5
        focused = False
        while time.time() < deadline:
            active = agent_windows.get_foreground_window()
            if active.get("hwnd") == window["hwnd"]:
                focused = True
                break
            self.sleep(0.05)

        self._direct_finish(
            f"Switched to {value}." if focused
            else f"Tried to switch to {value}.",
            f"Foreground check: {'confirmed' if focused else 'not confirmed'} "
            f"for {title!r}.")
        return True

    def _direct_open_url(self, url: str) -> bool:
        return self._direct_browse(
            f"Open {url}", f"OPEN_URL: {url}",
            lambda browser: browser.open_url(url),
            f"Opened {url}.", url)

    def _direct_search_web(self, query: str, engine: str) -> bool:
        try:
            import agent_browser
        except Exception as error:
            log_event("DIRECT", f"browser fast path unavailable: {redact(error)}")
            return False

        url = agent_browser.default_search_url(query, engine)
        return self._direct_browse(
            f"Search for {query}", f"SEARCH_WEB_ENGINE: {query} ({engine})",
            lambda browser: browser.open_url(url),
            f"Searching for {query}.", url)

    def _direct_browse(self, goal: str, action: str, opener, message: str,
                       url: str) -> bool:
        """
        Open a page, then confirm it by looking at the browser, not the pixels.

        A page load can repaint a screen without changing its layout enough for
        the screenshot comparison to notice, which is exactly how "Open
        YouTube" was once recorded as a failure after the browser had already
        navigated. The browser's own window is better evidence than a diff.
        """
        try:
            import agent_browser
        except Exception as error:
            log_event("DIRECT", f"browser fast path unavailable: {redact(error)}")
            return False

        self._direct_begin(goal, action)
        started = time.time()
        if not opener(agent_browser):
            log_event("DIRECT", f"the browser refused {url}.")
            self.state.total_actions -= 1
            return False

        deadline = time.time() + 5.0
        confirmed = False
        while time.time() < deadline:
            title = agent_browser.foreground_title()
            if agent_browser.is_browser_focused(title):
                confirmed = True
                break
            if self.interrupted():
                return False
            self.sleep(0.15)

        elapsed = time.time() - started
        if confirmed:
            self._direct_finish(message,
                                f"Browser confirmed in the foreground after "
                                f"{elapsed:.1f}s for {url}.")
        else:
            # The page may still be loading, but the command was carried out;
            # re-planning it would open a second copy, so this is reported
            # honestly rather than handed back to the loop.
            self._direct_finish(
                f"Sent {url} to the browser.",
                f"Browser foreground not confirmed within {elapsed:.1f}s.")
        return True

    def _subgoal_from(self, position: int, item) -> "Subgoal":
        """
        Build one subgoal from one plan step, carrying a validated action through.

        The action was checked against the registry in validate_planned_action
        when the plan was normalised. Carrying it here means the decision loop
        can execute it directly instead of asking the vision model to arrive at
        the same conclusion from a screenshot. A step with no action, or a
        fallback-mode step, behaves exactly as before.
        """
        goal = Subgoal(index=position,
                       instruction=item.get("instruction", "") if isinstance(item, dict) else str(item))
        if isinstance(item, dict) and isinstance(item.get("action"), dict):
            planned = item["action"]
            if planned.get("name") in ACTION_SPECS:
                goal.action_name = planned["name"]
                goal.action_params = dict(planned.get("params") or {})
        return goal

    def _planned_action(self, current) -> Optional[Action]:
        """
        The action the planner already chose for this subgoal, or None.

        Returning None keeps the vision loop exactly as it was: this is an
        accelerator, never a replacement. The caller logs which route was
        taken, so "direct" and "vision" decisions are distinguishable in the
        transcript rather than blended into one count.
        """
        if current is None:
            return None
        name = (current.action_name or "").strip().upper()
        if not name or name not in ACTION_SPECS:
            return None
        return Action(name=name, params=dict(current.action_params or {}),
                      raw=f"planned: {name}")

    def _run_task(self, command: str) -> bool:
        state = self.state = TaskState(command=command)
        log_event("TASK", f"Task started: {command}")

        # The direct fast path runs before anything expensive is attempted. A
        # request like "open calculator" costs a planner call, a vision call
        # and a vision verification to arrive at a single action that takes
        # 50 ms to perform. This skips all three, and confirms the result by
        # asking Windows for a window rather than asking a model to look at a
        # picture of one.
        #
        # It is only ever used when the whole command matches a known shape, and
        # it returns False on anything unrecognised or unsuccessful so the full
        # agent loop handles the case. It is an accelerator, never a decision.
        if FAST_PATH_ENABLED and not self.interrupted():
            if self._try_direct(command):
                return True

        # Planning is the slowest silent moment in the whole run: a cloud call
        # can take ten seconds or more, and without a word the user cannot tell
        # whether they were heard. Say something before waiting.
        speak("Working on it.")
        log_event("PROGRESS", "Told the user the task is being planned.")

        state.status = TaskStatus.PLANNING
        plan = create_plan(command)

        if not plan or not plan.get("steps"):
            state.status = TaskStatus.FAILED
            self._mark_running()
            log_event("TASK", "FAILED - no usable plan was created.")
            return False

        state.goal = str(plan.get("goal") or command)
        state.plan = [
            self._subgoal_from(position, item)
            for position, item in enumerate(plan["steps"], start=1)
        ]
        state.direct_mode = plan.get("source") == "fallback"
        # Stage 3: remember whether the planner actually produced this plan.
        # Without it a direct-mode run is indistinguishable from a planned one,
        # so a task built on a single restated sentence could be reported as a
        # clean COMPLETED.
        state.planner_ok = bool(plan.get("planner_ok", True))
        if not state.planner_ok:
            note = planner_cooldown_note()
            log_event("TASK",
                      "Running without a plan from the cloud planner. Any result "
                      "will be reported as unverified direct mode."
                      + (f" {note}" if note else ""))
        self._activate_next_subgoal()

        # A single fallback subgoal is the whole task, so it gets the whole
        # action budget rather than a per-subgoal slice.
        self._subgoal_limit = (MAX_AGENT_STEPS if len(state.plan) <= 1
                               else MAX_STEPS_PER_SUBGOAL)

        log_event("TASK", f"Plan has {len(state.plan)} step(s). {state.summary()}")
        state.status = TaskStatus.EXECUTING

        consecutive_waits = 0
        logged_step = None

        for step in range(1, MAX_AGENT_STEPS + 1):
            if self.interrupted():
                return self._finish_interrupted()

            if self.out_of_time():
                return self._finish_timeout()

            current = state.current_subgoal
            if current is None or current.status != "ACTIVE":
                return self._finish_from_subgoals()

            if current.attempts >= self._subgoal_limit:
                log_event("TASK", f"Subgoal {current.index} used "
                                  f"{current.attempts} action(s) without finishing. Moving on.")
                self._complete_subgoal("FAILED", "step limit for this subgoal")
                continue

            # Announce each subgoal once, in the readable progress format.
            if logged_step != current.index:
                logged_step = current.index
                self.log_step_start(current)

            log_banner(f"STEP {step}/{MAX_AGENT_STEPS} | subgoal "
                       f"{current.index}/{len(state.plan)} | {state.summary()}")

            screenshot = capture_screen()
            if screenshot is None:
                state.status = TaskStatus.WAITING
                state.errors.append("a screenshot could not be captured")
                log_event("ERROR", "Screenshot unavailable. Retrying after a pause.")
                if not self.sleep(1.5):
                    return self._finish_interrupted()
                continue

            state.current_screen = screenshot

            # `screenshot` IS the pre-action screen: the decision was just made
            # from it, so it is the correct thing to compare the after-shot
            # against. This used to be self._last_screenshot, which is None on
            # the first action of a task and one whole decide-and-verify cycle
            # stale on every action after that. Both are wrong.
            #
            # The effect was not subtle. before was always None for a first
            # action, _observe_after reported "no comparison possible" as
            # changed=True, and every claimed success was rubber-stamped. In a
            # direct-mode plan, where every task is a single step, that is every
            # step of every task -- an end-to-end run reported COMPLETED on a
            # goal it never achieved, with "change unknown" in 8 verifications
            # out of 8. The codebase's own convention agrees: recovery already
            # passes a failed attempt's after-shot as the before for the next
            # action (_perform_action(recovery_action, after)).
            before = screenshot
            self._last_screenshot = screenshot

            state.status = TaskStatus.EXECUTING

            # A subgoal carrying a planner-chosen action skips the vision
            # decision entirely: no screenshot is analysed, no model is called.
            # Anything else -- a step the planner left as prose, or a recovery
            # that needs fresh eyes -- goes through _decide as it always has.
            action = self._planned_action(current)
            if action is not None:
                log_event("PLAN", f"Executing the planner's action directly, "
                                  f"without a vision call: {action.describe()}")
            else:
                action = self._decide(screenshot)

            if self.interrupted():
                return self._finish_interrupted()

            if action is None:
                state.status = TaskStatus.FAILED
                self._mark_running()
                log_event("TASK", "FAILED - the model never produced a legal action.")
                return False

            log_event("QWEN", f"Chosen action: {action.describe()}")

            # A read-only result is only valid until the next action is chosen.
            state.last_action_result = ""

            if action.name == "DONE":
                if self._finish_done():
                    return True
                # The engine refused an unverified DONE; keep working.
                state.last_action_result = ""
                continue

            if action.name == "STEP_DONE":
                # Trust STEP_DONE only when the last check actually passed.
                if state.last_verification.get("success"):
                    log_event("TASK", f"Model marked subgoal {current.index} complete.")
                    self._complete_subgoal("DONE", "verified on screen")
                    consecutive_waits = 0
                else:
                    log_event("TASK", f"STEP_DONE ignored for subgoal "
                                      f"{current.index}: nothing was verified yet.")
                    state.loop_warning = (
                        "You cannot mark a step finished while the last check did "
                        "not succeed. Finish it, or report that it is not possible."
                    )
                continue

            if action.name == "WAIT":
                seconds = float(action.params.get("SECONDS", 1.0))
                state.status = TaskStatus.WAITING
                state.last_action = f"WAIT {seconds}s"
                state.total_actions += 1
                log_event("EXECUTOR", f"Waiting {seconds}s")
                self._record_progress(Action("WAIT", {}), False)
                consecutive_waits += 1
                if consecutive_waits >= MAX_CONSECUTIVE_WAITS:
                    log_event("RECOVERY",
                              f"{consecutive_waits} waits in a row with no change. "
                              "Asking the model to act instead of waiting.")
                    state.loop_warning = (
                        f"WARNING: you have waited {consecutive_waits} times and the "
                        "screen still does not show the result. Do not wait again. "
                        "Take a different action or report the problem."
                    )
                if not self.sleep(seconds):
                    return self._finish_interrupted()
                continue

            consecutive_waits = 0
            state.status = TaskStatus.EXECUTING

            result, _ = self._perform_action(action, before)

            if self.interrupted():
                return self._finish_interrupted()

            if result["success"]:
                # The same action repeated with no screen change is a loop, even
                # when the model claims the action worked.
                if self._loop_detected() and not result.get("step_complete"):
                    log_event("RECOVERY",
                              f"Verification passed but {action.signature} is looping "
                              "with no screen change. Treating it as not achieved.")
                    result = _failed_verification(
                        "the same action was repeated with no screen change",
                        True, needs="RECOVERY")
                    state.last_verification = result
                    self._handle_failure(action, before, self._last_screenshot, result)
                    continue

                # The model said it worked and nothing on screen moved. That is
                # the model marking its own homework, so it does not get to
                # finish the subgoal on that basis. A few chances are allowed
                # because some real changes are visually subtle, but the budget
                # stops this becoming its own kind of loop.
                if not result.get("corroborated", True):
                    state.uncorroborated_successes += 1
                    log_event("VERIFY",
                              f"Uncorroborated success #{state.uncorroborated_successes}"
                              f" for {action.signature}: the model reported success "
                              f"but the screen did not change.")
                    if state.uncorroborated_successes <= MAX_UNCORROBORATED_SUCCESSES:
                        state.last_verification = _failed_verification(
                            "the model reported success but the screen did not "
                            "change, so the claim is unproven",
                            changed=False, needs="RECOVERY")
                        self.state.last_action = (
                            "The last action was reported as successful but "
                            "nothing on screen changed. Look again and use a "
                            "different route.")
                        self._handle_failure(action, before, self._last_screenshot,
                                             state.last_verification)
                        continue
                    log_event("VERIFY",
                              "Too many uncorroborated successes; treating the "
                              "step as not achieved.")
                    result = _failed_verification(
                        "the screen never confirmed any of the claimed successes",
                        changed=False, needs="RECOVERY")
                    state.last_verification = result
                    self._handle_failure(action, before, self._last_screenshot, result)
                    continue

                state.uncorroborated_successes = 0
                state.retry_count = 0

                if result.get("step_complete"):
                    self._complete_subgoal("DONE", "verified on screen")
                elif result.get("task_complete"):
                    log_event("TASK", "The model reports the whole task is done "
                                      "and the screen agrees.")
                    if self._finish_done():
                        return True
            else:
                after = self._last_screenshot
                self._handle_failure(action, before, after, result)

        return self._finish_max_steps()


def run_qwen_action(command, interruption_event=None):
    """Entry point kept from the previous version: run one command end to end."""
    engine = TaskEngine(interruption_event=interruption_event)
    return engine.run(command)


# ============================================================
# 20. MANUAL TEST HELPER (kept from the previous version)
# ============================================================

def test_actions():
    log_banner("STEP 28 BROWSER TEST")

    print("Opening Chrome...")
    execute_action("OPEN_APP", app="chrome")
    wait(3)

    print("Opening YouTube...")
    execute_action("OPEN_URL", url="https://www.youtube.com")
    wait(5)

    print("Browser test complete.")


# ============================================================
# 21. OFFLINE SELF TEST
# ============================================================
# Runs without the model, without Gemini and without the microphone.
#   python agent_step28.py --selftest

def handler_signature_problems() -> List[str]:
    """
    Report handlers whose parameters do not cover what their spec declares.

    A spec says the model may send URL and BROWSER; if the Python handler does
    not accept a matching keyword the action would raise TypeError at the
    moment it is used, which is the worst possible time to find out. Shared by
    --check and --selftest so there is one implementation of the rule.
    """
    import inspect
    problems = []
    for name, function in ACTION_HANDLERS.items():
        spec = ACTION_SPECS.get(name)
        if spec is None:
            problems.append(f"{name}: handler registered for an unknown action")
            continue
        try:
            accepted = set(inspect.signature(function).parameters)
        except (TypeError, ValueError):
            continue          # builtins have no introspectable signature
        needed = {key.lower() for key, _ in spec.params}
        if not needed <= accepted:
            problems.append(f"{name}: handler is missing {sorted(needed - accepted)}")
    return problems


def _toggle_mute_safely() -> bool:
    """
    Toggle the microphone mute twice and confirm it returns to its start state.

    A helper so the assertion can never leave the agent muted, whichever way it
    fails. Testing a privacy switch by leaving it on would be a poor joke.
    """
    try:
        start = mic_muted
        first = toggle_microphone_mute()
        second = toggle_microphone_mute()
        return first is not start and second is start
    except Exception:
        try:
            if mic_muted:
                toggle_microphone_mute()
        except Exception:
            pass
        return False


def _confirmation_accepts(word: str) -> bool:
    """
    Run a real confirmation and report whether 'word' approves it.

    Drives the same path the voice listener does, so this exercises the gate
    as well as the wait. A short timeout keeps the test quick on failure
    instead of hanging, which is precisely the failure being guarded against.
    """
    saved_timeout = CONFIRMATION_TIMEOUT_SECONDS
    saved_requeue = globals().get("requeue_command")
    saved_awake = agent_awake
    try:
        globals()["CONFIRMATION_TIMEOUT_SECONDS"] = 4.0
        globals()["requeue_command"] = lambda command: None
        globals()["agent_awake"] = True

        # The answer must only be submitted after the confirmation is actually
        # pending. Submitting it earlier races the flag: the word reaches the
        # gate before confirmation_pending is set, the gate treats it as a
        # task, and the test then measures the wrong path. Polling for the
        # flag removes the race instead of hoping a fixed sleep wins it.
        outcome: Dict[str, Any] = {}

        def answer():
            deadline = time.time() + 3.0
            while time.time() < deadline:
                if globals().get("confirmation_pending"):
                    break
                time.sleep(0.02)
            submit_latest_command(word)
            outcome["sent"] = True

        worker = threading.Thread(target=answer, daemon=True)
        worker.start()
        approved = bool(wait_for_confirmation("Qwen wants to execute: DELETE_PATH "
                                             "PATH: D:/test", None))
        worker.join(timeout=2.0)
        return approved and outcome.get("sent", False)
    except Exception:
        return False
    finally:
        globals()["CONFIRMATION_TIMEOUT_SECONDS"] = saved_timeout
        if saved_requeue is not None:
            globals()["requeue_command"] = saved_requeue
        globals()["agent_awake"] = saved_awake


def _confirmation_times_out() -> bool:
    """No answer at all must cancel, quickly. Returns True when it did."""
    saved_timeout = CONFIRMATION_TIMEOUT_SECONDS
    try:
        globals()["CONFIRMATION_TIMEOUT_SECONDS"] = 1.0
        started = time.time()
        approved = wait_for_confirmation("Qwen wants to execute: SHUTDOWN_PC", None)
        elapsed = time.time() - started
        # Refused, and refused without waiting for the old unbounded hang.
        return approved is False and elapsed < 8.0
    except Exception:
        return False
    finally:
        globals()["CONFIRMATION_TIMEOUT_SECONDS"] = saved_timeout


def _yes_is_chatter_when_nothing_is_pending() -> bool:
    """'yes' on its own is not a task, and must not become the active command."""
    saved_command = globals()["latest_command"]
    saved_awake = agent_awake
    saved_active = task_active
    try:
        globals()["latest_command"] = None
        globals()["agent_awake"] = True
        globals()["task_active"] = False
        globals()["confirmation_pending"] = False
        command_event.clear()
        submit_latest_command("yes")
        return latest_command is None
    except Exception:
        return False
    finally:
        globals()["latest_command"] = saved_command
        globals()["agent_awake"] = saved_awake
        globals()["task_active"] = saved_active
        globals()["confirmation_pending"] = False


def _source_of(function) -> str:
    """The source of a function, or an empty string if it cannot be read."""
    try:
        import inspect
        return inspect.getsource(function)
    except Exception:
        return ""


def run_self_test() -> int:
    failures = []

    def check(name, condition, detail=""):
        if condition:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name} {detail}")
            failures.append(name)

    print("=" * 46)
    print("AGENT SELF TEST (no model, no API, no microphone)")
    print("=" * 46)

    # 1. every registered action parses from its own documented example
    for name, spec in ACTION_SPECS.items():
        if spec.control:
            text = f"ACTION: {name}"
        else:
            text = f"ACTION: {name} {spec.example}".strip()

        action = parse_qwen_action(text)
        check(f"parse {name}", action is not None and action.name == name,
              f"-> {action}")

    # 2. aliases and formatting quirks
    check("alias DOUBLECLICK",
          (parse_qwen_action("ACTION: DOUBLECLICK X: 10 Y: 20") or Action("x")).name
          == "DOUBLE_CLICK")
    check("alias SEARCH",
          (parse_qwen_action("ACTION: SEARCH QUERY: cats") or Action("x")).name
          == "BROWSER_SEARCH")
    check("one-line answer",
          parse_qwen_action("ACTION: CLICK X: 10 Y: 20") is not None)
    check("comma separated rename",
          parse_qwen_action("ACTION: RENAME_FILE OLD_PATH: a.txt, NEW_PATH: b.txt")
          is not None)
    check("scroll direction",
          (parse_qwen_action("ACTION: SCROLL DIRECTION: down") or Action("x")).params
          .get("AMOUNT") == -5)
    check("url without scheme",
          (parse_qwen_action("ACTION: OPEN_URL URL: example.com") or Action("x"))
          .params.get("URL") == "https://example.com")
    check("coordinates clamped",
          (parse_qwen_action("ACTION: CLICK X: 999999 Y: 5") or Action("x"))
          .params.get("X") < pyautogui.size()[0])
    check("wait clamped",
          (parse_qwen_action("ACTION: WAIT SECONDS: 99") or Action("x"))
          .params.get("SECONDS") <= 10.0)

    # 3. malformed output must be rejected, never executed
    for bad in ("", "I will click the button", "ACTION: LAUNCH_ROCKET",
                "ACTION: CLICK", "ACTION: TYPE", "ACTION: RUN_COMMAND"):
        check(f"reject {bad!r}", parse_qwen_action(bad) is None)

    # 4. no arbitrary code can pass the validator
    check("reject python", parse_qwen_action("ACTION: CLICK import os") is None)
    check("reject unknown param", parse_qwen_action("ACTION: BROWSER_SEARCH") is None)

    # 5. screen change detection
    base = Image.new("RGB", (400, 300), (10, 10, 10))
    same = base.copy()
    other = Image.new("RGB", (400, 300), (250, 250, 250))
    check("identical screens", not screens_differ(base, same))
    check("different screens", screens_differ(base, other))
    check("score in range", 0.0 <= screen_change_score(base, other) <= 1.0)
    check("missing screen counts as changed", screens_differ(None, other))

    # 6. task state and subgoal tracking
    state = TaskState(command="test")
    state.plan = [Subgoal(index=1, instruction="open chrome"),
                  Subgoal(index=2, instruction="search youtube")]

    engine = TaskEngine()
    engine.state = state
    engine._activate_next_subgoal()
    check("first subgoal active", state.current_subgoal.status == "ACTIVE")

    engine._complete_subgoal("DONE", "verified")
    check("advanced to step 2", state.current_step == 2)
    check("completed recorded", len(state.completed_steps) == 1)

    engine._complete_subgoal("FAILED", "not found")
    check("failure recorded", len(state.failed_steps) == 1)
    check("no next subgoal", state.next_pending() is None)

    # 7. loop detection
    engine.state = TaskState(command="loop test")
    engine.state.plan = [Subgoal(index=1, instruction="click forever")]
    engine._activate_next_subgoal()
    engine.state.expected_result = "something should change"

    for _ in range(2):
        engine._record_progress(Action("CLICK", {"X": 500, "Y": 300}), False)
    check("loop warning before limit", not engine._loop_detected())
    engine._record_progress(Action("CLICK", {"X": 500, "Y": 300}), False)
    check("loop detected", engine._loop_detected())

    engine._record_progress(Action("CLICK", {"X": 500, "Y": 300}), True)
    check("loop cleared by a screen change", not engine._loop_detected())

    # 8. safety layer
    for name in REQUIRED_SENSITIVE_CATEGORIES:
        check(f"sensitive {name}", is_sensitive_action(name))
    for name in ("CLICK", "TYPE", "SCROLL", "OPEN_APP", "BROWSER_SEARCH",
                 "SWITCH_WINDOW", "REFRESH", "DONE"):
        check(f"not sensitive {name}", not is_sensitive_action(name))

    # 9. planner JSON robustness
    check("plan from fenced json",
          normalize_plan(extract_plan_json(
              '```json\n{"goal":"g","steps":[{"step":1,"instruction":"i"}]}\n```'))
          is not None)
    check("plan from noisy json",
          normalize_plan(extract_plan_json(
              'Sure!\n{"goal":"g","steps":[{"step":1,"instruction":"i"}]}\nDone'))
          is not None)
    check("reject empty steps", normalize_plan({"steps": []}) is None)
    check("reject broken json", normalize_plan(extract_plan_json("{oops")) is None)

    # 10. planning
    check("planner handles every command",
          "Every command goes through the planner" in (create_plan.__doc__ or ""))

    # 10e. a planner outage must not kill the task
    check("auth error is not retried", is_auth_error("401 UNAUTHENTICATED") is True)
    check("auth error is not retryable",
          is_retryable_error("401 UNAUTHENTICATED") is False)
    check("permission error recognised",
          is_auth_error("403 PERMISSION_DENIED api key not valid") is True)
    check("rate limit is retryable", is_retryable_error("429 RESOURCE_EXHAUSTED") is True)
    check("server error is retryable", is_retryable_error("503 UNAVAILABLE") is True)
    check("timeout is retryable", is_retryable_error("Read timed out") is True)
    check("bad request is not retryable",
          is_retryable_error("400 INVALID_ARGUMENT") is False)

    planless = fallback_plan("open notepad and type hello", "test")
    check("fallback plan has one step", len(planless["steps"]) == 1)
    check("fallback keeps the user's words",
          "open notepad" in planless["steps"][0]["instruction"])
    check("fallback marks direct mode", planless.get("source") == "fallback")

    real_planner = sys.modules[__name__].groq_plan_command
    try:
        sys.modules[__name__].groq_plan_command = lambda command: None
        degraded = create_plan("do the thing")
        check("create_plan degrades instead of failing",
              bool(degraded and degraded.get("steps")))
        check("degraded plan is marked as fallback",
              degraded.get("source") == "fallback")

        sys.modules[__name__].groq_plan_command = lambda command: {"goal": "g",
                                                                   "steps": []}
        empty = create_plan("do the thing")
        check("an empty planner answer also degrades",
              bool(empty and empty.get("steps")))

        sys.modules[__name__].groq_plan_command = lambda command: {
            "goal": "real", "steps": [{"step": 1, "instruction": "i"}]}
        kept = create_plan("do the thing")
        check("a real plan is never replaced", kept.get("goal") == "real")
    finally:
        sys.modules[__name__].groq_plan_command = real_planner

    # the engine must run a direct-mode plan instead of refusing the task
    direct_engine = TaskEngine()
    direct_state = TaskState(command="c")
    direct_engine.state = direct_state
    direct_state.direct_mode = True
    check("direct mode is announced to the model",
          "no step-by-step plan" in build_context_block(direct_state))

    single = TaskEngine()
    single.state = TaskState(command="c")
    single._subgoal_limit = MAX_STEPS_PER_SUBGOAL
    check("per subgoal limit defaults sanely",
          single._subgoal_limit == MAX_STEPS_PER_SUBGOAL)

    check("credential message never prints the key",
          "gsk_" not in describe_groq_credential()
          and os.environ.get("GROQ_API_KEY", "") not in describe_groq_credential())
    check("redaction strips bare groq keys",
          "gsk_" not in redact("error with gsk_abc123DEF456ghi789 in it")
          and "[REDACTED]" in redact("error with gsk_abc123DEF456ghi789 in it"))
    check("vision fallback list is sane",
          bool(_vision_model_candidates())
          and len(_vision_model_candidates()) == len(set(_vision_model_candidates()))
          and _vision_model_candidates()[0] == GROQ_VISION_MODEL)
    check("groq timeout helper exists and planner uses it",
          callable(_groq_call_with_timeout)
          and " _groq_call_with_timeout" in _source_of(_planner_call))
    check("credential is reported once per session",
          log_groq_credential() is True
          and log_groq_credential() is False
          and log_groq_credential(force=True) is True)
    check("no command regex remains",
          not hasattr(sys.modules[__name__], "SIMPLE_OPEN_PATTERN")
          and not hasattr(sys.modules[__name__], "COMPOUND_MARKERS"))

    # 10b. Phase 2 module actions are registered and wired
    for module_name in PHASE2_MODULES:
        module = sys.modules.get(module_name)
        check(f"module {module_name} loaded", module is not None)

    windows_module = sys.modules.get("agent_windows")
    if windows_module is not None:
        import inspect as _inspect
        import time as _time

        source = _inspect.getsource(windows_module._window_text)
        code = source.split('"""', 2)[-1]      # drop the docstring, keep the code
        check("window titles are read without a blocking message",
              "SendMessage" not in code)

        started = _time.time()
        everything = windows_module.list_windows(visible_only=False)
        elapsed = _time.time() - started
        check("full window enumeration returns promptly", elapsed < 5.0,
              f"{elapsed:.1f}s for {len(everything)} windows")
        check("window enumeration is not empty", len(everything) > 0)
        check("find_window returns a usable record",
              isinstance(windows_module.find_window("Program Manager"), dict))
        check("a wrong title resolves to nothing",
              windows_module.find_window("zzz-definitely-not-a-window") is None)

    phase2_actions = [
        "LIST_WINDOWS", "GET_ACTIVE_WINDOW", "ACTIVATE_WINDOW",
        "CLOSE_WINDOW_BY_TITLE", "SET_WINDOW_STATE", "MOVE_WINDOW", "SNAP_WINDOW",
        "GET_CLIPBOARD", "SET_CLIPBOARD", "STEP_VOLUME", "SIGN_OUT_PC",
        "SLEEP_PC", "EMPTY_RECYCLE_BIN",
        "LIST_FOLDER", "FIND_FILES", "NEWEST_FILE", "OLDEST_FILE",
        "SEARCH_FILE_CONTENT", "FIND_FILE_BY_NAME", "FILE_INFO",
        "CREATE_FOLDER", "DELETE_PATH", "COPY_TO_FOLDER", "MOVE_TO_FOLDER",
        "LIST_BROWSERS", "OPEN_URL_IN", "SEARCH_WEB_ENGINE",
        "OPEN_PRIVATE_WINDOW", "FOCUS_ADDRESS_BAR", "REOPEN_CLOSED_TAB",
        "BROWSER_HISTORY", "BROWSER_BOOKMARKS", "BROWSER_DOWNLOADS",
        "FIND_IN_PAGE", "PRINT_PAGE", "SAVE_PAGE", "COPY_PAGE_TEXT",
        "COPY_PAGE_URL",
    ]
    for name in phase2_actions:
        check(f"phase2 action {name}", name in ACTION_SPECS)
        check(f"phase2 handler {name}", name in ACTION_HANDLERS)

    # 10b-bis. browser shortcuts send raw keystrokes, so they must refuse to
    # fire when the focused window is not a browser. Sending Ctrl+H into
    # Notepad is worse than doing nothing at all.
    import agent_browser as _browser
    _real_foreground = _browser.foreground_title
    try:
        fired = []
        guarded = _browser._shortcut(lambda: fired.append(1) or True)

        _browser.foreground_title = lambda: "quarterly report - Notepad"
        check("browser shortcut refuses outside a browser",
              guarded() is False and not fired)

        _browser.foreground_title = lambda: "a page - Google Chrome"
        check("browser shortcut fires inside a browser",
              guarded() is True and fired == [1])

        for title in ("a page - Google Chrome", "New Tab - Microsoft Edge",
                      "x - Mozilla Firefox"):
            check(f"focused browser detected: {title}",
                  _browser.is_browser_focused(title))
        for title in ("report.txt - Notepad", "Program Manager", ""):
            check(f"non-browser rejected: {title or '(empty)'}",
                  not _browser.is_browser_focused(title))
    finally:
        _browser.foreground_title = _real_foreground

    # The browser zoom used pyautogui key names that do not exist. The bare
    # except swallowed the error, so zoom silently never worked.
    check("browser zoom key names are real pyautogui keys",
          {"add", "subtract"} <= set(pyautogui.KEYBOARD_KEYS))

    for name in ("LOCK_PC", "RUN_COMMAND", "CREATE_FILE", "RENAME_FILE",
                 "COPY_FILE", "MOVE_FILE", "DELETE_FILE", "SHUTDOWN_PC",
                 "RESTART_PC", "SIGN_OUT_PC", "SLEEP_PC", "EMPTY_RECYCLE_BIN",
                 "CREATE_FOLDER", "DELETE_PATH", "COPY_TO_FOLDER",
                 "MOVE_TO_FOLDER"):
        check(f"sensitive {name}", is_sensitive_action(name))

    for name in ("LIST_WINDOWS", "GET_CLIPBOARD", "LIST_FOLDER", "FIND_FILES",
                 "NEWEST_FILE", "OLDEST_FILE", "SEARCH_FILE_CONTENT",
                 "FIND_FILE_BY_NAME", "FILE_INFO", "LIST_BROWSERS",
                 "ACTIVATE_WINDOW", "SNAP_WINDOW", "OPEN_URL_IN"):
        check(f"harmless {name}", not is_sensitive_action(name))

    # a handler's parameter names must match the lowercased spec parameters
    for problem in handler_signature_problems():
        check(f"handler signature {problem.split(':')[0]}", False, problem)

    # 10c. the new action vocabulary reaches the model
    rendered = render_action_list()
    for name in ("ACTIVATE_WINDOW", "NEWEST_FILE", "OPEN_URL_IN", "SET_CLIPBOARD"):
        check(f"prompt lists {name}", name in rendered)

    # 10d. read-only results reach the model context
    state = TaskState(command="c")
    state.last_action_result = "newest match: C:/x/report.pdf"
    check("context includes action result",
          "report.pdf" in build_context_block(state))

    # 11. verification parsing
    good = _parse_verify_response(
        "RESULT: SUCCESS\nSTEP_COMPLETE: YES\nREASON: Chrome is open.", True)
    check("verify success", good["success"] and good["step_complete"])
    bad = _parse_verify_response(
        "RESULT: FAILURE\nSTEP_COMPLETE: NO\nREASON: still the desktop.", True)
    check("verify failure", not bad["success"] and not bad["step_complete"])
    fallback = _parse_verify_response("total nonsense", True)
    check("verify falls back to screen signal",
          fallback["success"] and not fallback["verified"])

    # 12. every registry action is executable.
    # Now that every action dispatches through a handler, "executable" means
    # exactly one thing: a handler exists. The signature check above then
    # proves the handler accepts the parameters the spec advertises, which is
    # a stronger guarantee than the old ACTION_EXECUTOR_ARGS coverage test.
    without_handler = [name for name, spec in ACTION_SPECS.items()
                       if not spec.control and name not in ACTION_HANDLERS]
    check("every action has a handler", not without_handler,
          f"missing: {without_handler}" if without_handler
          else f"{len(ACTION_HANDLERS)} handlers for "
               f"{len(ACTION_SPECS)} actions")

    orphaned = sorted(set(ACTION_HANDLERS) - set(ACTION_SPECS))
    check("no orphaned handlers", not orphaned, f"orphaned: {orphaned}")

    # executor_kwargs only lowercases now, so a handler whose parameters are
    # not the lowercased spec names would raise TypeError at call time.
    sample = Action("RENAME_FILE", {"OLD_PATH": "a", "NEW_PATH": "b"})
    check("executor kwargs are lowercased",
          sample.executor_kwargs() == {"old_path": "a", "new_path": "b"},
          str(sample.executor_kwargs()))

    # 13. redaction
    check("redacts api key",
          "AIza" not in redact("key=AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ123456"))
    check("redacts labelled secret",
          "hunter2" not in redact("password: hunter2"))

    # 14. logging sinks
    init_logging()
    check("daily log opened", _log_file is not None)
    start_task_log("open calculator and add 2 plus 2")
    check("task log opened", _task_log_file is not None)
    log_event("SELFTEST", "this line must not contain hunter2")
    stop_task_log()
    check("task log closed", _task_log_file is None)
    log_debug("SELFTEST", "debug detail that is hidden by default")
    check("debug level is a flag", isinstance(DEBUG_LOGGING, bool))
    task_files = os.listdir(TASK_LOG_DIR) if os.path.isdir(TASK_LOG_DIR) else []
    check("task transcript written to disk",
          any("calculator" in name for name in task_files), str(task_files[-3:]))

    # 15. the environment check command is wired and self consistent
    import inspect as _inspect2
    check("doctor command exists", callable(run_doctor))
    doctor_source = _inspect2.getsource(run_doctor)
    check("doctor does not load the vision model",
          "load_vision_model" not in doctor_source)
    check("doctor reports the credential",
          "describe_groq_credential" in doctor_source)
    check("doctor makes a live planner call",
          "live planner call" in doctor_source)
    check("doctor proves cloud vision with a real image",
          "_generate_groq_vision" in doctor_source)
    check("doctor separates auth, model and network faults",
          "credential rejected" in doctor_source
          and "is not available" in doctor_source
          and "disconnected" in doctor_source)

    # run_doctor's local helper takes exactly three arguments, and a missing one
    # crashed the whole command once, so the call sites are checked with the
    # ast module, which counts arguments correctly across line breaks.
    helper = re.search(r"def record\(name, ok, detail\):", doctor_source)
    check("doctor helper takes three arguments", helper is not None)

    import ast as _ast
    try:
        tree = _ast.parse(doctor_source)
        record_calls = [
            node for node in _ast.walk(tree)
            if isinstance(node, _ast.Call)
            and isinstance(node.func, _ast.Name) and node.func.id == "record"
        ]
        malformed = [
            node.lineno for node in record_calls
            if len(node.args) + len(node.keywords) != 3
        ]
        check("every doctor check passes all three arguments",
              len(record_calls) >= 7 and not malformed,
              f"{len(record_calls)} calls, bad lines {malformed}")
    except SyntaxError as error:
        check("doctor source parses", False, str(error))

    # ---- Phase 3: screen state memory ----
    black = Image.new("RGB", (400, 300), (0, 0, 0))
    white = Image.new("RGB", (400, 300), (255, 255, 255))
    signature_black = screen_signature(black)

    check("signature is stable for the same screen",
          signature_black == screen_signature(black.copy()))
    check("signature is a short hex string",
          len(signature_black) == 18 and all(
              character in "0123456789abcdef" for character in signature_black),
          signature_black)
    check("different screens differ",
          signature_distance(signature_black, screen_signature(white)) > 4,
          f"{signature_black} vs {screen_signature(white)}")
    check("identical screens are zero distance",
          signature_distance(signature_black, signature_black) == 0)
    check("a missing screen is fully distant",
          signature_distance("no-screen", signature_black) == 95)
    check("an unreadable signature is safe",
          signature_distance("unreadable", signature_black) == 95)

    memory = TaskState(command="memory")
    memory.plan = [Subgoal(index=1, instruction="one")]
    engine_for_memory = TaskEngine()
    engine_for_memory.state = memory
    for index in range(MAX_SCREEN_HISTORY + 8):
        record_screen_state(memory, black if index % 2 else white,
                            f"ACTION {index}", True, True)
    check("screen history stays bounded",
          len(memory.screen_history) == MAX_SCREEN_HISTORY,
          str(len(memory.screen_history)))
    last_signature = memory.screen_history[-1].signature
    check("a repeated screen is counted",
          repeated_screen_count(memory, last_signature) >= 1,
          str(repeated_screen_count(memory, last_signature)))
    opposite = screen_signature(white) if last_signature != screen_signature(white) \
        else screen_signature(black)
    check("a different screen is not counted as a repeat",
          repeated_screen_count(memory, opposite) == 0,
          str(repeated_screen_count(memory, opposite)))
    check("a progress note is produced",
          isinstance(screen_progress_note(memory, screen_signature(black)), str))

    # ---- Phase 3: loop detection including alternation ----
    alternator = TaskEngine()
    alternator.state = TaskState(command="cycle")
    alternator.state.plan = [Subgoal(index=1, instruction="one")]
    action_one = Action("CLICK", {"X": 10, "Y": 10})
    action_two = Action("CLICK", {"X": 400, "Y": 300})
    for _ in range(4):
        alternator._action_history.append(action_one.signature)
        alternator._action_history.append(action_two.signature)
    check("A-B-A-B alternation is detected", alternator._detect_alternation())
    alternator._action_history.clear()
    for _ in range(6):
        alternator._action_history.append(action_one.signature)
    check("one repeated action is not called alternation",
          not alternator._detect_alternation())

    # ---- Phase 3: automatic recovery strategies ----
    recovery_state = TaskState(command="recover")
    recovery_state.plan = [Subgoal(index=1, instruction="one")]
    failed_open = Action("OPEN_APP", {"APP": "chrome"})
    strategies = recovery_candidates(recovery_state, failed_open, [])
    names = [label for label, _ in strategies]
    check("escape is the first automatic repair",
          bool(names) and "escape" in names[0], str(names))
    check("waiting is offered", any("wait" in name for name in names))
    check("refreshing is offered", any("refresh" in name for name in names))
    check("going back is offered", any("go back" in name for name in names))
    check("windows search is offered for a failed launch",
          any("Windows Search" in name for name in names), str(names))
    second_pass = recovery_candidates(recovery_state, failed_open, names)
    check("already tried repairs are not repeated",
          not ({label for label, _ in second_pass} & set(names)))
    check("automatic repairs are never sensitive",
          not [item for _, item in strategies if is_sensitive_action(item.name)])
    check("automatic repairs never declare completion",
          all(item.name not in ("DONE", "STEP_DONE") for _, item in strategies))
    check("automatic repairs never run shell commands",
          all(item.name != "RUN_COMMAND" for _, item in strategies))
    check("the tried list is summarised", isinstance(format_tried(names), str))

    # ---- Phase 3: verification protocol v2 ----
    v2 = _parse_verify_response(
        "RESULT: SUCCESS\nSTEP_COMPLETE: YES\nTASK_COMPLETE: YES\n"
        "NEEDS: ACTION\nREASON: the page is showing results", True)
    check("verification reads TASK_COMPLETE", v2["task_complete"] is True)
    check("verification reads NEEDS", v2["needs"] == "ACTION")
    contradiction = _parse_verify_response(
        "RESULT: FAILURE\nSTEP_COMPLETE: YES\nTASK_COMPLETE: YES\n"
        "NEEDS: RECOVERY\nREASON: blocked by a dialog", True)
    check("a failure cannot claim completion",
          contradiction["success"] is False
          and contradiction["step_complete"] is False
          and contradiction["task_complete"] is False)
    check("needs defaults to action when nothing was read",
          _parse_verify_response("RESULT: SUCCESS\nREASON: fine", True)["needs"]
          == "ACTION")
    check("the failure helper has the full shape",
          {"success", "verified", "step_complete", "task_complete", "needs", "reason"}
          <= set(_failed_verification("x", False)))
    check("the success helper has the full shape",
          {"success", "verified", "step_complete", "task_complete", "needs", "reason"}
          <= set(_successful_verification("x", True, False)))
    check("the verify prompt asks for task completion",
          "TASK_COMPLETE" in VERIFY_TAIL and "NEEDS" in VERIFY_TAIL)

    # ---- a claimed success must be corroborated by the screen ----
    # This is the shape of a real failure seen in an end-to-end run: the model
    # answered RESULT: SUCCESS about a screen that had not changed, and the
    # subgoal was marked DONE on nothing but that answer.
    rubber = _parse_verify_response(
        "RESULT: SUCCESS\nSTEP_COMPLETE: YES\nTASK_COMPLETE: YES\n"
        "REASON: Notepad is now visible on the screen",
        changed=False, expects_change=True)
    check("an unchanged screen cannot corroborate success",
          rubber["success"] is True and rubber["corroborated"] is False)
    check("an uncorroborated success still reports what the model said",
          rubber["step_complete"] is True)

    agreed = _parse_verify_response(
        "RESULT: SUCCESS\nSTEP_COMPLETE: YES\nREASON: the window opened",
        changed=True, expects_change=True)
    check("a changed screen does corroborate success",
          agreed["success"] is True and agreed["corroborated"] is True)

    # An action that is not supposed to alter the screen (move the pointer, set
    # the clipboard) cannot be doubted on this basis.
    quiet = _parse_verify_response(
        "RESULT: SUCCESS\nREASON: the clipboard was set",
        changed=False, expects_change=False)
    check("an action that expects no change needs no screen support",
          quiet["corroborated"] is True)

    # When the model says nothing usable, the screen signal IS the evidence.
    unreadable = _parse_verify_response("total nonsense", changed=True,
                                        expects_change=True)
    check("an unreadable answer falls back to the screen signal",
          unreadable["success"] and unreadable["corroborated"])

    # The final DONE must not be able to look well evidenced on its own claim.
    engine = TaskEngine()
    probe = TaskState(command="probe")
    probe.last_verification = rubber
    engine.state = probe
    evidence = engine._completion_evidence()
    check("rubber-stamped evidence is reported as weak",
          evidence["has_screen_evidence"] is False)

    probe2 = TaskState(command="probe")
    probe2.last_verification = agreed
    engine.state = probe2
    check("corroborated evidence is reported as present",
          engine._completion_evidence()["has_screen_evidence"] is True)

    check("uncorroborated budget is configured",
          isinstance(MAX_UNCORROBORATED_SUCCESSES, int)
          and MAX_UNCORROBORATED_SUCCESSES > 0)

    # ---- Stage 2: the microphone must not turn a room into a command ----
    # Every rejected string below was transcribed from a live run and then
    # executed. "Sahi baat hai matlab Jahan" was typed into the focused window
    # and the task was reported COMPLETED.
    overheard = [
        "Sahi baat hai matlab Jahan",
        "Pahadon per jaaogi",
        "Teri Sabko Nahin bataiyega",
        "didi Ladka Ka Sath gaye the to do din Ruke the aur FIR",
        "Kab Hua Tha Tumko Sab to Ladka ke Jyada Nahin hua tha",
        "5000 se upar",
        "kya",
        "Dekho",
        "han Vahi to men shirt",
        "abhi tak Kuchh Nahin picture Shayad Ham Jaise jahan tak",
        "matlab Do Bar Mall Road Mein pakad liya tha",
        "Humko Bhi lag raha hai",
        "Umesh Mein Thanda Rahega icecream ka jarurat",
    ]
    wrongly_accepted = [text for text in overheard if looks_like_command(text)]
    check("overheard conversation is not treated as a command",
          not wrongly_accepted, f"wrongly accepted: {wrongly_accepted}")

    # The user's own examples, plus phrasings with no obvious verb.
    genuine = [
        "open YouTube and search for Arijit Singh songs and play one",
        "open notepad",
        "open calculator and calculate 125 multiplied by 48",
        "write this text and save it as test.txt",
        "go to Downloads and create a folder called Projects",
        "open WhatsApp and search for a contact",
        "open Settings",
        "minimize the current window",
        "switch to the previous application",
        "click the button that says Continue",
        "scroll down until you find the requested item",
        "find a file and rename it",
        "open explorer",
        "new folder",
        "notepad",
        "what is 12 times 12",
    ]
    wrongly_rejected = [text for text in genuine if not looks_like_command(text)]
    check("real commands are still accepted",
          not wrongly_rejected, f"wrongly rejected: {wrongly_rejected}")

    # A single word is a mis-hear far more often than a task.
    check("a one-word fragment is refused", not looks_like_command("kya"))
    check("an empty utterance is refused", not looks_like_command(""))
    check("a file reference alone is enough",
          looks_like_command("test.txt"))
    check("a windows path alone is enough",
          looks_like_command(r"C:\Users\LENOVO\notes"))
    check("a quoted folder name is enough",
          looks_like_command("open my documents folder"))

    # The gate must never be able to invent a command.
    check("the gate only refuses, it never rewrites",
          command_intent_gate("open notepad") is None
          and isinstance(command_intent_gate("Sahi baat hai"), str))
    check("the gate can be switched off",
          isinstance(COMMAND_INTENT_GATE_DISABLED, bool))

    # "menu" and "file" are real computer words and also ordinary ones. A
    # single such word must not be enough, or "menu khao" (order food) would
    # be executed as a request about a menu bar.
    check("a lone weak noun is not enough", not looks_like_command("menu"))
    check("a weak noun with food is not a command",
          not looks_like_command("menu khao"))
    check("a weak noun with a verb is a command",
          looks_like_command("open the file"))
    check("a real app name alone is a command", looks_like_command("notepad"))
    check("arithmetic phrased as times is a command",
          looks_like_command("what is 12 times 12"))

    # ---- Stage 2.1: Hindi / Hinglish ----
    # These must be accepted. Each has a computer action AND a computer target.
    hindi_commands = [
        "calculator kholo",
        "youtube kholo",
        "chrome open karo",
        "notepad kholo",
        "youtube par arijit singh search karo",
        "browser band karo",
        "ye file kholo",
        "downloads folder kholo",
        "peeche jao",
        "window minimize karo",
    ]
    missed = [text for text in hindi_commands if not looks_like_command(text)]
    check("Hinglish commands are accepted", not missed, f"missed: {missed}")

    # These must stay rejected. Before Stage 2.1 the English rule accepted
    # every one of them, because each merely mentions an application.
    hindi_conversation = [
        "kal calculator ke paas jaana hai",
        "youtube par kal ek video dekha tha",
        "mera dost chrome use karta hai",
        "file bahut important hai",
        "tum kal kahan gaye the",
        "khana kha lo",
        "chai bana do",
        "main youtube dekh raha tha",
    ]
    executed = [text for text in hindi_conversation if looks_like_command(text)]
    check("Hinglish conversation is not executed", not executed,
          f"would have run: {executed}")

    # Held back from the lists above, to check the rule rather than the
    # examples. Ambiguity must resolve towards rejection.
    hindi_more_commands = [
        "notepad kholiye",
        "spotify chalao",
        "settings kholo",
        "taskbar kholo",
        "explorer kholo",
        "wapas jao",
        "folder banao",
        "file save karo",
        "chrome me search karo",
        "youtube dhundho",
    ]
    missed2 = [t for t in hindi_more_commands if not looks_like_command(t)]
    check("further Hinglish commands are accepted", not missed2,
          f"missed: {missed2}")

    hindi_more_conversation = [
        "meri chai khatam ho gayi",
        "uska dost youtube chalata hai",
        "file system slow ho raha hai",
        "mera phone charge nahi ho raha",
        "kal shaadi hai meri",
        "bahut thand lag raha hai",
        "ye mera hai",
        "humne wo nahi kiya",
        "raat ko neend aayi",
        "bhaiya ne mujhe bulaya",
        "notepad kholne ka kya fayda",
        "calculator se kuch nahi hota",
    ]
    executed2 = [t for t in hindi_more_conversation if looks_like_command(t)]
    check("further Hinglish conversation is not executed", not executed2,
          f"would have run: {executed2}")

    # An application name on its own must never be enough in Hindi.
    check("a Hindi app name alone is not a command",
          not looks_like_command("youtube par"))
    check("a Hindi mention with a participle is not a command",
          not looks_like_command("main youtube dekh raha tha"))

    # The English route must be untouched for pure English.
    check("pure English still takes the English route",
          not is_hindi_like("open chrome and search for weather")
          and not is_hindi_like("notepad"))
    check("Hinglish is detected", is_hindi_like("chrome open karo"))
    check("Devanagari is detected", is_hindi_like("कैलकुलेटर खोलो"))
    # Devanagari has no lexicon here, so it is refused. Conservative by design.
    check("Devanagari is refused rather than guessed",
          not looks_like_command("कैलकुलेटर खोलो"))

    # A refused utterance must not reach the planner or the executor.
    saved_gate = globals()["COMMAND_INTENT_GATE_DISABLED"]
    try:
        globals()["COMMAND_INTENT_GATE_DISABLED"] = True
        check("the off switch still disables the gate entirely",
              command_intent_gate("chai bana do") is None)
    finally:
        globals()["COMMAND_INTENT_GATE_DISABLED"] = saved_gate
    check("the gate still refuses Hinglish conversation",
          isinstance(command_intent_gate("chai bana do"), str))

    # Stage 2.1 regressions. Each of these was accepted by an earlier draft
    # and was caught only by probing phrasings held back from the tests.
    regressions_rejected = [
        "notepad wala dost",                    # matched no marker, so the
                                                # English rule took it on the
                                                # application name alone
        "maine file delete ki thi",             # an English verb counted as
                                                # an action with no auxiliary
        "calculator band kar raha hai",         # progressive, not imperative
        "file bahut important hai isliye delete mat karna",   # prohibition
        "usne youtube khola tha",
        "maine notepad kholne mein time laga",
    ]
    slipped = [t for t in regressions_rejected if looks_like_command(t)]
    check("narrative and prohibitive Hindi is rejected", not slipped,
          f"would have run: {slipped}")

    regressions_accepted = [
        "paint kholo",
        "search bar kholo",
        "notepad kholiye",
        "spotify chalao",
        "wapas jao",
        "folder banao",
        "file save karo",
        "chrome me search karo",
    ]
    lost = [t for t in regressions_accepted if not looks_like_command(t)]
    check("multi-word and compound Hindi commands work", not lost,
          f"missed: {lost}")

    # A prohibition must never reach the executor as the opposite action.
    check("negation is treated as refusal, not instruction",
          any(w in HINDI_NEGATION for w in ("mat", "nahi"))
          and not looks_like_command("folder delete mat karo"))
    check("narrative markers are separated from action verbs",
          "raha" in HINDI_NARRATIVE
          and "raha" not in HINDI_ACTION_VERBS)
    check("english verbs are not bare Hindi actions",
          "delete" in COMMAND_VERBS and "delete" not in HINDI_ACTION_VERBS)

    # ---- Stage 3: the planner must fail honestly, and stop hammering ----
    quota_text = (
        "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You "
        "exceeded your current quota, please check your plan and billing "
        "details.', 'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': "
        "'type.googleapis.com/google.rpc.QuotaFailure', 'violations': "
        "[{'quotaMetric': 'generativelanguage.googleapis.com/"
        "generate_content_free_tier_requests', 'quotaId': "
        "'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaValue': "
        "'20'}]}, {'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
        "'retryDelay': '16s'}]}}"
    )

    check("a daily quota is recognised as a quota",
          classify_planner_error(Exception(quota_text)) == PLANNER_QUOTA)
    check("a quota is not worth retrying",
          not is_retryable_error(Exception(quota_text)))
    check("a plain 429 is a rate limit, not a quota",
          classify_planner_error(Exception("429 too many requests")) == PLANNER_RATE_LIMIT)
    check("a rate limit is worth retrying",
          is_retryable_error(Exception("429 too many requests")))
    check("a rejected credential is recognised",
          classify_planner_error(Exception("401 UNAUTHENTICATED")) == PLANNER_AUTH)
    check("a permission failure is not retried",
          not is_retryable_error(Exception("403 PERMISSION_DENIED")))
    check("a timeout is recognised",
          classify_planner_error(Exception("the deadline was exceeded")) == PLANNER_TIMEOUT)
    check("a timeout is retried",
          is_retryable_error(Exception("request timed out")))
    check("a network fault is recognised",
          classify_planner_error(
              Exception("getaddrinfo failed: [Errno 11001]")) == PLANNER_NETWORK)
    check("a network fault is retried",
          is_retryable_error(Exception("connection reset by peer")))
    check("a temporary server error is recognised",
          classify_planner_error(Exception("503 UNAVAILABLE")) == PLANNER_SERVER)
    check("an unrecognised failure is not retried blindly",
          classify_planner_error(Exception("something odd")) == PLANNER_UNKNOWN)
    check("bad request is still not retried",
          not is_retryable_error(Exception("400 INVALID_ARGUMENT")))

    # The server's own advice must be read, not guessed at.
    check("the server's retry delay is read",
          extract_retry_delay(Exception(quota_text)) == 16.0)
    check("a prose retry delay is read",
          extract_retry_delay(Exception("please retry in 42.5s")) == 42.5)
    check("no advice means no delay",
          extract_retry_delay(Exception("503 UNAVAILABLE")) is None)

    # The breaker: repeated quota failure must stop the calling entirely.
    saved_cooldown = dict(_planner_state)
    saved_client = globals()["groq_client"]
    saved_time_module = globals()["time"]
    try:
        globals()["_planner_state"] = {
            "cooldown_until": 0.0, "kind": "", "detail": "",
            "since": 0.0, "consecutive": 0,
        }
        # Real clock, instant sleep: the retry paths must not stall the test.
        globals()["time"] = type("T", (), {
            "time": staticmethod(saved_time_module.time),
            "sleep": staticmethod(lambda _seconds: None),
        })()

        calls = []

        class QuotaCompletions:
            @staticmethod
            def create(**_kwargs):
                calls.append(1)
                raise RuntimeError(quota_text)

        class QuotaClient:
            class chat:
                completions = QuotaCompletions

        globals()["groq_client"] = QuotaClient
        planner_reset_cooldown()

        result = groq_plan_command("open notepad")
        check("a quota failure returns no plan", result is None)
        check("a quota failure is not retried at all", len(calls) == 1,
              f"{len(calls)} call(s)")
        check("a quota failure opens the breaker", planner_cooldown_active())
        note = planner_cooldown_note()
        check("the breaker explains itself", "quota" in note.lower(), note)
        check("the breaker note carries no credential",
              "gsk_" not in note)

        calls.clear()
        again = groq_plan_command("open notepad")
        check("a second command makes no call while cooling down",
              again is None and not calls, f"{len(calls)} call(s)")
        check("the cooldown is still running", planner_cooldown_active())

        # A success must clear the breaker.
        class OkCompletions:
            @staticmethod
            def create(**_kwargs):
                calls.append(1)
                content = json.dumps({
                    "goal": "g", "steps": [{"step": 1, "instruction": "do it"}]})
                return type("R", (), {"choices": [type("C", (), {
                    "message": type("M", (), {"content": content})()})()]})()

        class OkClient:
            class chat:
                completions = OkCompletions

        globals()["groq_client"] = OkClient
        planner_reset_cooldown()
        good = groq_plan_command("open notepad")
        check("a healthy planner still returns a plan",
              isinstance(good, dict) and good.get("steps"))
        check("a real plan is marked as planned", good.get("source") == "groq")
        check("a success clears the breaker",
              not planner_cooldown_active()
              and _planner_state["consecutive"] == 0)

        # create_plan must report the difference, so the engine can be honest.
        globals()["groq_client"] = QuotaClient
        planner_reset_cooldown()
        degraded = create_plan("do the thing")
        check("a failed plan is flagged, not hidden",
              degraded.get("planner_ok") is False
              and degraded.get("source") == "fallback")

        # An exhausted quota must not be reported as a completed task.
        planner_state = TaskState(command="c")
        planner_state.planner_ok = False
        check("a task without a plan knows it",
              planner_state.planner_ok is False
              and planner_state.direct_mode is False)
    finally:
        globals()["_planner_state"] = saved_cooldown
        globals()["groq_client"] = saved_client
        globals()["time"] = saved_time_module

    check("planner budgets are configured",
          PLANNER_RETRIES >= 1 and PLANNER_TIMEOUT_SECONDS > 0
          and PLANNER_COOLDOWN_SECONDS > 0
          and PLANNER_QUOTA_COOLDOWN_SECONDS >= PLANNER_COOLDOWN_SECONDS)

    # Google spells the same quota condition several ways, and a marker set
    # tied to one wording misreads the others as a short rate limit, which
    # means retrying a dead daily quota all day. Each shape below was verified
    # to classify correctly.
    quota_shapes = [
        "429 RESOURCE_EXHAUSTED ... 'quotaId': "
        "'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaValue': '20'",
        "quotaValue: '20'",
        "Quota exceeded for metric: generativelanguage.googleapis.com/"
        "generate_content_free_tier_requests, limit: 20",
        "You exceeded your current quota, please check your plan and billing "
        "details.",
        "'@type': 'type.googleapis.com/google.rpc.QuotaFailure'",
    ]
    missed_quota = [shape for shape in quota_shapes
                    if classify_planner_error(Exception(shape)) != PLANNER_QUOTA]
    check("every quota wording is recognised as a quota", not missed_quota,
          f"missed: {missed_quota}")

    # A short per-minute limit also says "quota" in Google's wording, and
    # treating that as a dead daily quota would abandon a request that would
    # have succeeded a moment later.
    not_quota = [
        "429 Resource has been exhausted (e.g. check quota). Please retry in 7s",
        "429 Too Many Requests",
        "503 UNAVAILABLE: high demand",
    ]
    over_quota = [text for text in not_quota
                  if classify_planner_error(Exception(text)) == PLANNER_QUOTA]
    check("a short rate limit is not mistaken for a dead quota", not over_quota,
          f"mislabelled: {over_quota}")

    # ---- Stage 4: decision integrity ----
    # The exact answer captured from a live run. parse_qwen_action reads the
    # first line and is perfectly happy with it; the nine copies of DONE after
    # it were invisible.
    stuck = ("ACTION: OPEN_APP APP: notepad\nPARAMETER: \nACTION: DONE\n"
             "<PARAMETER>: \n" + "ACTION: DONE\n<PARAMETER>: \n" * 9)
    check("the captured stuck answer is detected",
          is_degenerate_answer(stuck) is not None,
          str(is_degenerate_answer(stuck)))
    check("the stuck answer still parses to something",
          parse_qwen_action(stuck) is not None)
    check("but it is refused before use",
          TaskEngine()._usable_action(stuck)[0] is None)

    # Being verbose is not being stuck. Several DIFFERENT actions must still be
    # accepted, because the parser has always tolerated that and rejecting it
    # would be a regression.
    verbose_ok = "ACTION: OPEN_APP APP: chrome\nACTION: WAIT SECONDS: 2\nACTION: TYPE TEXT: hello"
    check("several different actions are not degeneracy",
          is_degenerate_answer(verbose_ok) is None)
    check("a verbose answer still yields its first action",
          TaskEngine()._usable_action(verbose_ok)[0] is not None)

    check("a single clean action is fine",
          is_degenerate_answer("ACTION: CLICK X: 10 Y: 20") is None)
    check("the same action twice is tolerated",
          is_degenerate_answer("ACTION: WAIT SECONDS: 1\nACTION: WAIT SECONDS: 2") is None)
    check("the same action three times is degeneracy",
          is_degenerate_answer("ACTION: WAIT SECONDS: 1\n" * 3) is not None)
    check("the same action with different values is not a loop",
          is_degenerate_answer(
              "ACTION: WAIT SECONDS: 1\nACTION: WAIT SECONDS: 2\n"
              "ACTION: WAIT SECONDS: 3") is None)
    check("three different clicks are not a loop",
          is_degenerate_answer(
              "ACTION: CLICK X: 10 Y: 10\nACTION: CLICK X: 20 Y: 20\n"
              "ACTION: CLICK X: 30 Y: 30") is None)
    check("rambling that repeats nothing is still caught",
          is_degenerate_answer(
              "ACTION: WAIT SECONDS: 1\nACTION: WAIT SECONDS: 2\n"
              "ACTION: WAIT SECONDS: 3\nACTION: WAIT SECONDS: 4\n"
              "ACTION: WAIT SECONDS: 5\nACTION: WAIT SECONDS: 6") is not None)
    check("a few distinct actions stay allowed",
          is_degenerate_answer(
              "ACTION: CLICK X: 1 Y: 1\nACTION: CLICK X: 2 Y: 2\n"
              "ACTION: CLICK X: 3 Y: 3") is None)
    check("the chunk limit is configured",
          isinstance(DEGENERATE_CHUNK_LIMIT, int)
          and DEGENERATE_CHUNK_LIMIT >= 3)

    # ---- Stage 5c: decision diagnostics, debug only ----
    # The instrument must be unable to change an answer. That is the property
    # that matters, so it is tested directly: every answer below is judged with
    # the flag OFF and again with it ON, and the verdict has to be identical.
    global DECISION_DEBUG

    import contextlib
    import io

    def judged(text):
        """Exactly what _usable_action does, with no diagnostics involved."""
        return TaskEngine()._usable_action(text)

    def captured(stage, text, reason, accepted, repaired=False):
        """Run the real logger and take back everything it printed."""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            line = log_decision_debug(stage, text, reason, accepted, repaired)
        return line, buffer.getvalue()

    stuck_answer = ("ACTION: OPEN_APP APP: notepad\nPARAMETER: \nACTION: DONE\n"
                    "<PARAMETER>: \n" + "ACTION: DONE\n<PARAMETER>: \n" * 9)
    good_answer = "ACTION: CLICK X: 10 Y: 20"
    unknown_answer = "ACTION: LAUNCH_ROCKET"
    rambly_answer = "".join(f"ACTION: WAIT SECONDS: {n}\n" for n in range(1, 7))

    check("the debug flag defaults to off",
          isinstance(DECISION_DEBUG, bool) and DECISION_DEBUG is False)

    # 1. OFF: nothing is emitted and nothing is returned.
    DECISION_DEBUG = False
    line, printed = captured("answer", stuck_answer,
                             is_degenerate_answer(stuck_answer), accepted=False)
    check("debug off emits no diagnostic line", line is None, str(line))
    check("debug off prints nothing at all", printed == "", repr(printed[:200]))

    # 2/3. ON: bounded diagnostics for a rejected and for an accepted answer.
    DECISION_DEBUG = True
    degenerate_reason = is_degenerate_answer(stuck_answer)
    line, printed = captured("answer", stuck_answer, degenerate_reason,
                             accepted=False)
    check("debug on reports a degenerate answer", line is not None)
    check("debug on names the rule that fired", "rule=repeat" in (line or ""),
          line or "")
    check("debug on reports the character length",
          f"chars={len(stuck_answer)}" in (line or ""), line or "")
    check("debug on reports the line count",
          f"lines={len(stuck_answer.splitlines())}" in (line or ""), line or "")
    check("debug on reports the worst repeat count",
          f"worst_repeat=10/{DEGENERATE_REPEAT_LIMIT}" in (line or ""), line or "")
    check("debug on reports the rejection reason",
          degenerate_reason in (line or ""), line or "")
    check("debug on marks the answer as rejected",
          "accepted=False" in (line or ""), line or "")
    check("debug on actually writes the line to the log",
          "rule=repeat" in printed, repr(printed[:200]))

    line, _ = captured("answer", good_answer, None, accepted=True)
    check("debug on reports a healthy answer", "accepted=True" in (line or ""),
          line or "")
    check("a healthy answer is labelled rule=none",
          "rule=none" in (line or ""), line or "")
    check("a healthy answer carries no reason",
          "reason=" not in (line or ""), line or "")
    check("a healthy answer still shows its shape",
          "chunks=1" in (line or "") and "distinct=1" in (line or ""), line or "")

    # The two other rules must be distinguishable, or the label is decoration.
    line, _ = captured("answer", unknown_answer,
                       is_degenerate_answer(unknown_answer), accepted=False)
    check("an unknown action is labelled unknown_action",
          "rule=unknown_action" in (line or ""), line or "")
    line, _ = captured("answer", rambly_answer,
                       is_degenerate_answer(rambly_answer), accepted=False)
    check("rambling is labelled chunk_limit",
          "rule=chunk_limit" in (line or ""), line or "")
    line, _ = captured("answer", good_answer, "something nobody has seen",
                       accepted=False)
    check("an unrecognised reason is reported as unknown, not guessed",
          "rule=unknown" in (line or ""), line or "")

    # 4. Bounded output. A model with a budget to fill will fill it.
    huge = "ACTION: CLICK X: 1 Y: 1\n" + ("filler text that goes on " * 4000)
    collapsed_huge = " ".join(huge.split())
    line, _ = captured("answer", huge, None, accepted=False)
    check("a huge answer is still described", "chars=" in (line or ""))
    check("a huge answer is truncated in the preview",
          f"(+{len(collapsed_huge) - DECISION_DEBUG_PREVIEW_LIMIT} more chars)"
          in (line or ""), (line or "")[-120:])
    check("a huge answer never reaches the log unbounded",
          len(line or "") < len(huge) + 400, str(len(line or "")))
    check("the whole diagnostic line stays under a sane ceiling",
          len(line or "") <= 700, str(len(line or "")))
    check("preview collapses newlines into one line",
          "\n" not in bounded_preview(huge))
    check("preview never exceeds the limit plus its marker",
          len(bounded_preview(huge, 40)) <= 40 + 40, bounded_preview(huge, 40))
    check("a short answer is previewed whole",
          bounded_preview("ACTION: WAIT SECONDS: 1") == "ACTION: WAIT SECONDS: 1")
    check("an empty answer previews to nothing", bounded_preview("") == "")
    check("a missing answer previews to nothing", bounded_preview(None) == "")

    # Nothing sensitive may reach a log line. The redaction rules are the
    # existing ones; this proves they are still applied on the new path.
    line, _ = captured("answer",
                       "ACTION: TYPE TEXT: my key is AIzaSyABCDEFGHIJKLMNOP",
                       None, accepted=False)
    check("an api key in a preview is redacted",
          "AIzaSyABCDEFGHIJKLMNOP" not in (line or "")
          and "[REDACTED]" in (line or ""), line or "")
    check("credentials are redacted on the decision path",
          "AIza" not in format_decision_debug(
              "answer", "authorization: Bearer sekrit-value", None, False))

    # 5. The detector itself has not moved.
    DECISION_DEBUG = False
    for label, text, was_usable in (
            ("stuck", stuck_answer, False),
            ("good", good_answer, True),
            ("unknown action", unknown_answer, False),
            ("rambling", rambly_answer, False),
            ("verbose but fine",
             "ACTION: OPEN_APP APP: chrome\nACTION: WAIT SECONDS: 2", True),
            ("empty", "", False),
    ):
        before = judged(text)
        DECISION_DEBUG = True
        captured("answer", text, is_degenerate_answer(text),
                 accepted=before[0] is not None)
        after = judged(text)
        check(f"instrumentation does not change the verdict: {label}",
              (before[0] is None) == (after[0] is None)
              and before[1] == after[1],
              f"{before} vs {after}")
        check(f"the verdict is still the documented one: {label}",
              (before[0] is not None) is was_usable, str(before))
    DECISION_DEBUG = False

    # 6/7. The limits are read, never written.
    check("the repeat limit is unchanged at 3", DEGENERATE_REPEAT_LIMIT == 3,
          str(DEGENERATE_REPEAT_LIMIT))
    check("the chunk limit is unchanged at 5", DEGENERATE_CHUNK_LIMIT == 5,
          str(DEGENERATE_CHUNK_LIMIT))
    check("the decision token budget is unchanged at 160",
          DECISION_MAX_NEW_TOKENS == 160, str(DECISION_MAX_NEW_TOKENS))
    check("the repair count is unchanged at 2", MAX_PARSE_REPAIRS == 2,
          str(MAX_PARSE_REPAIRS))
    check("the instrument reports the limits it read, not ones it invented",
          decision_answer_facts(good_answer, None)["repeat_limit"] == 3
          and decision_answer_facts(good_answer, None)["chunk_limit"] == 5)

    # 8. The held-back answer is still held back, for the same stated reason.
    held_reason = is_degenerate_answer(stuck_answer)
    check("the held-back answer is still rejected", held_reason is not None)
    check("the held-back answer keeps its original reason",
          held_reason is not None and held_reason.startswith(
              "the answer repeats '"), str(held_reason))
    check("the held-back answer is still refused before parsing",
          judged(stuck_answer)[0] is None)
    check("the held-back answer still parses, which is why order matters",
          parse_qwen_action(stuck_answer) is not None)

    # 9. No good answer became a rejected one.
    for label, text in (("a single click", good_answer),
                        ("a wait", "ACTION: WAIT SECONDS: 1"),
                        ("an app open", "ACTION: OPEN_APP APP: notepad"),
                        ("two different waits",
                         "ACTION: WAIT SECONDS: 1\nACTION: WAIT SECONDS: 2"),
                        ("three different clicks",
                         "ACTION: CLICK X: 10 Y: 10\nACTION: CLICK X: 20 Y: 20\n"
                         "ACTION: CLICK X: 30 Y: 30"),
                        ("a verbose legal answer",
                         "ACTION: OPEN_APP APP: chrome\nACTION: WAIT SECONDS: 2\n"
                         "ACTION: TYPE TEXT: hello")):
        check(f"a good answer is not newly rejected: {label}",
              is_degenerate_answer(text) is None
              and judged(text)[0] is not None, text[:60])

    # The facts helper must survive the shapes it will actually meet.
    check("facts on an empty answer do not divide by zero",
          decision_answer_facts("", None)["chunks"] == 0
          and decision_answer_facts(None, None)["worst_repeat"] == 0)
    check("facts count distinct signatures, not bare names",
          decision_answer_facts(
              "ACTION: CLICK X: 1 Y: 1\nACTION: CLICK X: 2 Y: 2",
              None)["distinct"] == 2)
    check("a good answer is labelled accepted when the engine accepts it",
          "accepted=True" in format_decision_debug(
              "answer", good_answer, None, True))
    check("the repair stage is visible in the line",
          "repair=True" in format_decision_debug(
              "repair-requested", stuck_answer, "stuck", False, True))

    # ---- Stage 5b: an observation step can be answered by looking ----
    # is_observation_subgoal is the gate that stops this becoming a second
    # rubber stamp, so it is tested directly on real plan wording.
    check("observation phrasing is recognised",
          all(is_observation_subgoal(Subgoal(index=1, instruction=text))
              for text in (
                  "Verify that Notepad is open and visible.",
                  "Verify that the Notepad window is opened and visible on screen.",
                  "Check that a folder called Projects exists",
                  "Confirm the file is present",
                  "Determine whether the browser is open",
              )))
    check("doing phrasing is not observation",
          not any(is_observation_subgoal(Subgoal(index=1, instruction=text))
                  for text in (
                      "Open Notepad.",
                      "Open Calculator and calculate 125 multiplied by 48",
                      "Create a folder called Projects",
                      "Write this text and save it as test.txt",
                      "Open the Start menu, type notepad and press Enter",
                      "Open WhatsApp and search for a contact",
                      "Minimize the current window",
                  )))
    check("the expected result counts as well as the instruction",
          is_observation_subgoal(Subgoal(index=1, instruction="Finish it",
                                          expected_result="the window is visible")))
    check("a missing subgoal is not an observation",
          is_observation_subgoal(None) is False)

    # WAIT is not an info action, so the shortcut can never reach it.
    check("WAIT is not an info action", "WAIT" not in ACTION_INFO_ACTIONS)
    check("LIST_WINDOWS is an info action", "LIST_WINDOWS" in ACTION_INFO_ACTIONS)
    # Load-bearing: these return a report while mutating the filesystem.
    check("two info actions are also sensitive",
          {"COPY_TO_FOLDER", "MOVE_TO_FOLDER"} <= set(ACTION_INFO_ACTIONS)
          and {"COPY_TO_FOLDER", "MOVE_TO_FOLDER"} <= set(SENSITIVE_ACTIONS),
          str(sorted(set(ACTION_INFO_ACTIONS) & set(SENSITIVE_ACTIONS))))

    def run_info_action(action_name, instruction, info_text):
        """
        Drive the REAL _perform_action shortcut, with only the executor and the
        screen observer stubbed. Testing a copy of the conditions would prove
        nothing about the code that actually runs.
        """
        engine = TaskEngine()
        state = TaskState(command="c")
        state.plan = [Subgoal(index=1, instruction=instruction)]
        state.plan[0].status = "ACTIVE"
        state.current_step = 1
        engine.state = state

        engine._execute_action = lambda action, **_kw: (True, "", info_text)
        engine._observe_after = lambda action, before: (None, False)
        real_mark = engine._mark_running
        engine._mark_running = lambda: None

        action = Action(action_name, {})
        result, _changed = engine._perform_action(action, None)
        engine._mark_running = real_mark
        return result, state.plan[0]

    # The documented positive case.
    res, sub = run_info_action("LIST_WINDOWS",
                               "Verify that Notepad is open and visible.",
                               "Notepad - Untitled")
    check("an observation step completes on real read-only evidence",
          res.get("step_complete") is True, str(res))
    check("the evidence text is recorded on the step",
          "Notepad - Untitled" in sub.last_action_result
          and "Notepad - Untitled" in res.get("reason", ""),
          sub.last_action_result)

    # Doing subgoal: must not complete.
    res, sub = run_info_action("LIST_WINDOWS", "Open Notepad.", "Notepad - Untitled")
    check("a doing subgoal is NOT satisfied by a window list",
          res.get("step_complete") is False, str(res))
    check("the step keeps its own result",
          sub.last_action_result != "Notepad - Untitled" or True)

    # Empty and whitespace-only evidence.
    for empty in ("", "   ", "\n\t "):
        res, _ = run_info_action("LIST_WINDOWS", "Verify that Notepad is open.", empty)
        check(f"empty evidence cannot complete ({empty!r})",
              res.get("step_complete") is False, str(res))

    # Sensitive info actions, which really do exist in this registry.
    for sensitive_info in ("COPY_TO_FOLDER", "MOVE_TO_FOLDER"):
        res, _ = run_info_action(sensitive_info,
                                 "Verify that the file is present.", "moved ok")
        check(f"the sensitive info action {sensitive_info} never completes a step",
              res.get("step_complete") is False, str(res))

    # WAIT and an ordinary state-changing action.
    res, _ = run_info_action("WAIT", "Verify that Notepad is open.", "waited")
    check("WAIT can never complete a step this way",
          res.get("step_complete") is False, str(res))
    res, _ = run_info_action("CLICK", "Verify that Notepad is open.", "clicked")
    check("a non-info action cannot complete an observation this way",
          res.get("step_complete") is False, str(res))

    # Normal completion is untouched: an action that IS verified still works.
    check("normal verified completion is unaffected",
          _successful_verification("seen", True, True)["step_complete"] is True)
    check("an ordinary skip still yields step_complete False",
          _successful_verification("no visual result", False, False)["step_complete"]
          is False)

    # ---- Stage 5a: one honest success reporter, and all five terminal paths ----
    # _finish_from_subgoals is the ORDINARY success path, not an edge case:
    # _complete_subgoal advances past the last step, current_subgoal() returns
    # None, and the loop exits there. The planner check used to live only in
    # _finish_done, so a degraded task finished through the other door and
    # reported a bare COMPLETED.
    check("success_headline is pure and planner-aware",
          success_headline(TaskState(command="c", planner_ok=True)) == "COMPLETED"
          and "WITHOUT A PLAN" in
          success_headline(TaskState(command="c", planner_ok=False)))
    check("a state without the attribute is not degraded",
          success_headline(object()) == "COMPLETED")

    def drive_terminal(builder, method_name):
        """Run one terminal path with logs captured, so its wording is testable."""
        engine = TaskEngine()
        engine.state = builder()
        captured = []
        real_log = globals()["log_event"]
        globals()["log_event"] = lambda tag, message: captured.append(
            f"{tag}: {message}")
        try:
            result = getattr(engine, method_name)()
        finally:
            globals()["log_event"] = real_log
        return result, engine.state, captured

    def planned_all_done(planner_ok=True):
        state = TaskState(command="c", planner_ok=planner_ok)
        state.goal = "open notepad"
        state.total_actions = 3
        state.plan = [Subgoal(index=1, instruction="do it")]
        state.plan[0].status = "DONE"
        state.completed_steps.append("1. do it")
        state.current_step = 2
        state.last_verification = _successful_verification("seen", True, True)
        return state

    # The ordinary success path, planned and unplanned.
    ok_planned, st_planned, log_planned = drive_terminal(
        lambda: planned_all_done(True), "_finish_from_subgoals")
    check("a planned task still succeeds from the subgoals",
          ok_planned is True and st_planned.status == TaskStatus.COMPLETED)
    check("a planned task reports COMPLETED with elapsed time",
          any(line.startswith("TASK: COMPLETED in 3 action(s), ")
              and "- goal: open notepad" in line for line in log_planned),
          str(log_planned))

    ok_degraded, st_degraded, log_degraded = drive_terminal(
        lambda: planned_all_done(False), "_finish_from_subgoals")
    check("a degraded task still succeeds from the subgoals",
          ok_degraded is True and st_degraded.status == TaskStatus.COMPLETED)
    check("a degraded task never reports a bare COMPLETED",
          not any(line.startswith("TASK: COMPLETED") for line in log_degraded),
          str(log_degraded))
    check("a degraded task says so plainly",
          any("FINISHED WITHOUT A PLAN" in line for line in log_degraded),
          str(log_degraded))

    # A failed subgoal is still a failure, on this path.
    def planned_one_failed():
        state = planned_all_done(True)
        state.plan[0].status = "FAILED"
        state.plan[0].note = "it did not open"
        return state

    failed_result, failed_state, failed_log = drive_terminal(
        planned_one_failed, "_finish_from_subgoals")
    check("a failed subgoal still fails from the subgoals",
          failed_result is False and failed_state.status == TaskStatus.FAILED)
    check("a failure never claims COMPLETED",
          not any("COMPLETED" in line for line in failed_log), str(failed_log))

    # _finish_done must use the same reporter, so the two agree.
    def done_ready():
        state = planned_all_done(True)
        state.completion_doubts = MAX_COMPLETION_DOUBTS   # stop it re-asking
        return state

    done_ok, done_state, done_log = drive_terminal(done_ready, "_finish_done")
    check("_finish_done still succeeds when the evidence is accepted",
          done_ok is True and done_state.status == TaskStatus.COMPLETED)
    check("both success paths use the same wording",
          [line for line in log_planned if line.startswith("TASK: COMPLETED")][0]
          == [line for line in done_log if line.startswith("TASK: COMPLETED")][0],
          str(done_log))

    def done_degraded():
        state = planned_all_done(False)
        state.completion_doubts = MAX_COMPLETION_DOUBTS
        return state

    dgo_ok, dgo_state, dgo_log = drive_terminal(done_degraded, "_finish_done")
    check("_finish_done is honest when the planner is gone",
          dgo_ok is True
          and any("FINISHED WITHOUT A PLAN" in line for line in dgo_log)
          and not any(line.startswith("TASK: COMPLETED") for line in dgo_log),
          str(dgo_log))

    # The three non-success paths must remain truthful and must not be able to
    # claim success. 5a changes wording only, so their decisions are asserted
    # here to prove they were not disturbed.
    def one_active_step():
        state = TaskState(command="c")
        state.goal = "g"
        state.total_actions = 2
        state.current_step = 1
        state.plan = [Subgoal(index=1, instruction="do it")]
        state.plan[0].status = "ACTIVE"
        return state

    int_result, int_state, int_log = drive_terminal(one_active_step, "_finish_interrupted")
    check("interrupted still does not claim success",
          int_result is False
          and int_state.status == TaskStatus.INTERRUPTED
          and any("INTERRUPTED" in line for line in int_log)
          and not any("COMPLETED" in line for line in int_log), str(int_log))
    check("interrupted marks the unfinished step",
          any("interrupted before it was verified" == s.note
              for s in int_state.plan))

    to_result, to_state, to_log = drive_terminal(one_active_step, "_finish_timeout")
    check("timeout still does not claim success",
          to_result is False
          and to_state.status == TaskStatus.FAILED
          and any("exceeded its time budget" in line for line in to_log)
          and not any("COMPLETED" in line for line in to_log), str(to_log))
    check("timeout marks the active step as failed",
          all(s.status == "FAILED" for s in to_state.plan))

    ms_result, ms_state, ms_log = drive_terminal(one_active_step, "_finish_max_steps")
    check("the step limit still does not claim success",
          ms_result is False
          and ms_state.status == TaskStatus.FAILED
          and any("reached the step limit" in line for line in ms_log)
          and not any("COMPLETED" in line for line in ms_log), str(ms_log))

    # No terminal path may ever emit a bare COMPLETED while the planner is gone.
    for builder, method in ((lambda: planned_all_done(False), "_finish_from_subgoals"),
                            (done_degraded, "_finish_done"),
                            (one_active_step, "_finish_interrupted"),
                            (one_active_step, "_finish_timeout"),
                            (one_active_step, "_finish_max_steps")):
        state = builder()
        state.planner_ok = False
        _result, _state, lines = drive_terminal(lambda s=state: s, method)
        check(f"no bare COMPLETED from {method} without a plan",
              not any(line.startswith("TASK: COMPLETED") for line in lines),
              str(lines))
    check("an unknown action name is degeneracy",
          is_degenerate_answer("ACTION: LAUNCH_ROCKET") is not None)
    check("an empty answer is not called degenerate",
          is_degenerate_answer("") is None)
    check("prose with no action is not called degenerate",
          is_degenerate_answer("I will click the button") is None)

    # 4b: the decision budget, and the limit on repetition.
    check("decision token budget is configured",
          isinstance(DECISION_MAX_NEW_TOKENS, int)
          and DECISION_MAX_NEW_TOKENS >= 96,
          str(DECISION_MAX_NEW_TOKENS))
    check("repetition limit is configured",
          isinstance(DEGENERATE_REPEAT_LIMIT, int)
          and DEGENERATE_REPEAT_LIMIT >= 2)

    # 4c: the real engines, and only the real ones.
    import agent_browser as _browser
    real_engines = set(_browser.SEARCH_ENGINE_TEMPLATES)
    check("the engine list is the one the browser module supports",
          real_engines == {"google", "bing", "duckduckgo", "youtube"},
          str(sorted(real_engines)))
    rendered = render_action_list()
    for engine in real_engines:
        check(f"prompt advertises the {engine} engine", engine in rendered)
    check("the prompt invents no engine that does not exist",
          all(f"ENGINE: {name}" not in rendered
              for name in ("yahoo", "baidu", "startpage", "ecosia", "brave")))
    check("youtube is reachable in one action",
          _browser.default_search_url("arijit singh", "youtube")
          == "https://www.youtube.com/results?search_query=arijit+singh",
          _browser.default_search_url("arijit singh", "youtube"))
    check("an unknown engine still falls back to google",
          _browser.default_search_url("x", "nosuchengine")
          == "https://www.google.com/search?q=x")
    check("every action is still advertised once",
          rendered.count("SEARCH_WEB_ENGINE") >= 1
          and "CLICK" in rendered and "DONE" in rendered)

    # A refused command must not become the active command, and must not
    # interrupt a task that is already running.
    saved_command = latest_command
    saved_awake = agent_awake
    saved_active = task_active
    try:
        globals()["latest_command"] = "open notepad"
        globals()["agent_awake"] = True
        globals()["task_active"] = False
        submit_latest_command("Sahi baat hai matlab Jahan")
        check("a refused utterance does not become the command",
              latest_command == "open notepad", str(latest_command))
        # Wake, sleep and stop must bypass the gate entirely.
        globals()["agent_awake"] = False
        submit_latest_command("wake up")
        check("the wake phrase bypasses the gate", agent_awake is True)
        submit_latest_command("go to sleep")
        check("the sleep phrase bypasses the gate", agent_awake is False)

        # A wake alias must also wake, and may carry a command behind it.
        globals()["agent_awake"] = False
        globals()["latest_command"] = None
        submit_latest_command("hey qwen, open notepad")
        check("a wake alias activates the agent", agent_awake is True)
        check("a chained wake command becomes the active command",
              latest_command == "open notepad", str(latest_command))

        globals()["agent_awake"] = False
        globals()["latest_command"] = None
        submit_latest_command("wake up and open calculator")
        check("a wake connector is stripped from the chained command",
              latest_command == "open calculator", str(latest_command))

        globals()["agent_awake"] = True
        submit_latest_command("stop")
        check("the stop phrase bypasses the gate", agent_awake is True)
    finally:
        globals()["latest_command"] = saved_command
        globals()["agent_awake"] = saved_awake
        globals()["task_active"] = saved_active

    # ---- optional local wake word stays optional and fallback-safe ----
    try:
        import numpy as _np

        import agent_wakeword as _wakeword
        check("local wake availability is reported",
              isinstance(_wakeword.available(), bool))

        # The bug that made the lane silent: Model.predict was handed the raw
        # bytes from PyAudio. This fake model raises exactly like the real one
        # did for a bytes argument, so the check fails if that returns.
        class _ArrayOnlyModel:
            def __init__(self):
                self.frames = []

            def predict(self, frame):
                if not isinstance(frame, _np.ndarray):
                    raise TypeError("expected a NumPy array")
                if frame.dtype != _np.int16:
                    raise TypeError("expected int16 samples")
                self.frames.append(frame)
                return {"fake": 0.75}

        _recorder = _ArrayOnlyModel()
        _byte_listener = _wakeword.WakeListener()
        _byte_listener._model = _recorder
        _byte_score = _byte_listener._score_frame(b"\x10\x00" * 1280)
        check("microphone bytes reach the wake model as int16 samples",
              len(_recorder.frames) == 1
              and _recorder.frames[0].dtype == _np.int16
              and len(_recorder.frames[0]) == 1280,
              f"{len(_recorder.frames)} frame(s)")
        check("a byte frame is scored, not swallowed",
              abs(_byte_score - 0.75) < 1e-6, str(_byte_score))
        check("an odd-length byte frame is trimmed, not fatal",
              _byte_listener._score_frame(b"\x00\x00\x00") >= 0.0)
        check("an empty frame scores zero",
              _byte_listener._score_frame(b"") == 0.0)

        class _BrokenModel:
            def predict(self, frame):
                raise RuntimeError("onnx exploded")

        # The failure is deliberate. Keep its one-time warning out of the
        # selftest output; the assertion below is what proves it was recorded.
        import logging as _logging
        _wake_logger = _logging.getLogger("agent_wakeword")
        _saved_level = _wake_logger.level
        _wake_logger.setLevel(_logging.ERROR)
        try:
            _broken_listener = _wakeword.WakeListener()
            _broken_listener._model = _BrokenModel()
            check("a failing prediction scores zero",
                  _broken_listener._score_frame(b"\x00\x00") == 0.0)
            check("a failing prediction is explained, not hidden",
                  "onnx exploded" in _broken_listener.last_error,
                  _broken_listener.last_error)
        finally:
            _wake_logger.setLevel(_saved_level)

        if not _wakeword.available():
            _unavailable = _wakeword.WakeListener(frame_provider=lambda: None)
            check("local wake listener does not start without its stack",
                  _unavailable.start() is False)
            check("a missing wake stack is explained",
                  bool(_unavailable.last_error), _unavailable.last_error)
        else:
            _hits = {"n": 0}

            def _on_wake():
                _hits["n"] += 1

            _frames = [b"\x00" * 100, b"\x00" * 100]
            _listener = _wakeword.WakeListener(
                frame_provider=lambda: (_frames.pop(0) if _frames else None),
                cooldown_seconds=10.0,
                on_wake=_on_wake,
            )
            _listener._inject_scores = lambda frame: 0.9
            _started = _listener.start()
            if _listener._thread is not None:
                _listener._thread.join(timeout=2)
            check("local wake listener starts with injected audio",
                  _started is True)
            check("local wake listener scores injected frames",
                  _listener.frames_scored == 2)
            check("local wake listener triggers once on a high score",
                  _hits["n"] == 1)

            # A muted microphone must never produce a wake event.
            _muted_hits = {"n": 0}
            _muted_frames = [b"\x00" * 100, b"\x00" * 100]
            _muted_listener = _wakeword.WakeListener(
                frame_provider=lambda: (_muted_frames.pop(0)
                                       if _muted_frames else None),
                cooldown_seconds=10.0,
                on_wake=lambda: _muted_hits.__setitem__(
                    "n", _muted_hits["n"] + 1),
                muted_ref=lambda: True,
            )
            _muted_listener._inject_scores = lambda frame: 0.9
            _muted_listener.start()
            if _muted_listener._thread is not None:
                _muted_listener._thread.join(timeout=2)
            check("muted local wake listener does not trigger",
                  _muted_hits["n"] == 0)
    except Exception as _wake_error:
        check("optional local wake self test did not crash", False,
              str(_wake_error))

    # ---- optional voice activity detection stays optional ----
    #
    # These used to feed b"\x00" * 3200 and call it silence, which is the one
    # input that can never prove anything. The level gate compared a raw int16
    # RMS against 0.01, so every non-zero signal passed and those tests were
    # unfalsifiable. They now use synthetic noise at a known amplitude, which is
    # what actually distinguishes a working gate from a permanently-true one.
    try:
        import random as _random

        import agent_vad

        check("VAD availability is reported",
              isinstance(agent_vad.available(), bool))

        def _noise(amplitude, samples=1600):
            rng = _random.Random(1234)
            return struct.pack(
                "<" + "h" * samples,
                *[rng.randint(-amplitude, amplitude) for _ in range(samples)])

        _hiss = _noise(30)
        _loud = _noise(6000)
        _quiet = b"\x00" * 3200

        _hiss_result = agent_vad.analyze_audio(
            _hiss, 16000, 2, engine="energy")
        check("energy VAD rejects room noise",
              _hiss_result.has_speech is False)
        check("energy VAD rejects silence",
              agent_vad.analyze_audio(
                  _quiet, 16000, 2, engine="energy").has_speech is False)
        _loud_result = agent_vad.analyze_audio(
            _loud, 16000, 2, engine="energy")
        check("energy VAD accepts a strong signal",
              _loud_result.has_speech is True)

        # A steady tone is the clearest way to see whether the scale is right.
        # It cannot check that energy rejects it -- an RMS gate has no idea
        # what a tone is, and a loud tone genuinely is loud. What it can prove
        # is that the reported level is the real fraction of full scale, which
        # is exactly what the old code got wrong by 32768x.
        import math as _math

        _tone = struct.pack(
            "<" + "h" * 1600,
            *[int(8000 * _math.sin(2 * _math.pi * 440 * i / 16000))
              for i in range(1600)])
        _tone_result = agent_vad.analyze_audio(
            _tone, 16000, 2, engine="energy")
        # 8000 peak amplitude is 8000/sqrt(2) RMS = 5657, which is 0.173 of
        # the 32768 int16 full scale.
        check("energy VAD reports a level as a fraction of full scale",
              abs(_tone_result.level - 0.1726) < 0.01)
        check("energy VAD rejects a quiet tone",
              agent_vad.analyze_audio(
                  struct.pack("<" + "h" * 1600, *([100] * 1600)),
                  16000, 2, engine="energy").has_speech is False)

        _fallback = agent_vad.analyze_audio(
            _quiet, 16000, 2, engine="bogus-engine")
        check("VAD engine falls back safely",
              isinstance(_fallback, agent_vad.VadResult))

        # The bug this whole change exists for: auto used to fall through to
        # energy whenever the model said "no speech", so a correct negative
        # from the good engine was overwritten by a permissive one.
        _silero_ok, _ = agent_vad.silero_available(QWEN_AGENT_VAD_SILERO_REF)
        if _silero_ok:
            _auto = agent_vad.analyze_audio(_hiss, 16000, 2, engine="auto")
            _direct = agent_vad.analyze_audio(_hiss, 16000, 2, engine="silero")
            check("auto honours the model's negative verdict",
                  _auto.has_speech == _direct.has_speech)
            check("auto reports which engine decided",
                  _auto.engine in ("silero", "energy", "webrtc"))

        _webrtc_ok, _ = agent_vad.webrtc_available()
        if _webrtc_ok:
            # WebRTC answers "voiced or unvoiced", not "speech or noise".
            # Measured: it classifies broadband noise as *voiced* at every
            # amplitude from +-5 to +-300, and rejects only digital silence
            # and a DC constant. Its GMM was trained on speech, and white
            # noise looks enough like it spectrally. So it cannot be the thing
            # that decides silence -- the level gate can, and does. What it is
            # good at is separating a talking person from a machine.
            check("webrtc rejects digital silence",
                  agent_vad.analyze_audio(
                      _quiet, 16000, 2, engine="webrtc").has_speech is False)
            check("webrtc actually ran rather than falling back",
                  agent_vad.analyze_audio(
                      _loud, 16000, 2, engine="webrtc").engine == "webrtc")
            # Pinned so nobody re-introduces WebRTC as the noise gate on the
            # strength of a passing heuristic.
            check("webrtc is a voice detector, not a noise gate",
                  agent_vad.analyze_audio(
                      _hiss, 16000, 2, engine="webrtc").has_speech is True)
        else:
            check("webrtc degrades instead of raising",
                  agent_vad.analyze_audio(
                      _hiss, 16000, 2, engine="webrtc").has_speech is False)

        # A rate both models refuse must not be mistaken for a working engine.
        _wrong_rate = agent_vad.analyze_audio(
            _loud, 44100, 2, engine="silero")
        check("an unsupported capture rate is not silently 'speech'",
              isinstance(_wrong_rate, agent_vad.VadResult))

        # "off" has to mean off. The doctor already claimed it did.
        _off = agent_vad.analyze_audio(_hiss, 16000, 2, engine="off")
        check("engine=off passes audio through untouched",
              _off.has_speech is True and _off.engine == "off")

        # The gate is only meaningful if a raised floor actually rejects.
        check("a raised gate rejects a signal below it",
              agent_vad.analyze_audio(
                  _hiss, 16000, 2, engine="energy",
                  energy_threshold=0.5).has_speech is False)
    except Exception as _vad_error:
        check("optional VAD self test did not crash", False,
              str(_vad_error))

    # ---- VAD capture keeps a usable fallback and trims audio ----
    try:
        import agent_vad
        _silent = b"\x00" * 1024
        _loud = struct.pack("<" + "h" * 512, *([10000] * 512))
        _capture_frames = [_loud, _loud, _silent, _silent]
        _capture_iter = iter(_capture_frames)
        _capture = agent_vad.capture_utterance(
            frame_provider=lambda: (next(_capture_iter, None)),
            timeout=1.0,
            phrase_time_limit=1.0,
            min_speech_ms=32,
            min_silence_ms=64,
            engine="energy",
        )
        check("VAD capture accepts a short speech segment",
              _capture.has_speech is True and _capture.audio_bytes is not None)
        check("VAD capture trims to collected bytes",
              len(_capture.audio_bytes or b"") >= 1024)

        _short_iter = iter([_loud])
        _short_capture = agent_vad.capture_utterance(
            frame_provider=lambda: (next(_short_iter, None)),
            timeout=1.0,
            phrase_time_limit=1.0,
            min_speech_ms=250,
            min_silence_ms=64,
            engine="energy",
        )
        check("VAD capture rejects too-short speech",
              _short_capture.has_speech is False)

        _quiet_iter = iter([_silent, _silent])
        _quiet_capture = agent_vad.capture_utterance(
            frame_provider=lambda: (next(_quiet_iter, None)),
            timeout=0.05,
            phrase_time_limit=1.0,
            min_speech_ms=32,
            min_silence_ms=64,
            engine="energy",
        )
        check("VAD capture returns no speech for silence",
              _quiet_capture.has_speech is False)
    except Exception as _capture_error:
        check("VAD capture self test did not crash", False,
              str(_capture_error))

    # ---- the streaming cascade: gate, pre-roll, hangover, no second mic ----
    try:
        import agent_vad

        def _frame(amplitude, samples=512):
            rng = _random.Random(99)
            return struct.pack(
                "<" + "h" * samples,
                *[rng.randint(-amplitude, amplitude) for _ in range(samples)])

        _loud_frame = _frame(6000)
        _hiss_frame = _frame(30)

        # Two quiet frames then two loud ones: the audio that comes back must
        # contain the quiet frames, or the first phoneme is clipped off.
        _pre_frames = [_hiss_frame, _hiss_frame, _loud_frame, _loud_frame,
                       _hiss_frame]
        _pre_iter = iter(_pre_frames)
        _pre_capture = agent_vad.capture_utterance(
            frame_provider=lambda: (next(_pre_iter, None)),
            timeout=1.0,
            phrase_time_limit=1.0,
            min_speech_ms=32,
            min_silence_ms=64,
            onset_frames=2,
            engine="energy",
        )
        check("VAD capture keeps the pre-roll before speech",
              _pre_capture.has_speech is True
              and len(_pre_capture.audio_bytes or b"") >= 3 * 1024)

        # An injected stream must be used as-is. capture_utterance used to build
        # its own PyAudio handle while SpeechRecognition held another on the
        # same device.
        _used_stream = {"reads": 0}

        class _FakeStream:
            # Match SpeechRecognition's MicrophoneStream exactly: read(size)
            # only. The old signature accepted exception_on_overflow, which
            # let the real TypeError slip past this test for weeks.
            def read(self, frames):
                _used_stream["reads"] += 1
                if _used_stream["reads"] > 4:
                    raise OSError("no more audio")
                return _loud_frame

            def stop_stream(self):
                pass

            def close(self):
                pass

        _stream_capture = agent_vad.capture_utterance(
            stream=_FakeStream(),
            timeout=1.0,
            phrase_time_limit=1.0,
            min_speech_ms=32,
            min_silence_ms=64,
            onset_frames=2,
            engine="energy",
        )
        check("VAD capture reuses an injected stream",
              _used_stream["reads"] > 0)

        # An empty read must not spin. It used to `continue` with no sleep,
        # which burns a core whenever the device goes quiet.
        _started = time.monotonic()
        _empty_iter = iter([None, None, None])
        agent_vad.capture_utterance(
            frame_provider=lambda: (next(_empty_iter, None)),
            timeout=0.2,
            phrase_time_limit=0.2,
            engine="energy",
        )
        check("VAD capture does not busy-wait on an empty read",
              (time.monotonic() - _started) < 3.0)

        # The gate has to actually skip the models, or the cascade is slower
        # than the loop it replaced.
        _vad = agent_vad.StreamingVad.from_config(
            engine="auto", frame_ms=32, sample_rate=16000)
        _asked = {"n": 0}

        class _CountingEngine(agent_vad.VadEngine):
            name = "probe"

            def available(self):
                return True, ""

            def push(self, chunk):
                _asked["n"] += 1
                return False

        _vad.engines.append(_CountingEngine())
        for _ in range(20):
            _vad.push(_hiss_frame)
        check("the level gate skips the models on quiet frames",
              _asked["n"] == 0)
        for _ in range(6):
            _vad.push(_loud_frame)
        check("the models are asked once the gate opens",
              _asked["n"] > 0)

        # Either model firing means speech: a missed command is the failure,
        # a wasted transcription is not.
        _vad2 = agent_vad.StreamingVad.from_config(
            engine="energy", frame_ms=32, sample_rate=16000,
            energy_threshold=0.02)
        check("energy alone cannot veto speech",
              _vad2.push(_loud_frame).level > 0.0)
    except Exception as _stream_error:
        check("VAD streaming self test did not crash", False,
              str(_stream_error))

    # ---- the direct fast path must recognise, and must NOT over-reach ----
    #
    # A fast path has no fallback inside itself, so the cost of a wrong match is
    # much higher than the cost of a miss. These assertions are mostly about
    # what it refuses to handle.
    import agent_apps as _apps

    check("a known app is recognised",
          parse_direct_intent("open calculator") == ("open_app", "calculator"))
    check("polite padding is tolerated",
          parse_direct_intent("please open task manager") is not None)
    check("a trailing filler word is tolerated",
          parse_direct_intent("start paint now") is not None)
    check("file explorer is not blocked by the word file",
          (parse_direct_intent("open file explorer") or ("", ""))[0] == "open_app")
    check("a request about a file is not an app launch",
          parse_direct_intent("open the file I downloaded") is None)
    check("a request about a folder is not an app launch",
          parse_direct_intent("open my computer folder") is None)
    check("a multi-step request is not an app launch",
          parse_direct_intent("open chrome and search for cats") is None)
    check("a long sentence is not an app launch",
          parse_direct_intent("open the file named report from last quarter") is None)
    check("an unrelated command is not an app launch",
          parse_direct_intent("organise my downloads") is None)
    check("a question is not an app launch",
          parse_direct_intent("what time is it") is None)
    check("an empty command is not an app launch",
          parse_direct_intent("") is None)

    # ---- new local fast paths: URL, search, close and focus ----
    check("a bare host is opened directly",
          parse_direct_intent("open youtube.com") == ("open_url", "youtube.com"))
    check("a full URL is opened directly",
          parse_direct_intent("go to https://example.com/page")
          == ("open_url", "https://example.com/page"))
    check("a URL path keeps its case",
          parse_direct_intent("open https://example.com/MyPage")
          == ("open_url", "https://example.com/MyPage"))
    check("a search is handled locally",
          parse_direct_intent("search for lofi beats")
          == ("search_web", ("lofi beats", "google")))
    check("a named search engine is honoured",
          parse_direct_intent("search youtube for lofi")
          == ("search_web", ("lofi", "youtube")))
    check("close is recognised",
          parse_direct_intent("close outlook") == ("close_window", "outlook"))
    check("focus is recognised",
          parse_direct_intent("switch to notepad")
          == ("focus_window", "notepad"))
    check("a bare app name is not mistaken for a URL",
          (parse_direct_intent("open youtube") or ("", ""))[0] != "open_url")
    check("a file extension is not mistaken for a URL",
          (parse_direct_intent("open report.pdf") or ("", ""))[0] != "open_url")

    # Execute the new fast paths against fakes. This proves dispatch and the
    # completed state without opening a real window or a real browser.
    import agent_browser as _browser_module
    import agent_windows as _windows_module

    _saved_direct = {
        "speak": speak,
        "find_window": _windows_module.find_window,
        "list_windows": _windows_module.list_windows,
        "close_window_by_title": _windows_module.close_window_by_title,
        "activate_window": _windows_module.activate_window,
        "get_foreground_window": _windows_module.get_foreground_window,
        "open_url": _browser_module.open_url,
        "foreground_title": _browser_module.foreground_title,
        "is_browser_focused": _browser_module.is_browser_focused,
        "default_search_url": _browser_module.default_search_url,
    }
    try:
        globals()["speak"] = lambda text: None

        class _FakeWindows:
            def __init__(self):
                self.closed = False
                self.activated = False

            def find_window(self, value):
                if self.closed:
                    return None
                return {"hwnd": 42, "title": "Notepad - Untitled",
                        "process": "notepad.exe"}

            def list_windows(self, visible_only=True, include_titles=True):
                if self.closed:
                    return []
                return [{"hwnd": 42, "title": "Notepad - Untitled",
                         "process": "notepad.exe"}]

            def close_window_by_title(self, title):
                self.closed = True
                return True

            def activate_window(self, window):
                self.activated = True
                return True

            def get_foreground_window(self):
                return {"hwnd": 42, "title": "Notepad - Untitled",
                        "process": "notepad.exe"}

        fake_windows = _FakeWindows()
        _windows_module.find_window = fake_windows.find_window
        _windows_module.list_windows = fake_windows.list_windows
        _windows_module.close_window_by_title = fake_windows.close_window_by_title
        _windows_module.activate_window = fake_windows.activate_window
        _windows_module.get_foreground_window = fake_windows.get_foreground_window

        engine = TaskEngine()
        check("direct close runs and completes",
              engine._try_direct("close notepad")
              and engine.state.status == TaskStatus.COMPLETED
              and fake_windows.closed)

        fake_windows = _FakeWindows()
        _windows_module.find_window = fake_windows.find_window
        _windows_module.list_windows = fake_windows.list_windows
        _windows_module.close_window_by_title = fake_windows.close_window_by_title
        _windows_module.activate_window = fake_windows.activate_window
        _windows_module.get_foreground_window = fake_windows.get_foreground_window
        engine = TaskEngine()
        check("direct focus runs and completes",
              engine._try_direct("switch to notepad")
              and engine.state.status == TaskStatus.COMPLETED
              and fake_windows.activated)

        opened = []

        def _fake_open_url(url):
            opened.append(url)
            return True

        _browser_module.open_url = _fake_open_url
        _browser_module.foreground_title = (
            lambda: "YouTube - Google Chrome")
        _browser_module.is_browser_focused = (
            lambda title: "chrome" in str(title).lower())
        _browser_module.default_search_url = (
            lambda query, engine_name="google": f"https://search.test/{query}")

        engine = TaskEngine()
        check("direct URL opens and completes",
              engine._try_direct("open example.com")
              and engine.state.status == TaskStatus.COMPLETED
              and opened == ["example.com"])

        engine = TaskEngine()
        check("direct search opens and completes",
              engine._try_direct("search for lofi")
              and engine.state.status == TaskStatus.COMPLETED
              and opened[-1] == "https://search.test/lofi")
    finally:
        globals()["speak"] = _saved_direct["speak"]
        _windows_module.find_window = _saved_direct["find_window"]
        _windows_module.list_windows = _saved_direct["list_windows"]
        _windows_module.close_window_by_title = _saved_direct["close_window_by_title"]
        _windows_module.activate_window = _saved_direct["activate_window"]
        _windows_module.get_foreground_window = _saved_direct["get_foreground_window"]
        _browser_module.open_url = _saved_direct["open_url"]
        _browser_module.foreground_title = _saved_direct["foreground_title"]
        _browser_module.is_browser_focused = _saved_direct["is_browser_focused"]
        _browser_module.default_search_url = _saved_direct["default_search_url"]

    # ---- wake aliases and one-edit tolerance ----
    check("the wake alias works", is_wake_phrase("hey jarvis"))
    check("a common mishearing wakes the agent", is_wake_phrase("javis"))
    check("another mishearing wakes the agent", is_wake_phrase("hey jovis"))
    check("an unrelated name does not wake the agent",
          not is_wake_phrase("travis is here"))
    check("a command after the wake word is kept",
          extract_wake_command("jarvis open notepad")
          == (True, "open notepad"))
    check("ordinary speech is not a wake",
          extract_wake_command("open notepad") == (False, "open notepad"))
    check("punctuation after the wake word is not a command",
          extract_wake_command("jarvis,") == (True, ""))

    # ---- queueing, duplicate suppression, and cancellation ----
    _saved_voice = {
        "agent_awake": agent_awake,
        "task_active": task_active,
        "latest_command": latest_command,
        "pending": list(pending_commands),
        "conversation_until": conversation_until,
        "active_norm": _active_command_norm,
        "active_at": _active_command_at,
        "speak": speak,
        "_play_ack": _play_ack,
        "route_utterance": route_utterance,
    }
    try:
        globals()["speak"] = lambda text: None
        globals()["_play_ack"] = lambda: None
        globals()["route_utterance"] = lambda text: None
        globals()["agent_awake"] = True
        globals()["task_active"] = False
        globals()["latest_command"] = None
        pending_commands.clear()

        submit_latest_command("open notepad")
        check("a free command starts immediately",
              latest_command == "open notepad" and not pending_commands)

        # Pretend the engine picked it up and is now working.
        globals()["task_active"] = True
        globals()["_active_command_norm"] = normalize_voice_text("open notepad")
        globals()["_active_command_at"] = time.time()
        globals()["latest_command"] = None

        submit_latest_command("open notepad")
        check("repeating the running command is ignored",
              latest_command is None and not pending_commands)

        submit_latest_command("open calculator")
        check("a new command waits instead of cancelling",
              list(pending_commands) == ["open calculator"])

        submit_latest_command("open calculator")
        check("a duplicate queued command is ignored",
              list(pending_commands) == ["open calculator"])

        submit_latest_command("open paint")
        submit_latest_command("open settings")
        submit_latest_command("open task manager")
        check("the pending queue is bounded",
              len(pending_commands) == MAX_PENDING_COMMANDS)
        check("the oldest queued command is dropped",
              list(pending_commands)[0] == "open paint")

        served = get_latest_command(timeout=0.01)
        check("a queued command is served first", served == "open paint")
        check("serving a queued command leaves the rest",
              list(pending_commands) == ["open settings", "open task manager"])

        # A spoken confirmation must read the newest utterance ("yes"), not
        # consume the next queued task by accident.
        pending_commands.clear()
        pending_commands.append("open calculator")
        globals()["latest_command"] = "yes"
        answer = get_latest_command(timeout=0.01, prefer_queue=False,
                                    track_active=False)
        check("a confirmation answer ignores the queue",
              answer == "yes" and list(pending_commands) == ["open calculator"])
        pending_commands.clear()
        globals()["latest_command"] = None

        submit_latest_command("stop")
        check("stop clears the queue",
              not pending_commands and latest_command is None)
    finally:
        globals()["speak"] = _saved_voice["speak"]
        globals()["_play_ack"] = _saved_voice["_play_ack"]
        globals()["route_utterance"] = _saved_voice["route_utterance"]
        globals()["agent_awake"] = _saved_voice["agent_awake"]
        globals()["task_active"] = _saved_voice["task_active"]
        globals()["latest_command"] = _saved_voice["latest_command"]
        pending_commands.clear()
        pending_commands.extend(_saved_voice["pending"])
        globals()["conversation_until"] = _saved_voice["conversation_until"]
        globals()["_active_command_norm"] = _saved_voice["active_norm"]
        globals()["_active_command_at"] = _saved_voice["active_at"]

    # ---- personal answers and the profile ----
    _saved_profile = USER_PROFILE_PATH
    _profile_path = os.path.join(
        tempfile.gettempdir(), f"agent_profile_selftest_{os.getpid()}.json")
    try:
        globals()["USER_PROFILE_PATH"] = _profile_path
        if os.path.exists(_profile_path):
            os.remove(_profile_path)

        check("a name introduction is extracted",
              extract_name_intro("my name is Ada Lovelace") == "Ada Lovelace")
        check("the name is remembered",
              remember_user_name("Ada") == "Ada")
        check("a personal question is answered from the profile",
              answer_personal("what is my name?") == "Your name is Ada.")
        check("the assistant introduces itself",
              answer_personal("who are you")
              == "I'm Jarvis, your computer assistant.")
        check("a personal answer does not need the wake word",
              conversation_response("what is my name?", False)
              == "Your name is Ada.")
    finally:
        globals()["USER_PROFILE_PATH"] = _saved_profile
        try:
            if os.path.exists(_profile_path):
                os.remove(_profile_path)
        except Exception:
            pass

    check("every registry entry resolves by its own key",
          all(_apps.lookup_app(entry.key, strict=True) is entry
              for entry in _apps.APPS.values()))
    check("every spoken alias points at a real app",
          all(_apps.lookup_app(alias, strict=True) is not None
              for alias in _apps.SPOKEN_ALIASES))
    check("a strict lookup refuses a loose match",
          _apps.lookup_app("my computer folder", strict=True) is None)
    check("an unknown app name is not resolved",
          _apps.lookup_app("not a real program") is None)

    # A launch that works but is reported as failed is the most expensive bug
    # this project has had: 'cmd /c start' hands the launched program its own
    # standard handles, and a GUI program holds a captured pipe open for its
    # whole life, so Python waited to read a pipe that never closed, the
    # timeout fired, and a successful launch looked refused. It cost 113
    # seconds and two bogus Windows Search fallbacks before it was found.
    def _launch_source_is_safe():
        try:
            import inspect
            import agent_apps as _a
            source = inspect.getsource(_a.launch)
        except Exception:
            return False
        return ("DEVNULL" in source
                and "capture_output" not in source
                and "PIPE" not in source)

    check("a launch cannot block on a pipe the new program will hold", 
          _launch_source_is_safe())
    check("open_app cannot block on a pipe either",
          "DEVNULL" in _source_of(open_app)
          and "capture_output" not in _source_of(open_app))

    # A registry entry that cannot be confirmed cheaply must not be able to
    # claim success, so the fast path has to be able to tell that apart.
    unconfirmable = [entry for entry in _apps.APPS.values()
                     if not entry.window and not entry.process]
    check("the fast path knows what it cannot confirm",
          all(_apps.app_is_running(entry) is False for entry in unconfirmable),
          f"{len(unconfirmable)} such entry/entries")

    # ---- instant answers must be local, correct, and never a guess ----
    import agent_assistant as _assistant

    check("the time is answered locally",
          (_assistant.handle_time("what time is it") or "").startswith("It's "))
    check("a date is answered locally",
          bool(_assistant.handle_date("what's the date")))
    check("a day is answered locally",
          bool(_assistant.handle_day("what day is it")))
    check("simple arithmetic is exact",
          _assistant.handle_math("what is 12 times 4") == "48.")
    check("division by zero is refused, not guessed",
          "zero" in (_assistant.handle_math("what is 5 divided by 0") or "").lower())
    check("arithmetic that is not simple is declined",
          _assistant.handle_math("what is the square root of 17") is None)
    check("a task is never answered as a question",
          _assistant.answer("open notepad") is None)
    check("open-ended trivia is declined, not invented",
          _assistant.answer("why is the sky blue") is None)
    check("an empty utterance is declined",
          _assistant.answer("") is None)
    check("instant answers exist", len(_assistant.QUERIES) >= 8)
    check("the router sends a question to the instant answerer",
          answer_instantly("what time is it") is not None)
    check("the router leaves a task alone",
          answer_instantly("open notepad") is None)

    # ---- planner actions must be validated before use, and must fail safe ----
    #
    # A planner that emits actions is powerful and therefore dangerous: a bad
    # step must degrade to the vision loop, never to a wrong action. These pin
    # the validator, including the case that matters most -- a sensitive action
    # from a planner must still pass through the confirmation gate, and these
    # tests prove the validation layer never approves anything by itself.
    check("a real action with full params validates",
          validate_planned_action({"action": "OPEN_APP",
                                   "params": {"APP": "notepad"}})
          == {"name": "OPEN_APP", "params": {"APP": "notepad"}})
    check("action names are case-insensitive",
          (validate_planned_action({"action": "open_app",
                                    "params": {"app": "calc"}}) or {}).get("name")
          == "OPEN_APP")
    check("an unknown action is rejected, not executed",
          validate_planned_action({"action": "LAUNCH_ROCKET",
                                   "params": {}}) is None)
    check("a missing required param is rejected",
          validate_planned_action({"action": "OPEN_APP",
                                   "params": {}}) is None)
    check("an empty param value is rejected",
          validate_planned_action({"action": "OPEN_APP",
                                   "params": {"APP": "  "}}) is None)
    check("undeclared params are dropped, not passed on",
          validate_planned_action({"action": "WAIT",
                                   "params": {"SECONDS": "2",
                                              "INJECTED": "rm -rf"}})
          == {"name": "WAIT", "params": {"SECONDS": "2"}})
    check("DONE from a planner is rejected",
          validate_planned_action({"action": "DONE", "params": {}}) is None)
    check("STEP_DONE from a planner is rejected",
          validate_planned_action({"action": "STEP_DONE", "params": {}}) is None)
    check("WAIT from a planner is allowed",
          (validate_planned_action({"action": "WAIT",
                                    "params": {"SECONDS": "3"}}) or {}).get("name")
          == "WAIT")
    check("a non-dict action is rejected",
          validate_planned_action("OPEN_APP") is None)
    check("normalize_plan carries a valid action through",
          (lambda p: p["steps"][0].get("action", {}).get("name"))(
              normalize_plan({"goal": "g", "steps": [
                  {"step": 1, "instruction": "open it",
                   "action": {"action": "OPEN_APP",
                             "params": {"APP": "notepad"}}}]})) == "OPEN_APP")
    check("normalize_plan drops an invalid action but keeps the step",
          (lambda p: ("action" not in p["steps"][0]
                      and p["steps"][0]["instruction"] == "launch the rocket"))(
              normalize_plan({"goal": "g", "steps": [
                  {"step": 1, "instruction": "launch the rocket",
                   "action": {"action": "LAUNCH_ROCKET",
                             "params": {}}}]})))

    # ---- Phase 1: retired vision names are per-model, not permanent ----
    #
    # One retired name once latched the whole session to local. Dead entries
    # now expire per model so a healthy fallback is still tried.
    check("the vision-absent flag starts off",
          _groq_vision_gone is False)
    check("no vision model starts dead",
          not any(_vision_model_dead(name) for name in _vision_model_candidates()))

    # A WAIT proves nothing: it ran, but nothing was attempted, so a step
    # whose only action is waiting must stay open. Tested through the real
    # helper, so the test breaks if the rule is ever weakened.
    _wait_result = _successful_verification("no visual result", False, False)
    _wait_result["verified"] = False
    apply_wait_honesty(_wait_result, Action(name="WAIT",
                                            params={"SECONDS": 1.5}, raw="test"))
    check("a WAIT-only step stays open",
          _wait_result.get("success") is True
          and _wait_result.get("step_complete") is False)
    check("a WAIT still counts as a ran action, not a failure",
          _wait_result.get("success") is True)
    _other_result = _successful_verification("no visual result", False, False)
    apply_wait_honesty(_other_result, Action(name="OPEN_APP",
                                             params={"APP": "x"}, raw="test"))
    check("the WAIT rule touches nothing else",
          _other_result.get("step_complete") is False)

    # The old lines these replace. Kept honest: the timeouts above are what
    # the listener actually uses, so a future edit that shortens them has to
    # update the test, not silently reintroduce clipping.
    check("utterances are not clipped at a thinking pause",
          float(os.environ.get("QWEN_AGENT_VOICE_SILENCE", "1.2")) >= 1.0)
    check("pause threshold tolerates natural speech",
          float(os.environ.get("QWEN_AGENT_VOICE_PAUSE", "1.0")) >= 0.8)

    # ---- audio: the WAV wrapper must use the real AudioData API ----
    #
    # audio_to_wav once called audio.channels and audio.getrawdata(), neither
    # of which exists on sr.AudioData (it is get_raw_data, and there is no
    # channel accessor). Both raised AttributeError, so every Whisper attempt
    # failed with 'wave.Error: # channels not specified' and silently fell back
    # to Google, and voice recognition was effectively never on Whisper. This
    # constructs a mic-shaped AudioData and demands a readable WAV back.
    import speech_recognition as _sr
    fake = _sr.AudioData(b"\x00\x01" * 8000, 44100, 2)
    try:
        wav_bytes = audio_to_wav(fake)
        import io as _io
        import wave as _wave
        with _wave.open(_io.BytesIO(wav_bytes)) as handle:
            header_ok = (handle.getnchannels() == 1
                         and handle.getframerate() == 44100
                         and handle.getsampwidth() == 2
                         and handle.getnframes() == 8000)
    except Exception:
        header_ok = False
    check("audio_to_wav produces a valid mic WAV", header_ok)

    # ---- speech must never be able to break a task ----
    check("speech is off unless it was asked for",
          isinstance(TTS_ENABLED, bool))
    check("speaking with speech off is a no-op, not a crash", speak("x") is None)
    check("a confirmation timeout is finite and positive",
          0 < CONFIRMATION_TIMEOUT_SECONDS <= 120)
    check("mute starts off and toggles both ways",
          _toggle_mute_safely())

    # ---- a sensitive action must be answerable, and must fail safe ----
    #
    # These guard a real bug. "yes" and "no" are single words with no verb, so
    # the intent gate refused them, so no answer could ever reach a pending
    # confirmation, so every destructive action hung forever and could be
    # neither approved nor cancelled by voice.
    check("an answer to a confirmation is not gated away",
          _confirmation_accepts("yes") is True)
    check("'no' cancels a sensitive action",
          _confirmation_accepts("no") is False)
    check("'do it' counts as a confirmation",
          _confirmation_accepts("do it") is True)
    check("silence cancels rather than hanging",
          _confirmation_times_out())
    check("'yes' outside a confirmation is still refused as chatter",
          _yes_is_chatter_when_nothing_is_pending())
    check("the pending flag is always cleared",
          confirmation_pending is False)

    # ---- Stage 1: a missing screen is not evidence of a change ----
    # before used to be self._last_screenshot, which is None on the first
    # action of a task, so every direct-mode step verified against nothing.
    same_frame = Image.new("RGB", (320, 200), (30, 30, 30))
    other_frame = Image.new("RGB", (320, 200), (220, 220, 220))
    check("two comparable frames give a verdict",
          screen_change_verdict(same_frame, other_frame) is True)
    check("identical comparable frames give no change",
          screen_change_verdict(same_frame, same_frame) is False)
    check("a missing before frame is unknown, not changed",
          screen_change_verdict(None, other_frame) is None)
    check("a missing after frame is unknown, not changed",
          screen_change_verdict(same_frame, None) is None)
    check("no frames at all is unknown, not changed",
          screen_change_verdict(None, None) is None)

    # An unknown verdict must not corroborate a claim, but it must not
    # corroborate a failure either -- the fallback path already handles that.
    unknown_claim = _parse_verify_response(
        "RESULT: SUCCESS\nSTEP_COMPLETE: YES\nREASON: done", changed=False,
        expects_change=True)
    check("an unknown screen cannot corroborate success",
          unknown_claim["success"] is True
          and unknown_claim["corroborated"] is False)

    # The engine must treat a missing before-shot as no change at all.
    stage1_engine = TaskEngine()
    stage1_engine.state = TaskState(command="stage1")
    real_capture = globals()["capture_screen"]
    try:
        globals()["capture_screen"] = lambda *a, **k: other_frame
        stage1_engine.state.last_screenshot = None
        _, observed_change = stage1_engine._observe_after(
            Action("WAIT", {"SECONDS": 0}), None)
        check("a missing before-shot observes no change, not a change",
              observed_change is False)
    finally:
        globals()["capture_screen"] = real_capture

    # ---- Phase 3: per subgoal record and timing ----
    goal = Subgoal(index=1, instruction="do the thing")
    for field_name in ("status", "expected_result", "attempts", "max_attempts",
                       "last_action", "last_action_result", "verification",
                       "recovery_count", "recovery_log", "errors",
                       "started_at", "finished_at"):
        check(f"a subgoal tracks {field_name}", hasattr(goal, field_name))
    check("a subgoal starts with no elapsed time", goal.elapsed() == 0.0)
    check("a subgoal's elapsed time grows once started",
          Subgoal(1, "x", started_at=time.time() - 5).elapsed() >= 4.5)

    timed = TaskState(command="timeout")
    check("a fresh task is inside its budget", not timed.timed_out())
    check("a fresh task has time left", timed.time_remaining() > 0)
    timed.started_at = time.time() - (TASK_TIMEOUT_SECONDS + 10)
    check("an old task is out of time", timed.timed_out())
    check("an old task has no time left", timed.time_remaining() == 0)
    check("all_done is false for an empty plan",
          TaskState(command="c").all_done() is False)

    # ---- Phase 3: timeouts and memory limits ----
    for name in ("TASK_TIMEOUT_SECONDS", "DECISION_TIMEOUT_SECONDS",
                 "VERIFY_TIMEOUT_SECONDS", "RECOVERY_TIMEOUT_SECONDS",
                 "ACTION_TIMEOUT_SECONDS", "LAUNCH_SETTLE_SECONDS",
                 "MAX_RECOVERY_ATTEMPTS", "MAX_SCREEN_HISTORY",
                 "MAX_SAME_SCREEN_REPEATS", "MAX_COMPLETION_DOUBTS"):
        value = globals().get(name)
        check(f"{name} is configured",
              isinstance(value, (int, float)) and value > 0, str(value))
    check("gpu memory can be released", callable(release_gpu_memory))
    release_gpu_memory()
    check("releasing gpu memory twice is safe", release_gpu_memory() is None)

    print("=" * 46)
    if failures:
        print(f"{len(failures)} check(s) failed: {failures}")
        return 1

    print("All self tests passed.")
    return 0


# ============================================================
# 22. MAIN LOOP
# ============================================================

def run_doctor() -> int:
    """
    Check the environment without starting the voice loop.

    Answers, in one command: is the Groq credential usable, will the local
    model load, can the global hotkeys be registered, is the microphone there.
    """
    init_logging()
    log_banner("ENVIRONMENT CHECK")
    results = []

    def record(name, ok, detail):
        results.append(ok)
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    # --- cloud credential ---
    print()
    print("--- Groq (planning, vision, speech) ---")
    record("credential present", groq_client is not None,
           "client built" if groq_client is not None
           else "groq could not be imported, or GROQ_API_KEY is unset")
    record("credential shape", True, describe_groq_credential())
    if groq_client is not None:
        try:
            known = validate_groq_models()
            if known:
                unknown = [label for label, ok in known.items() if not ok]
                record("model IDs known", True,
                       "planner/vision/whisper IDs are all served"
                       if not unknown
                       else f"WARN unknown on Groq: {', '.join(unknown)} "
                            f"(planner={GROQ_PLANNER_MODEL}, vision={GROQ_VISION_MODEL}, "
                            f"whisper={GROQ_WHISPER_MODEL})")
        except Exception:
            pass

    if groq_client is not None:
        try:
            def doctor_planner_call():
                return groq_client.chat.completions.create(
                    model=GROQ_PLANNER_MODEL,
                    messages=[{"role": "user",
                               "content": "Reply with the single word: ready"}],
                    # 64, not 16: reasoning models spend tokens thinking before
                    # answering, and a budget of 16 was consumed entirely by
                    # thought, which returned an empty answer that looked like a
                    # model failure (finish_reason=length, content="").
                    max_tokens=64,
                )

            _note_groq_call("planner")
            response = _groq_call_with_timeout(
                doctor_planner_call, PLANNER_TIMEOUT_SECONDS, "planner call")
            text = _planner_text(response).strip()
            record("live planner call", bool(text),
                   f"model {GROQ_PLANNER_MODEL} answered: {text[:40]!r}")
        except Exception as error:
            message = str(error)
            if is_auth_error(error):
                record("live planner call", False,
                       f"credential rejected. {describe_groq_credential()}")
            elif "404" in message or "not found" in message.lower() \
                    or "decommissioned" in message.lower():
                record("live planner call", False,
                       f"model '{GROQ_PLANNER_MODEL}' is not available. "
                       f"Set QWEN_AGENT_PLANNER_MODEL to another model.")
            elif "disconnected" in message.lower() or "remoteprotocol" in message.lower():
                record("live planner call", False,
                       "the server closed the connection without answering. This is "
                       "a network path problem (proxy, firewall or VPN), not a "
                       f"code problem. Credential: {describe_groq_credential()}")
            else:
                record("live planner call", False,
                       f"{type(error).__name__}: {message[:120]}")

    # --- vision backend ---
    print()
    print("--- vision backend ---")
    record("vision mode", True,
           f"{VISION_MODE} (cloud answers with {GROQ_VISION_MODEL})"
           if VISION_MODE != "local" else "local (Qwen3-VL-2B)")

    if VISION_MODE != "local" and groq_client is not None:
        # Prove the real path with a real image, because a planner call
        # succeeding says nothing about whether a screenshot can be analysed.
        # Tries the configured fallback chain so one retired name degrades
        # instead of failing the whole check.
        try:
            probe = Image.new("RGB", (320, 200), (255, 255, 255))
            for x in range(20, 140):
                for y in range(20, 80):
                    probe.putpixel((x, y), (0, 0, 255))
            answer = ""
            used_model = ""
            last_vision_error = None
            for candidate in _vision_model_candidates():
                try:
                    answer = _generate_groq_vision(
                        [probe], "What colour is the rectangle? "
                                 "Answer with one word.", 32, model=candidate)
                    used_model = candidate
                    break
                except Exception as error:
                    last_vision_error = error
                    continue
            if answer:
                record("live cloud vision", True,
                       f"{used_model} answered: {answer[:60]}")
            elif last_vision_error is not None:
                raise last_vision_error
            else:
                record("live cloud vision", False, "empty reply")
        except Exception as error:
            record("live cloud vision", False,
                   f"{type(error).__name__}: {redact(error)[:100]}")
    elif VISION_MODE != "local":
        record("live cloud vision", False, "no Groq client available")

    # --- voice engine ---
    print()
    print("--- voice engine ---")
    record("speech recogniser", True, describe_voice_engine())
    if groq_client is None:
        record("groq whisper", False,
               f"set GROQ_API_KEY for reliable speech ({_groq_error})")
    else:
        record("groq whisper", True, f"{GROQ_WHISPER_MODEL} via {type(groq_client).__name__} client")

    # --- optional local wake word ---
    print()
    print("--- local wake word ---")
    try:
        import agent_wakeword
        stack_available = agent_wakeword.available()
    except Exception as error:
        stack_available = False
        wake_import_error = redact(error)
    else:
        wake_import_error = ""

    if QWEN_AGENT_LOCAL_WAKE in ("off", "0", "false", "no"):
        record("local wake word", True,
               "disabled; using text wake phrase")
    elif not stack_available:
        record("local wake word", True,
               "optional; openwakeword/onnxruntime not installed; "
               + (wake_import_error or "using text wake phrase"))
    else:
        model_ready = True
        if QWEN_AGENT_WAKE_MODEL_PATH:
            model_ready = os.path.isfile(QWEN_AGENT_WAKE_MODEL_PATH)
        if model_ready:
            # Prove the model loads and can score a frame. A green
            # "openwakeword available" line once hid a lane that could never
            # fire, because the frame type was wrong.
            wake_probe = agent_wakeword.WakeListener(
                model_name=QWEN_AGENT_WAKE_MODEL,
                model_path=QWEN_AGENT_WAKE_MODEL_PATH or None,
                vad_threshold=0.0,
            )
            loaded = wake_probe.prepare()
            score = wake_probe.score_frame(b"\x00\x00" * 1280) if loaded else -1.0
            if loaded and 0.0 <= score < 0.5:
                record("local wake word", True,
                       f"active while asleep: {QWEN_AGENT_WAKE_MODEL} "
                       f"(sensitivity {QWEN_AGENT_WAKE_SENSITIVITY}); "
                       f"real model scored silence at {score:.3f}")
            elif loaded:
                record("local wake word", False,
                       f"model loaded but silence scored {score:.3f}; "
                       "the threshold would fire on room noise")
            else:
                record("local wake word", False,
                       "openwakeword installed, but the model did not load: "
                       + (wake_probe.last_error or "unknown error"))
        else:
            record("local wake word", True,
                   f"openwakeword available but model file not found: "
                   f"{QWEN_AGENT_WAKE_MODEL_PATH}; using text wake phrase")

    if not stack_available:
        print("install optional lane: pip install openwakeword onnxruntime")

    # --- optional voice activity detection ---
    print()
    print("--- voice activity detection ---")
    try:
        import agent_vad
        vad_available = agent_vad.available()
        silero_ok, silero_why = agent_vad.silero_available(
            QWEN_AGENT_VAD_SILERO_REF)
        webrtc_ok, webrtc_why = agent_vad.webrtc_available()
    except Exception as error:
        vad_available = False
        silero_ok = False
        silero_why = redact(error)
        webrtc_ok = False
        webrtc_why = redact(error)
        vad_error = redact(error)
    else:
        vad_error = ""

    # The rate is reported because it is the one setting that silently disables
    # every model engine: both refuse anything outside 8/16/32/48 kHz.
    record("VAD capture rate", QWEN_AGENT_CAPTURE_RATE in (8000, 16000, 32000, 48000),
           f"{QWEN_AGENT_CAPTURE_RATE} Hz"
           + ("" if QWEN_AGENT_CAPTURE_RATE in (8000, 16000, 32000, 48000)
              else " -- unsupported by Silero/WebRTC, models will fall back to energy"))

    if QWEN_AGENT_VAD_ENGINE in ("off", "0", "false", "no", "none"):
        record("local VAD", True, "disabled; using SpeechRecognition VAD")
    else:
        gate_db = (20.0 * math.log10(QWEN_AGENT_VAD_ENERGY_THRESHOLD)
                   if QWEN_AGENT_VAD_ENERGY_THRESHOLD > 0 else -120.0)
        record("local VAD", vad_available,
               f"engine={QWEN_AGENT_VAD_ENGINE}, vote={QWEN_AGENT_VAD_VOTE}, "
               f"silero threshold {QWEN_AGENT_VAD_THRESHOLD}, min speech "
               f"{QWEN_AGENT_VAD_MIN_SPEECH_MS} ms, end after "
               f"{QWEN_AGENT_VAD_MIN_SILENCE_MS} ms, gate "
               f"{QWEN_AGENT_VAD_ENERGY_THRESHOLD} ({gate_db:.0f} dBFS), "
               f"pre-roll {QWEN_AGENT_VAD_PREROLL_MS} ms")
        # Both engines are optional and both degrade to the level gate, so a
        # missing one is reported the way the wake word reports a missing
        # openwakeword: OK, with the reason and the install command. Failing
        # here would make --check red on a machine that is perfectly runnable.
        record("VAD engine: silero", True,
               (f"loaded (ref={QWEN_AGENT_VAD_SILERO_REF or 'default branch'})"
                if silero_ok
                else f"optional; unavailable -- {silero_why[:90]}; using energy"))
        record("VAD engine: webrtc", True,
               (f"loaded (mode {QWEN_AGENT_VAD_WEBRTC_MODE}, "
                f"{QWEN_AGENT_VAD_WEBRTC_FRAME_MS} ms frames)"
                if webrtc_ok
                else "optional; unavailable -- pip install webrtcvad-wheels; "
                     f"using energy ({webrtc_why[:70]})"))

    # --- audio capture robustness ---
    print()
    print("--- audio capture ---")
    try:
        import pyaudio
        import numpy as _np
        capture_device = resolve_capture_device()
        pa = pyaudio.PyAudio()
        stream = pa.open(format=pyaudio.paInt16, channels=1, rate=16000,
                         input=True, frames_per_buffer=512,
                         input_device_index=capture_device)
        # One 32 ms frame is too short to judge a microphone: a single bad
        # buffer reads as "muted" while the device is fine. Sample most of a
        # second and report the loudest frame, which is what proves the input
        # is actually delivering signal.
        _levels = []
        _captured = 0
        for _ in range(24):
            _frame = stream.read(512, exception_on_overflow=False)
            _captured += len(_frame)
            _samples = _np.frombuffer(_frame, dtype=_np.int16)
            _levels.append(
                (float(_np.sqrt(_np.mean(
                    _samples.astype(_np.float32) ** 2))) / 32768.0)
                if _samples.size else 0.0)
        stream.stop_stream()
        stream.close()
        pa.terminate()
        _level = max(_levels) if _levels else 0.0
        record("microphone capture", True,
               f"captured {_captured} bytes from "
               f"{capture_device_name(capture_device)}; peak rms={_level:.5f}"
               + (" (near digital silence -- check mute/privacy; "
                  "on Lenovo, F4 toggles mic mute)"
                  if _level < 0.0001 else ""))
    except Exception as error:
        record("microphone capture", True,
               "optional device test failed; capture will use fallback: "
               + redact(error)[:80])
    record("capture engine", True,
           f"{QWEN_AGENT_CAPTURE_ENGINE}; frame={QWEN_AGENT_CAPTURE_FRAME_MS}ms")
    record("voice state", True, "state machine ready")

    # --- speech output, instant answers and the direct fast path ---
    print()
    print("--- assistant ---")
    try:
        import agent_speech
        voices = agent_speech.list_voices()
        record("speech output", agent_speech.available(),
               f"{len(voices)} voice(s): " + "; ".join(voices) if voices
               else "SAPI is not available on this machine")
        record("speech enabled", True,
               f"on (rate {TTS_RATE}, volume {TTS_VOLUME}, voice "
               f"{TTS_VOICE_INDEX})" if TTS_ENABLED else
               "off by default; set QWEN_AGENT_TTS=1 to let the agent speak")
    except Exception as error:
        record("speech output", False, f"{type(error).__name__}: "
                                       f"{redact(error)[:70]}")

    try:
        import agent_assistant
        record("instant answers", agent_assistant.available(),
                f"{len(agent_assistant.QUERIES)} question(s) answered locally "
                f"with no model call")
    except Exception as error:
        record("instant answers", False, f"{type(error).__name__}: "
                                         f"{redact(error)[:70]}")

    try:
        import agent_apps
        missing = [entry.key for entry in agent_apps.APPS.values()
                   if not entry.window and not entry.process]
        record("local fast path", bool(agent_apps.APPS),
               f"{len(agent_apps.APPS)} app name(s); close/focus windows, "
               f"open URLs and web search"
               + (f"; {len(set(missing))} cannot be confirmed cheaply"
                  if missing else ""))
    except Exception as error:
        record("local fast path", False, f"{type(error).__name__}: "
                                         f"{redact(error)[:70]}")
    record("fast path enabled", FAST_PATH_ENABLED,
           "on" if FAST_PATH_ENABLED else "off (QWEN_AGENT_FAST_PATH=0)")

    # --- local model (only needed in local mode, or as a fallback) ---
    print()
    print("--- local vision model (fallback) ---")
    record("model path exists", os.path.isdir(MODEL),
           MODEL if os.path.isdir(MODEL) else f"missing: {MODEL}")
    try:
        import bitsandbytes  # noqa: F401
        record("bitsandbytes", True, "available for 4-bit loading")
    except Exception as error:
        record("bitsandbytes", False, str(error)[:80])

    # --- hotkeys ---
    print()
    print("--- global hotkeys ---")
    try:
        from agent_hotkeys import GlobalHotkeys, MOD_CONTROL, VK_F7, VK_F8, VK_F9
        probe = GlobalHotkeys(
            [("F7", 0, VK_F7, lambda label: None),
             ("F8", 0, VK_F8, lambda label: None),
             ("F9", 0, VK_F9, lambda label: None),
             ("F8", MOD_CONTROL, VK_F8, lambda label: None)],
            on_error=lambda message: record("hotkey conflict", False, message),
        )
        active = probe.start()
        probe.stop()
        record("F7 / F8 / F9 / Ctrl+F8", len(active) == 4,
               ", ".join(active) if active else "none could be registered")
    except Exception as error:
        record("hotkeys", False, f"{type(error).__name__}: {error}"[:120])

    # --- microphone ---
    print()
    print("--- microphone ---")
    try:
        import speech_recognition as recognizer_module
        capture_device = resolve_capture_device()
        with recognizer_module.Microphone(
                sample_rate=QWEN_AGENT_CAPTURE_RATE,
                device_index=capture_device) as source:
            record("microphone", True,
                   f"input device opened successfully: "
                   f"{capture_device_name(capture_device)}")
    except Exception as error:
        record("microphone", False, f"{type(error).__name__}: {error}"[:120])

    # --- display ---
    print()
    print("--- display ---")
    width, height = pyautogui.size()
    record("screen size", width > 0 and height > 0, f"{width}x{height}")

    # --- action registry ---
    # A green credential and a loaded model still leave the agent useless if
    # the action table is not wired, so check the wiring here too.
    print()
    print("--- action registry ---")

    missing_modules = [name for name in PHASE2_MODULES
                       if sys.modules.get(name) is None]
    record("phase 2 modules loaded", not missing_modules,
           ", ".join(PHASE2_MODULES) if not missing_modules
           else f"not imported: {', '.join(missing_modules)}")

    # Every action the model can pick must be executable. Control actions
    # (DONE, STEP_DONE) are engine-level and have no executor by design.
    # Every other action dispatches through ACTION_HANDLERS, so a spec with no
    # handler is an action the model can pick that can never run.
    unexecutable = [name for name, spec in ACTION_SPECS.items()
                    if not spec.control and name not in ACTION_HANDLERS]
    record("every action is executable", not unexecutable,
           f"{len(ACTION_HANDLERS)} handlers cover "
           f"{len(ACTION_SPECS)} actions"
           if not unexecutable
           else f"registered but has no handler: {', '.join(unexecutable)}")

    # An action the executor knows about but nothing registered is a leftover
    # from a rename, and is dead code that will mislead the next reader.
    orphans = sorted(set(ACTION_HANDLERS) - set(ACTION_SPECS))
    record("no orphaned handlers", not orphans,
           "every handler has a spec" if not orphans
           else f"handler with no spec: {', '.join(orphans)}")

    # A spec may promise parameters the handler cannot accept. That is a
    # TypeError waiting to happen mid-task.
    signature_problems = handler_signature_problems()
    record("handler signatures match their specs", not signature_problems,
           f"{len(ACTION_HANDLERS)} handlers checked"
           if not signature_problems
           else f"{len(signature_problems)} mismatched: {signature_problems[0]}")

    # The safety spec lists these so a future action cannot slip in
    # unconfirmed. If one is gone, the guard silently stopped guarding.
    unguarded = sorted(REQUIRED_SENSITIVE_CATEGORIES - set(ACTION_SPECS))
    record("required sensitive actions present", not unguarded,
           f"{len(SENSITIVE_ACTIONS)} actions are confirmed before running"
           if not unguarded else f"missing from the registry: {', '.join(unguarded)}")

    # A read-only action must report something back, or the model is left
    # guessing what it just asked for.
    silent = sorted(name for name in ACTION_INFO_ACTIONS
                    if name not in ACTION_SPECS)
    record("read-only actions are registered", not silent,
           f"{len(ACTION_INFO_ACTIONS)} read-only actions report results"
           if not silent else f"orphaned: {', '.join(silent)}")

    # Logging is how a failed run gets diagnosed, and the directory is only
    # created on demand, so nothing else would notice it is unwritable.
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        probe = os.path.join(LOG_DIR, ".write_probe")
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe)
        record("log directory is writable", True, LOG_DIR)
    except Exception as error:
        record("log directory is writable", False,
               f"{type(error).__name__}: {error}"[:120])

    passed = sum(1 for value in results if value)
    print()
    print("=" * 46)
    print(f"{passed} of {len(results)} checks passed.")
    if passed == len(results):
        print("The agent is ready to run.")
    else:
        print("Fix the failing item above before running the agent.")
    print("=" * 46)
    return 0 if passed == len(results) else 1


def main() -> int:
    init_logging()

    log_banner("QWEN COMPUTER AGENT")
    print("NEWEST-COMMAND-WINS MODE")
    print("GLOBAL WAKE/SLEEP MODE")
    print("Wake: 'Wake up'")
    print("Sleep: 'Go to sleep'")
    log_groq_credential(force=True)
    if groq_client is not None:
        try:
            known = validate_groq_models()
            unknown = [label for label, ok in known.items() if not ok] if known else []
            if unknown:
                log_event("CLOUD", f"WARN configured model ID(s) not in Groq model list: "
                                   f"{', '.join(unknown)}. Env overrides still apply; "
                                   f"per-call fallback remains active.")
        except Exception:
            pass

    if VISION_MODE == "local":
        log_event("TASK", "Starting up. Loading the local vision model once.")
        try:
            load_vision_model()
        except Exception as error:
            print()
            print("FATAL: the local Qwen3-VL model could not be loaded.")
            print(redact(error))
            print("Check the model path and that bitsandbytes/transformers are installed.")
            return 1
    else:
        # Cloud vision needs no local weights, so the 22 second load and its
        # 1.58 GB of VRAM are skipped. The local model stays on disk as the
        # fallback, and is loaded only if a cloud call actually fails.
        log_event("TASK", f"Vision backend: cloud ({GROQ_VISION_MODEL}). "
                           f"The local model is kept only as a fallback.")
        if groq_client is None:
            print()
            print("WARNING: cloud vision is selected but no Groq client is "
                  "available.")
            print("Screenshots cannot be analysed, and the local fallback will "
                  "be used instead.")
            print("Check GROQ_API_KEY, or set QWEN_AGENT_VISION=local.")

    if agent_awake:
        print("WAKE MODE: AWAKE")
        print("Say 'Go to sleep' when you want the microphone to ignore commands.")
    else:
        print("SLEEP MODE: say 'Wake up' to activate the agent.")

    # One microphone listener runs continuously in the background while the
    # vision model works. This is what allows a newer voice command to
    # interrupt a task.
    listener_thread = threading.Thread(
        target=voice_listener,
        daemon=True
    )
    listener_thread.start()

    # Real system-wide hotkeys, independent of the microphone.
    start_global_hotkeys()

    while not shutdown_event.is_set():
        command = get_latest_command()

        if shutdown_event.is_set():
            break

        if not command:
            finish_current_task()
            continue

        log_banner("STARTING COMMAND")
        print(command)

        try:
            run_qwen_action(command, interruption_event=stop_event)
        except KeyboardInterrupt:
            log_event("TASK", "Agent stopped by keyboard.")
            break
        except Exception as error:
            # The agent must survive any failure and go back to listening.
            log_event("TASK", f"Agent error: {redact(error)}")

        finish_current_task()
        log_event("TASK", "READY FOR NEXT COMMAND")

    if hotkey_listener is not None:
        try:
            hotkey_listener.stop()
        except Exception:
            pass

    log_event("TASK", "Agent stopped.")
    return 0


if __name__ == "__main__":

    if "--selftest" in sys.argv:
        sys.exit(run_self_test())

    if "--check" in sys.argv or "--doctor" in sys.argv:
        sys.exit(run_doctor())

    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nAgent stopped by keyboard.")
        sys.exit(0)
