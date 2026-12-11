"""
Qwen Computer Agent - speech output
===================================

Text to speech for a voice-driven agent, using Windows SAPI directly. No cloud
service, no key, no network call: this runs on the machine and costs nothing.

Two things make this harder than calling a speech API, and both are handled
here rather than left for the caller to discover.

1. Synthesis blocks. Saying one sentence takes one to three seconds, and the
   task loop cannot be held up for that. Everything goes through a background
   thread and a queue, so speak() returns immediately and the agent keeps
   working while it talks.

2. The microphone is always open. This agent has to keep listening so a new
   command can interrupt a running task, and the microphone is a room
   microphone. Speech played out of the speakers is therefore picked straight
   back up, transcribed, and treated as something the user said. That is not a
   cosmetic bug: the agent will hear itself say "yes" and approve its own
   deletion.

   So speech output takes a lock that the voice listener must hold while it
   captures and transcribes. Speaking excludes listening, and the exclusion ends
   a moment after the audio stops, because a speaker's tail is still in the
   room when the last sample is played.
"""

import queue
import threading
import time
from typing import List, Optional

try:
    import win32com.client  # type: ignore
    _HAVE_SAPI = True
except Exception:
    _HAVE_SAPI = False


def sapi_rate(words_per_minute: int) -> int:
    """
    Map words per minute to the SAPI -10..10 rate scale.

    SAPI's neutral rate is 0, which is roughly 175 wpm on the usual Windows
    voice, and one step is about 25 wpm. The old expression was
    ``rate - 175 // 10``; floor division binds before subtraction, so the
    default 175 became 158 and then clamped to 10. Every utterance ran at the
    maximum rate instead of normal speed.
    """
    try:
        wpm = int(words_per_minute)
    except (TypeError, ValueError):
        wpm = 175
    return max(-10, min(10, int(round((wpm - 175) / 25.0))))


class _Speaker:
    """A SAPI voice. Created lazily, on the thread that talks, never shared."""

    def __init__(self, rate: int = 175, volume: int = 100, voice_index: int = 0):
        self.rate = rate
        self.volume = volume
        self.voice_index = voice_index
        self._voice = None

    def _build(self):
        if self._voice is not None:
            return self._voice
        if not _HAVE_SAPI:
            raise RuntimeError("pywin32 is not available, so no speech output")

        voice = win32com.client.Dispatch("SAPI.SpVoice")

        # Volume is the SAPI 0-100 scale. Setting it before choosing a voice
        # avoids a brief blast of default volume on some builds.
        voice.Volume = max(0, min(100, self.volume))
        voice.Rate = sapi_rate(self.rate)

        try:
            tokens = voice.GetVoices()
            count = tokens.Count
            if count:
                index = self.voice_index if 0 <= self.voice_index < count else 0
                voice.Voice = tokens.Item(index)
        except Exception:
            # A machine with no enumerated voices still speaks with the default.
            pass

        self._voice = voice
        return voice

    def say(self, text: str) -> None:
        self._build().Speak(text, 0)   # 0 = synchronous, we are on our own thread

    def stop(self) -> None:
        if self._voice is None:
            return
        try:
            self._voice.Speak("", 2)   # 2 = purge, do not wait
        except Exception:
            pass


class Speaker:
    """
    The speech queue.

    Only the latest thing said matters for a voice assistant, so the queue holds
    at most one pending item. A new utterance replaces anything not yet spoken
    rather than queueing behind it, which is what makes interrupting feel
    responsive: if the agent is three sentences into a summary and the user
    talks, the summary stops and the new reply is what gets said.
    """

    def __init__(self, rate: int = 175, volume: int = 100, voice_index: int = 0):
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=1)
        self._speaker = _Speaker(rate, volume, voice_index)
        self._stopped = False

        # Held while audio is playing. The voice listener acquires it before
        # capturing, so the two can never overlap. This single lock is the
        # entire echo-suppression mechanism.
        self.listening_lock = threading.Lock()

        self._current_lock = threading.Lock()
        self._current: Optional[str] = None

        # Outstanding = queued plus playing. say() counts an utterance before
        # it becomes visible to the worker, and every path that finishes or
        # drops one counts it out again. A bounded drain can therefore not
        # return early just because the worker has not dequeued it yet.
        self._idle = threading.Condition()
        self._outstanding = 0

        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="speech")
        self._thread.start()

    def _settle(self) -> None:
        """Mark one queued or playing utterance as no longer outstanding."""
        with self._idle:
            if self._outstanding > 0:
                self._outstanding -= 1
            self._idle.notify_all()

    def _drop_pending(self) -> bool:
        """Drop one not-yet-spoken item, or return False when none is queued."""
        try:
            self._queue.get_nowait()
        except queue.Empty:
            return False
        self._settle()
        return True

    # -- public API ----------------------------------------------------------

    def say(self, text: str) -> None:
        """
        Speak text as soon as possible. Returns immediately.

        Never raises: speech is a convenience, and a failure to talk must not
        be allowed to take down a task that is otherwise fine.
        """
        if self._stopped or not text or not str(text).strip():
            return

        text = _shorten_for_speech(str(text))

        # Purge anything not yet spoken, so a stale line cannot follow a fresh
        # one. Done without blocking if the queue is occupied.
        self._speaker.stop()
        # Count the new item before the worker can see it. If the queue is
        # full, the replaced item is settled as well, so a bounded drain never
        # waits for speech that will never happen.
        with self._idle:
            self._outstanding += 1
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            self._drop_pending()
            try:
                self._queue.put_nowait(text)
            except queue.Full:
                self._settle()

    def shut_up(self) -> None:
        """Stop immediately and forget anything pending."""
        self._speaker.stop()
        self._current = None
        while self._drop_pending():
            pass

    @property
    def is_speaking(self) -> bool:
        return self._current is not None

    def wait_until_idle(self, timeout: float) -> bool:
        """
        Wait until nothing is queued or playing, at most ``timeout`` seconds.

        Returns True when the speaker is idle and False when the bound expired.
        This exists for callers that must not start a clock while their prompt
        is still holding the listening lock. It deliberately waits on the
        outstanding count rather than ``is_speaking``: the latter is false in
        the gap between ``say()`` returning and the worker dequeuing the item,
        which is exactly when an early return would be wrong.
        """
        try:
            remaining = max(0.0, float(timeout))
        except (TypeError, ValueError):
            remaining = 0.0
        deadline = time.monotonic() + remaining
        with self._idle:
            while self._outstanding:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._idle.wait(left)
            return True

    # -- worker --------------------------------------------------------------

    def _run(self) -> None:
        while not self._stopped:
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if text is None:
                break

            with self._current_lock:
                self._current = text

            # The lock is the echo suppression. Held across the audio, and
            # deliberately across a short tail afterwards, because the room is
            # still full of the last words when the speaker stops.
            try:
                with self.listening_lock:
                    self._speaker.say(text)
                    time.sleep(0.25)
            except Exception:
                pass
            finally:
                with self._current_lock:
                    self._current = None
                self._settle()

    def stop(self) -> None:
        self._stopped = True
        self.shut_up()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass


def _shorten_for_speech(text: str) -> str:
    """
    Make text worth hearing.

    A screen is a bad script for an ear. This trims the output to what a person
    would actually say, because a result read verbatim out of a log is slow to
    listen to and easy to mishear. Deliberately simple: no attempt at natural
    language, just the mechanical parts that never help spoken aloud.
    """
    text = " ".join(str(text).split())
    for noise in ("[OK  ]", "[FAIL]", "[TASK]", "[DIRECT]", "[SAFETY]", "[ERROR]"):
        text = text.replace(noise, " ")

    # Cap the length. Anything longer than this is a log line, not a reply.
    if len(text) > 300:
        text = text[:297].rstrip() + "..."

    return text.strip()


_speaker: Optional[Speaker] = None
_speaker_failed = ""


def get_speaker() -> Optional[Speaker]:
    """The shared speaker, or None when speech is unavailable."""
    global _speaker, _speaker_failed
    if _speaker is not None:
        return _speaker
    if _speaker_failed:
        return None
    try:
        _speaker = Speaker(rate=175, volume=100)
    except Exception as error:
        _speaker_failed = str(error)
        _speaker = None
    return _speaker


def configure(rate: int, volume: int, voice_index: int) -> Optional[Speaker]:
    """Build the speaker with the configured voice settings."""
    global _speaker, _speaker_failed
    try:
        _speaker = Speaker(rate=rate, volume=volume, voice_index=voice_index)
        return _speaker
    except Exception as error:
        _speaker_failed = str(error)
        _speaker = None
        return None


def available() -> bool:
    """True when this machine can speak."""
    if not _HAVE_SAPI:
        return False
    try:
        import win32com.client  # noqa: F401
        return True
    except Exception:
        return False


def list_voices() -> List[str]:
    """Names of the installed voices, for diagnostics."""
    if not _HAVE_SAPI:
        return []
    try:
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        tokens = voice.GetVoices()
        return [tokens.Item(index).GetDescription()
                for index in range(tokens.Count)]
    except Exception:
        return []


def shutdown() -> None:
    global _speaker
    if _speaker is not None:
        _speaker.stop()
        _speaker = None
