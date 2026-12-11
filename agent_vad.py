"""
Voice activity detection for the Qwen computer agent, with more than one engine.

Three engines are available and they are not interchangeable:

``energy``
    Root mean square of the samples. It costs microseconds and it has no idea
    what speech sounds like, so its only job is to answer "is this frame even
    possibly speech?" cheaply enough to sit in front of the other two.

``webrtc``
    Google's GMM detector, the one every VoIP stack uses. Needs 10/20/30 ms
    frames at 8/16/32/48 kHz and nothing else.

``silero``
    A small neural detector. Better than the other two on noise, but it is an
    LSTM: it is only correct when the recurrent state carries across frames,
    so it is driven as a stream rather than as independent one-shot calls.

Whichever is active, the module degrades rather than fails. A missing optional
package, an unsupported sample rate or a model that will not download all end
up as an engine reporting itself unavailable, never as an exception escaping
into the voice loop.
"""

import struct
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# An engine named by any of these is a pass-through: the audio is handed back
# untouched and no detection happens at all.
OFF_ENGINES = ("off", "0", "false", "no", "none")

# Every rate the WebRTC detector accepts. Silero accepts 8000 and 16000 only.
SUPPORTED_RATES = (8000, 16000, 32000, 48000)
SILERO_RATES = (8000, 16000)


@dataclass
class VadResult:
    has_speech: bool
    speech_ratio: float
    audio_bytes: Optional[bytes]
    sample_rate: int
    sample_width: int
    # The fields below are new. They default, so every existing positional and
    # keyword construction of the first five still works.
    engine: str = "auto"
    level: float = 0.0
    votes: Dict[str, bool] = field(default_factory=dict)
    # Microphone health. ``read_failures`` is the number of consecutive
    # stream.read/open errors at the end of this capture; a successful,
    # non-empty read resets it. ``stream_error`` names the last failure, so a
    # caller can tell a dead device from genuine silence. ``frames_read`` is
    # evidence that the stream actually delivered audio.
    frames_read: int = 0
    read_failures: int = 0
    stream_error: str = ""


@dataclass
class FrameResult:
    """What one pushed chunk did to the streaming state."""

    speech_now: bool = False
    # Bytes that were fed to the engines as context before the current chunk.
    # The caller should prepend them so the leading phoneme is not clipped.
    preroll: bytes = b""
    votes: Dict[str, bool] = field(default_factory=dict)
    level: float = 0.0


@dataclass
class Verdict:
    t_start_ms: float
    t_end_ms: float
    is_speech: bool
    score: float = 1.0


# ---- shared sample maths ----------------------------------------------------


def _pcm_to_samples(raw: bytes, sample_width: int) -> list:
    """Raw int16/uint8 samples, unscaled."""
    if sample_width == 2:
        count = len(raw) // 2
        return list(struct.unpack("<" + "h" * count, raw[:count * 2]))
    if sample_width == 1:
        return [value - 128 for value in raw]
    if sample_width == 4:
        count = len(raw) // 4
        return list(struct.unpack("<" + "i" * count, raw[:count * 4]))
    return []


def _pcm_to_float(raw: bytes, sample_width: int) -> list:
    """
    Samples scaled to roughly [-1.0, 1.0].

    The old energy path compared a raw int16 RMS against a threshold of 0.01,
    and full scale for int16 is 32768. That made the threshold three ten-
    thousandths of full scale, so every non-zero signal in the room passed,
    including a -65 dBFS hiss. Anything that wants a level has to use this.
    """
    scale = float(2 ** (8 * sample_width - 1))
    if scale <= 0:
        return []
    return [value / scale for value in _pcm_to_samples(raw, sample_width)]


def _rms(samples) -> float:
    if not samples:
        return 0.0
    return (sum(sample * sample for sample in samples) / len(samples)) ** 0.5


def _normalized_rms(raw: bytes, sample_width: int) -> float:
    """Level of a frame, 0.0 to 1.0, using numpy when it is installed."""
    if not raw:
        return 0.0
    try:
        import numpy as np

        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sample_width)
        if dtype is not None:
            samples = np.frombuffer(raw, dtype=dtype).astype(np.float64)
            if sample_width == 1:
                samples = samples - 128.0
            scale = float(2 ** (8 * sample_width - 1))
            return float(np.sqrt(np.mean(samples * samples)) / scale)
    except Exception:
        pass
    return _rms(_pcm_to_float(raw, sample_width))


def _dbfs(level: float) -> float:
    """Full-scale-relative level, for logging."""
    import math

    if level <= 0:
        return -120.0
    return 20.0 * math.log10(level)


def frames_needed(frame_ms: int, sample_rate: int, sample_width: int = 2) -> int:
    """Bytes in one frame of the given duration."""
    samples = int(sample_rate * frame_ms / 1000.0)
    return samples * sample_width


# ---- the engine interface ---------------------------------------------------


class VadEngine:
    """
    A streaming detector.

    ``push`` is fed whatever the capture loop produces and answers one question:
    does this engine currently consider the audio to contain speech? Engines
    that need a specific frame length buffer internally and report their last
    completed decision until the next one lands.
    """

    name = "base"

    def needs(self) -> Dict:
        return {
            "rates": SUPPORTED_RATES,
            "frame_ms": (10, 20, 30),
            "sample_width": 2,
        }

    def available(self) -> Tuple[bool, str]:
        return False, "not implemented"

    def push(self, chunk: bytes) -> bool:
        return False

    def reset(self) -> None:
        return None


class EnergyAdapter(VadEngine):
    """Cheap level test. Gates the others; never trusted on its own."""

    name = "energy"

    def __init__(self, threshold: float = 0.02):
        self.threshold = max(0.0, float(threshold))

    def needs(self) -> Dict:
        return {"rates": SUPPORTED_RATES, "frame_ms": None, "sample_width": 2}

    def available(self) -> Tuple[bool, str]:
        return True, ""

    def set_threshold(self, threshold: float) -> None:
        self.threshold = max(0.0, float(threshold))

    def push(self, chunk: bytes) -> bool:
        return _normalized_rms(chunk, 2) >= self.threshold


class WebRtcAdapter(VadEngine):
    """
    Google's GMM detector, via the prebuilt webrtcvad-wheels package.

    It answers "voiced or unvoiced", not "speech or noise", and the difference
    matters here. Measured on this machine at mode 1, it classifies broadband
    white noise as *voiced* at every amplitude from +-5 to +-300 and rejects
    only digital silence and a DC constant -- its GMM was trained on speech, and
    noise resembles it enough spectrally. So this adapter must never be the
    thing that decides silence. It is useful for the opposite question, telling
    a talking person apart from a machine, and the level gate runs in front of
    it. At 11.6 us per 20 ms frame it is also the cheapest engine here, cheaper
    than the gate itself.
    """

    name = "webrtc"

    def __init__(self, mode: int = 1, frame_ms: int = 20,
                 sample_rate: int = 16000):
        self.mode = max(0, min(3, int(mode)))
        if int(frame_ms) not in (10, 20, 30):
            frame_ms = 20
        self.frame_ms = int(frame_ms)
        self.sample_rate = int(sample_rate)
        self._vad = None
        self._need = frames_needed(self.frame_ms, self.sample_rate)
        self._buffer = bytearray()
        self._speech = False

    def available(self) -> Tuple[bool, str]:
        if self.sample_rate not in SUPPORTED_RATES:
            return False, (f"webrtc needs one of {SUPPORTED_RATES} Hz, "
                           f"capture is {self.sample_rate} Hz")
        try:
            import webrtcvad  # noqa: F401
        except Exception as error:
            return False, f"webrtcvad-wheels not installed ({error})"
        return True, ""

    def _ensure(self):
        if self._vad is None:
            import webrtcvad

            self._vad = webrtcvad.Vad(self.mode)
        return self._vad

    def push(self, chunk: bytes) -> bool:
        if not chunk:
            return self._speech
        self._buffer.extend(chunk)
        while len(self._buffer) >= self._need:
            frame = bytes(self._buffer[:self._need])
            del self._buffer[:self._need]
            try:
                self._speech = bool(self._ensure().is_speech(
                    frame, self.sample_rate))
            except Exception:
                # A detector that throws on one frame must not take the
                # listener down with it.
                self._speech = False
        return self._speech

    def reset(self) -> None:
        self._buffer.clear()
        self._speech = False


class SileroAdapter(VadEngine):
    """
    Silero, driven as a stream.

    The one-shot helper in silero-vad calls ``model.reset_states()`` every time
    it is invoked, and the old code invoked it once per 32 ms frame. That wiped
    the recurrent state 625 times across a 20 second capture, so every frame was
    scored as though it were the first frame of a stream. Here the state is
    reset once per utterance and then carried, which is both more accurate and
    measurably cheaper than the wrapper.
    """

    name = "silero"
    window_samples = 512

    def __init__(self, threshold: float = 0.5, ref: str = ""):
        self.threshold = max(0.0, min(1.0, float(threshold)))
        self.ref = ref or ""
        self._buffer = bytearray()
        self._prob = 0.0
        self._silence_run_ms = 0.0
        self.sample_rate = 16000
        self._note = ""

    def needs(self) -> Dict:
        return {"rates": SILERO_RATES, "frame_ms": None, "sample_width": 2}

    def available(self) -> Tuple[bool, str]:
        if self.sample_rate not in SILERO_RATES:
            return False, (f"silero needs one of {SILERO_RATES} Hz, "
                           f"capture is {self.sample_rate} Hz")
        model, _ = _load_silero(self.ref)
        if model is None:
            return False, self._note or "silero model unavailable"
        return True, ""

    def push(self, chunk: bytes) -> bool:
        if not chunk:
            return self._prob >= self.threshold
        model, _ = _load_silero(self.ref)
        if model is None:
            return False

        self._buffer.extend(chunk)
        width = self.window_samples * 2
        while len(self._buffer) >= width:
            window = bytes(self._buffer[:width])
            del self._buffer[:width]
            try:
                import torch

                tensor = torch.tensor(window, dtype=torch.float32).reshape(-1)
                with torch.inference_mode():
                    self._prob = float(model(tensor, self.sample_rate).item())
            except Exception as error:
                self._note = f"silero raised: {error}"
                return False

            # A little hysteresis inside the engine, so the trailing edge of a
            # word decays instead of snapping off on a single low frame.
            if self._prob >= self.threshold:
                self._silence_run_ms = 0.0
            else:
                self._silence_run_ms += 1000.0 * width / 2 / self.sample_rate

        if self._prob >= self.threshold:
            return True
        return self._silence_run_ms < 200.0

    def reset(self) -> None:
        self._buffer.clear()
        self._prob = 0.0
        self._silence_run_ms = 0.0
        model, _ = _load_silero(self.ref)
        if model is not None:
            try:
                model.reset_states()
            except Exception:
                pass


# ---- silero loading ---------------------------------------------------------

_silero_model = None
_silero_ref_used = ""
_silero_note = ""
_silero_lock = threading.Lock()


def _load_silero(ref: str = ""):
    """
    Load the Silero model once and keep it.

    The repo previously fetched ``zipball/master`` -- whatever the default
    branch happened to be at the time, with trust_repo=True, which means code
    from that branch is executed. A ref pins it.
    """
    global _silero_model, _silero_note, _silero_ref_used
    with _silero_lock:
        if _silero_model is not None and ref == _silero_ref_used:
            return _silero_model, None
        if _silero_model is not None and not ref:
            return _silero_model, None
        if _silero_note and not ref and _silero_model is None:
            return None, None
        try:
            import torch

            source = "snakers4/silero-vad"
            if ref:
                source = f"snakers4/silero-vad:{ref}"
            model, _utils = torch.hub.load(
                repo_or_dir=source,
                model="silero_vad",
                trust_repo=True,
                verbose=False,
            )
            _silero_model = model
            _silero_ref_used = ref
            _silero_note = ""
            return model, None
        except Exception as error:
            _silero_note = str(error)
            return None, None


def silero_available(ref: str = "") -> Tuple[bool, str]:
    """True when the Silero model can actually be loaded, not just imported."""
    model, _ = _load_silero(ref)
    if model is not None:
        return True, ""
    return False, _silero_note or "silero model unavailable"


def webrtc_available() -> Tuple[bool, str]:
    try:
        import webrtcvad  # noqa: F401
    except Exception as error:
        return False, f"webrtcvad-wheels not installed ({error})"
    return True, ""


def available() -> bool:
    """
    True when at least one model-based engine can plausibly run.

    Kept as a plain bool because run_self_test asserts on the type.
    """
    return silero_available()[0] or webrtc_available()[0]


# ---- one-shot analysis ------------------------------------------------------


def energy_vad(raw: bytes, sample_rate: int, sample_width: int,
               threshold: float = 0.02) -> VadResult:
    """Level test over a whole buffer. ``threshold`` is 0.0 to 1.0 of full scale."""
    level = _normalized_rms(raw, sample_width)
    has_speech = level >= threshold
    return VadResult(has_speech, 1.0 if has_speech else 0.0,
                     raw if has_speech else None, sample_rate, sample_width,
                     engine="energy", level=level, votes={"energy": has_speech})


def analyze_audio(raw: bytes, sample_rate: int, sample_width: int,
                  engine: str = "auto", threshold: float = 0.5,
                  min_speech_ms: int = 250,
                  energy_threshold: float = 0.02) -> VadResult:
    """
    Analyse a whole buffer with one engine.

    The dispatch here is the fix for the old behaviour. Previously ``auto`` fell
    through to the energy backend whenever Silero reported *no speech*, so a
    correct negative from the good engine was overwritten by a permissive one.
    Fallback now happens only when an engine cannot run at all.
    """
    engine_name = str(engine or "auto").strip().lower()

    if engine_name in OFF_ENGINES:
        return VadResult(True, 1.0, raw, sample_rate, sample_width,
                         engine="off", level=0.0, votes={})

    if engine_name == "energy":
        return energy_vad(raw, sample_rate, sample_width, energy_threshold)

    if engine_name == "webrtc":
        adapter = WebRtcAdapter(sample_rate=sample_rate)
        ok, why = adapter.available()
        if ok:
            speech = adapter.push(raw)
            return VadResult(speech, 1.0 if speech else 0.0,
                             raw if speech else None, sample_rate, sample_width,
                             engine="webrtc", level=_normalized_rms(raw, sample_width),
                             votes={"webrtc": speech})
        _note_once("webrtc", f"webrtc unavailable, using energy: {why}")

    if engine_name in ("silero", "auto"):
        adapter = SileroAdapter(threshold=threshold)
        adapter.sample_rate = int(sample_rate)
        ok, why = adapter.available()
        if ok:
            speech = adapter.push(raw)
            if speech or engine_name == "silero":
                return VadResult(speech, 1.0 if speech else 0.0,
                                 raw if speech else None, sample_rate,
                                 sample_width, engine="silero",
                                 level=_normalized_rms(raw, sample_width),
                                 votes={"silero": speech})
            # auto, and the model says no. That is an answer, not a failure.
            return VadResult(False, 0.0, None, sample_rate, sample_width,
                             engine="silero", level=_normalized_rms(raw, sample_width),
                             votes={"silero": False})
        _note_once("silero", f"silero unavailable, using energy: {why}")

    return energy_vad(raw, sample_rate, sample_width, energy_threshold)


def is_speech_frame(raw: bytes, sample_rate: int, sample_width: int,
                    engine: str = "auto", threshold: float = 0.5,
                    energy_threshold: float = 0.02) -> bool:
    """Score one microphone frame. Delegates; does not second-guess the engine."""
    return analyze_audio(raw, sample_rate, sample_width, engine=engine,
                         threshold=threshold,
                         energy_threshold=energy_threshold,
                         min_speech_ms=1).has_speech


_notes_seen = set()


def _note_once(key: str, message: str) -> None:
    if key in _notes_seen:
        return
    _notes_seen.add(key)
    _note_sink(message)


def _note_sink(message: str) -> None:
    try:
        import log_event  # type: ignore

        log_event("VOICE", message)
    except Exception:
        pass


# ---- streaming --------------------------------------------------------------


class StreamingVad:
    """
    Energy gate in front of the models, combined with an OR.

    The gate is deliberately one-directional: energy may skip the models on
    confident silence, but it can never declare speech. For an agent that
    drives a real desktop a wasted transcription is cheap and a missed command
    is the failure, so the ensemble is biased towards recall.
    """

    def __init__(self, engines: Optional[List[VadEngine]] = None,
                 vote: str = "or", onset_frames: int = 2,
                 hangover_ms: int = 200, min_silence_ms: int = 700,
                 frame_ms: int = 32, sample_rate: int = 16000,
                 sample_width: int = 2, energy_threshold: float = 0.02,
                 preroll_ms: int = 96):
        self.engines = list(engines or [])
        self.vote = str(vote or "or").strip().lower()
        self.onset_frames = max(1, int(onset_frames))
        self.hangover_ms = max(0, int(hangover_ms))
        self.min_silence_ms = max(0, int(min_silence_ms))
        self.frame_ms = max(1, int(frame_ms))
        self.sample_rate = int(sample_rate)
        self.sample_width = int(sample_width)
        self.energy_threshold = float(energy_threshold)
        self.preroll_ms = max(0, int(preroll_ms))

        self._pre = deque(maxlen=max(1, int(self.preroll_ms / self.frame_ms) + 1))
        self._positive_run = 0
        self._silence_ms = 0.0
        self._context_fed = False
        self.in_speech = False
        self.speech_ratio = 0.0
        self._frames = 0
        self._speech_frames = 0

    # -- construction helpers

    @classmethod
    def from_config(cls, engine: str = "auto", threshold: float = 0.5,
                    energy_threshold: float = 0.02, vote: str = "or",
                    onset_frames: int = 2, hangover_ms: int = 200,
                    min_silence_ms: int = 700, frame_ms: int = 32,
                    sample_rate: int = 16000, sample_width: int = 2,
                    preroll_ms: int = 96, webrtc_mode: int = 1,
                    webrtc_frame_ms: int = 20, silero_ref: str = ""):
        """Build the engine set named by ``engine``, skipping unavailable ones."""
        name = str(engine or "auto").strip().lower()
        engines = [EnergyAdapter(energy_threshold)]

        if name in ("auto", "webrtc"):
            webrtc = WebRtcAdapter(mode=webrtc_mode, frame_ms=webrtc_frame_ms,
                                   sample_rate=sample_rate)
            ok, why = webrtc.available()
            if ok:
                engines.append(webrtc)
            else:
                _note_once("webrtc", f"webrtc unavailable, using energy: {why}")

        if name in ("auto", "silero"):
            silero = SileroAdapter(threshold=threshold, ref=silero_ref)
            silero.sample_rate = int(sample_rate)
            ok, why = silero.available()
            if ok:
                engines.append(silero)
            else:
                _note_once("silero", f"silero unavailable, using energy: {why}")

        return cls(engines, vote=vote, onset_frames=onset_frames,
                   hangover_ms=hangover_ms, min_silence_ms=min_silence_ms,
                   frame_ms=frame_ms, sample_rate=sample_rate,
                   sample_width=sample_width, energy_threshold=energy_threshold,
                   preroll_ms=preroll_ms)

    # -- state

    def reset(self) -> None:
        self._pre.clear()
        self._positive_run = 0
        self._silence_ms = 0.0
        self._context_fed = False
        self.in_speech = False
        self._frames = 0
        self._speech_frames = 0
        for engine in self.engines:
            try:
                engine.reset()
            except Exception:
                pass

    def _model_engines(self) -> List[VadEngine]:
        return [engine for engine in self.engines if engine.name != "energy"]

    def _combine(self, votes: Dict[str, bool]) -> bool:
        models = {name: value for name, value in votes.items()
                  if name != "energy"}
        if not models:
            return votes.get("energy", False)
        if self.vote == "and":
            return all(models.values())
        if self.vote == "quorum2":
            return sum(1 for value in models.values() if value) >= 2
        if self.vote == "priority":
            for engine in self._model_engines():
                if engine.name in models:
                    return models[engine.name]
            return False
        return any(models.values())

    # -- the hot path

    def push(self, chunk: bytes) -> FrameResult:
        level = _normalized_rms(chunk, self.sample_width)
        self._frames += 1

        votes: Dict[str, bool] = {"energy": level >= self.energy_threshold}

        # A rolling window of recent frames, maintained on every push whether or
        # not the gate let anything through. When speech finally starts these
        # are the frames that give the models their context and that the caller
        # must prepend so the leading phoneme is not clipped.
        history = list(self._pre)
        self._pre.append(chunk)
        preroll = b"".join(history)

        models = self._model_engines()

        if not votes["energy"] and not self.in_speech:
            # Confident silence: no model is asked at all. This is the whole
            # reason the cascade is faster than the loop it replaces. It also
            # marks the context as stale, so the next time the gate opens the
            # buffered frames are fed to the models again exactly once.
            self._positive_run = 0
            self._context_fed = False
            return FrameResult(False, b"", votes, level)

        if self.in_speech:
            for engine in models:
                try:
                    votes[engine.name] = bool(engine.push(chunk))
                except Exception:
                    votes[engine.name] = False
        else:
            # Crossing into speech: the buffered frames go through the models
            # first, so the first decision already has a lead-in of context.
            # That happens once per silence-then-sound transition, not once per
            # frame. Re-pushing the history every frame -- which is what a naive
            # version does whenever the gate stays open but the models keep
            # saying no, i.e. in a noisy room -- costs five model calls per
            # frame instead of one.
            for engine in models:
                verdict = False
                if not self._context_fed:
                    for earlier in history:
                        try:
                            verdict = bool(engine.push(earlier)) or verdict
                        except Exception:
                            pass
                    self._context_fed = True
                try:
                    verdict = bool(engine.push(chunk)) or verdict
                except Exception:
                    pass
                votes[engine.name] = verdict

        decided = self._combine(votes)

        if not self.in_speech:
            if decided:
                self._positive_run += 1
                if self._positive_run >= self.onset_frames:
                    self.in_speech = True
                    self._speech_frames = 1
                    self._silence_ms = 0.0
            else:
                self._positive_run = 0
        else:
            self._speech_frames += 1
            if decided:
                self._silence_ms = 0.0
            else:
                self._silence_ms += self.frame_ms
                if self._silence_ms >= max(self.hangover_ms,
                                           self.min_silence_ms):
                    self.in_speech = False
                    self._positive_run = 0

        if self._frames:
            self.speech_ratio = self._speech_frames / self._frames

        return FrameResult(self.in_speech, preroll, votes, level)

    def end_of_speech(self) -> bool:
        """True once the trailing silence budget is spent."""
        return (not self.in_speech) and self._silence_ms >= self.min_silence_ms


# ---- utterance capture ------------------------------------------------------


def capture_utterance(
    timeout: float = 1.0,
    phrase_time_limit: float = 20.0,
    sample_rate: int = 16000,
    sample_width: int = 2,
    frame_ms: int = 32,
    engine: str = "auto",
    threshold: float = 0.5,
    min_speech_ms: int = 250,
    min_silence_ms: int = 700,
    muted_ref=None,
    frame_provider=None,
    stream=None,
    energy_threshold: float = 0.02,
    vote: str = "or",
    onset_frames: int = 2,
    hangover_ms: int = 200,
    preroll_ms: int = 96,
    webrtc_mode: int = 1,
    webrtc_frame_ms: int = 20,
    silero_ref: str = "",
    read_failure_limit: int = 5,
) -> VadResult:
    """
    Capture one spoken utterance using VAD-driven boundaries.

    ``frame_provider`` and ``stream`` are both test seams. When either is
    supplied no microphone is opened; frames are consumed until the provider
    returns ``None``.

    A stream read that raises is not silence. It is counted in
    ``read_failures`` and named in ``stream_error``; after
    ``read_failure_limit`` consecutive failures the capture returns at once so
    the caller can reopen the device instead of waiting out the phrase limit.
    """
    import time

    muted_ref = muted_ref or (lambda: False)
    frames_per_buffer = max(1, int(sample_rate * frame_ms / 1000.0))
    min_speech_frames = max(1, (min_speech_ms + frame_ms - 1) // frame_ms)
    max_frames = max(1, int(phrase_time_limit * 1000.0 / frame_ms))
    failure_limit = max(1, int(read_failure_limit))

    pa = None
    owned_stream = None
    if stream is None and frame_provider is None:
        try:
            import pyaudio

            pa = pyaudio.PyAudio()
            owned_stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=sample_rate,
                input=True,
                frames_per_buffer=frames_per_buffer,
            )
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            _note_once("pyaudio", f"capture could not open a microphone: {detail}")
            return VadResult(False, 0.0, None, sample_rate, sample_width,
                             engine="error", read_failures=1,
                             stream_error=detail)

    if str(engine or "auto").strip().lower() in OFF_ENGINES:
        return VadResult(True, 1.0, None, sample_rate, sample_width,
                         engine="off")

    vad = StreamingVad.from_config(
        engine=engine, threshold=threshold, energy_threshold=energy_threshold,
        vote=vote, onset_frames=onset_frames, hangover_ms=hangover_ms,
        min_silence_ms=min_silence_ms, frame_ms=frame_ms,
        sample_rate=sample_rate, sample_width=sample_width,
        preroll_ms=preroll_ms, webrtc_mode=webrtc_mode,
        webrtc_frame_ms=webrtc_frame_ms, silero_ref=silero_ref)

    collected = bytearray()
    got_speech = False
    speech_frames = 0
    frame_count = 0
    frames_read = 0
    read_failures = 0
    last_read_error = ""
    start_time = time.monotonic()
    timeout_time = start_time + max(0.0, timeout)
    end_time = start_time + max(0.1, phrase_time_limit)
    votes: Dict[str, bool] = {}
    level = 0.0

    try:
        while frame_count < max_frames and time.monotonic() < end_time:
            # The timeout bounds the wait for speech to START. It used to be
            # checked only when a read came back empty, so a live but quiet
            # device returned non-empty frames forever and the caller sat
            # through the whole phrase_time_limit (20s) before hearing nothing.
            if not got_speech and time.monotonic() >= timeout_time:
                break

            if muted_ref():
                time.sleep(0.05)
                continue

            read_error = None
            if frame_provider is not None:
                try:
                    data = frame_provider()
                except Exception as error:
                    data = None
                    read_error = error
            elif stream is not None:
                try:
                    # SpeechRecognition's MicrophoneStream.read() takes only a
                    # size; it forwards to PyAudio itself. Passing
                    # exception_on_overflow here raises TypeError on every
                    # frame, which was swallowed as "no audio" and made every
                    # command look like silence.
                    data = stream.read(frames_per_buffer)
                except Exception as error:
                    data = None
                    read_error = error
            else:
                try:
                    data = owned_stream.read(frames_per_buffer,
                                             exception_on_overflow=False)
                except Exception as error:
                    data = None
                    read_error = error

            if read_error is not None:
                # A raising read is a device failure, not silence. Count it and
                # stop quickly once the stream is clearly gone. If speech was
                # already captured, return that audio instead of discarding it
                # over a failure in the trailing silence.
                read_failures += 1
                last_read_error = (f"{type(read_error).__name__}: "
                                   f"{read_error}")
                if got_speech:
                    break
                if read_failures >= failure_limit:
                    break
                time.sleep(0.02)
                continue

            if not data:
                if got_speech:
                    break
                if time.monotonic() >= timeout_time:
                    break
                # Without this the loop spins a core whenever the stream comes
                # back empty, which is exactly what a muted or dead device does.
                time.sleep(0.01)
                continue

            # Only a successful, non-empty read proves the stream is alive.
            read_failures = 0
            last_read_error = ""
            frames_read += 1
            frame_count += 1
            result = vad.push(data)
            votes = result.votes or votes
            level = result.level

            if result.speech_now:
                if not got_speech:
                    got_speech = True
                    speech_frames = 1
                    # The frames that crossed the boundary were fed to the
                    # engines as context; they belong in the audio too, or the
                    # first phoneme is clipped.
                    collected.extend(result.preroll)
                else:
                    speech_frames += 1
                collected.extend(data)
            elif got_speech:
                collected.extend(data)

            if got_speech and vad.end_of_speech():
                break
    finally:
        for handle in (owned_stream,):
            try:
                if handle is not None:
                    handle.stop_stream()
                    handle.close()
            except Exception:
                pass
        try:
            if pa is not None:
                pa.terminate()
        except Exception:
            pass

    if not got_speech or speech_frames < min_speech_frames or not collected:
        # Naming an engine here used to be misleading: with every vote false,
        # the log said "via energy" even though no engine had claimed speech.
        # "none" states the truth and keeps the votes beside it as evidence.
        any_vote = any(votes.values())
        stream_failed = bool(last_read_error) and read_failures > 0
        return VadResult(False, 0.0, None, sample_rate, sample_width,
                         engine=("error" if stream_failed
                                 else ("vad" if any_vote else "none")),
                         level=level, votes=votes,
                         frames_read=frames_read,
                         read_failures=read_failures,
                         stream_error=last_read_error)

    payload = bytes(collected)
    decided = [name for name, value in votes.items() if value and name != "energy"]
    if decided:
        engine_name = decided[0]
    elif votes.get("energy"):
        engine_name = "energy"
    else:
        # Speech was detected by the streaming state machine (for example by
        # onset hysteresis) but no individual engine still votes true at the
        # end. Saying "energy" there would credit an engine that said no.
        engine_name = "vad"
    return VadResult(True, vad.speech_ratio, payload, sample_rate,
                     sample_width, engine=engine_name, level=level,
                     votes=votes, frames_read=frames_read,
                     read_failures=read_failures,
                     stream_error=last_read_error)