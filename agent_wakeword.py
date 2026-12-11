"""
Optional local wake-word lane for the Qwen computer agent.

This module is intentionally *optional*. If openwakeword, onnxruntime or a usable
model is missing, every public function reports `available() == False` and the
main agent keeps using its existing Whisper/text wake phrase path. No import
failure here should ever stop the agent from starting.

The first bundled model name is "hey jarvis". A custom "hey qwen" model can be
supplied through its filesystem path.
"""

import logging
import threading
import time
from typing import Callable, Optional

_DEFAULT_FRAME_MS = 80
# openWakeWord models are trained on 16 kHz audio. This is the only rate the
# model input is allowed to be labelled with; other source rates are converted,
# never relabelled.
_MODEL_RATE = 16000
MODEL_SAMPLE_RATE = _MODEL_RATE
_DEFAULT_RATE = _MODEL_RATE
_DEFAULT_COOLDOWN = 1.5
# Common hardware rates accepted for conversion. A rate outside this list is
# refused rather than guessed at: silently mislabelling audio is worse than
# using the text-wake fallback.
SUPPORTED_INPUT_RATES = (8000, 11025, 16000, 22050, 32000, 44100, 48000,
                         88200, 96000, 192000)

_logger = logging.getLogger(__name__)
_reported_errors = set()


def _report_once(message: str) -> None:
    """
    Record a failure once, so a broken lane is visible without flooding.

    Failures used to be swallowed entirely: the listener stayed silent, the
    score stayed at zero, and there was nothing in the log to explain why.
    """
    if message in _reported_errors:
        return
    _reported_errors.add(message)
    try:
        _logger.warning("%s", message)
    except Exception:
        pass


def available() -> bool:
    """True when the optional local wake stack can be imported."""
    try:
        import openwakeword  # noqa: F401
        from openwakeword.model import Model  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import pyaudio  # noqa: F401
        return True
    except Exception:
        return False


def _as_int16(frame):
    """
    Convert one microphone frame into the int16 NumPy array openWakeWord scores.

    The original code handed ``Model.predict`` the raw bytes that PyAudio
    returns. ``predict`` expects a NumPy array, so every call raised, the
    exception was swallowed, and the wake word could never fire no matter how
    clearly it was said. This conversion is the whole reason the lane works.
    """
    if frame is None:
        return None
    try:
        import numpy as np
    except Exception as error:
        _report_once(f"numpy unavailable for the wake word lane: {error}")
        return None

    if isinstance(frame, np.ndarray):
        array = np.asarray(frame).reshape(-1)
        if array.size == 0:
            return None
        if array.dtype == np.int16:
            return np.ascontiguousarray(array)
        try:
            if np.issubdtype(array.dtype, np.floating):
                return (np.clip(array, -1.0, 1.0) * 32767.0).astype(np.int16)
            return np.clip(array, -32768, 32767).astype(np.int16)
        except Exception as error:
            _report_once(f"could not convert wake frame dtype {array.dtype}: "
                         f"{error}")
            return None

    if isinstance(frame, (bytes, bytearray, memoryview)):
        raw = bytes(frame)
        usable = len(raw) - (len(raw) % 2)
        if usable <= 0:
            return None
        # copy(): a read-only frombuffer view upsets some ONNX input paths,
        # and an 80 ms frame is cheap to own.
        return np.frombuffer(raw[:usable], dtype=np.int16).copy()

    _report_once(f"unsupported wake frame type: {type(frame).__name__}")
    return None


# ---- sample-rate conversion -------------------------------------------------


class WakeResampleError(RuntimeError):
    """The audio cannot be converted reliably; the wake lane must not score it."""


def _coerce_rate(value) -> int:
    try:
        rate = int(value)
    except (TypeError, ValueError):
        raise WakeResampleError(f"invalid sample rate: {value!r}")
    if rate <= 0:
        raise WakeResampleError(f"sample rate must be positive: {rate}")
    return rate


def _validate_pcm_format(sample_width, channels):
    try:
        width = int(sample_width)
        count = int(channels)
    except (TypeError, ValueError):
        raise WakeResampleError("invalid PCM format")
    if width not in (1, 2, 3, 4):
        raise WakeResampleError(f"unsupported sample width: {width}")
    if count < 1:
        raise WakeResampleError(f"invalid channel count: {count}")
    return width, count


def _import_audioop():
    # audioop is stdlib on Python 3.12 and earlier; it is deprecated, so the
    # NumPy path below exists for a future interpreter without it.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import audioop
    return audioop


def _resample_with_audioop(data: bytes, sample_width: int, channels: int,
                           source_rate: int, target_rate: int,
                           state=None):
    """One stateful stdlib conversion. Returns (bytes, new_state)."""
    audioop = _import_audioop()
    return audioop.ratecv(data, sample_width, channels, source_rate,
                          target_rate, state)


def _resample_with_numpy(data: bytes, sample_width: int, channels: int,
                         source_rate: int, target_rate: int) -> bytes:
    """Linear-interpolation fallback when audioop is unavailable."""
    import numpy as np

    width, count = _validate_pcm_format(sample_width, channels)
    dtype = {1: np.uint8, 2: np.int16, 3: None, 4: np.int32}.get(width)
    if dtype is None:
        raise WakeResampleError(
            "3-byte samples need audioop, which is unavailable")
    samples = np.frombuffer(data, dtype=dtype)
    if width == 1:
        samples = samples.astype(np.float64) - 128.0
    else:
        samples = samples.astype(np.float64)
    frames = samples.reshape(-1, count)
    if len(frames) == 0:
        return b""
    output_count = int(round(len(frames) * target_rate / source_rate))
    if output_count <= 0:
        return b""
    positions = np.linspace(0, len(frames) - 1, output_count, endpoint=True)
    lower = np.floor(positions).astype(np.int64)
    upper = np.minimum(lower + 1, len(frames) - 1)
    fraction = (positions - lower).reshape(-1, 1)
    converted = frames[lower] * (1.0 - fraction) + frames[upper] * fraction
    if width == 1:
        converted = np.clip(np.round(converted + 128.0), 0, 255).astype(np.uint8)
    elif width == 2:
        converted = np.clip(np.round(converted), -32768, 32767).astype(np.int16)
    else:
        converted = np.clip(np.round(converted),
                            -2147483648, 2147483647).astype(np.int32)
    return converted.tobytes()


def resample_audio(data, source_rate, target_rate: int = _MODEL_RATE,
                   sample_width: int = 2, channels: int = 1) -> bytes:
    """
    Convert PCM audio to ``target_rate``, preserving width and channels.

    The returned duration matches the input as closely as an integer sample
    count allows. Empty audio is empty, not an error. Invalid audio or an
    unavailable converter raises WakeResampleError so the caller can disable
    the wake lane instead of feeding the model mislabelled samples.
    """
    if data is None:
        raise WakeResampleError("no audio to resample")
    try:
        raw = bytes(data)
    except Exception as error:
        raise WakeResampleError(f"audio is not bytes: {error}")
    if not raw:
        return b""

    source = _coerce_rate(source_rate)
    target = _coerce_rate(target_rate)
    width, count = _validate_pcm_format(sample_width, channels)
    block = width * count
    raw = raw[:len(raw) - (len(raw) % block)]
    if not raw:
        return b""
    if source == target:
        return raw

    expected = (int(round((len(raw) / block) * target / source))
                * block)
    converted = None
    errors = []
    for converter in (_resample_with_audioop, _resample_with_numpy):
        try:
            result = converter(raw, width, count, source, target)
            if isinstance(result, tuple):
                result = result[0]
            converted = result
            break
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
    if converted is None:
        raise WakeResampleError(
            "no reliable resampler is available: " + "; ".join(errors))

    # ratecv works on whole frames and can differ by a sample or two at a
    # boundary. Normalise to the exact duration the input represents.
    if len(converted) > expected:
        converted = converted[:expected]
    elif len(converted) < expected:
        converted = converted + b"\x00" * (expected - len(converted))
    return bytes(converted)


class WakeFrameResampler:
    """
    Convert source-rate chunks into fixed 80 ms, 16 kHz model frames.

    A small remainder buffer keeps frame duration exact across chunk
    boundaries. The stateful audioop path avoids clicks at every chunk edge;
    NumPy is the fallback when audioop is not present.
    """

    def __init__(self, source_rate, frame_ms: int = _DEFAULT_FRAME_MS,
                 sample_width: int = 2, channels: int = 1,
                 target_rate: int = _MODEL_RATE):
        self.source_rate = _coerce_rate(source_rate)
        self.target_rate = _coerce_rate(target_rate)
        if self.source_rate not in SUPPORTED_INPUT_RATES:
            raise WakeResampleError(
                f"unsupported microphone sample rate: {self.source_rate} Hz")
        if self.target_rate != _MODEL_RATE:
            raise WakeResampleError(
                f"the wake model expects {_MODEL_RATE} Hz, not "
                f"{self.target_rate} Hz")
        self.sample_width, self.channels = _validate_pcm_format(
            sample_width, channels)
        self.frame_ms = max(1, int(frame_ms))
        self.frame_bytes = (
            int(round(self.target_rate * self.frame_ms / 1000.0))
            * self.sample_width * self.channels)
        self._buffer = bytearray()
        self._state = None
        self._engine = "auto"
        self.last_error = ""

    def reset(self) -> None:
        """Drop buffered audio and converter state before a new stream."""
        self._buffer.clear()
        self._state = None
        self._engine = "auto"
        self.last_error = ""

    def _convert(self, raw: bytes) -> bytes:
        if self._engine != "numpy":
            try:
                converted, self._state = _resample_with_audioop(
                    raw, self.sample_width, self.channels,
                    self.source_rate, self.target_rate, self._state)
                self._engine = "audioop"
                return converted
            except Exception as error:
                self.last_error = f"{type(error).__name__}: {error}"
                self._engine = "numpy"
                self._state = None
        try:
            return _resample_with_numpy(
                raw, self.sample_width, self.channels,
                self.source_rate, self.target_rate)
        except Exception as error:
            raise WakeResampleError(
                "wake audio could not be resampled: "
                f"{self.last_error or 'audioop failed'}; "
                f"{type(error).__name__}: {error}")

    def push(self, data) -> list:
        """Append source audio and return any complete model frames."""
        if data is None:
            return []
        try:
            raw = bytes(data)
        except Exception as error:
            raise WakeResampleError(f"audio is not bytes: {error}")
        if not raw:
            return []
        block = self.sample_width * self.channels
        raw = raw[:len(raw) - (len(raw) % block)]
        if not raw:
            return []
        self._buffer.extend(self._convert(raw))
        frames = []
        while len(self._buffer) >= self.frame_bytes:
            frames.append(bytes(self._buffer[:self.frame_bytes]))
            del self._buffer[:self.frame_bytes]
        return frames


def _resolve_model(model_name: str, model_path: Optional[str],
                   vad_threshold: Optional[float] = None):
    """
    Best-effort model construction. Return the model object, or None.

    ``vad_threshold`` enables openWakeWord's own VAD filtering when supported.
    """
    try:
        import openwakeword
        from openwakeword.model import Model
    except Exception:
        return None

    # Download the included models once, if needed. This is a no-op for models
    # already present in the cache.
    try:
        openwakeword.utils.download_models()
    except Exception:
        pass

    extra = {}
    if vad_threshold is not None:
        extra["vad_threshold"] = max(0.0, min(1.0, float(vad_threshold)))

    if model_path:
        for kwargs in (dict(inference_framework="onnx", **extra),
                       dict(**extra)):
            try:
                return Model(wakeword_models=[model_path], **kwargs)
            except (TypeError, Exception):
                continue
        return None

    # First try the requested friendly model name, then the default bundle.
    for candidate in (model_name, "hey jarvis", "hey_mycroft", "alexa"):
        for kwargs in (dict(inference_framework="onnx", **extra),
                       dict(**extra)):
            try:
                model = Model(wakeword_models=[candidate], **kwargs)
                return model
            except (TypeError, Exception):
                continue

    try:
        # Last resort: load every bundled model and score the best one.
        return Model(**extra)
    except (TypeError, Exception):
        try:
            return Model()
        except Exception:
            return None


class WakeListener:
    """
    A small alwayslistening hotword lane.

    on_wake is called from the listener thread, so it must be thread-safe. The
    usual caller sets a global mode flag and plays a chime; no recognition or
    network work happens here.
    """

    def __init__(
        self,
        model_name: str = "hey jarvis",
        model_path: Optional[str] = None,
        sensitivity: float = 0.5,
        cooldown_seconds: float = _DEFAULT_COOLDOWN,
        on_wake: Optional[Callable[[], None]] = None,
        muted_ref: Optional[Callable[[], bool]] = None,
        device_index: Optional[int] = None,
        frame_ms: int = _DEFAULT_FRAME_MS,
        frame_provider: Optional[Callable[[], Optional[bytes]]] = None,
        vad_threshold: Optional[float] = None,
        sample_rate: int = _DEFAULT_RATE,
    ):
        self.model_name = model_name
        self.model_path = model_path
        self.sensitivity = max(0.0, min(1.0, float(sensitivity)))
        self.vad_threshold = vad_threshold
        self.cooldown_seconds = max(0.1, float(cooldown_seconds))
        self.on_wake = on_wake or (lambda: None)
        self.muted_ref = muted_ref or (lambda: False)
        self.device_index = device_index
        self._frame_provider = frame_provider
        self.frame_ms = max(1, int(frame_ms))
        # The source rate is the microphone's real rate. The model rate is
        # fixed at 16 kHz; source audio is converted, never relabelled.
        self.input_sample_rate = sample_rate
        try:
            self.sample_rate = int(sample_rate)
        except (TypeError, ValueError):
            self.sample_rate = 0
        self.model_sample_rate = _MODEL_RATE
        self._resampler = None

        self._model = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._last_trigger = 0.0
        self._started = False
        self._frames_scored = 0
        # Populated when the lane cannot load or score. --check and the log use
        # it to tell "no wake word heard yet" apart from "wake word is broken".
        self.last_error = ""
        # Test seam: tests can inject scores without audio hardware.
        self._inject_scores = None

    def _frames_for_model(self, data) -> list:
        """Return complete model frames for one source-rate chunk."""
        if data is None:
            return []
        if self.sample_rate == _MODEL_RATE:
            return [data] if data else []
        if self._resampler is None:
            raise WakeResampleError(
                "the wake lane has no resampler for this microphone rate")
        return self._resampler.push(data)

    def _score_frame(self, frame) -> float:
        if self._inject_scores is not None:
            try:
                return float(self._inject_scores(frame))
            except Exception:
                return 0.0
        if self._model is None:
            return 0.0
        samples = _as_int16(frame)
        if samples is None:
            return 0.0
        try:
            prediction = self._model.predict(samples)
        except Exception as error:
            self.last_error = f"{type(error).__name__}: {error}"
            _report_once(f"wake word prediction failed: {self.last_error}")
            return 0.0
        try:
            # prediction may be a dict model->score or a numeric score.
            if isinstance(prediction, dict):
                if prediction:
                    return float(max(prediction.values()))
                return 0.0
            return float(prediction)
        except Exception:
            return 0.0

    def _run(self):
        # PyAudio is needed only for real microphone capture. A frame provider
        # (the test seam, or an externally-fed stream) must run without the
        # microphone stack, so the import lives inside the capture branch.
        pa = None
        stream = None
        try:
            frames_per_buffer = max(
                1, int(self.sample_rate * self.frame_ms / 1000.0))

            if self._frame_provider is None:
                try:
                    import pyaudio
                except Exception:
                    self._started = False
                    return
                pa = pyaudio.PyAudio()
                stream = pa.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=self.sample_rate,
                    input=True,
                    frames_per_buffer=frames_per_buffer,
                    input_device_index=self.device_index,
                )

            while not self._stop.is_set():
                if self.muted_ref():
                    time.sleep(0.05)
                    continue

                if self._frame_provider is not None:
                    try:
                        data = self._frame_provider()
                    except Exception:
                        data = None
                    if data is None:
                        break
                else:
                    try:
                        data = stream.read(frames_per_buffer, exception_on_overflow=False)
                    except Exception:
                        time.sleep(0.05)
                        continue

                try:
                    frames = self._frames_for_model(data)
                except Exception as error:
                    self.last_error = (
                        "wake word audio could not be converted to "
                        f"{_MODEL_RATE} Hz: {type(error).__name__}: {error}")
                    _report_once(self.last_error)
                    break

                for frame in frames:
                    score = self._score_frame(frame)
                    self._frames_scored += 1
                    now = time.time()
                    with self._lock:
                        should_trigger = (
                            score >= self.sensitivity
                            and now - self._last_trigger >= self.cooldown_seconds
                        )
                        if should_trigger:
                            self._last_trigger = now

                    if should_trigger:
                        try:
                            self.on_wake()
                        except Exception:
                            pass

        except Exception:
            # Hardware or device failure: hotword lane stays unavailable.
            pass
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            except Exception:
                pass
            try:
                if pa is not None:
                    pa.terminate()
            except Exception:
                pass
            self._started = False

    def prepare(self) -> bool:
        """Load the wake model without opening a microphone or a thread."""
        if self.sample_rate not in SUPPORTED_INPUT_RATES:
            self.last_error = (
                f"microphone sample rate {self.input_sample_rate!r} Hz is not "
                f"supported for local wake word; it expects {_MODEL_RATE} Hz "
                "audio or a known rate that can be converted safely")
            _report_once(self.last_error)
            return False

        if self.sample_rate != _MODEL_RATE:
            try:
                # Prove the converter works before starting a thread that would
                # otherwise score silence after a failed conversion.
                probe_samples = max(
                    1, int(self.sample_rate * self.frame_ms / 1000.0))
                resample_audio(b"\x00\x00" * probe_samples, self.sample_rate)
                self._resampler = WakeFrameResampler(
                    self.sample_rate, self.frame_ms)
            except Exception as error:
                self.last_error = (
                    f"wake word audio at {self.sample_rate} Hz cannot be "
                    f"converted reliably to {_MODEL_RATE} Hz: "
                    f"{type(error).__name__}: {error}")
                _report_once(self.last_error)
                self._resampler = None
                return False
        else:
            self._resampler = None

        if self._model is not None or self._inject_scores is not None:
            return True
        self._model = _resolve_model(
            self.model_name, self.model_path, self.vad_threshold)
        if self._model is None:
            self.last_error = ("wake word model could not be loaded "
                               f"({self.model_name or self.model_path})")
            _report_once(self.last_error)
            return False
        return True

    def score_frame(self, frame) -> float:
        """Score one frame through the real model. Used by --check."""
        if not self.prepare():
            return 0.0
        if self._inject_scores is not None:
            return self._score_frame(frame)
        try:
            frames = self._frames_for_model(frame)
        except Exception as error:
            self.last_error = (
                "wake word audio could not be converted to "
                f"{_MODEL_RATE} Hz: {type(error).__name__}: {error}")
            _report_once(self.last_error)
            return 0.0
        if not frames:
            return 0.0
        return max(self._score_frame(item) for item in frames)

    def start(self) -> bool:
        if self._started:
            return True
        if not self.prepare():
            return False
        if self._resampler is not None:
            self._resampler.reset()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="openwakeword")
        self._thread.start()
        self._started = True
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        self._started = False

    def is_running(self) -> bool:
        return self._started and self._thread is not None and self._thread.is_alive()

    @property
    def frames_scored(self) -> int:
        return self._frames_scored