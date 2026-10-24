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
_DEFAULT_RATE = 16000
_DEFAULT_COOLDOWN = 1.5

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
        self.frame_ms = frame_ms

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
        try:
            import pyaudio
        except Exception:
            self._started = False
            return

        pa = None
        stream = None
        try:
            frames_per_buffer = int(_DEFAULT_RATE * self.frame_ms / 1000.0)

            if self._frame_provider is None:
                pa = pyaudio.PyAudio()
                stream = pa.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=_DEFAULT_RATE,
                    input=True,
                    frames_per_buffer=frames_per_buffer,
                    input_device_index=self.device_index,
                )
            else:
                pa = None
                stream = None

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

                score = self._score_frame(data)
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
        if self._inject_scores is not None:
            return self._score_frame(frame)
        if not self.prepare():
            return 0.0
        return self._score_frame(frame)

    def start(self) -> bool:
        if self._started:
            return True
        if not self.prepare():
            return False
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