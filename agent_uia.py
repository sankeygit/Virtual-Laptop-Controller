"""
agent_uia.py - optional Windows UI Automation control-level adapter.

UI Automation lets the agent address a control by name or automation id instead
of guessing screen coordinates. It is deliberately optional:

* nothing here imports ``uiautomation`` at module import time;
* if the package is missing, ``available()`` reports why and no UIA actions are
  registered, so the rest of the agent starts exactly as before;
* every call runs on one dedicated daemon worker. A call that overruns its
  budget marks the backend wedged instead of starting a second worker, because
  the timed-out call may still be touching the desktop.

The adapter never returns a password field's value. A password value is read
only to decide that it must be redacted, and ``UIA_SET_TEXT`` refuses a password
field outright.
"""

import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Bounds. Everything a model can influence is capped here as well as in the
# action validator, so a planned action and a model action meet the same limits.
# ---------------------------------------------------------------------------
MAX_LOCATOR_LENGTH = 200
MAX_WINDOW_TITLE_LENGTH = 200
MAX_CONTROL_TYPE_LENGTH = 60
MAX_AUTOMATION_ID_LENGTH = 200
MAX_CLASS_NAME_LENGTH = 200
MAX_UIA_TEXT_LENGTH = 2000
MAX_RESULTS = 50
MAX_DEPTH = 10
MAX_WALK_CONTROLS = 4000
MAX_INDEX = 200
MIN_TIMEOUT = 0.5
MAX_TIMEOUT = 10.0
DEFAULT_TIMEOUT = 3.0
MAX_NAME_DISPLAY = 120
MAX_VALUE_DISPLAY = 500
MAX_INFORMATION_LENGTH = 4000
WORKER_SHUTDOWN_TIMEOUT = 1.0

UIA_ACTION_NAMES = (
    "UIA_LIST_CONTROLS",
    "UIA_FIND_CONTROL",
    "UIA_GET_CONTROL",
    "UIA_WAIT_FOR_CONTROL",
    "UIA_CLICK_CONTROL",
    "UIA_SET_TEXT",
)

# Words that make a click worth confirming even when the window itself is
# ordinary. Kept short on purpose: this is a speed bump, not a classifier.
DESTRUCTIVE_WORDS = (
    "delete", "remove", "uninstall", "format", "erase", "overwrite",
    "reset", "restore", "shut down", "restart", "sign out", "empty recycle",
    "disable", "turn off", "block",
)


# ---------------------------------------------------------------------------
# Errors carry a small status code so the worker can report a failure without
# losing the distinction between "not found", "ambiguous" and "timed out".
# ---------------------------------------------------------------------------
class UiaError(Exception):
    code = "ERROR"


class UiaUnavailable(UiaError):
    code = "UNAVAILABLE"


class UiaInvalidRequest(UiaError):
    code = "INVALID"


class UiaRefused(UiaError):
    code = "REFUSED"


class UiaNotFound(UiaError):
    code = "NOT_FOUND"


class UiaAmbiguous(UiaError):
    code = "AMBIGUOUS"


class UiaDisabled(UiaError):
    code = "DISABLED"


class UiaOffscreen(UiaError):
    code = "OFFSCREEN"


@dataclass
class WindowInfo:
    hwnd: int = 0
    title: str = ""
    process: str = ""
    class_name: str = ""

    def identified(self) -> bool:
        return bool(self.hwnd) and bool(self.title or self.process)

    def describe(self) -> str:
        title = self.title or "(untitled)"
        process = self.process or "(unknown process)"
        return f"window '{title}' ({process})"


@dataclass
class ControlInfo:
    control_type: str = ""
    name: str = ""
    automation_id: str = ""
    class_name: str = ""
    enabled: bool = True
    offscreen: bool = False
    password: bool = False
    # False means the backend could not read IsPassword at all. Typing and
    # pasting treat that as UNKNOWN, never as "not a password field".
    password_known: bool = True
    rect: Optional[Tuple[int, int, int, int]] = None
    value: str = ""
    value_available: bool = False
    value_redacted: bool = False

    def fingerprint(self) -> str:
        return "|".join((
            str(self.control_type), str(self.name), str(self.automation_id),
            str(self.class_name),
        ))

    def describe(self, include_value: bool = False) -> str:
        details = [
            self.control_type or "Control",
            f"'{self.name}'" if self.name else "(no name)",
            f"AutomationId={self.automation_id or '-'}",
            f"Class={self.class_name or '-'}",
            f"enabled={bool(self.enabled)}",
            f"offscreen={bool(self.offscreen)}",
        ]
        if self.password:
            details.append("password=yes")
        elif not self.password_known:
            details.append("password=unknown")
        if include_value:
            if self.password or self.value_redacted:
                details.append("value=<redacted>")
            elif self.value_available:
                details.append(f"value={self.value[:MAX_VALUE_DISPLAY]!r}")
            else:
                details.append("value=<unavailable>")
        return ", ".join(details)

    def to_dict(self, include_value: bool = False) -> Dict[str, Any]:
        data = {
            "control_type": self.control_type,
            "name": self.name[:MAX_NAME_DISPLAY],
            "automation_id": self.automation_id,
            "class_name": self.class_name,
            "enabled": bool(self.enabled),
            "offscreen": bool(self.offscreen),
            "password": bool(self.password),
            "password_known": bool(self.password_known),
            "rect": list(self.rect) if self.rect else None,
        }
        if include_value:
            if self.password or self.value_redacted:
                data["value"] = "<redacted>"
                data["value_redacted"] = True
            elif self.value_available:
                data["value"] = self.value[:MAX_VALUE_DISPLAY]
                data["value_redacted"] = False
            else:
                data["value"] = ""
                data["value_redacted"] = False
                data["value_available"] = False
        return data


@dataclass
class ResolvedTarget:
    window: WindowInfo
    control: ControlInfo

    def fingerprint(self) -> str:
        return f"{self.window.hwnd}|{self.control.fingerprint()}"

    def describe(self, include_value: bool = False) -> str:
        return (f"{self.window.describe()} -> "
                f"{self.control.describe(include_value=include_value)}")

    def to_dict(self, include_value: bool = False) -> Dict[str, Any]:
        return {
            "window": {
                "hwnd": self.window.hwnd,
                "title": self.window.title[:MAX_WINDOW_TITLE_LENGTH],
                "process": self.window.process,
                "class_name": self.window.class_name,
            },
            "control": self.control.to_dict(include_value=include_value),
        }


@dataclass
class FocusedControlInfo:
    """What UI Automation can say about the control keyboard input would reach.

    ``control`` is a description only. A value is never read for a password
    field, and the tuple/dict forms deliberately omit values entirely.
    """

    status: str
    control: Optional[ControlInfo] = None
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "control": self.control.describe() if self.control else "",
        }


def _focused_control_result(control: ControlInfo) -> FocusedControlInfo:
    """Classify one inspected focused control without ever reading its value."""
    if not control.password_known:
        return FocusedControlInfo(
            "UNKNOWN", control,
            "UI Automation could not report whether the focused control is a "
            "password field")
    if control.password:
        return FocusedControlInfo(
            "PASSWORD", control,
            "the focused control is a password field")
    return FocusedControlInfo(
        "SAFE", control,
        "the focused control is not a password field")


@dataclass
class Availability:
    available: bool
    reason: str
    version: str = ""


@dataclass
class CallResult:
    ok: bool
    value: Any = None
    error: str = ""
    status: str = "OK"


class _Request:
    __slots__ = ("method", "kwargs", "done", "result")

    def __init__(self, method: str, kwargs: Dict[str, Any]):
        self.method = method
        self.kwargs = kwargs
        self.done = threading.Event()
        self.result: Optional[CallResult] = None


# ---------------------------------------------------------------------------
# Worker. One thread, one backend, no replacement after a timeout.
# ---------------------------------------------------------------------------
class UiaWorker:
    def __init__(self, backend_factory=None,
                 shutdown_timeout: float = WORKER_SHUTDOWN_TIMEOUT):
        self._factory = backend_factory or _real_backend_factory
        self._shutdown_timeout = max(0.0, float(shutdown_timeout))
        self._queue: "queue.Queue[Optional[_Request]]" = queue.Queue()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._wedged = False
        self._wedge_reason = ""
        self._closed = False
        self._startup_error = ""

    @property
    def wedged(self) -> bool:
        return self._wedged

    @property
    def wedge_reason(self) -> str:
        return self._wedge_reason

    def _start_locked(self) -> None:
        # Only a thread that is not alive may be replaced. A live worker is
        # never doubled up, even after a timeout.
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._loop, name="uia-worker", daemon=True)
        self._thread.start()

    def call(self, method: str, budget: Optional[float] = None,
             **kwargs) -> CallResult:
        # ``budget`` is how long this caller waits for the worker. ``timeout``
        # inside kwargs is the backend's own search deadline, which is a
        # different thing: a wait-for-control call may legitimately use most of
        # its budget looking for the control.
        timeout = clamp_timeout(budget)
        if self._closed:
            return CallResult(False, status="UNAVAILABLE",
                              error="the UIA worker is closed")
        if self._wedged:
            return CallResult(False, status="WEDGED",
                              error=self._wedge_reason)
        with self._lock:
            if self._closed:
                return CallResult(False, status="UNAVAILABLE",
                                  error="the UIA worker is closed")
            if self._wedged:
                return CallResult(False, status="WEDGED",
                                  error=self._wedge_reason)
            if self._startup_error:
                return CallResult(False, status="UNAVAILABLE",
                                  error=self._startup_error)
            self._start_locked()

        request = _Request(method, kwargs)
        self._queue.put(request)
        if not request.done.wait(timeout):
            with self._lock:
                self._wedged = True
                self._wedge_reason = (
                    f"UI Automation call {method!r} did not return within "
                    f"{timeout:.1f}s; it may still be running, so the backend "
                    "is marked wedged and will not be replaced")
            return CallResult(False, status="TIMEOUT",
                              error=self._wedge_reason)

        return request.result or CallResult(
            False, status="ERROR", error="the UIA worker returned no result")

    def _loop(self) -> None:
        backend = None
        try:
            backend = self._factory()
            while True:
                request = self._queue.get()
                if request is None:
                    break
                try:
                    value = getattr(backend, request.method)(**request.kwargs)
                    request.result = CallResult(True, value=value)
                except UiaError as error:
                    request.result = CallResult(
                        False, status=error.code, error=str(error))
                except Exception as error:       # noqa: BLE001 - reported safely
                    request.result = CallResult(
                        False, status="ERROR",
                        error=f"{type(error).__name__}: {error}")
                request.done.set()
        except Exception as error:               # noqa: BLE001 - startup failure
            with self._lock:
                self._startup_error = (
                    f"UI Automation backend could not start: "
                    f"{type(error).__name__}: {error}")
            self._drain(self._startup_error)
        finally:
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass
            try:
                auto = sys.modules.get("uiautomation")
                if auto is not None:
                    auto.UninitializeUIAutomationInCurrentThread()
            except Exception:
                pass

    def _drain(self, reason: str) -> None:
        while True:
            try:
                request = self._queue.get_nowait()
            except queue.Empty:
                return
            if request is None:
                continue
            request.result = CallResult(
                False, status="UNAVAILABLE", error=reason)
            request.done.set()

    def shutdown(self) -> None:
        """Stop the worker, but never wait indefinitely for a stuck call."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=self._shutdown_timeout)


# ---------------------------------------------------------------------------
# Real backend. Every method runs on the worker thread, so COM is initialized
# there and never on the voice loop.
# ---------------------------------------------------------------------------
class RealUiaBackend:
    def __init__(self):
        try:
            import uiautomation as auto
        except Exception as error:
            raise UiaUnavailable(
                f"uiautomation is not installed: "
                f"{type(error).__name__}: {error}")
        self._auto = auto
        try:
            initializer = getattr(
                auto, "InitializeUIAutomationInCurrentThread", None)
            if initializer is not None:
                initializer()
            auto.SetGlobalSearchTimeout(DEFAULT_TIMEOUT)
        except Exception as error:
            raise UiaUnavailable(
                f"UI Automation COM initialization failed: "
                f"{type(error).__name__}: {error}")

    def close(self) -> None:
        return None

    # -- safe attribute reads -------------------------------------------------
    @staticmethod
    def _attr(control, name, default):
        try:
            return getattr(control, name)
        except Exception:
            return default

    def _control_info(self, control, include_value: bool = False) -> ControlInfo:
        rect = None
        try:
            box = self._attr(control, "BoundingRectangle", None)
            if box is not None:
                rect = (int(box.left), int(box.top),
                        int(box.right), int(box.bottom))
        except Exception:
            rect = None

        # Unknown enabled/offscreen state is treated as unsafe. That can refuse
        # an action, but it can never click a disabled or hidden control.
        enabled = bool(self._attr(control, "IsEnabled", False))
        offscreen = bool(self._attr(control, "IsOffscreen", True))
        password_value = self._attr(control, "IsPassword", None)
        password_known = password_value is not None
        password = bool(password_value)

        info = ControlInfo(
            control_type=str(self._attr(control, "ControlTypeName", "") or ""),
            name=str(self._attr(control, "Name", "") or "")[:MAX_NAME_DISPLAY],
            automation_id=str(self._attr(control, "AutomationId", "") or ""),
            class_name=str(self._attr(control, "ClassName", "") or ""),
            enabled=enabled,
            offscreen=offscreen,
            password=password,
            password_known=password_known,
            rect=rect,
        )

        if include_value:
            if password:
                # Never read a password value, even to report that it exists.
                info.value = ""
                info.value_available = False
                info.value_redacted = True
                return info
            try:
                pattern = control.GetValuePattern()
                if pattern is not None:
                    info.value = str(pattern.Value or "")[:MAX_VALUE_DISPLAY]
                    info.value_available = True
            except Exception:
                pass
            if not info.value_available:
                try:
                    pattern = control.GetTextPattern()
                    if pattern is not None:
                        info.value = str(
                            pattern.DocumentRange.GetText(MAX_VALUE_DISPLAY)
                            or "")[:MAX_VALUE_DISPLAY]
                        info.value_available = True
                except Exception:
                    pass
        return info

    def _window(self, window: Optional[str] = None) -> WindowInfo:
        try:
            import agent_windows
        except Exception as error:
            raise UiaUnavailable(
                f"the Win32 window layer is unavailable: {error}")

        if window:
            found = agent_windows.find_window(window)
            if found is None:
                raise UiaNotFound(
                    f"no visible window matches {window!r}")
            return WindowInfo(
                hwnd=int(found.get("hwnd") or 0),
                title=str(found.get("title") or ""),
                process=str(found.get("process") or ""),
                class_name=str(found.get("class_name") or ""),
            )

        found = agent_windows.get_foreground_window()
        if not found.get("hwnd"):
            raise UiaNotFound("no foreground window could be identified")
        return WindowInfo(
            hwnd=int(found.get("hwnd") or 0),
            title=str(found.get("title") or ""),
            process=str(found.get("process") or ""),
            class_name=str(found.get("class_name") or ""),
        )

    def _window_control(self, window: WindowInfo):
        try:
            control = self._auto.ControlFromHandle(window.hwnd)
        except Exception as error:
            raise UiaUnavailable(
                f"UI Automation could not read the window: "
                f"{type(error).__name__}: {error}")
        if control is None:
            raise UiaNotFound(
                f"UI Automation has no control for {window.describe()}")
        return control

    @staticmethod
    def _normalized_type(value: str) -> str:
        text = str(value or "").strip().lower()
        if text.endswith("control"):
            text = text[:-len("control")]
        return text

    def _matches(self, control, name: str, automation_id: str,
                 control_type: str, class_name: str) -> bool:
        if name and str(self._attr(control, "Name", "") or "").strip().lower() \
                != name.strip().lower():
            return False
        if automation_id and str(
                self._attr(control, "AutomationId", "") or "").strip().lower() \
                != automation_id.strip().lower():
            return False
        if class_name and str(
                self._attr(control, "ClassName", "") or "").strip().lower() \
                != class_name.strip().lower():
            return False
        if control_type:
            actual = self._normalized_type(
                str(self._attr(control, "ControlTypeName", "") or ""))
            wanted = self._normalized_type(control_type)
            if actual != wanted:
                return False
        return True

    def _find(self, window, name, automation_id, control_type, class_name,
              max_depth, max_results, include_value=False):
        root = self._window_control(window)
        matches = []
        visited = 0
        # MAX_RESULTS limits the matches returned, not how far the search may
        # look. A window with a large navigation header can put a control well
        # past the first fifty nodes; stopping there would report a false
        # "not found" and could make the agent fall back to blind coordinates.
        for control, _depth in self._auto.WalkControl(
                root, maxDepth=max_depth):
            visited += 1
            try:
                if self._matches(control, name, automation_id,
                                 control_type, class_name):
                    matches.append(
                        self._control_info(control,
                                           include_value=include_value))
                    if len(matches) >= max_results:
                        break
            except Exception:
                pass
            if visited >= MAX_WALK_CONTROLS:
                break
        if not matches:
            locator = name or automation_id or control_type or class_name
            suffix = (f" (searched {visited} controls)"
                      if visited >= MAX_WALK_CONTROLS else "")
            raise UiaNotFound(
                f"no control matching {locator!r} in {window.describe()}"
                f"{suffix}")
        return matches

    def list_controls(self, window=None, control_type=None, max_depth=None,
                      max_results=None, **_ignored):
        window_info = self._window(window)
        depth = _int_param(max_depth, "MAX_DEPTH", 1, MAX_DEPTH, MAX_DEPTH)
        limit = _int_param(max_results, "MAX_RESULTS", 1, MAX_RESULTS, MAX_RESULTS)
        root = self._window_control(window_info)
        controls = []
        visited = 0
        for control, _depth in self._auto.WalkControl(
                root, maxDepth=depth):
            visited += 1
            info = self._control_info(control)
            if control_type and self._normalized_type(info.control_type) \
                    != self._normalized_type(control_type):
                if visited >= MAX_WALK_CONTROLS:
                    break
                continue
            controls.append(info)
            if len(controls) >= limit:
                break
            if visited >= MAX_WALK_CONTROLS:
                break
        return controls

    def find_controls(self, window=None, name=None, automation_id=None,
                      control_type=None, class_name=None, max_depth=None,
                      max_results=None, **_ignored):
        window_info = self._window(window)
        depth = _int_param(max_depth, "MAX_DEPTH", 1, MAX_DEPTH, MAX_DEPTH)
        limit = _int_param(max_results, "MAX_RESULTS", 1, MAX_RESULTS, MAX_RESULTS)
        return self._find(window_info, name, automation_id, control_type,
                          class_name, depth, limit, include_value=False)

    def resolve(self, window=None, name=None, automation_id=None,
                control_type=None, class_name=None, index=None,
                max_depth=None, include_value=False, **_ignored):
        window_info = self._window(window)
        depth = _int_param(max_depth, "MAX_DEPTH", 1, MAX_DEPTH, MAX_DEPTH)
        matches = self._find(window_info, name, automation_id, control_type,
                             class_name, depth, MAX_RESULTS,
                             include_value=include_value)
        if index is not None:
            position = _int_param(index, "INDEX", 0, MAX_INDEX, 0)
            if position >= len(matches):
                raise UiaNotFound(
                    f"INDEX {position} is outside the {len(matches)} match(es)")
            return ResolvedTarget(window_info, matches[position])
        if len(matches) > 1:
            sample = "; ".join(info.describe() for info in matches[:5])
            raise UiaAmbiguous(
                f"{len(matches)} controls match; add AUTOMATION_ID or INDEX. "
                f"First matches: {sample}")
        return ResolvedTarget(window_info, matches[0])

    def wait_for_control(self, window=None, name=None, automation_id=None,
                         control_type=None, class_name=None, index=None,
                         max_depth=None, timeout=None, **_ignored):
        deadline = time.time() + clamp_timeout(timeout)
        last_error: Optional[UiaError] = None
        while True:
            try:
                return self.resolve(
                    window=window, name=name, automation_id=automation_id,
                    control_type=control_type, class_name=class_name,
                    index=index, max_depth=max_depth)
            except UiaAmbiguous:
                raise
            except UiaNotFound as error:
                last_error = error
            if time.time() >= deadline:
                raise last_error or UiaNotFound("the control did not appear")
            time.sleep(0.1)

    def get_value(self, window=None, name=None, automation_id=None,
                  control_type=None, class_name=None, index=None,
                  max_depth=None, **_ignored):
        return self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth, include_value=True)

    def focused_control(self):
        """Inspect the control that currently has keyboard focus."""
        try:
            control = self._auto.GetFocusedControl()
        except Exception as error:
            raise UiaUnavailable(
                "UI Automation could not read the focused control: "
                f"{type(error).__name__}: {error}")
        if control is None:
            raise UiaNotFound("no control currently has keyboard focus")
        # include_value is deliberately False: a password value must never be
        # read, even to report that it exists.
        return _focused_control_result(
            self._control_info(control, include_value=False))

    def _activate(self, target: ResolvedTarget) -> None:
        try:
            import agent_windows
            agent_windows.activate_window(target.window.hwnd)
            deadline = time.time() + 1.5
            while time.time() < deadline:
                active = agent_windows.get_foreground_window()
                if int(active.get("hwnd") or 0) == target.window.hwnd:
                    return
                time.sleep(0.05)
        except Exception:
            pass
        raise UiaRefused(
            f"could not bring {target.window.describe()} to the foreground, "
            "so the control was not touched")

    def _check_mutable(self, target: ResolvedTarget, action_name: str,
                       expected_fingerprint: str = "") -> None:
        control = target.control
        if expected_fingerprint and target.fingerprint() != expected_fingerprint:
            raise UiaRefused(
                "the resolved target changed after confirmation, so the "
                "action was not performed")
        if control.offscreen:
            raise UiaOffscreen(
                f"{control.describe()} is offscreen")
        if not control.enabled:
            raise UiaDisabled(
                f"{control.describe()} is disabled")
        if action_name == "UIA_SET_TEXT" and control.password:
            raise UiaRefused(
                "refusing to set text in a password field")

    def click(self, window=None, name=None, automation_id=None,
              control_type=None, class_name=None, index=None,
              max_depth=None, expected_fingerprint="", **_ignored):
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth)
        self._check_mutable(target, "UIA_CLICK_CONTROL",
                            expected_fingerprint)
        self._activate(target)
        root = self._window_control(target.window)
        # Re-resolve after activation so the click lands on the control that
        # was just brought forward, not a stale rectangle.
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth)
        self._check_mutable(target, "UIA_CLICK_CONTROL",
                            expected_fingerprint)
        control = self._control_from_target(root, target)
        control.Click()
        return target

    def set_text(self, window=None, name=None, automation_id=None,
                 control_type=None, class_name=None, index=None,
                 max_depth=None, text="", expected_fingerprint="",
                 **_ignored):
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth, include_value=False)
        self._check_mutable(target, "UIA_SET_TEXT", expected_fingerprint)
        self._activate(target)
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth, include_value=False)
        self._check_mutable(target, "UIA_SET_TEXT", expected_fingerprint)
        control = self._control_from_target(
            self._window_control(target.window), target)
        # Some edit controls, notably Explorer's address bar, only commit a
        # ValuePattern write when the exact control has focus. Focusing it is
        # safe here because UIA_SET_TEXT only reaches controls that expose a
        # ValuePattern, and the window has already been brought forward.
        try:
            control.SetFocus()
        except Exception:
            pass
        try:
            pattern = control.GetValuePattern()
        except Exception:
            pattern = None
        if pattern is None:
            raise UiaRefused(
                "the control does not expose a ValuePattern, so text was not "
                "set; use TYPE only after confirming the foreground window")
        try:
            if getattr(pattern, "IsReadOnly", False):
                raise UiaRefused("the control is read-only")
            pattern.SetValue(str(text)[:MAX_UIA_TEXT_LENGTH])
        except UiaError:
            raise
        except Exception as error:
            raise UiaRefused(
                f"the control refused the value: {type(error).__name__}: {error}")
        return target

    def _control_from_target(self, root, target: ResolvedTarget):
        """Find the live control for a resolved target inside its window."""
        visited = 0
        for control, _depth in self._auto.WalkControl(root, maxDepth=MAX_DEPTH):
            visited += 1
            info = self._control_info(control)
            if info.fingerprint() == target.control.fingerprint():
                return control
            if visited >= MAX_WALK_CONTROLS:
                break
        raise UiaNotFound(
            "the control disappeared between resolution and the action")

    def probe(self):
        root = self._auto.GetRootControl()
        return {
            "name": str(self._attr(root, "Name", "") or ""),
            "control_type": str(self._attr(root, "ControlTypeName", "") or ""),
        }


# ---------------------------------------------------------------------------
# Fake backend. It exists so the automated tests exercise the real worker,
# validation and redaction paths without touching a desktop.
# ---------------------------------------------------------------------------
class FakeBackend:
    def __init__(self, windows: Optional[Sequence[WindowInfo]] = None,
                 controls: Optional[Sequence[ControlInfo]] = None):
        self.windows = list(windows or [
            WindowInfo(hwnd=101, title="Notepad", process="notepad.exe",
                       class_name="Notepad")])
        self.controls = list(controls or [])
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.closed = False
        self.delay = 0.0
        # Tests set this to a ControlInfo to describe the focused control.
        # None means "no focused control could be read".
        self.focused: Optional[ControlInfo] = None

    def _record(self, name: str, kwargs: Dict[str, Any]) -> None:
        self.calls.append((name, dict(kwargs)))
        if self.delay:
            time.sleep(self.delay)

    def _window(self, window: Optional[str]) -> WindowInfo:
        if window:
            wanted = str(window).strip().lower()
            for item in self.windows:
                if item.title.strip().lower() == wanted \
                        or wanted in item.title.strip().lower():
                    return item
            raise UiaNotFound(f"no visible window matches {window!r}")
        return self.windows[0]

    @staticmethod
    def _matches(control: ControlInfo, name: str, automation_id: str,
                 control_type: str, class_name: str) -> bool:
        if name and control.name.strip().lower() != name.strip().lower():
            return False
        if automation_id and control.automation_id.strip().lower() \
                != automation_id.strip().lower():
            return False
        if class_name and control.class_name.strip().lower() \
                != class_name.strip().lower():
            return False
        if control_type:
            actual = control.control_type.strip().lower()
            wanted = control_type.strip().lower()
            if actual.endswith("control"):
                actual = actual[:-len("control")]
            if wanted.endswith("control"):
                wanted = wanted[:-len("control")]
            if actual != wanted:
                return False
        return True

    def _matches_for(self, window: WindowInfo, name, automation_id,
                     control_type, class_name) -> List[ControlInfo]:
        return [control for control in self.controls
                if self._matches(control, name or "", automation_id or "",
                                 control_type or "", class_name or "")]

    def list_controls(self, window=None, control_type=None, max_depth=None,
                      max_results=None, **_ignored):
        self._record("list_controls", {
            "window": window, "control_type": control_type,
            "max_depth": max_depth, "max_results": max_results})
        window_info = self._window(window)
        del window_info
        limit = _int_param(max_results, "MAX_RESULTS", 1, MAX_RESULTS, MAX_RESULTS)
        controls = [control for control in self.controls
                    if not control_type
                    or control.control_type.strip().lower()
                    == str(control_type).strip().lower()]
        return controls[:limit]

    def find_controls(self, window=None, name=None, automation_id=None,
                      control_type=None, class_name=None, max_depth=None,
                      max_results=None, **_ignored):
        self._record("find_controls", {
            "window": window, "name": name,
            "automation_id": automation_id, "control_type": control_type,
            "class_name": class_name})
        window_info = self._window(window)
        matches = self._matches_for(window_info, name, automation_id,
                                    control_type, class_name)
        limit = _int_param(max_results, "MAX_RESULTS", 1, MAX_RESULTS, MAX_RESULTS)
        return matches[:limit]

    def resolve(self, window=None, name=None, automation_id=None,
                control_type=None, class_name=None, index=None,
                max_depth=None, include_value=False, **_ignored):
        self._record("resolve", {
            "window": window, "name": name,
            "automation_id": automation_id, "control_type": control_type,
            "class_name": class_name, "index": index,
            "include_value": include_value})
        window_info = self._window(window)
        matches = self._matches_for(window_info, name, automation_id,
                                    control_type, class_name)
        if not matches:
            locator = name or automation_id or control_type or class_name
            raise UiaNotFound(
                f"no control matching {locator!r} in {window_info.describe()}")
        if index is not None:
            position = _int_param(index, "INDEX", 0, MAX_INDEX, 0)
            if position >= len(matches):
                raise UiaNotFound(
                    f"INDEX {position} is outside the {len(matches)} match(es)")
            return ResolvedTarget(window_info, matches[position])
        if len(matches) > 1:
            sample = "; ".join(info.describe() for info in matches[:5])
            raise UiaAmbiguous(
                f"{len(matches)} controls match; add AUTOMATION_ID or INDEX. "
                f"First matches: {sample}")
        return ResolvedTarget(window_info, matches[0])

    def wait_for_control(self, window=None, name=None, automation_id=None,
                         control_type=None, class_name=None, index=None,
                         max_depth=None, timeout=None, **_ignored):
        self._record("wait_for_control", {
            "window": window, "name": name,
            "automation_id": automation_id, "control_type": control_type,
            "class_name": class_name, "index": index})
        deadline = time.time() + clamp_timeout(timeout)
        while True:
            try:
                return self.resolve(
                    window=window, name=name, automation_id=automation_id,
                    control_type=control_type, class_name=class_name,
                    index=index, max_depth=max_depth)
            except UiaNotFound:
                if time.time() >= deadline:
                    raise
                time.sleep(0.05)

    def get_value(self, window=None, name=None, automation_id=None,
                  control_type=None, class_name=None, index=None,
                  max_depth=None, **_ignored):
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth, include_value=True)
        if target.control.password:
            # Mark the read as redacted without destroying the test double's
            # stored value; a read must not mutate the control.
            target.control.value_redacted = True
        return target

    def focused_control(self):
        self._record("focused_control", {})
        if self.focused is None:
            raise UiaNotFound("no control currently has keyboard focus")
        return _focused_control_result(self.focused)

    def _check(self, target: ResolvedTarget, action_name: str,
               expected_fingerprint: str = "") -> None:
        control = target.control
        if expected_fingerprint and target.fingerprint() != expected_fingerprint:
            raise UiaRefused(
                "the resolved target changed after confirmation, so the "
                "action was not performed")
        if control.offscreen:
            raise UiaOffscreen(f"{control.describe()} is offscreen")
        if not control.enabled:
            raise UiaDisabled(f"{control.describe()} is disabled")
        if action_name == "UIA_SET_TEXT" and control.password:
            raise UiaRefused("refusing to set text in a password field")

    def click(self, window=None, name=None, automation_id=None,
              control_type=None, class_name=None, index=None,
              max_depth=None, expected_fingerprint="", **_ignored):
        self._record("click", {
            "window": window, "name": name,
            "automation_id": automation_id, "control_type": control_type,
            "class_name": class_name, "index": index})
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth)
        self._check(target, "UIA_CLICK_CONTROL", expected_fingerprint)
        target.control.value = "clicked"
        target.control.value_available = True
        return target

    def set_text(self, window=None, name=None, automation_id=None,
                 control_type=None, class_name=None, index=None,
                 max_depth=None, text="", expected_fingerprint="",
                 **_ignored):
        self._record("set_text", {
            "window": window, "name": name,
            "automation_id": automation_id, "control_type": control_type,
            "class_name": class_name, "index": index,
            "text_length": len(str(text))})
        target = self.resolve(
            window=window, name=name, automation_id=automation_id,
            control_type=control_type, class_name=class_name, index=index,
            max_depth=max_depth)
        self._check(target, "UIA_SET_TEXT", expected_fingerprint)
        target.control.value = str(text)[:MAX_UIA_TEXT_LENGTH]
        target.control.value_available = True
        return target

    def probe(self):
        self._record("probe", {})
        return {"name": "Fake desktop", "control_type": "PaneControl"}

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# Availability and the shared worker.
# ---------------------------------------------------------------------------
_availability: Optional[Availability] = None
_availability_lock = threading.Lock()
_worker: Optional[UiaWorker] = None
_worker_lock = threading.Lock()
_last_error = ""
_last_error_lock = threading.Lock()
_approvals: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], str] = {}
_approvals_lock = threading.Lock()


def _import_uia():
    import uiautomation as auto
    return auto


def availability(refresh: bool = False) -> Availability:
    global _availability
    with _availability_lock:
        if _availability is not None and not refresh:
            return _availability
        try:
            auto = _import_uia()
            version = str(getattr(auto, "__version__", "") or "")
            _availability = Availability(
                True, "uiautomation is importable", version)
        except Exception as error:
            _availability = Availability(
                False,
                f"uiautomation is unavailable: "
                f"{type(error).__name__}: {error}")
        return _availability


def available() -> bool:
    return availability().available


def availability_report() -> Dict[str, Any]:
    info = availability()
    return {
        "available": info.available,
        "reason": info.reason,
        "version": info.version,
        "actions": list(UIA_ACTION_NAMES) if info.available else [],
    }


def _real_backend_factory():
    return RealUiaBackend()


def worker() -> UiaWorker:
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = UiaWorker()
        return _worker


def set_worker_for_tests(value: Optional[UiaWorker]) -> None:
    global _worker
    with _worker_lock:
        _worker = value


def reset_for_tests() -> None:
    global _worker, _availability, _last_error
    with _worker_lock:
        old = _worker
        _worker = None
    if old is not None:
        old.shutdown()
    with _availability_lock:
        _availability = None
    with _last_error_lock:
        _last_error = ""
    with _approvals_lock:
        _approvals.clear()


def shutdown() -> None:
    global _worker
    with _worker_lock:
        active = _worker
        _worker = None
    if active is not None:
        active.shutdown()


def probe(timeout: Optional[float] = None) -> Dict[str, Any]:
    info = availability()
    if not info.available:
        return {"ok": False, "reason": info.reason}
    result = worker().call("probe", timeout or 2.0)
    if not result.ok:
        return {"ok": False, "reason": _error_text(result)}
    value = result.value if isinstance(result.value, dict) else {}
    return {
        "ok": True,
        "reason": (f"root control: {value.get('name', '')} "
                   f"({value.get('control_type', '')})"),
    }


def inspect_focused_control(timeout: Optional[float] = None) -> Dict[str, Any]:
    """
    Classify the control that keyboard input would currently reach.

    Returns a dict with ``status`` one of SAFE, PASSWORD or UNKNOWN, plus a
    short reason and a value-free control description. UNKNOWN is a first-class
    result: it means the focused control could not be inspected, and callers
    must apply their conservative policy rather than treating it as safe.
    """
    budget = clamp_timeout(2.0 if timeout is None else timeout)
    result = worker().call("focused_control", budget)
    if not result.ok:
        return {
            "status": "UNKNOWN",
            "reason": _error_text(result),
            "control": "",
            "password": False,
        }

    value = result.value
    if isinstance(value, FocusedControlInfo):
        data = value.to_dict()
        data["password"] = value.status == "PASSWORD"
        return data
    if isinstance(value, dict):
        status = str(value.get("status") or "UNKNOWN").upper()
        if status not in ("SAFE", "PASSWORD", "UNKNOWN"):
            status = "UNKNOWN"
        return {
            "status": status,
            "reason": str(value.get("reason") or ""),
            "control": str(value.get("control") or ""),
            "password": status == "PASSWORD",
        }
    return {
        "status": "UNKNOWN",
        "reason": "the UIA worker returned no focused-control information",
        "control": "",
        "password": False,
    }


# ---------------------------------------------------------------------------
# Request validation. Both the action validator and the handlers call these
# helpers, so a planned action cannot bypass a bound the model respects.
# ---------------------------------------------------------------------------
def clamp_timeout(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = DEFAULT_TIMEOUT
    return max(MIN_TIMEOUT, min(MAX_TIMEOUT, number))


def _int_param(value, name: str, low: int, high: int,
               default: Optional[int]) -> Optional[int]:
    if value is None or str(value).strip() == "":
        return default
    try:
        number = int(float(str(value).replace(",", "").strip()))
    except (TypeError, ValueError):
        raise UiaInvalidRequest(f"{name} must be a number")
    if number < low or number > high:
        raise UiaInvalidRequest(
            f"{name} must be between {low} and {high}")
    return number


def _clean_text(value, limit: int, name: str, required: bool = False) -> str:
    text = str(value or "").strip().strip('"').strip("'")
    if required and not text:
        raise UiaInvalidRequest(f"{name} is required")
    if len(text) > limit:
        raise UiaInvalidRequest(
            f"{name} is longer than {limit} characters")
    return text


def _get(params: Dict[str, Any], key: str):
    if key in params:
        return params[key]
    return params.get(key.lower())


def _request(action_name: str, params: Optional[Dict[str, Any]],
             require_window: bool = False,
             require_locator: bool = False,
             require_value: bool = False) -> Dict[str, Any]:
    params = params or {}
    window = _clean_text(_get(params, "WINDOW"), MAX_WINDOW_TITLE_LENGTH,
                         "WINDOW", required=require_window)
    name = _clean_text(_get(params, "NAME"), MAX_LOCATOR_LENGTH, "NAME")
    automation_id = _clean_text(
        _get(params, "AUTOMATION_ID"), MAX_AUTOMATION_ID_LENGTH,
        "AUTOMATION_ID")
    control_type = _clean_text(
        _get(params, "CONTROL_TYPE"), MAX_CONTROL_TYPE_LENGTH,
        "CONTROL_TYPE")
    class_name = _clean_text(
        _get(params, "CLASS_NAME"), MAX_CLASS_NAME_LENGTH, "CLASS_NAME")
    index = _int_param(_get(params, "INDEX"), "INDEX", 0, MAX_INDEX, None)
    max_depth = _int_param(
        _get(params, "MAX_DEPTH"), "MAX_DEPTH", 1, MAX_DEPTH, MAX_DEPTH)
    max_results = _int_param(
        _get(params, "MAX_RESULTS"), "MAX_RESULTS", 1, MAX_RESULTS,
        MAX_RESULTS)
    timeout = clamp_timeout(_get(params, "TIMEOUT"))
    text = ""
    if require_value:
        text = _clean_text(
            _get(params, "TEXT"), MAX_UIA_TEXT_LENGTH, "TEXT", required=True)

    if action_name in ("UIA_CLICK_CONTROL", "UIA_SET_TEXT") \
            and not (name or automation_id):
        raise UiaInvalidRequest(
            "a mutating UIA action requires a meaningful NAME or "
            "AUTOMATION_ID; CONTROL_TYPE or CLASS_NAME alone is not enough")
    if require_locator and not (name or automation_id
                                or control_type or class_name):
        raise UiaInvalidRequest(
            "a NAME, AUTOMATION_ID, CONTROL_TYPE or CLASS_NAME is required")

    return {
        "window": window,
        "name": name,
        "automation_id": automation_id,
        "control_type": control_type,
        "class_name": class_name,
        "index": index,
        "max_depth": max_depth,
        "max_results": max_results,
        "timeout": timeout,
        "text": text,
    }


def _call_kwargs(request: Dict[str, Any], include_value: bool = False,
                 include_text: bool = False) -> Dict[str, Any]:
    kwargs = {
        "window": request["window"] or None,
        "name": request["name"] or None,
        "automation_id": request["automation_id"] or None,
        "control_type": request["control_type"] or None,
        "class_name": request["class_name"] or None,
        "index": request["index"],
        "max_depth": request["max_depth"],
        "max_results": request["max_results"],
        "timeout": request["timeout"],
    }
    if include_value:
        kwargs["include_value"] = True
    if include_text:
        kwargs["text"] = request["text"]
    return kwargs


def _error_text(result: CallResult) -> str:
    labels = {
        "UNAVAILABLE": "UI Automation is unavailable",
        "TIMEOUT": "UI Automation call timed out",
        "WEDGED": "UI Automation backend is wedged",
        "INVALID": "invalid UI Automation request",
        "REFUSED": "UI Automation action refused",
        "NOT_FOUND": "control not found",
        "AMBIGUOUS": "control locator is ambiguous",
        "DISABLED": "control is disabled",
        "OFFSCREEN": "control is offscreen",
    }
    label = labels.get(result.status, "UI Automation error")
    return f"{label}: {result.error}" if result.error else label


def _fail(reason: str) -> bool:
    global _last_error
    with _last_error_lock:
        _last_error = str(reason)[:MAX_INFORMATION_LENGTH]
    return False


def last_error() -> str:
    with _last_error_lock:
        return _last_error


def clear_last_error() -> None:
    global _last_error
    with _last_error_lock:
        _last_error = ""


def _approval_key(action_name: str, params: Optional[Dict[str, Any]]):
    # Only meaningful parameters identify an approval. The public action
    # wrappers always build a full keyword dict, including optionals the model
    # never sent; if those ``None`` entries were part of the key, a fingerprint
    # stored from the model's params could never be found again.
    pairs = tuple(sorted(
        (str(key).upper(), str(value))
        for key, value in (params or {}).items()
        if value is not None and str(value).strip() != ""))
    return (str(action_name).upper(), pairs)


def mark_confirmed(action_name: str, params: Optional[Dict[str, Any]],
                   fingerprint: str) -> None:
    with _approvals_lock:
        _approvals[_approval_key(action_name, params)] = str(fingerprint)


def _take_approval(action_name: str,
                   params: Optional[Dict[str, Any]]) -> str:
    with _approvals_lock:
        return _approvals.pop(_approval_key(action_name, params), "")


def _format_target(target: ResolvedTarget, include_value: bool = False) -> str:
    text = target.describe(include_value=include_value)
    return text[:MAX_INFORMATION_LENGTH]


def _format_matches(matches: List[ControlInfo], window: str = "") -> str:
    header = f"{len(matches)} control(s)"
    if window:
        header += f" in window '{window}'"
    lines = [header]
    for position, control in enumerate(matches):
        lines.append(f"{position}. {control.describe()}")
    return "\n".join(lines)[:MAX_INFORMATION_LENGTH]


def _run_read(action_name: str, method: str, params: Dict[str, Any],
              require_locator: bool = False,
              require_window: bool = False,
              extra_timeout: float = 0.0) -> Any:
    try:
        request = _request(action_name, params,
                           require_window=require_window,
                           require_locator=require_locator)
        result = worker().call(
            method, request["timeout"] + extra_timeout,
            **_call_kwargs(request))
        if not result.ok:
            return _fail(_error_text(result))
        value = result.value
        if isinstance(value, ResolvedTarget):
            return _format_target(value, include_value=False)
        if isinstance(value, list):
            return _format_matches(value, request["window"])
        if isinstance(value, dict):
            return str(value)[:MAX_INFORMATION_LENGTH]
        return str(value)[:MAX_INFORMATION_LENGTH]
    except UiaError as error:
        return _fail(str(error))
    except Exception as error:                   # noqa: BLE001 - safe result
        return _fail(f"{action_name} failed: {type(error).__name__}: {error}")


def _run_mutate(action_name: str, method: str,
                params: Dict[str, Any]) -> Any:
    try:
        request = _request(
            action_name, params, require_window=True,
            require_locator=True,
            require_value=(action_name == "UIA_SET_TEXT"))
        approval = _take_approval(action_name, params)
        kwargs = _call_kwargs(
            request, include_text=(action_name == "UIA_SET_TEXT"))
        kwargs["expected_fingerprint"] = approval
        result = worker().call(method, request["timeout"] + 1.0, **kwargs)
        if not result.ok:
            return _fail(_error_text(result))
        value = result.value
        if isinstance(value, ResolvedTarget):
            return f"{action_name}: {_format_target(value)}"
        return f"{action_name}: done"
    except UiaError as error:
        return _fail(str(error))
    except Exception as error:                   # noqa: BLE001 - safe result
        return _fail(f"{action_name} failed: {type(error).__name__}: {error}")


# ---------------------------------------------------------------------------
# Public actions. Their signatures match the lowercased ActionSpec parameters.
# ---------------------------------------------------------------------------
def uia_list_controls(window=None, control_type=None, max_depth=None,
                      max_results=None, timeout=None):
    return _run_read(
        "UIA_LIST_CONTROLS", "list_controls",
        {"WINDOW": window, "CONTROL_TYPE": control_type,
         "MAX_DEPTH": max_depth, "MAX_RESULTS": max_results,
         "TIMEOUT": timeout})


def uia_find_control(window=None, name=None, automation_id=None,
                     control_type=None, class_name=None, index=None,
                     max_depth=None, max_results=None, timeout=None):
    try:
        request = _request(
            "UIA_FIND_CONTROL",
            {"WINDOW": window, "NAME": name,
             "AUTOMATION_ID": automation_id, "CONTROL_TYPE": control_type,
             "CLASS_NAME": class_name, "INDEX": index,
             "MAX_DEPTH": max_depth, "MAX_RESULTS": max_results,
             "TIMEOUT": timeout},
            require_locator=True)
        result = worker().call(
            "find_controls", request["timeout"],
            **_call_kwargs(request))
        if not result.ok:
            return _fail(_error_text(result))
        matches = list(result.value or [])
        if request["index"] is not None:
            position = request["index"]
            if position >= len(matches):
                return _fail(
                    f"control not found: INDEX {position} is outside the "
                    f"{len(matches)} match(es)")
            matches = [matches[position]]
        return _format_matches(matches, request["window"])
    except UiaError as error:
        return _fail(str(error))
    except Exception as error:                   # noqa: BLE001 - safe result
        return _fail(
            f"UIA_FIND_CONTROL failed: {type(error).__name__}: {error}")


def uia_get_control(window=None, name=None, automation_id=None,
                    control_type=None, class_name=None, index=None,
                    max_depth=None, timeout=None):
    try:
        request = _request(
            "UIA_GET_CONTROL",
            {"WINDOW": window, "NAME": name,
             "AUTOMATION_ID": automation_id, "CONTROL_TYPE": control_type,
             "CLASS_NAME": class_name, "INDEX": index,
             "MAX_DEPTH": max_depth, "TIMEOUT": timeout},
            require_locator=True)
        result = worker().call(
            "get_value", request["timeout"],
            **_call_kwargs(request, include_value=True))
        if not result.ok:
            return _fail(_error_text(result))
        return _format_target(result.value, include_value=True)
    except UiaError as error:
        return _fail(str(error))
    except Exception as error:                   # noqa: BLE001 - safe result
        return _fail(
            f"UIA_GET_CONTROL failed: {type(error).__name__}: {error}")


def uia_wait_for_control(window=None, name=None, automation_id=None,
                         control_type=None, class_name=None, index=None,
                         max_depth=None, timeout=None):
    return _run_read(
        "UIA_WAIT_FOR_CONTROL", "wait_for_control",
        {"WINDOW": window, "NAME": name,
         "AUTOMATION_ID": automation_id, "CONTROL_TYPE": control_type,
         "CLASS_NAME": class_name, "INDEX": index,
         "MAX_DEPTH": max_depth, "TIMEOUT": timeout},
        require_locator=True, extra_timeout=0.5)


def uia_click_control(window=None, name=None, automation_id=None,
                      control_type=None, class_name=None, index=None,
                      max_depth=None, timeout=None):
    return _run_mutate(
        "UIA_CLICK_CONTROL", "click",
        {"WINDOW": window, "NAME": name,
         "AUTOMATION_ID": automation_id, "CONTROL_TYPE": control_type,
         "CLASS_NAME": class_name, "INDEX": index,
         "MAX_DEPTH": max_depth, "TIMEOUT": timeout})


def uia_set_text(window=None, name=None, automation_id=None,
                 control_type=None, class_name=None, index=None,
                 max_depth=None, timeout=None, text=""):
    return _run_mutate(
        "UIA_SET_TEXT", "set_text",
        {"WINDOW": window, "NAME": name,
         "AUTOMATION_ID": automation_id, "CONTROL_TYPE": control_type,
         "CLASS_NAME": class_name, "INDEX": index,
         "MAX_DEPTH": max_depth, "TIMEOUT": timeout, "TEXT": text})


# ---------------------------------------------------------------------------
# Confirmation preview and evidence.
# ---------------------------------------------------------------------------
def _confirmation_reason(target: ResolvedTarget) -> str:
    reasons: List[str] = []
    if target.control.password:
        reasons.append("password field")
    try:
        import agent_windows
        risk = agent_windows.classify_window_risk(
            target.window.title, target.window.process,
            target.window.class_name)
        if risk.get("terminal"):
            reasons.append("terminal window")
        if risk.get("run_dialog"):
            reasons.append("Run dialog")
        if not risk.get("identified"):
            reasons.append("window could not be identified")
    except Exception:
        reasons.append("window risk could not be checked")

    text = " ".join((
        target.control.name, target.control.automation_id,
        target.control.class_name,
    )).lower()
    if any(word in text for word in DESTRUCTIVE_WORDS):
        reasons.append("destructive-looking control")
    # Keep the order stable and remove duplicates.
    seen = set()
    unique = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            unique.append(reason)
    return "; ".join(unique)


def preview_target(action_name: str, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Resolve a mutating UIA target before it is touched.

    The engine uses this to decide whether a confirmation is required and, if
    one is, to describe the real window and control rather than the model's
    words. A password field is refused for UIA_SET_TEXT here, before any
    confirmation prompt can be shown.
    """
    action_name = str(action_name or "").upper()
    if action_name not in ("UIA_CLICK_CONTROL", "UIA_SET_TEXT"):
        return {"ok": False, "refused": True,
                "reason": f"{action_name} is not a mutating UIA action",
                "requires_confirmation": False, "description": "",
                "fingerprint": ""}
    try:
        request = _request(
            action_name, params, require_window=True,
            require_locator=True,
            require_value=(action_name == "UIA_SET_TEXT"))
        result = worker().call(
            "resolve", request["timeout"],
            **_call_kwargs(request))
        if not result.ok:
            return {"ok": False, "refused": True,
                    "reason": _error_text(result),
                    "requires_confirmation": False,
                    "description": "", "fingerprint": ""}
        target = result.value
        if action_name == "UIA_SET_TEXT" and target.control.password:
            return {"ok": False, "refused": True,
                    "reason": "refusing to set text in a password field",
                    "requires_confirmation": False,
                    "description": target.describe(include_value=False),
                    "fingerprint": target.fingerprint()}
        reason = _confirmation_reason(target)
        return {
            "ok": True,
            "refused": False,
            "requires_confirmation": bool(reason),
            "reason": reason,
            "description": target.describe(include_value=False),
            "fingerprint": target.fingerprint(),
        }
    except UiaError as error:
        return {"ok": False, "refused": True, "reason": str(error),
                "requires_confirmation": False, "description": "",
                "fingerprint": ""}
    except Exception as error:                   # noqa: BLE001 - safe result
        return {"ok": False, "refused": True,
                "reason": f"{type(error).__name__}: {error}",
                "requires_confirmation": False, "description": "",
                "fingerprint": ""}


def _comparable_text(value: str) -> str:
    """
    Normalize text for evidence comparison.

    A control is free to store line breaks as CRLF or CR, and rich-edit
    controls commonly omit the final paragraph mark when reading text back.
    Neither difference means the requested text was not set, so compare
    normalized line endings and allow one trailing line break.
    """
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    return text


def verify_set_text(params: Optional[Dict[str, Any]],
                    timeout: Optional[float] = None) -> Dict[str, str]:
    """
    Compare a control's value with the text UIA_SET_TEXT asked for.

    Only lengths are reported, never either string, so a failed comparison
    cannot leak a password or any other value into a log.
    """
    try:
        request = _request(
            "UIA_SET_TEXT", params, require_window=True,
            require_locator=True, require_value=True)
        result = worker().call(
            "get_value", timeout or request["timeout"],
            **_call_kwargs(request, include_value=True))
        if not result.ok:
            return {"status": "UNKNOWN", "reason": _error_text(result)}
        target = result.value
        if target.control.password:
            return {"status": "UNKNOWN",
                    "reason": "password values are never read"}
        if not target.control.value_available:
            return {"status": "UNKNOWN",
                    "reason": "the control does not expose a readable value"}
        expected = request["text"]
        actual = target.control.value
        if _comparable_text(actual) == _comparable_text(expected):
            return {"status": "SUCCESS",
                    "reason": (f"the control now contains the requested text "
                               f"({len(expected)} chars)")}
        return {"status": "FAILURE",
                "reason": (f"the control value differs from the requested text "
                           f"({len(actual)} vs {len(expected)} chars)")}
    except UiaError as error:
        return {"status": "UNKNOWN", "reason": str(error)}
    except Exception as error:                   # noqa: BLE001 - safe result
        return {"status": "UNKNOWN",
                "reason": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------------
# Registration.
# ---------------------------------------------------------------------------
def register(register_spec, register_handler, force: bool = False) -> int:
    """
    Publish the UIA actions, or nothing at all when UIA is unavailable.

    ``force`` exists for tests and for a caller that has already decided the
    actions should be visible; normal startup never forces them.
    """
    if not force and not available():
        return 0

    specs = (
        {
            "name": "UIA_LIST_CONTROLS",
            "params": (("WINDOW", "window_title"),
                       ("CONTROL_TYPE", "control_type"),
                       ("MAX_DEPTH", "int"), ("MAX_RESULTS", "int"),
                       ("TIMEOUT", "float")),
            "optional": ("WINDOW", "CONTROL_TYPE", "MAX_DEPTH",
                         "MAX_RESULTS", "TIMEOUT"),
            "example": "WINDOW: Notepad MAX_DEPTH: 4 MAX_RESULTS: 30",
            "verify": False, "expects_change": False,
            "repeatable": True,
            "expect": "The controls exposed by the window are reported back.",
        },
        {
            "name": "UIA_FIND_CONTROL",
            "params": (("WINDOW", "window_title"), ("NAME", "locator"),
                       ("AUTOMATION_ID", "automation_id"),
                       ("CONTROL_TYPE", "control_type"),
                       ("CLASS_NAME", "locator"), ("INDEX", "int"),
                       ("MAX_DEPTH", "int"), ("MAX_RESULTS", "int"),
                       ("TIMEOUT", "float")),
            "optional": ("WINDOW", "NAME", "AUTOMATION_ID", "CONTROL_TYPE",
                         "CLASS_NAME", "INDEX", "MAX_DEPTH", "MAX_RESULTS",
                         "TIMEOUT"),
            "one_of": (("NAME", "AUTOMATION_ID", "CONTROL_TYPE", "CLASS_NAME"),),
            "example": "WINDOW: Notepad NAME: Save",
            "verify": False, "expects_change": False,
            "repeatable": True,
            "expect": "The matching controls are reported back.",
        },
        {
            "name": "UIA_GET_CONTROL",
            "params": (("WINDOW", "window_title"), ("NAME", "locator"),
                       ("AUTOMATION_ID", "automation_id"),
                       ("CONTROL_TYPE", "control_type"),
                       ("CLASS_NAME", "locator"), ("INDEX", "int"),
                       ("MAX_DEPTH", "int"), ("TIMEOUT", "float")),
            "optional": ("WINDOW", "NAME", "AUTOMATION_ID", "CONTROL_TYPE",
                         "CLASS_NAME", "INDEX", "MAX_DEPTH", "TIMEOUT"),
            "one_of": (("NAME", "AUTOMATION_ID", "CONTROL_TYPE", "CLASS_NAME"),),
            "example": "WINDOW: Notepad NAME: Text editor",
            "verify": False, "expects_change": False,
            "repeatable": True,
            "expect": "The control's state and redacted value are reported back.",
        },
        {
            "name": "UIA_WAIT_FOR_CONTROL",
            "params": (("WINDOW", "window_title"), ("NAME", "locator"),
                       ("AUTOMATION_ID", "automation_id"),
                       ("CONTROL_TYPE", "control_type"),
                       ("CLASS_NAME", "locator"), ("INDEX", "int"),
                       ("MAX_DEPTH", "int"), ("TIMEOUT", "float")),
            "optional": ("WINDOW", "NAME", "AUTOMATION_ID", "CONTROL_TYPE",
                         "CLASS_NAME", "INDEX", "MAX_DEPTH", "TIMEOUT"),
            "one_of": (("NAME", "AUTOMATION_ID", "CONTROL_TYPE", "CLASS_NAME"),),
            "example": "WINDOW: Notepad NAME: Save TIMEOUT: 5",
            "verify": False, "expects_change": False,
            "repeatable": True,
            "expect": "The requested control appears within the timeout.",
        },
        {
            "name": "UIA_CLICK_CONTROL",
            "params": (("WINDOW", "window_title"), ("NAME", "locator"),
                       ("AUTOMATION_ID", "automation_id"),
                       ("CONTROL_TYPE", "control_type"),
                       ("CLASS_NAME", "locator"), ("INDEX", "int"),
                       ("MAX_DEPTH", "int"), ("TIMEOUT", "float")),
            "optional": ("NAME", "AUTOMATION_ID", "CONTROL_TYPE",
                         "CLASS_NAME", "INDEX", "MAX_DEPTH", "TIMEOUT"),
            "one_of": (("NAME", "AUTOMATION_ID"),),
            "example": "WINDOW: Notepad NAME: Save",
            "verify": True, "expects_change": True,
            "repeatable": False,
            "expect": "The control should have responded to the click.",
        },
        {
            "name": "UIA_SET_TEXT",
            "params": (("WINDOW", "window_title"), ("NAME", "locator"),
                       ("AUTOMATION_ID", "automation_id"),
                       ("CONTROL_TYPE", "control_type"),
                       ("CLASS_NAME", "locator"), ("INDEX", "int"),
                       ("MAX_DEPTH", "int"), ("TIMEOUT", "float"),
                       ("TEXT", "uia_text")),
            "optional": ("NAME", "AUTOMATION_ID", "CONTROL_TYPE",
                         "CLASS_NAME", "INDEX", "MAX_DEPTH", "TIMEOUT"),
            "one_of": (("NAME", "AUTOMATION_ID"),),
            "example": "WINDOW: Notepad NAME: Text editor TEXT: hello",
            "verify": True, "expects_change": True,
            "repeatable": False,
            "expect": "The control should now contain the requested text.",
        },
    )

    for spec in specs:
        register_spec(spec)

    register_handler("UIA_LIST_CONTROLS", uia_list_controls, info=True)
    register_handler("UIA_FIND_CONTROL", uia_find_control, info=True)
    register_handler("UIA_GET_CONTROL", uia_get_control, info=True)
    register_handler("UIA_WAIT_FOR_CONTROL", uia_wait_for_control, info=True)
    register_handler("UIA_CLICK_CONTROL", uia_click_control)
    register_handler("UIA_SET_TEXT", uia_set_text)
    return len(specs)
