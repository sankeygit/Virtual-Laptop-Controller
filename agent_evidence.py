"""
agent_evidence.py - proof that comes from Windows, not from a model.

Some actions have an outcome that can be read directly: a file exists or it
does not, a window is present or gone, an application process is running. For
those, asking a vision model to grade a screenshot is slower and weaker than
asking the operating system.

Phase 3 makes the answer three-valued:

    SUCCESS  reliable evidence confirms the expected result
    FAILURE  reliable evidence contradicts the expected result
    UNKNOWN  the result cannot be established from this source

UNKNOWN is not failure. A check that cannot see something must never make the
engine repeat a side-effecting action. The old positive-only interface is kept
as ``verify()``: it returns the reason string for SUCCESS and ``None`` for
everything else, exactly as before.
"""

import os
from dataclasses import dataclass
from typing import Optional

STATUS_SUCCESS = "SUCCESS"
STATUS_FAILURE = "FAILURE"
STATUS_UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Evidence:
    status: str
    reason: str = ""
    source: str = "windows"

    @property
    def success(self) -> bool:
        return self.status == STATUS_SUCCESS

    @property
    def failure(self) -> bool:
        return self.status == STATUS_FAILURE

    @property
    def unknown(self) -> bool:
        return self.status == STATUS_UNKNOWN


def _result(status: str, reason: str = "",
            source: str = "windows") -> Evidence:
    return Evidence(status=status, reason=reason, source=source)


def _expanded(path) -> Optional[str]:
    """Expand a user-written path through agent_files, or return None."""
    if not path:
        return None
    try:
        import agent_files
        return agent_files.expand_path(path)
    except Exception:
        text = str(path).strip()
        return os.path.abspath(text) if text else None


def _existing_file(path) -> Evidence:
    expanded = _expanded(path)
    if not expanded:
        return _result(STATUS_UNKNOWN, "no usable path was supplied")
    if os.path.isfile(expanded):
        return _result(STATUS_SUCCESS, f"{expanded} exists on disk")
    if os.path.isdir(expanded):
        return _result(STATUS_FAILURE,
                       f"{expanded} is a folder, not a file")
    return _result(STATUS_FAILURE, f"{expanded} does not exist on disk")


def _missing_path(path) -> Evidence:
    expanded = _expanded(path)
    if not expanded:
        return _result(STATUS_UNKNOWN, "no usable path was supplied")
    if not os.path.exists(expanded):
        return _result(STATUS_SUCCESS, f"{expanded} no longer exists")
    return _result(STATUS_FAILURE, f"{expanded} still exists")


def _existing_folder(path) -> Evidence:
    expanded = _expanded(path)
    if not expanded:
        return _result(STATUS_UNKNOWN, "no usable path was supplied")
    if os.path.isdir(expanded):
        return _result(STATUS_SUCCESS, f"{expanded} exists as a folder")
    if os.path.exists(expanded):
        return _result(STATUS_FAILURE,
                       f"{expanded} exists but is not a folder")
    return _result(STATUS_FAILURE, f"{expanded} does not exist as a folder")


def _open_app(app) -> Evidence:
    """A running app is proven by its window, or by its process if it has none."""
    if not app:
        return _result(STATUS_UNKNOWN, "no application name was supplied")
    try:
        import agent_apps
        import agent_windows
        entry = agent_apps.lookup_app(app)
    except Exception:
        return _result(STATUS_UNKNOWN, "the application registry is unavailable")
    if entry is None:
        # The registry is curated, not exhaustive. A visible window whose
        # title contains the requested name is still real evidence, and the
        # engine should not discard it just because the name is unregistered.
        window = agent_windows.find_window(app)
        if window is not None:
            return _result(
                STATUS_SUCCESS,
                f"{app!r} has a visible window: {window.get('title', '')}")
        return _result(
            STATUS_UNKNOWN,
            f"the application registry does not know {app!r} and no visible "
            f"window title matches it")

    # A window is what the user was promised. For an entry with a known
    # window, a process alone is not enough: it could be running in the tray
    # with nothing visible.
    if entry.window:
        window = agent_windows.find_window(entry.window,
                                           process=entry.process or None)
        if window is not None:
            return _result(
                STATUS_SUCCESS,
                f"{entry.display} has a visible window: "
                f"{window.get('title', '')}")
        # A launch can be slow, and a process can be starting in the tray. This
        # is not reliable proof of failure, so it stays UNKNOWN and the vision
        # check still gets its chance.
        return _result(
            STATUS_UNKNOWN,
            f"no visible window for {entry.display} yet")

    # Packaged applications often have an awkward or changing window title,
    # so their process is the best evidence available.
    try:
        if agent_apps.app_is_running(entry, deep=True):
            return _result(STATUS_SUCCESS,
                           f"{entry.display} is running as {entry.process}")
    except Exception:
        return _result(STATUS_UNKNOWN,
                       f"could not read the process state of {entry.display}")
    return _result(STATUS_UNKNOWN,
                   f"{entry.display} is not running yet")


def _renamed(old_path, new_path) -> Evidence:
    old_path = _expanded(old_path)
    new_path = _expanded(new_path)
    if not old_path or not new_path:
        return _result(STATUS_UNKNOWN, "both paths are required")
    old_exists = os.path.exists(old_path)
    new_exists = os.path.exists(new_path)
    if new_exists and not old_exists:
        return _result(STATUS_SUCCESS, f"{old_path} is now {new_path}")
    if old_exists and not new_exists:
        return _result(
            STATUS_FAILURE,
            f"{old_path} still exists and {new_path} does not")
    return _result(
        STATUS_UNKNOWN,
        f"the rename cannot be judged (old exists={old_exists}, "
        f"new exists={new_exists})")


def _copied(source, destination) -> Evidence:
    source = _expanded(source)
    destination = _expanded(destination)
    if not source or not destination:
        return _result(STATUS_UNKNOWN, "both paths are required")
    if not os.path.exists(source):
        return _result(STATUS_UNKNOWN, f"{source} does not exist")
    if not os.path.exists(destination):
        return _result(STATUS_FAILURE,
                       f"no copy exists at {destination}")
    if os.path.isfile(source) and os.path.isfile(destination):
        try:
            if os.path.getsize(source) != os.path.getsize(destination):
                return _result(
                    STATUS_FAILURE,
                    f"{destination} exists but its size differs from "
                    f"{source}")
        except OSError:
            return _result(STATUS_UNKNOWN,
                           f"the size of {destination} could not be read")
    return _result(STATUS_SUCCESS, f"a copy exists at {destination}")


def _moved(source, destination) -> Evidence:
    source = _expanded(source)
    destination = _expanded(destination)
    if not source or not destination:
        return _result(STATUS_UNKNOWN, "both paths are required")
    source_exists = os.path.exists(source)
    destination_exists = os.path.exists(destination)
    if destination_exists and not source_exists:
        return _result(STATUS_SUCCESS, f"{source} is now {destination}")
    if source_exists and not destination_exists:
        return _result(
            STATUS_FAILURE,
            f"{source} still exists and {destination} does not")
    return _result(
        STATUS_UNKNOWN,
        f"the move cannot be judged (source exists={source_exists}, "
        f"destination exists={destination_exists})")


def _window_gone(title) -> Evidence:
    if not title:
        return _result(STATUS_UNKNOWN, "no window title was supplied")
    try:
        import agent_windows
        window = agent_windows.find_window(title)
    except Exception:
        return _result(STATUS_UNKNOWN, "the window layer is unavailable")
    if window is None:
        return _result(STATUS_SUCCESS,
                       f"no visible window matches '{title}'")
    return _result(
        STATUS_FAILURE,
        f"a window still matches '{title}': {window.get('title', '')}")


def _uia_set_text(params) -> Evidence:
    """Compare the control value with the text UIA_SET_TEXT requested."""
    try:
        import agent_uia
        result = agent_uia.verify_set_text(params)
    except Exception as error:
        return _result(STATUS_UNKNOWN,
                       f"UI Automation evidence is unavailable: "
                       f"{type(error).__name__}: {error}",
                       source="uia")
    status = str(result.get("status") or STATUS_UNKNOWN).upper()
    if status not in (STATUS_SUCCESS, STATUS_FAILURE, STATUS_UNKNOWN):
        status = STATUS_UNKNOWN
    return _result(status, str(result.get("reason") or ""), source="uia")


def evaluate(action_name, params=None) -> Evidence:
    """
    Three-valued evidence for one action, read without looking at pixels.

    The checks are intentionally narrow. A file existing proves CREATE_FILE;
    it does not prove OPEN_FILE opened it, so OPEN_FILE stays UNKNOWN here and
    keeps its vision check.
    """
    name = str(action_name or "").strip().upper()
    params = params or {}

    if name == "OPEN_APP":
        return _open_app(params.get("APP"))
    if name == "CREATE_FILE":
        return _existing_file(params.get("PATH"))
    if name == "DELETE_FILE":
        return _missing_path(params.get("PATH"))
    if name == "RENAME_FILE":
        return _renamed(params.get("OLD_PATH"), params.get("NEW_PATH"))
    if name == "COPY_FILE":
        return _copied(params.get("SOURCE"), params.get("DESTINATION"))
    if name == "MOVE_FILE":
        return _moved(params.get("SOURCE"), params.get("DESTINATION"))
    if name == "CREATE_FOLDER":
        return _existing_folder(params.get("PATH"))
    if name == "DELETE_PATH":
        return _missing_path(params.get("PATH"))
    if name == "CLOSE_WINDOW_BY_TITLE":
        return _window_gone(params.get("TITLE"))
    if name == "UIA_SET_TEXT":
        return _uia_set_text(params)
    return _result(STATUS_UNKNOWN,
                   f"no programmatic check exists for {name or 'this action'}")


def verify(action_name, params=None) -> Optional[str]:
    """
    Backward-compatible positive-only interface.

    A reason string when the action's result is proven successful, otherwise
    None. Callers that need to distinguish FAILURE from UNKNOWN use
    ``evaluate()`` instead.
    """
    evidence = evaluate(action_name, params)
    return evidence.reason if evidence.status == STATUS_SUCCESS else None
