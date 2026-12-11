"""
agent_windows.py - real Windows window, clipboard and power control.

Everything here uses the Win32 API through ctypes, so no extra pip package is
needed. Every public function is defensive: it returns a sensible value instead
of raising, because the agent must survive a window that closed mid-call.

Used by agent_step28.py for the Phase 2 action set:
    window listing / activation / moving / snapping
    real minimize, maximize, restore and close for a chosen window
    clipboard read and write
    volume stepping and mute
    lock, sign out, sleep, restart, shut down, empty recycle bin
"""

import ctypes
import ctypes.wintypes as wintypes
import re
import time

user32 = ctypes.WinDLL("user32", use_last_error=True) if hasattr(ctypes, "WinDLL") else None
kernel32 = (ctypes.WinDLL("kernel32", use_last_error=True)
            if hasattr(ctypes, "WinDLL") else None)
shell32 = (ctypes.WinDLL("shell32", use_last_error=True)
           if hasattr(ctypes, "WinDLL") else None)

# --- Win32 constants -------------------------------------------------------
SW_HIDE = 0
SW_SHOWMINIMIZED = 2
SW_MAXIMIZE = 3
SW_SHOW = 5
SW_MINIMIZE = 6
SW_RESTORE = 9

WM_CLOSE = 0x0010

SPI_GETWORKAREA = 0x0030

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

SHR_NOERROR = 0x00000000

EWX_LOGOFF = 0x00000000
EWX_SHUTDOWN = 0x00000001
EWX_REBOOT = 0x00000002
EWX_FORCE = 0x00000004

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

# Virtual desktop metrics. A multi-monitor desktop can start at a negative
# coordinate (a monitor placed left of the primary one), so the virtual screen
# is a rectangle, not an origin-anchored size.
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SM_CMONITORS = 80

# mouse_event flags. ABSOLUTE is intentionally not used: SetCursorPos places
# the pointer in virtual-desktop coordinates first, then a relative click is
# synthesised at that exact spot. PyAutoGUI's own click path normalises to the
# primary monitor, which is why it cannot reach a second display.
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040

# Windows that can turn typed text into a command. The agent must not send
# keystrokes to one of these without an explicit confirmation.
TERMINAL_PROCESSES = {
    "cmd.exe", "powershell.exe", "pwsh.exe", "windowsterminal.exe", "wt.exe",
    "conhost.exe", "openconsole.exe", "bash.exe", "wsl.exe", "ubuntu.exe",
    "debian.exe", "kali.exe",
}
TERMINAL_CLASSES = {
    "consolewindowclass", "cascadia_hosting_window_class",
    "windowsterminal", "mintty",
}
RUN_DIALOG_CLASS = "#32770"

# Callback signature for EnumWindows. Defined before _configure_api() because
# the API declarations below need it as an argument type.
WINDOWENUMPROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
)


def available():
    return user32 is not None


def _configure_api():
    """
    Declare argument and return types.

    Without this, ctypes assumes a 32-bit int return, which silently truncates
    64-bit HANDLE values (clipboard, process handles) and makes those calls
    fail. SendMessageW is deliberately left untyped because it receives a
    unicode buffer that must be passed as a raw pointer.
    """
    if not available():
        return

    declarations = (
        (kernel32, "GlobalAlloc", [wintypes.UINT, ctypes.c_size_t], wintypes.HGLOBAL),
        (kernel32, "GlobalLock", [wintypes.HGLOBAL], ctypes.c_void_p),
        (kernel32, "GlobalUnlock", [wintypes.HGLOBAL], wintypes.BOOL),
        (kernel32, "GetCurrentThreadId", [], wintypes.DWORD),
        (kernel32, "OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD],
         wintypes.HANDLE),
        (kernel32, "CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        (kernel32, "QueryFullProcessImageNameW",
         [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)],
         wintypes.BOOL),
        (user32, "GetClipboardData", [wintypes.UINT], wintypes.HANDLE),
        (user32, "SetClipboardData", [wintypes.UINT, wintypes.HANDLE], wintypes.HANDLE),
        (user32, "IsClipboardFormatAvailable", [wintypes.UINT], wintypes.BOOL),
        (user32, "EmptyClipboard", [], wintypes.BOOL),
        (user32, "OpenClipboard", [wintypes.HWND], wintypes.BOOL),
        (user32, "CloseClipboard", [], wintypes.BOOL),
        (user32, "GetForegroundWindow", [], wintypes.HWND),
        (user32, "GetWindowThreadProcessId", [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)],
         wintypes.DWORD),
        (user32, "SetForegroundWindow", [wintypes.HWND], wintypes.BOOL),
        (user32, "BringWindowToTop", [wintypes.HWND], wintypes.BOOL),
        (user32, "ShowWindow", [wintypes.HWND, ctypes.c_int], wintypes.BOOL),
        (user32, "IsWindowVisible", [wintypes.HWND], wintypes.BOOL),
        (user32, "IsIconic", [wintypes.HWND], wintypes.BOOL),
        (user32, "PostMessageW", [wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                  wintypes.LPARAM], wintypes.BOOL),
        (user32, "AttachThreadInput", [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL],
         wintypes.BOOL),
        (user32, "GetSystemMetrics", [ctypes.c_int], ctypes.c_int),
        (user32, "SystemParametersInfoW", [wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                                           wintypes.UINT], wintypes.BOOL),
        (user32, "LockWorkStation", [], wintypes.BOOL),
        (user32, "ExitWindowsEx", [wintypes.UINT, wintypes.DWORD], wintypes.BOOL),
        (user32, "GetWindowRect", [wintypes.HWND, ctypes.POINTER(wintypes.RECT)],
         wintypes.BOOL),
        (user32, "GetWindowTextLengthW", [wintypes.HWND], ctypes.c_int),
        (user32, "GetWindowTextW", [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int],
         ctypes.c_int),
        (user32, "GetClassNameW", [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int],
         ctypes.c_int),
        (user32, "EnumWindows", [WINDOWENUMPROC, wintypes.LPARAM], wintypes.BOOL),
        (user32, "SetWindowPos",
         [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
          ctypes.c_int, wintypes.UINT], wintypes.BOOL),
        (user32, "SetCursorPos", [ctypes.c_int, ctypes.c_int], wintypes.BOOL),
        (user32, "GetCursorPos", [ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
        (user32, "mouse_event",
         [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
          ctypes.c_size_t], None),
    )

    for library, name, argtypes, restype in declarations:
        if library is None:
            continue
        function = getattr(library, name, None)
        if function is None:
            continue
        try:
            function.argtypes = argtypes
            function.restype = restype
        except Exception:
            pass


_configure_api()


# ============================================================
# SCREEN AND WORK AREA
# ============================================================

def get_screen_size():
    """(width, height) of the primary monitor."""
    if not available():
        return (0, 0)
    return (int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1)))


def enable_dpi_awareness():
    """
    Make this process per-monitor DPI aware.

    Without it Windows lies about the desktop size on a scaled display: a
    125% monitor reports 1536x864 instead of 1920x1080, so every screenshot
    and every click is silently off by the scale factor. Per-monitor v2 is
    tried first; the older system-aware call is the fallback for Windows
    versions that do not expose shcore.
    """
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        # 2 == PROCESS_PER_MONITOR_DPI_AWARE
        if shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except Exception:
        pass
    try:
        if user32 is not None and user32.SetProcessDPIAware():
            return True
    except Exception:
        pass
    return False


def virtual_screen_rect():
    """
    (x, y, width, height) of the whole virtual desktop.

    The origin can be negative when a monitor sits left of or above the
    primary one, so callers must treat the rectangle as offsets, not as a
    size measured from (0, 0).
    """
    if not available():
        return (0, 0, 0, 0)
    try:
        x = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        y = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        width = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        height = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        if width > 0 and height > 0:
            return (x, y, width, height)
    except Exception:
        pass
    width, height = get_screen_size()
    return (0, 0, width, height)


def monitor_count():
    """How many monitors the virtual desktop spans; at least 1 when available."""
    if not available():
        return 0
    try:
        return max(1, int(user32.GetSystemMetrics(SM_CMONITORS)))
    except Exception:
        return 1


def cursor_position():
    """Current pointer position in virtual-desktop coordinates."""
    if not available():
        return None
    point = wintypes.POINT()
    try:
        if user32.GetCursorPos(ctypes.byref(point)):
            return (int(point.x), int(point.y))
    except Exception:
        pass
    return None


def set_cursor_pos(x, y):
    """Place the pointer at an exact virtual-desktop coordinate."""
    if not available():
        return False
    try:
        return bool(user32.SetCursorPos(int(x), int(y)))
    except Exception:
        return False


def _mouse_event(flags):
    try:
        user32.mouse_event(flags, 0, 0, 0, 0)
        return True
    except Exception:
        return False


def mouse_move_to(x, y, duration=0.2):
    """
    Smoothly move the pointer to (x, y) in virtual-desktop coordinates.

    Steps are computed from the current position so a cross-monitor move does
    not teleport; the final placement is still an exact SetCursorPos.
    """
    target = (int(x), int(y))
    if duration and duration > 0:
        start = cursor_position()
        if start is not None:
            steps = max(1, min(60, int(float(duration) / 0.015)))
            for step in range(1, steps + 1):
                fraction = step / steps
                px = round(start[0] + (target[0] - start[0]) * fraction)
                py = round(start[1] + (target[1] - start[1]) * fraction)
                set_cursor_pos(px, py)
                time.sleep(0.01)
    return set_cursor_pos(*target)


def mouse_click(x, y, button="left", double=False):
    """
    Click at an exact virtual-desktop coordinate.

    Returns False when the Win32 call is unavailable, so the caller can fall
    back to PyAutoGUI instead of silently doing nothing.
    """
    if not available():
        return False
    if not set_cursor_pos(x, y):
        return False
    if str(button).lower() == "right":
        down, up = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
    elif str(button).lower() == "middle":
        down, up = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
    else:
        down, up = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
    repeats = 2 if double else 1
    for index in range(repeats):
        if not _mouse_event(down):
            return False
        if not _mouse_event(up):
            return False
        if index + 1 < repeats:
            time.sleep(0.08)
    return True


def mouse_drag(x1, y1, x2, y2, duration=0.5):
    """Press at the first point and release at the second, across monitors."""
    if not available():
        return False
    if not mouse_move_to(x1, y1, duration=0.15):
        return False
    if not _mouse_event(MOUSEEVENTF_LEFTDOWN):
        return False
    try:
        start = (int(x1), int(y1))
        target = (int(x2), int(y2))
        steps = max(2, min(80, int(float(duration) / 0.015)))
        for step in range(1, steps + 1):
            fraction = step / steps
            px = round(start[0] + (target[0] - start[0]) * fraction)
            py = round(start[1] + (target[1] - start[1]) * fraction)
            set_cursor_pos(px, py)
            time.sleep(0.01)
        set_cursor_pos(*target)
    finally:
        _mouse_event(MOUSEEVENTF_LEFTUP)
    return True


def get_work_area():
    """(left, top, right, bottom) of the work area, excluding the taskbar."""
    rect = wintypes.RECT()
    try:
        if user32.SystemParametersInfoW(SPI_GETWORKAREA, 0,
                                       ctypes.byref(rect), 0):
            return (rect.left, rect.top, rect.right, rect.bottom)
    except Exception:
        pass
    width, height = get_screen_size()
    return (0, 0, width, height)


# ============================================================
# WINDOW ENUMERATION
# ============================================================

def _window_text(hwnd):
    """
    Read a window title WITHOUT sending it a message.

    GetWindowTextW is used on purpose. SendMessageW(WM_GETTEXT) looks like the
    obvious choice but it blocks until the other process handles the message,
    so a single busy or hung application would freeze the whole agent while it
    enumerated windows. GetWindowTextW reads the caption the system already
    cached and always returns promptly.
    """
    try:
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buffer = ctypes.create_unicode_buffer(length + 1)
        copied = user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value or "" if copied else ""
    except Exception:
        return ""


def _window_class(hwnd):
    """The Win32 class name of a window, without sending it a message."""
    try:
        buffer = ctypes.create_unicode_buffer(256)
        copied = user32.GetClassNameW(hwnd, buffer, len(buffer))
        return buffer.value or "" if copied else ""
    except Exception:
        return ""


def _process_id(hwnd):
    try:
        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        return int(process_id.value)
    except Exception:
        return 0


def _process_name(process_id):
    if not process_id or kernel32 is None:
        return ""
    try:
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False,
                                      process_id)
        if not handle:
            return ""
        try:
            size = wintypes.DWORD(1024)
            buffer = ctypes.create_unicode_buffer(size.value)
            if kernel32.QueryFullProcessImageNameW(handle, 0, buffer,
                                                   ctypes.byref(size)):
                return buffer.value.rsplit("\\", 1)[-1]
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return ""


def list_windows(visible_only=True, include_titles=True):
    """Every top level window as a list of dicts, newest focus last."""
    results = []

    if not available():
        return results

    def callback(hwnd, _lparam):
        try:
            if visible_only and not user32.IsWindowVisible(hwnd):
                return True
            title = _window_text(hwnd) if include_titles else ""
            if visible_only and not title.strip():
                return True
            process_id = _process_id(hwnd)
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            results.append({
                "hwnd": int(hwnd),
                "title": title,
                "pid": process_id,
                "process": _process_name(process_id),
                "class_name": _window_class(hwnd),
                "rect": (rect.left, rect.top, rect.right, rect.bottom),
                "width": rect.right - rect.left,
                "height": rect.bottom - rect.top,
            })
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(WINDOWENUMPROC(callback), 0)
    except Exception:
        pass

    return results


def get_foreground_window():
    """{'hwnd': int, 'title': str, 'process': str} for the focused window."""
    if not available():
        return {"hwnd": 0, "title": "", "process": ""}

    hwnd = user32.GetForegroundWindow()
    process_id = _process_id(hwnd) if hwnd else 0
    return {
        "hwnd": int(hwnd or 0),
        "title": _window_text(hwnd) if hwnd else "",
        "process": _process_name(process_id),
        "class_name": _window_class(hwnd) if hwnd else "",
    }


def classify_window_risk(title, process, class_name="") -> dict:
    """
    Decide whether typing into this window is safe without asking first.

    A terminal or the Run dialog turns text into a command, so it always needs
    confirmation. So does a window the agent cannot identify: if the foreground
    application is unknown, assuming the input is harmless is the wrong way to
    fail.
    """
    title_text = str(title or "").strip()
    process_text = str(process or "").strip().lower()
    class_text = str(class_name or "").strip().lower()

    terminal = (
        process_text in TERMINAL_PROCESSES
        or class_text in TERMINAL_CLASSES
    )
    run_dialog = (
        class_text == RUN_DIALOG_CLASS.lower()
        and title_text.lower() in ("run", "run...")
    )
    identified = bool(title_text or process_text or class_text)

    reasons = []
    if terminal:
        reasons.append("terminal window")
    if run_dialog:
        reasons.append("Run dialog")
    if not identified:
        reasons.append("foreground window could not be identified")

    return {
        "title": title_text,
        "process": process_text,
        "class_name": class_text,
        "identified": identified,
        "terminal": terminal,
        "run_dialog": run_dialog,
        "requires_confirmation": bool(reasons),
        "reason": "; ".join(reasons),
    }


def input_target_risk() -> dict:
    """classify_window_risk() for whatever is in the foreground right now."""
    foreground = get_foreground_window()
    risk = classify_window_risk(
        foreground.get("title"), foreground.get("process"),
        foreground.get("class_name"))
    risk.update(foreground)
    return risk


# Browser window titles are the source of the worst false positive here: a
# tab called "Notepad tricks - Google Chrome" is a browser, not Notepad. The
# matcher below refuses to let a non-browser name match a browser window.
BROWSER_TITLE_HINTS = (
    "google chrome", "microsoft edge", "mozilla firefox", "firefox",
    "brave", "opera", "vivaldi", "chromium", "safari",
)

TITLE_SEPARATORS = re.compile(r"\s+[-–—|]\s+|:\s+")


def _title_segments(title):
    """The parts of a window title split on the usual ' - ' / ': ' separators."""
    parts = TITLE_SEPARATORS.split(str(title or "").strip())
    return [part.strip().lower() for part in parts if part.strip()]


def _looks_like_browser(title) -> bool:
    lowered = str(title or "").lower()
    return any(hint in lowered for hint in BROWSER_TITLE_HINTS)


def _name_is_browser(needle) -> bool:
    lowered = str(needle or "").lower()
    return any(hint in lowered for hint in BROWSER_TITLE_HINTS)


def title_matches(title, needle) -> bool:
    """
    True when a window title names the requested window, not merely contains it.

    Exact titles always match, because the direct path passes a title it just
    read from Windows. Otherwise the needle must be a whole title segment or a
    whole word inside one. A browser tab is excluded for every non-browser
    needle: "Notepad" must not resolve to "Notepad tricks - Google Chrome".
    """
    title_text = str(title or "").strip().lower()
    needle_text = str(needle or "").strip().lower()
    if not title_text or not needle_text:
        return False
    if title_text == needle_text:
        return True

    browser_title = _looks_like_browser(title_text)
    needle_is_browser = _name_is_browser(needle_text)
    if browser_title and not needle_is_browser:
        return False
    if needle_is_browser and not browser_title:
        return False

    if needle_text in _title_segments(title_text):
        return True

    return bool(re.search(rf"(?<!\w){re.escape(needle_text)}(?!\w)", title_text))


def find_window(title_fragment, visible_only=True, process=None):
    """
    The first window that names title_fragment (case insensitive).

    'process' restricts the search to one image name, which is how the app
    registry confirms a launch when the window title is not predictable. An
    empty title with a process is valid: it means "any window of this app".
    """
    needle = str(title_fragment or "").strip().lower()
    wanted_process = str(process or "").strip().lower()
    if not needle and not wanted_process:
        return None

    for window in list_windows(visible_only=visible_only):
        actual_process = str(window.get("process") or "").strip().lower()
        if wanted_process and actual_process != wanted_process:
            continue
        if not needle:
            return window
        if title_matches(window["title"], needle):
            return window
    return None


def activate_window(handle_or_title):
    """Bring a window to the foreground, by handle or by title fragment."""
    window = _resolve_window(handle_or_title)
    if window is None:
        return False

    hwnd = window["hwnd"]
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        # Windows only lets the foreground process change the foreground
        # window. Attaching to both the current foreground thread and the
        # target thread is what makes SetForegroundWindow reliable from a
        # background agent. Attaching only to the target is not enough when
        # another application owns the foreground lock.
        current = kernel32.GetCurrentThreadId() if kernel32 else 0
        foreground = user32.GetForegroundWindow()
        target = user32.GetWindowThreadProcessId(hwnd, None)
        foreground_thread = (user32.GetWindowThreadProcessId(foreground, None)
                             if foreground else 0)
        attached = []
        for thread in (target, foreground_thread):
            if (current and thread and current != thread
                    and thread not in attached
                    and user32.AttachThreadInput(current, thread, True)):
                attached.append(thread)
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            for thread in attached:
                user32.AttachThreadInput(current, thread, False)
        return True
    except Exception:
        return False


def _resolve_window(handle_or_title):
    if handle_or_title is None:
        return None
    if isinstance(handle_or_title, dict):
        return handle_or_title
    if isinstance(handle_or_title, int):
        for window in list_windows(visible_only=False):
            if window["hwnd"] == handle_or_title:
                return window
        return None
    return find_window(handle_or_title)


def set_window_state(handle_or_title, state):
    """state: 'minimized' | 'maximized' | 'restored' | 'hidden' | 'shown'."""
    window = _resolve_window(handle_or_title)
    if window is None:
        return False

    commands = {
        "minimized": SW_MINIMIZE,
        "maximized": SW_MAXIMIZE,
        "restored": SW_RESTORE,
        "hidden": SW_HIDE,
        "shown": SW_SHOW,
    }
    code = commands.get(str(state).lower())
    if code is None:
        return False

    try:
        user32.ShowWindow(window["hwnd"], code)
        return True
    except Exception:
        return False


def close_window_by_title(title_fragment):
    """Post WM_CLOSE to a window found by title."""
    window = find_window(title_fragment)
    if window is None:
        return False
    try:
        user32.PostMessageW(window["hwnd"], WM_CLOSE, 0, 0)
        return True
    except Exception:
        return False


def move_resize_window(handle_or_title, x=None, y=None, width=None, height=None):
    """Move and/or resize a window. Coordinates are absolute screen pixels."""
    window = _resolve_window(handle_or_title)
    if window is None:
        return False

    left, top, right, bottom = window["rect"]
    if x is not None:
        left = int(x)
    if y is not None:
        top = int(y)
    if width is not None:
        right = left + int(width)
    if height is not None:
        bottom = top + int(height)

    try:
        return bool(user32.SetWindowPos(
            window["hwnd"], 0, left, top, right - left, bottom - top, 0x0040
        ))
    except Exception:
        return False


def snap_window(handle_or_title, position):
    """
    Snap a window into a screen half or quarter.

    position: left | right | top | bottom | topleft | topright |
              bottomleft | bottomright | maximize | center
    """
    window = _resolve_window(handle_or_title)
    if window is None:
        return False

    left, top, right, bottom = get_work_area()
    width = right - left
    height = bottom - top
    half_w = width // 2
    half_h = height // 2

    layout = {
        "left": (left, top, half_w, height),
        "right": (left + half_w, top, half_w, height),
        "top": (left, top, width, half_h),
        "bottom": (left, top + half_h, width, half_h),
        "topleft": (left, top, half_w, half_h),
        "topright": (left + half_w, top, half_w, half_h),
        "bottomleft": (left, top + half_h, half_w, half_h),
        "bottomright": (left + half_w, top + half_h, half_w, half_h),
        "center": (left + width // 4, top + height // 4, half_w, half_h),
    }

    key = str(position).strip().lower().replace("_", "").replace("-", "")

    if key == "maximize":
        return set_window_state(window, "maximized")

    if key not in layout:
        return False

    return move_resize_window(window, *layout[key])


# ============================================================
# CLIPBOARD
# ============================================================

def _open_clipboard(retries=6):
    for _ in range(retries):
        try:
            if user32.OpenClipboard(None):
                return True
        except Exception:
            pass
        time.sleep(0.02)
    return False


def get_clipboard_text():
    """Clipboard text, or '' when the clipboard holds no text."""
    if not available() or not _open_clipboard():
        return ""
    try:
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return ""
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            return ""
        try:
            return ctypes.wstring_at(pointer) or ""
        finally:
            kernel32.GlobalUnlock(handle)
    except Exception:
        return ""
    finally:
        try:
            user32.CloseClipboard()
        except Exception:
            pass


def set_clipboard_text(text):
    """Put text on the clipboard."""
    if not available():
        return False

    text = str(text)
    if not _open_clipboard(retries=10):
        return False

    try:
        user32.EmptyClipboard()
        size = (len(text) + 1) * ctypes.sizeof(ctypes.c_wchar)
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, size)
        if not handle:
            return False
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            return False
        try:
            ctypes.memmove(pointer, ctypes.create_unicode_buffer(text), size)
        finally:
            kernel32.GlobalUnlock(handle)
        user32.SetClipboardData(CF_UNICODETEXT, handle)
        return True
    except Exception:
        return False
    finally:
        try:
            user32.CloseClipboard()
        except Exception:
            pass


# ============================================================
# POWER AND SESSION
# ============================================================

def lock_workstation():
    if not available():
        return False
    try:
        return bool(user32.LockWorkStation())
    except Exception:
        return False


def exit_windows(action, force=False):
    """action: 'shutdown' | 'restart' | 'signout'."""
    if not available():
        return False
    codes = {"shutdown": EWX_SHUTDOWN, "restart": EWX_REBOOT, "signout": EWX_LOGOFF}
    code = codes.get(str(action).lower())
    if code is None:
        return False
    if force:
        code |= EWX_FORCE
    try:
        return bool(user32.ExitWindowsEx(code, 0x00000000))
    except Exception:
        return False


def empty_recycle_bin():
    """Empty the Recycle Bin through the shell API."""
    if shell32 is None:
        return False
    try:
        return shell32.SHEmptyRecycleBin(None, None, 0) == SHR_NOERROR
    except Exception:
        return False


# ============================================================
# VOLUME
# ============================================================

def step_volume(direction, steps=1):
    """Press the volume up/down key 'steps' times. direction: 'up' | 'down'."""
    import pyautogui

    key = "volumeup" if str(direction).lower().startswith("up") else "volumedown"
    try:
        for _ in range(max(1, min(int(steps), 50))):
            pyautogui.press(key)
        return True
    except Exception:
        return False


# ============================================================
# AGENT ACTION HANDLERS
# ============================================================
# Every handler is defensive: it returns True/False for "did it work", or a
# string when the action only reports information for the model to read.

def _target(title, fallback_to_foreground=True):
    """
    Resolve the window an action should work on.

    If a title was given, only that title may match. Falling back to the
    focused window in that case would let a wrong or mistyped title silently
    operate on whatever happens to be in front, so a title that matches nothing
    returns None and the action reports failure instead.
    """
    if title:
        return find_window(title)

    if fallback_to_foreground:
        current = get_foreground_window()
        if current["hwnd"]:
            return current
    return None


def handle_list_windows(**_):
    windows = list_windows()
    if not windows:
        return "no visible windows were found"
    lines = [f"{index}. {item['title']} [{item['process']}]"
             for index, item in enumerate(windows[:25], start=1)]
    return f"{len(windows)} open window(s):\n" + "\n".join(lines)


def handle_get_active_window(**_):
    current = get_foreground_window()
    if not current["hwnd"]:
        return "no foreground window could be read"
    return (f"foreground window: '{current['title']}' "
            f"(process {current['process'] or 'unknown'})")


def handle_get_screen_size(**_):
    width, height = get_screen_size()
    left, top, right, bottom = get_work_area()
    return (f"screen {width}x{height}, work area "
            f"({left},{top})-({right},{bottom})")


def handle_activate_window(title=None, **_):
    return activate_window(_target(title))


def handle_close_window_by_title(title=None, **_):
    return close_window_by_title(title) if title else False


def handle_set_window_state(title=None, state=None, **_):
    return set_window_state(_target(title), state)


def handle_move_window(title=None, x=None, y=None, width=None, height=None, **_):
    return move_resize_window(_target(title), x, y, width, height)


def handle_snap_window(title=None, position=None, **_):
    return snap_window(_target(title), position)


def handle_get_clipboard(**_):
    text = get_clipboard_text()
    if not text:
        return "the clipboard holds no text"
    preview = text if len(text) <= 600 else text[:600] + " [...]"
    return f"clipboard text ({len(text)} characters):\n{preview}"


def handle_set_clipboard(text=None, **_):
    return set_clipboard_text(text or "")


def handle_step_volume(direction=None, steps=None, **_):
    return step_volume(direction, int(steps or 1))


def handle_sign_out_pc(**_):
    return exit_windows("signout")


def handle_sleep_pc(**_):
    """Suspend the machine. Uses the shell because ExitWindowsEx cannot do it."""
    import subprocess
    try:
        subprocess.Popen(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def handle_empty_recycle_bin(**_):
    return empty_recycle_bin()


def register(register_spec, register_handler):
    """Publish this module's actions to the agent's action registry."""
    register_spec({
        "name": "LIST_WINDOWS", "example": "", "verify": False,
        "expects_change": False,
        "expect": "The open window list is reported back to the agent.",
    })
    register_handler("LIST_WINDOWS", handle_list_windows, info=True)

    register_spec({
        "name": "GET_ACTIVE_WINDOW", "example": "", "verify": False,
        "expects_change": False,
        "expect": "The focused window is reported back to the agent.",
    })
    register_handler("GET_ACTIVE_WINDOW", handle_get_active_window, info=True)

    register_spec({
        "name": "GET_SCREEN_SIZE", "example": "", "verify": False,
        "expects_change": False,
        "expect": "The screen and work area size is reported back to the agent.",
    })
    register_handler("GET_SCREEN_SIZE", handle_get_screen_size, info=True)

    register_spec({
        "name": "ACTIVATE_WINDOW",
        "params": (("TITLE", "str"),), "optional": ("TITLE",), "example": "TITLE: Chrome",
        "expect": "The window titled '{TITLE}' should be in the foreground.",
    })
    register_handler("ACTIVATE_WINDOW", handle_activate_window)

    register_spec({
        "name": "CLOSE_WINDOW_BY_TITLE",
        "params": (("TITLE", "str"),), "optional": ("TITLE",), "example": "TITLE: Notepad",
        "expect": "The window titled '{TITLE}' should be closed.",
    })
    register_handler("CLOSE_WINDOW_BY_TITLE", handle_close_window_by_title)

    register_spec({
        "name": "SET_WINDOW_STATE",
        "params": (("TITLE", "str"), ("STATE", "str")), "optional": ("TITLE",),
        "example": "TITLE: Notepad STATE: minimized",
        "expect": "The window '{TITLE}' should now be {STATE}.",
    })
    register_handler("SET_WINDOW_STATE", handle_set_window_state)

    register_spec({
        "name": "MOVE_WINDOW",
        "params": (("TITLE", "str"), ("X", "int"), ("Y", "int"),
                   ("WIDTH", "int"), ("HEIGHT", "int")), "optional": ("TITLE",),
        "example": "TITLE: Notepad X: 100 Y: 100 WIDTH: 800 HEIGHT: 600",
        "expect": "The window '{TITLE}' should sit at {X},{Y} sized "
                  "{WIDTH}x{HEIGHT}.",
    })
    register_handler("MOVE_WINDOW", handle_move_window)

    register_spec({
        "name": "SNAP_WINDOW",
        "params": (("TITLE", "str"), ("POSITION", "str")), "optional": ("TITLE",),
        "example": "TITLE: Chrome POSITION: left",
        "expect": "The window '{TITLE}' should be snapped to the {POSITION} "
                  "of the screen.",
    })
    register_handler("SNAP_WINDOW", handle_snap_window)

    register_spec({
        "name": "GET_CLIPBOARD", "example": "", "verify": False,
        "expects_change": False,
        "expect": "The clipboard text is reported back to the agent.",
    })
    register_handler("GET_CLIPBOARD", handle_get_clipboard, info=True)

    register_spec({
        "name": "SET_CLIPBOARD",
        "params": (("TEXT", "text"),), "example": "TEXT: hello",
        "expect": "The clipboard should now contain the given text.",
        "verify": False, "expects_change": False,
    })
    register_handler("SET_CLIPBOARD", handle_set_clipboard)

    register_spec({
        "name": "STEP_VOLUME",
        "params": (("DIRECTION", "str"), ("STEPS", "int")), "optional": ("STEPS",),
        "example": "DIRECTION: up STEPS: 3",
        "expect": "The system volume should have moved in the requested direction.",
        "verify": False, "expects_change": False,
    })
    register_handler("STEP_VOLUME", handle_step_volume)

    register_spec({
        "name": "SIGN_OUT_PC", "example": "", "sensitive": True,
        "expect": "Windows should be signing the user out.",
    })
    register_handler("SIGN_OUT_PC", handle_sign_out_pc)

    register_spec({
        "name": "SLEEP_PC", "example": "", "sensitive": True,
        "expect": "Windows should be going to sleep.",
    })
    register_handler("SLEEP_PC", handle_sleep_pc)

    register_spec({
        "name": "EMPTY_RECYCLE_BIN", "example": "", "sensitive": True,
        "expect": "The Recycle Bin should now be empty.",
    })
    register_handler("EMPTY_RECYCLE_BIN", handle_empty_recycle_bin)
