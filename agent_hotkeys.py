"""
agent_hotkeys.py - real global hotkeys for the Qwen computer agent.

Uses the Windows RegisterHotKey API through ctypes, so there is NO pip package
to install and NO administrator rights required. The hotkeys work while Chrome,
Spotify, File Explorer or any other window is focused, because they are
registered system wide with the calling thread's message queue.

Bindings registered by default:
    F7        mute or unmute the microphone
    F8        stop the running task and put the agent to sleep
    F9        wake the agent up
    Ctrl+F8   terminate the agent completely

F7 exists because this agent's microphone is always open, so that a new
command can interrupt a running task. Always open is a convenience and a
privacy cost at the same time, and a hotkey is the only way to be certain of
silence without closing the program.

Usage:
    from agent_hotkeys import GlobalHotkeys

    listener = GlobalHotkeys([
        ("stop",   0,        0x77, on_stop),
        ("wake",   0,        0x78, on_wake),
        ("exit",   MOD_CONTROL, 0x77, on_exit),
    ])
    listener.start()
    ...
    listener.stop()
"""

import ctypes
import threading
from ctypes import wintypes

# --- Windows constants ------------------------------------------------------
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78

ERROR_HOTKEY_ALREADY_REGISTERED = 1409

_MODIFIER_NAMES = {
    MOD_ALT: "Alt",
    MOD_CONTROL: "Ctrl",
    MOD_SHIFT: "Shift",
    MOD_WIN: "Win",
}


def hotkey_label(name, modifiers, virtual_key):
    """Human readable label such as 'Ctrl+F8'."""
    parts = [_MODIFIER_NAMES[modifier] for modifier in sorted(_MODIFIER_NAMES)
             if modifiers & modifier]
    parts.append(name if isinstance(name, str) and not name.startswith("VK_")
                 else _key_name(virtual_key))
    return "+".join(parts)


def _key_name(virtual_key):
    return {VK_F7: "F7", VK_F8: "F8", VK_F9: "F9"}.get(
        virtual_key, f"key 0x{virtual_key:02X}")


class MSG(ctypes.Structure):
    """The Win32 MSG structure, needed to read the thread message queue."""

    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


def available():
    """True when this module can register hotkeys on this machine."""
    return hasattr(ctypes, "windll") and hasattr(ctypes, "WinDLL")


class GlobalHotkeys:
    """
    Register system-wide hotkeys and dispatch them to callbacks.

    Callbacks run on a dedicated daemon thread. A failing or slow callback
    cannot block the message pump, because each callback is wrapped and any
    exception is reported instead of killing the listener.
    """

    def __init__(self, bindings, on_error=None):
        # bindings: iterable of (name, modifiers, virtual_key, callback)
        self.bindings = list(bindings)
        self.on_error = on_error
        self.thread = None
        self.stop_event = threading.Event()
        self.registered = []          # labels that were registered successfully
        self.failed = []              # (label, windows_error_code)
        self._ready = threading.Event()
        self._user32 = None

    # ---------- public ----------

    def start(self, timeout=3.0):
        """Start the listener thread. Returns the list of active hotkey labels."""
        if not available():
            self._report("RegisterHotKey is not available on this system.")
            return []

        if self.thread is not None:
            return self.registered

        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="global-hotkeys",
                                       daemon=True)
        self.thread.start()
        self._ready.wait(timeout)
        return self.registered

    def stop(self):
        """Unregister everything and end the listener thread."""
        self.stop_event.set()
        thread = self.thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self.thread = None
        self.registered = []
        self._ready.clear()

    def is_running(self):
        return self.thread is not None and self.thread.is_alive()

    # ---------- internals ----------

    def _report(self, message):
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:
                pass

    def _run(self):
        try:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        except Exception as error:                       # pragma: no cover
            self._report(f"Could not load user32.dll: {error}")
            self._ready.set()
            return

        self._user32.RegisterHotKey.argtypes = [
            wintypes.HWND, ctypes.c_int, ctypes.c_uint, ctypes.c_uint
        ]
        self._user32.RegisterHotKey.restype = wintypes.BOOL
        self._user32.PeekMessageW.argtypes = [
            ctypes.POINTER(MSG), wintypes.HWND, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint
        ]
        self._user32.PeekMessageW.restype = wintypes.BOOL
        self._user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        self._user32.UnregisterHotKey.restype = wintypes.BOOL

        identifiers = {}
        for hotkey_id, (name, modifiers, virtual_key, _callback) in enumerate(
                self.bindings, start=1):
            label = hotkey_label(name, modifiers, virtual_key)
            if self._register(hotkey_id, modifiers | MOD_NOREPEAT, virtual_key):
                identifiers[hotkey_id] = (label, self.bindings[hotkey_id - 1][3])
                self.registered.append(label)
            else:
                code = ctypes.get_last_error()
                self.failed.append((label, code))
                if code == ERROR_HOTKEY_ALREADY_REGISTERED:
                    self._report(f"{label} is already taken by another program.")
                else:
                    self._report(f"{label} could not be registered "
                                 f"(Windows error {code}).")

        self._ready.set()
        message = MSG()

        try:
            while not self.stop_event.is_set():
                found = self._user32.PeekMessageW(
                    ctypes.byref(message), None, 0, 0, PM_REMOVE
                )
                if found and message.message == WM_HOTKEY:
                    entry = identifiers.get(int(message.wParam))
                    if entry is not None:
                        self._dispatch(entry[0], entry[1])
                else:
                    # Nothing queued: sleep on the event so stop() is instant.
                    self.stop_event.wait(0.05)
        except Exception as error:                       # pragma: no cover
            self._report(f"Hotkey listener stopped unexpectedly: {error}")
        finally:
            for hotkey_id in identifiers:
                try:
                    self._user32.UnregisterHotKey(None, hotkey_id)
                except Exception:
                    pass
            self.registered = []

    def _register(self, hotkey_id, modifiers, virtual_key):
        try:
            return bool(self._user32.RegisterHotKey(
                None, hotkey_id, modifiers, virtual_key
            ))
        except Exception as error:                       # pragma: no cover
            self._report(f"RegisterHotKey failed: {error}")
            return False

    def _dispatch(self, label, callback):
        try:
            callback(label)
        except Exception as error:
            self._report(f"Hotkey {label} handler failed: {error}")
