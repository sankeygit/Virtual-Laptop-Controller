"""
Qwen Computer Agent - tray icon
===============================

Optional always-on control surface. When the agent runs hidden (pythonw),
the tray icon is how it is muted, stopped or quit without a keyboard.

pystray is optional: without it ``start()`` returns None and every other
control path (hotkeys, typed input, voice) still works.
"""

import os
import subprocess

_icon = None


def available() -> bool:
    """True when the tray dependency can actually be imported."""
    try:
        import pystray  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        return False


def startup_shortcut_path() -> str:
    """Where the opt-in login shortcut lives."""
    appdata = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(appdata, "Microsoft", "Windows", "Start Menu",
                        "Programs", "Startup", "Qwen Computer Agent.lnk")


def start_at_login_enabled() -> bool:
    """The shortcut itself is the state, so it is read back from disk."""
    return os.path.isfile(startup_shortcut_path())


def set_start_at_login(enabled, project_dir) -> bool:
    """Create or remove the login shortcut by running the shipped script."""
    script = os.path.join(project_dir, "start-at-login.ps1")
    if not os.path.isfile(script):
        return False
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
               "-File", script]
    if not enabled:
        command.append("-Remove")
    try:
        completed = subprocess.run(command, capture_output=True, timeout=60)
        return completed.returncode == 0
    except Exception:
        return False


def _icon_image():
    """A small drawn icon, so no image asset has to be shipped."""
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((2, 2, 62, 62), fill=(30, 90, 200, 255))
    draw.ellipse((20, 20, 44, 44), outline=(255, 255, 255, 255), width=4)
    draw.line((44, 44, 54, 54), fill=(255, 255, 255, 255), width=4)
    return image


def start(callbacks=None):
    """
    Start the tray icon. Returns the icon, or None when pystray is missing.

    ``callbacks`` keys: ``mute``, ``stop``, ``quit`` and
    ``start_at_login(enabled) -> bool``.
    """
    global _icon
    if _icon is not None:
        return _icon
    try:
        import pystray
    except Exception:
        return None

    callbacks = dict(callbacks or {})

    def _call(name):
        function = callbacks.get(name)
        if function is None:
            return
        try:
            function()
        except Exception:
            pass

    def _toggle_login(icon, item):
        toggle = callbacks.get("start_at_login")
        if toggle is None:
            return
        try:
            toggle(not start_at_login_enabled())
        except Exception:
            pass

    menu = pystray.Menu(
        pystray.MenuItem("Mute microphone (F7)",
                         lambda icon, item: _call("mute")),
        pystray.MenuItem("Stop task (F8)",
                         lambda icon, item: _call("stop")),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Start at login", _toggle_login,
                         checked=lambda item: start_at_login_enabled()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit (Ctrl+F8)",
                         lambda icon, item: _call("quit")),
    )

    try:
        _icon = pystray.Icon("qwen-agent", _icon_image(),
                             "Qwen Computer Agent", menu)
        _icon.run_detached()
    except Exception:
        _icon = None
    return _icon


def stop() -> None:
    global _icon
    if _icon is not None:
        try:
            _icon.stop()
        except Exception:
            pass
        _icon = None
