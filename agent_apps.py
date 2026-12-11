"""
Qwen Computer Agent - direct application fast path
==================================================

The agent can already launch an application directly: open_app() in
agent_step28.py shells out to 'cmd /c start', which returns in milliseconds.
The cost was never the launch. It was everything around it.

Asking for "open calculator" used to cost a full agent cycle:

    screenshot -> planner -> vision model decides OPEN_APP -> execute (50 ms)
      -> sleep 1.4 s -> screenshot -> vision model checks a Calculator icon

That is roughly 7-12 seconds of model calls and fixed waiting wrapped around
an operation that finishes in under a second. Worse, asking a vision model to
confirm "a calculator appeared" is both slow and less reliable than asking
Windows whether a window titled Calculator exists, which takes a few
milliseconds and cannot be fooled by a similar-looking icon.

This module supplies the middle part: a registry of applications that can be
opened directly, together with a cheap and honest way to confirm the launch.

    from agent_apps import lookup_app, confirm_app_running
    entry = lookup_app("calculator")
    if entry: launch_and_confirm(entry)

Adding an application is one dict entry. Nothing in the agent's decision loop
knows or cares which applications are in here, so this list can stay small,
curated and obviously correct rather than large and speculative.
"""

import os
import subprocess
import time
from typing import Any, Dict, List, Optional


# How long to wait for a window or process to appear before giving up.
#
# Generous, because the cost of waiting is small and the cost of a false
# negative is a user who says "that didn't work" about something that did.
LAUNCH_CONFIRM_TIMEOUT = 6.0
LAUNCH_POLL_INTERVAL = 0.12

# How often the expensive process check runs while polling. The window check is
# free and runs every pass; this governs only the tasklist spawn, which costs
# roughly 200 ms each time.
DEEP_POLL_EVERY = 5


class AppEntry:
    """
    One launchable application.

    target  what to hand to 'cmd /c start': an executable or a URI.
    window  a fragment of the expected window title, used to confirm the
            launch. This is the primary check because it is fast, and because
            a window is what the user actually cares about.
    process the expected process image name, used when there is no usable
            window title, or as a second opinion.
    """

    __slots__ = ("key", "display", "target", "window", "process")

    def __init__(self, key: str, display: str, target: str,
                 window: str = "", process: str = ""):
        self.key = key
        self.display = display
        self.target = target
        self.window = window
        self.process = process

    def __repr__(self) -> str:
        return f"AppEntry({self.key!r} -> {self.target!r})"


# The registry. Curated, not exhaustive: these are the applications people ask
# for constantly, and every one of them has a stable launch target on Windows 11.
#
# 'window' is preferred over 'process' for confirmation. Calculator is the case
# that proves why: on Windows 11 it is a packaged app running as
# CalculatorApp.exe, so a process-name check alone would be wrong, and an icon
# hunt would be slower still.
APPS: Dict[str, AppEntry] = {}


def register_app(key: str, display: str, target: str,
                 window: str = "", process: str = "") -> AppEntry:
    """Add one application to the fast path."""
    entry = AppEntry(key, display, target, window, process)
    APPS[key] = entry
    return entry


register_app("calculator", "Calculator", "calc.exe",
             window="Calculator", process="CalculatorApp.exe")
register_app("calc", "Calculator", "calc.exe",
             window="Calculator", process="CalculatorApp.exe")
register_app("notepad", "Notepad", "notepad.exe", window="Notepad")
register_app("wordpad", "WordPad", "write.exe", window="WordPad")
register_app("paint", "Paint", "mspaint.exe", window="Paint")
register_app("explorer", "File Explorer", "explorer.exe", window="File Explorer")
register_app("file explorer", "File Explorer", "explorer.exe", window="File Explorer")
register_app("files", "File Explorer", "explorer.exe", window="File Explorer")
register_app("task manager", "Task Manager", "taskmgr.exe", window="Task Manager")
register_app("cmd", "Command Prompt", "cmd.exe", window="Command Prompt")
register_app("command prompt", "Command Prompt", "cmd.exe", window="Command Prompt")
register_app("powershell", "PowerShell", "powershell.exe", window="PowerShell")
register_app("terminal", "Terminal", "wt.exe", window="Terminal")
register_app("control panel", "Control Panel", "control.exe", window="Control Panel")
register_app("registry editor", "Registry Editor", "regedit.exe", window="Registry Editor")
register_app("snipping tool", "Snipping Tool", "snippingtool.exe", window="Snipping Tool")
register_app("character map", "Character Map", "charmap.exe", window="Character Map")
register_app("disk cleanup", "Disk Cleanup", "cleanmgr.exe", process="cleanmgr.exe")
register_app("system information", "System Information", "msinfo32.exe",
             window="System Information")
register_app("device manager", "Device Manager", "devmgmt.msc",
             window="Device Manager")
register_app("services", "Services", "services.msc", window="Services")
register_app("event viewer", "Event Viewer", "eventvwr.msc", window="Event Viewer")
register_app("task scheduler", "Task Scheduler", "taskschd.msc", window="Task Scheduler")
register_app("computer management", "Computer Management", "compmgmt.msc",
             window="Computer Management")
register_app("control", "Control Panel", "control.exe", window="Control Panel")
register_app("settings", "Settings", "ms-settings:", process="SystemSettings.exe")
register_app("store", "Microsoft Store", "ms-windows-store:", process="WinStore.App.exe")
register_app("clock", "Clock", "ms-clock:", process="ClockApp.exe")
register_app("calculator app", "Calculator", "calc.exe", window="Calculator")
register_app("photos", "Photos", "ms-photos:", process="Microsoft.Windows.Photos_8wekyb3d8bbwe!App")
register_app("camera", "Camera", "microsoft.windows.camera:", process="WindowsCamera.exe")
register_app("mail", "Mail", "mailto:", process="olk.exe")
register_app("voice recorder", "Sound Recorder", "ms-audio:", process="SoundRecorder.exe")

# The applications people ask for by name every day. Every target here is
# either a Windows App Paths executable or a registered URI scheme, so it
# resolves without hard-coding a per-machine install directory.
register_app("spotify", "Spotify", "spotify:", window="Spotify",
             process="Spotify.exe")
register_app("chrome", "Google Chrome", "chrome.exe",
             window="Google Chrome", process="chrome.exe")
register_app("google chrome", "Google Chrome", "chrome.exe",
             window="Google Chrome", process="chrome.exe")
register_app("edge", "Microsoft Edge", "msedge.exe",
             window="Microsoft Edge", process="msedge.exe")
register_app("microsoft edge", "Microsoft Edge", "msedge.exe",
             window="Microsoft Edge", process="msedge.exe")
register_app("firefox", "Firefox", "firefox.exe",
             window="Mozilla Firefox", process="firefox.exe")
register_app("brave", "Brave", "brave.exe",
             window="Brave", process="brave.exe")
register_app("opera", "Opera", "opera.exe",
             window="Opera", process="opera.exe")
register_app("vivaldi", "Vivaldi", "vivaldi.exe",
             window="Vivaldi", process="vivaldi.exe")
register_app("word", "Microsoft Word", "winword.exe",
             window="Word", process="WINWORD.EXE")
register_app("microsoft word", "Microsoft Word", "winword.exe",
             window="Word", process="WINWORD.EXE")
register_app("excel", "Microsoft Excel", "excel.exe",
             window="Excel", process="EXCEL.EXE")
register_app("microsoft excel", "Microsoft Excel", "excel.exe",
             window="Excel", process="EXCEL.EXE")
register_app("powerpoint", "Microsoft PowerPoint", "powerpnt.exe",
             window="PowerPoint", process="POWERPNT.EXE")
register_app("microsoft powerpoint", "Microsoft PowerPoint", "powerpnt.exe",
             window="PowerPoint", process="POWERPNT.EXE")
register_app("teams", "Microsoft Teams", "ms-teams:",
             window="Microsoft Teams", process="ms-teams.exe")
register_app("microsoft teams", "Microsoft Teams", "ms-teams:",
             window="Microsoft Teams", process="ms-teams.exe")
register_app("vscode", "Visual Studio Code", "code.exe",
             window="Visual Studio Code", process="Code.exe")
register_app("vs code", "Visual Studio Code", "code.exe",
             window="Visual Studio Code", process="Code.exe")
register_app("visual studio code", "Visual Studio Code", "code.exe",
             window="Visual Studio Code", process="Code.exe")
register_app("outlook", "Outlook", "outlook.exe",
             window="Outlook", process="OUTLOOK.EXE")
register_app("onenote", "OneNote", "onenote.exe",
             window="OneNote", process="ONENOTE.EXE")
register_app("discord", "Discord", "discord:", window="Discord",
             process="Discord.exe")
register_app("slack", "Slack", "slack:", window="Slack",
             process="slack.exe")
register_app("zoom", "Zoom", "zoommtg:", window="Zoom",
             process="Zoom.exe")
register_app("telegram", "Telegram", "tg:", window="Telegram",
             process="Telegram.exe")
register_app("whatsapp", "WhatsApp", "whatsapp:", window="WhatsApp",
             process="WhatsApp.exe")
register_app("steam", "Steam", "steam:", window="Steam",
             process="steam.exe")
register_app("vlc", "VLC media player", "vlc.exe",
             window="VLC media player", process="vlc.exe")
register_app("7-zip", "7-Zip", "7zFM.exe", window="7-Zip",
             process="7zFM.exe")
register_app("winrar", "WinRAR", "winrar.exe", window="WinRAR",
             process="WinRAR.exe")
register_app("sticky notes", "Sticky Notes", "ms-sticky-notes:",
             process="Microsoft.MicrosoftStickyNotes_8wekyb3d8bbwe!App")
register_app("xbox", "Xbox", "xbox:", window="Xbox",
             process="XboxPcApp.exe")
register_app("media player", "Media Player", "mswindowsmusic:",
             process="Microsoft.Media.Player.exe")
register_app("movies and tv", "Movies & TV", "mswindowsvideo:",
             process="Microsoft.ZuneVideo_8wekyb3d8bbwe!Microsoft.ZuneVideo")
register_app("weather", "Weather", "msnweather:",
             process="Microsoft.BingWeather_8wekyb3d8bbwe!App")
register_app("news", "News", "msnnews:",
             process="Microsoft.BingNews_8wekyb3d8bbwe!App")
register_app("maps", "Maps", "bingmaps:",
             process="Microsoft.WindowsMaps_8wekyb3d8bbwe!App")
register_app("phone link", "Phone Link", "ms-phone:",
             process="PhoneExperienceHost.exe")
register_app("magnifier", "Magnifier", "magnify.exe",
             window="Magnifier", process="Magnify.exe")
register_app("on-screen keyboard", "On-Screen Keyboard", "osk.exe",
             window="On-Screen Keyboard", process="osk.exe")
register_app("narrator", "Narrator", "narrator.exe",
             window="Narrator", process="Narrator.exe")


# Spoken aliases -> registry key. Whisper transcribes what it hears, and people
# say "calc" for calculator, "folder" for explorer, "not pad" for notepad.
# Mapping the transcription here is far more reliable than hoping the model
# normalises it, and it keeps the correction in data rather than in a prompt.
SPOKEN_ALIASES: Dict[str, str] = {
    "calc": "calculator",
    "calculator app": "calculator",
    "the calculator": "calculator",
    "not pad": "notepad",
    "note pad": "notepad",
    "notebook": "notepad",
    "note book": "notepad",
    "notepad app": "notepad",
    "text editor": "notepad",
    "folder": "explorer",
    "file manager": "explorer",
    "my computer": "explorer",
    "this pc": "explorer",
    "task manager app": "task manager",
    "taskmgr": "task manager",
    "terminal app": "terminal",
    "windows terminal": "terminal",
    "command line": "cmd",
    "control panel app": "control panel",
    "task manager window": "task manager",
    "snipping": "snipping tool",
    "snip": "snipping tool",
    "screenshot tool": "snipping tool",
    "event viewer app": "event viewer",
    "device manager app": "device manager",
    "registry": "registry editor",
    "regedit": "registry editor",
    "settings app": "settings",
    "microsoft store": "store",
    "camera app": "camera",
    "sound recorder": "voice recorder",
    "spotify app": "spotify",
    "music streaming": "spotify",
    "chrome browser": "chrome",
    "google browser": "chrome",
    "edge browser": "edge",
    "microsoft browser": "edge",
    "firefox browser": "firefox",
    "mozilla firefox": "firefox",
    "ms word": "word",
    "word app": "word",
    "ms excel": "excel",
    "excel app": "excel",
    "power point": "powerpoint",
    "ms powerpoint": "powerpoint",
    "powerpoint app": "powerpoint",
    "ms teams": "teams",
    "teams app": "teams",
    "vs code": "vscode",
    "code editor": "vscode",
    "visual studio": "vscode",
    "discord app": "discord",
    "slack app": "slack",
    "zoom app": "zoom",
    "zoom meeting": "zoom",
    "telegram app": "telegram",
    "whatsapp app": "whatsapp",
    "steam app": "steam",
    "vlc player": "vlc",
    "media player app": "media player",
    "movies and tv app": "movies and tv",
    "sticky notes app": "sticky notes",
    "phone link app": "phone link",
    "on screen keyboard": "on-screen keyboard",
}


def available() -> bool:
    """This module needs nothing but the standard library, so it always works."""
    return bool(APPS)


def register(register_spec, register_handler):
    """
    Publish nothing to the action registry.

    The applications here are already reachable through the existing OPEN_APP
    action, which this fast path deliberately reuses rather than duplicates.
    Registering a second OPEN_APP would give the model two ways to open the
    same program and quietly weaken the action set. So this module contributes
    no new action: it only supplies a faster route to an action that exists.
    """
    return


def lookup_app(name: str, strict: bool = False) -> Optional[AppEntry]:
    """
    Resolve a spoken or typed name to a registry entry.

    Tries, in order: an exact key, a spoken alias, then a single-word match.
    The loose pass exists so "open the Calculator" or "open Calculator now"
    still resolves, but it is deliberately last and only matches whole words,
    so it cannot fire on an unrelated phrase.

    'strict' stops before that last pass, accepting only an exact key or an
    explicit alias. The direct fast path needs this, because a loose match is
    harmless when the full agent loop sits behind it and dangerous when it does
    not. Without it, the alias "my computer" would match inside the phrase "my
    computer folder" and open Explorer when the user meant a real task about a
    folder.
    """
    if not name:
        return None

    cleaned = str(name).strip().strip(".,?!;:\"").lower()
    if not cleaned:
        return None

    if cleaned in APPS:
        return APPS[cleaned]

    if cleaned in SPOKEN_ALIASES:
        return APPS.get(SPOKEN_ALIASES[cleaned])

    # Drop polite padding words rather than trying to be clever about them.
    for filler in ("the ", "a ", "an ", "my ", "please "):
        if cleaned.startswith(filler):
            trimmed = cleaned[len(filler):]
            if trimmed in APPS:
                return APPS[trimmed]
            if trimmed in SPOKEN_ALIASES:
                return APPS.get(SPOKEN_ALIASES[trimmed])

    if strict:
        return None

    # Whole-word containment, only for a single significant word.
    words = [word for word in cleaned.split() if word]
    if len(words) <= 3:
        for word in words:
            if word in APPS:
                return APPS[word]
            if word in SPOKEN_ALIASES:
                return APPS.get(SPOKEN_ALIASES[word])

    return None


def list_apps() -> List[str]:
    """The display names a user could ask for, for prompts and diagnostics."""
    seen: List[str] = []
    for entry in APPS.values():
        if entry.display not in seen:
            seen.append(entry.display)
    return sorted(seen)


def _window_visible(window_fragment: str, process: str = "") -> bool:
    """True when a window belonging to the app is on screen."""
    if not window_fragment and not process:
        return False
    try:
        import agent_windows
        return agent_windows.find_window(window_fragment,
                                         process=process or None) is not None
    except Exception:
        return False


def _process_running(image_name: str) -> bool:
    """
    True when a process with this image name is running.

    Uses tasklist rather than a new dependency such as psutil: the agent has
    no reason to take on a package for one string match, and tasklist is present
    on every Windows install. The /FI filter is applied by tasklist itself, so
    nothing has to parse a full process table.
    """
    if not image_name:
        return False
    try:
        result = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/NH"],
            shell=False, capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return False

    if result.returncode != 0:
        return False

    return image_name.lower() in result.stdout.lower()


def app_is_running(entry: AppEntry, deep: bool = True) -> bool:
    """
    A cheap, honest check that the application is really up.

    A window title is the strongest evidence, because a window is what the
    user sees. A process is accepted as a fallback for packaged apps whose
    window title is awkward to predict. When an entry has neither, the caller
    must not claim success, so this returns False and the caller falls through
    to the full agent loop rather than guessing.

    'deep' controls whether the process check runs. Enumerating windows costs
    microseconds, but the process check spawns tasklist, which costs about a
    fifth of a second. Polling every 120 ms and spawning tasklist each time
    would mean forty process spawns across one timeout, for an answer that a
    window check usually gives for free, so a polling caller passes deep=False
    for the cheap passes and deep=True only when it will pay the cost.
    """
    if _window_visible(entry.window, entry.process):
        return True
    if not deep:
        return False
    return _process_running(entry.process)


def launch(entry: AppEntry) -> bool:
    """
    Start the application. Returns True if the launch command was accepted.

    This is the same mechanism the OPEN_APP action already uses, reached
    directly so nothing has to be decided first.

    The important detail is that stdout and stderr go to DEVNULL rather than
    to pipes. 'cmd /c start' hands the launched program its own standard
    handles, and a GUI program keeps them open for as long as it runs, so a
    captured pipe never reaches end-of-file. Python then sits waiting to read a
    pipe that will not close until the application exits, the timeout fires,
    and a launch that actually worked is reported as refused. That cost 113
    seconds and two spurious "the app did not open" fallbacks before it was
    found. Sending the handles to the null device means nothing is left for the
    child to hold, and the call returns as soon as cmd does.
    """
    target = entry.target
    try:
        if target.startswith("ms-") or target.endswith(":"):
            os.startfile(target)
        else:
            result = subprocess.run(
                ["cmd", "/c", "start", "", target],
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            if result.returncode != 0:
                raise RuntimeError(f"start command returned {result.returncode}")
        return True
    except Exception:
        return False


def launch_and_confirm(entry: AppEntry, timeout: float = LAUNCH_CONFIRM_TIMEOUT
                       ) -> Dict[str, Any]:
    """
    Launch an application and wait for Windows to prove it arrived.

    Polls rather than sleeping a fixed guess. The poll interval is 120 ms, so a
    fast launch is confirmed in about that time instead of after a blanket
    wait, and a slow one is still given the full timeout.

    The return value always says how it was confirmed, because "it worked" and
    "I saw a window appear" are different claims and only the caller knows
    which one it can honestly make.
    """
    started = time.time()

    # Checked before launching: an application that is already open satisfies
    # the check immediately, and re-launching one is a user-visible side
    # effect that the fast path should not cause. This used to run after
    # launch(), which made the comment below describe the opposite of what the
    # code did: the app had already been started again by the time it looked.
    if app_is_running(entry, deep=True):
        return {"ok": True, "reason": "already running",
                "elapsed": time.time() - started,
                "verified_by": _verification_label(entry)}

    if not launch(entry):
        return {"ok": False, "reason": "the launch command was refused",
                "elapsed": time.time() - started, "verified_by": ""}

    # Polling. The window check runs on every pass because it is free. The
    # process check is expensive, so it runs on the first pass, then every
    # DEEP_POLL_EVERY passes after, and always on the last one -- a packaged
    # app can be genuinely running with a window title that never appears, and
    # that case must not be reported as a failure just because confirming it
    # was deferred.
    deadline = time.time() + max(0.5, timeout)
    pass_number = 0

    while True:
        remaining = deadline - time.time()
        if remaining > 0:
            time.sleep(min(LAUNCH_POLL_INTERVAL, remaining))

        pass_number += 1
        last_pass = time.time() >= deadline
        deep = last_pass or pass_number == 1 or pass_number % DEEP_POLL_EVERY == 0

        if app_is_running(entry, deep=deep):
            return {"ok": True, "reason": "launched",
                    "elapsed": time.time() - started,
                    "verified_by": _verification_label(entry)}

        if last_pass:
            return {"ok": False,
                    "reason": "Windows reported no window or process for it",
                    "elapsed": time.time() - started, "verified_by": ""}


def _verification_label(entry: AppEntry) -> str:
    if entry.window:
        return f"a window titled '{entry.window}'"
    if entry.process:
        return f"the process {entry.process}"
    return "the launch command being accepted"
