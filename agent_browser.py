"""
agent_browser.py - general purpose browser automation.

Deliberately not built around any single website or even a single browser: it
detects which browsers are installed, can open a URL in a chosen one, and
exposes the navigation shortcuts that Chromium, Edge and Firefox share. It does
not try to read page DOM or tab lists, because that needs a debugging protocol
the agent does not have; anything it cannot do honestly reports failure instead
of pretending.

Used by agent_step28.py for the Phase 2 browser action set.
"""

import os
import re
import subprocess
import time
import urllib.parse
import webbrowser

# Browser executables searched for under the usual install roots.
BROWSER_CANDIDATES = {
    "chrome": [
        r"Google\Chrome\Application\chrome.exe",
        r"Google\Chrome Beta\Application\chrome.exe",
        r"Google\Chrome SxS\Application\chrome.exe",
    ],
    "edge": [
        r"Microsoft\Edge\Application\msedge.exe",
        r"Microsoft\Edge Beta\Application\msedge.exe",
    ],
    "firefox": [
        r"Mozilla Firefox\firefox.exe",
    ],
    "brave": [
        r"BraveSoftware\Brave-Browser\Application\brave.exe",
    ],
    "opera": [
        r"Opera\opera.exe",
        r"Opera Stable\launcher.exe",
    ],
    "vivaldi": [
        r"Vivaldi\Application\vivaldi.exe",
    ],
}

INSTALL_ROOTS = [
    os.environ.get("ProgramFiles", r"C:\Program Files"),
    os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    os.environ.get("LOCALAPPDATA", ""),
]

# Window title fragments that identify a focused browser window.
BROWSER_TITLE_HINTS = (
    "google chrome", "microsoft edge", "firefox", "brave", "opera", "vivaldi",
    "chromium", "safari",
)


# ============================================================
# DETECTION
# ============================================================

def find_browsers():
    """Installed browsers as {name: full path}. Cached after the first scan."""
    if getattr(find_browsers, "_cache", None) is not None:
        return find_browsers._cache

    found = {}
    for name, relatives in BROWSER_CANDIDATES.items():
        for relative in relatives:
            for root in INSTALL_ROOTS:
                if not root:
                    continue
                path = os.path.join(root, relative)
                if os.path.isfile(path):
                    found[name] = path
                    break
            if name in found:
                break

    find_browsers._cache = found
    return found


def resolve_browser(name=None):
    """
    Full path of a named browser, or the best available one.

    The order prefers what the user asked for, then whatever is installed.
    """
    browsers = find_browsers()

    if name:
        key = str(name).strip().lower()
        if key in browsers:
            return browsers[key]
        for candidate, path in browsers.items():
            if key in candidate:
                return path
        return None

    for preferred in ("chrome", "edge", "firefox", "brave", "opera", "vivaldi"):
        if preferred in browsers:
            return browsers[preferred]

    return None


# Every search engine this project can actually reach, as a name the model may
# put in the ENGINE parameter. Kept at module level so the decision prompt can
# list the real options instead of only the one that happened to appear in an
# example. Do not add a name here unless there is a template for it below.
SEARCH_ENGINE_TEMPLATES = {
    "google": "https://www.google.com/search?q={}",
    "bing": "https://www.bing.com/search?q={}",
    "duckduckgo": "https://duckduckgo.com/?q={}",
    "youtube": "https://www.youtube.com/results?search_query={}",
}


def default_search_url(query, engine="google"):
    """A search URL for a query. Used so search never depends on one website."""
    query = urllib.parse.quote_plus(str(query).strip())
    template = SEARCH_ENGINE_TEMPLATES.get(str(engine).lower(),
                                           SEARCH_ENGINE_TEMPLATES["google"])
    return template.format(query)


def is_browser_focused(title=""):
    """True when the given window title looks like a web browser."""
    needle = str(title).lower()
    return any(hint in needle for hint in BROWSER_TITLE_HINTS)


def foreground_title():
    """Title of the focused window, or '' when it cannot be read."""
    try:
        from agent_windows import get_foreground_window
        return get_foreground_window().get("title", "")
    except Exception:
        return ""


# ============================================================
# OPENING THINGS
# ============================================================

def _launch(executable, arguments):
    try:
        subprocess.Popen([executable] + arguments,
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def open_url(url, browser=None, new_tab=True):
    """
    Open a URL in a browser.

    browser=None reuses a focused browser window when there is one, otherwise
    the preferred installed browser is used.
    """
    url = str(url).strip()
    if not url:
        return False

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:", url):
        url = "https://" + url

    if browser:
        executable = resolve_browser(browser)
        if not executable:
            return False
        return _launch(executable, [url] if not new_tab else ["--new-tab", url])

    if is_browser_focused(foreground_title()):
        import pyautogui
        try:
            if new_tab:
                pyautogui.hotkey("ctrl", "t")
            pyautogui.hotkey("ctrl", "l")
            pyautogui.write(url, interval=0.005)
            pyautogui.press("enter")
            return True
        except Exception:
            pass

    executable = resolve_browser()
    if executable:
        return _launch(executable, [url])

    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def open_private_window(browser=None):
    """Open an incognito / private window. Firefox uses a different flag."""
    executable = resolve_browser(browser)
    if not executable:
        return False

    name = os.path.basename(executable).lower()
    if "firefox" in name:
        return _launch(executable, ["-private-window"])
    if "opera" in name:
        return _launch(executable, ["--private"])
    return _launch(executable, ["--incognito"])


def open_search(query, browser=None):
    return open_url(default_search_url(query), browser=browser)


# ============================================================
# SHARED KEYBOARD SHORTCUTS
# ============================================================

def _hotkey(*keys, delay=0.05):
    try:
        import pyautogui
        pyautogui.hotkey(*keys)
        time.sleep(delay)
        return True
    except Exception:
        return False


def _press(key, delay=0.05):
    try:
        import pyautogui
        pyautogui.press(key)
        time.sleep(delay)
        return True
    except Exception:
        return False


def _require_browser() -> bool:
    """Refuse a raw keystroke when the focused window is not a browser."""
    if is_browser_focused(foreground_title()):
        return True
    print("WARNING: no browser window is focused, so the browser keystroke "
          "was not sent. Use OPEN_URL_IN or ACTIVATE_WINDOW first.")
    return False


def _browser_hotkey(*keys) -> bool:
    """A shortcut that is only safe inside a browser window."""
    if not _require_browser():
        return False
    return _hotkey(*keys)


def focus_address_bar(select_all=True):
    """Put the caret in the address bar of the focused browser."""
    if not _browser_hotkey("ctrl", "l"):
        return False
    return _press("delete") if select_all else True


def open_new_tab(url=None):
    if not _browser_hotkey("ctrl", "t"):
        return False
    if url:
        return type_text(str(url)) and _press("enter")
    return True


def close_tab():
    return _browser_hotkey("ctrl", "w")


def switch_tab():
    return _browser_hotkey("ctrl", "tab")


def previous_tab():
    return _browser_hotkey("ctrl", "shift", "tab")


def go_back():
    return _browser_hotkey("alt", "left")


def go_forward():
    return _browser_hotkey("alt", "right")


def refresh_page():
    return _browser_hotkey("f5")


def page_top():
    return _browser_hotkey("ctrl", "home")


def page_bottom():
    return _browser_hotkey("ctrl", "end")


def search_in_browser(query, browser=None):
    """
    Search from the focused browser, or open a search page in a new one.

    The address-bar path is used only when a browser really has focus. The old
    core action typed into whatever window happened to be in front, so asking
    to search while Notepad was open silently typed the query into Notepad.
    """
    query = str(query or "").strip()
    if not query:
        return False
    if is_browser_focused(foreground_title()):
        if not _hotkey("ctrl", "l"):
            return False
        if not type_text(query):
            return False
        return _press("enter")
    return open_search(query, browser=browser)


def reopen_closed_tab():
    return _hotkey("ctrl", "shift", "t")


def open_history():
    return _hotkey("ctrl", "h")


def open_bookmarks():
    """Chrome/Edge/Firefox all use Ctrl+Shift+O for the bookmark manager."""
    return _hotkey("ctrl", "shift", "o")


def open_downloads_page():
    """Chrome/Edge: Ctrl+J. Firefox: Ctrl+Shift+Y."""
    import pyautogui
    try:
        pyautogui.hotkey("ctrl", "j")
        time.sleep(0.3)
        return True
    except Exception:
        return False


def find_in_page():
    return _hotkey("ctrl", "f")


def print_page():
    return _hotkey("ctrl", "p")


def save_page():
    return _hotkey("ctrl", "s")


def copy_page_text():
    """Select the whole page and copy it, so the text lands on the clipboard."""
    import pyautogui
    try:
        pyautogui.hotkey("ctrl", "a")
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "c")
        time.sleep(0.2)
        return True
    except Exception:
        return False


def copy_page_url():
    return _hotkey("ctrl", "l") and _hotkey("ctrl", "c")


def zoom(delta):
    """Zoom in or out by one step. delta: +1 in, -1 out, 0 reset."""
    if not _require_browser():
        return False
    import pyautogui
    try:
        # pyautogui has no 'plus'/'minus' key names; the numeric keypad and
        # main-row spellings are 'add'/'subtract'. Passing the old names
        # raised, the bare except below swallowed it, and zoom did nothing.
        if delta == 0:
            pyautogui.hotkey("ctrl", "0")
        elif delta > 0:
            pyautogui.hotkey("ctrl", "add")
        else:
            pyautogui.hotkey("ctrl", "subtract")
        time.sleep(0.05)
        return True
    except Exception:
        return False


def zoom_in():
    return zoom(1)


def zoom_out():
    return zoom(-1)


def zoom_reset():
    return zoom(0)


def type_text(text):
    import pyautogui
    try:
        pyautogui.write(str(text), interval=0.005)
        return True
    except Exception:
        return False


def download_path():
    """The user's download directory, or '' when it cannot be determined."""
    try:
        from agent_files import special_folder
        path = special_folder("downloads")
        return path if path and os.path.isdir(path) else ""
    except Exception:
        return ""


def describe_browsers():
    """One line about the available browsers, for the model's context."""
    browsers = find_browsers()
    if not browsers:
        return "no known browser installation was found"
    return "installed browsers: " + ", ".join(sorted(browsers))


# ============================================================
# AGENT ACTION HANDLERS
# ============================================================

def handle_list_browsers(**_):
    return describe_browsers()


def handle_open_url_in(url=None, browser=None, **_):
    return open_url(url, browser=browser)


def handle_search_web_engine(query=None, engine=None, **_):
    return open_url(default_search_url(query, engine or "google"))


def handle_open_private_window(browser=None, **_):
    return open_private_window(browser)


def _shortcut(function):
    """
    Wrap a raw-keystroke shortcut so it only fires inside a browser.

    These actions are pure pyautogui hotkeys with no way to tell what they
    hit. Without this guard, asking for the browser history while Notepad is
    focused types Ctrl+H into Notepad. Returning False (not a string) is
    deliberate: a string return is read by the engine as success plus
    information, and nothing was actually pressed.
    """
    def handler(**_):
        if not is_browser_focused(foreground_title()):
            print("WARNING: no browser window is focused, so the keystroke "
                  "was not sent. Use OPEN_URL_IN or ACTIVATE_WINDOW first.")
            return False
        return function()
    return handler


def register(register_spec, register_handler):
    """Publish this module's actions to the agent's action registry."""
    register_spec({
        "name": "LIST_BROWSERS", "example": "", "verify": False,
        "expects_change": False,
        "expect": "The installed browsers are reported back to the agent.",
    })
    register_handler("LIST_BROWSERS", handle_list_browsers, info=True)

    register_spec({
        "name": "OPEN_URL_IN",
        "params": (("URL", "url"), ("BROWSER", "str")),
        "optional": ("BROWSER",),
        "example": "URL: https://example.com BROWSER: edge",
        "expect": "The chosen browser should be showing {URL}.",
    })
    register_handler("OPEN_URL_IN", handle_open_url_in)

    register_spec({
        "name": "SEARCH_WEB_ENGINE",
        "params": (("QUERY", "text"), ("ENGINE", "str")),
        "optional": ("ENGINE",),
        "example": "QUERY: delhi weather ENGINE: duckduckgo",
        "expect": "A search results page for '{QUERY}' should be visible.",
    })
    register_handler("SEARCH_WEB_ENGINE", handle_search_web_engine)

    register_spec({
        "name": "OPEN_PRIVATE_WINDOW",
        "params": (("BROWSER", "str"),), "optional": ("BROWSER",),
        "example": "BROWSER: chrome",
        "expect": "A private browsing window should be open.",
    })
    register_handler("OPEN_PRIVATE_WINDOW", handle_open_private_window)

    shortcuts = (
        ("FOCUS_ADDRESS_BAR", focus_address_bar,
         "The address bar of the browser should be focused and selected."),
        ("REOPEN_CLOSED_TAB", reopen_closed_tab,
         "The most recently closed tab should be open again."),
        ("BROWSER_HISTORY", open_history,
         "The browser history page should be visible."),
        ("BROWSER_BOOKMARKS", open_bookmarks,
         "The bookmarks manager should be visible."),
        ("BROWSER_DOWNLOADS", open_downloads_page,
         "The browser downloads page should be visible."),
        ("FIND_IN_PAGE", find_in_page,
         "A find bar should be open inside the page."),
        ("PRINT_PAGE", print_page,
         "The browser print dialog should be open."),
        ("SAVE_PAGE", save_page,
         "A save dialog for the current page should be open."),
        ("COPY_PAGE_TEXT", copy_page_text,
         "The page text should now be on the clipboard."),
        ("COPY_PAGE_URL", copy_page_url,
         "The current page address should now be on the clipboard."),
    )

    for name, function, expect in shortcuts:
        register_spec({
            "name": name, "example": "",
            # The precondition is part of the expectation, so the model knows
            # this needs a focused browser rather than discovering it by
            # failing. These actions send raw keystrokes and cannot recover
            # on their own once they land in the wrong window.
            "expect": f"{expect} Requires a browser window to be focused.",
        })
        register_handler(name, _shortcut(function))
