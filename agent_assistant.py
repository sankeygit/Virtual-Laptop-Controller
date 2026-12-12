"""
Qwen Computer Agent - instant answers
=====================================

This agent is built to drive a computer, which makes it very good at "open
notepad" and completely unable to answer "what time is it". Before this module
existed, an utterance that was not a computer instruction was thrown away as
conversation, so the obvious questions were the ones it could least answer.

These handlers close that gap, and they are deliberately not model calls.

    "what time is it"      answered by the clock
    "how much battery"     answered by Windows
    "what's on the screen" answered by a real window list

Why not send those to a model:

- Speed. A question answered from the machine takes a millisecond. The same
  question through a model takes seconds, which is the entire difference
  between an assistant that feels instant and one that feels broken.
- Truthfulness. A language model asked the time will usually be right, and
  occasionally will not be, and a wrong time is worse than no answer at all
  because the user has no way to check what they were told. The clock cannot
  be wrong. Neither can a process list or a window enumeration.

So the rule is that anything answerable from this machine is answered here, and
only genuinely open questions would ever need a model, and that path is
deliberately not enabled.

Adding a question is one decorated function. The router above never changes.
"""

import datetime
import os
import re
import subprocess
from typing import Any, Callable, Dict, List, Optional


QUERIES: List[Dict[str, Any]] = []

_WORDS = r"(?:what(?:'s| is| are)?|whats|whats the|tell me|what was)"


def register_query(patterns, handler, example, cost_note=""):
    """
    Add one instant answer.

    patterns  regexes matched against the lowercased utterance
    handler   a callable returning a spoken-shaped string, or None
    example   a phrase shown in diagnostics, so the list is self-documenting
    """
    QUERIES.append({
        "patterns": [re.compile(pattern, re.IGNORECASE) for pattern in patterns],
        "handler": handler,
        "example": example,
        "cost": cost_note,
    })
    return handler


# ---- time and date ---------------------------------------------------------
#
# Spoken rather than printed, because "18:42:03" read aloud is not a time, it
# is a string. 12-hour with a spoken meridiem is what a person would say.


def _speak_time(moment: datetime.datetime) -> str:
    hour = moment.hour % 12 or 12
    minute = moment.minute
    meridiem = "am" if moment.hour < 12 else "pm"

    # Rounding to the nearest minute is what people do when they ask the time,
    # and it stops the agent from saying "forty two and a half".
    if 30 <= minute < 60:
        minute, hour = 0, hour + 1
        if hour > 12:
            hour = 1
    if minute == 0:
        return f"It's {hour} {meridiem}."
    return f"It's {hour} {minute} {meridiem}."


def _speak_date(moment: datetime.datetime) -> str:
    return moment.strftime("It's %A, %d %B %Y.").replace(" 0", " ")


def handle_time(_text: str = "") -> Optional[str]:
    now = datetime.datetime.now()
    return _speak_time(now)


def handle_date(_text: str = "") -> Optional[str]:
    now = datetime.datetime.now()
    return _speak_date(now)


def handle_day(_text: str = "") -> Optional[str]:
    return f"Today is {datetime.datetime.now().strftime('%A')}."


# ---- arithmetic ------------------------------------------------------------
#
# Answered by Python, not by a model, because arithmetic is exactly the sort of
# thing a model does confidently and occasionally wrongly.


def handle_math(text: str) -> Optional[str]:
    # A deliberately small grammar: numbers, and the four operations. Anything
    # more complicated belongs in a real calculator, not in a spoken guess.
    match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(plus|add|added to|\+)\s*(-?\d+(?:\.\d+)?)", text,
        re.IGNORECASE)
    if not match:
        match = re.search(
            r"(-?\d+(?:\.\d+)?)\s*(minus|subtract|less|-)\s*(-?\d+(?:\.\d+)?)",
            text, re.IGNORECASE)
        if not match:
            match = re.search(
                r"(-?\d+(?:\.\d+)?)\s*(times|multiplied by|x|\*)\s*(-?\d+(?:\.\d+)?)",
                text, re.IGNORECASE)
            if not match:
                match = re.search(
                    r"(-?\d+(?:\.\d+)?)\s*(divided by|over|/)\s*(-?\d+(?:\.\d+)?)",
                    text, re.IGNORECASE)
                if not match:
                    return None
                left, right = float(match.group(1)), float(match.group(3))
                if right == 0:
                    return "You cannot divide by zero."
                return f"{left / right:g}."

    left, right = float(match.group(1)), float(match.group(3))
    operator = match.group(2).lower()

    if operator in ("plus", "add", "added to", "+"):
        return f"{left + right:g}."
    if operator in ("times", "multiplied by", "x", "*"):
        return f"{left * right:g}."
    return f"{left - right:g}."


# ---- machine state ---------------------------------------------------------


def _run_capture(command: List[str], timeout: int = 5) -> str:
    try:
        result = subprocess.run(command, shell=False, capture_output=True,
                                text=True, timeout=timeout)
        return result.stdout or ""
    except Exception:
        return ""


def handle_battery(_text: str = "") -> Optional[str]:
    """
    Battery charge, from the OS rather than from an estimate.

    WMIC is deprecated and often absent on current Windows, so PowerShell's
    battery class is used instead. If neither answers, this says so plainly
    rather than inventing a percentage.
    """
    output = _run_capture([
        "powershell", "-NoProfile", "-Command",
        "(Get-CimInstance -ClassName Win32_Battery | "
        "Select-Object -First 1 -ExpandProperty EstimatedChargeRemaining)",
    ], timeout=8)
    for line in output.splitlines():
        line = line.strip()
        if line.isdigit():
            return (f"Your battery is at {line} percent."
                    if line != "100" else "Your battery is fully charged.")

    return "I could not read the battery level."


def handle_screen_size(_text: str = "") -> Optional[str]:
    try:
        import agent_windows
        size = agent_windows.get_screen_size()
    except Exception:
        return None
    return f"Your screen is {size[0]} by {size[1]} pixels."


def handle_active_window(_text: str = "") -> Optional[str]:
    try:
        import agent_windows
        # get_foreground_window returns a dict, not a string. Reading ['title']
        # out of it is the point: a dict has no .strip(), so treating it as one
        # fails silently into "I do not know", which is what it did before.
        current = agent_windows.get_foreground_window() or {}
        title = str(current.get("title") or "").strip()
    except Exception:
        return None
    if not title:
        return "I could not tell which window is in front."
    return f"The window in front is {title}."


def handle_open_windows(_text: str = "") -> Optional[str]:
    try:
        import agent_windows
        windows = agent_windows.list_windows(visible_only=True, include_titles=True)
    except Exception:
        return None

    titles: List[str] = []
    for window in windows or []:
        title = str(window.get("title") or "").strip()
        if not title or title in titles:
            continue
        titles.append(title)
        if len(titles) >= 5:
            break

    if not titles:
        return "I cannot see any open windows."
    if len(titles) == 1:
        return f"You have one window open: {titles[0]}."
    return "You have open: " + ", ".join(titles) + "."


def handle_clipboard(_text: str = "") -> Optional[str]:
    try:
        import agent_windows
        text = agent_windows.get_clipboard_text()
    except Exception:
        return None
    if not text:
        return "The clipboard is empty."
    snippet = " ".join(str(text).split())
    if len(snippet) > 120:
        snippet = snippet[:117] + "..."
    return f"Your clipboard holds: {snippet}"


def handle_volume(_text: str = "") -> Optional[str]:
    """
    Current system volume, or an honest refusal.

    Deliberately not implemented with a guessed value. Reading the master
    volume properly means opening an audio endpoint through COM, which is more
    machinery than a spoken answer justifies, and a wrong volume is the kind of
    small lie that makes an assistant untrustworthy. The agent can set the
    volume, it just cannot yet report it.
    """
    return "I can change the volume, but I cannot read the current level."


# ---- files and folders ------------------------------------------------------
#
# "does report.pdf exist" is answerable from the disk in milliseconds, and the
# useful answer is the path, not a bare yes. The search behind it is bounded,
# so a vague name can never freeze the assistant.

_last_found_path = ""


def remember_found(path) -> None:
    """Keep the last item a lookup found, so "open it" has a target."""
    global _last_found_path
    _last_found_path = str(path or "")


def last_found() -> str:
    return _last_found_path


def _describe_found(path) -> str:
    try:
        if os.path.isdir(path):
            return f"the folder {path}"
        import agent_files
        return (f"the file {path}, "
                f"{agent_files.human_size(os.path.getsize(path))}")
    except (OSError, ImportError):
        return f"{path}"


def handle_file_lookup(text):
    """Answer "does X exist" / "find X" with the path, from the real disk."""
    try:
        import agent_files
    except Exception:
        return "File search is unavailable right now."

    reference = agent_files.resolve_file_reference(text)
    if reference["path"]:
        remember_found(reference["path"])
        return f"Yes, {_describe_found(reference['path'])} exists."

    name = reference["name"]
    if not name:
        return None

    matches = agent_files.find_named(name, reference["roots"])
    if matches:
        remember_found(matches[0])
        if len(matches) == 1:
            return f"Yes, I found {_describe_found(matches[0])}."
        first = "; ".join(_describe_found(item) for item in matches[:3])
        return f"I found {len(matches)} matches. The first is {first}."

    where = ", ".join(os.path.basename(root) for root in reference["roots"])
    return (f"No, I could not find anything named {name} in "
            f"{where or 'the usual folders'}.")


# ---- registration ----------------------------------------------------------
#
# Order matters only in that the first match wins, and these patterns are
# specific enough not to collide. The battery and clipboard questions are
# listed before the general "what is" shapes so they cannot be swallowed by a
# vaguer pattern added later.

register_query([r"\bwhat(?:\'s| is| are| was)? the time\b",
                r"\bwhat time is it\b",
                r"^\s*time\s*$",
                r"\btell me the time\b"],
               handle_time, "what time is it")

register_query([r"\bwhat(?:\'s| is)? (?:today\'s |today |the )date\b",
                r"^\s*what\'s the date\s*$",
                r"\btell me the date\b"],
               handle_date, "what's today's date")

register_query([r"\bwhat day\b.*\bit\b",
                r"\bwhat(?:'s| is) (?:the )?day of the week\b",
                r"^\s*which day\b"],
               handle_day, "what day is it")

register_query([r"\bhow much battery\b",
                r"\bbattery (?:level|status|charge|percentage)\b",
                r"\bhow (?:much|full) is (?:the |my )?battery\b",
                r"\bcharge\b.*\bbattery\b|\bbattery\b.*\bcharge\b",
                r"\bpower\b.*\bremaining\b|\bremaining\b.*\bpower\b"],
               handle_battery, "how much battery is left")

register_query([r"\bhow (?:much|many) (?:windows? are|windows?)\b",
                r"\bwhat(?:'s| is| are) (?:my |the )?(?:open |current )?windows?\b",
                r"\bwhat windows\b",
                r"\bwhich windows are open\b",
                r"\blist (?:my |the )?windows\b",
                r"\bwhat am i running\b"],
               handle_open_windows, "what windows are open")

register_query([r"\bwhat(?:'s| is| are) (?:in )?front\b",
                r"\bwhich window (?:is )?(?:am i )?(?:in front|is active)\b",
                r"\bactive window\b",
                r"\bwhat(?:'s| is) (?:the )?(?:current|active) window\b"],
               handle_active_window, "which window is in front")

register_query([r"\bwhat(?:'s| is| s) (?:on )?(?:my |the )?clipboard\b",
                r"\bclipboard\b.*\b(?:contain|holding|have|has|said)\b",
                r"\bwhat did i copy\b"],
               handle_clipboard, "what's on my clipboard")

register_query([r"\b(?:screen|display|resolution)\b.*\b(?:size|resolution)\b",
                r"\bhow (?:big|large)\b.*\b(?:is )?(?:my |the )?screen\b",
                r"\bwhat(?:'s| is) (?:my |the )?screen (?:size|resolution)\b"],
               handle_screen_size, "what is my screen size")

register_query([r"\bwhat(?:'s| is) (?:my |the )?volume\b",
                r"\bvolume level\b",
                r"\bhow (?:loud|quiet)\b.*\b(?:is it|am i)\b"],
               handle_volume, "what is my volume")

register_query([r"\b(\d+(?:\.\d+)?)\s*(?:plus|add|minus|times|multiplied by|"
                r"divided by|\+|-|\*|/)\s*\d+",
                r"\bwhat(?:'s| is)\s+\d+\s*(?:plus|minus|times|divided by|"
                r"\+|-|\*|/)"],
               handle_math, "what is 12 times 4")

# File and folder questions. The patterns only claim utterances that mention a
# file-ish word, a path, or a search verb, so "where is the window" is not read
# as a file lookup.
_FILE_HINT = (r"(?:file|folder|directory|path|exe|pdf|docx?|txt|csv|xlsx?|"
              r"pptx?|json|zip|png|jpe?g|mp[34])")
_FILE_WORD = r"(?:file|folder|directory)"

register_query([
    r"\b(?:does|do)\b.*" + _FILE_HINT + r".*\b(?:exist|exists)\b",
    r"\bexist(?:s)?\b.*(?:[\\/]|\.[a-z0-9]{1,5}\b)",
    r"\b(?:is there|are there)\b.*" + _FILE_HINT,
    r"\b(?:find|locate)\b.*" + _FILE_HINT,
    r"\bwhere (?:is|are)\b.*" + _FILE_WORD,
    r"\bwhere(?:'s| is)\b.*[\\/]",
    # Hinglish / Hindi written in Latin script.
    r"\b" + _FILE_WORD + r"\b.*\b(?:hai kya|exists kya|maujood|hai|hain|"
    r"kahan|kaha|mila|milega)\b",
    r"\b(?:dhoond|dhundo|dhunde|dhoondo|khoj|khojo)\b",
], handle_file_lookup, "does report.pdf exist")


def match_query(text: str):
    """
    Find an instant answer for this utterance, or None if there is not one.

    Returns the handler and the original text, because arithmetic needs the
    numbers and the rest do not.
    """
    if not text:
        return None
    for entry in QUERIES:
        for pattern in entry["patterns"]:
            if pattern.search(text):
                return entry["handler"], text
    return None


def answer(text: str) -> Optional[str]:
    """
    The spoken answer, or None when no instant handler claims the utterance.

    None means "I do not know this without a model", and the caller decides
    what happens next. It never means "here is a guess".
    """
    found = match_query(text)
    if found is None:
        return None
    handler, original = found
    try:
        result = handler(original)
    except Exception:
        return None
    if result is None:
        return None
    return str(result).strip()


def list_questions() -> List[str]:
    """What this can answer without a model, for diagnostics."""
    return sorted(entry["example"] for entry in QUERIES)


def available() -> bool:
    return bool(QUERIES)
