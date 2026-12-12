"""
agent_files.py - natural language friendly file and folder operations.

The agent receives file requests as plain text ("the newest PDF in Downloads",
"move these screenshots to a folder called Photos"). This module turns that into
real filesystem work, and it is deliberately free of any per-command special
cases: everything is driven by arguments, not by matching user sentences.

Used by agent_step28.py for the Phase 2 file action set:
    listing, pattern search, newest/oldest lookup, text search inside files
    folder creation, recursive copy/move, safe delete, unique paths
    path expansion and completion for ~, %VAR% and relative fragments
"""

import datetime
import fnmatch
import os
import re
import shutil
import time

SPECIAL_FOLDERS = {
    "desktop": "Desktop",
    "documents": "Documents",
    "downloads": "Downloads",
    "pictures": "Pictures",
    "music": "Music",
    "videos": "Videos",
}

MAX_RESULTS = 200


# ============================================================
# PATH RESOLUTION
# ============================================================

def user_home():
    return os.path.expanduser("~")


def special_folder(name):
    """Absolute path of a Windows special folder, or None."""
    key = str(name).strip().lower()
    if not key:
        return None

    if key in SPECIAL_FOLDERS:
        candidate = os.path.join(user_home(), SPECIAL_FOLDERS[key])
        return candidate if os.path.isdir(candidate) else candidate

    # "my downloads folder", "the videos folder", "downloads folder"
    for token, folder in SPECIAL_FOLDERS.items():
        if re.search(rf"\b{re.escape(token)}s?\b", key):
            return os.path.join(user_home(), folder)

    return None


def expand_path(path):
    """
    Turn loosely written text into an absolute path when possible.

    Handles ~, %VAR%, quoted paths, forward slashes, and a bare folder name
    such as "Downloads" or "my documents folder".
    """
    if path is None:
        return None

    text = str(path).strip().strip('"').strip("'")
    if not text:
        return None

    text = text.replace("/", os.sep)

    if text.startswith("~"):
        text = os.path.expanduser(text)

    if re.match(r"^[A-Za-z]:\\", text) or text.startswith("\\\\"):
        return os.path.abspath(text)

    special = special_folder(text)
    if special:
        return os.path.abspath(special)

    return os.path.abspath(os.path.join(user_home(), text))


def unique_path(path):
    """A path that does not exist yet: 'report.txt' -> 'report (2).txt'."""
    path = str(path)
    if not os.path.exists(path):
        return path

    base, extension = os.path.splitext(path)
    counter = 1
    while True:
        candidate = f"{base} ({counter}){extension}"
        if not os.path.exists(candidate):
            return candidate
        counter += 1


# ============================================================
# LISTING AND SEARCH
# ============================================================

def describe_entry(path):
    try:
        info = os.stat(path)
    except OSError:
        return None

    return {
        "path": path,
        "name": os.path.basename(path),
        "is_dir": os.path.isdir(path),
        "size": info.st_size,
        "modified": info.st_mtime,
        "modified_text": datetime.datetime.fromtimestamp(
            info.st_mtime).strftime("%Y-%m-%d %H:%M"),
        "extension": os.path.splitext(path)[1].lower(),
    }


def list_directory(path, pattern=None, newest_first=True, include_dirs=True,
                   limit=MAX_RESULTS):
    """Directory entries, newest first by default, optionally filtered by glob."""
    path = expand_path(path)
    if not path or not os.path.isdir(path):
        return []

    entries = []
    try:
        names = os.listdir(path)
    except OSError:
        return []

    for name in names:
        if not include_dirs and os.path.isdir(os.path.join(path, name)):
            continue
        if pattern and not fnmatch.fnmatch(name.lower(), str(pattern).lower()):
            continue
        entry = describe_entry(os.path.join(path, name))
        if entry:
            entries.append(entry)

    entries.sort(key=lambda item: item["modified"], reverse=bool(newest_first))
    return entries[:limit]


def find_files(root, pattern="*", recursive=True, newest_first=True,
               limit=MAX_RESULTS):
    """Files matching a glob under root. '*.pdf' finds every PDF."""
    root = expand_path(root)
    if not root or not os.path.isdir(root):
        return []

    results = []
    if recursive:
        for current, directories, files in os.walk(root):
            directories[:] = [d for d in directories
                               if not d.startswith("$") and d.lower() != "appdata"]
            for name in files:
                if fnmatch.fnmatch(name.lower(), str(pattern).lower()):
                    entry = describe_entry(os.path.join(current, name))
                    if entry:
                        results.append(entry)
            if len(results) >= limit * 4:
                break
    else:
        results = list_directory(root, pattern, newest_first, include_dirs=False,
                                 limit=limit * 4)

    results.sort(key=lambda item: item["modified"], reverse=bool(newest_first))
    return results[:limit]


def newest_file(root, pattern="*", recursive=False):
    matches = find_files(root, pattern, recursive, newest_first=True, limit=1)
    return matches[0] if matches else None


def oldest_file(root, pattern="*", recursive=False):
    matches = find_files(root, pattern, recursive, newest_first=False, limit=1)
    return matches[0] if matches else None


def search_text_in_files(root, needle, extensions=None, max_hits=50,
                         max_file_bytes=5 * 1024 * 1024):
    """
    Find files whose text content contains a word, for example 'invoice'.
    Binary and very large files are skipped instead of being decoded.
    """
    root = expand_path(root)
    if not root or not os.path.isdir(root) or not needle:
        return []

    if isinstance(extensions, str):
        extensions = [extensions]
    wanted = {ext.lower() if ext.startswith(".") else f".{ext.lower()}"
               for ext in (extensions or [])}
    if not wanted:
        wanted = {".txt", ".md", ".csv", ".json", ".log", ".py", ".html", ".htm",
                  ".xml", ".ini", ".cfg", ".yaml", ".yml", ".rtf"}

    hits = []
    needle_lower = str(needle).lower()

    for current, directories, files in os.walk(root):
        directories[:] = [d for d in directories
                          if not d.startswith("$") and d.lower() != "appdata"]
        for name in files:
            path = os.path.join(current, name)
            if wanted and os.path.splitext(name)[1].lower() not in wanted:
                continue
            try:
                if os.path.getsize(path) > max_file_bytes:
                    continue
                with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                    for number, line in enumerate(handle, start=1):
                        if needle_lower in line.lower():
                            entry = describe_entry(path)
                            entry["line"] = number
                            entry["excerpt"] = line.strip()[:160]
                            hits.append(entry)
                            break
            except OSError:
                continue
            if len(hits) >= max_hits:
                return hits

    return hits


def find_by_name_anywhere(filename, limit=20):
    """Search the user's usual folders for a file name fragment."""
    filename = str(filename).strip().strip('"')
    if not filename:
        return []

    roots = [user_home()] + [
        os.path.join(user_home(), folder) for folder in SPECIAL_FOLDERS.values()
    ]
    seen = set()
    results = []

    for root in roots:
        if not os.path.isdir(root):
            continue
        try:
            for current, directories, files in os.walk(root):
                directories[:] = [d for d in directories
                                  if not d.startswith("$")
                                  and d.lower() not in ("appdata", "node_modules",
                                                        ".git", ".venv")]
                for name in files:
                    if filename.lower() in name.lower():
                        path = os.path.join(current, name)
                        if path in seen:
                            continue
                        seen.add(path)
                        entry = describe_entry(path)
                        if entry:
                            results.append(entry)
                        if len(results) >= limit:
                            return results
        except OSError:
            continue

    return results


# ============================================================
# MUTATIONS
# ============================================================

def ensure_folder(path):
    """Create a folder (and parents) if it is not there yet."""
    path = expand_path(path)
    if not path:
        return False
    try:
        os.makedirs(path, exist_ok=True)
        return os.path.isdir(path)
    except OSError:
        return False


def create_file(path):
    """
    Create an empty file, and any missing parent folders.

    The file is opened in exclusive mode, so an existing file is never
    truncated.
    """
    path = expand_path(path)
    if not path:
        return False
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "x", encoding="utf-8"):
            pass
        return os.path.isfile(path)
    except FileExistsError:
        return False
    except OSError:
        return False


def rename_path(old_path, new_path):
    """Rename a file or folder, refusing to overwrite an existing target."""
    old_path = expand_path(old_path)
    new_path = expand_path(new_path)
    if not old_path or not new_path:
        return False
    if not os.path.exists(old_path) or os.path.exists(new_path):
        return False
    try:
        os.rename(old_path, new_path)
        return os.path.exists(new_path) and not os.path.exists(old_path)
    except OSError:
        return False


def copy_path(source, destination):
    """Copy a file or folder to an exact destination, never overwriting it."""
    source = expand_path(source)
    destination = expand_path(destination)
    if not source or not destination:
        return False
    if not os.path.exists(source) or os.path.exists(destination):
        return False
    try:
        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
        return os.path.exists(destination)
    except (OSError, shutil.Error):
        return False


def move_path(source, destination):
    """Move a file or folder to an exact destination, never overwriting it."""
    source = expand_path(source)
    destination = expand_path(destination)
    if not source or not destination:
        return False
    if not os.path.exists(source) or os.path.exists(destination):
        return False
    try:
        shutil.move(source, destination)
        return os.path.exists(destination) and not os.path.exists(source)
    except (OSError, shutil.Error):
        return False


PERMANENT_DELETE = os.environ.get(
    "QWEN_AGENT_PERMANENT_DELETE", "0").strip().lower() in (
        "1", "on", "true", "yes")


def delete_path(path, permanent=None):
    """
    Delete a file or a whole folder.

    The default is the Recycle Bin: a spoken command is easy to mishear and a
    permanent erase cannot be undone. `permanent=None` reads
    QWEN_AGENT_PERMANENT_DELETE, which is the deliberate unsafe override.
    A failed Recycle Bin operation is reported as a failure; it is never
    silently retried as a permanent delete.
    """
    if permanent is None:
        permanent = PERMANENT_DELETE
    path = expand_path(path)
    if not path or not os.path.exists(path):
        return False

    if not permanent:
        recycled = _recycle(path)
        if recycled:
            _remember_deleted(path)
        return recycled

    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
        return True
    except OSError:
        return False


def _recycle(path):
    """Send a file to the Recycle Bin using the shell file operation API."""
    try:
        import ctypes
        from ctypes import wintypes

        shell = ctypes.WinDLL("shell32", use_last_error=True)
        FO_DELETE = 0x0003
        FOF_ALLOWUNDO = 0x0040
        FOF_NOCONFIRMATION = 0x0010
        FOF_SILENT = 0x0004
        FOF_NOERRORUI = 0x0400

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [
                ("hwnd", wintypes.HWND),
                ("wFunc", wintypes.UINT),
                ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR),
                ("fFlags", ctypes.c_uint16),
                ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", ctypes.c_void_p),
                ("lpszProgressTitle", wintypes.LPCWSTR),
            ]

        operation = SHFILEOPSTRUCTW()
        operation.wFunc = FO_DELETE
        operation.pFrom = os.path.abspath(path) + "\0\0"
        operation.fFlags = (FOF_ALLOWUNDO | FOF_NOCONFIRMATION
                            | FOF_SILENT | FOF_NOERRORUI)
        result = shell.SHFileOperationW(ctypes.byref(operation))
        return result == 0 and not operation.fAnyOperationsAborted
    except Exception:
        return False


# ---- undo ------------------------------------------------------------------
# The Recycle Bin is reversible, so the agent remembers the last item it put
# there and can put it back. One item is enough: "undo the delete" is about the
# mistake just made, not a history.

_last_deleted = {"path": "", "at": 0.0}


def _remember_deleted(path):
    _last_deleted["path"] = os.path.abspath(path)
    _last_deleted["at"] = time.time()


def last_deleted_path():
    """The path of the last recycled item, or "" if there is none."""
    return _last_deleted["path"]


def _recycle_bin_folder():
    """The Recycle Bin as a Shell folder, for restoring an item."""
    import win32com.client
    return win32com.client.Dispatch("Shell.Application").NameSpace(10)


def restore_last_deleted():
    """
    Restore the last item this agent put in the Recycle Bin.

    Returns (ok, spoken_reason). The item is matched by name and confirmed by
    the file reappearing at its original path, so a same-named file elsewhere
    in the bin is never silently restored in its place.
    """
    path = _last_deleted["path"]
    if not path:
        return False, "Nothing has been deleted in this session."
    name = os.path.basename(path.rstrip("\\/"))
    if os.path.exists(path):
        _last_deleted["path"] = ""
        return True, f"{path} is already back."

    try:
        folder = _recycle_bin_folder()
        items = list(folder.Items()) if folder is not None else []
    except Exception as error:
        return False, f"The Recycle Bin could not be read: {error}"

    for item in items:
        try:
            if str(item.Name).lower() != name.lower():
                continue
            for verb in item.Verbs():
                label = str(getattr(verb, "Name", "") or "")
                label = label.replace("&", "").strip().lower()
                if "restore" not in label and "undelete" not in label:
                    continue
                verb.DoIt()
                time.sleep(0.5)
                if os.path.exists(path):
                    _last_deleted["path"] = ""
                    return True, f"Restored {path}."
                break
        except Exception:
            continue
    return False, f"I could not find {name} in the Recycle Bin."


def copy_into(source, destination_folder, new_name=None, overwrite=False):
    """Copy a file (or folder) into a folder, optionally renaming it."""
    source = expand_path(source)
    destination_folder = expand_path(destination_folder)
    if not source or not os.path.exists(source):
        return None
    if not destination_folder or not os.path.isdir(destination_folder):
        return None

    target = os.path.join(
        destination_folder,
        new_name or os.path.basename(source.rstrip("\\/"))
    )
    if os.path.exists(target):
        if not overwrite:
            target = unique_path(target)
    try:
        if os.path.isdir(source):
            shutil.copytree(source, target, dirs_exist_ok=overwrite)
        else:
            shutil.copy2(source, target)
        return target
    except (OSError, shutil.Error):
        return None


def move_into(source, destination_folder, new_name=None, overwrite=False):
    """Move a file (or folder) into a folder, optionally renaming it."""
    source = expand_path(source)
    destination_folder = expand_path(destination_folder)
    if not source or not os.path.exists(source):
        return None
    if not destination_folder or not os.path.isdir(destination_folder):
        return None

    target = os.path.join(
        destination_folder,
        new_name or os.path.basename(source.rstrip("\\/"))
    )
    if os.path.exists(target) and not overwrite:
        target = unique_path(target)
    try:
        shutil.move(source, target)
        return target
    except (OSError, shutil.Error):
        return None


# ============================================================
# REPORTING
# ============================================================

def human_size(size):
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def summarize(path):
    """A short text summary of a file or folder, for logging and prompting."""
    path = expand_path(path)
    entry = describe_entry(path) if path else None
    if entry is None:
        return f"{path} does not exist"

    if entry["is_dir"]:
        try:
            children = os.listdir(path)
        except OSError:
            children = []
        return (f"folder {path} with {len(children)} item(s), "
                f"modified {entry['modified_text']}")
    return (f"file {path}, {human_size(entry['size'])}, "
            f"modified {entry['modified_text']}")


# ============================================================
# SPOKEN REFERENCES  ("does report.pdf exist", "file downloads me hai kya")
# ============================================================
# A voice command names a file loosely: a bare name, a known folder, or a
# full path with quotes around it. These helpers turn that into either one
# exact path or a bounded search, never an unbounded walk of the drive.

USER_FOLDERS = (
    ("desktop", "Desktop"),
    ("downloads", "Downloads"),
    ("documents", "Documents"),
    ("pictures", "Pictures"),
    ("music", "Music"),
    ("videos", "Videos"),
)


def user_folder(name):
    """Absolute path of a known user folder, or "" when it does not exist."""
    wanted = str(name or "").strip().lower()
    home = os.path.expanduser("~")
    for key, folder in USER_FOLDERS:
        if wanted in (key, folder.lower()):
            path = os.path.join(home, folder)
            return path if os.path.isdir(path) else ""
    return ""


def default_search_roots():
    """The folders a bare file name is looked for in, in priority order."""
    roots = []
    for key in ("desktop", "downloads", "documents"):
        path = user_folder(key)
        if path:
            roots.append(path)
    return roots


_REFERENCE_FILLER = re.compile(
    r"(?i)^\s*(?:the\s+)?(?:file|folder|directory|path)\s+"
    r"(?:named|called|naam\s+ka)?\s*")


def resolve_file_reference(text):
    """
    Turn a spoken reference into an exact path or a search request.

    Returns {"path": exact existing path or "", "name": basename to search,
    "roots": folders to search}. The path is preferred: when the user gave a
    real path nothing is searched.
    """
    raw = str(text or "").strip()
    raw = raw.strip().strip("\"'")
    raw = _REFERENCE_FILLER.sub("", raw).strip().strip("\"'")
    raw = " ".join(raw.split())

    # Spoken questions wrap the name in verbs and question words: "does
    # report.pdf exist", "find report.pdf", "report.pdf hai kya". Strip them
    # until the reference stops changing, so the name that is searched for is
    # the name the user said.
    for _round in range(4):
        cleaned = re.sub(
            r"(?i)^\s*(?:please\s+)?(?:does|do|is|are)\s+(?:there\s+)?"
            r"(?:a|an|the)?\s*", " ", raw)
        cleaned = re.sub(
            r"(?i)^\s*(?:find|locate|search(?:\s+for)?|kya|ye|yeh|is|"
            r"dhoond\w*|khoj\w*)\s+", " ", cleaned)
        cleaned = re.sub(
            r"(?i)\s*\b(?:exist|exists|present|maujood|hai|hain|kya|"
            r"milta|milega|kahan|kaha)\b\s*[?.!]*\s*$", " ", cleaned)
        cleaned = _REFERENCE_FILLER.sub("", cleaned).strip().strip("\"'")
        cleaned = " ".join(cleaned.split())
        if not cleaned or cleaned == raw:
            break
        raw = cleaned

    if not raw:
        return {"path": "", "name": "", "roots": []}

    roots = []
    # "downloads me report.pdf" names the folder to search, not the file.
    for key, _folder in USER_FOLDERS:
        if re.search(rf"\b{re.escape(key)}\b", raw, re.IGNORECASE):
            folder = user_folder(key)
            if folder:
                roots.append(folder)
            raw = re.sub(rf"\b{re.escape(key)}\b", " ", raw, count=1,
                         flags=re.IGNORECASE)
    raw = " ".join(raw.split()).strip(" \"'")
    raw = re.sub(r"(?i)^\s*(?:me|mein|in|inside|ke\s+andar)\s+", "", raw)
    raw = re.sub(r"(?i)\s+(?:me|mein|in|inside|ke\s+andar|par)\s*$", "", raw)
    raw = raw.strip()
    if not raw:
        return {"path": "", "name": "", "roots": roots or default_search_roots()}

    candidate = os.path.expandvars(os.path.expanduser(raw.strip("\"'")))
    try:
        if os.path.exists(candidate):
            return {"path": os.path.abspath(candidate),
                    "name": os.path.basename(candidate.rstrip("\\/")) or candidate,
                    "roots": []}
    except OSError:
        pass

    name = raw
    if os.sep in raw or "/" in raw:
        parent, basename = os.path.split(candidate)
        name = basename or raw
        try:
            if parent and os.path.isdir(os.path.expanduser(parent)):
                roots.insert(0, os.path.abspath(os.path.expanduser(parent)))
        except OSError:
            pass

    return {"path": "", "name": name.strip(),
            "roots": roots or default_search_roots()}


_SKIPPED_SEARCH_DIRS = {"appdata", "node_modules", "__pycache__", ".git",
                        "windows", "program files", "program files (x86)"}


def find_named(name, roots=None, max_results=5, max_seconds=2.0, max_depth=4):
    """
    Bounded, case-insensitive search for a file or folder name.

    Bounded on purpose: a path, a time budget, a depth and a result count, so
    "find report" can never freeze the assistant on a large drive. Exact name
    matches are returned before partial ones.
    """
    needle = str(name or "").strip().strip("\"'").lower()
    if not needle:
        return []
    roots = roots or default_search_roots()
    deadline = time.monotonic() + max(0.1, float(max_seconds))
    exact, partial = [], []

    for root in roots:
        try:
            root = os.path.abspath(os.path.expanduser(root))
        except (OSError, TypeError):
            continue
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip("\\/").count(os.sep)
        for current, dirs, files in os.walk(root):
            if time.monotonic() > deadline:
                return (exact + partial)[:max_results]
            if current.count(os.sep) - base_depth >= max_depth:
                dirs[:] = []
            dirs[:] = [d for d in dirs if not d.startswith(".")
                       and d.lower() not in _SKIPPED_SEARCH_DIRS]
            for entry in dirs + files:
                lowered = entry.lower()
                if lowered == needle:
                    exact.append(os.path.join(current, entry))
                elif needle in lowered:
                    partial.append(os.path.join(current, entry))
                if len(exact) + len(partial) >= max_results * 4:
                    return (exact + partial)[:max_results]
    return (exact + partial)[:max_results]


# ============================================================
# AGENT ACTION HANDLERS
# ============================================================

def _describe_entries(entries, heading, limit=25):
    if not entries:
        return f"{heading}: nothing matched"
    lines = [f"{index}. {item['name']} - {item['modified_text']}"
             for index, item in enumerate(entries[:limit], start=1)]
    if len(entries) > limit:
        lines.append(f"... and {len(entries) - limit} more")
    return f"{heading} ({len(entries)} found):\n" + "\n".join(lines)


def _truthy(value):
    return str(value).strip().lower() in ("1", "yes", "true", "y", "on")


def handle_list_folder(path=None, pattern=None, sort=None, **_):
    folder = expand_path(path)
    if not folder or not os.path.isdir(folder):
        return f"folder '{path}' was not found"

    order = str(sort or "newest").lower()
    entries = list_directory(
        folder, pattern or None,
        newest_first=not order.startswith("old"),
    )
    heading = f"contents of {folder}"
    if pattern:
        heading += f" matching {pattern}"
    return _describe_entries(entries, heading)


def handle_find_files(path=None, pattern=None, recursive=None, **_):
    root = expand_path(path)
    if not root or not os.path.isdir(root):
        return f"folder '{path}' was not found"
    entries = find_files(root, pattern or "*", _truthy(recursive if recursive is not None else True))
    return _describe_entries(entries, f"files under {root} matching {pattern or '*'}")


def handle_newest_file(path=None, pattern=None, recursive=None, **_):
    root = expand_path(path)
    if not root or not os.path.isdir(root):
        return f"folder '{path}' was not found"
    entry = newest_file(root, pattern or "*",
                        _truthy(recursive if recursive is not None else False))
    if entry is None:
        return f"no file matching {pattern or '*'} was found in {root}"
    return (f"newest match: {entry['path']} "
            f"({human_size(entry['size'])}, {entry['modified_text']})")


def handle_oldest_file(path=None, pattern=None, recursive=None, **_):
    root = expand_path(path)
    if not root or not os.path.isdir(root):
        return f"folder '{path}' was not found"
    entry = oldest_file(root, pattern or "*",
                        _truthy(recursive if recursive is not None else False))
    if entry is None:
        return f"no file matching {pattern or '*'} was found in {root}"
    return (f"oldest match: {entry['path']} "
            f"({human_size(entry['size'])}, {entry['modified_text']})")


def handle_search_file_content(path=None, query=None, extensions=None, **_):
    root = expand_path(path)
    if not root or not os.path.isdir(root):
        return f"folder '{path}' was not found"
    if not query:
        return "no search word was given"

    wanted = [item.strip() for item in str(extensions or "").split(",") if item.strip()]
    hits = search_text_in_files(root, query, wanted or None)
    if not hits:
        return f"no file under {root} contains '{query}'"

    lines = [f"{index}. {item['path']} line {item['line']}: {item['excerpt']}"
             for index, item in enumerate(hits[:20], start=1)]
    return (f"{len(hits)} file(s) under {root} contain '{query}':\n"
            + "\n".join(lines))


def handle_find_file_by_name(name=None, **_):
    if not name:
        return "no file name was given"
    matches = find_by_name_anywhere(name)
    if not matches:
        return f"no file with '{name}' in its name was found"
    return _describe_entries(matches, f"files matching '{name}'")


def handle_file_info(path=None, **_):
    return summarize(path)


def handle_create_folder(path=None, **_):
    return ensure_folder(path)


def handle_delete_path(path=None, **_):
    return delete_path(path)


def handle_restore_deleted(**_):
    ok, reason = restore_last_deleted()
    print(reason)
    return ok


def handle_copy_to_folder(source=None, destination=None, new_name=None, **_):
    result = copy_into(source, destination, new_name)
    return f"copied to {result}" if result else "the copy did not happen"


def handle_move_to_folder(source=None, destination=None, new_name=None, **_):
    result = move_into(source, destination, new_name)
    return f"moved to {result}" if result else "the move did not happen"


def register(register_spec, register_handler):
    """Publish this module's actions to the agent's action registry."""
    register_spec({
        "name": "LIST_FOLDER",
        "params": (("PATH", "path"), ("PATTERN", "str"), ("SORT", "str")),
        "optional": ("PATTERN", "SORT"),
        "example": r"PATH: C:\Users\LENOVO\Downloads PATTERN: *.pdf SORT: newest",
        "verify": False, "expects_change": False,
        "expect": "The folder contents are reported back to the agent.",
    })
    register_handler("LIST_FOLDER", handle_list_folder, info=True)

    register_spec({
        "name": "FIND_FILES",
        "params": (("PATH", "path"), ("PATTERN", "str"), ("RECURSIVE", "bool")),
        "optional": ("PATTERN", "RECURSIVE"),
        "example": r"PATH: C:\Users\LENOVO\Documents PATTERN: *.docx RECURSIVE: yes",
        "verify": False, "expects_change": False,
        "expect": "The matching files are reported back to the agent.",
    })
    register_handler("FIND_FILES", handle_find_files, info=True)

    register_spec({
        "name": "NEWEST_FILE",
        "params": (("PATH", "path"), ("PATTERN", "str"), ("RECURSIVE", "bool")),
        "optional": ("PATTERN", "RECURSIVE"),
        "example": r"PATH: C:\Users\LENOVO\Downloads PATTERN: *.pdf RECURSIVE: no",
        "verify": False, "expects_change": False,
        "expect": "The newest matching file is reported back to the agent.",
    })
    register_handler("NEWEST_FILE", handle_newest_file, info=True)

    register_spec({
        "name": "OLDEST_FILE",
        "params": (("PATH", "path"), ("PATTERN", "str"), ("RECURSIVE", "bool")),
        "optional": ("PATTERN", "RECURSIVE"),
        "example": r"PATH: C:\Users\LENOVO\Pictures PATTERN: *.jpg RECURSIVE: no",
        "verify": False, "expects_change": False,
        "expect": "The oldest matching file is reported back to the agent.",
    })
    register_handler("OLDEST_FILE", handle_oldest_file, info=True)

    register_spec({
        "name": "SEARCH_FILE_CONTENT",
        "params": (("PATH", "path"), ("QUERY", "text"), ("EXTENSIONS", "str")),
        "optional": ("EXTENSIONS",),
        "example": r"PATH: C:\Users\LENOVO\Documents QUERY: invoice EXTENSIONS: pdf,docx",
        "verify": False, "expects_change": False,
        "expect": "The files containing the search word are reported back.",
    })
    register_handler("SEARCH_FILE_CONTENT", handle_search_file_content, info=True)

    register_spec({
        "name": "FIND_FILE_BY_NAME",
        "params": (("NAME", "text"),), "example": "NAME: report",
        "verify": False, "expects_change": False,
        "expect": "Files whose name contains the given text are reported back.",
    })
    register_handler("FIND_FILE_BY_NAME", handle_find_file_by_name, info=True)

    register_spec({
        "name": "FILE_INFO",
        "params": (("PATH", "path"),), "example": r"PATH: C:\Users\LENOVO\notes.txt",
        "verify": False, "expects_change": False,
        "expect": "The file details are reported back to the agent.",
    })
    register_handler("FILE_INFO", handle_file_info, info=True)

    register_spec({
        "name": "CREATE_FOLDER",
        "params": (("PATH", "path"),), "example": r"PATH: C:\Users\LENOVO\Projects",
        "sensitive": True,
        "expect": "The folder {PATH} should now exist.",
    })
    register_handler("CREATE_FOLDER", handle_create_folder)

    register_spec({
        "name": "DELETE_PATH",
        "params": (("PATH", "path"),), "example": r"PATH: C:\Users\LENOVO\old.txt",
        "sensitive": True,
        "expect": "{PATH} should no longer exist (it is moved to the Recycle "
                  "Bin by default, not erased).",
    })
    register_handler("DELETE_PATH", handle_delete_path)

    register_spec({
        "name": "RESTORE_DELETED", "example": "", "params": (),
        "expect": "The last item this agent moved to the Recycle Bin is back "
                  "at its original path.",
    })
    register_handler("RESTORE_DELETED", handle_restore_deleted)

    register_spec({
        "name": "COPY_TO_FOLDER",
        "params": (("SOURCE", "path"), ("DESTINATION", "path"), ("NEW_NAME", "str")),
        "optional": ("NEW_NAME",),
        "example": r"SOURCE: C:\Users\LENOVO\a.txt DESTINATION: C:\Users\LENOVO\Projects",
        "sensitive": True,
        "expect": "A copy of the source file should now be in {DESTINATION}.",
    })
    register_handler("COPY_TO_FOLDER", handle_copy_to_folder, info=True)

    register_spec({
        "name": "MOVE_TO_FOLDER",
        "params": (("SOURCE", "path"), ("DESTINATION", "path"), ("NEW_NAME", "str")),
        "optional": ("NEW_NAME",),
        "example": r"SOURCE: C:\Users\LENOVO\a.txt DESTINATION: C:\Users\LENOVO\Projects",
        "sensitive": True,
        "expect": "The source file should now be in {DESTINATION} and gone from "
                  "its old place.",
    })
    register_handler("MOVE_TO_FOLDER", handle_move_to_folder, info=True)
