"""Small cross-platform primitives (Windows, Linux, macOS, WSL).

Everything OS-specific lives here or in :mod:`napmem.locking`, so the rest of the
code stays platform-neutral. The differences that matter, and how they are handled:

* **Binary mode.** ``os.open`` on Windows defaults to *text* mode, which would turn
  every ``\\n`` we write into ``\\r\\n`` and change stored bytes (hashes,
  segments). Every ``os.open`` passes :data:`O_BINARY` (0 on POSIX).
* **Create-only publish.** POSIX uses ``os.link`` (fails atomically if the target
  exists); Windows uses ``os.rename``, which refuses to overwrite an existing file
  there (the opposite of POSIX), giving the same guarantee.
* **Atomic replace.** ``os.replace`` can fail transiently on Windows (a virus
  scanner or indexer briefly holds the destination); it is retried.
* **Permissions.** ``chmod`` mode bits (0600/0700) have no effect on Windows, where
  access is governed by the ACLs of the user profile directory ``~/.napmem`` lives
  in. :func:`chmod_private` is a no-op there; nothing relies on the mode for
  correctness.
"""

from __future__ import annotations

import errno
import os
import platform
import re
import sys
import time
from pathlib import Path

IS_WINDOWS = os.name == "nt"
O_BINARY: int = getattr(os, "O_BINARY", 0)

_REPLACE_RETRIES = 20
_REPLACE_DELAY = 0.025

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_WSL_UNSAFE_URL_CHARS = set('&|<>^%"\r\n\t ')


def write_all(fd: int, data: bytes) -> None:
    """Write every byte in ``data`` to raw file descriptor ``fd``."""
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("short write: os.write returned 0")
        written += n


def validate_safe_id(value: str, label: str = "id") -> str:
    """Validate that ``value`` is a single, path-safe identifier (no separators or ``..``)."""
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value) or ".." in value:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def validate_sha256(value: str) -> str:
    """Validate that ``value`` is a lowercase 64-hex-character SHA-256 digest."""
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"invalid sha256 digest: {value!r}")
    return value


def resolve_within(root: Path, rel: str | Path) -> Path:
    """Resolve ``root / rel`` and verify the result stays inside ``root``."""
    root_resolved = root.resolve()
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise ValueError(f"path escapes root {root}: {rel!r}")
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"path escapes root {root}: {rel!r}")
    return target


def chmod_private(path: str | os.PathLike, mode: int) -> None:
    """Best-effort ``chmod``; a no-op on Windows (see module docstring)."""
    if IS_WINDOWS:
        return
    os.chmod(path, mode)


def replace_atomic(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    """``os.replace`` with a short retry for transient Windows sharing violations."""
    attempts = _REPLACE_RETRIES if IS_WINDOWS else 1
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(_REPLACE_DELAY)


def publish_create_only(tmp: Path, target: Path) -> None:
    """Atomically make ``tmp``'s content appear at ``target``; never overwrite.

    Raises :class:`FileExistsError` if ``target`` already exists. ``tmp`` is left in
    place on POSIX (it is a hard link source) and consumed on Windows; callers
    unlink it afterwards either way (``missing_ok``).
    """
    if not IS_WINDOWS:
        os.link(tmp, target)
        return
    # os.rename refuses to overwrite on Windows, so it is create-only. Under load a
    # virus scanner/indexer can make it fail with PermissionError instead: if the
    # target now exists that IS the "someone else won" case; otherwise it is
    # transient and retried (same policy as replace_atomic).
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.rename(tmp, target)
            return
        except FileExistsError:
            raise
        except PermissionError:
            if target.exists():
                raise FileExistsError(errno.EEXIST, "target already exists", str(target)) from None
            if attempt == _REPLACE_RETRIES - 1:
                raise
            time.sleep(_REPLACE_DELAY)


def unlink_quiet(path: str | os.PathLike) -> None:
    """Best-effort delete of a temp file. On Windows a scanner may briefly hold it;
    a leftover temp file is harmless, a crash during cleanup is not."""
    attempts = _REPLACE_RETRIES if IS_WINDOWS else 1
    for attempt in range(attempts):
        try:
            os.unlink(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == attempts - 1:
                return
            time.sleep(_REPLACE_DELAY)


# ── environment description and self-checks (used by `napmem doctor`) ───────


def is_wsl() -> bool:
    """True when running inside WSL (Linux kernel provided by Windows)."""
    if IS_WINDOWS or not sys.platform.startswith("linux"):
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def describe_platform() -> str:
    if IS_WINDOWS:
        return f"Windows (native), Python {platform.python_version()}"
    if sys.platform == "darwin":
        return f"macOS, Python {platform.python_version()}"
    flavor = "Linux (WSL)" if is_wsl() else "Linux (native)"
    return f"{flavor}, Python {platform.python_version()}"


def open_url(url: str) -> bool:
    """Open ``url`` in the user's default browser. Returns True if a launch ran.

    ``webbrowser.open`` often can't reach a browser from WSL or a headless
    server, so this prefers the platform's real opener: WSL hands off to Windows
    (``wslview`` / ``cmd.exe start`` / ``explorer.exe``), macOS uses ``open``,
    Linux ``xdg-open``. Best-effort: returns False if nothing worked (the caller
    still prints the URL for the user to click).
    """
    import shutil
    import subprocess

    def _run(argv: list[str]) -> bool:
        try:
            subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:  # noqa: BLE001
            return False

    if IS_WINDOWS:
        try:
            os.startfile(url)  # type: ignore[attr-defined]  # the native Windows way
            return True
        except Exception:  # noqa: BLE001
            return False
    if is_wsl():
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or any(c in _WSL_UNSAFE_URL_CHARS for c in url):
            return False
        # Prefer wslview (wslu) if installed; else hand the URL to Windows.
        if shutil.which("wslview"):
            return _run(["wslview", url])
        if shutil.which("cmd.exe"):
            # `start "" URL` -- the empty title arg keeps start from treating
            # the URL as a window title. cwd must be a Windows path.
            try:
                subprocess.Popen(["cmd.exe", "/c", "start", "", url],
                                 cwd="/mnt/c/", stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                return True
            except Exception:  # noqa: BLE001
                pass
        if shutil.which("explorer.exe"):
            return _run(["explorer.exe", url])
        return False
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    if shutil.which(opener):
        return _run([opener, url])
    try:
        import webbrowser

        return webbrowser.open(url)
    except Exception:  # noqa: BLE001
        return False


def home_boundary_warning(home: Path, *, wsl: bool | None = None, windows: bool | None = None) -> str | None:
    """A warning if ``home`` sits across the Windows/WSL boundary, else None.

    Verified 2026-11-17: a lock held by a native Windows process is invisible to a
    WSL process on the same file (and vice versa), so two napmem processes -- one
    on each side -- sharing one home would not exclude each other and could
    interleave writes. Each OS environment needs its own ``NAPMEM_HOME``; move data
    between them with ``napmem sync``.
    """
    wsl = is_wsl() if wsl is None else wsl
    windows = IS_WINDOWS if windows is None else windows
    text = str(home).replace("\\", "/")
    if wsl and re.match(r"^/mnt/[a-zA-Z]/", text):
        return (
            f"NAPMEM_HOME ({home}) is on a Windows drive. A native-Windows napmem and this WSL napmem "
            "would NOT lock each other there. Use a separate home per environment "
            "(e.g. ~/.napmem inside WSL) and move data between them with `napmem sync`."
        )
    if windows and re.match(r"^//(wsl\$|wsl\.localhost)/", text, re.I):
        return (
            f"NAPMEM_HOME ({home}) is inside WSL's filesystem. A WSL napmem and this native-Windows "
            "napmem would NOT lock each other there. Use a separate home per environment "
            "and move data between them with `napmem sync`."
        )
    return None


def check_locking(home: Path) -> tuple[bool, str]:
    """Self-test the OS lock on this filesystem: take it, see it held, release it."""
    from napmem.locking import hold_exclusive, is_held_elsewhere

    probe = home / f".lockcheck-{os.getpid()}"
    try:
        held = hold_exclusive(probe)
        if held is None:
            return False, "could not take a lock"
        try:
            if not is_held_elsewhere(probe):
                return False, "a held lock was not visible to a second handle (locking unreliable here)"
        finally:
            held.release()
        if is_held_elsewhere(probe):
            return False, "lock was not released"
        return True, "ok"
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        probe.unlink(missing_ok=True)


def check_fts5() -> tuple[bool, str]:
    """Is SQLite's FTS5 (needed by the memory search index) available?"""
    import sqlite3

    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(a, tokenize = 'porter unicode61')")
        conn.close()
        return True, f"ok (SQLite {sqlite3.sqlite_version})"
    except sqlite3.Error as exc:
        return False, f"unavailable: {exc}"


def configure_stdio() -> None:
    """Make printing never crash the CLI, whatever the console/redirect encoding.

    On Windows, redirected stdout/stderr (a pipe or file) default to the locale
    code page (cp1252), which cannot encode e.g. CJK text or check marks that
    routinely appear in captured conversations -- ``napmem memory search`` would
    exit with ``UnicodeEncodeError``. Redirected Windows output is switched to
    UTF-8; every stream gets ``errors="replace"`` so a character that still cannot
    be encoded is shown as ``?`` instead of aborting the command. A real console
    on Windows already renders Unicode and keeps its encoding.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:  # e.g. a test runner's replacement stream
            continue
        try:
            if IS_WINDOWS and not stream.isatty():
                reconfigure(encoding="utf-8", errors="replace")
            else:
                reconfigure(errors="replace")
        except (ValueError, OSError):
            pass


def read_text_shared(path: Path, encoding: str = "utf-8") -> str:
    """``Path.read_text`` for files other processes may rewrite while we read.

    On Windows, opening a file at the instant another process renames it into place
    (or while a virus scanner holds it) raises a transient ``PermissionError`` that
    does not mean "no access". Observed in a multi-process first-run test on native
    Windows. Retried briefly there; elsewhere this is a plain read. A persistent
    error is raised unchanged.
    """
    attempts = _REPLACE_RETRIES * 2 if IS_WINDOWS else 1
    for attempt in range(attempts):
        try:
            return path.read_text(encoding=encoding)
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(_REPLACE_DELAY)
    raise AssertionError("unreachable")
