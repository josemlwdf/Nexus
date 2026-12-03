"""Shared workspace, MCP, and subprocess support."""

from __future__ import annotations
import contextlib
import contextvars
import fnmatch
import os
import re
import shlex
import subprocess
import sys
import time
import threading
import types
import signal
from collections.abc import Iterator
from pathlib import Path

# Holds a routed timeout (ms) set by invoke_tool's optional ``timeout`` parameter.
# Tools that call run_process without an explicit timeout_ms use this as a fallback.
_routed_timeout_ms: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "_routed_timeout_ms", default=None
)

# The active workspace root is context-local so concurrent jobs (and their
# in-process tasks/threads) cannot see another job's workspace. Every internal
# read must go through get_root(); support.ROOT is kept only as a backward
# compatible view (see the module subclass at the bottom of this file).
_root_var: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "nexus_workspace_root", default=None
)


def get_root() -> Path:
    """Return the active workspace root for the current context."""
    value = _root_var.get()
    if value is None:
        return Path(os.environ.get("PWD") or ".").resolve()
    return value


def set_root(root: str | Path) -> Path:
    """Bind the workspace root for the current context and return it resolved."""
    p = Path(root).expanduser().resolve()
    _root_var.set(p)
    return p


@contextlib.contextmanager
def root_scope(root: str | Path) -> Iterator[Path]:
    """Temporarily bind the workspace root for the current context.

    Restores the previous context-local root on exit, so nested scopes (e.g. a
    subagent invoked from within a job) cannot leak their root outward.
    """
    token = _root_var.set(Path(root).expanduser().resolve())
    try:
        yield get_root()
    finally:
        _root_var.reset(token)


WORKING_DIRECTORY = ""
SHELL = os.environ.get("SHELL") or ("powershell.exe" if os.name == "nt" else "/bin/sh")
SESSION_ID: str | None = None
MAX_READ_BYTES = 256 * 1024
MAX_OUTPUT_BYTES = 4_000
DEFAULT_TIMEOUT_MS = 30_000
# Generated/build/cache directories skipped by default in workspace scans.
GENERATED_DIRS = frozenset(
    {
        "node_modules",
        "__pycache__",
        "dist",
        "build",
        ".venv",
        "venv",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "coverage",
        ".next",
        "target",
        "out",
        ".tox",
        "htmlcov",
    }
)
# Maximum seconds a tool handler subprocess is allowed to run.
# This constant documents the intended deadline for future worker-subprocess
# isolation; see lib/core/_worker.py for the run_in_worker implementation.
WORKER_DEADLINE_SECONDS = 30.0
# Resolved state directories, keyed by (workspace root, session id). Keying the
# cache prevents one job's state directory from being reused by another
# workspace's tools; a single dict keeps lookups atomic across threads.
_STATE_DIRS: dict[tuple[Path, str | None], Path] = {}
# Backward-compatible view of the most recently resolved state directory.
STATE_DIR: Path | None = None

def setup_required(
    *,
    missing_requirements: list[str],
    remediation_commands: list[str],
    documentation_url: str,
    message: str,
    error_code: str = "setup_required",
) -> dict:
    """Return the shared, machine-readable response for an unavailable optional tool."""
    return {
        "supported": False,
        "status": "setup_required",
        "error_code": error_code,
        "message": message,
        "missing_requirements": missing_requirements,
        "remediation_commands": remediation_commands,
        "documentation_url": documentation_url,
    }

def get_state_dir(root: Path | None = None) -> Path:
    """Return the active state directory."""
    workspace_root = Path(root or get_root()).expanduser().resolve()
    cached = _STATE_DIRS.get((workspace_root, SESSION_ID))
    if cached is not None and cached.is_dir():
        return cached
    return ensure_state_dir(root)

def ensure_state_dir(root: Path | None = None) -> Path:
    """Ensure the per-workspace state directory exists.

    When SESSION_ID is configured the directory is .nexus/sessions/<id>/
    inside the workspace, keeping all session state co-located with nexus
    session data. Falls back to .nexus/state/ for non-session contexts (e.g.
    the code-index worker).

    The cache is keyed by (workspace root, session id), so a concurrent job's
    state directory can never be handed to a different workspace.
    """
    global STATE_DIR
    workspace_root = Path(root or get_root()).expanduser().resolve()
    key = (workspace_root, SESSION_ID)

    cached = _STATE_DIRS.get(key)
    if cached is not None and cached.is_dir():
        try:
            probe = cached / ".probe_write"
            probe.touch()
            probe.unlink(missing_ok=True)
            return cached
        except (PermissionError, OSError):
            _STATE_DIRS.pop(key, None)

    if SESSION_ID:
        primary = workspace_root / ".nexus" / "sessions" / SESSION_ID
    else:
        primary = workspace_root / ".nexus" / "state"

    primary.mkdir(parents=True, exist_ok=True)
    probe = primary / ".probe_write"
    probe.touch()
    probe.unlink(missing_ok=True)
    _STATE_DIRS[key] = primary
    STATE_DIR = primary
    return primary

def configure(root: str, shell: str | None = None, session_id: str | None = None) -> None:
    """Bind the workspace root for the current context.

    The state-directory cache is keyed per workspace, so it is left intact:
    clearing it here would let one job invalidate another job's cached state.
    """
    global WORKING_DIRECTORY, SHELL, SESSION_ID
    resolved = Path(root).expanduser().resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"Workspace root is not a directory: {resolved}")
    set_root(resolved)
    WORKING_DIRECTORY = resolved
    if not WORKING_DIRECTORY:
        raise RuntimeError(f"'pwd' returned no working directory for {resolved}")
    if shell:
        SHELL = shell
    if session_id is not None:
        SESSION_ID = session_id
    # Warn when the workspace root is a home directory or drive root — scanning
    # these trees often causes timeouts in large environments.
    _warn_high_risk_root(resolved)

def _warn_high_risk_root(root: Path) -> None:
    """Emit a startup warning when the workspace is a home dir or drive root."""
    import sys

    # Check for drive/filesystem root (e.g. / or C:\)
    if root == root.parent:
        print(
            f"[nexus] WARNING: workspace root is a filesystem root ({root}). "
            "Workspace-wide scans may time out. Narrow the workspace with --root.",
            file=sys.stderr,
        )
        return
    # Check for home directory
    try:
        home = Path.home().resolve()
        if root == home:
            print(
                f"[nexus] WARNING: workspace root is the user home directory ({root}). "
                "Workspace-wide scans may time out. Narrow the workspace with --root.",
                file=sys.stderr,
            )
    except RuntimeError:
        pass

PATH_ESCAPE_MESSAGE = "Path escapes authorized workspace root"

def path_escape_message(path: object) -> str:
    """Single wording for every workspace path-escape error."""
    return f"{PATH_ESCAPE_MESSAGE}: {path}"

def inside(path: str | Path, *, must_exist: bool = False) -> Path:
    """Inside function."""
    root = get_root()
    raw = Path(path).expanduser()
    candidate = raw if raw.is_absolute() else root / raw
    normalized = Path(os.path.normpath(str(candidate)))
    try:
        normalized.relative_to(root)
    except ValueError:
        raise ValueError(path_escape_message(path))
    p = normalized.resolve(strict=must_exist)
    try:
        p.relative_to(root)
    except ValueError:
        raise ValueError(path_escape_message(path))
    return p

def iter_workspace_files(
    *,
    path_glob: str | None = None,
    errors: list[dict[str, str]] | None = None,
    exclude_dirs: frozenset[str] = frozenset(),
    include_dot_dirs: bool = True,
    deadline: float | None = None,
    max_file_size_bytes: int | None = None,
    report_outside_workspace_errors: bool = True,
    include_directories: bool = False,
) -> Iterator[tuple[Path, str]]:
    """Yield workspace files (and optionally directories) and report scan failures."""
    root = inside(".")
    scan_errors = errors if errors is not None else []
    prefix = _glob_prefix(path_glob)
    pending: list = [root]

    while pending:
        if deadline is not None and time.monotonic() >= deadline:
            return
        directory = pending.pop()
        relative_directory = directory.relative_to(root).as_posix()
        directory_parts = directory.relative_to(root).parts
        try:
            with os.scandir(directory) as entries:
                sorted_entries: list = []
                for entry in entries:
                    if deadline is not None and time.monotonic() >= deadline:
                        return
                    sorted_entries.append(entry)
                sorted_entries.sort(key=lambda entry: entry.name)
        except OSError as exc:
            scan_errors.append(
                {
                    "path": relative_directory or ".",
                    "message": exc.strerror or "Filesystem access failed",
                }
            )
            continue

        if deadline is not None and time.monotonic() >= deadline:
            return
        child_directories: list = []
        for entry in sorted_entries:
            if deadline is not None and time.monotonic() >= deadline:
                return
            relative_path = (Path(relative_directory) / entry.name).as_posix()
            try:
                if entry.is_dir(follow_symlinks=False):
                    if (
                        (entry.name == ".git" and not include_directories)
                        or entry.name in exclude_dirs
                        or (entry.name.startswith(".") and not include_dot_dirs)
                    ):
                        continue
                    child_parts: tuple = (*directory_parts, entry.name)
                    if _may_match_glob_scope(child_parts, prefix):
                        child_directories.append(Path(entry.path))
                    if include_directories:
                        yield Path(entry.path), relative_path
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
                if max_file_size_bytes is not None and entry.is_file(
                    follow_symlinks=False
                ):
                    if entry.stat(follow_symlinks=False).st_size > max_file_size_bytes:
                        continue
                try:
                    resolved = inside(entry.path, must_exist=True)
                except ValueError:
                    if report_outside_workspace_errors:
                        scan_errors.append(
                            {
                                "path": relative_path,
                                "message": "Skipped a file that resolves outside the authorized workspace",
                            }
                        )
                    continue
                except OSError as exc:
                    scan_errors.append(
                        {
                            "path": relative_path,
                            "message": exc.strerror or "Filesystem access failed",
                        }
                    )
                    continue
                if path_glob and not fnmatch.fnmatch(relative_path, path_glob):
                    # When the pattern uses **, also accept files that match with
                    # zero intermediate directories (e.g. src/**/*.py → src/foo.py).
                    if "**" not in path_glob:
                        continue
                    collapsed = path_glob.replace("**/", "")
                    if not fnmatch.fnmatch(relative_path, collapsed):
                        continue
                yield resolved, relative_path
            except OSError as exc:
                scan_errors.append(
                    {
                        "path": relative_path,
                        "message": exc.strerror or "Filesystem access failed",
                    }
                )
        pending.extend(reversed(child_directories))

def _glob_prefix(pattern: str | None) -> tuple[str, ...]:
    """Glob prefix function."""
    if not pattern:
        return ()
    prefix: list = []
    for part in pattern.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            return ()
        if any(character in part for character in "*?["):
            break
        prefix.append(part)
    return tuple(prefix)

def _may_match_glob_scope(path_parts: tuple[str, ...], prefix: tuple[str, ...]) -> bool:
    """May match glob scope function."""
    if not prefix:
        return True
    path_parts = tuple(os.path.normcase(part) for part in path_parts)
    prefix = tuple(os.path.normcase(part) for part in prefix)
    if len(path_parts) <= len(prefix):
        return prefix[: len(path_parts)] == path_parts
    return path_parts[: len(prefix)] == prefix

def run_process(
    command: str | list[str],
    *,
    cwd: str | Path | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    shell: bool = False,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
    env: dict[str, str] | None = None,
    stdin: str | None = None,
    shell_executable: str | None = None,
) -> dict:
    # Resolve the root at call time: a `cwd=get_root()` default would freeze the
    # import-time context value.
    """Run process function."""
    # Apply the routed timeout when the caller did not supply an explicit value.
    # Tools without a timeout_ms parameter (e.g. run_tests) benefit automatically.
    routed = _routed_timeout_ms.get()
    if timeout_ms == DEFAULT_TIMEOUT_MS and routed is not None:
        timeout_ms = max(1, min(routed, 600_000))
    work = inside(get_root() if cwd is None else cwd, must_exist=True)
    if not work.is_dir():
        raise ValueError(f"Working directory is not a directory: {work}")
    if not 1 <= int(timeout_ms) <= 600_000:
        raise ValueError("timeout_ms must be between 1 and 600000")
    start = time.monotonic()
    argv = command
    use_shell = shell
    if shell:
        validate_shell_command(command, work, env=env)
        selected_shell = shell_executable or SHELL
        if os.name == "nt":
            argv: list = [selected_shell, "-Command", command]
        else:
            argv: list = [selected_shell, "-c", command]
        use_shell: bool = False
    captured: dict = {"stdout": bytearray(), "stderr": bytearray()}
    truncated: dict = {"stdout": False, "stderr": False}
    from .... import job_runtime

    job_id = job_runtime.current_job()
    try:
        p = subprocess.Popen(
            argv,
            cwd=work,
            shell=use_shell,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            env={
                **os.environ,
                "CI": "true",
                "DEBIAN_FRONTEND": "noninteractive",
                **(env or {}),
            },
            start_new_session=(os.name != "nt"),
        )
    except OSError as exc:
        return {
            "stdout": "",
            "stderr": f"Failed to start process: {exc}",
            "exit_code": 1,
            "timed_out": False,
            "duration_ms": round((time.monotonic() - start) * 1000),
        }
    if job_id is not None:
        job_runtime.register_process(job_id, p)

    def drain(stream, key) -> None:
        """Drain function."""
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            room = max_output_bytes - len(captured[key])
            if room > 0:
                captured[key].extend(chunk[:room])
                if len(chunk) > room:
                    truncated[key] = True
            else:
                truncated[key] = True

    import threading as _threading

    t_out = _threading.Thread(target=drain, args=(p.stdout, "stdout"), daemon=True)
    t_err = _threading.Thread(target=drain, args=(p.stderr, "stderr"), daemon=True)
    t_out.start()
    t_err.start()

    if stdin is not None:
        try:
            p.stdin.write(stdin.encode("utf-8", errors="replace"))
            p.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass

    timeout_s = timeout_ms / 1000.0
    timed_out = False
    cancelled = False
    poll_interval = 0.1
    deadline = time.monotonic() + timeout_s
    while True:
        if p.poll() is not None:
            break
        if job_id is not None and job_runtime.is_cancelled(job_id):
            cancelled = True
        elif time.monotonic() >= deadline:
            timed_out = True
        if cancelled or timed_out:
            try:
                if os.name != "nt":
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except (ProcessLookupError, OSError):
                        p.kill()
                else:
                    p.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            break
        time.sleep(poll_interval)
    if job_id is not None:
        job_runtime.unregister_process(job_id, p)
    if job_id is not None and not timed_out and job_runtime.is_cancelled(job_id):
        # kill_job may have reaped the process before this loop observed the
        # cancel event; report the stop instead of a spurious failure.
        cancelled = True

    t_out.join(timeout=5)
    t_err.join(timeout=5)

    duration_ms = round((time.monotonic() - start) * 1000)

    def _decode(buf: bytearray) -> str:
        """Decode function."""
        return buf.decode("utf-8", errors="replace")

    result: dict = {
        "stdout": _decode(captured["stdout"]),
        "stderr": _decode(captured["stderr"]),
        "exit_code": p.returncode,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
    }
    if cancelled:
        result["cancelled"] = True
        result["stderr"] = (
            f"{result['stderr']}\nProcess stopped by user." if result["stderr"] else "Process stopped by user."
        )
    if truncated["stdout"]:
        result["stdout_truncated"] = True
    if truncated["stderr"]:
        result["stderr_truncated"] = True
    return result

def validate_shell_command(
    command: str | list[str],
    cwd: Path | None = None,
    *,
    env: dict[str, str] | None = None,
) -> None:
    """Reject obvious shell path escapes, blacklisted commands, and escape hatch tampering."""
    if not command.strip():
        raise ValueError("command cannot be empty")
    from .command_blacklist import (
        check_tampering,
        check_blacklisted_command,
        is_blacklist_disabled_by_user,
    )

    check_tampering(command, env)
    if re.search(r"(?:\$\((.*?)\)|`([^`]+)`)", command):
        for m in re.finditer(r"\$\((.*?)\)|`([^`]+)`", command):
            validate_shell_command(m.group(1) or m.group(2), cwd, env=env)
    if _HOME_ESCAPE_RE.search(command) or re.search(r"~(?:/|\\|\b)", command):
        raise ValueError(
            "Home-directory paths are not allowed; use workspace-relative paths instead"
        )
    command = _split_unquoted_newlines(command)
    tokens = shlex.split(command, posix=(os.name != "nt"))
    if cwd is None:
        cwd = inside(get_root())

    at_command: bool = True
    expect_target: bool = False
    expect_script: bool = False
    command_name: str = ""
    requires_directory_target: bool = False
    saw_directory_target: bool = False

    def _finish_command() -> None:
        """Finish command function."""
        if requires_directory_target and not saw_directory_target:
            pass

    for token in tokens:
        if token in _SHELL_PUNCTUATION:
            _finish_command()
            at_command, expect_target, expect_script = True, False, False
            command_name, requires_directory_target, saw_directory_target = (
                "",
                False,
                False,
            )
            continue
        if expect_target:
            expect_target: bool = False
            _check_shell_token(token, cwd)
            continue
        if expect_script:
            expect_script: bool = False
            validate_shell_command(token, cwd, env=env)
            continue
        if at_command:
            if re.match(r"[A-Za-z_]\w*=", token):  # leading VAR=value assignment
                _check_shell_token(token, cwd)
                continue
            at_command: bool = False
            command_name = re.sub(
                r"\.exe$", "", Path(token.replace("\\", "/")).name.lower()
            )
            requires_directory_target = command_name in _DIR_CHANGE_COMMANDS
            saw_directory_target: bool = False
            _check_shell_token(token, cwd, command_position=True)
            continue
        if command_name in _SHELL_INTERPRETERS and (
            re.fullmatch(r"-[A-Za-z]*c", token)
            or token.lower() in ("-command", "/c", "/k")
        ):
            expect_script: bool = True
            continue
        if command_name == "eval":
            validate_shell_command(token, cwd, env=env)
            continue
        if command_name in _LITERAL_ARG_COMMANDS:
            continue  # echo/printf arguments are text, not paths (redirections are still checked)
        if token == "/" and command_name in _ROOT_PATH_COMMANDS:
            raise ValueError("Root path '/' is outside the authorized workspace")
        if requires_directory_target:
            if token in ("-", "--") or token.startswith("-"):
                raise ValueError(
                    f"'{command_name} {token}' is not allowed outside a fully isolated shell"
                )
            saw_directory_target: bool = True
        _check_shell_token(token, cwd)

    _finish_command()

_SHELL_PUNCTUATION = frozenset("();<>|&")
_SHELL_INTERPRETERS = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "fish", "pwsh", "powershell", "cmd"}
)
_LITERAL_ARG_COMMANDS = frozenset({"echo", "printf"})
_DIR_CHANGE_COMMANDS = frozenset({"cd", "pushd", "popd"})
_ROOT_PATH_COMMANDS = frozenset({"cd", "pushd", "popd", "ls", "find", "cat"})
_SAFE_DEVICES = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "NUL"})
_HOME_ESCAPE_RE = re.compile(
    r"(?:\$(?:HOME|USERPROFILE)\b|%USERPROFILE%|%HOME%|\$\{(?:HOME|USERPROFILE)(?::-[^}]*)?\})",
    re.I,
)
_PWD_PATTERN_RE = re.compile(
    r"\$(?:PWD|OLDPWD)\b|\$\{(?:PWD|OLDPWD)(?::-[^}]*)?\}", re.I
)
_PWD_RE = re.compile(r"\$(?:PWD)\b|\$\{PWD(?::-[^}]*)?\}", re.I)
_OLDPWD_RE = re.compile(r"\$(?:OLDPWD)\b|\$\{OLDPWD(?::-[^}]*)?\}", re.I)
_PARENT_SEGMENT_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")

def _reject_unsafe_pwd_expansion(candidate: str) -> None:
    """Reject unsafe pwd expansion function."""
    if not _PWD_PATTERN_RE.search(candidate):
        return
    if _OLDPWD_RE.search(candidate):
        raise ValueError(
            "OLDPWD references may resolve outside the authorized workspace"
        )
    if _PWD_RE.search(candidate) and _PARENT_SEGMENT_RE.search(candidate):
        raise ValueError(
            "PWD parent traversal may resolve outside the authorized workspace"
        )

def _split_unquoted_newlines(command: str) -> str:
    """Turn unquoted newlines into `;` separators and drop backslash-newline continuations."""
    out: list[str] = []
    quote: str = ""
    escaped: bool = False
    posix = os.name != "nt"
    for ch in command:
        if escaped:
            escaped: bool = False
            if ch in "\r\n":
                out.pop()  # shell removes backslash-newline entirely
                continue
            out.append(ch)
            continue
        if posix and ch == "\\" and quote != "'":
            escaped: bool = True
            out.append(ch)
            continue
        if quote:
            if ch == quote:
                quote: str = ""
        elif ch in "'\"":
            quote = ch
        elif ch in "\r\n":
            out.append(" ; ")
            continue
        out.append(ch)
    return "".join(out)

def _check_shell_token(
    token: str, cwd: Path, *, command_position: bool = False
) -> None:
    """Reject a shell word (or its value after `=`) that points outside the workspace.

    Explicit path arguments (./x, ../x, /x, C:\\x) get the full symlink-resolving check.
    Command names and other path-like words get a lexical containment check only, so a
    workspace-relative launcher such as `.venv/bin/python` keeps working.
    """
    candidates: list = [token]
    if "=" in token:
        candidates.append(token.split("=", 1)[1])
    for candidate in candidates:
        if not candidate or candidate in _SAFE_DEVICES:
            continue
        _reject_unsafe_pwd_expansion(candidate)
        if candidate == "/":
            continue  # a lone "/" is often division; command-specific checks handle path commands
        explicit = (
            candidate == ".."
            or candidate.startswith(("./", "../", "/", "~", "\\\\"))
            or re.match(r"[A-Za-z]:[\\/]", candidate)
        )
        if not (explicit or "/" in candidate or "\\" in candidate):
            continue
        if candidate.startswith("~"):
            raise ValueError("Home-directory path escapes the workspace")
        target = candidate if Path(candidate).is_absolute() else cwd / candidate
        try:
            if explicit and not command_position:
                inside(target)
            else:
                Path(os.path.normpath(str(target))).relative_to(get_root())
        except ValueError:
            raise ValueError(
                f"Command token '{candidate}' looks like a path outside the authorized workspace. If this is not a path (e.g. a division operator), rewrite the command to avoid ambiguity."
            )

def describe(text: str, *, include_working_directory: bool = False) -> str:
    """Describe function."""
    working_directory = (
        f" Working directory: {WORKING_DIRECTORY}." if include_working_directory else ""
    )
    return f"{text}{working_directory} Use relative paths."


class _WorkspaceSupportModule(types.ModuleType):
    """Module type exposing ``ROOT`` as a view of the context-local root.

    ``support.ROOT`` is no longer a stored module global (which would be shared
    by every job in the process). Reading it returns get_root(); assigning it
    (``support.ROOT = path`` / ``monkeypatch.setattr(support, "ROOT", path)``)
    rebinds the root for the current context via set_root().
    """

    def __getattr__(self, name: str) -> object:
        if name == "ROOT":
            return get_root()
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: object) -> None:
        if name == "ROOT":
            set_root(value)
            return
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name == "ROOT":
            # Undo a monkeypatch.setattr(support, "ROOT", ...): drop the
            # context-local override so get_root() falls back to the default.
            _root_var.set(None)
            return
        super().__delattr__(name)


sys.modules[__name__].__class__ = _WorkspaceSupportModule
