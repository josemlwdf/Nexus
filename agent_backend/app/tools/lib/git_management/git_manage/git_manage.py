"""Module documentation."""

import codecs
import concurrent.futures
import contextvars
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from ...utils import support

from ...utils.support import inside, run_process, describe, path_escape_message
from ...utils.git_state import (  # noqa: F401
    derive_git_state_from_status_payload as _derive_git_state,  # noqa: F401
    _now_iso as _git_state_now_iso,  # noqa: F401
    _parse_porcelain_v2 as _parse_git_branch_facts,  # noqa: F401
)
from ...utils.staging_validation import (  # noqa: F401
    FileClassifier,
    PolicyManager,
    RiskPolicy,  # noqa: F401
    StagingOrchestrator,
    StagingToken,  # noqa: F401
    ValidationError,
    ValidationGate,  # noqa: F401
)

logger = logging.getLogger(__name__)

_REPOSITORIES: tuple[str, ...] | None = None
_DISCOVERY_ERRORS: tuple[dict[str, str], ...] = ()
_DISCOVERY_ROOT: Path | None = None
_MCP: Any = None

_DEFAULT_EXCLUDE_DIRS = frozenset(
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
MAX_DISCOVERY_DIRS: int = 5000
MAX_DISCOVERY_SECONDS: float = 15.0

_COMMIT_MESSAGE_HINT: str = (
    "Use a meaningful commit message that summarizes the staged changes (for example: "
    "'fix(parser): handle empty tokens')."
)
_ADD_FOLLOWUP_HINT: str = (
    "Before committing, run git_manage(action='diff', mode='both', include_status=true) to review "
    "all changes (do not use diff_stat=true or name_only=true — read the actual diff hunks), "
    "then derive a meaningful commit message from the reviewed behavior."
)
_STAGING_BLOCKED_NOTE: str = (
    "Files with a sensitive FILENAME (.env, keys, ...) are always blocked and "
    "cannot be overridden by any parameter. A sensitive CONTENT finding may be "
    "authorized only per path via allow_risky_paths, after diff showed the "
    "offending lines and they were reviewed as a false positive."
)
_AUTHORIZE_ACTION: str = (
    "If a content finding is a reviewed false positive (e.g. a documented dummy "
    "fixture), re-run with allow_risky_paths=[<path>] (requires the path's risk to "
    "have been shown by diff in this session and its content/HEAD unchanged)."
)
_STAGING_BLOCKED_ACTIONS: tuple[str, ...] = (
    "Remove sensitive content from the blocked files before staging.",
    "Use exclude_paths to skip non-sensitive files you don't need to stage now.",
    "Add files to .gitignore to prevent future detection.",
    "Re-run the git_manage call after resolving blocked files.",
)


def _head_sha(git: str, root: Path) -> str:
    """Current HEAD commit SHA, or '' for an unborn branch."""
    r = _run_git_parsed([git, "rev-parse", "--verify", "-q", "HEAD"], cwd=root)
    return (r.get("stdout") or "").strip() if r.get("exit_code") == 0 else ""


def _resolve_authorized_risky(
    git: str, root: Path, paths: list[str] | None
) -> tuple[list[str], dict[str, str]]:
    """Validate ``allow_risky_paths`` against the review ledger.

    Returns ``(authorized, rejected)``; ``rejected`` maps path -> reason. A path
    is authorized only when a diff in this session showed its content risk and
    both the blob SHA and HEAD still match; sensitive filenames never qualify.
    """
    from ...utils.staging_validation.patterns import is_sensitive_filename
    from ...utils.staging_validation.risk_report import normalize_rel_path

    wanted = sorted({normalize_rel_path(p) for p in (paths or []) if p})
    if not wanted:
        return [], {}
    rejected: dict[str, str] = {}
    session_id = str(support.SESSION_ID or "")
    if not session_id:
        return [], {p: "no review session; run diff first" for p in wanted}
    from .review_ledger import get_review_ledger

    ledger = get_review_ledger(session_id)
    head = _head_sha(git, root)
    wt = _path_blob_shas(git, root, wanted, worktree=True)
    ix = _path_blob_shas(git, root, wanted, worktree=False)
    authorized: list[str] = []
    for p in wanted:
        if is_sensitive_filename(Path(p).name)[0]:
            rejected[p] = "sensitive filenames can never be authorized"
            continue
        current = {s for s in (wt.get(p), ix.get(p)) if s}
        reason = ledger.risk_authorization(p, current_sha=current, current_head=head)
        if reason is None:
            authorized.append(p)
        else:
            rejected[p] = reason
    if authorized:
        logger.warning("allow_risky_paths authorized (reviewed content risk): %s", authorized)
    return authorized, rejected


def _diff_review_recorded(git: str, root: Path) -> bool:
    """True when this session's ledger already covers every staged path."""
    session_id = str(support.SESSION_ID or "")
    if not session_id:
        return False
    from .review_ledger import get_review_ledger

    ledger = get_review_ledger(session_id)
    if ledger.is_empty():
        return False
    staged = _run_git_parsed([git, "diff", "--cached", "--name-only", "-z"], cwd=root)
    paths = [p for p in (staged.get("stdout") or "").split("\0") if p]
    if staged.get("exit_code") != 0 or not paths:
        return False
    shas = _path_blob_shas(git, root, paths, worktree=False)
    return not ledger.unreviewed_paths(
        paths, current_shas=shas, current_head=_head_sha(git, root)
    )


def _staging_blocked_response(
    blocked_files: list[Any],
    excluded_files: Any = None,
    outcome: str = "blocked",
    rejected_authorizations: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Structured ``validation_failed`` payload shared by ``add`` and ``commit``."""
    from ...utils.staging_validation.risk_report import classification_is_content_sensitive

    actions = list(_STAGING_BLOCKED_ACTIONS)
    if any(classification_is_content_sensitive(f) for f in blocked_files):
        actions.insert(1, _AUTHORIZE_ACTION)
    response = {
        "supported": True,
        "error": "validation_failed",
        "error_code": "staging_blocked",
        "outcome": outcome,
        "blocked_files": [
            f.to_dict() if hasattr(f, "to_dict") else {"path": str(f)}
            for f in blocked_files
        ],
        "excluded_files": excluded_files or [],
        "note": _STAGING_BLOCKED_NOTE,
        "suggested_actions": actions,
        "exit_code": 1,
    }
    if rejected_authorizations:
        response["unauthorized_risky_paths"] = dict(rejected_authorizations)
    return response


_GENERIC_COMMIT_SUBJECTS: set = {
    "wip",
    "update",
    "updates",
    "fix",
    "fixes",
    "change",
    "changes",
    "misc",
    "test",
    "tmp",
    "temp",
    "commit",
}
# Subjects that carry no information; rejected outright (other generic subjects
# in _GENERIC_COMMIT_SUBJECTS only get a hint).
_TRIVIAL_COMMIT_SUBJECTS: frozenset = frozenset(
    {"commit", "update", "updates", "wip", "changes", "misc", "tmp", "temp"}
)
# Tool parameter names the model sometimes echoes into the message body.
_PSEUDO_TRAILER_RE = re.compile(
    r"^[ \t]*(?:stage_all|diff_reviewed|allow_risky_paths|exclude_paths|action|message)"
    r"[ \t]*[:=].*$",
    re.IGNORECASE | re.MULTILINE,
)


def _sanitize_commit_message(message: str) -> str:
    """Drop parameter pseudo-trailers (e.g. ``stage_all: true``) from a message."""
    cleaned = _PSEUDO_TRAILER_RE.sub("", message)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _is_trivial_commit_subject(message: str) -> bool:
    subject = message.strip().splitlines()[0].strip().rstrip(".!:").casefold()
    return subject in _TRIVIAL_COMMIT_SUBJECTS


def _is_empty(val: Any) -> bool:
    """Return True if val represents an empty argument (None, empty string, empty collection)."""
    if val is None:
        return True
    if val is False or val is True:
        return False
    return val == "" or val == [] or val == {} or val == set()

def _pending_change_summaries_for_paths(
    paths: list[str], repo_root: Path
) -> list[dict[str, Any]]:
    """Read persisted summaries that cover currently untracked paths."""
    if not paths:
        return []
    state_path = support.ensure_state_dir() / "state.json"
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []

    untracked_paths = set(paths)
    try:
        repo_prefix = repo_root.resolve().relative_to(support.get_root())
    except (OSError, ValueError):
        repo_prefix = Path()
    if str(repo_prefix) != ".":
        untracked_paths.update((repo_prefix / path).as_posix() for path in paths)
    summaries: list = []
    
    return summaries

_LOG_REGEX_FLAG: str = "--path-regex"
_LOG_MAX_CANDIDATES_FLAG: str = "--max-candidates"
_LOG_PER_FILE_DIFFS_FLAG: str = "--per-file-diffs"

_ACTION_FIELDS: dict[str, set[str]] = {
    "status": set(),
    "init": set(),
    "add": {"add_paths", "all"},
    "unstage": {"add_paths"},
    "commit": {"message"},
    "diff": {"diff_stat", "name_only", "mode", "diff_paths", "include_status"},
    "checkout": {"ref"},
    "branch": {"branch"},
    "push": {"remote", "ref", "set_upstream", "force_with_lease", "tags", "dry_run"},
    "pull": {"remote", "branch"},
    "merge": {"refs"},
    "rebase": {"refs"},
    "stash": {"stash_operation", "stash_message"},
    "log": {
        "count",
        "oneline",
        "decorate",
        "all_refs",
        "path_regex",
        "max_candidates",
        "per_file_diffs",
    },
    "blame": {"blame_path"},
}

_ACTION_HINTS: dict[str, str] = {
    "status": "status takes no action-specific fields.",
    "init": "init takes no action-specific fields.",
    "add": "Use all=true to stage all changes, add_paths=['file1', 'file2'] to stage selected files, or omit add_paths (legacy: stages all). Do not pass CLI flags such as --all as add_paths.",
    "unstage": "Use add_paths=['file1', 'file2'] to remove selected paths from the index without changing worktree files.",
    "commit": "Use message='meaningful summary of staged changes'. Optional: stage_all=true to stage all changes before committing, diff_reviewed=True to bypass the CRLF review gate, exclude_paths=['glob'] to exclude paths from staging.",
    "diff": "Use mode=('unstaged'|'staged'|'both') and optional diff_paths=['path/to/file'].",
    "checkout": "Use ref='branch-or-tag-or-sha'.",
    "branch": "Use branch='new-branch-name' to create one, or omit it to list branches.",
    "push": "Use remote/ref and optional set_upstream/force_with_lease/tags/dry_run.",
    "pull": "Use remote and optional branch.",
    "merge": "Use refs=['branch-or-commit', ...].",
    "rebase": "Use refs=['upstream-ref'].",
    "stash": "Use stash_operation='list|push|pop|apply|drop' and optional stash_message for push.",
    "log": "Use count/oneline/decorate/all_refs and optional path_regex with max_candidates/per_file_diffs.",
    "blame": "Use blame_path='path/to/file'.",
}

def discover_repositories() -> tuple[tuple[str, ...], tuple[dict[str, str], ...]]:
    """Find Git metadata rooted in the configured workspace, without following symlinks."""
    root = inside(".")
    root_marker = _git_marker(root)
    if root_marker:
        return ((".",), ())

    repositories: list = []
    errors: list = []
    pending: list = [root]
    start_time = time.monotonic()
    scanned: int = 0

    while pending:
        if (
            time.monotonic() - start_time > MAX_DISCOVERY_SECONDS
            or scanned >= MAX_DISCOVERY_DIRS
        ):
            errors.append(
                {
                    "path": ".",
                    "message": "Repository discovery limit reached; workspace scan was incomplete",
                }
            )
            break

        directory = pending.pop()
        scanned += 1
        relative_directory = directory.relative_to(root).as_posix()
        try:
            with os.scandir(directory) as entries:
                sorted_entries = sorted(entries, key=lambda entry: entry.name)
        except OSError as exc:
            errors.append(
                {
                    "path": relative_directory or ".",
                    "message": exc.strerror or "Filesystem access failed",
                }
            )
            continue

        children: list = []
        for entry in sorted_entries:
            if entry.name in _DEFAULT_EXCLUDE_DIRS:
                continue
            if entry.name == ".git":
                try:
                    mode = entry.stat(follow_symlinks=False).st_mode
                    if stat.S_ISDIR(mode) or stat.S_ISREG(mode):
                        repositories.append(relative_directory)
                except OSError as exc:
                    errors.append(
                        {
                            "path": (Path(relative_directory) / entry.name).as_posix(),
                            "message": exc.strerror or "Filesystem access failed",
                        }
                    )
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    children.append(Path(entry.path))
            except OSError as exc:
                errors.append(
                    {
                        "path": (Path(relative_directory) / entry.name).as_posix(),
                        "message": exc.strerror or "Filesystem access failed",
                    }
                )
        pending.extend(reversed(children))

    return tuple(repositories), tuple(errors)

def _git_marker(directory: Path) -> bool:
    """Git marker function."""
    try:
        mode = (directory / ".git").lstat().st_mode
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(mode) or stat.S_ISREG(mode)

def _maintain_gitignore(repository: Path) -> None:
    """Add standard generated-directory rules without replacing user content."""
    rules = [".nexus/", "tmp/"] + [
        f"{name}/" for name in sorted(_DEFAULT_EXCLUDE_DIRS)
    ]
    ignore_path = repository / ".gitignore"
    try:
        existing = ignore_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        existing: str = ""

    existing_rules: set = {line.strip() for line in existing.splitlines()}
    additions: list = [rule for rule in rules if rule not in existing_rules]
    if not additions:
        return
    separator = "" if not existing or existing.endswith(("\n", "\r")) else "\n"
    ignore_path.write_text(
        existing + separator + "\n".join(additions) + "\n", encoding="utf-8"
    )

def _tool_description() -> str:
    """Tool description function."""
    if _REPOSITORIES is None:
        state: str = "Git repository discovery runs when this tool is first called."
    elif _REPOSITORIES:
        if len(_REPOSITORIES) == 1:
            state = (
                f"Git repository available at workspace-relative path "
                f"'{_REPOSITORIES[0]}'. repo_path is optional when selecting this repository."
            )
        else:
            paths = "\n- " + "\n- ".join(f"'{path}'" for path in _REPOSITORIES)
            state = (
                f"Multiple Git repositories are available at these workspace-relative paths:{paths}\n"
                "For every action, set repo_path to the path of the repository to work on (for example, repo_path='projects/api')."
            )
        if _DISCOVERY_ERRORS:
            paths = ", ".join(error["path"] for error in _DISCOVERY_ERRORS)
            state += (
                f" Discovery was incomplete; these paths could not be scanned: {paths}."
            )
    elif _DISCOVERY_ERRORS:
        paths = ", ".join(error["path"] for error in _DISCOVERY_ERRORS)
        state = (
            "No Git repository was confirmed because some workspace directories could not be scanned "
            f"({paths}). Do not initialize a repository until discovery can complete."
        )
    else:
        state: str = (
            "No Git repository was found in the configured workspace. Warn the user and ask whether "
            "they want a new repository initialized before calling git_manage with action='init'."
        )
    action_map: str = (
        "ACTION-TO-ARGUMENT MAPPING (supplying a field not listed for the chosen action raises an error):\n"
        "  status   — (no action-specific fields)\n"
        "  init     — (no action-specific fields; repo_path names the target dir, defaults to workspace root)\n"
        "  add      — all: bool, add_paths: list[str], preview_only: bool, risk_policy: 'balanced'|'strict', exclude_paths: list[str], allow_risky: list[str], allow_risky_paths: list[str], diff_reviewed: bool  (all=true stages all, add_paths selects files; no CLI flags like --all as paths; exclude_paths skips globs; allow_risky_paths authorizes reviewed content false positives)\n"
        "  unstage  — add_paths: list[str]  (remove selected paths from the index; worktree files are unchanged)\n"
        "  commit   — message: str (required; use message NOT mode), stage_all: bool, diff_reviewed: bool, exclude_paths: list[str], allow_risky_paths: list[str], allow_risky: list[str], risk_policy: 'balanced'|'strict'  (stage_all=true stages all changes first; diff_reviewed=true bypasses the CRLF gate; exclude_paths skips globs when staging; allow_risky_paths authorizes reviewed content false positives shown in diff `risk`, never sensitive filenames; never write these fields inside message)\n"
        "  diff     — mode: 'unstaged'|'staged'|'both' (default unstaged), diff_paths: list[str], diff_stat: bool, name_only: bool, include_status: bool, diff_cursor: str  (diff_paths filters files; add_paths applies only to add)\n"
        "  checkout — ref: str  (branch, tag, or commit; required)\n"
        "  branch   — branch: str  (name to create; omit to list existing branches)\n"
        "  push     — remote: str, ref: str, set_upstream: bool, force_with_lease: bool, tags: bool, dry_run: bool\n"
        "  pull     — remote: str, branch: str\n"
        "  merge    — refs: list[str]  (required)\n"
        "  rebase   — refs: list[str]  (required)\n"
        "  stash    — stash_operation: 'list'|'push'|'pop'|'apply'|'drop' (required), stash_message: str\n"
        "  log      — count: int, oneline: bool, decorate: bool, all_refs: bool, path_regex: str, max_candidates: int, per_file_diffs: int\n"
        "  blame    — blame_path: str  (required; repository-relative path)"
    )
    return describe(
        "Run a validated workspace Git action: status, diff, log, add, unstage, commit, push, pull, merge, rebase, checkout, branch, stash, blame, or init. "
        f"{action_map}\n"
        "Review before commit: run diff(mode='both', include_status=true), then commit with a message that summarizes the reviewed changes (a blank message skips the commit; trivial subjects such as 'commit', 'update' or 'wip' are rejected). "
        "Fix invalid_argument responses by correcting the fields; never retry unchanged arguments. If a commit outcome is ambiguous, check status and the recent log before retrying. "
        "init creates test/ and tmp/, maintains .gitignore and commits repository defaults; add also updates .gitignore. pull/merge/rebase need a clean worktree. "
        f"{state} Use workspace-relative repo_path to select a repository (a .git marker skips the workspace scan). "
        "When git exits non-zero its stdout is returned in stderr. "
        "When to use: Review or manage local changes."
    )

def _set_inventory(
    repositories: tuple[str, ...],
    errors: tuple[dict[str, str], ...],
) -> None:
    """Set inventory function."""
    global _REPOSITORIES, _DISCOVERY_ERRORS, _DISCOVERY_ROOT
    _REPOSITORIES = repositories
    _DISCOVERY_ERRORS = errors
    _DISCOVERY_ROOT = inside(".")

def _refresh_inventory(mcp=None, *, force: bool = False) -> None:
    """Refresh inventory function."""
    target_mcp = mcp or _MCP
    if not force and _REPOSITORIES is not None and _DISCOVERY_ROOT == inside("."):
        return
    repositories, errors = discover_repositories()
    if repositories != _REPOSITORIES or errors != _DISCOVERY_ERRORS:
        _set_inventory(repositories, errors)
        if target_mcp is not None:
            _update_tool_description(target_mcp, _tool_description())
    elif _DISCOVERY_ROOT != inside("."):
        _set_inventory(repositories, errors)

def _update_tool_description(mcp, description: str) -> None:
    """Update tool description function."""
    target_mcp = mcp or _MCP
    if target_mcp is None:
        return
    catalog_update = getattr(target_mcp, "_tool_details_update", None)
    if callable(catalog_update):
        catalog_update("git_manage", description)
        return
    descriptions = getattr(target_mcp, "descriptions", None)
    if isinstance(descriptions, dict) and "git_manage" in descriptions:
        descriptions["git_manage"] = description
        return

    manager = getattr(target_mcp, "_tool_manager", None)
    tools = getattr(manager, "_tools", None)
    if isinstance(tools, dict) and "git_manage" in tools:
        tool = tools["git_manage"]
        try:
            tool.description = description
        except (AttributeError, TypeError, ValueError):
            if hasattr(tool, "model_copy"):
                tools["git_manage"] = tool.model_copy(
                    update={"description": description}
                )
            elif hasattr(tool, "copy"):
                tools["git_manage"] = tool.copy(update={"description": description})
            else:
                raise RuntimeError(
                    "The MCP server cannot update the git_manage tool description"
                )
        return

    raise RuntimeError("The MCP server cannot update the git_manage tool description")

def _route_failure_to_stderr(result: dict) -> dict:
    """Git prints some failures (e.g. 'nothing to commit') to stdout; surface them on stderr."""
    if result.get("exit_code") == 0:
        return result
    out = result.get("stdout", "")
    if out:
        err = result.get("stderr", "")
        result["stderr"] = out.rstrip("\n") + ("\n" + err if err else "\n")
        result["stdout"] = ""
    return result

def _commit_message_hint_for(message: str) -> str | None:
    """Return a commit-message hint when the subject is too generic."""
    subject = message.splitlines()[0].strip()
    if not subject:
        return _COMMIT_MESSAGE_HINT
    lowered = subject.casefold()
    if lowered in _GENERIC_COMMIT_SUBJECTS or len(subject) < 8:
        return f"Commit message '{subject}' looks generic. {_COMMIT_MESSAGE_HINT}"
    return None

# Machine-parsed git output (status -z, numstat -z, ls-files, hash-object) must
# never be cut mid-record: a sliced NUL stream corrupts the structured parsers.
_GIT_PARSE_MAX_BYTES = 64 * 1024 * 1024
_DELETED_SHA = "<deleted>"


def _run_git_parsed(
    command: list[str], *, cwd: Path, stdin: str | None = None
) -> dict:
    """Run a git command whose stdout feeds a structured parser.

    Uses a very large output limit and fails closed: if the output is still
    truncated, a non-zero exit with an explicit error is returned instead of
    partial stdout, so parsers never see a sliced record.
    """
    result = run_process(
        command, cwd=cwd, max_output_bytes=_GIT_PARSE_MAX_BYTES, stdin=stdin
    )
    if result.get("stdout_truncated"):
        return {
            **result,
            "stdout": "",
            "exit_code": 1,
            "error": (
                f"git output exceeded {_GIT_PARSE_MAX_BYTES} bytes and was not "
                f"parsed: {' '.join(command[:4])}"
            ),
        }
    return result


def _parse_numstat_records_z(stdout: str) -> list[tuple[str, str, str]]:
    """Parse ``git diff --numstat -z`` into (added, deleted, path) tuples.

    Rename records are ("A\\tD\\t", old_path, new_path); only the destination
    path is kept. Binary files report ``-`` for both counts.
    """
    out: list[tuple[str, str, str]] = []
    records = stdout.split("\0")
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if not rec:
            continue
        parts = rec.split("\t")
        if len(parts) >= 3 and parts[2] == "":
            if i + 1 >= len(records):
                continue
            path = records[i + 1]
            i += 2
        elif len(parts) >= 3:
            path = "\t".join(parts[2:])
        else:
            continue
        out.append((parts[0], parts[1], path))
    return out


# Untracked files above this size are not line-counted (stat left empty).
_UNTRACKED_STAT_MAX_BYTES = 16 * 1024 * 1024


def _count_untracked_lines(file_path: Path) -> tuple[int, int] | None:
    """Return (additions, 0) for an untracked text file, ``None`` if binary.

    Counts newline bytes (+1 for an unterminated last line) in streamed chunks;
    a NUL byte in the first chunk marks the file binary. Oversized, unreadable
    and non-regular files return ``(0, 0)`` so they never break a digest.
    """
    try:
        if file_path.is_symlink() or not file_path.is_file():
            return (0, 0)
        if file_path.stat().st_size > _UNTRACKED_STAT_MAX_BYTES:
            return (0, 0)
        newlines = 0
        last = b""
        first = True
        with open(file_path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                if first and b"\0" in chunk[:8000]:
                    return None
                first = False
                newlines += chunk.count(b"\n")
                last = chunk[-1:]
        return (newlines + (1 if last and last != b"\n" else 0), 0)
    except OSError:
        return (0, 0)


def _numstat_with_crlf(
    command: list[str], *, cwd: Path
) -> tuple[dict[str, tuple[int | None, int | None]], list[str]] | None:
    """Run a ``--numstat -z`` command with CR-at-EOL ignored; also report CRLF churn.

    Returns ``(per_path, crlf_normalized)`` or ``None`` on git failure.
    ``per_path`` maps a path to ``(added, deleted)`` with ``None`` for binary
    files. ``crlf_normalized`` lists paths whose counts differ once CR-at-EOL
    changes are ignored, i.e. line-ending-only (or line-ending-inflated) churn.
    """
    ignored = _run_git_parsed([*command, "--ignore-cr-at-eol"], cwd=cwd)
    if ignored.get("exit_code") != 0:
        return None
    raw = _run_git_parsed(command, cwd=cwd)

    def _parse(blob: str) -> dict[str, tuple[int | None, int | None]]:
        parsed: dict[str, tuple[int | None, int | None]] = {}
        for added, deleted, path in _parse_numstat_records_z(blob):
            if added == "-" or deleted == "-":
                parsed[path] = (None, None)
            elif added.isdigit() and deleted.isdigit():
                parsed[path] = (int(added), int(deleted))
        return parsed

    per_path = _parse(ignored.get("stdout") or "")
    crlf: list[str] = []
    if raw.get("exit_code") == 0:
        for path, counts in _parse(raw.get("stdout") or "").items():
            if counts != per_path.get(path, (0, 0)):
                crlf.append(path)
    return per_path, sorted(crlf)


def _parse_numstat_counts(blob: str) -> dict[str, tuple[int | None, int | None]]:
    """``--numstat -z`` output -> ``{path: (added, deleted)}`` (None = binary)."""
    parsed: dict[str, tuple[int | None, int | None]] = {}
    for added, deleted, path in _parse_numstat_records_z(blob):
        if added == "-" or deleted == "-":
            parsed[path] = (None, None)
        elif added.isdigit() and deleted.isdigit():
            parsed[path] = (int(added), int(deleted))
    return parsed


def _commit_facts(git: str, repo_root: Path) -> dict[str, Any]:
    """Everything the post-commit result needs about HEAD, in two ``git show`` calls.

    ``paths`` lists every committed path (CRLF-only and mode-only changes
    included, as ``--name-only`` did); ``ignored_counts`` carries the +/- counts
    with CR-at-EOL ignored, ``None`` when that second call failed.
    """
    sep = "\x1f"
    raw = _run_git_parsed(
        [git, "show", "-z", "--numstat", f"--format=%H{sep}%s{sep}", "HEAD"],
        cwd=repo_root,
    )
    if raw.get("exit_code") != 0:
        raise RuntimeError(str(raw.get("error") or raw.get("stderr") or "git show failed"))
    head_hash, _, rest = (raw.get("stdout") or "").partition(sep)
    subject, _, rest = rest.partition(sep)
    raw_counts = _parse_numstat_counts(rest.lstrip("\0\n"))
    ignored = _run_git_parsed(
        [git, "show", "-z", "--numstat", "--format=", "--ignore-cr-at-eol", "HEAD"],
        cwd=repo_root,
    )
    ignored_counts = (
        _parse_numstat_counts(ignored.get("stdout") or "")
        if ignored.get("exit_code") == 0
        else None
    )
    crlf = (
        sorted(
            path
            for path, counts in raw_counts.items()
            if counts != ignored_counts.get(path, (0, 0))
        )
        if ignored_counts is not None
        else []
    )
    return {
        "hash": head_hash.strip(),
        "subject": subject.strip(),
        "paths": list(raw_counts),
        "ignored_counts": ignored_counts,
        "crlf_normalized": crlf,
    }


def _change_stats(
    git: str,
    repo_root: Path,
    *,
    mode: str = "both",
    untracked: list[str] | None = None,
) -> dict[str, Any]:
    """Single source of +/- counting for digest, diff and commit statistics.

    Tracked changes are measured against ``HEAD`` (``both``), the index
    (``staged``: ``--cached``) or the worktree (``unstaged``), so a partially
    staged path is counted once with its full change. Untracked text files
    (``both``/``unstaged`` only) count their lines as additions. Counts ignore
    CR-at-EOL changes; paths where that matters are returned in
    ``crlf_normalized``.
    """
    if mode == "staged":
        command = [git, "diff", "--cached", "--numstat", "-z"]
    elif mode == "unstaged":
        command = [git, "diff", "--numstat", "-z"]
    else:
        command = [git, "diff", "HEAD", "--numstat", "-z"]
    tracked = _numstat_with_crlf(command, cwd=repo_root)
    if tracked is None and mode == "both":
        # No HEAD yet (initial commit): everything staged/unstaged is new.
        tracked = _numstat_with_crlf([git, "diff", "--cached", "--numstat", "-z"], cwd=repo_root)
    per_path, crlf = tracked if tracked is not None else ({}, [])
    if mode != "staged":
        for rel in untracked or []:
            if rel not in per_path:
                per_path[rel] = _count_untracked_lines(repo_root / rel) or (None, None)
    return {
        "per_path": per_path,
        "additions": sum(a or 0 for a, _d in per_path.values()),
        "deletions": sum(d or 0 for _a, d in per_path.values()),
        "crlf_normalized": crlf,
    }


def _format_stat(counts: tuple[int | None, int | None] | None) -> str:
    if counts is None:
        return ""
    added, deleted = counts
    return "binary" if added is None or deleted is None else f"+{added}/-{deleted}"


# Per-file arrays beyond this size are replaced by counts so large change sets
# are never serialised more than once in a tool result.
_MAX_INLINE_FILES: int = 15


def _inline_paths(key: str, paths: Any) -> dict[str, Any]:
    """Return ``{key: paths}`` for small sets, else ``{key_count: n}`` only."""
    items = list(paths or [])
    if len(items) <= _MAX_INLINE_FILES:
        return {key: items}
    return {f"{key}_count": len(items)}


def _staged_diff_summary(
    git: str, repo_path: Path, max_files: int = _MAX_INLINE_FILES
) -> dict[str, Any]:
    """Return a compact summary of the current index without patch contents.

    The per-file list is dropped above ``max_files`` (counts and totals remain).
    """
    result = _run_git_parsed([git, "diff", "--cached", "--numstat", "-z", "--ignore-cr-at-eol"], cwd=repo_path)
    files: list[dict[str, Any]] = []
    additions = deletions = 0
    if result.get("exit_code") == 0:
        for added, deleted, path in _parse_numstat_records_z(result.get("stdout", "")):
            # Git reports binary file counts as '-'.
            if added.isdigit():
                additions += int(added)
            if deleted.isdigit():
                deletions += int(deleted)
            files.append({"file": path, "additions": added, "deletions": deleted})
    summary: dict[str, Any] = {
        "file_count": len(files),
        "additions": additions,
        "deletions": deletions,
    }
    if len(files) <= max_files:
        summary["files"] = files
    return summary

def _uncommitted_changes_summary(
    git: str,
    repo_path: Path,
    status: dict[str, Any] | None = None,
) -> dict:
    """Summarize remaining index/worktree changes without exposing patch text.

    When a parsed porcelain v2 snapshot is supplied it is reused for the
    untracked list, avoiding a third status subprocess after the commit.
    """
    summary: dict = {"staged": [], "unstaged": [], "untracked_files": []}
    for key, args in (
        ("staged", ["diff", "--cached", "--numstat", "-z", "--ignore-cr-at-eol"]),
        ("unstaged", ["diff", "--numstat", "-z", "--ignore-cr-at-eol"]),
    ):
        result = _run_git_parsed([git, *args], cwd=repo_path)
        if result.get("exit_code") != 0:
            continue
        for _added, _deleted, path in _parse_numstat_records_z(result.get("stdout", "")):
            summary[key].append(
                {"file": path, "additions": _added, "deletions": _deleted}
            )
    if status is not None:
        summary["untracked_files"] = list(status.get("untracked") or [])
    else:
        status = _run_git_parsed(
            [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all", "-z"],
            cwd=repo_path,
        )
        if status.get("exit_code") == 0:
            summary["untracked_files"] = _parse_status_v2_z(
                status.get("stdout", "")
            )["untracked"]
    return summary


def _unquote_git_path(text: str) -> str:
    """Decode a git C-quoted path (e.g. ``"caf\\303\\251.txt"``) to UTF-8 text."""
    stripped = text.strip()
    if len(stripped) < 2 or not (stripped.startswith('"') and stripped.endswith('"')):
        return stripped
    inner = stripped[1:-1]
    try:
        return codecs.escape_decode(inner.encode("latin-1"))[0].decode(
            "utf-8", errors="replace"
        )
    except (ValueError, UnicodeEncodeError):
        return inner


def _path_from_diff_header(header_line: str) -> str | None:
    """Return the destination path from a ``diff --git a/X b/Y`` header line."""
    rest = header_line[len("diff --git "):].rstrip("\n")
    if rest.startswith('"'):
        # Quoted halves: find the closing quote of the a/ path.
        _m = re.match(r'"(?:[^"\\]|\\.)*"\s+', rest)
        if _m:
            return _unquote_git_path(rest[_m.end():])[2:] or None
    marker = " b/"
    idx = rest.find(marker)
    if idx == -1:
        return None
    return rest[idx + len(marker):].rstrip() or None


def _parse_status_v2_z(stdout: str) -> dict[str, Any]:
    """Parse `git status --porcelain=v2 --branch --untracked-files=all -z` output.

    With -z, every record is NUL-terminated and paths are never quoted. Rename
    (`2`) records carry TWO NUL-separated paths (the destination first, then the
    original path). Returns the staged/unstaged/untracked file sets plus branch
    facts, so one status snapshot replaces the separate name-only diff calls.
    """
    records = stdout.split("\0")
    staged: set[str] = set()
    unstaged: set[str] = set()
    deleted: set[str] = set()
    untracked: list[str] = []
    branch = head = None
    ahead = behind = None
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if not rec:
            continue
        if rec.startswith("# "):
            if rec.startswith("# branch.head "):
                val = rec[len("# branch.head "):].strip()
                branch = None if val == "(detached)" else val
            elif rec.startswith("# branch.oid "):
                val = rec[len("# branch.oid "):].strip()
                head = None if val in ("", "(initial)") else val
            elif rec.startswith("# branch.ab "):
                parts = rec.split()
                if len(parts) >= 4:
                    try:
                        ahead = int(parts[2].lstrip("+"))
                        behind = int(parts[3].lstrip("-"))
                    except (TypeError, ValueError):
                        pass
            continue
        tag = rec[0]
        if tag in ("1", "2"):
            # Format: XY SP ... SP <path> (and, for '2', SP <orig path> on the
            # next NUL record). XY is the first two characters after the tag.
            if len(rec) < 4:
                continue
            x, y = rec[2], rec[3]
            _fields = rec.split(" ", 8)
            _path = _fields[-1] if len(_fields) >= 9 else rec.rsplit(" ", 1)[-1]
            if tag == "2" and " " in _path:
                # Rename/copy records prefix the path with "<X><score> "
                # (e.g. "R100 new.txt"); drop that token.
                _path = _path.split(" ", 1)[1]
            # In porcelain v2, '.' (not space) means "unmodified" for XY.
            if x not in (" ", ".", "?"):
                # Rename/copy records: the index path is the destination.
                staged.add(_path)
            if y not in (" ", ".", "?"):
                unstaged.add(_path)
            if "D" in (x, y):
                deleted.add(_path)
            if tag == "2":
                # Consume (and ignore) the original-path record.
                i += 1
            continue
        if tag == "?":
            if len(rec) >= 3:
                untracked.append(rec[2:])
            continue
        # 'u' (unmerged) and '!' (ignored) records carry no extra NUL records.
    return {
        "branch": branch,
        "head": head,
        "ahead": ahead,
        "behind": behind,
        "staged": staged,
        "unstaged": unstaged,
        "deleted": deleted,
        "untracked": untracked,
    }


def _parse_status_v1_z(blob: str) -> dict[str, Any]:
    """Parse `git status --porcelain=v1 -z --untracked-files=all` completely.

    Returns every changed path exactly once, classified from the two status
    columns only — never from diff text. Rename/copy records carry the source
    path on the next NUL record; the destination is reported in ``renamed``.

    Keys: ``staged``, ``modified``, ``deleted``, ``untracked``, ``renamed``.
    A path is in ``modified`` only when the index or worktree column is ``M``
    (or another non-deletion change), so a modified file can never be reported
    as deleted.
    """
    records = blob.split("\0")
    staged: set[str] = set()
    modified: set[str] = set()
    unstaged: set[str] = set()
    deleted: set[str] = set()
    untracked: list[str] = []
    renamed: list[tuple[str, str]] = []
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if not rec or len(rec) < 3:
            continue
        x, y = rec[0], rec[1]
        path = rec[3:] if len(rec) > 3 else ""
        if not path:
            continue
        if rec[:2] == "??":
            untracked.append(path)
            continue
        if rec[:2] == "!!":
            continue
        if x in ("R", "C"):
            original = records[i] if i < len(records) else ""
            i += 1
            renamed.append((original, path))
        if x not in (" ", "?"):
            staged.add(path)
        if "D" in (x, y):
            deleted.add(path)
        elif x == "?":
            continue
        else:
            # Any non-deletion tracked change (M, T, type change, ...).
            modified.add(path)
            if y not in (" ", "?"):
                unstaged.add(path)
    return {
        "staged": staged,
        "modified": modified,
        "unstaged": unstaged,
        "deleted": deleted,
        "untracked": untracked,
        "renamed": renamed,
    }


def _status_snapshot(git: str, cwd: Path) -> dict[str, Any] | None:
    """Read worktree status via the NUL-delimited parsers (rename-safe).

    Returns the lists/branch facts consumed by ``_derive_git_state`` plus
    ``renames`` as ``[{"old", "new"}]``; every path is a repo-relative path
    (renames contribute their destination, never an "old -> new" string).
    Returns None when git status could not be read.
    """
    v1 = _run_git_parsed(
        [git, "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=cwd
    )
    v2 = _run_git_parsed(
        [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"], cwd=cwd
    )
    if v1.get("exit_code") != 0 or v2.get("exit_code") != 0:
        return None
    parsed = _parse_status_v1_z(v1.get("stdout") or "")
    branch, head, ahead, behind = _parse_git_branch_facts(
        v2.get("stdout", ""), None, None, None, None
    )
    return {
        "staged": sorted(parsed["staged"]),
        # Worktree-column changes only (staged-only paths are in `staged`).
        "modified": sorted(set(parsed["unstaged"]) - set(parsed["deleted"])),
        "deleted": sorted(parsed["deleted"]),
        "untracked_files": list(parsed["untracked"]),
        "renames": [{"old": old, "new": new} for old, new in parsed["renamed"]],
        "branch": branch,
        "head": head,
        "ahead": ahead,
        "behind": behind,
    }


def _worktree_snapshot_key(
    git: str, repo_root: Path, policy_override: Any = None
) -> tuple[str, str, str] | None:
    """Fingerprint the worktree for the review snapshot: (repo, HEAD oid, digest).

    One ``status --porcelain=v2 -z`` call. The digest covers every status record
    (ignoring the volatile ahead/behind header) plus the size and mtime of each
    changed path: v2 records carry no worktree blob id, so without the stat
    signature a second edit to an already-modified file would look identical.
    Any difference, including a bare ``touch``, yields a new key (fail-safe).
    """
    status_r = _run_git_parsed(
        [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all", "-z"],
        cwd=repo_root,
    )
    if status_r.get("exit_code") != 0:
        return None
    stdout = status_r.get("stdout") or ""
    parsed = _parse_status_v2_z(stdout)
    digest = hashlib.sha256()
    for record in stdout.split("\0"):
        if record and not record.startswith("# "):
            digest.update(record.encode("utf-8", "surrogateescape") + b"\0")
    changed = (
        set(parsed["staged"]) | set(parsed["unstaged"]) | set(parsed["deleted"])
        | set(parsed["untracked"])
    )
    for rel in sorted(changed):
        try:
            info = os.lstat(repo_root / rel)
            signature = f"{info.st_size}:{info.st_mtime_ns}"
        except OSError:
            signature = "gone"
        digest.update(f"{rel}\0{signature}\0".encode("utf-8", "surrogateescape"))
    digest.update(repr(policy_override).encode("utf-8", "replace"))
    return (str(repo_root.resolve()), parsed.get("head") or "", digest.hexdigest())


def _prime_review_snapshot(
    git: str, repo_root: Path, ledger: Any, status: dict[str, Any]
) -> None:
    """Classify the changed set once so the following commit can reuse it.

    Never raises: any failure just leaves the ledger without a snapshot and the
    commit classifies as it always did.
    """
    try:
        override = PolicyManager.load_override(repo_root)
        key = _worktree_snapshot_key(git, repo_root, override)
        if key is None:
            return
        untracked = list(status.get("untracked") or [])
        tracked = sorted(
            (
                set(status.get("staged") or ()) | set(status.get("modified") or ())
                | set(status.get("unstaged") or ()) | set(status.get("deleted") or ())
                | {dest for _src, dest in (status.get("renamed") or [])}
            )
            - set(untracked)
        )
        candidates = [(p, "M") for p in tracked] + [(p, "??") for p in untracked]
        if not candidates:
            return
        classifier = FileClassifier(repo_root, policy_override=override)
        ledger.store_snapshot(
            key,
            {
                path: (not code.startswith("?"), fc)
                for (path, code), fc in zip(candidates, classifier.classify_batch(candidates))
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("review snapshot priming skipped: %s", exc)


def _section_hunk_headers(section_text: str, limit: int = 3) -> list[str]:
    """Return up to *limit* unique hunk context symbols, in diff order."""
    headers: list[str] = []
    for line in section_text.splitlines():
        if not line.startswith("@@"):
            continue
        match = re.match(r"^@@ [^@]*@@ ?(.*)$", line)
        context = (match.group(1).strip() if match else "")[:80]
        if context and context not in headers:
            headers.append(context)
            if len(headers) >= limit:
                break
    return headers


def _is_binary_diff_section(section_text: str) -> bool:
    """Whether a file's diff section is a binary patch.

    Only the metadata before the first ``@@`` hunk header is inspected, so
    source lines that merely contain the marker text are never misclassified.
    """
    for line in section_text.splitlines():
        if line.startswith("@@"):
            return False
        if line == "GIT binary patch" or (
            line.startswith("Binary files ") and line.endswith(" differ")
        ):
            return True
    return False


from ...utils.staging_validation.patterns import (  # noqa: E402
    match_exclude_pattern as _match_exclude_pattern,
)
from ...utils.staging_validation.risk_report import (  # noqa: E402
    MAX_RISKY_LINES_PER_FILE as _MAX_RISKY_LINES_PER_FILE,
    content_authorizable as _content_authorizable,
    matching_risk_lines as _matching_risk_lines,
)


def _audit_digest_risks(
    *,
    repo_root: Path,
    changed_paths: list[str],
    sections_by_path: dict[str, str],
    stat_info_map: dict[str, str],
    untracked: set[str],
    deleted: set[str],
    crlf_only: set[str],
) -> dict[str, dict[str, Any]]:
    """Run a deterministic host-side risk audit over the WHOLE change set.

    Returns ``{path: {"reasons": [...], "risky_lines": [...]}}``. ``risky_lines``
    carries the exact offending lines (with new-file line numbers) so the agent
    can review ONLY those lines instead of the entire file. ``risky_lines`` is
    None for whole-file risks (sensitive filename, binary payload) where no
    single line is the concern.
    """
    from ...utils.staging_validation.patterns import is_sensitive_filename

    risks: dict[str, dict[str, Any]] = {}
    for path in changed_paths:
        if path in deleted:
            continue
        reasons: list[str] = []
        risky_lines: list[dict[str, Any]] | None = []
        if is_sensitive_filename(Path(path).name)[0]:
            reasons.append("sensitive_filename")
        stat = stat_info_map.get(path, "")
        if stat == "binary" or _is_binary_diff_section(sections_by_path.get(path, "")):
            reasons.append("binary")
            risky_lines = None  # binary content cannot be expressed as lines
            # A binary payload is presented by the digest itself (path, stat,
            # state); it cannot be paginated as text, so it never blocks.
            _blocking_bin = [r for r in reasons if r != "binary"]
            risks[path] = {
                "reasons": reasons,
                "risky_lines": risky_lines,
                "presented": not _blocking_bin,
                "blocking": _blocking_bin,
            }
            continue
        if path in untracked:
            try:
                full = repo_root / path
                if full.is_file():
                    head = full.open("rb").read(256 * 1024)
                    if b"\x00" in head[:8192]:
                        reasons.append("binary")
                        risky_lines = None
                    else:
                        numbered = [
                            (i + 1, ln)
                            for i, ln in enumerate(
                                head.decode("utf-8", errors="replace").splitlines()
                            )
                        ]
                        risky_lines = _matching_risk_lines(numbered)
                        if risky_lines:
                            reasons.append("sensitive_content")
            except OSError:
                pass
        elif path not in crlf_only:
            new_no: int | None = None
            for line in sections_by_path.get(path, "").splitlines():
                match = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)", line)
                if match:
                    new_no = int(match.group(1))
                    continue
                if new_no is None:
                    continue
                if line.startswith("+"):
                    if not line.startswith("+++"):
                        risky_lines.extend(_matching_risk_lines([(new_no, line[1:])]))
                    new_no += 1
                elif line.startswith(" "):
                    new_no += 1
                # '-' deletions do not advance the new-file line counter.
            risky_lines = risky_lines[:_MAX_RISKY_LINES_PER_FILE]
            if risky_lines:
                reasons.append("sensitive_content")
        if reasons:
            # Once the offending LINES are in the digest, the risky content has
            # been presented in full — nothing more is required to review it.
            # Only the sensitive-filename whole-file risk stays blocking;
            # sensitive_content is satisfied by the shown lines and a binary
            # payload by the digest entry itself.
            blocking = [r for r in reasons if r not in ("sensitive_content", "binary")]
            risks[path] = {
                "reasons": reasons,
                "risky_lines": risky_lines,
                "presented": not blocking,
                "blocking": blocking,
            }
    return risks


def _risk_map(risks: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Single per-path risk structure shared by every diff response.

    ``staging`` states what ``add``/``commit`` will do with the path:
    ``blocked`` (sensitive filename, never authorizable) or ``blocked_unless_authorized``
    (content finding; pass allow_risky_paths after reviewing the lines).
    """
    out: dict[str, dict[str, Any]] = {}
    for path, info in risks.items():
        reasons = list(info.get("reasons") or [])
        entry: dict[str, Any] = {"reasons": reasons}
        if info.get("risky_lines"):
            entry["lines"] = info["risky_lines"]
        if "sensitive_filename" in reasons:
            entry["staging"] = "blocked"
        elif "sensitive_content" in reasons:
            entry["staging"] = "blocked_unless_authorized"
        out[path] = entry
    return out


def _split_diff_sections(unified_diff: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in unified_diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if current is not None:
                sections[current] = "".join(buf)
            current = _path_from_diff_header(line) or line.strip()
            buf = [line]
        elif current is not None:
            buf.append(line)
    if current is not None:
        sections[current] = "".join(buf)
    return sections


def _path_blob_shas(
    git: str, repo_root: Path, paths: list[str], *, worktree: bool
) -> dict[str, str]:
    """Return path -> blob SHA from the worktree (or the index when not worktree).

    Worktree mode hashes only paths that exist on disk (``hash-object
    --stdin-paths`` aborts with 128 on a missing path); absent paths get the
    ``_DELETED_SHA`` sentinel, so a deletion compares equal at record time and
    at the commit gate. The index is never used as a fallback for worktree
    reviews, so the two sides can never disagree on SHA source.
    """
    shas: dict[str, str] = {}
    if not paths:
        return shas
    ordered = sorted(set(paths))
    if worktree:
        present: list[str] = []
        for _p in ordered:
            _full = repo_root / _p
            if _full.is_file() or _full.is_symlink():
                present.append(_p)
            else:
                shas[_p] = _DELETED_SHA
        if present:
            try:
                _wt_r = _run_git_parsed(
                    [git, "hash-object", "--stdin-paths"],
                    cwd=repo_root,
                    stdin="\n".join(present) + "\n",
                )
                if _wt_r.get("exit_code") == 0:
                    for _p, _s in zip(present, (_wt_r.get("stdout") or "").splitlines()):
                        _s = _s.strip()
                        if _s:
                            shas[_p] = _s
            except Exception:  # noqa: BLE001
                pass
        return shas
    _ls_r = _run_git_parsed([git, "ls-files", "--stage", "-z", "--"] + ordered, cwd=repo_root)
    if _ls_r.get("exit_code") == 0:
        for rec in (_ls_r.get("stdout") or "").split("\0"):
            parts = rec.split("\t", 1)
            if len(parts) == 2:
                cols = parts[0].split()
                if len(cols) >= 2:
                    shas[parts[1]] = cols[1]
    return shas


def _build_diff_digest(
    *,
    git: str,
    repo_root: Path,
    mode: str,
    unified_diff: str,
    include_status: bool = False,
) -> dict[str, Any]:
    """Deterministic complete digest + risk audit for a large change set.

    Every changed file is covered (path, +/- counts, state, up to a few hunk
    headers) and the host-side risk audit runs over the entire set. When
    ``risky_files`` is empty the review is complete and a commit may proceed;
    risky files must be inspected with ``diff_paths``. This never requires
    exhaustive unified-diff pagination.
    """
    unified_diff = unified_diff.replace("\r\n", "\n")

    _status_r = _run_git_parsed(
        [git, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=repo_root,
    )
    _status = _parse_status_v1_z(_status_r.get("stdout") or "") if _status_r.get("exit_code") == 0 else {
        "staged": set(), "modified": set(), "unstaged": set(), "deleted": set(), "untracked": [], "renamed": [],
    }
    _untracked = list(_status.get("untracked") or [])
    _deleted = set(_status.get("deleted") or ())
    _rename_dest = {dest for _src, dest in (_status.get("renamed") or [])}

    # Per-file sections, numstat and hunk headers from the captured patch.
    _sections: dict[str, str] = {}
    _order: list[str] = []
    _current: str | None = None
    _buf: list[str] = []
    for line in unified_diff.splitlines(keepends=True):
        if line.startswith("diff --git "):
            if _current is not None:
                _sections[_current] = "".join(_buf)
            _current = _path_from_diff_header(line) or line.strip()
            _order.append(_current)
            _buf = [line]
        elif _current is not None:
            _buf.append(line)
    if _current is not None:
        _sections[_current] = "".join(_buf)

    _change = _change_stats(git, repo_root, mode=mode, untracked=_untracked)
    _stat_info: dict[str, str] = {
        path: _format_stat(counts) for path, counts in _change["per_path"].items()
    }

    _changed = sorted(
        set(_order)
        | {*_untracked}
        | {*_deleted}
        | {*_rename_dest}
        | {*_status.get("staged", ())}
        | {*_status.get("modified", ())}
    )
    _crlf_only: set[str] = set()
    if not _deleted:
        for _p in _changed:
            _sec = _sections.get(_p, "")
            if _sec and "@@" not in _sec and not _is_binary_diff_section(_sec):
                _crlf_only.add(_p)

    _risks = _audit_digest_risks(
        repo_root=repo_root,
        changed_paths=_changed,
        sections_by_path=_sections,
        stat_info_map=_stat_info,
        untracked=set(_untracked),
        deleted=_deleted,
        crlf_only=_crlf_only,
    )
    # Blocking risks are whole-file concerns the digest cannot present (sensitive
    # filename, binary). Files whose only risk is sensitive content are fully
    # presented by the risky lines shown in the digest.
    _blocking_files = sorted(p for p, info in _risks.items() if info.get("blocking"))
    _risky_files = sorted(_risks)
    _risky_files_set = set(_risky_files)
    _blocking_set = set(_blocking_files)

    _additions = _change["additions"]
    _deletions = _change["deletions"]

    _digest_header = (
        f"=== change digest: {len(_changed)} files, +{_additions}/-{_deletions} "
        f"(mode={mode}; files grouped under their directory; [state] only when "
        "not tracked; ! = risky, see `risk`) ==="
    )
    _digest_entries: list[dict[str, Any]] = []
    for path in _changed:
        _dir, _, _name = path.rpartition("/")
        if path in _untracked:
            state = "untracked"
        elif path in _crlf_only:
            state = "crlf_only"
        elif path in _deleted:
            state = "deleted"
        elif path in _rename_dest:
            state = "renamed"
        else:
            state = "tracked"
        _counts = _change["per_path"].get(path)
        _churn = (_counts[0] or 0) + (_counts[1] or 0) if _counts else 0
        _digest_entries.append(
            {
                "dir": f"{_dir}/" if _dir else "./",
                "name": _name,
                "state": state,
                "stat": _stat_info.get(path, ""),
                "risky": path in _risks,
                "headers": _section_hunk_headers(_sections.get(path, "")),
                "churn": _churn,
            }
        )

    result: dict[str, Any] = {
        "mode": mode,
        "stdout": "",
        "stderr": "",
        "exit_code": 0,
        "review_mode": "digest_complete",
        "digest_complete": True,
        # Files that still need action (whole-file risks the digest cannot show).
        "risky_files": _blocking_files,
        # One structure for every risk: reasons, the exact offending lines (these
        # ARE the review of risky content) and what staging will do with the path.
        "risk": _risk_map(_risks),
        "file_count": len(_changed),
        "additions": _additions,
        "deletions": _deletions,
        "crlf_normalized": _change["crlf_normalized"],
        # `stdout` is the one per-file digest (every path grouped by directory,
        # non-default state, stat, hunk symbols, a `!` marker for risky files);
        # no per-file list is serialised a second time.
        "next_diff_paths": [],
        "diff_cursor": None,
        "review_complete": not _blocking_files,
        "truncated_files": [],
        "response_budgeted": True,
    }
    # Full repository status (independent of the digest) when requested.
    if include_status:
        _sv2 = _run_git_parsed(
            [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all", "-z"],
            cwd=repo_root,
        )
        _status_v2 = _parse_status_v2_z(_sv2.get("stdout") or "") if _sv2.get("exit_code") == 0 else {}
        if _status_v2:
            _mod = sorted(
                (set(_status_v2.get("unstaged") or ()) | set(_status_v2.get("staged") or ()))
                - set(_status_v2.get("deleted") or ())
            )
            _status_lists = {
                "branch": _status_v2.get("branch"),
                "ahead": _status_v2.get("ahead"),
                "behind": _status_v2.get("behind"),
                "staged": sorted(_status_v2.get("staged") or ()),
                "modified": _mod,
                "deleted": sorted(_status_v2.get("deleted") or ()),
                "untracked_files": list(_status_v2.get("untracked") or []),
            }
            # Counts and branch facts only; the digest already lists every path.
            result["status"] = {
                "branch": _status_lists["branch"],
                "ahead": _status_lists["ahead"],
                "behind": _status_lists["behind"],
                "staged_count": len(_status_lists["staged"]),
                "modified_count": len(_mod),
                "deleted_count": len(_status_lists["deleted"]),
                "untracked_count": len(_status_lists["untracked_files"]),
            }
            result["git_state"] = _derive_git_state(
                {**_status_lists, "head": _status_v2.get("head")},
                _git_state_now_iso(),
                None,
                action="diff",
            )

    # Record digest coverage. Files whose risky LINES are shown in the digest are
    # reviewed (the offending content is presented); only whole-file blocking
    # risks (sensitive filename, binary) stay unreviewed.
    _session_id = str(support.SESSION_ID or "")
    if _session_id:
        from .review_ledger import get_review_ledger

        _ledger = get_review_ledger(_session_id)
        _reviewed = [p for p in _changed if p not in _blocking_set]
        _shas = _path_blob_shas(
            git, repo_root, _reviewed, worktree=mode in ("unstaged", "both")
        )
        _head = _head_sha(git, repo_root)
        if _reviewed:
            _ledger.record_digest_reviewed(_reviewed, shas=_shas, head=_head)
        _risk_paths = [p for p in _risks if p in _shas]
        if _risk_paths:
            _ledger.record_risks(
                {p: _risks[p] for p in _risk_paths}, shas=_shas, head=_head
            )
        if _blocking_files:
            _ledger.record_omitted(_blocking_files, "truncated")
        _ledger.set_digest_risky(_blocking_files)
        _ledger.set_pending_page([], None)
        # The digest just inspected the whole change set; classify it once here so
        # a commit on the same worktree skips the repeated classification scans.
        _prime_review_snapshot(git, repo_root, _ledger, _status)
    if _blocking_files:
        result["hint"] = (
            f"Digest complete for {len(_changed)} files. {len(_blocking_files)} file(s) need "
            "a targeted look (binary or sensitive filename): call diff(diff_paths=risky_files) "
            "before committing. Risky content lines are already listed in `risk`."
        )
    else:
        result["hint"] = (
            f"Digest complete: all {len(_changed)} changed files summarized and risk-audited"
            + (
                f" ({len(_risky_files)} file(s) had risky content, listed in `risk`; "
                "commit is blocked for them unless reviewed false positives are passed "
                "via allow_risky_paths)"
                if _risky_files
                else ""
            )
            + ". Commit with diff_reviewed=True."
        )
    # Everything except the per-file digest is fixed; the digest gets what is
    # left of the serialized-response budget.
    result["stdout"] = _fit_digest_text(
        _digest_header,
        _digest_entries,
        budget=_DIGEST_RESPONSE_MAX_CHARS - len(json.dumps(result, ensure_ascii=True)),
    )
    return result


_DIGEST_RESPONSE_MAX_CHARS = 9600

# (files that keep full previews, symbols for those, symbols for the rest,
# per-symbol char cap). Tried in order; the first level that fits wins.
_DIGEST_PREVIEW_LEVELS: tuple[tuple[int, int, int, int], ...] = (
    (10**9, 3, 3, 80),
    (30, 3, 1, 60),
    (15, 3, 0, 48),
    (8, 2, 0, 40),
    (4, 1, 0, 32),
    (0, 0, 0, 0),
)


def _render_digest(
    header: str,
    entries: list[dict[str, Any]],
    *,
    top: int,
    top_k: int,
    rest_k: int,
    cap: int,
    omit_from: int | None = None,
) -> str:
    """Render the grouped digest; entries from ``omit_from`` on are summarized."""
    by_churn = sorted(range(len(entries)), key=lambda i: (-entries[i]["churn"], i))
    detailed = set(by_churn[:top])
    lines = [header]
    current_dir: str | None = None
    shown = entries if omit_from is None else entries[:omit_from]
    for index, entry in enumerate(shown):
        if entry["dir"] != current_dir:
            lines.append(entry["dir"])
            current_dir = entry["dir"]
        limit = top_k if index in detailed else rest_k
        headers = [h[:cap] for h in entry["headers"][:limit]]
        extra = f" | {', '.join(headers)}" if headers else ""
        state_tag = "" if entry["state"] == "tracked" else f" [{entry['state']}]"
        risk_tag = " !" if entry["risky"] else ""
        lines.append(f" {entry['name']}{state_tag} {entry['stat']}{risk_tag}{extra}")
    if omit_from is not None and omit_from < len(entries):
        hidden = entries[omit_from:]
        risky_hidden = [e for e in hidden if e["risky"]]
        lines.append(
            f"+{len(hidden)} more files not listed (budget); "
            f"{len(risky_hidden)} of them risky, see `risk`"
        )
    return "\n".join(lines)


def _fit_digest_text(header: str, entries: list[dict[str, Any]], *, budget: int) -> str:
    """Shrink previews, then drop tail files, until the digest fits ``budget`` chars."""
    # json.dumps escapes newlines/quotes, so measure the escaped length.
    def cost(text: str) -> int:
        return len(json.dumps(text, ensure_ascii=True)) - 2

    for top, top_k, rest_k, cap in _DIGEST_PREVIEW_LEVELS:
        text = _render_digest(header, entries, top=top, top_k=top_k, rest_k=rest_k, cap=cap)
        if cost(text) <= budget:
            return text
    # Last resort: drop trailing files (path order) behind a "+N more" line.
    # Risky paths stay fully described in `risk`, which is outside this budget.
    # Binary search the number of leading entries that still fit.
    lo, hi = 0, len(entries)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        text = _render_digest(
            header, entries, top=0, top_k=0, rest_k=0, cap=0, omit_from=mid
        )
        if cost(text) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return _render_digest(header, entries, top=0, top_k=0, rest_k=0, cap=0, omit_from=lo)


def _parse_name_status_z(blob: str) -> list[tuple[str, str]]:
    """Parse `git diff --name-status -z` into (status_code, path) tuples.

    Rename/copy records carry the original path on the next NUL record; only
    the destination path is returned (its status is R/C).
    """
    records = blob.split("\0")
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(records):
        code = records[i]
        i += 1
        if not code:
            continue
        if i >= len(records):
            break
        path = records[i]
        i += 1
        if code[:1] in ("R", "C"):
            # Next record is the destination path.
            if i < len(records):
                path = records[i]
                i += 1
        out.append((code, path))
    return out


def _parse_raw_paths_z(blob: str) -> list[str]:
    """Return every path from `--raw -z` records in a combined capture.

    Raw records look like ``:<o> <n> <osha> <nsha> <status>\\0<path>\\0`` (or
    three NUL fields for renames). Unlike --numstat they include CRLF-only
    changes, so path-scoped pages keep those files reviewable.
    """
    records = blob.split("\0")
    paths: list[str] = []
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if not rec.startswith(":"):
            continue
        status = rec.rsplit(" ", 1)[-1]
        if i >= len(records):
            break
        first = records[i]
        i += 1
        if status[:1] in ("R", "C") and i < len(records):
            paths.append(records[i])
            i += 1
        else:
            paths.append(first)
    return [p for p in paths if p]


def _parse_numstat_z(blob: str) -> tuple[dict[str, str], str]:
    """Split `git diff --numstat -z ... -p` output into (stats, patch).

    Returns a mapping of path -> stat text and the raw patch body, from a single
    capture. With `-z` every record is NUL-terminated and paths are unquoted
    (full paths, never abbreviated like `--stat` can be), so stats cannot
    mismatch the file sections. Rename entries are `A\tD\t\0<old>\0<new>` and
    are keyed by the destination path, matching the `diff --git` section key.
    """
    stats, _stat_text, patch = _parse_combined_diff_capture(blob)
    return stats, patch


def _parse_combined_diff_capture(blob: str) -> tuple[dict[str, str], str, str]:
    """Parse a `--numstat -z --stat -p` capture into (stats, stat_text, patch).

    Record framing with -z: NUL-terminated numstat entries (renames use the
    `A\\tD\\t\\0<old>\\0<new>` form), then one NUL-terminated human `--stat`
    block, then the patch text (which contains no NULs and starts with
    `diff --git `).
    """
    stats: dict[str, str] = {}
    if not blob:
        return stats, "", ""
    records = blob.split("\0")
    stat_records: list[str] = []
    patch_records: list[str] = []
    i = 0
    while i < len(records):
        rec = records[i]
        i += 1
        if rec.startswith("diff --git "):
            patch_records.append(rec)
            continue
        if not rec:
            continue
        if rec.startswith(":"):
            # Raw record (path-scoped captures): its path(s) follow on the next
            # one or two NUL records. Not part of the numstat/stat/patch payload.
            _raw_status = rec.rsplit(" ", 1)[-1]
            if _raw_status[:1] in ("R", "C"):
                i += 2
            else:
                i += 1
            continue
        parts = rec.split("\t")
        if len(parts) < 2:
            stat_records.append(rec)
            continue
        added, deleted = parts[0], parts[1]
        if not (added.isdigit() or added == "-") or not (
            deleted.isdigit() or deleted == "-"
        ):
            # Not a numstat record — this is the human --stat block.
            stat_records.append(rec)
            continue
        # For renames this record is (marker, old_path, new_path); otherwise
        # there is no blank field and the path is the third tab column.
        is_rename_marker = len(parts) >= 3 and parts[2] == ""
        if is_rename_marker:
            if i + 1 >= len(records):
                continue
            # The patch body lists only the destination path for renames.
            _old_path, path = records[i], records[i + 1]
            i += 2
        else:
            path = "\t".join(parts[2:])
        if not path:
            continue
        if added == "-" or deleted == "-":
            stats[path] = "binary"
        else:
            stats[path] = f"{added} insertions(+), {deleted} deletions(-)"
    return stats, "\n".join(stat_records).strip(), "\0".join(patch_records)

def _parse_positive_int(option: str, value: str) -> int:
    """Parse and validate a positive integer option value."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{option} requires an integer value") from exc
    if parsed < 1:
        raise ValueError(f"{option} must be >= 1")
    return parsed

def _parse_log_regex_options(
    args: list[str],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Extract custom regex-search options from log args."""
    cleaned: list[str] = []
    options: dict[str, Any] = {
        "path_regex": None,
        "max_candidates": None,
        "per_file_diffs": 3,
    }
    index: int = 0
    while index < len(args):
        current = args[index]
        if current == _LOG_REGEX_FLAG:
            if index + 1 >= len(args):
                raise ValueError(f"{_LOG_REGEX_FLAG} requires a regex pattern")
            options["path_regex"] = args[index + 1]
            index += 2
            continue
        if current == _LOG_MAX_CANDIDATES_FLAG:
            if index + 1 >= len(args):
                raise ValueError(
                    f"{_LOG_MAX_CANDIDATES_FLAG} requires an integer value"
                )
            options["max_candidates"] = _parse_positive_int(
                _LOG_MAX_CANDIDATES_FLAG, args[index + 1]
            )
            index += 2
            continue
        if current == _LOG_PER_FILE_DIFFS_FLAG:
            if index + 1 >= len(args):
                raise ValueError(
                    f"{_LOG_PER_FILE_DIFFS_FLAG} requires an integer value"
                )
            options["per_file_diffs"] = _parse_positive_int(
                _LOG_PER_FILE_DIFFS_FLAG, args[index + 1]
            )
            index += 2
            continue
        cleaned.append(current)
        index += 1

    if options["path_regex"] is None:
        if options["max_candidates"] is not None or options["per_file_diffs"] != 3:
            raise ValueError(
                f"{_LOG_MAX_CANDIDATES_FLAG} and {_LOG_PER_FILE_DIFFS_FLAG} require {_LOG_REGEX_FLAG}"
            )
        return None, args

    try:
        re.compile(options["path_regex"])
    except re.error as exc:
        raise ValueError(f"Invalid regex for {_LOG_REGEX_FLAG}: {exc}") from exc

    return options, cleaned

def git_manage(
    action: Annotated[
        Literal[
            "status",
            "diff",
            "log",
            "add",
            "unstage",
            "commit",
            "push",
            "pull",
            "merge",
            "rebase",
            "checkout",
            "branch",
            "stash",
            "blame",
            "init",
        ],
        Field(
            description=(
                "Git operation to run. Each action accepts ONLY action-specific fields; unsupported fields raise an error. add: all, add_paths. unstage: add_paths. commit: message. diff: mode, diff_paths, diff_stat, name_only. checkout: ref. branch: branch. push: remote, ref, set_upstream, force_with_lease, tags, dry_run. pull: remote, branch. merge/rebase: refs. stash: stash_operation, stash_message. log: count, oneline, decorate, all_refs, path_regex, max_candidates, per_file_diffs. blame: blame_path. status/init: no action-specific fields. "
                "Checkout requires one branch, tag, or commit and rejects file paths with error_code not_a_ref. Commit requires a meaningful message; trivial subjects such as 'commit', 'update' or 'wip' are rejected — use an imperative verb phrase (e.g. 'add login validation'). pull accepts optional remote/branch; merge and rebase require refs and a clean worktree. (Required: True)"
            )
        ),
    ],
    repo_path: Annotated[
        str | None,
        Field(
            description=(
                "Workspace-relative path to the Git repository root. Optional when one "
                "repository is available, required when multiple repositories are found. Relative paths are resolved from the workspace root. "
                "and, for init, optionally names the subdirectory to initialize (defaults to the workspace root). (Required: False)"
            )
        ),
    ] = None,
    mode: Annotated[
        Literal["unstaged", "staged", "both"] | None,
        Field(
            description=(
                "Diff mode selection: unstaged (default), staged, or both. Valid ONLY for action diff. Enforced only when "
                "action is 'diff'; omitted or null defaults to 'unstaged'. (Required: False)"
            )
        ),
    ] = None,
    diff_paths: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional repository-relative files to limit diff review; every path must "
                "remain within the selected repository. Valid ONLY for action=diff. Applied only when action is 'diff'. (Required: False)"
            )
        ),
    ] = None,
    diff_stat: Annotated[
        bool | None,
        Field(
            description="Show diff statistics. Valid only for action='diff'. (Required: False)"
        ),
    ] = None,
    name_only: Annotated[
        bool | None,
        Field(
            description="Show only changed file names. Valid only for action='diff'. (Required: False)"
        ),
    ] = None,
    diff_cursor: Annotated[
        dict | None,
        Field(
            description=(
                "Pagination continuation. Pass the `diff_cursor` value returned by a previous "
                "diff call verbatim to receive the next page of an oversized file. Valid only "
                "for action='diff'. (Required: False)"
            )
        ),
    ] = None,
    include_status: Annotated[
        bool | None,
        Field(
            description=(
                "When True and action='diff', also runs git status and appends structured "
                "status info (branch, ahead/behind, staged/modified/deleted/untracked files) "
                "and git_state to the result, so a single call returns both diff and status. "
                "Valid only for action='diff'. (Required: False)"
            )
        ),
    ] = None,
    add_paths: Annotated[
        list[str] | None,
        Field(
            description="Repository-relative paths to stage with action='add'; supplied add_paths select files, while omitting add_paths stages all changes for compatibility. Use all=true to explicitly stage all; all=true cannot be combined with add_paths. CLI flags such as --all are not valid path values. Use diff_paths for diff and blame_path for blame. (Required: False)"
        ),
    ] = None,
    all: Annotated[
        bool | None,
        Field(
            description="For action='add', set true to stage all changes. This cannot be combined with add_paths. If omitted, existing behavior is preserved: omitted add_paths stage all changes and supplied add_paths select files. Use this field instead of passing CLI flags such as --all as a path. Valid only for action='add'. (Required: False)"
        ),
    ] = None,
    message: Annotated[
        str | None,
        Field(
            description="Summary of staged changes for action='commit'; trivial subjects ('commit', 'update', 'wip') are rejected. Missing or blank skips the commit and returns guidance. Use a descriptive verb phrase (e.g. 'add login form validation'). (Required: False)"
        ),
    ] = None,
    ref: Annotated[
        str | None,
        Field(
            description="Reference for action='checkout' (one branch, tag, or commit) or refspec for action='push'. Use branch to create a branch. (Required: False)"
        ),
    ] = None,
    remote: Annotated[
        str | None,
        Field(
            description="Remote name for action='push' or action='pull'. (Required: False)"
        ),
    ] = None,
    branch: Annotated[
        str | None,
        Field(
            description="Remote branch for action='pull', or new branch name for action='branch'. Omit with branch action to list branches. (Required: False)"
        ),
    ] = None,
    set_upstream: Annotated[
        bool | None,
        Field(description="Set upstream when action='push'. (Required: False)"),
    ] = None,
    force_with_lease: Annotated[
        bool | None,
        Field(
            description="Use Git's force-with-lease option when action='push'. (Required: False)"
        ),
    ] = None,
    tags: Annotated[
        bool | None,
        Field(description="Push tags when action='push'. (Required: False)"),
    ] = None,
    dry_run: Annotated[
        bool | None,
        Field(
            description="Ask Git what action='push' would do without changing the remote. (Required: False)"
        ),
    ] = None,
    count: Annotated[
        int | None,
        Field(
            description="Maximum number of commits returned by action='log'. (Required: False)"
        ),
    ] = None,
    oneline: Annotated[
        bool | None,
        Field(
            description="Use compact one-line output for action='log'. (Required: False)"
        ),
    ] = None,
    decorate: Annotated[
        bool | None,
        Field(
            description="Show ref decorations in action='log' output. (Required: False)"
        ),
    ] = None,
    all_refs: Annotated[
        bool | None,
        Field(description="Include all refs in action='log' output. (Required: False)"),
    ] = None,
    path_regex: Annotated[
        str | None,
        Field(
            description="For action='log', search for changes to repository-relative paths matching this regular expression. (Required: False)"
        ),
    ] = None,
    max_candidates: Annotated[
        int | None,
        Field(
            description="Maximum candidate commits for action='log' when path_regex is used. (Required: False)"
        ),
    ] = None,
    per_file_diffs: Annotated[
        int | None,
        Field(
            description="Per-file diffs considered by action='log' when path_regex is used. (Required: False)"
        ),
    ] = None,
    stash_operation: Annotated[
        Literal["list", "push", "pop", "apply", "drop"] | None,
        Field(
            description="Stash operation for action='stash': list, push, pop, apply, or drop. (Required: False)"
        ),
    ] = None,
    stash_message: Annotated[
        str | None,
        Field(
            description="Optional stash message for action='stash' with stash_operation='push'. (Required: False)"
        ),
    ] = None,
    refs: Annotated[
        list[str] | None,
        Field(
            description="One or more refs required by action='merge' or action='rebase'. (Required: False)"
        ),
    ] = None,
    blame_path: Annotated[
        str | None,
        Field(
            description="Single repository-relative file required by action='blame'. (Required: False)"
        ),
    ] = None,
    preview_only: Annotated[
        bool | None,
        Field(
            description="For action='add': if True, classify files and return a preview without staging anything. If False (default), classify and execute git add for safe files. (Required: False)"
        ),
    ] = None,
    risk_policy: Annotated[
        Literal["balanced", "strict"] | None,
        Field(
            description="Risk policy for staging validation on action='add' and action='commit'. Values: 'balanced' (default) or 'strict'. Balanced allows normal, large-binary, unknown files; strict allows only normal source files. (Required: False)"
        ),
    ] = None,
    exclude_paths: Annotated[
        list[str] | None,
        Field(
            description="Repository-relative glob patterns for files to exclude from staging during action='add' or action='commit' with stage_all=true (e.g. ['*.log', 'temp/**']). Excluded files are listed in the response but not staged. (Required: False)"
        ),
    ] = None,
    allow_risky: Annotated[
        list[str] | None,
        Field(
            description="Risk categories to promote from excluded to safe during action='add'. Allowed values: ['large-binary', 'unknown']. 'sensitive' can never be allowed. (Required: False)"
        ),
    ] = None,
    allow_risky_paths: Annotated[
        list[str] | None,
        Field(
            description="For action='add'/'commit': exact repo-relative paths whose CONTENT risk (e.g. a mock credential fixture) was shown by a prior diff and reviewed as a false positive. Valid only while file content and HEAD match that review; sensitive filenames (.env, keys) can never be authorized. Each use is logged and echoed as authorized_risky. (Required: False)"
        ),
    ] = None,
    diff_reviewed: Annotated[
        bool | None,
        Field(
            description="Set True when the caller has already reviewed all changes via diff(mode='both', include_status=true) "
                        "and the diff was complete (no truncated_files). For action='commit' with stage_all=True: "
                        "skips the separate add step and bypasses the CRLF staging gate. "
                        "For action='add': suppresses the followup diff hint. (Required: False)"
        ),
    ] = None,
    stage_all: Annotated[
        bool | None,
        Field(
            description="For action='commit': when True, stages all eligible changes before committing using the same risk-policy checks as action='add'. Requires message to be provided. (Required: False)"
        ),
    ] = None,
) -> dict:
    """Git manage function."""
    target_mcp = _MCP

    # --- Coerce stringified booleans and JSON-encoded arrays sent by LLMs ---
    def _coerce_bool(val: Any) -> Any:
        if isinstance(val, str):
            if val.strip().lower() in ("true", "1", "yes"):
                return True
            if val.strip().lower() in ("false", "0", "no"):
                return False
        return val

    def _coerce_list(val: Any) -> Any:
        if isinstance(val, str):
            stripped = val.strip()
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        return parsed
                except (TypeError, ValueError):
                    pass
        return val

    def _coerce_object(val: Any) -> Any:
        if isinstance(val, str):
            stripped = val.strip()
            if stripped.startswith("{"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        return parsed
                except (TypeError, ValueError):
                    pass
        return val

    diff_cursor = _coerce_object(diff_cursor)

    include_status = _coerce_bool(include_status)
    stage_all = _coerce_bool(stage_all)
    diff_stat = _coerce_bool(diff_stat)
    name_only = _coerce_bool(name_only)
    set_upstream = _coerce_bool(set_upstream)
    force_with_lease = _coerce_bool(force_with_lease)
    tags = _coerce_bool(tags)
    dry_run = _coerce_bool(dry_run)
    all = _coerce_bool(all)
    preview_only = _coerce_bool(preview_only)
    diff_reviewed = _coerce_bool(diff_reviewed)

    diff_paths = _coerce_list(diff_paths)
    add_paths = _coerce_list(add_paths)
    exclude_paths = _coerce_list(exclude_paths)
    allow_risky = _coerce_list(allow_risky)
    allow_risky_paths = _coerce_list(allow_risky_paths)
    refs = _coerce_list(refs)

    # Normalize new staging-validation params
    if _is_empty(preview_only):
        preview_only: None = None
    if _is_empty(risk_policy):
        risk_policy: None = None
    if _is_empty(exclude_paths):
        exclude_paths: None = None
    if _is_empty(allow_risky):
        allow_risky: None = None
    if _is_empty(allow_risky_paths):
        allow_risky_paths: None = None
    if _is_empty(diff_reviewed):
        diff_reviewed: None = None
    if _is_empty(stage_all):
        stage_all: None = None

    supplied: dict = {
        "add_paths": add_paths,
        "all": all,
        "message": message,
        "ref": ref,
        "remote": remote,
        "branch": branch,
        "set_upstream": set_upstream,
        "force_with_lease": force_with_lease,
        "tags": tags,
        "dry_run": dry_run,
        "count": count,
        "oneline": oneline,
        "decorate": decorate,
        "all_refs": all_refs,
        "path_regex": path_regex,
        "max_candidates": max_candidates,
        "per_file_diffs": per_file_diffs,
        "stash_operation": stash_operation,
        "stash_message": stash_message,
        "refs": refs,
        "blame_path": blame_path,
        "diff_stat": diff_stat,
        "name_only": name_only,
        "mode": mode,
        "diff_paths": diff_paths,
        "diff_cursor": diff_cursor,
        "include_status": include_status,
        "preview_only": preview_only,
        "risk_policy": risk_policy,
        "exclude_paths": exclude_paths,
        "allow_risky": allow_risky,
        "allow_risky_paths": allow_risky_paths,
        "diff_reviewed": diff_reviewed,
        "stage_all": stage_all,
    }
    applicable: dict = {
        "add": {
            "add_paths",
            "all",
            "preview_only",
            "risk_policy",
            "exclude_paths",
            "allow_risky",
            "allow_risky_paths",
            "diff_reviewed",
        },
        "unstage": {"add_paths"},
        "commit": {
            "message", "risk_policy", "allow_risky", "allow_risky_paths",
            "stage_all", "diff_reviewed", "exclude_paths",
        },
        "checkout": {"ref"},
        "push": {
            "remote",
            "ref",
            "set_upstream",
            "force_with_lease",
            "tags",
            "dry_run",
        },
        "pull": {"remote", "branch"},
        "log": {
            "count",
            "oneline",
            "decorate",
            "all_refs",
            "path_regex",
            "max_candidates",
            "per_file_diffs",
        },
        "stash": {"stash_operation", "stash_message"},
        "merge": {"refs"},
        "rebase": {"refs"},
        "branch": {"branch"},
        "blame": {"blame_path"},
    }
    if action == "diff":
        applicable["diff"] = {
            "diff_stat", "name_only", "mode", "diff_paths", "diff_cursor", "include_status",
        }
    invalid: list = [
        name
        for name, value in supplied.items()
        if not _is_empty(value) and name not in applicable.get(action, set())
    ]
    if invalid:
        raise ValueError(
            f"Fields not valid for action '{action}': {', '.join(invalid)}"
        )
    if action == "add" and all is True and add_paths is not None:
        raise ValueError(
            "all=true cannot be combined with add_paths; use either all=true or add_paths"
        )
    if action == "unstage" and not add_paths:
        raise ValueError("unstage requires one or more add_paths")
    if _is_empty(add_paths):
        add_paths: None = None
    if _is_empty(repo_path):
        repo_path: None = None
    if _is_empty(diff_paths):
        diff_paths: None = None
    if _is_empty(refs):
        refs: None = None
    if _is_empty(ref):
        ref: None = None
    if _is_empty(remote):
        remote: None = None
    if _is_empty(branch):
        branch: None = None
    if _is_empty(message):
        message: None = None
    if _is_empty(blame_path):
        blame_path: None = None
    if _is_empty(stash_operation):
        stash_operation: None = None
    if _is_empty(stash_message):
        stash_message: None = None
    if _is_empty(path_regex):
        path_regex: None = None

    args: list[str] = []
    if action == "add":
        args = list(add_paths or [])
    elif action == "unstage":
        args = list(add_paths or [])
    elif action == "commit":
        if message is not None:
            message = _sanitize_commit_message(message)
        if message is None or not message.strip():
            return {
                "supported": True,
                "error_code": "commit_message_required",
                "message": "No commit was created. Inspect all changes with git_manage(action='diff', mode='both', include_status=true), then provide a meaningful message field.",
                "hint": "Review the staged changes and call commit with a message that describes them.",
                "exit_code": 0,
            }
        args: list = ["-m", message]
    elif action == "checkout":
        if ref:
            args.append(ref)
    elif action == "pull":
        args: list = [x for x in (remote, branch) if x]
    elif action in ("merge", "rebase"):
        args = list(refs or [])
    elif action == "branch":
        args = [branch] if branch else []
    elif action == "stash":
        args = [stash_operation] if stash_operation else []
        if stash_message:
            args += ["-m", stash_message]
    elif action == "blame":
        args = [blame_path] if blame_path else []
    if action == "push":
        args = (
            (["-u"] if set_upstream else [])
            + (["--force-with-lease"] if force_with_lease else [])
            + (["--tags"] if tags else [])
            + (["--dry-run"] if dry_run else [])
            + ([remote] if remote else [])
            + ([ref] if ref else [])
        )
    if action == "log":
        if count is not None and count < 1:
            raise ValueError("count must be >= 1")
        if path_regex is None and (
            max_candidates is not None or per_file_diffs is not None
        ):
            raise ValueError("max_candidates and per_file_diffs require path_regex")
        for option, value in (
            ("max_candidates", max_candidates),
            ("per_file_diffs", per_file_diffs),
        ):
            if value is not None and value < 1:
                raise ValueError(f"{option} must be >= 1")
        if path_regex is not None:
            try:
                re.compile(path_regex)
            except re.error as exc:
                raise ValueError(f"Invalid regex for path_regex: {exc}") from exc
        args = (
            (["-n", str(count)] if count is not None else [])
            + (["--oneline"] if oneline else [])
            + (["--decorate"] if decorate else [])
            + (["--all"] if all_refs else [])
        )
        if path_regex is not None:
            args += [_LOG_REGEX_FLAG, path_regex]
        if max_candidates is not None:
            args += [_LOG_MAX_CANDIDATES_FLAG, str(max_candidates)]
        if per_file_diffs is not None:
            args += [_LOG_PER_FILE_DIFFS_FLAG, str(per_file_diffs)]
    if action == "diff":
        args = (["--stat"] if diff_stat else []) + (
            ["--name-only"] if name_only else []
        )
    if action not in (
        "status",
        "diff",
        "log",
        "add",
        "unstage",
        "commit",
        "push",
        "pull",
        "merge",
        "rebase",
        "checkout",
        "branch",
        "stash",
        "blame",
        "init",
    ):
        raise ValueError("Unsupported Git action")
    if action == "status" and args:
        raise ValueError("status accepts no args")
    if action == "init" and args:
        raise ValueError("init accepts no args")
    if action == "diff":
        cached_requested = "--cached" in args
        mode = mode or ("staged" if cached_requested else "unstaged")
        diff_paths = diff_paths or []
        if mode not in {"unstaged", "staged", "both"}:
            raise ValueError("mode must be unstaged, staged, or both")
    else:
        mode: str = "unstaged"
        diff_paths: list = []
    if action == "diff" and any(
        arg.startswith("-") and arg not in ("--cached", "--stat", "--name-only", "--")
        for arg in args
    ):
        bad = next(
            arg
            for arg in args
            if arg.startswith("-")
            and arg not in ("--cached", "--stat", "--name-only", "--")
        )
        raise ValueError(
            f"Unsupported diff option: '{bad}'. "
            "Allowed flags: --cached, --stat, --name-only, and '--' (separator before file paths)"
        )
    if action == "log" and any(
        arg.startswith("-")
        and arg not in ("-n", "--oneline", "--decorate", "--all", "--")
        and not re.fullmatch(r"-\d+", arg)
        for arg in args
    ):
        bad = next(
            arg
            for arg in args
            if arg.startswith("-")
            and arg not in ("-n", "--oneline", "--decorate", "--all", "--")
            and not re.fullmatch(r"-\d+", arg)
        )
        raise ValueError(
            f"Unsupported log option: '{bad}'. "
            "Allowed flags: -n <count>, -<count> (e.g. -3), --oneline, --decorate, --all, and '--' (separator before file paths)"
        )
    commit_message_hint: str | None = None
    if action == "commit":
        if (
            not args
            or "-m" not in args
            or args.count("-m") != 1
            or args.index("-m") == len(args) - 1
        ):
            raise ValueError("commit requires -m followed by a commit message")
        message_index = args.index("-m")
        commit_message = args[message_index + 1].strip()
        if not commit_message:
            raise ValueError("commit message cannot be blank")
        if _is_trivial_commit_subject(commit_message):
            raise ValueError(
                f"commit message '{commit_message}' is too generic; describe what "
                "changed with an imperative summary such as 'add login validation'"
            )
        commit_message_hint = _commit_message_hint_for(commit_message)
        if any(
            arg.startswith("-") for arg in args[:message_index] if arg != "-a"
        ) or any(arg.startswith("-") for arg in args[message_index + 2 :]):
            raise ValueError("Only -a and -m commit options are accepted")
    add_all = action == "add" and (all is True or not add_paths)
    if action in {"add", "unstage"} and (any(arg.startswith("-") for arg in args) or "all" in args):
        raise ValueError(
            f"{action} add_paths must be repository-relative paths; CLI flags such as --all are not valid path values."
            + (" Use all=true to stage all changes." if action == "add" else "")
        )
    if action == "push":
        allowed_push_flags: set = {
            "-u",
            "--set-upstream",
            "--force-with-lease",
            "--tags",
            "--dry-run",
        }
        positional: list = [arg for arg in args if not arg.startswith("-")]
        bad = next(
            (
                arg
                for arg in args
                if arg.startswith("-") and arg not in allowed_push_flags
            ),
            None,
        )
        if bad:
            raise ValueError(
                f"Unsupported push option: '{bad}'. Allowed flags: -u, --set-upstream, --force-with-lease, --tags, --dry-run"
            )
        if len(positional) > 2:
            raise ValueError("push accepts at most a remote and optional refspec")
    if action == "pull":
        if len(args) > 2 or any(arg.startswith("-") for arg in args):
            raise ValueError(
                "pull accepts at most a remote and branch, with no options"
            )
    if action in ("merge", "rebase"):
        if not args or any(arg.startswith("-") for arg in args):
            raise ValueError(
                f"{action} requires one or more refs and accepts no options"
            )
    if action == "checkout" and (len(args) != 1 or args[0].startswith("-")):
        raise ValueError("checkout requires exactly one branch or ref")
    if action == "branch" and (
        len(args) > 1 or (args and args[0].startswith("-") and args[0] != "--list")
    ):
        raise ValueError("branch accepts no args, --list, or one new branch name")
    if action == "stash" and (
        not args or args[0] not in {"list", "push", "pop", "apply", "drop"}
    ):
        raise ValueError("stash requires list, push, pop, apply, or drop")
    if action == "blame" and len(args) != 1:
        raise ValueError("blame requires exactly one workspace-relative file path")
    for arg in args:
        if arg.startswith(("../", "/", "~/")) or "/../" in arg or arg == "..":
            try:
                inside(arg)
            except ValueError:
                return {
                    "supported": True,
                    "error_code": "path_escape",
                    "message": path_escape_message(arg),
                    "path": arg,
                    "exit_code": 1,
                }

    git = shutil.which("git")
    if not git:
        return {
            "supported": False,
            "error_code": "git_unavailable",
            "message": "Git is not installed or is unavailable on PATH.",
            "hint": "Install Git and confirm `git --version` works in this environment.",
            "exit_code": 127,
        }

    if action == "init":
        if repo_path:
            # Allow init in a specific subdirectory instead of always using workspace root.
            try:
                init_path = inside(repo_path)
            except ValueError:
                return {
                    "supported": True,
                    "error_code": "path_escape",
                    "message": path_escape_message(repo_path),
                    "path": repo_path,
                    "exit_code": 1,
                }
            init_path.mkdir(parents=True, exist_ok=True)
            if not init_path.is_dir():
                raise ValueError(f"repo_path for init must be a directory: {repo_path}")
        else:
            init_path = inside(".")
        _refresh_inventory(target_mcp, force=True)
        if _DISCOVERY_ERRORS:
            return {
                "supported": True,
                "error_code": "repository_discovery_incomplete",
                "message": "Cannot initialize because repository discovery could not scan the whole workspace.",
                "hint": "Retry after narrowing --root or fixing unreadable directories, then run git_manage status.",
                "exit_code": 1,
            }
        for repository in _REPOSITORIES or ():
            repo_abs = inside(repository).resolve()
            try:
                init_path.resolve().relative_to(repo_abs)
            except ValueError:
                continue
            raise ValueError(
                f"Cannot initialize inside existing repository '{repository}'"
            )
        result = run_process([git, "init"], cwd=init_path)
        if result["exit_code"] == 0:
            (init_path / "test").mkdir(exist_ok=True)
            (init_path / "tmp").mkdir(exist_ok=True)
            _maintain_gitignore(init_path)
            staged_defaults = run_process(
                [git, "add", "--", ".gitignore"], cwd=init_path
            )
            commit_result = (
                run_process(
                    [git, "commit", "-m", "chore: add repository defaults"],
                    cwd=init_path,
                )
                if staged_defaults.get("exit_code") == 0
                else staged_defaults
            )
            new_repositories, new_errors = discover_repositories()
            _set_inventory(new_repositories, new_errors)
            _update_tool_description(target_mcp, _tool_description())
            if commit_result.get("exit_code") != 0:
                return {
                    "supported": True,
                    "initialized": True,
                    "exit_code": commit_result.get("exit_code", 1),
                    "stdout": result.get("stdout", ""),
                    "stderr": commit_result.get("stderr", ""),
                    "commit_failure": commit_result,
                    "message": "Git initialization succeeded, but the repository defaults commit failed.",
                    "hint": "Configure Git user.name and user.email if needed, then run git add -- .gitignore and git commit -m 'chore: add repository defaults'.",
                }
            result["defaults_commit"] = "chore: add repository defaults"
        return _route_failure_to_stderr(result)

    # Fast path: when repo_path is explicitly given and a .git marker exists there,
    # bypass the potentially slow workspace-wide discovery scan entirely.
    if repo_path:
        try:
            selected_path = inside(repo_path, must_exist=True)
        except ValueError:
            return {
                "supported": True,
                "error_code": "path_escape",
                "message": path_escape_message(repo_path),
                "path": repo_path,
                "exit_code": 1,
            }
        except FileNotFoundError:
            return {
                "supported": True,
                "error_code": "not_found",
                "message": f"Repository path not found: {repo_path}",
                "path": repo_path,
                "exit_code": 1,
            }
        relative_path = selected_path.relative_to(inside(".")).as_posix() or "."
        if _git_marker(selected_path):
            # .git confirmed — skip discovery, proceed directly to git call.
            pass
        else:
            # No .git marker — fall back to discovery for a meaningful error.
            if _REPOSITORIES is None or _DISCOVERY_ROOT != inside("."):
                _refresh_inventory(target_mcp)
            if relative_path not in (_REPOSITORIES or ()):
                _refresh_inventory(target_mcp, force=True)
                if relative_path not in (_REPOSITORIES or ()):
                    raise ValueError(
                        f"'{relative_path}' is not a recognised Git repository. "
                        "Discovered repositories: "
                        + (
                            ", ".join(f"'{p}'" for p in (_REPOSITORIES or ()))
                            or "(none)"
                        )
                    )
    else:
        # No repo_path — must run discovery to select the right repo.
        if _REPOSITORIES is None or _DISCOVERY_ROOT != inside("."):
            _refresh_inventory(target_mcp)
        if _DISCOVERY_ERRORS and not _REPOSITORIES:
            return {
                "supported": True,
                "error_code": "repository_discovery_incomplete",
                "message": "Cannot select a Git repository because workspace discovery was incomplete.",
                "hint": "Fix unreadable workspace add_paths or provide repo_path explicitly if known.",
                "exit_code": 1,
            }
        if len(_REPOSITORIES) > 1:
            raise ValueError(
                "repo_path is required when multiple repositories are available: "
                + ", ".join(_REPOSITORIES)
            )
        relative_path = _REPOSITORIES[0] if _REPOSITORIES else "."
        selected_path = inside(relative_path, must_exist=True)

    check = run_process([git, "rev-parse", "--is-inside-work-tree"], cwd=selected_path)
    if check["stderr"].startswith("Failed to start process:"):
        return {
            "supported": False,
            "error_code": "git_unavailable",
            "message": "Git could not be started.",
            "hint": "Check PATH and permissions, then run `git --version` in the same shell.",
            "exit_code": check["exit_code"],
        }
    if check["exit_code"] != 0 or check["stdout"].strip() != "true":
        if "not a git repository" in check["stderr"].lower():
            return {
                "supported": True,
                "error_code": "not_a_git_repository",
                "message": "The selected workspace path is not inside a Git repository.",
                "hint": "Run git_manage action='status' at the repository root, or use action='init' if this workspace should be initialized.",
                "exit_code": check["exit_code"] or 128,
            }
        return {
            "supported": True,
            "error_code": "git_repository_check_failed",
            "message": "Could not verify that the selected workspace path is a Git repository.",
            "hint": "Run git_manage action='status' and inspect stderr for Git diagnostics.",
            "exit_code": check["exit_code"] or 1,
        }
    if action == "checkout":
        ref = args[0]
        resolved = run_process(
            [git, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            cwd=selected_path,
        )
        if resolved["exit_code"] != 0:
            # Allow DWIM checkout of a branch that exists only as a remote-tracking ref.
            remote = run_process(
                [git, "for-each-ref", "--format=%(refname)", f"refs/remotes/*/{ref}"],
                cwd=selected_path,
            )
            if remote["exit_code"] != 0 or not remote["stdout"].strip():
                return {
                    "supported": True,
                    "error_code": "not_a_ref",
                    "message": (
                        f"'{ref}' is not a branch, tag, or commit. checkout only switches refs; "
                        "restoring file contents is not supported because it discards uncommitted edits."
                    ),
                    "hint": "Check available refs with git_manage(action='log', oneline=True, count=20).",
                    "exit_code": 1,
                }
        # '--' forces git to treat the argument as a ref, never as a file path.
        return _route_failure_to_stderr(
            run_process([git, "checkout", ref, "--"], cwd=selected_path)
        )
    if action in ("pull", "merge", "rebase"):
        state = _run_git_parsed(
            [git, "status", "--porcelain", "--untracked-files=all"], cwd=selected_path
        )
        if state["exit_code"] != 0:
            return _route_failure_to_stderr(state)
        if state.get("stdout", "").strip():
            return {
                "supported": True,
                "error_code": "dirty_worktree",
                "message": f"Cannot {action}: the worktree has staged, unstaged, or untracked changes.",
                "stdout": "",
                "stderr": "Worktree must be clean before this action.",
                "exit_code": 1,
            }
    # Resolve file operands explicitly from the selected repository. This avoids
    # Git's cwd-dependent interpretation changing when repo_path is supplied.
    git_args = list(args)
    if add_all:
        git_args: list = ["--all"]
    if action == "log":
        # Rewrite the -<N> shorthand (e.g. -3) to ['-n', '3']; anything after '--' is a path.
        sep = git_args.index("--") if "--" in git_args else len(git_args)
        git_args = [
            part
            for a in git_args[:sep]
            for part in (["-n", a[1:]] if re.fullmatch(r"-\d+", a) else [a])
        ] + git_args[sep:]
    if action == "diff":
        git_args: list = [arg for arg in git_args if arg != "--cached"]
        if mode == "staged":
            git_args.insert(0, "--cached")
        elif mode == "both":
            # Both passes are combined below so staged and unstaged raw text is preserved.
            pass
        # The cursor's file must always be included in the diff output even when
        # the caller pages with diff_paths=next_diff_paths (which excludes it);
        # otherwise a resumed tail can never be emitted or marked complete.
        _cursor_path = (
            diff_cursor.get("path") if isinstance(diff_cursor, dict) else None
        )
        _diff_paths_effective = list(diff_paths) if diff_paths else []
        if isinstance(_cursor_path, str) and _cursor_path and _cursor_path not in _diff_paths_effective:
            _diff_paths_effective.append(_cursor_path)
        if _diff_paths_effective:
            separator = git_args.index("--") if "--" in git_args else len(git_args)
            git_args = git_args[:separator] + [
                "--",
                *(git_args[separator + 1 :] if separator < len(git_args) else []),
                *_diff_paths_effective,
            ]
    path_indexes: list = []
    if action in ("add", "unstage") and not add_all:
        path_indexes = list(range(len(git_args)))
    elif action == "diff" and "--" in git_args:
        separator = git_args.index("--")
        path_indexes = list(range(separator + 1, len(git_args)))
    elif action == "blame":
        path_indexes: list = [0]
    for index in path_indexes:
        raw = Path(git_args[index]).expanduser()
        resolved = (raw if raw.is_absolute() else selected_path / raw).resolve()
        try:
            resolved.relative_to(selected_path.resolve())
        except ValueError:
            return {
                "supported": True,
                "error_code": "path_escape",
                "message": path_escape_message(git_args[index]),
                "path": git_args[index],
                "exit_code": 1,
            }
        if not resolved.exists() and not (
            action == "diff" and resolved.parent.exists()
        ):
            # A deleted tracked path is still a valid operand for `git add`:
            # Git stages its removal from the index. Filesystem existence alone
            # cannot distinguish that case from a typo, so ask the index.
            tracked_deleted: bool = False
            if action in {"add", "unstage"}:
                relative = resolved.relative_to(selected_path.resolve()).as_posix()
                tracked = run_process(
                    [git, "ls-files", "--error-unmatch", "--", relative],
                    cwd=selected_path,
                )
                tracked_deleted = tracked.get("exit_code") == 0
            if tracked_deleted:
                git_args[index] = str(resolved)
                continue
            return {
                "supported": True,
                "error_code": "not_found",
                "message": f"Git path not found: {git_args[index]}",
                "path": git_args[index],
                "exit_code": 1,
            }
        git_args[index] = str(resolved)
    staged_diff_summary: dict[str, Any] | None = None
    if action == "add":
        _maintain_gitignore(selected_path)
        # Include maintained defaults explicitly; Git stages only these add_paths.
        if (
            not add_all
            and ".gitignore" not in git_args
            and str(selected_path / ".gitignore") not in git_args
        ):
            git_args.append(str(selected_path / ".gitignore"))

        # --- Staging validation integration ---
        # Both full-add and selected-path calls use the same policy gate.  A
        # selected path is passed as an inclusion set so validation cannot
        # accidentally stage unrelated files.
        _auth_rejected: dict[str, str] = {}
        try:
            _policy = PolicyManager.parse_policy(risk_policy or "balanced")
            _policy_override = PolicyManager.load_override(selected_path)
            _classifier = FileClassifier(
                selected_path, policy_override=_policy_override
            )
            _orchestrator = StagingOrchestrator(
                repo_root=selected_path,
                classifier=_classifier,
                policy=_policy,
            )
            _authorized_risky, _auth_rejected = _resolve_authorized_risky(
                git, selected_path, allow_risky_paths
            )
            _staging_result = _orchestrator.prepare_staging(
                preview_only=bool(preview_only),
                authorized_paths=_authorized_risky,
                exclude_paths=list(exclude_paths) if exclude_paths else None,
                allow_risky=list(allow_risky) if allow_risky else None,
                include_paths=(
                    None
                    if add_all
                    else [*(add_paths or []), ".gitignore"]
                ),
            )

            if _staging_result is not None:
                if preview_only:
                    if _staging_result.outcome == "blocked":
                        preview_hint = (
                            "Preview only — no files were staged. "
                            "Staging is blocked by files in blocked_files; remove sensitive content, "
                            "add them to .gitignore, or pass exclude_paths before staging."
                        )
                    elif _staging_result.outcome == "review":
                        preview_hint = (
                            "Preview only — no files were staged. "
                            "Review files_requiring_review, then call again with preview_only=False "
                            "(or pass exclude_paths / allow_risky) to execute staging."
                        )
                    else:
                        preview_hint = (
                            "Preview only — no files were staged. "
                            "Call again with preview_only=False to execute staging."
                        )
                    # Return classification preview without staging
                    return {
                        "supported": True,
                        "preview": True,
                        "outcome": _staging_result.outcome,
                        **_inline_paths("safe_staging_set", _staging_result.safe_staging_set),
                        "excluded_files": _staging_result.excluded_files,
                        "files_requiring_review": [
                            f.to_dict() for f in _staging_result.files_requiring_review
                        ],
                        "blocked_files": [
                            f.to_dict() for f in _staging_result.blocked_files
                        ],
                        "already_staged": _staging_result.already_staged,
                        "exit_code": 0,
                        "hint": preview_hint,
                    }

                if not _staging_result.is_safe_to_stage():
                    return _staging_blocked_response(
                        _staging_result.blocked_files,
                        _staging_result.excluded_files,
                        _staging_result.outcome,
                        _auth_rejected,
                    )

                # Staging was already executed by orchestrator — skip raw git add below
                _path_a_result: dict = {
                    "supported": True,
                    "exit_code": 0,
                    "stdout": "",
                    "stderr": "",
                    "outcome": _staging_result.outcome,
                    "staged_count": len(_staging_result.safe_staging_set or []),
                    "excluded_files": _staging_result.excluded_files,
                    "files_requiring_review": [
                        f.to_dict() for f in _staging_result.files_requiring_review
                    ],
                    # Totals always; the per-file list only for small sets
                    # (staged_diff_summary carries it exactly once).
                    "staged_diff_summary": _staged_diff_summary(git, selected_path),
                }
                if _orchestrator.authorized_risky:
                    _path_a_result["authorized_risky"] = list(_orchestrator.authorized_risky)
                if _auth_rejected:
                    _path_a_result["unauthorized_risky_paths"] = dict(_auth_rejected)
                if not diff_reviewed and not _diff_review_recorded(git, selected_path):
                    _path_a_result["hint"] = _ADD_FOLLOWUP_HINT
                # Provide a git_state snapshot so task_context does not mark state stale.
                try:
                    _snap = _status_snapshot(git, selected_path)
                    if _snap is not None:
                        _path_a_result["git_state"] = _derive_git_state(
                            _snap, _git_state_now_iso(), None, action="add"
                        )
                except Exception as _add_state_err:  # noqa: BLE001
                    logger.warning("post-add Git state refresh failed: %s", _add_state_err)
                return _path_a_result

        except ValidationError as exc:
            # execute_staging raises when the outcome is blocked.
            return _staging_blocked_response(
                exc.blocked_files, rejected_authorizations=_auth_rejected
            ) | {"reason": exc.reason}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Staging validation error (failing closed): %s", exc)
            return {
                "supported": True,
                "error_code": "validation_error",
                "message": f"Staging blocked due to validation error: {exc}",
                "hint": "Resolve the validation error before retrying git_manage(action='add').",
                "exit_code": 1,
            }

    elif action == "commit":
        _used_auth: set[str] = set()
        # --- Validation gate integration (Task 4.6) ---
        try:
            _policy = PolicyManager.parse_policy(risk_policy or "balanced")
            _policy_override = PolicyManager.load_override(selected_path)
            _classifier = FileClassifier(
                selected_path, policy_override=_policy_override
            )
            _gate = ValidationGate(
                repo_root=selected_path,
                classifier=_classifier,
                policy=_policy,
            )
            _authorized_risky, _auth_rejected = _resolve_authorized_risky(
                git, selected_path, allow_risky_paths
            )
            _gate.validate_commit(
                allow_risky=list(allow_risky) if allow_risky else None,
                authorized_paths=_authorized_risky,
            )
            _used_auth |= set(_gate.authorized_risky)
        except ValidationError as exc:
            _gate_resp = exc.to_dict() | {"exit_code": 1, "supported": True}
            if _auth_rejected:
                _gate_resp["unauthorized_risky_paths"] = dict(_auth_rejected)
            return _gate_resp
        except Exception as exc:  # noqa: BLE001
            logger.exception("Validation gate internal error: %s", exc)
            return {
                "supported": True,
                "error_code": "validation_gate_error",
                "message": "Commit blocked due to validation gate internal error.",
                "exit_code": 1,
            }

        # --- Review ledger gate: enforce review completeness before committing. ---
        # Applies to BOTH the manual add+commit path and stage_all=True commits,
        # and can no longer be bypassed by diff_reviewed=True: the flag is now an
        # assertion the server verifies against the ledger. A commit is rejected
        # when any eligible path was never reviewed, was truncated out of the last
        # diff, or was untracked and never shown. Fail-open for diff_reviewed=True
        # only when the session ledger has no record at all (no diff ran in this
        # process); the pre-existing gate (no diff_reviewed) still applies then.
        _session_id = str(support.SESSION_ID or "")
        if _session_id:
            from .review_ledger import get_review_ledger
            _ledger = get_review_ledger(_session_id)
            _ledger_has_records = not _ledger.is_empty()
            # An in-progress paginated review must be finished before committing,
            # even when every file seen so far is complete.
            _pending_page = _ledger.pending_page()
            if _pending_page and (_pending_page.get("paths") or _pending_page.get("cursor")):
                _pending_paths = list(_pending_page.get("paths") or [])
                _pending_cursor = _pending_page.get("cursor") or {}
                if isinstance(_pending_cursor, dict) and _pending_cursor.get("path"):
                    _pending_paths = sorted(
                        set(_pending_paths) | {_pending_cursor["path"]}
                    )
                # A file with a live diff_cursor means its tail was never shown;
                # a next_diff_paths list may merely be digest leftovers. Only
                # block on a cursor or on paths the ledger still reports
                # unreviewed (so a completed digest never deadlocks). A digest
                # review satisfies `review_status` as complete, so digest pages
                # never block here even when next_diff_paths lingers.
                _pending_unreviewed = [
                    p
                    for p in _pending_paths
                    if _ledger.review_status(p) not in {"complete", "digest"}
                ]
                _cursor_path = (
                    _pending_cursor.get("path")
                    if isinstance(_pending_cursor, dict)
                    else None
                )
                # A cursor only blocks when its file is still unreviewed. An
                # oversized file already covered by a complete digest was
                # inspected deliberately; a leftover cursor from that look must
                # not re-open the gate.
                _cursor_live = bool(
                    _cursor_path
                    and _ledger.review_status(_cursor_path) not in {"complete", "digest"}
                )
                if not _cursor_live and not _pending_unreviewed:
                    _pending_page = None
            if _pending_page and (_pending_page.get("paths") or _pending_page.get("cursor")):
                _pending_paths = list(_pending_page.get("paths") or [])
                _pending_cursor = _pending_page.get("cursor") or {}
                if isinstance(_pending_cursor, dict) and _pending_cursor.get("path"):
                    _pending_paths = sorted(
                        set(_pending_paths) | {_pending_cursor["path"]}
                    )
                return {
                    "supported": True,
                    "error_code": "unreviewed_truncated_files",
                    "error": (
                        "unreviewed_truncated_files: diff review is paginated and "
                        f"{len(_pending_paths)} path(s) remain unreviewed. Continue "
                        "until next_diff_paths is null."
                    ),
                    "unreviewed_files": _pending_paths,
                    "omitted_files": {p: "truncated" for p in _pending_paths},
                    "next_diff_paths": list(_pending_page.get("paths") or []),
                    "diff_cursor": _pending_page.get("cursor"),
                    "hint": (
                        "Continue the paginated review: call git_manage(action='diff', "
                        "diff_paths=next_diff_paths, diff_cursor=<returned cursor>) until "
                        "next_diff_paths is null and review_complete is true; then commit."
                    ),
                    "exit_code": 1,
                }
            # Gate runs whenever the ledger has records (a diff ran). On an empty
            # ledger, only the legacy manual add+commit path (no stage_all, no
            # diff_reviewed) is gated — preserving fresh-session stage_all flows.
            if _ledger_has_records or (not diff_reviewed and not bool(stage_all)):
                # Gather eligible paths: staged names, plus (for stage_all) the
                # working-tree changed + untracked paths that staging would pick up.
                _staged_r = _run_git_parsed(
                    [git, "diff", "--cached", "--name-only", "-z"], cwd=selected_path
                )
                _eligible: set[str] = {
                    f for f in (_staged_r.get("stdout") or "").split("\0") if f
                }
                if bool(stage_all):
                    _wt_r = _run_git_parsed(
                        [git, "status", "--porcelain=v1", "-z", "--untracked-files=all"],
                        cwd=selected_path,
                    )
                    if _wt_r.get("exit_code") != 0 or _staged_r.get("exit_code") != 0:
                        return {
                            "supported": True,
                            "error_code": "git_state_unreadable",
                            "error": (
                                "Could not read the complete git status for the review "
                                f"gate: {_wt_r.get('error') or _wt_r.get('stderr') or ''}"
                            ).strip(),
                            "exit_code": 1,
                        }
                    _wt_status = _parse_status_v1_z(_wt_r.get("stdout") or "")
                    _eligible |= (
                        set(_wt_status["staged"])
                        | set(_wt_status["modified"])
                        | set(_wt_status["deleted"])
                        | set(_wt_status["untracked"])
                        | {dest for _src, dest in _wt_status["renamed"]}
                    )
                    _eligible.discard("")
                    # Same matcher the staging orchestrator uses, so the review
                    # gate and staging always agree on what is excluded.
                    _eligible = {
                        p for p in _eligible
                        if _match_exclude_pattern(p, list(exclude_paths or [])) is None
                    }
                if _eligible:
                    # Gather current blob SHAs so the ledger can detect post-review
                    # modifications. For stage_all the reviewed content is the
                    # WORKTREE (staging picks it up), so compare worktree blobs;
                    # otherwise compare the index blob.
                    _current_shas = _path_blob_shas(
                        git, selected_path, sorted(_eligible), worktree=bool(stage_all)
                    )
                    _unreviewed = _ledger.unreviewed_paths(
                        _eligible,
                        current_shas=_current_shas,
                        current_head=_head_sha(git, selected_path),
                    )
                    _omitted = {
                        p: r for p, r in _ledger.omitted_paths().items() if p in _eligible
                    }
                    if _unreviewed or _omitted:
                        # Keep the legacy error code for pure never-reviewed cases;
                        # use the truncated variant when omissions also blocked it.
                        _gate_code = (
                            "unreviewed_truncated_files" if _omitted else "unreviewed_staged_files"
                        )
                        return {
                            "supported": True,
                            "error_code": _gate_code,
                            "error": (
                                f"{_gate_code}: {len(_unreviewed)} path(s) were never "
                                f"reviewed via diff and {len(_omitted)} path(s) were omitted/truncated "
                                "from the last diff review"
                            ),
                            "unreviewed_files": _unreviewed,
                            "omitted_files": _omitted,
                            "hint": (
                                "Large change sets are reviewed automatically: call "
                                "git_manage(action='diff', mode='both') to get a complete digest "
                                "(review_mode='digest_complete') covering every changed file plus a "
                                "risk audit. Inspect only risky_files with diff_paths, then commit "
                                "with diff_reviewed=True. Never inspect every file one-by-one."
                            ),
                            "exit_code": 1,
                        }

        # --- stage_all: run staging orchestrator before committing ---
        if bool(stage_all):
            _sa_orchestrator = StagingOrchestrator(
                repo_root=selected_path,
                classifier=_classifier,
                policy=_policy,
            )
            # Reuse the diff review's classification when the worktree is
            # provably unchanged since (same HEAD, status and file stats); any
            # mismatch means a full re-classification, exactly as before.
            _sa_cached = None
            if _session_id:
                from .review_ledger import get_review_ledger as _grl
                _sa_key = _worktree_snapshot_key(
                    git, selected_path, _policy_override
                )
                if _sa_key is not None:
                    _sa_cached = _grl(_session_id).snapshot_classifications(_sa_key)
            try:
                _sa_result = _sa_orchestrator.prepare_staging(
                    preview_only=False,
                    exclude_paths=list(exclude_paths) if exclude_paths else None,
                    allow_risky=list(allow_risky) if allow_risky else None,
                    include_paths=None,
                    authorized_paths=_authorized_risky,
                    cached_classifications=_sa_cached,
                )
            except ValidationError as exc:
                # execute_staging raises when the outcome is blocked; surface the
                # same structured payload as `add` instead of a generic tool_error.
                return _staging_blocked_response(
                    exc.blocked_files, rejected_authorizations=_auth_rejected
                ) | {"reason": exc.reason}
            except Exception as exc:  # noqa: BLE001
                logger.exception("stage_all staging failed: %s", exc)
                return {
                    "supported": True,
                    "error_code": "staging_failed",
                    "message": f"Staging failed before commit: {exc}",
                    "hint": "Inspect the repository state with git_manage(action='status') before retrying.",
                    "exit_code": 1,
                }
            _used_auth |= set(_sa_orchestrator.authorized_risky)
            if _sa_result is None:
                # Orchestrator declined — fall through to raw git add
                _add_proc = run_process([git, "add", "-A"], cwd=selected_path)
                if _add_proc.get("exit_code", 0) != 0:
                    return {
                        "error": "staging failed",
                        "detail": _add_proc.get("stderr", ""),
                        "exit_code": 1,
                        "supported": True,
                    }
            # else: orchestrator staged successfully (a blocked outcome raises
            # ValidationError above), proceed to commit

        # Capture the exact staged snapshot before the commit empties the index.
        staged_diff_summary = _staged_diff_summary(git, selected_path)

        # Safety gate: when staging all changes, detect CRLF-only staged files
        # that have never been shown in a diff and would be committed silently.
        # Uses --numstat --ignore-cr-at-eol to avoid materialising a full unified
        # diff (which can exceed the 256 KB cap for large files).
        if stage_all:
            # Two captures (down from four): --name-status -z lists EVERY staged
            # path (CRLF-only files have no numstat entry) with its status code;
            # --numstat -z --ignore-cr-at-eol lists paths with real non-CRLF
            # content changes. Non-modify codes (A/D/R/C/T) are never CRLF-only.
            _chk_name_status = _run_git_parsed(
                [git, "diff", "--cached", "--name-status", "-z"],
                cwd=selected_path,
            )
            _chk_numstat_cr = _run_git_parsed(
                [git, "diff", "--cached", "--numstat", "-z", "--ignore-cr-at-eol"],
                cwd=selected_path,
            )
            if _chk_name_status.get("exit_code") == 0 and _chk_numstat_cr.get("exit_code") == 0:
                _name_status = _parse_name_status_z(
                    _chk_name_status.get("stdout") or ""
                )
                _all_staged = {p for _c, p in _name_status if p}
                _crlf_numstat, _ = _parse_numstat_z(
                    _chk_numstat_cr.get("stdout") or ""
                )
                # Files with real non-CRLF content changes appear with non-zero
                # counts; binary files show "-" (always a real change).
                _real_changed: set[str] = set()
                for _ns_path, _ns_stat in _crlf_numstat.items():
                    _ns_m = re.match(r"(\d+) insertions\(\+\), (\d+) deletions\(-\)", _ns_stat)
                    if _ns_m is None or _ns_m.group(1) != "0" or _ns_m.group(2) != "0":
                        _real_changed.add(_ns_path)
                # Only Modified files with zero numstat counts are CRLF-only
                # candidates. Mode-only changes surface as "M" in name-status,
                # so consult --summary's mode-change lines when available.
                _non_modify_files = {
                    p for code, p in _name_status
                    if p and code[:1] in ("A", "D", "R", "C", "T")
                }
                _chk_summary = run_process(
                    [git, "diff", "--cached", "--summary"],
                    cwd=selected_path,
                )
                if _chk_summary.get("exit_code") == 0:
                    for _sum_line in (_chk_summary.get("stdout") or "").splitlines():
                        if "mode change" in _sum_line.lower():
                            _sum_parts = _sum_line.strip().split()
                            if _sum_parts:
                                _non_modify_files.add(_unquote_git_path(_sum_parts[-1]))
                _crlf_staged = sorted(
                    f for f in (_all_staged - _real_changed - _non_modify_files) if f
                )
                if _crlf_staged and not diff_reviewed:
                    # Atomic: undo staging before returning so the index is unchanged.
                    _restore = run_process([git, "restore", "--staged", "."], cwd=selected_path)
                    if _restore.get("exit_code", 0) != 0:
                        run_process([git, "reset", "HEAD"], cwd=selected_path)
                    _all_crlf = len(_crlf_staged) == len(_all_staged) and bool(_all_staged)
                    return {
                        "supported": True,
                        "error_code": "unreviewed_truncated_files",
                        "error": f"unreviewed_truncated_files: {len(_crlf_staged)} staged file(s) have only line-ending/whitespace changes and were not shown in the diff",
                        "truncated_files": _crlf_staged,
                        "all_changes_crlf_or_whitespace_only": _all_crlf,
                        "hint": (
                            "These staged files contain only line-ending/whitespace changes and were not "
                            "shown in the diff. Review them with git_manage(action='diff', diff_paths=[...]) "
                            "then reissue git_manage(action='commit', ..., diff_reviewed=True), "
                            "or exclude them with exclude_paths=[...]."
                        ),
                        "exit_code": 1,
                    }

    if action == "diff":
        # Capture budget, not a display budget: sized so realistic large diffs
        # are captured whole. Truncation is done structure-aware below, never by
        # slicing the raw serialized string.
        _diff_max_bytes = 8 * 1024 * 1024
        _ACTIVE_DIFF_MAX_CHARS = 20 * 1024  # stdout budget (response cap is 24 KB)
        _ACTIVE_DIFF_MAX_RESPONSE_CHARS = 24 * 1024  # whole-response hard cap
        _DIFF_FILE_PREVIEW_LINES = 80  # per-file section line cap
        _DIFF_FILE_PREVIEW_CHARS = 2000  # per-file section char cap
        # Cap on untracked-file preview CONTENT size (not count). Every untracked
        # file gets a preview entry so it is reviewable; only the preview text is
        # bounded, so a large untracked set never deadlocks and never blows the
        # response budget. (_UNTRACKED_PREVIEW_LIMIT is set after _untracked_all.)
        _UNTRACKED_PREVIEW_TOTAL_CHARS = 12 * 1024
        # Path-scoping args used by every diff capture ([] for a bulk review).
        _name_args_base = [arg for arg in git_args if arg != "--cached"]
        # Path-scope detection: when no `--` separator is present the whole
        # change set is in scope, so the status snapshot must drive the name
        # sets. When explicit paths are supplied the diff --numstat header is
        # the authority instead (git status ignores pathspecs), which also keeps
        # cursor-resume semantics intact.
        _path_scoped = "--" in git_args

        # Step A: one porcelain v2 status snapshot (names + branch facts +
        # untracked). This replaces the separate `diff --name-only` calls for
        # staged/unstaged and the standalone porcelain v1 status call.
        _untracked_all: list[str] = []
        _status_v2: dict[str, Any] = {}
        _staged_names_set: set[str] = set()
        _unstaged_names_set: set[str] = set()
        if not _path_scoped:
            _status_r = _run_git_parsed(
                [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all", "-z"],
                cwd=selected_path,
            )
            if _status_r.get("exit_code") == 0:
                _status_v2 = _parse_status_v2_z(_status_r.get("stdout") or "")
                _untracked_all = list(_status_v2.get("untracked") or [])

        # Step A2: run the diff captures. Both mode="both" passes run
        # concurrently (two subprocesses), each capturing --numstat and the patch
        # in one call. --numstat gives unquoted FULL paths, so stat_summary keys
        # can never be truncated to an abbreviated `--stat` form.
        # On path-scoped pages include --raw so CRLF-only files (absent from
        # numstat, and therefore from the hunk output) are still named and
        # classified exactly as the old --name-only derivation did.
        _raw_args = ["--raw", "-z"] if _path_scoped else []
        _diff_cmd_staged = [
            git, "diff", "--cached", *_raw_args, "--numstat", "-z", "--stat", "-p",
            "--ignore-cr-at-eol", "--diff-filter=d", *_name_args_base,
        ]
        _diff_cmd_unstaged = [
            git, "diff", *_raw_args, "--numstat", "-z", "--stat", "-p",
            "--ignore-cr-at-eol", "--diff-filter=d", *_name_args_base,
        ]
        stat_map: dict[str, dict[str, str]] = {"staged": {}, "unstaged": {}}
        stat_lines: list[str] = []
        if mode == "both":
            # Capture each pass fully: a per-pass byte cap silently drops files
            # once it is hit, so the model can be blocked from ever reviewing the
            # tail of the change set (the audit's core failure mode). The
            # structure-aware budgeter below is the single truncation authority.
            _half_max = _diff_max_bytes
            # Capture the caller's context (workspace root + routed timeout) on
            # this thread; pool threads start with an empty context, so copying
            # it inside the worker would lose the context-local workspace root.
            _caller_context = contextvars.copy_context()

            def _run_capture(cmd: list[str]) -> dict:
                return _caller_context.copy().run(
                    run_process, cmd, cwd=selected_path, max_output_bytes=_half_max
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as _pool:
                _fut_staged = _pool.submit(_run_capture, _diff_cmd_staged)
                _fut_unstaged = _pool.submit(_run_capture, _diff_cmd_unstaged)
                staged = _fut_staged.result()
                unstaged = _fut_unstaged.result()
            _staged_raw = staged.get("stdout") or ""
            _unstaged_raw = unstaged.get("stdout") or ""
            _staged_ns, _staged_stat, _staged_diff = _parse_combined_diff_capture(
                _staged_raw
            )
            _unstaged_ns, _unstaged_stat, _unstaged_diff = _parse_combined_diff_capture(
                _unstaged_raw
            )
            stat_map["staged"] = _staged_ns
            stat_map["unstaged"] = _unstaged_ns
            result: dict = {
                "stdout": _staged_diff + _unstaged_diff,
                "stderr": staged.get("stderr", "") + unstaged.get("stderr", ""),
                "exit_code": staged.get("exit_code", 1) or unstaged.get("exit_code", 1),
                "stdout_truncated": bool(staged.get("stdout_truncated") or unstaged.get("stdout_truncated")),
            }
            if _staged_stat:
                stat_lines.append("staged:\n" + _staged_stat)
            if _unstaged_stat:
                stat_lines.append("unstaged:\n" + _unstaged_stat)
        else:
            _single_cmd = _diff_cmd_staged if mode == "staged" else _diff_cmd_unstaged
            result = run_process(
                _single_cmd,
                cwd=selected_path,
                max_output_bytes=_diff_max_bytes,
            )
            _single_raw = result.get("stdout") or ""
            _single_ns, _extracted_stat, _extracted_diff = _parse_combined_diff_capture(
                _single_raw
            )
            if mode == "staged":
                _staged_raw, _unstaged_raw = _single_raw, ""
            else:
                _staged_raw, _unstaged_raw = "", _single_raw
            stat_map["staged" if mode == "staged" else "unstaged"] = _single_ns
            result["stdout"] = _extracted_diff
            if _extracted_stat:
                stat_lines.append(_extracted_stat)

        # Derive staged/unstaged name sets. Bulk (unscoped) reviews use the
        # status snapshot; path-scoped/cursor reviews use the raw record list
        # (numstat omits CRLF-only files) so only the requested files are
        # considered while every in-scope file remains reviewable.
        if _path_scoped:
            _staged_names_set = set(_parse_raw_paths_z(_staged_raw))
            _unstaged_names_set = set(_parse_raw_paths_z(_unstaged_raw))
        else:
            _staged_names_set = set(_status_v2.get("staged") or ())
            _unstaged_names_set = set(_status_v2.get("unstaged") or ())
        if mode == "both":
            _names_all_r_combined = _staged_names_set | _unstaged_names_set
        elif mode == "staged":
            _names_all_r_combined = set(_staged_names_set)
        else:
            _names_all_r_combined = set(_unstaged_names_set)

        # Every untracked file gets a preview entry; only total preview CONTENT is
        # budgeted (see _UNTRACKED_PREVIEW_TOTAL_CHARS) so a large untracked set
        # never deadlocks the review gate.
        _UNTRACKED_PREVIEW_LIMIT = len(_untracked_all) + 1

        result = _route_failure_to_stderr(result)
        result["mode"] = mode

        unified_diff = (result.get("stdout") or "").replace("\r\n", "\n").replace("\r", "")
        result["stdout"] = unified_diff

        # --- Adaptive digest review (large change sets) --------------------
        # Full-diff pagination is unbounded: every page grows conversation
        # history while the review gate demands exhausting it. When the whole
        # unified diff exceeds the response budget, replace exhaustive review
        # with ONE complete deterministic digest (every file: path, stat, state,
        # hunk headers) plus a host-side risk audit that reports the exact risky
        # lines. Runs only for a whole-change-set (unscoped) review and reuses
        # the capture already taken above — no extra git calls.
        if (
            not diff_paths
            and not (isinstance(diff_cursor, dict) and diff_cursor.get("path"))
            and not _path_scoped
            and len(unified_diff) > 24 * 1024
        ):
            return _build_diff_digest(
                git=git,
                repo_root=selected_path,
                mode=mode or "unstaged",
                unified_diff=unified_diff,
                include_status=bool(include_status),
            )

        # --- CRLF-only detection: replace pure line-ending churn with compact notices ---
        def _split_diff_into_file_sections(raw: str) -> list[tuple[str, str]]:
            sections: list[tuple[str, str]] = []
            current_path: str | None = None
            current_lines: list[str] = []
            for _dl in raw.splitlines(keepends=True):
                if _dl.startswith("diff --git "):
                    if current_path is not None:
                        sections.append((current_path, "".join(current_lines)))
                    current_path = _path_from_diff_header(_dl) or _dl.strip()
                    current_lines = [_dl]
                elif current_path is not None:
                    current_lines.append(_dl)
            if current_path is not None:
                sections.append((current_path, "".join(current_lines)))
            return sections

        def _is_crlf_only(section_text: str) -> bool:
            # Collect raw added/removed lines (keepends=True preserves \r before \n).
            adds: list[str] = []
            dels: list[str] = []
            for _sl in section_text.splitlines(keepends=True):
                _stripped = _sl.rstrip("\r\n")
                if _stripped.startswith(("+++ ", "--- ", "@@", "diff ", "index ", "new file", "old mode", "new mode", "Binary")):
                    continue
                # Strip the diff's own trailing LF to get raw file content.
                _body = _sl[1:]
                if _body.endswith("\n"):
                    _body = _body[:-1]
                if _stripped.startswith("+") and not _stripped.startswith("+++"):
                    adds.append(_body)
                elif _stripped.startswith("-") and not _stripped.startswith("---"):
                    dels.append(_body)
            if not adds and not dels:
                return False
            # CRLF-only: every addition ends in \r, no deletion ends in \r,
            # and stripping \r from additions yields the identical deletion list.
            # Note: avoid calling all() — it is shadowed by the git_manage `all` param.
            for _a in adds:
                if not _a.endswith("\r"):
                    return False
            for _d in dels:
                if _d.endswith("\r"):
                    return False
            return [_a.rstrip("\r") for _a in adds] == dels

        # Stat lookup from --numstat (full, unquoted paths — no abbreviated
        # `--stat` keys that can mismatch the file sections). Staged stats win
        # when a path is both staged and has further unstaged edits.
        _stat_info_map: dict[str, str] = {}
        for _group in ("unstaged", "staged"):
            for _p, _s in stat_map[_group].items():
                if _s and _p in _names_all_r_combined:
                    _stat_info_map[_p] = _s
        if not _path_scoped:
            # Same counting as the digest and the commit result, reusing the
            # captures above: a path both staged and modified again is measured
            # against HEAD (one extra git call only then); untracked text files
            # are line-counted from disk (no git call).
            _both_paths = sorted(set(stat_map["staged"]) & set(stat_map["unstaged"]))
            _head_counts: dict[str, tuple[int | None, int | None]] = {}
            if _both_paths:
                _head_r = _run_git_parsed(
                    [git, "diff", "HEAD", "--numstat", "-z", "--ignore-cr-at-eol", "--", *_both_paths],
                    cwd=selected_path,
                )
                for _a, _d, _p in _parse_numstat_records_z(_head_r.get("stdout") or ""):
                    _head_counts[_p] = (
                        (None, None) if "-" in (_a, _d) else (int(_a), int(_d))
                    )
            _totals: dict[str, tuple[int | None, int | None]] = {}
            for _p, _s in _stat_info_map.items():
                _m = re.fullmatch(r"\+(\d+)/-(\d+)", _s)
                _totals[_p] = (int(_m.group(1)), int(_m.group(2))) if _m else (None, None)
            _totals.update(_head_counts)
            if mode in ("both", "unstaged"):
                for _p in _untracked_all:
                    _totals[_p] = _count_untracked_lines(selected_path / _p) or (None, None)
            for _p, _counts in _totals.items():
                _fmt = _format_stat(_counts)
                if _fmt:
                    _stat_info_map[_p] = _fmt
            result["additions"] = sum(a or 0 for a, _d in _totals.values())
            result["deletions"] = sum(d or 0 for _a, d in _totals.values())

        # Build section map from the diff output (which suppressed CRLF-only hunks via
        # --ignore-cr-at-eol). Files absent from the diff but present in the name-only
        # list are CRLF-only when the diff was NOT truncated; when truncated, missing
        # files could be either CRLF-only or cut off by the byte limit — classify all
        # missing files as truncated to avoid false CRLF-only reports.
        _file_sections = _split_diff_into_file_sections(unified_diff)
        _file_section_paths = {p for p, _ in _file_sections}
        if result.get("stdout_truncated"):
            # Truncated output: cannot distinguish CRLF-only from cut-off files.
            # Treat all missing files as truncated, not CRLF-only.
            _crlf_only_files: list[str] = []
        else:
            _crlf_only_files = sorted(_names_all_r_combined - _file_section_paths)
        # Prepend CRLF notices so agent sees those file names
        _crlf_notices = ""
        for _fpath in _crlf_only_files:
            _sinfo = _stat_info_map.get(_fpath, "")
            _stat_part = f" ({_sinfo})" if _sinfo else ""
            _crlf_notices += f"{_fpath}: line-ending/whitespace-only diff omitted{_stat_part}\n"
        if _crlf_notices:
            unified_diff = _crlf_notices + unified_diff
            result["crlf_only_files"] = _crlf_only_files

        # Collect pure renames for compact listing (bodies excluded by --diff-filter=d)
        _rename_args: list[str] = []
        if mode in ("staged", "both"):
            _rename_args.append("--cached")
        _rename_r = _run_git_parsed(
            [git, "diff", *_rename_args, "--diff-filter=R", "--name-status"],
            cwd=selected_path,
        )
        if _rename_r.get("exit_code") == 0:
            _rename_lines = [l.strip() for l in (_rename_r.get("stdout") or "").splitlines() if l.strip()]
            if _rename_lines:
                result["renames"] = _rename_lines

        if stat_lines:
            result["stdout"] = (
                "=== diff --stat ===\n"
                + "\n".join(stat_lines)
                + "\n=== diff ===\n"
                + unified_diff
            )
        else:
            result["stdout"] = unified_diff

        # --- Structure-aware per-file budgeting (replaces the raw 32 KB slice). ---
        # Each file section is capped individually (80 lines / 2000 chars) with an
        # explicit marker; sections are dropped entirely only when the cumulative
        # stdout budget is exhausted. Structured metadata fields are exempt from
        # all caps so every changed path stays visible regardless of diff size.
        _requested = set(diff_paths) if diff_paths else set()
        _shortened: list[str] = []
        _budgeted_sections: list[tuple[str, str]] = []
        _stdout_budget = _ACTIVE_DIFF_MAX_CHARS
        _all_sections = _split_diff_into_file_sections(unified_diff)
        # An explicit diff_paths request narrows output defensively to the
        # requested paths (the git command already restricts, but be safe).
        _sections_iter = (
            [(p, t) for p, t in _all_sections if p in _requested]
            if _requested else _all_sections
        )
        # Untracked files have no git diff; when explicitly requested, synthesize
        # a full-content section so they can be reviewed (and paginated) exactly
        # like tracked files.
        _untracked_set = set(_untracked_all)
        if _requested and (_requested & _untracked_set):
            _sec_paths_now = {p for p, _ in _sections_iter}
            for _upath in sorted(_requested & _untracked_set):
                if _upath in _sec_paths_now:
                    continue
                try:
                    _ufull = Path(selected_path) / _upath
                    if not _ufull.is_file():
                        continue
                    _ubytes = _ufull.read_bytes()
                    if b"\x00" in _ubytes[:8192]:
                        _text = (
                            f"diff --git a/{_upath} b/{_upath}\n"
                            f"Binary untracked file added ({len(_ubytes)} bytes).\n"
                        )
                    else:
                        _ulines = _ubytes.decode("utf-8", errors="replace").splitlines()
                        _body = "".join(f"+{ln}\n" for ln in _ulines)
                        _text = (
                            f"diff --git a/{_upath} b/{_upath}\n"
                            f"new file mode 100644\n--- /dev/null\n+++ b/{_upath}\n"
                            f"@@ -0,0 +1,{len(_ulines)} @@\n" + _body
                        )
                    _sections_iter.append((_upath, _text))
                except OSError:
                    continue
        _crlf_notice_block = ""
        if _crlf_only_files:
            for _fpath in _crlf_only_files:
                _sinfo = _stat_info_map.get(_fpath, "")
                _stat_part = f" ({_sinfo})" if _sinfo else ""
                _crlf_notice_block += f"{_fpath}: line-ending/whitespace-only diff omitted{_stat_part}\n"
        _stat_header = ""
        # On a diff_paths-scoped page omit the stat header: it repeats every
        # changed path and, on a large change set, consumes the whole body budget
        # (starving the very files being reviewed). Files are enumerated in the
        # structured `files`/`next_diff_paths` fields instead.
        if stat_lines and not _requested:
            _stat_header = (
                "=== diff --stat ===\n"
                + "\n".join(stat_lines)
                + "\n=== diff ===\n"
            )
        _cumulative = len(_crlf_notice_block) + len(_stat_header)
        # When multiple file sections compete, divide the available stdout budget
        # evenly so EVERY file receives a bounded preview. Dropping whole files
        # once an accumulated budget is spent (the previous behavior) makes a
        # complete review of a large diff impossible — the audit's core failure.
        _multi_file = len(_sections_iter) > 1
        # Reserve 15% for per-file truncation markers and rounding when dividing.
        _per_file_budget = (
            max(400, ((_stdout_budget - _cumulative) * 85 // 100) // len(_sections_iter))
            if _multi_file else _stdout_budget
        )
        _explicit_preview_paths: list[str] = []
        # --- Deterministic pagination -----------------------------------
        # On ANY diff (bulk or explicit diff_paths), continue from the previous
        # page so arbitrarily large change sets can be fully reviewed in bounded
        # batches instead of being silently truncated. A single oversized file
        # continues mid-body via diff_cursor (offset into its canonical section).
        _resume_path: str | None = None
        _resume_offset = 0
        if isinstance(diff_cursor, dict):
            _rp = diff_cursor.get("path")
            if isinstance(_rp, str):
                _resume_path = _rp
                try:
                    _resume_offset = max(0, int(diff_cursor.get("offset") or 0))
                except (TypeError, ValueError):
                    _resume_offset = 0
        _start_idx = 0
        if _resume_path:
            # The resume file must be emitted even when the caller supplied a
            # diff_paths list that excludes it, so cursor continuation works
            # across pages without re-listing the whole change set.
            _sec_paths_sorted = [p for p, _ in _sections_iter]
            if _resume_path in _sec_paths_sorted:
                _start_idx = _sec_paths_sorted.index(_resume_path)
                _sections_iter = _sections_iter[_start_idx:]
            elif _resume_path in {p for p, _ in _all_sections}:
                _resume_sec = next((s for s in _all_sections if s[0] == _resume_path), None)
                _rest = [(p, t) for p, t in _sections_iter if p != _resume_path]
                _sections_iter = (
                    ([_resume_sec] + _rest) if _resume_sec is not None else _rest
                )
        _next_paths: list[str] = []
        _next_cursor: dict | None = None
        _path_shas: dict[str, str] = {}
        # Paths whose complete canonical content was delivered in THIS page
        # (including a resumed file's tail). Tracked explicitly so completeness
        # does not depend on re-parsing the emitted stdout.
        _page_complete: set[str] = set()
        _deferred_whole: list[str] = []
        for _i, (_sec_path, _sec_text) in enumerate(_sections_iter):
            _sec_lines = _sec_text.count("\n")
            _is_resume = _resume_path == _sec_path and _resume_offset > 0
            _piece = (
                f"diff --git a/{_sec_path} b/{_sec_path}\n" + _sec_text[_resume_offset:]
                if _is_resume else _sec_text
            )
            _remaining = _stdout_budget - _cumulative
            _fits = len(_piece) + 200 <= _remaining
            _oversized_solo = not _is_resume and len(_piece) + 200 > _ACTIVE_DIFF_MAX_RESPONSE_CHARS
            if _fits:
                # Whole section fits this page.
                _budgeted_sections.append((_sec_path, _piece))
                _cumulative += len(_piece)
                _page_complete.add(_sec_path)
                continue
            if _is_resume or _oversized_solo:
                # A resumed tail that does not fit, or a file that alone exceeds
                # the response cap: emit a bounded chunk and continue via cursor.
                _cut = _piece.rfind("\n", 0, max(0, _remaining - 200))
                if _cut <= 0:
                    _cut = max(0, _remaining - 200)
                    _unit = "char"
                else:
                    _cut = _cut + 1
                    _unit = "line"
                _chunk = _piece[:_cut]
                _abs_offset = (_resume_offset + _cut) if _is_resume else _cut
                _next_cursor = {"path": _sec_path, "offset": _abs_offset, "unit": _unit, "mode": mode}
                _chunk += (
                    f"\n... [file continues at char {_abs_offset} of {len(_sec_text)} — "
                    f"pass diff_cursor back to continue]\n"
                )
                _budgeted_sections.append((_sec_path, _chunk))
                _cumulative += len(_chunk)
                _shortened.append(_sec_path)
                if _requested and _sec_path in _requested:
                    _explicit_preview_paths.append(_sec_path)
                break
            # A normal section that does not fit: leave it (and the rest) whole
            # for a later page instead of cutting it.
            _deferred_whole = [p for p, _ in _sections_iter[_i:]]
            break
        _omitted_budget: list[str] = []
        _budgeted_paths = {p for p, _ in _budgeted_sections}
        # Remaining sections in THIS call's scope that the page did not emit are
        # offered on the next page. Scope is the current `_sections_iter` (which
        # already starts at the cursor when resuming) — never the whole change
        # set, or completing the last cursor file would re-list earlier files.
        _cursor_path = _next_cursor["path"] if _next_cursor else None
        _next_paths = sorted(
            p for p, _ in _sections_iter
            if p not in _budgeted_paths and p != _cursor_path
        )[:64]
        _omitted_budget = [
            f for f in sorted(_names_all_r_combined)
            if f not in _budgeted_paths
            and f not in set(_crlf_only_files)
            and (not _requested or f in _requested)
        ]
        _budgeted_diff = _stat_header + "".join(text for _, text in _budgeted_sections)
        if _crlf_notice_block:
            _budgeted_diff = _crlf_notice_block + _budgeted_diff
        # Untracked files have no git diff. When include_status is off there are
        # no previews, so advertise them for review (otherwise they would never
        # be reviewable and the gate would deadlock). With include_status=True the
        # previews below are the review channel.
        if _untracked_all and not include_status:
            _pending_untracked = sorted(
                set(_untracked_all) - set(_budgeted_paths) - set(_page_complete)
            )
            if _pending_untracked:
                _next_paths = sorted(set(_next_paths) | set(_pending_untracked))[:64]
            _budgeted_diff += "".join(
                f"diff --git a/{_u} b/{_u}\n(untracked new file — inspect via diff_paths['{_u}'] "
                f"or include_status preview)\n"
                for _u in _pending_untracked
            )
        result["stdout"] = _budgeted_diff
        # A file shortened to a bounded preview in a BULK diff was not fully
        # presented — treat it as truncated for the contract (the commit gate
        # depends on this so preview-only files cannot pass review). Files
        # deliberately requested via diff_paths were reviewed at preview depth.
        _shortened_unreviewed = [p for p in _shortened if p not in set(_explicit_preview_paths)]
        if _omitted_budget or _shortened or (not _budgeted_paths and unified_diff):
            result["stdout_truncated"] = True

        # Identify files absent from the FINAL budgeted output (safety net on top of
        # the budgeting loop above; both feed the same truncated_files contract).
        # Shortened files (preview-only) count as truncated too.
        _final_stdout = result.get("stdout") or ""
        _visible_sections = _split_diff_into_file_sections(_final_stdout)
        _visible_paths = {p for p, _ in _visible_sections}
        _absent = [
            f for f in sorted(_names_all_r_combined)
            if f not in _visible_paths
            and f not in set(_crlf_only_files)
            and (not _requested or f in _requested)
        ]
        # Shortened files ARE visible (as previews) but not fully reviewed —
        # unless they were explicitly requested via diff_paths (deliberate review).
        _absent = sorted(set(_absent) | set(_omitted_budget) | set(_shortened_unreviewed))
        # A file section may have been cut mid-body by the cumulative cap. Flag
        # the last visible section as truncated only when it is genuinely not
        # complete — a bounded preview that received its truncation marker and
        # was deliberately requested is a reviewed excerpt, not a silent cut.
        if result.get("stdout_truncated") and _visible_sections:
            _last_visible = _visible_sections[-1][0]
            if (
                _last_visible not in set(_crlf_only_files)
                and _last_visible not in _absent
                and _last_visible not in set(_explicit_preview_paths)
                and _last_visible not in _budgeted_paths
            ):
                _absent.append(_last_visible)
        _absent = sorted(set(_absent))
        if _absent:
            result["truncated_files"] = _absent
        result["response_truncated"] = bool(
            result.get("stdout_truncated") or _omitted_budget or _shortened
        )
        result["truncation"] = {
            "budget_chars": _ACTIVE_DIFF_MAX_RESPONSE_CHARS,
            "shortened_files": _shortened_unreviewed,
        }
        result["response_budgeted"] = True

        # Structured metadata. On a diff_paths-scoped page (pagination) omit the
        # bulk file lists: they repeat the whole change set on every page, waste
        # the response budget, and duplicate next_diff_paths. Files being resumed
        # are already enumerated there.
        # A single canonical `files` list (built below) is the ONLY per-path
        # listing. The former tracked_files/stat_summary/untracked_files/
        # omitted_files arrays repeated every changed path in several fields —
        # several thousand wasted tokens on a large change set.
        result.pop("tracked_files", None)
        result.pop("stat_summary", None)
        result.pop("untracked_files", None)

        # --- Review-ledger recording -------------------------------------
        # SAFETY INVARIANT: a file is marked fully reviewed only when its whole
        # section was emitted (not shortened by the per-file budget, not absent,
        # and not trimmed by the final response cap below). Previewed/omitted
        # paths are recorded but never count as complete. Recording must be
        # computed here — BEFORE the final cap — but the cap then *downgrades*
        # (never upgrades) any file it cut, so no cut section can look complete.
        # Risk audit: the SAME content rules add/commit enforce, so diff shows
        # exactly which paths staging would block (and the offending lines).
        _risk_sections = _split_diff_sections(unified_diff)
        _risk_untracked = {
            u for u in _untracked_all if not _requested or u in _requested
        }
        _normal_risks = _audit_digest_risks(
            repo_root=selected_path,
            changed_paths=sorted(set(_risk_sections) | _risk_untracked),
            sections_by_path=_risk_sections,
            stat_info_map={},
            untracked=_risk_untracked,
            deleted=set(),
            crlf_only=set(),
        )
        _normal_risks = {
            p: info for p, info in _normal_risks.items()
            if set(info.get("reasons") or ()) - {"binary"}
        }
        if _normal_risks:
            result["risk"] = _risk_map(_normal_risks)
        _head_now = _head_sha(git, selected_path)
        _session_id = str(support.SESSION_ID or "")
        _ledger_obj = None
        _path_shas: dict[str, str] = {}
        if _session_id:
            from .review_ledger import get_review_ledger
            _ledger_obj = get_review_ledger(_session_id)
            _sha_targets = sorted(
                set(_visible_paths)
                | ({f for f in _names_all_r_combined} if _requested else set())
            )
            # For unstaged/both reviews, the reviewed content is the WORKTREE,
            # not the index. Record the worktree blob SHA so a post-review edit
            # (which does not change the index blob until staging) is detected as
            # stale at the commit gate. Deleted paths get the shared sentinel.
            if _sha_targets:
                _path_shas = _path_blob_shas(
                    git,
                    selected_path,
                    _sha_targets,
                    worktree=mode in ("unstaged", "both"),
                )
            # Complete = every requested (or all changed) tracked path whose whole
            # section is present in the budgeted stdout and was not shortened.
            _scope = _requested or set(_names_all_r_combined)
            _short_set = set(_shortened)
            _complete_paths = {
                f for f in (_page_complete | _visible_paths)
                if f not in _short_set
                and (f in _budgeted_paths or f in _page_complete)
                and (not _requested or f in _requested or f == _resume_path)
                and f not in set(_crlf_only_files)
            }
            # Lock the exact emitted text for the cap-downgrade step below.
            result["_review_complete_paths"] = sorted(_complete_paths)
            _omitted_tracked = [
                f for f in _scope
                if f not in _complete_paths
                and f not in set(_untracked_all)
                and f not in set(_crlf_only_files)
            ]
            _omitted_untracked = [
                f for f in _scope if f in set(_untracked_all) and f not in _complete_paths
            ]
            # `_crlf_only_files` are acknowledged as complete (their churn is
            # summarized explicitly) provided they were in scope.
            _crlf_complete = [f for f in _crlf_only_files if not _requested or f in _requested]
            if _complete_paths:
                _ledger_obj.record_fully_reviewed(
                    _complete_paths, shas=_path_shas, head=_head_now
                )
            if _crlf_complete:
                _ledger_obj.record_fully_reviewed(
                    _crlf_complete, shas=_path_shas, head=_head_now
                )
            if _normal_risks:
                _risk_shas = _path_blob_shas(
                    git,
                    selected_path,
                    sorted(_normal_risks),
                    worktree=mode in ("unstaged", "both"),
                )
                _ledger_obj.record_risks(_normal_risks, shas=_risk_shas, head=_head_now)
            # A bounded excerpt of a requested file is NOT review (full diffs are
            # required for tracked files); the caller must page to completion via
            # diff_cursor. Deliberately do not record a preview verdict here.
            if _omitted_tracked:
                _ledger_obj.record_omitted(_omitted_tracked, "truncated")
            if _omitted_untracked:
                _ledger_obj.record_omitted(_omitted_untracked, "untracked")
            # A targeted diff_paths look at a digest-flagged risky file IS the
            # inspection the digest asked for: accept it without requiring
            # whole-file pagination (recorded AFTER the omission above so it is
            # not immediately re-omitted).
            _digest_risky_now = set(_ledger_obj.digest_risky())
            if _requested and _digest_risky_now:
                # Digest-risk clearance is independent of unified-diff
                # pagination: a bounded look (even of a shortened oversized
                # file) at an explicitly requested digest-risky path resolves
                # the host-flagged whole-file risk.
                _targeted_cover = {
                    f
                    for f in _requested
                    if f in _digest_risky_now
                    and f not in set(_crlf_only_files)
                }
                if _targeted_cover:
                    _targeted_shas = _path_blob_shas(
                        git,
                        selected_path,
                        sorted(_targeted_cover),
                        worktree=mode in ("unstaged", "both"),
                    )
                    _ledger_obj.record_digest_reviewed(
                        _targeted_cover, shas=_targeted_shas, head=_head_now
                    )
                    _ledger_obj.clear_digest_risky(_targeted_cover)

        if result.get("stdout_truncated") or _absent:
            result["truncated_files_hint"] = (
                "Diff output is paginated. Continue with next_diff_paths (whole files) "
                "and/or diff_cursor (the tail of an oversized file) until review_complete "
                "is true; then commit. Never commit with truncated_files or a live "
                "next_diff_paths/diff_cursor."
            )
        if include_status and not _requested and not _path_scoped:
            # Reuse the single porcelain v2 snapshot captured in Step A. With
            # path-scoped pagination calls, status would be unavailable and the
            # structured file lists are deliberately omitted anyway.
            try:
                if _status_v2:
                    _staged = sorted(_status_v2.get("staged") or ())
                    _deleted_set = set(_status_v2.get("deleted") or ())
                    # `modified` is the full non-deletion changed set (staged and
                    # unstaged), so it never under-reports against the
                    # porcelain snapshot and never mislabels a deletion.
                    _modified = sorted(
                        (set(_status_v2.get("unstaged") or ()) | set(_staged))
                        - _deleted_set
                    )
                    _deleted = sorted(_deleted_set)
                    _untracked = list(_status_v2.get("untracked") or [])
                    _status_payload = {
                        "branch": _status_v2.get("branch"),
                        "ahead": _status_v2.get("ahead"),
                        "behind": _status_v2.get("behind"),
                        "staged": _staged,
                        "modified": _modified,
                        "deleted": _deleted,
                        "untracked_files": _untracked,
                    }
                    # `files` is the single per-file view; status carries counts
                    # and branch facts only (never a second copy of every path).
                    result["status"] = {
                        "branch": _status_payload["branch"],
                        "ahead": _status_payload["ahead"],
                        "behind": _status_payload["behind"],
                        "staged_count": len(_staged),
                        "modified_count": len(_modified),
                        "deleted_count": len(_deleted),
                        "untracked_count": len(_untracked),
                    }
                    result["git_state"] = _derive_git_state(
                        {**_status_payload, "head": _status_v2.get("head")},
                        _git_state_now_iso(),
                        None,
                        action="diff",
                    )
            except Exception as _status_error:
                logger.warning("include_status git state refresh failed: %s", _status_error)

        # --- Untracked file previews (include_status only) ---
        # Bounded previews give the model enough information to review untracked
        # files without ever reading them fully into the diff budget.
        if include_status and _untracked_all and not _requested:
            _previews: list[dict] = []
            _preview_chars_used = 0
            for _upath in _untracked_all[:_UNTRACKED_PREVIEW_LIMIT]:
                try:
                    _ufull = Path(selected_path) / _upath
                    if not _ufull.is_file():
                        continue
                    _utotal = _ufull.stat().st_size
                    if _preview_chars_used >= _UNTRACKED_PREVIEW_TOTAL_CHARS:
                        # Content budget spent: still list the file (so it is
                        # visible) but defer its preview to a diff_paths review.
                        _previews.append({
                            "path": _upath, "lines_total": None, "preview": "",
                            "truncated": True,
                        })
                        continue
                    _uhead = _ufull.open("rb").read(8192)
                    if b"\x00" in _uhead:
                        _previews.append({"path": _upath, "binary": True, "bytes": _utotal})
                        _preview_chars_used += 32
                        continue
                    _utext = _uhead.decode("utf-8", errors="replace")
                    _ulines = _utext.splitlines()
                    # Line count from the bounded head only — never a second
                    # full-file read. For files larger than the head the total
                    # is deferred to the diff_paths/cursor review channel.
                    _uline_count = len(_ulines) if _utotal <= 8192 else None
                    _uprev = "\n".join(_ulines[:_DIFF_FILE_PREVIEW_LINES])
                    if len(_uprev) > _DIFF_FILE_PREVIEW_CHARS:
                        _uprev = _uprev[:_DIFF_FILE_PREVIEW_CHARS]
                    _preview_chars_used += len(_uprev)
                    _previews.append({
                        "path": _upath,
                        "lines_total": _uline_count,
                        "preview": _uprev,
                        "truncated": (
                            _utotal > 8192
                            or (_uline_count or 0) > _DIFF_FILE_PREVIEW_LINES
                            or len(_uprev) < len("\n".join(_ulines))
                        ),
                    })
                except OSError as _uerr:
                    _previews.append({"path": _upath, "preview_error": str(_uerr)})
            if _previews:
                result["untracked_previews"] = _previews
            # Untracked files never appear in `git diff`, so a COMPLETE (not
            # truncated) preview IS their review. Truncated previews and files
            # beyond the preview limit stay omitted so they cannot silently pass
            # the gate. Review policy: full diffs are required for tracked files;
            # a bounded preview is acceptable for untracked files.
            _session_id = str(support.SESSION_ID or "")
            if _session_id:
                from .review_ledger import get_review_ledger
                _ledger_u = get_review_ledger(_session_id)
                _complete_untracked = [
                    _p["path"] for _p in _previews
                    if "path" in _p and "preview_error" not in _p
                    and not _p.get("truncated")
                ]
                _truncated_untracked = [
                    _p["path"] for _p in _previews
                    if "path" in _p and ("preview_error" in _p or _p.get("truncated"))
                ]
                if _complete_untracked:
                    _ledger_u.record_fully_reviewed(_complete_untracked, head=_head_now)
                if _truncated_untracked:
                    _ledger_u.record_omitted(_truncated_untracked, "untracked")
                # Untracked files past the preview limit were never shown.
                _over_limit = [
                    _p for _p in _untracked_all[_UNTRACKED_PREVIEW_LIMIT:]
                    if _p not in set(_complete_untracked) | set(_truncated_untracked)
                ]
                if _over_limit:
                    _ledger_u.record_omitted(_over_limit, "untracked")

        # --- Final whole-response hard cap (24 KB) ---
        # Only stdout/stderr (the bulk payloads) may be sliced to fit. Structured
        # metadata fields (tracked_files, stat_summary, truncated_files, status,
        # git_state, untracked_*, truncation) are exempt: every changed path must
        # stay visible regardless of diff size.
        try:
            _resp_size = len(json.dumps(result, ensure_ascii=False))
        except (TypeError, ValueError):
            _resp_size = len(str(result))
        # Metadata (tracked_files/stat_summary/status/git_state) can exceed the
        # body budget on a large change set. That overflow is handled by
        # PAGINATION (next_diff_paths/diff_cursor), not by slicing file bodies —
        # so only enforce the whole-response cap when this is the final page.
        _pagination_pending = bool(_next_paths or _next_cursor)
        if _resp_size > _ACTIVE_DIFF_MAX_RESPONSE_CHARS and not _pagination_pending:
            _over = _resp_size - _ACTIVE_DIFF_MAX_RESPONSE_CHARS
            _stdout_now = result.get("stdout") or ""
            if len(_stdout_now) > _over:
                result["stdout"] = (
                    _stdout_now[: max(0, len(_stdout_now) - _over)]
                    + f"\n... [diff trimmed to fit {_ACTIVE_DIFF_MAX_RESPONSE_CHARS // 1024} KB response budget — use diff_paths=['file'] to view specific files]"
                )
            else:
                # stdout alone cannot absorb the overflow — slice it hard.
                result["stdout"] = result["stdout"][: _ACTIVE_DIFF_MAX_RESPONSE_CHARS // 2]
            result["stdout_truncated"] = True
            result["response_truncated"] = True
            # The cut may have removed whole file sections. A path survives only
            # if its ENTIRE budgeted section text is still present in the final
            # stdout. Any path that no longer appears is added to truncated_files
            # and downgraded in the ledger so the review contract never lies.
            _final_stdout_capped = result.get("stdout") or ""
            _budgeted_text_by_path = {p: t for p, t in _budgeted_sections}
            _previously_complete = list(result.get("_review_complete_paths") or [])
            _newly_cut = [
                p for p in _previously_complete
                if p not in set(_crlf_only_files)
                and (
                    _budgeted_text_by_path.get(p) is None
                    or _budgeted_text_by_path[p] not in _final_stdout_capped
                )
            ]
            _absent = sorted(
                set(result.get("truncated_files", []))
                | set(_absent if isinstance(_absent, list) else ())
                | set(_newly_cut)
            )
            result["truncated_files"] = _absent
            result.pop("_review_complete_paths", None)
            if _session_id and _newly_cut:
                from .review_ledger import get_review_ledger
                get_review_ledger(_session_id).force_omit(_newly_cut, "truncated")
                # Keep the truncation metadata consistent with the final cut.
                _trunc_meta = result.get("truncation")
                if isinstance(_trunc_meta, dict):
                    _trunc_meta["shortened_files"] = sorted(
                        set(_trunc_meta.get("shortened_files") or []) | set(_newly_cut)
                    )
        result.pop("_review_complete_paths", None)
        # Keep truncated_files truthful: a path completed on THIS call or a prior
        # page is not truncated even if it was deferred mid-page. Drop any path
        # the ledger now considers complete.
        if _session_id:
            from .review_ledger import get_review_ledger
            _final_ledger = get_review_ledger(_session_id)
            _scope_final = sorted(_requested) if _requested else sorted(_names_all_r_combined)
            _complete_now = {
                p for p in _scope_final if _final_ledger.is_fully_reviewed(p)
            }
            if _complete_now:
                _tf = set(result.get("truncated_files") or []) - _complete_now
                if _tf:
                    result["truncated_files"] = sorted(_tf)
                else:
                    result.pop("truncated_files", None)
        # --- Canonical per-file view (single source of truth) --------------
        # Every file in this call's scope with its diff state and review verdict.
        # Derived from the SAME page/budget/ledger data used by the fields above.
        # `tracked_files`/`stat_summary` stay on bulk (non-requested) pages for
        # backward compatibility, but `files` is the one structured list callers
        # should consume. Kept compact: state and verdict are short enums.
        _rename_dests: set[str] = set()
        for _rline in result.get("renames") or []:
            _parts = str(_rline).split("\t")
            _dest = _parts[-1].strip() if _parts else ""
            if not _dest and " -> " in str(_rline):
                _dest = str(_rline).rsplit(" -> ", 1)[-1].strip()
            if _dest:
                _rename_dests.add(_dest)
        # Deletions come from the porcelain snapshot only. Inspecting section
        # text for "deleted file mode" mislabels a MODIFIED file whose content
        # contains that string (e.g. this tool's own source), and
        # --diff-filter=d already excludes real deletions from the sections.
        _deleted_files: set[str] = set(_status_v2.get("deleted") or ())
        _shortened_set = set(_shortened)
        _absent_set = set(_absent) | set(result.get("truncated_files") or [])
        _crlf_set = set(_crlf_only_files)
        _untracked_all_set = set(_untracked_all)
        _preview_by_path = {
            str(_preview.get("path")): _preview
            for _preview in (result.get("untracked_previews") or [])
            if isinstance(_preview, dict) and _preview.get("path")
        }
        _ledger_view = None
        if _session_id:
            from .review_ledger import get_review_ledger
            _ledger_view = get_review_ledger(_session_id)

        if _requested:
            # Path-scoped page: never re-enumerate the whole change set.
            _files_scope = set(_requested)
        else:
            # Bulk page: everything this call observed, including files in the
            # other index half (reported as not_requested for a mode scope).
            _files_scope = set(_names_all_r_combined)
            _files_scope |= _untracked_all_set
            _files_scope |= _crlf_set
            _files_scope |= set(_status_v2.get("staged") or ())
            _files_scope |= set(_status_v2.get("unstaged") or ())
        if _resume_path:
            _files_scope.add(_resume_path)
        _files_scope |= _shortened_set
        _files_scope |= set(_page_complete)
        if _requested:
            _files_scope = {
                f for f in _files_scope
                if f in _requested or f == _resume_path
            }

        _files_view: list[dict[str, Any]] = []
        for _fpath in sorted(_files_scope):
            if not _fpath:
                continue
            if _fpath in _untracked_all_set:
                _fstate = "untracked"
            elif _fpath in _crlf_set:
                _fstate = "crlf_only"
            elif _fpath in _rename_dests:
                _fstate = "renamed"
            elif _fpath in _deleted_files:
                _fstate = "deleted"
            else:
                _fstate = "tracked"
            # Page-local verdict first: what THIS response delivered.
            if _fpath in _shortened_set:
                _verdict = "partial"
            elif _fpath in _page_complete and _fpath not in _absent_set:
                _verdict = "complete"
            elif _fpath in _absent_set:
                _verdict = "omitted"
            elif _fstate == "crlf_only":
                _verdict = "complete"
            elif _fstate == "untracked":
                _preview = _preview_by_path.get(_fpath)
                if _preview is not None:
                    _verdict = (
                        "omitted"
                        if ("preview_error" in _preview or _preview.get("truncated"))
                        else "complete"
                    )
                else:
                    _verdict = "omitted" if _requested else "not_requested"
            else:
                _verdict = (
                    "not_requested"
                    if _fpath not in _names_all_r_combined
                    else "omitted"
                )
            # Prior pages: consult the session ledger only as a fallback so a
            # file reviewed on an earlier page is not misreported as omitted.
            if _verdict == "not_requested" and _ledger_view is not None:
                _ledger_status = _ledger_view.review_status(_fpath)
                if _ledger_status == "complete":
                    _verdict = "complete"
                elif _ledger_status in {"partial", "preview"}:
                    _verdict = "partial"
                elif _ledger_status in {"truncated", "untracked", "omitted"}:
                    _verdict = "omitted"
            _files_view.append({
                "path": _fpath,
                "state": _fstate,
                "stat": _stat_info_map.get(_fpath, ""),
                "review_status": _verdict,
            })
        result["files"] = _files_view

        # Pagination continuation contract: when next_diff_paths or diff_cursor
        # is non-null, the model must keep calling diff(diff_paths=..., diff_cursor=...)
        # until next_diff_paths is null and review_complete is true. The commit
        # gate independently blocks while either is non-null.
        result["next_diff_paths"] = _next_paths
        result["diff_cursor"] = _next_cursor
        result["review_complete"] = not _next_paths and _next_cursor is None
        if _session_id:
            from .review_ledger import get_review_ledger
            # A targeted diff_paths look at a digest-flagged risky file is the
            # inspection the digest asked for; never leave a cursor behind for
            # a file that is now digest-reviewed (its tail is covered by the
            # digest stat, not the page).
            _ledger_page = get_review_ledger(_session_id)
            if (
                _requested
                and isinstance(_next_cursor, dict)
                and _next_cursor.get("path") in set(_requested)
                and _ledger_page.review_status(_next_cursor["path"]) in {"complete", "digest"}
            ):
                _next_cursor = None
            # Always write the pending state (clears it on the final page) so a
            # stale cursor cannot block the commit after pagination completes.
            _ledger_page.set_pending_page(_next_paths, _next_cursor)
        return result
    if action == "unstage":
        command = [git, "restore", "--staged", "--", *git_args]
    else:
        command = [git, action, *git_args]
    result = _route_failure_to_stderr(
        run_process(command, cwd=selected_path)
    )
    if (
        action == "unstage"
        and result.get("exit_code") != 0
        and "head" in str(
            result.get("stderr", "") or result.get("stdout", "")
        ).casefold()
    ):
        # ``git restore --staged`` needs HEAD in an unborn repository.  Reset
        # only the index entries as a compatible fallback; worktree files stay.
        result = _route_failure_to_stderr(
            run_process(
                [git, "rm", "--cached", "--ignore-unmatch", "--", *git_args],
                cwd=selected_path,
            )
        )
    if action == "add" and result.get("exit_code") == 0:
        # staged_diff_summary omitted on the raw-add path: no exclusions or review
        # flags are present, so the summary carries no actionable information.
        if not diff_reviewed and not _diff_review_recorded(git, selected_path):
            result["hint"] = _ADD_FOLLOWUP_HINT
        # Provide a git_state snapshot so task_context does not mark state stale.
        try:
            _snap = _status_snapshot(git, selected_path)
            if _snap is not None:
                result["git_state"] = _derive_git_state(
                    _snap, _git_state_now_iso(), None, action="add"
                )
        except Exception as _add_state_err:  # noqa: BLE001
            logger.warning("post-add Git state refresh failed: %s", _add_state_err)
    if action == "commit" and staged_diff_summary is not None and result.get("exit_code") != 0:
        # Only attach staged_diff_summary to failed commits for diagnosis;
        # on success, verification.committed_files already conveys what was committed.
        result["staged_diff_summary"] = staged_diff_summary
    if action == "commit" and result.get("exit_code") != 0:
        _combined_out = (str(result.get("stdout") or "") + str(result.get("stderr") or "")).casefold()
        if "nothing to commit" in _combined_out or "nothing added to commit" in _combined_out:
            try:
                _ntc_sv2 = _run_git_parsed(
                    [git, "status", "--porcelain=v2", "--branch"],
                    cwd=selected_path,
                )
                _ntc_log = run_process(
                    [git, "log", "-1", "--format=%H%n%s%n%aI"],
                    cwd=selected_path,
                )
                _ntc_br = run_process(
                    [git, "rev-parse", "--abbrev-ref", "HEAD"],
                    cwd=selected_path,
                )
                if _ntc_sv2.get("exit_code") == 0 and _ntc_log.get("exit_code") == 0:
                    _sv2_lines = (_ntc_sv2.get("stdout") or "").splitlines()
                    _wt_clean = not any(
                        line.startswith(("1 ", "2 ", "? ")) for line in _sv2_lines
                    )
                    _ahead = 0
                    for _sv2_l in _sv2_lines:
                        if _sv2_l.startswith("# branch.ab "):
                            _ab_parts = _sv2_l.split()
                            if len(_ab_parts) >= 3:
                                try:
                                    _ahead = int(_ab_parts[2].lstrip("+"))
                                except (ValueError, IndexError):
                                    pass
                    _ll = (_ntc_log.get("stdout") or "").splitlines()
                    _branch_name = (_ntc_br.get("stdout") or "").strip()
                    result["outcome"] = "already_clean"
                    result["working_tree_clean"] = _wt_clean
                    result["head"] = {
                        "hash": _ll[0].strip() if _ll else "",
                        "subject": _ll[1].strip() if len(_ll) > 1 else "",
                        "date": _ll[2].strip() if len(_ll) > 2 else "",
                        "branch": _branch_name,
                        "ahead": _ahead,
                    }
                    result["hint"] = (
                        "Working tree was already clean. This commit was NOT created by this "
                        "operation. Inspect head.hash and head.subject to determine which commit "
                        "is current HEAD. Do not report this as your own commit."
                    )
            except Exception:  # noqa: BLE001
                pass
    if action == "commit" and result.get("exit_code") != 0 and "outcome" not in result:
        result["hint"] = (
            "If the commit outcome is ambiguous, inspect git_manage status and git_manage log before retrying; "
            "retry only if no commit was created. "
            + (commit_message_hint or _COMMIT_MESSAGE_HINT)
        )
    elif action == "commit" and result.get("exit_code") == 0:
        # One porcelain v2 snapshot serves both the remaining-changes summary
        # and the post-commit git_state (previously two v1/v2 status calls plus
        # a third inside the summary).
        _post_status: dict[str, Any] = {}
        try:
            _post_status_r = _run_git_parsed(
                [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all", "-z"],
                cwd=selected_path,
            )
            if _post_status_r.get("exit_code") == 0:
                _post_status = _parse_status_v2_z(_post_status_r.get("stdout") or "")
        except Exception as _post_status_err:  # noqa: BLE001
            logger.warning("post-commit status snapshot failed: %s", _post_status_err)
        if _post_status and not (
            _post_status.get("staged")
            or _post_status.get("unstaged")
            or _post_status.get("untracked")
        ):
            # Clean tree per the snapshot just read: the numstat diffs cannot
            # list anything, so skip their two subprocesses.
            result["uncommitted_changes"] = {
                "staged": [], "unstaged": [], "untracked_files": [],
            }
        else:
            result["uncommitted_changes"] = _uncommitted_changes_summary(
                git, selected_path, status=_post_status or None
            )
        result.pop("hint", None)
        # Return a fresh snapshot after the commit so callers do not have to
        # infer whether the index is now clean or what HEAD points to.
        try:
            if not _post_status:
                raise RuntimeError("post-commit git status failed")
            _post_deleted = set(_post_status.get("deleted") or ())
            result["git_state"] = _derive_git_state(
                {
                    # Preserve the legacy split: deletions are reported only in
                    # `deleted`, not duplicated in `modified`.
                    "modified": sorted(
                        set(_post_status.get("unstaged") or ()) - _post_deleted
                    ),
                    "deleted": sorted(_post_deleted),
                    "staged": sorted(_post_status.get("staged") or ()),
                    "untracked_files": list(_post_status.get("untracked") or ()),
                    "branch": _post_status.get("branch"),
                    "head": _post_status.get("head"),
                    "ahead": _post_status.get("ahead"),
                    "behind": _post_status.get("behind"),
                },
                _git_state_now_iso(),
                None,
                action="commit",
            )
        except Exception as _state_error:  # noqa: BLE001
            logger.warning("post-commit Git state refresh failed: %s", _state_error)
        # --- Post-commit verification (Task 4.7) + commit identity/diffstat ---
        # Two `git show` calls in total: the first yields hash, subject and EVERY
        # committed path with raw counts; the second repeats the counts with
        # CR-at-EOL ignored (same semantics as diff/digest) so CRLF churn is
        # reported separately.
        try:
            _facts = _commit_facts(git, selected_path)
        except Exception as _ve:  # noqa: BLE001
            logger.warning("post-commit verification failed: %s", _ve)
            _facts = None
            result["verification"] = {"status": "skipped", "reason": str(_ve)}
        if _facts is not None:
            _committed_files = _facts["paths"]
            _verification: dict = {
                "status": "passed",
                "committed_files_count": len(_committed_files),
            }
            if len(_committed_files) <= 20:
                _verification["committed_files"] = _committed_files
            result["verification"] = _verification
            if _facts["hash"]:
                result["head"] = {
                    "hash": _facts["hash"],
                    "subject": _facts["subject"],
                    "branch": result.get("git_state", {}).get("branch"),
                }
            _commit_paths = _facts["ignored_counts"]
            if _commit_paths is not None:
                result["commit_stat"] = {
                    "files": len(_commit_paths),
                    "additions": sum(a or 0 for a, _d in _commit_paths.values()),
                    "deletions": sum(d or 0 for _a, d in _commit_paths.values()),
                    "crlf_normalized": _facts["crlf_normalized"],
                }
        if _used_auth:
            result["authorized_risky"] = sorted(_used_auth)
        # Clear the review ledger after a successful commit.
        _session_id_post = str(support.SESSION_ID or "")
        if _session_id_post:
            from .review_ledger import get_review_ledger
            get_review_ledger(_session_id_post).clear()
    if result.get("exit_code") != 0 and not result.get("hint"):
        result["hint"] = (
            "Correct invalid arguments before trying again. If the Git diagnostic indicates a transient failure, "
            "retry with backoff after checking the repository state."
        )
    if action == "status" and result.get("exit_code") == 0:
        _snap = _status_snapshot(git, selected_path) or {
            "staged": [], "modified": [], "deleted": [], "untracked_files": [],
            "renames": [], "branch": None, "head": None, "ahead": None, "behind": None,
        }
        result.pop("stdout", None)
        result.pop("stderr", None)
        _renames = _snap.pop("renames")
        result.update(_snap)
        if _renames:
            result["renames"] = _renames
        # Derive and embed git_state
        result["git_state"] = _derive_git_state(result, _git_state_now_iso(), None, action="status")
    elif action == "log" and result.get("exit_code") == 0:
        history_args = list(git_args)
        separator = (
            history_args.index("--") if "--" in history_args else len(history_args)
        )
        history_args[separator:separator] = ["--format=%H%x09%h%x09%an%x09%aI%x09%s"]
        history = run_process([git, "log", *history_args], cwd=selected_path)
        result["recent_commits"] = [
            dict(
                zip(
                    ("hash", "short_hash", "author", "date", "subject"),
                    line.split("\t", 4),
                )
            )
            for line in history.get("stdout", "").splitlines()
        ]
    elif action in {"push", "pull"} and result.get("exit_code") == 0:
        try:
            _snap = _status_snapshot(git, selected_path)
            if _snap is not None:
                result["git_state"] = _derive_git_state(
                    _snap, _git_state_now_iso(), None, action=action
                )
        except Exception as _state_error:
            logger.warning("post-%s Git state refresh failed: %s", action, _state_error)
    return result

def register(mcp):
    """Register function."""
    global _REPOSITORIES, _DISCOVERY_ERRORS, _DISCOVERY_ROOT, _MCP
    _MCP = mcp
    root = inside(".")
    if _DISCOVERY_ROOT != root:
        _REPOSITORIES = None
        _DISCOVERY_ERRORS = ()
        _DISCOVERY_ROOT = None
    return mcp.tool(description=_tool_description())(git_manage)
