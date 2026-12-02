"""Module documentation."""

import fnmatch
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
_DISALLOWED_COMMIT_WORD = re.compile(r"\bcommit\b", re.IGNORECASE)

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
        repo_prefix = repo_root.resolve().relative_to(Path(support.ROOT).resolve())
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
        "  add      — all: bool, add_paths: list[str]  (all=true stages all; add_paths selects files; omit add_paths to stage all for compatibility; do not pass CLI flags such as --all as add_paths)\n"
        "  unstage  — add_paths: list[str]  (remove selected paths from the index; worktree files are unchanged)\n"
        "  commit   — message: str  (required; use message NOT mode), stage_all: bool, diff_reviewed: bool, exclude_paths: list[str]  (stage_all=true stages all changes; diff_reviewed=True bypasses CRLF gate; exclude_paths excludes paths from staging)\n"
        "  diff     — mode: 'unstaged'|'staged'|'both' (default unstaged), diff_paths: list[str], diff_stat: bool, name_only: bool  (diff_paths filters files; add_paths applies only to add)\n"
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
        f"{action_map} "
        "For add, all=true stages all repository changes; alternatively provide add_paths to stage only selected paths. For compatibility, omitting add_paths also stages all. Do not pass CLI flags such as --all as path values; use all=true. "
        "Correct invalid_argument responses by fixing the supplied fields or values; do not retry unchanged arguments. For transient Git failures, retry with backoff. If a commit outcome is ambiguous, inspect git_manage status and the recent log before retrying to avoid creating a duplicate commit. "
        "For commit, first run git_manage(action='diff', mode='both', include_status=true) to review all changes (tracked and untracked), then provide a meaningful message that accurately summarizes the reviewed changes; a missing or blank message skips the commit and returns a staged-diff summary for review. The word 'commit' (case-insensitive, whole word) is forbidden in the message — use an imperative verb phrase instead (e.g. 'add login validation'). A successful commit also returns uncommitted_changes, with staged and unstaged tracked file names and change counts plus untracked file names. To remove files from the index without touching worktree files, use action='unstage' with add_paths. "
        "Successful init creates test/ and tmp/, maintains the repository .gitignore, stages these repository defaults, and creates a `chore: add repository defaults` commit when defaults changed. add updates .gitignore before staging. "
        "These updates preserve existing content, add .nexus/ and tmp/, and ignore standard generated directories (node_modules, __pycache__, dist, build, virtual environments, caches, and common build outputs) whether or not they currently exist. "
        "Status returns structured staged/working-tree and untracked summaries, including matching pending change summaries from the session state directory; diff preserves raw text and accepts mode unstaged/staged/both plus repository-relative diff_paths. "
        "Log includes recent commit history. pull accepts an optional remote and branch; merge/rebase require one or more refs. These three actions require a clean worktree (including untracked files). "
        f"{state} init may target the workspace root or a subdirectory alongside other repositories, but cannot target a directory inside an existing repository. Use workspace-relative repo_path when selecting a repository. "
        "When repo_path is given and has a .git marker, workspace scan is bypassed for faster execution. "
        "When git exits non-zero, any output it printed to stdout is returned in stderr and stdout is empty. "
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

def _staged_diff_summary(git: str, repo_path: Path) -> dict[str, Any]:
    """Return a compact summary of the current index without patch contents."""
    result = run_process([git, "diff", "--cached", "--numstat"], cwd=repo_path)
    files: list[dict[str, Any]] = []
    additions = deletions = 0
    if result.get("exit_code") == 0:
        for line in result.get("stdout", "").splitlines():
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            added, deleted, path = parts
            # Git reports binary file counts as '-'.
            if added.isdigit():
                additions += int(added)
            if deleted.isdigit():
                deletions += int(deleted)
            files.append({"file": path, "additions": added, "deletions": deleted})
    return {
        "file_count": len(files),
        "additions": additions,
        "deletions": deletions,
        "files": files,
    }

def _uncommitted_changes_summary(git: str, repo_path: Path) -> dict:
    """Summarize remaining index/worktree changes without exposing patch text."""
    summary: dict = {"staged": [], "unstaged": [], "untracked_files": []}
    for key, args in (
        ("staged", ["diff", "--cached", "--numstat"]),
        ("unstaged", ["diff", "--numstat"]),
    ):
        result = run_process([git, *args], cwd=repo_path)
        if result.get("exit_code") != 0:
            continue
        for line in result.get("stdout", "").splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                additions, deletions, path = parts
                summary[key].append(
                    {
                        "file": path,
                        "additions": additions,
                        "deletions": deletions,
                    }
                )
    status = run_process(
        [git, "status", "--porcelain=v1", "--untracked-files=all"], cwd=repo_path
    )
    if status.get("exit_code") == 0:
        summary["untracked_files"] = [
            line[3:]
            for line in status.get("stdout", "").splitlines()
            if line.startswith("?? ")
        ]
    return summary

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
                "Checkout requires one branch, tag, or commit and rejects file paths with error_code not_a_ref. Commit requires a meaningful message; the word 'commit' (whole word, case-insensitive) is forbidden in the message — use an imperative verb phrase (e.g. 'add login validation'). pull accepts optional remote/branch; merge and rebase require refs and a clean worktree. (Required: True)"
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
            description="Summary of staged changes for action='commit', word 'commit' is not allowed. Missing or blank skips the commit and returns guidance. Use a descriptive verb phrase instead (e.g. 'add login form validation'). (Required: False)"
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
            description="Repository-relative glob patterns for files to exclude from staging during action='add' (e.g. ['*.log', 'temp/**']). Excluded files are listed in the response but not staged. (Required: False)"
        ),
    ] = None,
    allow_risky: Annotated[
        list[str] | None,
        Field(
            description="Risk categories to promote from excluded to safe during action='add'. Allowed values: ['large-binary', 'unknown']. 'sensitive' can never be allowed. (Required: False)"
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
        "include_status": include_status,
        "preview_only": preview_only,
        "risk_policy": risk_policy,
        "exclude_paths": exclude_paths,
        "allow_risky": allow_risky,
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
            "diff_reviewed",
        },
        "unstage": {"add_paths"},
        "commit": {"message", "risk_policy", "allow_risky", "stage_all", "diff_reviewed", "exclude_paths"},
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
        applicable["diff"] = {"diff_stat", "name_only", "mode", "diff_paths", "include_status"}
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
        if _DISALLOWED_COMMIT_WORD.search(commit_message):
            raise ValueError(
                "commit message cannot contain the word 'commit'; use a meaningful message that summarizes staged changes"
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
        state = run_process(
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
        if diff_paths:
            separator = git_args.index("--") if "--" in git_args else len(git_args)
            git_args = git_args[:separator] + [
                "--",
                *(git_args[separator + 1 :] if separator < len(git_args) else []),
                *diff_paths,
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
            _staging_result = _orchestrator.prepare_staging(
                preview_only=bool(preview_only),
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
                        "safe_staging_set": _staging_result.safe_staging_set,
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
                    return {
                        "supported": True,
                        "error": "validation_failed",
                        "error_code": "staging_blocked",
                        "outcome": _staging_result.outcome,
                        "blocked_files": [
                            f.to_dict() for f in _staging_result.blocked_files
                        ],
                        "excluded_files": _staging_result.excluded_files,
                        "note": (
                            "Files in the 'sensitive' category are always blocked and cannot "
                            "be overridden via exclude_paths, allow_risky, or any git_manage "
                            "parameter. Do not offer options that would stage sensitive files."
                        ),
                        "suggested_actions": [
                            "Remove sensitive content from the blocked files before staging.",
                            "Use exclude_paths to skip non-sensitive files you don't need to stage now.",
                            "Add files to .gitignore to prevent future detection.",
                            "Re-run git_manage(action='add') after resolving blocked files.",
                        ],
                        "exit_code": 1,
                    }

                # Staging was already executed by orchestrator — skip raw git add below
                _path_a_result: dict = {
                    "supported": True,
                    "exit_code": 0,
                    "stdout": "",
                    "stderr": "",
                    "outcome": _staging_result.outcome,
                    "safe_staging_set": _staging_result.safe_staging_set,
                    "excluded_files": _staging_result.excluded_files,
                    "files_requiring_review": [
                        f.to_dict() for f in _staging_result.files_requiring_review
                    ],
                }
                if not diff_reviewed:
                    _path_a_result["hint"] = _ADD_FOLLOWUP_HINT
                # Only include staged_diff_summary when there is actionable information
                # (exclusions or files flagged for review).
                if _staging_result.excluded_files or _staging_result.files_requiring_review:
                    _path_a_result["staged_diff_summary"] = _staged_diff_summary(git, selected_path)
                # Provide a git_state snapshot so task_context does not mark state stale.
                try:
                    _sv1 = run_process(
                        [git, "status", "--porcelain=v1", "--untracked-files=all"],
                        cwd=selected_path,
                    )
                    _sv2 = run_process(
                        [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
                        cwd=selected_path,
                    )
                    if _sv1.get("exit_code") == 0 and _sv2.get("exit_code") == 0:
                        _mod, _del, _stg, _unt = [], [], [], []
                        for _ln in _sv1.get("stdout", "").splitlines():
                            if len(_ln) < 4:
                                continue
                            _ix, _wt, _p = _ln[0], _ln[1], _ln[3:]
                            if _ix not in (" ", "?"):
                                _stg.append(_p)
                            if "D" in (_ix, _wt):
                                _del.append(_p)
                            elif _wt not in (" ", "?"):
                                _mod.append(_p)
                            if _ix == "?":
                                _unt.append(_p)
                        _br, _hd, _ah, _bh = _parse_git_branch_facts(
                            _sv2.get("stdout", ""), None, None, None, None
                        )
                        _path_a_result["git_state"] = _derive_git_state(
                            {
                                "modified": _mod, "deleted": _del,
                                "staged": _stg, "untracked_files": _unt,
                                "branch": _br, "head": _hd,
                                "ahead": _ah, "behind": _bh,
                            },
                            _git_state_now_iso(),
                            None,
                            action="add",
                        )
                except Exception as _add_state_err:  # noqa: BLE001
                    logger.warning("post-add Git state refresh failed: %s", _add_state_err)
                return _path_a_result

        except ValidationError as exc:
            return exc.to_dict() | {"exit_code": 1, "supported": True}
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
            _gate.validate_commit(allow_risky=list(allow_risky) if allow_risky else None)
        except ValidationError as exc:
            return exc.to_dict() | {"exit_code": 1, "supported": True}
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
            # Gate runs whenever the ledger has records (a diff ran). On an empty
            # ledger, only the legacy manual add+commit path (no stage_all, no
            # diff_reviewed) is gated — preserving fresh-session stage_all flows.
            if _ledger_has_records or (not diff_reviewed and not bool(stage_all)):
                # Gather eligible paths: staged names, plus (for stage_all) the
                # working-tree changed + untracked paths that staging would pick up.
                _staged_r = run_process([git, "diff", "--cached", "--name-only"], cwd=selected_path)
                _eligible: set[str] = {
                    f.strip() for f in (_staged_r.get("stdout") or "").splitlines() if f.strip()
                }
                if bool(stage_all):
                    _wt_r = run_process(
                        [git, "status", "--porcelain=v1", "--untracked-files=all"],
                        cwd=selected_path,
                    )
                    for _wt_line in (_wt_r.get("stdout") or "").splitlines():
                        if len(_wt_line) >= 4:
                            _wt_path = _wt_line[3:].strip()
                            if _wt_path:
                                _eligible.add(_wt_path)
                    _excluded = {str(p) for p in (exclude_paths or [])}
                    _eligible = {
                        p for p in _eligible
                        if not any(fnmatch.fnmatch(p, pat) or p.startswith(pat.rstrip("/") + "/") for pat in _excluded)
                    }
                if _eligible:
                    # Gather current blob SHAs so the ledger can detect post-review modifications.
                    _current_shas: dict[str, str] = {}
                    _shas_r = run_process(
                        [git, "ls-files", "--stage", "--"] + sorted(_eligible),
                        cwd=selected_path,
                    )
                    if _shas_r.get("exit_code") == 0:
                        for _sha_line in (_shas_r.get("stdout") or "").splitlines():
                            _sha_parts_full = _sha_line.split("\t", 1)
                            if len(_sha_parts_full) == 2:
                                _sha_cols = _sha_parts_full[0].split()
                                if len(_sha_cols) >= 2:
                                    _current_shas[_sha_parts_full[1].strip()] = _sha_cols[1]
                    _unreviewed = _ledger.unreviewed_paths(_eligible, current_shas=_current_shas)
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
                                "Inspect ALL changes in a SINGLE call: git_manage(action='diff', "
                                "mode='both', include_status=True, diff_paths=[ALL unreviewed/omitted "
                                "paths in one call]); then commit with diff_reviewed=True."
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
            _sa_result = _sa_orchestrator.prepare_staging(
                preview_only=False,
                exclude_paths=list(exclude_paths) if exclude_paths else None,
                allow_risky=list(allow_risky) if allow_risky else None,
                include_paths=None,
            )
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
            elif not _sa_result.is_safe_to_stage():
                # Orchestrator blocked staging
                return {
                    "supported": True,
                    "error": "validation_failed",
                    "error_code": "staging_blocked",
                    "outcome": _sa_result.outcome,
                    "blocked_files": [f.to_dict() for f in _sa_result.blocked_files],
                    "excluded_files": _sa_result.excluded_files,
                    "exit_code": 1,
                }
            # else: orchestrator staged successfully, proceed to commit

        # Capture the exact staged snapshot before the commit empties the index.
        staged_diff_summary = _staged_diff_summary(git, selected_path)

        # Safety gate: when staging all changes, detect CRLF-only staged files
        # that have never been shown in a diff and would be committed silently.
        # Uses --numstat --ignore-cr-at-eol to avoid materialising a full unified
        # diff (which can exceed the 256 KB cap for large files).
        if stage_all:
            _chk_all = run_process(
                [git, "diff", "--cached", "--name-only"],
                cwd=selected_path,
            )
            _chk_numstat_cr = run_process(
                [git, "diff", "--cached", "--numstat", "--ignore-cr-at-eol"],
                cwd=selected_path,
            )
            if _chk_all.get("exit_code") == 0 and _chk_numstat_cr.get("exit_code") == 0:
                _all_staged = {
                    l.strip() for l in (_chk_all.get("stdout") or "").splitlines() if l.strip()
                }
                # Files with real non-CRLF content changes appear with non-zero counts;
                # binary files show "-" (always a real change, never CRLF-only).
                _real_changed: set[str] = set()
                for _ns_line in (_chk_numstat_cr.get("stdout") or "").splitlines():
                    _ns_parts = _ns_line.split("\t", 2)
                    if len(_ns_parts) == 3:
                        _ns_add, _ns_del, _ns_path = _ns_parts
                        if _ns_add == "-" or _ns_del == "-" or _ns_add != "0" or _ns_del != "0":
                            _real_changed.add(_ns_path.strip())
                # Identify newly Added files (untracked → staged); they are always real
                # changes, not CRLF-only, even if --numstat --ignore-cr-at-eol shows zero
                # counts (which happens when the entire new file has CRLF line endings).
                _chk_name_status = run_process(
                    [git, "diff", "--cached", "--name-status"],
                    cwd=selected_path,
                )
                _non_modify_files: set[str] = set()
                if _chk_name_status.get("exit_code") == 0:
                    for _ns_line in (_chk_name_status.get("stdout") or "").splitlines():
                        _ns_line = _ns_line.strip()
                        if not _ns_line:
                            continue
                        _status_code = _ns_line[0]
                        # Exclude Added, Deleted, Renamed, Copied, Type-changed —
                        # only Modified files with zero numstat counts are CRLF-only candidates.
                        if _status_code in ("A", "D", "R", "C", "T"):
                            _parts = _ns_line.split("\t")
                            if len(_parts) >= 2:
                                _non_modify_files.add(_parts[-1].strip())
                _crlf_staged = sorted((_all_staged - _real_changed) - _non_modify_files)
                # Also exclude mode-only changes (e.g., 100755 → 100644) from CRLF-only set
                _chk_summary = run_process(
                    [git, "diff", "--cached", "--summary"],
                    cwd=selected_path,
                )
                if _chk_summary.get("exit_code") == 0:
                    _mode_only_files: set[str] = set()
                    for _sum_line in (_chk_summary.get("stdout") or "").splitlines():
                        if "mode change" in _sum_line.lower():
                            _sum_parts = _sum_line.strip().split()
                            if _sum_parts:
                                _mode_only_files.add(_sum_parts[-1])
                    if _mode_only_files:
                        _crlf_staged = sorted(set(_crlf_staged) - _mode_only_files)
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
        _UNTRACKED_PREVIEW_LIMIT = 10  # max untracked files getting previews
        _name_args_base = [arg for arg in git_args if arg != "--cached"]

        # Step A: Collect all changed file names (without --ignore-cr-at-eol so CRLF-only files
        # are included). CRLF-only classification happens after Step B by comparing this set
        # against files that actually appear in the diff output (which uses --ignore-cr-at-eol).
        # Note: --name-only --ignore-cr-at-eol still lists CRLF-only files; only the hunk
        # output is suppressed. So the name-only comparison approach does not work.
        _staged_names_set: set[str] = set()
        if mode == "both":
            _names_all_staged_r = run_process(
                [git, "diff", "--cached", "--name-only", *_name_args_base], cwd=selected_path
            )
            _names_all_unstaged_r = run_process(
                [git, "diff", "--name-only", *_name_args_base], cwd=selected_path
            )
            _staged_names_set = set(
                filter(None, (_names_all_staged_r.get("stdout") or "").splitlines())
            )
            _names_all_r_combined = _staged_names_set | set(
                filter(None, (_names_all_unstaged_r.get("stdout") or "").splitlines())
            )
        else:
            if mode == "staged":
                _names_all_staged_r = run_process(
                    [git, "diff", "--cached", "--name-only", *_name_args_base], cwd=selected_path
                )
                _staged_names_set = set(filter(None, (_names_all_staged_r.get("stdout") or "").splitlines()))
                _names_all_r_combined = set(_staged_names_set)
            else:
                _names_all_unstaged_r = run_process(
                    [git, "diff", "--name-only", *_name_args_base], cwd=selected_path
                )
                _names_all_r_combined = set(filter(None, (_names_all_unstaged_r.get("stdout") or "").splitlines()))

        # Step A2: Collect untracked file names up front (before any formatting) so the
        # untracked_files metadata is always present and untracked previews can be built
        # regardless of how large the tracked diff is. Reused by include_status below.
        _untracked_all: list[str] = []
        _status_v1_stdout = ""
        _unt_r = run_process(
            [git, "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=selected_path,
        )
        if _unt_r.get("exit_code") == 0:
            _status_v1_stdout = _unt_r.get("stdout") or ""
            for _ln in _status_v1_stdout.splitlines():
                if len(_ln) >= 4 and _ln[0] == "?":
                    _untracked_all.append(_ln[3:])

        # Step B: Run the semantic diff WITH --ignore-cr-at-eol.
        # --stat -p in a single call eliminates 2-4 separate stat subprocesses.
        def _split_stat_and_diff(combined: str) -> tuple[str, str]:
            lines = combined.split("\n")
            for i, line in enumerate(lines):
                if line.startswith("diff --git "):
                    return "\n".join(lines[:i]).strip(), "\n".join(lines[i:])
            return combined.strip(), ""

        stat_lines: list[str] = []
        if mode == "both":
            # Capture each pass fully: a per-pass byte cap silently drops files
            # once it is hit, so the model can be blocked from ever reviewing the
            # tail of the change set (the audit's core failure mode). The
            # structure-aware budgeter below is the single truncation authority.
            _half_max = _diff_max_bytes
            staged = run_process(
                [git, "diff", "--cached", "--stat", "-p", "--ignore-cr-at-eol", "--diff-filter=d", *_name_args_base],
                cwd=selected_path,
                max_output_bytes=_half_max,
            )
            unstaged = run_process(
                [git, "diff", "--stat", "-p", "--ignore-cr-at-eol", "--diff-filter=d", *_name_args_base],
                cwd=selected_path,
                max_output_bytes=_half_max,
            )
            _staged_stat, _staged_diff = _split_stat_and_diff(staged.get("stdout") or "")
            _unstaged_stat, _unstaged_diff = _split_stat_and_diff(unstaged.get("stdout") or "")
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
            result = run_process(
                [git, action, "--stat", "-p", "--ignore-cr-at-eol", "--diff-filter=d", *git_args],
                cwd=selected_path,
                max_output_bytes=_diff_max_bytes,
            )
            _extracted_stat, _extracted_diff = _split_stat_and_diff(result.get("stdout") or "")
            result["stdout"] = _extracted_diff
            if _extracted_stat:
                stat_lines.append(_extracted_stat)
        result = _route_failure_to_stderr(result)
        result["mode"] = mode

        unified_diff = (result.get("stdout") or "").replace("\r\n", "\n").replace("\r", "")
        result["stdout"] = unified_diff

        # --- CRLF-only detection: replace pure line-ending churn with compact notices ---
        def _split_diff_into_file_sections(raw: str) -> list[tuple[str, str]]:
            sections: list[tuple[str, str]] = []
            current_path: str | None = None
            current_lines: list[str] = []
            for _dl in raw.splitlines(keepends=True):
                if _dl.startswith("diff --git "):
                    if current_path is not None:
                        sections.append((current_path, "".join(current_lines)))
                    _dparts = _dl.split(" b/", 1)
                    current_path = _dparts[1].rstrip() if len(_dparts) == 2 else _dl.strip()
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

        # Build a stat info lookup: file path → "+N -N" string from --stat output
        _stat_info_map: dict[str, str] = {}
        for _st in stat_lines:
            for _stl in _st.splitlines():
                if "|" in _stl:
                    _sp, _si = _stl.split("|", 1)
                    _skey = _sp.strip()
                    if _skey:
                        _stat_info_map[_skey] = _si.strip()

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
        _rename_r = run_process(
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
        _crlf_notice_block = ""
        if _crlf_only_files:
            for _fpath in _crlf_only_files:
                _sinfo = _stat_info_map.get(_fpath, "")
                _stat_part = f" ({_sinfo})" if _sinfo else ""
                _crlf_notice_block += f"{_fpath}: line-ending/whitespace-only diff omitted{_stat_part}\n"
        _stat_header = ""
        if stat_lines:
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
        for _sec_path, _sec_text in _sections_iter:
            _sec_lines = _sec_text.count("\n")
            if len(_sec_text) <= _per_file_budget and _sec_lines <= _DIFF_FILE_PREVIEW_LINES:
                _capped = _sec_text
            else:
                # Emit a bounded preview rather than dropping the file entirely.
                _preview_lines = _sec_text.splitlines(keepends=True)[:_DIFF_FILE_PREVIEW_LINES]
                _preview = "".join(_preview_lines)
                if len(_preview) > _per_file_budget:
                    _preview = _preview[:_per_file_budget].rsplit("\n", 1)[0] + "\n"
                _extra_lines = max(0, _sec_lines - _DIFF_FILE_PREVIEW_LINES)
                _marker = (
                    f"... [+{_extra_lines} more lines — use diff_paths=['{_sec_path}']]\n"
                    if _extra_lines > 0 else ""
                )
                _capped = _preview + _marker
                _shortened.append(_sec_path)
                # An explicit diff_paths review delivered a bounded excerpt of a
                # REQUESTED file: that counts as a deliberate review. Bulk-diff
                # previews (not explicitly requested) remain unreviewed.
                if _requested and _sec_path in _requested:
                    _explicit_preview_paths.append(_sec_path)
            if _cumulative + len(_capped) > _stdout_budget:
                # Response budget exhausted (only with an extreme file count):
                # remaining files stay visible via tracked_files/stat_summary.
                break
            _cumulative += len(_capped)
            _budgeted_sections.append((_sec_path, _capped))
        _omitted_budget: list[str] = []
        _budgeted_paths = {p for p, _ in _budgeted_sections}
        _omitted_budget = [
            f for f in sorted(_names_all_r_combined)
            if f not in _budgeted_paths
            and f not in set(_crlf_only_files)
            and (not _requested or f in _requested)
        ]
        _budgeted_diff = _stat_header + "".join(text for _, text in _budgeted_sections)
        if _crlf_notice_block:
            _budgeted_diff = _crlf_notice_block + _budgeted_diff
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
            "omitted_files": _absent,
            "shortened_files": _shortened_unreviewed,
        }
        result["response_budgeted"] = True

        # Structured metadata (always preserved, exempt from output caps).
        result["tracked_files"] = sorted(_names_all_r_combined)
        result["stat_summary"] = [
            {"path": f, "stat": _stat_info_map.get(f, ""), "staged": f in _staged_names_set}
            for f in sorted(_names_all_r_combined)
        ]
        result["untracked_files"] = list(_untracked_all)

        # Record visible paths in the per-session review ledger (with blob SHAs for
        # staleness detection: if a file is modified after review the SHA changes).
        _session_id = str(support.SESSION_ID or "")
        if _session_id and _visible_paths:
            from .review_ledger import get_review_ledger
            _ledger_obj = get_review_ledger(_session_id)
            _path_shas: dict[str, str] = {}
            _ls_r = run_process(
                [git, "ls-files", "--stage", "--"] + sorted(_visible_paths),
                cwd=selected_path,
            )
            if _ls_r.get("exit_code") == 0:
                for _ls_line in (_ls_r.get("stdout") or "").splitlines():
                    _ls_parts = _ls_line.split("\t", 1)
                    if len(_ls_parts) == 2:
                        _sha_parts = _ls_parts[0].split()
                        if len(_sha_parts) >= 2:
                            _path_shas[_ls_parts[1].strip()] = _sha_parts[1]
            _ledger_obj.record_diff(_visible_paths, shas=_path_shas)
            if _explicit_preview_paths:
                # A bounded excerpt of a file explicitly requested via diff_paths
                # is a deliberate review — do not hold the commit hostage to it.
                _ledger_obj.record_previewed(_explicit_preview_paths)
            _omitted_tracked = [f for f in _absent if f not in set(_untracked_all)]
            _omitted_untracked = [f for f in _absent if f in set(_untracked_all)]
            if _omitted_tracked:
                _ledger_obj.record_omitted(_omitted_tracked, "truncated")
            if _omitted_untracked:
                _ledger_obj.record_omitted(_omitted_untracked, "untracked")

        if result.get("stdout_truncated") or _absent:
            result["truncated_files_hint"] = (
                "Diff output was budgeted. "
                "The stat_summary field lists all changed files. "
                "Inspect ALL truncated_files in a SINGLE call: "
                "diff_paths=[<list all truncated file paths here>]. "
                "Do not issue one call per file."
            )
        if include_status:
            try:
                _sv2 = run_process(
                    [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
                    cwd=selected_path,
                )
                if _status_v1_stdout and _sv2.get("exit_code") == 0:
                    _staged: list[str] = []
                    _modified: list[str] = []
                    _deleted: list[str] = []
                    _untracked: list[str] = []
                    for _ln in _status_v1_stdout.splitlines():
                        if len(_ln) >= 4:
                            _ix, _wt, _p = _ln[0], _ln[1], _ln[3:]
                            if _ix not in (" ", "?"):
                                _staged.append(_p)
                            if "D" in (_ix, _wt):
                                _deleted.append(_p)
                            elif _wt not in (" ", "?"):
                                _modified.append(_p)
                            if _ix == "?":
                                _untracked.append(_p)
                    _br, _hd, _ah, _bh = _parse_git_branch_facts(
                        _sv2.get("stdout", ""), None, None, None, None
                    )
                    _status_payload = {
                        "branch": _br,
                        "ahead": _ah,
                        "behind": _bh,
                        "staged": _staged,
                        "modified": _modified,
                        "deleted": _deleted,
                        "untracked_files": _untracked,
                    }
                    result["status"] = _status_payload
                    result["git_state"] = _derive_git_state(
                        {**_status_payload, "head": _hd},
                        _git_state_now_iso(),
                        None,
                        action="diff",
                    )
            except Exception as _status_error:
                logger.warning("include_status git state refresh failed: %s", _status_error)

        # --- Untracked file previews (include_status only) ---
        # Bounded previews give the model enough information to review untracked
        # files without ever reading them fully into the diff budget.
        if include_status and _untracked_all:
            _previews: list[dict] = []
            for _upath in _untracked_all[:_UNTRACKED_PREVIEW_LIMIT]:
                try:
                    _ufull = Path(selected_path) / _upath
                    if not _ufull.is_file():
                        continue
                    _uhead = _ufull.open("rb").read(8192)
                    if b"\x00" in _uhead:
                        _previews.append({"path": _upath, "binary": True, "bytes": _ufull.stat().st_size})
                        continue
                    _utext = _uhead.decode("utf-8", errors="replace")
                    _ulines = _utext.splitlines()
                    _utotal = _ufull.stat().st_size
                    try:
                        _uline_count = sum(1 for _ in _ufull.open("rb"))
                    except OSError:
                        _uline_count = len(_ulines)
                    _uprev = "\n".join(_ulines[:_DIFF_FILE_PREVIEW_LINES])
                    if len(_uprev) > _DIFF_FILE_PREVIEW_CHARS:
                        _uprev = _uprev[:_DIFF_FILE_PREVIEW_CHARS]
                    _previews.append({
                        "path": _upath,
                        "lines_total": _uline_count,
                        "preview": _uprev,
                        "truncated": _uline_count > _DIFF_FILE_PREVIEW_LINES or _utotal > 8192 or len(_uprev) < len("\n".join(_ulines)),
                    })
                except OSError as _uerr:
                    _previews.append({"path": _upath, "preview_error": str(_uerr)})
            if _previews:
                result["untracked_previews"] = _previews
            # Untracked files never appear in `git diff`, so the preview IS their
            # review. Mark complete previews reviewed and clear any prior omission
            # so a stage_all commit can proceed after the model has seen them.
            # Files beyond the preview limit or whose preview errored stay pending.
            _reviewed_untracked = [
                _p["path"] for _p in _previews
                if "path" in _p and "preview_error" not in _p
            ]
            if _reviewed_untracked:
                _session_id = str(support.SESSION_ID or "")
                if _session_id:
                    from .review_ledger import get_review_ledger
                    get_review_ledger(_session_id).record_previewed(_reviewed_untracked)

        # --- Final whole-response hard cap (24 KB) ---
        # Only stdout/stderr (the bulk payloads) may be sliced to fit. Structured
        # metadata fields (tracked_files, stat_summary, truncated_files, status,
        # git_state, untracked_*, truncation) are exempt: every changed path must
        # stay visible regardless of diff size.
        try:
            _resp_size = len(json.dumps(result, ensure_ascii=False))
        except (TypeError, ValueError):
            _resp_size = len(str(result))
        if _resp_size > _ACTIVE_DIFF_MAX_RESPONSE_CHARS:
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
            _absent = sorted(
                set(result.get("truncated_files", []))
                | set(_absent if isinstance(_absent, list) else ())
            )
            result["truncated_files"] = _absent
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
        if not diff_reviewed:
            result["hint"] = _ADD_FOLLOWUP_HINT
        # Provide a git_state snapshot so task_context does not mark state stale.
        try:
            _sv1 = run_process(
                [git, "status", "--porcelain=v1", "--untracked-files=all"],
                cwd=selected_path,
            )
            _sv2 = run_process(
                [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
                cwd=selected_path,
            )
            if _sv1.get("exit_code") == 0 and _sv2.get("exit_code") == 0:
                _mod, _del, _stg, _unt = [], [], [], []
                for _ln in _sv1.get("stdout", "").splitlines():
                    if len(_ln) < 4:
                        continue
                    _ix, _wt, _p = _ln[0], _ln[1], _ln[3:]
                    if _ix not in (" ", "?"):
                        _stg.append(_p)
                    if "D" in (_ix, _wt):
                        _del.append(_p)
                    elif _wt not in (" ", "?"):
                        _mod.append(_p)
                    if _ix == "?":
                        _unt.append(_p)
                _br, _hd, _ah, _bh = _parse_git_branch_facts(
                    _sv2.get("stdout", ""), None, None, None, None
                )
                result["git_state"] = _derive_git_state(
                    {
                        "modified": _mod, "deleted": _del,
                        "staged": _stg, "untracked_files": _unt,
                        "branch": _br, "head": _hd,
                        "ahead": _ah, "behind": _bh,
                    },
                    _git_state_now_iso(),
                    None,
                    action="add",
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
                _ntc_sv2 = run_process(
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
        result["uncommitted_changes"] = _uncommitted_changes_summary(git, selected_path)
        result.pop("hint", None)
        # Return a fresh snapshot after the commit so callers do not have to
        # infer whether the index is now clean or what HEAD points to.
        try:
            status_v1 = run_process(
                [git, "status", "--porcelain=v1", "--untracked-files=all"],
                cwd=selected_path,
            )
            status_v2 = run_process(
                [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
                cwd=selected_path,
            )
            if status_v1.get("exit_code") != 0 or status_v2.get("exit_code") != 0:
                raise RuntimeError("post-commit git status failed")
            modified: list[str] = []
            deleted: list[str] = []
            staged: list[str] = []
            untracked_files: list[str] = []
            for line in status_v1.get("stdout", "").splitlines():
                if len(line) < 4:
                    continue
                index_status, worktree_status, path = line[0], line[1], line[3:]
                if index_status not in (" ", "?"):
                    staged.append(path)
                if "D" in (index_status, worktree_status):
                    deleted.append(path)
                elif worktree_status not in (" ", "?"):
                    modified.append(path)
                if index_status == "?":
                    untracked_files.append(path)
            branch, head, ahead, behind = _parse_git_branch_facts(
                status_v2.get("stdout", ""), None, None, None, None
            )
            result["git_state"] = _derive_git_state(
                {
                    "modified": modified,
                    "deleted": deleted,
                    "staged": staged,
                    "untracked_files": untracked_files,
                    "branch": branch,
                    "head": head,
                    "ahead": ahead,
                    "behind": behind,
                },
                _git_state_now_iso(),
                None,
                action="commit",
            )
        except Exception as _state_error:  # noqa: BLE001
            logger.warning("post-commit Git state refresh failed: %s", _state_error)
        # --- Post-commit verification (Task 4.7) ---
        try:
            _verify_result = run_process(
                [git, "show", "--name-only", "--format=", "HEAD"],
                cwd=selected_path,
            )
            _committed_files: list = [
                line.strip()
                for line in _verify_result.get("stdout", "").splitlines()
                if line.strip()
            ]
            _verification: dict = {
                "status": "passed",
                "committed_files_count": len(_committed_files),
            }
            if len(_committed_files) <= 20:
                _verification["committed_files"] = _committed_files
            result["verification"] = _verification
        except Exception as _ve:  # noqa: BLE001
            logger.warning("post-commit verification failed: %s", _ve)
            result["verification"] = {"status": "skipped", "reason": str(_ve)}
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
        porcelain = run_process(
            [git, "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=selected_path,
        )
        staged: list[str] = []
        modified: list[str] = []
        deleted: list[str] = []
        untracked_files: list[str] = []
        for line in porcelain.get("stdout", "").splitlines():
            if len(line) >= 4:
                index_status, worktree_status, path = line[0], line[1], line[3:]
                if index_status not in (" ", "?"):
                    staged.append(path)
                if "D" in (index_status, worktree_status):
                    deleted.append(path)
                elif worktree_status not in (" ", "?"):
                    modified.append(path)
                if index_status == "?":
                    untracked_files.append(path)
        # Fetch porcelain v2 for branch / head / ahead / behind
        pv2 = run_process(
            [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
            cwd=selected_path,
        )
        if pv2.get("exit_code") == 0:
            branch, head, ahead, behind = _parse_git_branch_facts(
                pv2.get("stdout", ""), None, None, None, None
            )
        else:
            branch = head = ahead = behind = None
        result.pop("stdout", None)
        result.pop("stderr", None)
        result.update({
            "staged": staged,
            "modified": modified,
            "deleted": deleted,
            "untracked_files": untracked_files,
            "branch": branch,
            "head": head,
            "ahead": ahead,
            "behind": behind,
        })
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
            status_v1 = run_process(
                [git, "status", "--porcelain=v1", "--untracked-files=all"],
                cwd=selected_path,
            )
            status_v2 = run_process(
                [git, "status", "--porcelain=v2", "--branch", "--untracked-files=all"],
                cwd=selected_path,
            )
            if status_v1.get("exit_code") == 0 and status_v2.get("exit_code") == 0:
                modified: list[str] = []
                deleted: list[str] = []
                staged: list[str] = []
                untracked_files: list[str] = []
                for line in status_v1.get("stdout", "").splitlines():
                    if len(line) < 4:
                        continue
                    index_status, worktree_status, path = line[0], line[1], line[3:]
                    if index_status not in (" ", "?"):
                        staged.append(path)
                    if "D" in (index_status, worktree_status):
                        deleted.append(path)
                    elif worktree_status not in (" ", "?"):
                        modified.append(path)
                    if index_status == "?":
                        untracked_files.append(path)
                branch, head, ahead, behind = _parse_git_branch_facts(
                    status_v2.get("stdout", ""), None, None, None, None
                )
                result["git_state"] = _derive_git_state(
                    {
                        "modified": modified,
                        "deleted": deleted,
                        "staged": staged,
                        "untracked_files": untracked_files,
                        "branch": branch,
                        "head": head,
                        "ahead": ahead,
                        "behind": behind,
                    },
                    _git_state_now_iso(),
                    None,
                    action=action,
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
