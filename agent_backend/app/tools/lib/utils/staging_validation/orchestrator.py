"""Staging orchestrator for git staging validation.

The ``StagingOrchestrator`` reads the git working-tree state, classifies every
candidate file, applies the active risk policy, and either returns a preview
result or executes ``git add`` for the safe staging set.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .classifier import FileClassification, FileClassifier
from .exceptions import ValidationError
from .patterns import match_exclude_pattern
from .policy_manager import RiskPolicy, get_policy_rules
from .risk_report import classification_is_content_sensitive, normalize_rel_path
from .staging_token import StagingToken, compute_tree_hash, get_current_branch

logger = logging.getLogger(__name__)

@dataclass
class StagingResult:
    """Result produced by the staging orchestrator.

    Attributes:
        outcome: One of ``"ready"``, ``"review"``, or ``"blocked"``.
        safe_staging_set: Files that are safe to stage under the active policy.
        excluded_files: Files excluded by policy or explicit exclusion rules.
        files_requiring_review: Files that need human review before staging.
        blocked_files: Files that are always blocked (e.g. sensitive).
        staging_token: Set after successful staging; ``None`` in preview mode.
        already_staged: Files that were already in the git index before this run.
    """

    outcome: str
    safe_staging_set: list[str]
    excluded_files: list[dict[str, str]]
    files_requiring_review: list[FileClassification]
    blocked_files: list[FileClassification]
    staging_token: StagingToken | None
    already_staged: list[str]

    _VALID_OUTCOMES: frozenset[str] = field(
        default=frozenset({"ready", "review", "blocked"}), init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Validate outcome."""
        if self.outcome not in {"ready", "review", "blocked"}:
            raise ValueError(
                f"Invalid outcome {self.outcome!r}. "
                "Allowed values: 'ready', 'review', 'blocked'."
            )

    def is_safe_to_stage(self) -> bool:
        """Return True when the outcome is not 'blocked'."""
        return self.outcome != "blocked"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "outcome": self.outcome,
            "safe_staging_set": list(self.safe_staging_set),
            "excluded_files": list(self.excluded_files),
            "files_requiring_review": [
                f.to_dict() for f in self.files_requiring_review
            ],
            "blocked_files": [f.to_dict() for f in self.blocked_files],
            "staging_token": (
                self.staging_token.to_dict() if self.staging_token else None
            ),
            "already_staged": list(self.already_staged),
        }

class StagingOrchestrator:
    """Coordinate staging preparation and execution.

    Args:
        repo_root: Path to the repository root.
        classifier: Configured ``FileClassifier`` instance.
        policy: Risk policy to apply.
    """

    def __init__(
        self,
        repo_root: Path,
        classifier: FileClassifier,
        policy: RiskPolicy,
    ) -> None:
        """Init function."""
        self.repo_root = Path(repo_root)
        self.classifier = classifier
        self.policy = policy
        self.git_binary: str = "git"
        # Paths explicitly authorized by the caller (content-only findings) and
        # the subset that was actually used by the last prepare_staging() call.
        self._authorized_paths: set[str] = set()
        self.authorized_risky: list[str] = []
        # {path: (is_tracked, FileClassification)} from the last prepare_staging(),
        # for storing in the review snapshot; hits = classifications reused.
        self.last_classifications: dict[str, tuple[bool, FileClassification]] = {}
        self.classification_cache_hits: int = 0

        if not (self.repo_root / ".git").exists():
            raise ValueError(
                f"repo_root does not contain a .git directory: {self.repo_root}"
            )

    # ------------------------------------------------------------------
    # Git helpers
    # ------------------------------------------------------------------

    def _run_git(
        self, args: list[str], timeout: int = 30, input_text: str | None = None
    ) -> str:
        """Run a git command and return stdout, raising on failure."""
        result = subprocess.run(
            [self.git_binary, *args],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_text,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed "
                f"(exit {result.returncode}): {result.stderr.strip()}"
            )
        return result.stdout

    def _read_git_status(self) -> list[tuple[str, str]]:
        """Return list of (path, status_code) for all changed/untracked files.

        Uses ``git status --porcelain=v1 --untracked-files=all``.
        """
        output = self._run_git(["status", "--porcelain=v1", "--untracked-files=all"])
        entries: list[tuple[str, str]] = []
        for line in output.splitlines():
            if len(line) < 3:
                continue
            # porcelain=v1: XY <path>
            status_code = line[:2].strip()
            path = line[3:].strip()
            # Handle renamed files: "old -> new"
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            if path:
                entries.append((path, status_code))
        return entries

    def _read_staged_files(self) -> list[str]:
        """Return list of files currently in the git index (staged)."""
        output = self._run_git(["diff", "--cached", "--name-only"])
        return [line.strip() for line in output.splitlines() if line.strip()]

    # ------------------------------------------------------------------
    # Policy application
    # ------------------------------------------------------------------

    def _apply_policy(
        self,
        classifications: list[FileClassification],
        already_staged: list[str],
        allow_risky: list[str] | None = None,
    ) -> StagingResult:
        """Sort classified files into safe/excluded/review/blocked buckets.

        Args:
            classifications: Output of ``FileClassifier.classify_batch``.
            already_staged: Files already in the git index.
            allow_risky: Optional list of risk categories to promote to safe.

        Returns:
            ``StagingResult`` with files distributed according to policy rules.
        """
        rules = get_policy_rules(self.policy)
        allow_risky_set: set[str] = set(allow_risky or []) - {"sensitive"}

        safe: list[str] = []
        excluded: list[dict[str, str]] = []
        review: list[FileClassification] = []
        blocked: list[FileClassification] = []

        for fc in classifications:
            cat = fc.category

            # Sensitive files are blocked regardless of allow_risky. The only
            # exception is a content-only finding explicitly authorized by path
            # (``allow_risky_paths``, validated against the review ledger by the
            # caller); filename-sensitive files can never be authorized.
            if cat in rules.block_categories:
                if normalize_rel_path(fc.path) in self._authorized_paths and classification_is_content_sensitive(fc):
                    safe.append(fc.path)
                    self.authorized_risky.append(fc.path)
                    logger.info("allow_risky_paths: staging reviewed path %r", fc.path)
                    continue
                blocked.append(fc)
                continue

            # allow_risky promotes review/exclude categories to safe
            if cat in allow_risky_set:
                safe.append(fc.path)
                logger.info(
                    "allow_risky override: staging %r (category=%r)", fc.path, cat
                )
                continue

            if cat in rules.allow_categories:
                safe.append(fc.path)
            elif cat in rules.exclude_categories:
                excluded.append(
                    {
                        "path": fc.path,
                        "category": fc.category,
                        "reason": fc.reason,
                    }
                )
            elif cat in rules.review_categories:
                review.append(fc)
            else:
                # Category not explicitly in any bucket — apply default logic
                # (should not normally occur with the current category set)
                excluded.append(fc.path)

        # Already-staged files are included in safe set by default unless the
        # classifier explicitly excluded them; the latter must not be undone by
        # comparing a path string with structured excluded-file records.
        excluded_paths = {item.get("path") for item in excluded}
        for path in already_staged:
            if path not in safe and path not in excluded_paths:
                safe.append(path)

        # Determine outcome
        if blocked:
            outcome: str = "blocked"
        elif review:
            outcome: str = "review"
        else:
            outcome: str = "ready"

        return StagingResult(
            outcome=outcome,
            safe_staging_set=safe,
            excluded_files=excluded,
            files_requiring_review=review,
            blocked_files=blocked,
            staging_token=None,
            already_staged=already_staged,
        )

    def _apply_exclude_paths(
        self,
        staging_result: StagingResult,
        exclude_paths: list[str],
    ) -> StagingResult:
        """Remove files matching ``exclude_paths`` glob patterns from safe set.

        Args:
            staging_result: Result to filter.
            exclude_paths: List of glob patterns (e.g. ``["*.log", "temp/**"]``).

        Returns:
            Updated ``StagingResult``.
        """
        if not exclude_paths:
            return staging_result

        new_safe: list[str] = []
        new_excluded = list(staging_result.excluded_files)

        for path in staging_result.safe_staging_set:
            excluded_by: str | None = match_exclude_pattern(path, exclude_paths)
            if excluded_by is not None:
                if not any(item.get("path") == path for item in new_excluded):
                    new_excluded.append(
                        {
                            "path": path,
                            "category": "excluded",
                            "reason": f"Excluded by exclude_paths pattern: {excluded_by}",
                        }
                    )
                logger.debug(
                    "exclude_paths: removing %r (matched %r)", path, excluded_by
                )
            else:
                new_safe.append(path)

        # Recompute outcome
        if staging_result.blocked_files:
            outcome: str = "blocked"
        elif staging_result.files_requiring_review:
            outcome: str = "review"
        else:
            outcome: str = "ready"

        return StagingResult(
            outcome=outcome,
            safe_staging_set=new_safe,
            excluded_files=new_excluded,
            files_requiring_review=staging_result.files_requiring_review,
            blocked_files=staging_result.blocked_files,
            staging_token=None,
            already_staged=staging_result.already_staged,
        )

    # ------------------------------------------------------------------
    # Staging execution
    # ------------------------------------------------------------------

    def _verify_index_within(
        self, approved: list[str], previously_staged: list[str]
    ) -> None:
        """Fail closed if the index holds anything outside the approved set.

        Entries that were already staged before this run are tolerated (staging
        never un-stages them); anything else means an unapproved path slipped
        in, so it is removed from the index again and staging is rejected.
        """
        allowed = {normalize_rel_path(p) for p in (*approved, *previously_staged)}
        offenders = [
            path
            for path in self._read_staged_files()
            if normalize_rel_path(path) not in allowed
        ]
        if not offenders:
            return
        try:
            self._run_git(
                ["--literal-pathspecs", "restore", "--staged", "--pathspec-from-file=-"],
                input_text="\n".join(offenders) + "\n",
            )
        except RuntimeError:  # unborn HEAD: restore needs a commit
            self._run_git(
                ["--literal-pathspecs", "rm", "--cached", "-r", "-q", "--pathspec-from-file=-"],
                input_text="\n".join(offenders) + "\n",
            )
        raise RuntimeError(
            f"staging verification failed: unapproved paths reached the index "
            f"and were unstaged: {offenders}"
        )

    def execute_staging(self, staging_result: StagingResult) -> StagingToken:
        """Execute ``git add`` for all files in ``staging_result.safe_staging_set``.

        Args:
            staging_result: Result from ``prepare_staging(preview_only=True)``.

        Returns:
            ``StagingToken`` capturing the resulting index state.

        Raises:
            ``ValidationError``: If the staging result is blocked.
            ``RuntimeError``: If git operations fail.
        """
        if not staging_result.is_safe_to_stage():
            raise ValidationError(
                reason="Cannot execute staging: outcome is 'blocked'.",
                blocked_files=staging_result.blocked_files,
                suggested_actions=[
                    "Remove sensitive or policy-violating files from the working tree.",
                    "Use exclude_paths to skip specific files.",
                    "Re-run git_manage(action='add') after resolving blocked files.",
                ],
            )

        # One ``git add -A`` for the whole approved set. Exclusions are applied by
        # construction: only approved paths are handed to git (one per line via
        # --pathspec-from-file, which also understands the C-quoted names that
        # ``git status --porcelain=v1`` prints), and --literal-pathspecs stops
        # glob characters in a filename from widening the set.
        staged_ok: list[str] = list(dict.fromkeys(staging_result.safe_staging_set))
        if staged_ok:
            self._run_git(
                [
                    "--literal-pathspecs", "add", "-A",
                    "--pathspec-from-file=-",
                ],
                timeout=120,
                input_text="\n".join(staged_ok) + "\n",
            )
            self._verify_index_within(staged_ok, staging_result.already_staged)

        # Build token
        tree_hash = compute_tree_hash(self.git_binary, self.repo_root)
        branch = get_current_branch(self.git_binary, self.repo_root)

        token = StagingToken(
            repo_path=str(self.repo_root),
            branch=branch,
            staged_files=staged_ok,
            tree_hash=tree_hash,
            risk_policy=self.policy.value,
        )
        logger.info(
            "execute_staging: staged %d files, tree_hash=%s",
            len(staged_ok),
            tree_hash,
        )
        return token

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prepare_staging(
        self,
        preview_only: bool = True,
        exclude_paths: list[str] | None = None,
        allow_risky: list[str] | None = None,
        include_paths: list[str] | None = None,
        authorized_paths: list[str] | None = None,
        cached_classifications: dict[str, tuple[bool, FileClassification]] | None = None,
    ) -> StagingResult:
        """Prepare and optionally execute staged file selection.

        Args:
            preview_only: If ``True``, analyse only without touching the index.
                If ``False``, run ``git add`` for files in the safe set.
            exclude_paths: Glob patterns for files to exclude from staging.
            allow_risky: Risk categories to promote from excluded/review to safe.
                Allowed values: ``["large-binary", "unknown"]``.
                ``"sensitive"`` is never allowed.
            include_paths: Optional repository-relative paths to classify and stage.
                When omitted, all changed and untracked paths are considered.
            authorized_paths: Repository-relative paths whose content-based
                sensitive finding was reviewed and explicitly authorized.
            cached_classifications: Optional ``{path: (is_tracked, classification)}``
                from a review snapshot whose worktree fingerprint still matches.

        Returns:
            ``StagingResult`` describing what was (or would be) staged.
        """
        import time as _time

        start = _time.monotonic()
        self._authorized_paths = {
            normalize_rel_path(p) for p in (authorized_paths or [])
        }
        self.authorized_risky = []

        # Read current git state
        git_files = self._read_git_status()
        already_staged = self._read_staged_files()

        logger.debug(
            "prepare_staging: %d candidate files, %d already staged",
            len(git_files),
            len(already_staged),
        )

        # Pre-filter include/exclude paths before classification.  Selected-path
        # staging must validate exactly the paths requested by the caller rather
        # than silently classifying and staging the whole worktree.
        selected_paths = {
            str(Path(path).as_posix()).lstrip("./")
            for path in (include_paths or [])
        }

        def selected(path: str) -> bool:
            if not selected_paths:
                return True
            normalized = str(Path(path).as_posix()).lstrip("./")
            return normalized in selected_paths

        pre_excluded: list[dict[str, str]] = []
        candidate_files: list[tuple[str, str]] = []
        for path, status_code in git_files:
            if not selected(path):
                continue
            matched_pat = match_exclude_pattern(path, exclude_paths)
            if matched_pat is not None:
                if not any(item.get("path") == path for item in pre_excluded):
                    pre_excluded.append(
                        {
                            "path": path,
                            "category": "excluded",
                            "reason": f"Excluded by exclude_paths pattern: {matched_pat}",
                        }
                    )
                logger.debug(
                    "exclude_paths (pre-filter): excluding %r (matched %r)",
                    path,
                    matched_pat,
                )
            else:
                candidate_files.append((path, status_code))

        remaining_already_staged: list[str] = []
        for path in already_staged:
            if not selected(path):
                # Existing staged entries outside a selected add set must remain
                # untouched, but do not include them in this staging operation.
                continue
            matched_pat = match_exclude_pattern(path, exclude_paths)
            if matched_pat is not None:
                if not any(item.get("path") == path for item in pre_excluded):
                    pre_excluded.append(
                        {
                            "path": path,
                            "category": "excluded",
                            "reason": f"Excluded by exclude_paths pattern: {matched_pat}",
                        }
                    )
            else:
                remaining_already_staged.append(path)

        # Classify remaining candidate files, reusing a still-valid review
        # snapshot where one exists. Paths whose content-risk authorization is in
        # play are always re-classified so an authorized finding is judged on the
        # current content, never on a cached verdict.
        cache = cached_classifications or {}
        classified: dict[int, FileClassification] = {}
        misses: list[tuple[int, tuple[str, str]]] = []
        for idx, (path, status_code) in enumerate(candidate_files):
            entry = cache.get(path)
            if (
                entry is not None
                and entry[0] == (not status_code.startswith("?"))
                and normalize_rel_path(path) not in self._authorized_paths
            ):
                classified[idx] = entry[1]
            else:
                misses.append((idx, (path, status_code)))
        if misses:
            for (idx, _item), fc in zip(
                misses, self.classifier.classify_batch([item for _i, item in misses])
            ):
                classified[idx] = fc
        classifications = [classified[i] for i in range(len(candidate_files))]
        self.last_classifications = {
            path: (not status_code.startswith("?"), classified[idx])
            for idx, (path, status_code) in enumerate(candidate_files)
        }
        self.classification_cache_hits = len(candidate_files) - len(misses)

        # Apply risk policy
        result = self._apply_policy(
            classifications,
            already_staged=remaining_already_staged,
            allow_risky=allow_risky,
        )

        # Merge pre-excluded files into excluded_files
        if pre_excluded:
            merged_excluded = list(pre_excluded)
            excluded_paths_seen = {item.get("path") for item in merged_excluded}
            for item in result.excluded_files:
                if item.get("path") not in excluded_paths_seen:
                    merged_excluded.append(item)
                    excluded_paths_seen.add(item.get("path"))
            result = StagingResult(
                outcome=result.outcome,
                safe_staging_set=result.safe_staging_set,
                excluded_files=merged_excluded,
                files_requiring_review=result.files_requiring_review,
                blocked_files=result.blocked_files,
                staging_token=result.staging_token,
                already_staged=result.already_staged,
            )

        elapsed = _time.monotonic() - start
        logger.debug(
            "prepare_staging: outcome=%r, safe=%d, excluded=%d, blocked=%d, %.3fs",
            result.outcome,
            len(result.safe_staging_set),
            len(result.excluded_files),
            len(result.blocked_files),
            elapsed,
        )

        if preview_only:
            return result

        # Execute staging
        token = self.execute_staging(result)
        return StagingResult(
            outcome=result.outcome,
            safe_staging_set=result.safe_staging_set,
            excluded_files=result.excluded_files,
            files_requiring_review=result.files_requiring_review,
            blocked_files=result.blocked_files,
            staging_token=token,
            already_staged=result.already_staged,
        )
