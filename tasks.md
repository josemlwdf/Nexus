# Subagent Delegation Tasks

- [x] Define persisted child-job metadata and database helpers for parent linkage, selected categories, working path, and lifecycle status.
- [x] Add Handy Coder category discovery and a restricted client/executor that filters discovery and rejects direct invocation outside the allowlist.
- [x] Add the `spawn_subagent` schema and parent-only tool routing; ensure child tool construction excludes delegation.
- [x] Implement dedicated-process child execution with configured model/provider, absolute cwd, and requested thinking effort.
- [x] Track concurrent children, append completion summaries to parent history, and resume the parent after each child completion.
- [x] Propagate parent cancellation to child processes and reconcile interrupted children after backend restart.
- [x] Add regression coverage for schemas, enforcement, process arguments, concurrency, cancellation, restart, and parent resumption.
- [x] Add a full job-creation-to-delegation pipeline test that starts two children, observes independent completion, and verifies parent validation.
- [x] Run the complete test suite with no failures. Final verification: `wsl -d kali-linux bash -lc 'cd /mnt/d/nexus && .venv/bin/python -m pytest -q tests'` — 234 passed, 2 skipped.
