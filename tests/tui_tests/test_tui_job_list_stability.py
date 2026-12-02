"""Regression tests: sidebar job list updates must not flicker.

The job list once updated via ``ListView.clear()`` plus a full rebuild on
every refresh, which made the sidebar visibly flicker whenever a running
session pushed a progress event. These tests pin the diff-based update:
existing rows must be reused (same widget instances) across renders.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from nexus_tui.app.app import NexusTUI
from nexus_tui.app.config import TUISettings
from nexus_tui.app.shared import JobState
from nexus_tui.app.ui.widgets import JobItem, WorkingDirHeaderItem


def _settings() -> TUISettings:
    return TUISettings(
        api_base_url="http://127.0.0.1:8000",
        poll_seconds=3600,
        refresh_seconds=3600,
        healthcheck_seconds=3600,
        max_consecutive_failures_before_disconnect=3,
        theme=None,
        config_file=Path("tui.json"),
    )


def _job(job_id: str, working_directory: str | None, status: str = "running") -> JobState:
    return JobState(
        id=job_id,
        status=status,
        prompt="hi",
        history=[],
        output=None,
        error=None,
        created_at=None,
        updated_at=None,
        working_directory=working_directory,
    )


async def _settle(app: NexusTUI, expected_jobs: list[str]) -> list:
    """Yield to the event loop until pruned rows leave the DOM.

    Checks membership only; callers assert ordering themselves.
    """
    list_view = app.query_one("#job-list")
    expected = set(expected_jobs)
    for _ in range(50):
        await asyncio.sleep(0)
        job_ids = {
            item.job_id for item in list_view.children if isinstance(item, JobItem)
        }
        pruning = [item for item in list_view.children if item._pruning]
        if not pruning and job_ids == expected:
            return list(list_view.children)
    raise AssertionError("job list did not settle to expected rows")


def test_job_list_update_reuses_existing_items() -> None:
    """A second render must reuse widget instances instead of rebuilding."""
    app = NexusTUI(_settings())
    app.jobs = {
        "job-a": _job("job-a", "/work/alpha"),
        "job-b": _job("job-b", "/work/alpha"),
    }
    app.job_order = ["job-a", "job-b"]

    async def run_test() -> None:
        async with app.run_test():
            app._render_job_list()
            await _settle(app, ["job-a", "job-b"])
            list_view = app.query_one("#job-list")
            first_pass = list(list_view.children)
            assert len(first_pass) == 3  # header + two jobs

            # Status change for one job: rows must be reused, not recreated.
            app.jobs["job-a"] = _job("job-a", "/work/alpha", status="completed")
            app._render_job_list()
            await _settle(app, ["job-a", "job-b"])
            second_pass = list(list_view.children)
            assert len(second_pass) == 3
            assert second_pass == first_pass
            assert all(isinstance(item, (JobItem, WorkingDirHeaderItem)) for item in second_pass)

            # The updated job's label reflects the new status.
            updated = next(
                item for item in second_pass
                if isinstance(item, JobItem) and item.job_id == "job-a"
            )
            assert "Completed" in str(updated._label.render())

    asyncio.run(run_test())


def test_job_list_new_and_removed_jobs_are_spliced_in_place() -> None:
    """New jobs get their own row; removed jobs leave without a rebuild."""
    app = NexusTUI(_settings())
    app.jobs = {"job-a": _job("job-a", "/work/alpha")}
    app.job_order = ["job-a"]

    async def run_test() -> None:
        async with app.run_test():
            app._render_job_list()
            await _settle(app, ["job-a"])
            list_view = app.query_one("#job-list")
            original_items = [item for item in list_view.children if isinstance(item, JobItem)]
            assert [item.job_id for item in original_items] == ["job-a"]

            # A new job in a second directory joins the list.
            app.jobs["job-b"] = _job("job-b", "/work/beta")
            app.job_order = ["job-b", "job-a"]
            app._render_job_list()
            children = await _settle(app, ["job-a", "job-b"])
            items = [item for item in children if isinstance(item, JobItem)]
            assert [item.job_id for item in items] == ["job-b", "job-a"]
            headers = [item for item in children if isinstance(item, WorkingDirHeaderItem)]
            assert len(headers) == 2
            assert {header.working_dir for header in headers} == {"/work/alpha", "/work/beta"}
            # The pre-existing row survived the update.
            assert items[1] is original_items[0]

            # Removing a job leaves a consistent list without a full rebuild.
            app.jobs.pop("job-b")
            app.job_order = ["job-a"]
            app._render_job_list()
            children = await _settle(app, ["job-a"])
            remaining = [item for item in children if isinstance(item, JobItem)]
            assert [item.job_id for item in remaining] == ["job-a"]
            assert remaining[0] is original_items[0]
            headers = [item for item in children if isinstance(item, WorkingDirHeaderItem)]
            assert [header.working_dir for header in headers] == ["/work/alpha"]

    asyncio.run(run_test())


def test_job_list_active_job_is_selected() -> None:
    """The active job's row is selected after updates."""
    app = NexusTUI(_settings())
    app.jobs = {
        "job-a": _job("job-a", "/work/alpha"),
        "job-b": _job("job-b", "/work/alpha"),
    }
    app.job_order = ["job-a", "job-b"]
    app.active_job_id = "job-b"

    async def run_test() -> None:
        async with app.run_test():
            app._render_job_list()
            await _settle(app, ["job-a", "job-b"])
            list_view = app.query_one("#job-list")
            selected = list_view.index
            children = list(list_view.children)
            assert selected is not None
            assert children[selected].job_id == "job-b"

            # Switching the active job moves the selection without a rebuild.
            app.active_job_id = "job-a"
            app._render_job_list()
            await _settle(app, ["job-a", "job-b"])
            children = list(list_view.children)
            assert list_view.index == children.index(
                next(item for item in children if isinstance(item, JobItem) and item.job_id == "job-a")
            )

    asyncio.run(run_test())
