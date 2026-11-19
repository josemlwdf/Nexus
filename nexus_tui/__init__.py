"""Nexus TUI package."""

def main() -> None:
    """Launch the TUI without importing its UI dependencies at package load."""
    from .app.app import main as run_tui

    run_tui()

__all__ = ["main"]
