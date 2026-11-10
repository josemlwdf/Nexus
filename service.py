"""Workspace root entry point for the Flask backend."""

from agent_backend.app import create_app

# ``spawn`` re-imports the main module under this name in child processes.
# Keep those imports free of backend startup side effects (including recovery
# of child jobs that are still running in the parent process).
if __name__ != "__mp_main__":
    app = create_app()


def main() -> None:
    """Run the backend service."""
    app.run(host="0.0.0.0", port=8000, debug=False)


if __name__ == "__main__":
    main()
