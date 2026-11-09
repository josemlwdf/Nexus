"""Workspace root entry point for the Flask backend."""

from agent_backend.app import create_app

app = create_app()


def main() -> None:
    """Run the backend service."""
    app.run(host="0.0.0.0", port=8000, debug=False)


if __name__ == "__main__":
    main()
