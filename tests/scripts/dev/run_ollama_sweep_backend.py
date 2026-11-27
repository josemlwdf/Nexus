"""Run a separate Nexus API instance for an Ollama MCP tool sweep."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_backend.app import create_app


if __name__ == "__main__":
    create_app().run(
        host="0.0.0.0",
        port=int(os.getenv("NEXUS_SWEEP_PORT", "8001")),
        debug=False,
        use_reloader=False,
    )
