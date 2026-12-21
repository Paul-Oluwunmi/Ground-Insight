"""Start the Ground Insight notebook server inside the container."""

from __future__ import annotations

import os
import sys


def main() -> None:
    host = os.environ.get("GROUND_INSIGHT_HOST", "0.0.0.0")
    port = os.environ.get("GROUND_INSIGHT_NOTEBOOK_PORT", "8888")
    workdir = os.environ.get("GROUND_INSIGHT_HOME", "/opt/ground-insight")
    os.chdir(workdir)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "jupyter",
            "notebook",
            f"--ip={host}",
            f"--port={port}",
            "--no-browser",
            "--NotebookApp.token=",
            "--NotebookApp.password=",
        ],
    )


if __name__ == "__main__":
    main()
