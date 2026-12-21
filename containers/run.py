"""Build and start Ground Insight with Docker, Podman, Apptainer, or Singularity."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "ground-insight:latest"
SIF = ROOT / "ground-insight.sif"
DEF = ROOT / "containers" / "ground-insight.def"


def _run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.check_call(command, cwd=ROOT)


def _engine() -> str:
    for name in ("podman", "docker", "apptainer", "singularity"):
        if shutil.which(name):
            return name
    raise SystemExit(
        "Install Docker, Podman, Apptainer, or Singularity, then run this again."
    )


def _mount() -> str:
    return str(ROOT)


def main() -> None:
    engine = _engine()
    print(f"Using {engine}")

    if engine in {"podman", "docker"}:
        containerfile = "Containerfile" if engine == "podman" else "Dockerfile"
        inspect = subprocess.run(
            [engine, "image", "inspect", IMAGE],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if inspect.returncode != 0:
            _run([engine, "build", "-t", IMAGE, "-f", containerfile, "."])
        ports = [
            "-p",
            "127.0.0.1:8888:8888",
        ]
        for port in range(8050, 8071):
            ports.extend(["-p", f"127.0.0.1:{port}:{port}"])
        _run(
            [
                engine,
                "run",
                "--rm",
                "-it",
                *ports,
                "-v",
                f"{_mount()}:/opt/ground-insight",
                IMAGE,
            ]
        )
        return

    if not SIF.exists():
        _run([engine, "build", str(SIF), str(DEF)])
    _run([engine, "run", "--bind", f"{_mount()}:/opt/ground-insight", str(SIF)])


if __name__ == "__main__":
    main()
