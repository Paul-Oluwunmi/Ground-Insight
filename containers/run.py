"""Build and start Ground Insight with Docker, Podman, Apptainer, or Singularity."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "ground-insight:latest"
SIF = ROOT / "ground-insight.sif"
DEF = ROOT / "containers" / "ground-insight.def"
WORKDIR = "/opt/ground-insight"
DATA_SUFFIXES = {".csv", ".xlsx", ".xls"}
DATA_DIRS = ("large_dataset", "folder_mode_data", "folder_mode_data_2")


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


def _host_data_paths() -> list[tuple[Path, str]]:
    """Local notebook and data paths mounted into the container."""
    mounts: list[tuple[Path, str]] = []
    notebook = ROOT / "Gwldd.ipynb"
    if notebook.exists():
        mounts.append((notebook, f"{WORKDIR}/Gwldd.ipynb"))
    for path in sorted(ROOT.iterdir()):
        if path.is_file() and path.suffix.lower() in DATA_SUFFIXES:
            mounts.append((path, f"{WORKDIR}/{path.name}"))
    for name in DATA_DIRS:
        folder = ROOT / name
        if folder.is_dir():
            mounts.append((folder, f"{WORKDIR}/{name}"))
    return mounts


def main() -> None:
    engine = _engine()
    print(f"Using {engine}")

    if engine in {"podman", "docker"}:
        containerfile = "Containerfile" if engine == "podman" else "Dockerfile"
        _run([engine, "build", "-t", IMAGE, "-f", containerfile, "."])
        ports = [
            "-p",
            "127.0.0.1:8888:8888",
        ]
        for port in range(8050, 8071):
            ports.extend(["-p", f"127.0.0.1:{port}:{port}"])
        volumes: list[str] = []
        for source, target in _host_data_paths():
            volumes.extend(["-v", f"{source}:{target}"])
        _run(
            [
                engine,
                "run",
                "--rm",
                "-it",
                *ports,
                *volumes,
                IMAGE,
            ]
        )
        return

    if not SIF.exists():
        _run([engine, "build", str(SIF), str(DEF)])
    binds: list[str] = []
    for source, target in _host_data_paths():
        binds.extend(["--bind", f"{source}:{target}"])
    _run([engine, "run", *binds, str(SIF)])


if __name__ == "__main__":
    main()
