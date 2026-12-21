"""Run the Ground Insight check scripts used by local work and CI."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    "run_multivariate_checks.py",
    "run_sampling_checks.py",
    "run_rgw_changepoint_checks.py",
    "run_layout_consistency_checks.py",
)


def main() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for name in CHECKS:
        path = Path(__file__).resolve().parent / name
        print(f"\n=== {name} ===")
        runpy.run_path(str(path), run_name="__main__")
    print("\nAll Ground Insight checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
