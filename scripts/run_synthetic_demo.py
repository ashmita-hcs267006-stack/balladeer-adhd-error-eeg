"""Run the full analysis on a synthetic cohort (no data download needed).

Usage:  python scripts/run_synthetic_demo.py [--n-per-group 8] [--out results/synthetic_demo]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adhd_errors.run import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" not in args:
        args += ["--out", "results/synthetic_demo"]
    main(["demo", *args])
