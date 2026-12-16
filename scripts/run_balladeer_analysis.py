"""Run the full analysis on the real BALLADEER dataset.

Usage:  python scripts/run_balladeer_analysis.py --data-root /path/to/BALLADEER [--max-per-group 20]

Download the dataset yourself from IEEE DataPort (doi:10.21227/nevp-3a70); it is not redistributed here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adhd_errors.run import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" not in args:
        args += ["--out", "results/balladeer"]
    main(["run", *args])
