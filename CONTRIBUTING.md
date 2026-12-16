# Contributing

Issues and pull requests are welcome, especially from people with access to the real BALLADEER files.

1. Fork and clone, then `pip install -e ".[dev]"`.
2. Make your change and add or update tests in `tests/`.
3. Run `pytest -q` and `python scripts/run_synthetic_demo.py --n-per-group 4 --n-perm 50`; both must pass.
4. Open a pull request describing what changed and why.

Most useful contributions: fixing column-name assumptions in `src/adhd_errors/io.py` against the real CSV files, wiring the
Attention Robots game-score and Emotiv loaders, and adding ICA-based artefact removal.
