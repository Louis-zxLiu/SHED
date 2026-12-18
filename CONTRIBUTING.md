# Contributing

Use Python 3.11+ and install `pip install -e ".[test]"`. Run `ruff check .` and `pytest -q` before opening a pull request. Add a small offline regression test for changes to scoring, model adapters or metrics.

Keep private paths, credentials, prompts, trajectories and model weights out of commits.
