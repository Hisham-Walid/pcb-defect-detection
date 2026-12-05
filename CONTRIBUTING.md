# Contributing

1. Create a branch from `main`.
2. Keep datasets, checkpoints, and generated runs out of Git.
3. Run `ruff check src tests` and `python -m unittest discover -s tests -v`.
4. Add tests for behavior changes.
5. Never add performance claims without a committed machine-readable evaluation report and enough
   metadata to reproduce the run.

Bug reports should include the operating system, Python/PyTorch/Ultralytics versions, exact command,
traceback, and (when licensing permits) the smallest input that reproduces the issue.

