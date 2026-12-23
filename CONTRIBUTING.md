# Contributing

Use a fresh source checkout with Python 3.10 or later. No CUDA runtime is required for the portable tests.

```console
python -m unittest discover -s tests -v
python -m basalt_sim demo
python package.py
python dist/basalt-sim.pyz demo
```

For the optional host arithmetic check on Linux, run `g++ -std=c++20 -O2 tests/llm_host.cpp -o llm-check` followed by `./llm-check`. This checks scalar reference bodies only.

## Packaging

The source of the version is `basalt_sim/__init__.py`. Add any intended distribution files to the sorted `release-files.txt`. Update `basalt_sim/assets.py` for new exported resources. Never add real capture data. Use a clean virtual environment and an empty dist directory for release checks.

```console
python -m pip install build "hatchling>=1.27,<2"
python package.py
python -m build --no-isolation
python tools/verify_release.py
```

The last command checks the exact archive contents and payload bytes, tests the portable executable, installs the wheel into a temporary environment without a network index and runs the CLI outside the checkout. The default build creates an sdist and builds its wheel from that sdist. Repeat with the same Python, compression libraries and build tools to compare archive hashes. Use LF line endings. On Windows run commands with the selected environment's python.exe.

## Changes

Include a minimal synthetic example, tests for invalid input, units and an explanation of what remains unmodeled. For a scheduling change, compare the critical path and queue utilization. For a predictor change, report held-out errors, what was reserved, and whether machine code was shared between splits. Validate numerical equivalence separately on an authorized machine.

Keep credentials, personal paths, prompts, device captures, model files, compiled binaries and proprietary code out of commits, test logs and public issues. Report suspected security problems privately to the maintainer. Only contribute material you have the right to license.
