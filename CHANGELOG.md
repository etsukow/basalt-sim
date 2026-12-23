# Changelog

## 0.10.0rc1

- Add a deterministic CPU demo with a text chart, JSON output and an exportable example kit.
- Package examples, guides and notices with the wheel and zipapp. Build source and runtime formats from an explicit file list.
- Add `--version`, UTF-8 output files and help summaries. Keep the existing graph, summary, empirical, calibration and source comparison commands.
- Fix CLI dispatch for `fit` and CUDA discovery in the portable kernel example. Make timing fixture sizes independent of line-ending conversion.
- Reject ambiguous JSON values and unsafe capture members. In `fit-transfer` use relative filenames below the working directory or a trusted `--root`.
- Add multi-version smoke tests and a proposed cross-platform CI workflow.

## 0.9.0

Added a timing-ratio predictor trained on paired CUDA binaries. Earlier iterations introduced graph simulation, measured trace replay, expert-cache models, kernel inspection, timing banks and virtual-session counters.
