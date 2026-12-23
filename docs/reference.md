# CLI reference

Use `python -m basalt_sim COMMAND --help` for positional order, flags and defaults. Substitute `python basalt-sim.pyz` for the portable file. Global `--version` prints the package version. Place `--output FILE` **before** the command to create a new UTF-8 output file without shell redirection. All commands except the text demo return JSON on success. Invalid arguments and rejected files normally exit with code 2 and a message on stderr.

## Portable offline commands

| Command and positional arguments | Purpose and options |
|---|---|
| `demo` | Compare four synthetic schedules. `--json` prints numbers and `--export DIR` copies guides and examples to a new directory. |
| `run HARDWARE TRACE` | Graph, summary or fitted event profile. Repeat `--speed TAG=FACTOR` or use `--speed "@ID=FACTOR"`. `--timeline` includes per-window events or per-layer means. |
| `sweep HARDWARE TRACE GRID` | Rank up to 10,000 combinations, highest aggregate tokens/s first. |
| `check HARDWARE TRACE OBSERVATIONS` | Validate case rates. `--fallback` explicitly allows a missing case. |
| `cache FILE` | JSONL or capture directory. Requires `--slots N` per layer. Policies `lru` (default), `fifo`, `static` via `--policy`. `--expert-bytes N` enables byte accounting. |
| `inspect DIRECTORY` | Check aligned capture files and report counters. |
| `fit DIRECTORY METADATA` | Fit a version 2 profile on a training prefix. Save with global `--output`. |
| `tape FILE` | Validate a bounded binary tape. `--sha256 HEX` pins its content. |
| `tune HARDWARE DIRECTORY METADATA SETTINGS BANK` | Rank joint settings. `--top N` limits results. Pair `--tape FILE` with `--record JSON` for frozen replay. Optional source candidates require extra tools. |
| `verifier-cost DIRECTORY MANIFEST` | Requires `--task LABEL --seed N`. `--target verify` or `--target cycle` selects the time interval. |
| `calibrate-gpu DIRECTORY` | Import existing CUPTI files offline. `--validate DIR` compares a separate series. `--minimum N` defaults to 5 launches per group. |
| `timings BANK` | Query with `--case NAME`, `--symbol NAME`, `--card N`, `--id HASH`, `--validated` and `--top N`. |
| `replay-gpu BANK WORKLOAD` | Sum launch times by card. `--validated` requires validation. |
| `catalog ROOT` | List CUDA definitions and possible including units using a source scanner. No compiler needed. |

`run`, `check` and `sweep` also accept `--samples FILE` for cost calibration and `--overlap FRACTION` for assisted summaries. See [workloads](workloads.md) and [capture formats](replay.md).

## Optional local tools

| Command | Required input |
|---|---|
| `symbols BINARY` | ELF object, CUDA cubin or compilable source. |
| `machine BINARY SYMBOL` | Same, optionally `--against BINARY SYMBOL --scenario FILE`. Select a native disassembler with `--objdump TOOL`. |
| `kernel HARDWARE TRACE MODEL REFERENCE CANDIDATE` | Compatible specialized source pair, fitted model and empirical event profile. |
| `generate SOURCE OUTPUT` | Trusted Basalt snapshot, dedicated scratch directory and optionally `--jobs N` (1–8). |
| `fit-transfer PAIRS` | Measured CUDA pairs, optionally `--root DIR` for their relative paths. |
| `predict-transfer MODEL REFERENCE CANDIDATE` | Matching cubins. Select entries with `--symbol` and `--candidate-symbol`. Supply launch geometry with `--shape FILE`. |

These commands and `tune --candidates FOLDER SOURCE MODELS` accept `--cuda ROOT`. `symbols` and `machine` also accept `--arch`, `--march` and repeated `-I DIR`. See [kernel tools](kernels.md). No command benchmarks a supplied program.

## Common problems

| Symptom | Action |
|---|---|
| Python cannot find `basalt_sim` | Use the repository root or the interpreter where you installed the wheel. The Python import uses an underscore. |
| Cannot find `examples` | Run `demo --export tutorial` and change into `tutorial`. Use an absolute path to the zipapp from there. |
| File already exists | Choose a fresh export directory or output file. |
| Invalid JSON, duplicate key or non-finite number | Use UTF-8, unique keys, double quotes and finite numeric literals. On Windows prefer `--output` to shell redirection. |
| Unknown tag or operation | Use the exact tag or quote `"@id=1.1"`. Each ID must be unique within its case. |
| Memory budget exceeded | Check MiB and include workspace. An infeasible model must be resized or assigned a larger actual device. |
| Missing field or impossible overlap | Check units, input version and consistency across width bins. Empirical device latencies must be zero. |
| Capture incomplete or counts disagree | Keep the three streams from one run. Export after synchronization and clean shutdown. |
| No matching measurement | Check spelling, binary hash, launch shape, minimum samples and the skipped groups in the bank. |
| Missing compiler or CUDA command | Use the portable workflow or install the optional tools separately on Linux. |
| Little change in tokens/s | Inspect the timeline for a slower parallel branch or overhead excluded from the speed factor. |

Treat files as local data from trusted sources. Directory readers reject symlinked members and traversal. Compiler workflows run outside a sandbox. Large inputs can consume substantial memory or processing time. Never use these commands as an unrestricted file upload service.
