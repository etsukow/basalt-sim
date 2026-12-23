# Replay and validation

The graph workflow works with arbitrary queue names. The adapters here have additional shape and input requirements. Commands assume a source checkout, or an installed package and an exported example directory.

## Joint search

Try the self-contained example first. It writes one synthetic window, five pairs of timing curves, a hardware profile and a fixed trace. The directory must be new.

```sh
python -m examples.tuning demo
python -m basalt_sim tune demo/hardware.json demo demo/metadata.json demo/settings.json demo/bank.json --top 3
python -m basalt_sim tape demo/tape.bin
python -m basalt_sim tune demo/hardware.json demo demo/metadata.json demo/settings.json demo/bank.json --tape demo/tape.bin --record demo/record.json
```

For your own run, use an empirical capture and its matching metadata as described below. Keep device names `main`, `side`, `cpu`, `link`. Set their relative rates and capacities in the hardware profile. Settings include `workers`, `policy` (lru or fifo), `slots` (number of host expert entries), `density` (10, 40 or 120 active values per thousand) and optionally `upload_gb_s` and `download_gb_s`. The latter weight 3,584 bytes up and 16,384 bytes per assisted pair down. Worker count scales only the incremental CPU cost. The cache approximates hot or cold execution of single-row DOWN jobs across layers, starting cold per request. It does not simulate physical cache lines.

Each bank entry has a `base` key, ordered `widths` and named `options`. Store separate `train` and `check` arrays per option from paired timing repetitions. For source matching also store the `sass` fingerprint or CPU template ID for each option. Use source measurements from the same compiler, device and shape.

| Bank entry | Widths | Values per width |
|---|---|---|
| `dot` | assisted pair counts up to 40 | candidate time divided by reference time, linearly interpolated |
| `down128` | density times ten, plus 0 for hot or 1 for rotating weights | microseconds added per singleton expert |
| `latent_combine`, `mtp_concat`, `embed_streams` | 1, 2, 3, 4 | microseconds added per launch |

The engine recomputes the slower branch at each join for each CPU/UP pair. Other kernel deltas are additive. A heap finds the exact top K for these assumptions without executing every combination. The screened choice removes changes that fail to help across both splits. This uses the check split during selection. It cannot provide an independent validation of end-to-end throughput, numerical equivalence or interactions between new kernels.

### Fixed traces

The optional paired arguments `--tape` and `--record` anchor the reference to one measured duration. Use the original hardware profile. The record contains `signature` (SHA-256), `bad` (zero), `steps`, `routes`, `dots`, `jetons` (including first token) and `decode_s`. A list selects its first entry. The little-endian format has two unsigned counts, then up to 256 steps of 13 int32 values and 8,192 routes of 42 int32 and 40 float32 values. See [the synthetic writer](../examples/tuning.py) and reader (`basalt_sim/tape.py` in the source tree). Traces can contain sensitive token IDs and routing data. The CLI prints counts and a digest only.

The replay checks window positions, accepted prefixes, phase reads, layer order, shapes, expert IDs and weights. It uses the recorded path and total UP launch count. It estimates event durations and device placement from matched layer and width samples. The residual forces the baseline to the measured duration. Only relative predictions are meaningful. No model executes and no output tokens are generated.

## Generate and replay a profile

After the synthetic tutorial above, use these commands with an installed package or from the source root. The standalone app can consume these files. Creating the binary fixture requires importing the package.

```console
python -m basalt_sim inspect demo
python -m basalt_sim --output demo/profile.json fit demo demo/metadata.json
python -m basalt_sim run demo/hardware.json demo/profile.json --speed up=1.1 --timeline
```

This one-window example yields about 928.43 simulated tokens/s with the changed projection. Its single token does not establish accuracy. Use a fresh directory or filename for another run.

## Empirical replay

```sh
python -m basalt_sim inspect capture_directory
python -m basalt_sim cache capture_directory --policy lru --slots 96
python -m basalt_sim --output profile.json fit capture_directory training.json
python -m basalt_sim run hardware.json profile.json --speed up=1.10 --timeline
python -m basalt_sim check hardware.json profile.json holdout.json
```

The portable program reads traces. The 28-layer adapter expects an instrumented Mistral 5 engine. The engine is external. Synthetic tests (`tests/test_capture.py` in the source tree) generate the complete input format without a GPU. Expert routing traces can reveal workload characteristics. Use synthetic requests, keep raw data private and serve no user traffic from the instrumented build.

The input folder contains three aligned streams. Integer timestamps are nanoseconds. Decode requests must run one at a time with ten selected experts per row and 28 verifier layers. Index 28 belongs to the draft model.

* `gpu.bin` contains little-endian records in Python struct format `<QQQIHH40H`. Each holds GPU ring time, merge time, wait duration, CPU ticket or zero, layer, row count and up to 40 expert IDs with main-device hits in bit 15.
* `host.bin` uses `<QQQQQIIfffHH` for start, dispatch, receipt, worker completion, return, ticket, assisted pair count, three CUDA event intervals in µs (upload, projection, download), layer and rows. A zero interval indicates missing timing. Host timestamps and GPU timestamps belong to different clocks. Match on ticket and order, never subtract across clocks.
* `windows.csv` has no header. The columns are slot, width, kept rows, accepted proposals, produced counter, final flag, host start, verifier finish, window end and cumulative counts of GPU and host records. The last 28 non-draft events must be the verifier layers in order. Earlier prompt reads are discarded.

Training metadata contains `requests` in trace order, `resident_mib` by device, and a positive reference `link_gb_s`. Each training request specifies `case`, total decoded `tokens` after the first token and the two cumulative record counts `gpu` and `host` at the final window. Use a prefix of the capture. Optional `reference_s` is the summed decode time of an equivalent uninstrumented training run. It calibrates one global duration multiplier. Never use holdout data for this value.

The version 2 profile replays the critical path at every captured verifier layer. The main branch runs from ring to merge. The other branch uses host times and median CUDA intervals by assisted pair count, with nearest-count fallback. Durations are bounded by the observed receipt and critical path. The model preserves hidden work on hits and treats waits below or equal to one microsecond as synchronization noise. The residual verification time and time outside the verifier are separate groups. A speed change recomputes overlap with a maximum at every join. Calibration does not establish that the sensitivity of an individual kernel is correct.

Use the four devices in [hardware.json](../examples/hardware.json) with zero additional latency. Match the reference link bandwidth first. Scale `rate` for a device, `gb_s` for the link or use `--speed` with `verify`, `draft`, `parallel`, `cpu`, `up`, `pcie` or `tail`. The last five support layer IDs such as `@up3`. Timeline mode reports mean path and exposed delay per layer. Captured memory placement, speculative acceptance and expert choices remain fixed. Empirical replay cannot extrapolate prefill, a new context distribution or a new routing policy.

## MoE verification cost on recorded solo windows

Use the CPU-only evaluator to measure the value of knowing which experts a verification pass will activate. It reads a v2 capture directory and a separate ordered JSON array, one object per request. Supply a task label, integer sampling seed, active request count, cumulative GPU and host record counts at the request boundary and the sum of the recorded kept rows. For example, an entry could be `{"task":"code","seed":31,"active":1,"gpu":5380,"host":5080,"committed":383}`. Use unique task/seed pairs and include the held-out combination, both single holdouts, and at least 16 training windows per width from 1 through 4.

```sh
python -m basalt_sim verifier-cost capture manifest.json --task code --seed 31
python -m basalt_sim verifier-cost capture manifest.json --task code --seed 31 --target cycle
```

All requests matching either held-out label are excluded from fitting. The report separates the two single holdouts and their intersection. Width-specific regression uses a fixed ridge penalty on standardized features. The timing control uses prior verification times and age. The past model adds prior expert union, host work, side-card UP dispatch counts and synchronization wait. Oracle models use actual current routing and are unavailable to a live decision. Counts of side launches and dispatched token/expert pairs proxy traffic for a fixed projection layout. The capture has one active request. Other concurrency levels are rejected.

The default target spans verifier entry to exit. The cycle target spans consecutive verifier starts within one request, ending at recorded emission for the last window. The throughput replay keeps recorded committed rows and, for the verifier target, the rest of each cycle fixed. It estimates throughput of the recorded trace only. Changing a window decision would require new measurements. The `Cost.before` API prices each width before calling `Cost.observe` once for the completed window. Reset `History` for each request. The predictor never consumes a future cycle boundary, even when trained on the cycle target.

## Virtual session bridge

Call `basalt_sim.virtual.runtime_profile(profile, resident_mib)` to check a two-card memory budget and the relative speed settings. Provide `main`, `side` and `cpu` with integer `capacity_mib` and positive `rate`, and `link` with positive `gb_s`. Rates are relative to the calibration. A faster architecture needs new measurements for a reliable estimate.

`basalt_sim.virtual.decode_report(done, report)` checks the engine counters against the observed launches for the 28-layer adapter. It labels synthetic generation and computes decode throughput as (generated tokens − 1) divided by decode seconds, following the first-token convention of the external benchmark. It rejects cancelled and incomplete runs. The virtual session does not check numerics or output quality.

## Hardware calibration and offline replay

The timing bank supports observed CUDA timings, separate validation runs and offline replay of measured launch counts. The optional [collector](../tools/collect.cpp) uses CUPTI activity records. The simulator still runs with the Python standard library alone.

Use only a trusted GPU test process on an isolated machine. The collector runs inside that process. The following example assumes a Linux CUDA toolkit with CUPTI 13.3 headers and a matching shared library. Adjust the two roots for your installation. Use an existing standalone, deterministic GPU parity test that exits cleanly and synchronizes its work. Give each workload a distinct case name, including any input, shape, clock, driver or hardware changes. Keep the executable unchanged between runs.

```sh
export CUDA_HOME=/usr/local/cuda
export CUPTI_HOME="$CUDA_HOME/extras/CUPTI"
g++ -std=c++20 -O2 -shared -fPIC -pthread tools/collect.cpp \
  -I"$CUDA_HOME/include" -I"$CUPTI_HOME/include" -L"$CUPTI_HOME/lib64" \
  -Wl,-rpath,"$CUPTI_HOME/lib64" -lcupti -o collect.so
export BENCH=/absolute/path/to/your/parity-test
python3 - <<'PY'
from pathlib import Path
import os, subprocess, json, hashlib
exe = Path(os.environ["BENCH"]).resolve(strict=True)
for run in ("train", "holdout"):
    folder = Path(run).absolute()
    folder.mkdir(mode=0o700)
    out = folder / "example.tsv"
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    env = dict(os.environ, CUDA_INJECTION64_PATH=str(Path("collect.so").absolute()),
               BS07_OUT=str(out))
    env.pop("BS07_SNAPSHOT", None)
    code = subprocess.run([exe], env=env).returncode
    case = dict(name="example", executable=exe.name, code=code, sha256=digest,
                bytes=out.stat().st_size if out.exists() else 0)
    out.with_suffix(".json").write_text(json.dumps(case))
PY
python -m basalt_sim --output bank.json calibrate-gpu train --validate holdout
python -m basalt_sim timings bank.json --case example --validated --top 5
python3 - <<'PY'
import json
rows = json.load(open("bank.json"))["rows"]
mix = {r["id"]: r["validation_n"] for r in rows if "validation_n" in r}
if not mix:
    raise SystemExit("No comparable groups. Repeat launches inside the benchmark.")
with open("mix.json", "w") as f:
    json.dump(mix, f)
PY
python -m basalt_sim replay-gpu bank.json mix.json --validated
```

The V1 tab-separated file contains flush status, losses, device names, grouped kernels and an end count. The importer rejects failed tests, incomplete output and inconsistent totals. Each group records every launch in the total and retains up to 512 durations by deterministic reservoir sampling. Percentiles use these samples. The mean uses all durations. Manifests may provide a SHA-256 per case or a directory-level `binaries.sha` JSON mapping executable names to SHA-256 values. Hashes identify the test executable. Pin shared libraries, external modules and arguments separately.

Validation joins only equal case names, binary hashes, exact mangled symbols, card ordinals, device names, launch geometry, register and shared memory usage, cluster dimensions and graph mode. `--minimum` defaults to five launches per group **in each run**. Relative error compares the training median to the held-out median. Sparse groups stay visible in `timings` and are excluded from replay. The CLI accepts `--symbol`, `--card` or `--id` to narrow a query.

A replay file maps group IDs to positive launch counts. The output sums observed means and medians separately for each GPU. Kernels may overlap, wait on other work or run on different streams. These sums exclude host work and transfers. They cannot establish end-to-end latency or tokens per second. Instrumentation can change timing. A new implementation requires new measurements or a separately validated predictor. This tool neither executes model arithmetic nor serves generated text.

### Timing file layout

Pair each NAME.tsv with NAME.json in the same folder. The JSON manifest uses name (matching the file stem), executable, code (integer exit status, zero required), bytes (actual TSV size) and sha256 (lowercase hexadecimal). The optional binaries.sha maps executable names to those hashes. Keep the two measurement series in different directories.

TSV lines use literal tabs and a trailing newline. The header has four fields, V1 and three zero status counters. D records give a card ordinal and device name. Each K row gives a symbol, card ordinal, three grid dimensions, three block dimensions, register count, static and dynamic shared memory bytes, three cluster dimensions, a graph flag (0 or 1), the launch count, the total nanoseconds and up to 512 sampled durations in nanoseconds. The last line has END and the K row count. The portable tests construct a matching train and holdout pair entirely in memory or temporary files.

Treat reported card time as work. To estimate throughput for overlapping operations, use a measured dependency graph with transfers and host activity. Check predicted end-to-end throughput on an independent workload.
