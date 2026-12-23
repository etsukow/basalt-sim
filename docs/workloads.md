# Workloads and calibration

Run these commands from the repository root or from an exported example directory. All numbers below are synthetic.

## Model a machine

Copy [hardware.json](../examples/hardware.json) into a separate local directory. Name each device or shared link. Every name defines a single serial queue. Model a whole CPU worker pool as one device using its measured aggregate speed. Separate independent engines into distinct queues. Two transfers assigned to the same link serialize.

| Device field | Meaning |
| --- | --- |
| gb_s | Effective decimal GB/s for memory or payload transfers |
| gflops | Effective billions of floating point operations per second |
| latency_us | Fixed overhead per operation, default 0 |
| capacity_mib | Available budget in binary MiB |
| rate | Relative multiplier on variable work speed, default 1 |
| description | Optional note, never used to guess performance |

Use sustained rates measured at the right precision, batch shape and power setting. An operation with a fixed measured duration ignores changes in bandwidth unless it specifies a reference rate. Use `rate` for such a device, or calibrate it on the target machine. Avoid scaling the same improvement twice.

## Supply a workload

[decode.json](../examples/decode.json) is a version 1 operation graph. Each case describes one representative window, its repeat count `windows` and the total number of decoded `tokens` across those repeats, excluding the first token of each request. Cases and repeats run sequentially. Use separate cases for windows with different costs. Specify resident memory by device in `resident_mib`. A deficit rejects the run. Include temporary buffers and runtime overhead when estimating a physical peak.

Each operation has a unique string `id` within the case, a `device`, a cost group `tag` and optional predecessor IDs in `after`. The scheduler dispatches ready operations in dependency completion order, breaking ties by input position. The finish time of the last operation determines the window duration. The model supports overlap across queues. It does not infer cache contention, preemption, batching or clock variation.

Choose one cost model per operation.

* Supply a measured variable cost in `us`. Optionally scale by reference rate divided by target device rate using one of `ref_gb_s` or `ref_gflops`.
* Supply `bytes`, `flops` or both. The variable cost in µs is the larger of bytes / (1,000 × GB/s) and FLOPs / (1,000 × GFLOP/s).

Add `overhead_us` for operation-specific fixed work. Device latency and this overhead are excluded from speedups. Declare `traffic_bytes` explicitly to count selected transfers separately from memory reads. The result reports logical traffic, per-queue busy fraction, remaining budget, total work per tag and aggregate throughput. Work can overlap. Busy fractions are simulated queue occupancy. Optional `ttft_us`, `proposed` and `accepted` are carried forward as input statistics. They never enter decode time.

## Evaluate a change

* Use `--speed TAG=FACTOR` to divide that group's variable time by a positive factor. A drop from 12 to 10 µs uses 1.2. A 10% time reduction uses 1/0.9. Use `--speed @ID=FACTOR` to change a specific operation across cases. Tag and ID factors multiply. Edit the graph for changes to dependencies, allocation or routing.
* Use `--samples examples/samples.json` for isolated measurements. Each tag's median measured/expected time ratio multiplies its variable duration. Keep fixed overhead out of those samples. Separate tags by relevant shape when ratios differ. For `sweep`, pass a JSON mapping from tags or @IDs to lists of speed factors. The grid supports up to 10,000 combinations.
* Use `check` with independent [observations](../examples/observations.json). It reports predicted and observed aggregate rates, signed relative bias, mean absolute percentage error and nearest-rank p95 absolute percentage error per observation. Unknown cases fail unless `--fallback` explicitly selects the overall profile rate. Those names appear in `fallback_cases`. Small differences need real paired benchmarks.
* Use `cache` for an independent streaming replay of [JSONL routing events](../examples/routes.jsonl). Each layer gets its own slots. References are processed in order, even within a row. LRU and FIFO start cold and load on misses. Static assumes preloaded ranks below the slot count and no fill traffic. Misses are counts, with no automatic conversion to token latency.

## Reconstruct hybrid measurements

[summary.json](../examples/summary.json) provides an alternative to raw event graphs. Use device names `main`, `cpu`, `side` and `link`. Keep device latency zero at calibration. Width bins start at one and contain mean synchronization delays `wait_us` by layer. For an assisted run, include the mean branch duration, time until receipt including transfers and average upload/download bytes per layer call. All bins must describe the same layers. Omit these four fields in every bin for an unassisted run. Each case gives mean width and measured total and verification durations per window.

The reconstruction linearly interpolates bins at the mean width. For each layer the assisted branch lasts the observed wait plus a common hidden duration. A matching primary operation overlaps this branch. Transfer costs use the summary's reference `link_gb_s` to separate payload time from the mixed pre-receipt work. Target link speed comes from the hardware file. The remaining verification time is spread across layers. The difference between window and verification time is tagged `draft`. Measured averages cannot uniquely identify kernel times.

By default the hidden duration equals mean branch time minus mean wait. `--overlap 0` uses the minimum consistent with transfer time. Intermediate settings interpolate these assumptions. With `run --speed`, `sensitivity_tok_s` shows three scenarios. These are assumption checks, not confidence bounds. The unmodified baseline reproduces the input mean window by construction. Validate on separate runs. Use raw graphs when individual timings are available.

No quality, sampled tokens, new speculative acceptance rates, service-level concurrency or power usage are predicted.

## A first experiment

From the source root, change just one tag, then calibrate and validate separately.

```console
python -m basalt_sim run examples/hardware.json examples/decode.json --speed host=1.2 --timeline
python -m basalt_sim run examples/hardware.json examples/decode.json --samples examples/samples.json
python -m basalt_sim check examples/hardware.json examples/decode.json examples/observations.json
python -m basalt_sim sweep examples/hardware.json examples/decode.json examples/grid.json
python -m basalt_sim cache examples/routes.jsonl --slots 2 --policy lru --expert-bytes 1048576
```

The calibrated example uses the median of 1050/1100 and 1070/1100, giving a CPU cost of 1,060 µs and about 1,204.01 tokens/s. The independent check above evaluates the uncalibrated graph and returns 1.63% MAPE on two fabricated observations. Add the samples option to check the calibrated version. The 12-point grid ranks the joint 1.5× host and dense change first. The LRU example yields four hits in ten references.

For a new machine, make a copy of the hardware file. Change the CPU's gb_s from 50 to 55. The 55 MB host operation now takes 1,000 µs, tying the dense branch. Try changing the link alone or reducing the main capacity below 12,000 MiB. The latter fails before scheduling because resident memory exceeds the declared budget. Device names in graph v1 are arbitrary. A one-device graph needs only that device and operations that refer to it.

## JSON input contracts

- Hardware requires version 1 and a devices object keyed by queue name.
- A graph requires version 1 and a nonempty cases object. Each case must have positive integer windows and tokens and a nonempty ops array. The optional resident_mib object is global.
- A summary requires version 1, resident_mib, widths and cases. Each case supplies windows, tokens, width, total_us and verify_us. Assisted summaries also require link_gb_s.
- Samples are an array of objects with tag, expected_us and measured_us. Both times must be positive.
- Observations are an array of case, tokens and decode_s records, with positive counts and times.
- A grid maps speed keys to nonempty lists of positive multipliers. Its Cartesian product defines the search.
- A routes file has one object per nonempty line, with a nonnegative layer index and an ordered, nonempty experts array of nonnegative integer IDs.

All units are explicit. Do not equate aggregate busy time with end-to-end latency. Fixed edge dependencies must describe real waits, and the graph cannot automatically discover missing synchronization.

### Minimal workload

Save the first JSON object as machine.json and the second as work.json. Run `python -m basalt_sim run machine.json work.json`. The 1,000,000-byte operation takes 20 µs at 50 GB/s. The 5 µs fixed overhead brings the total to 25 µs, or 40,000 synthetic tokens/s for one token per window.

```json
{"version":1,"devices":{"cpu":{"gb_s":50,"capacity_mib":1024}}}
```

```json
{"version":1,"resident_mib":{"cpu":256},"cases":{"toy":{"windows":10,"tokens":10,"ops":[{"id":"read","device":"cpu","tag":"memory","bytes":1000000,"overhead_us":5}]}}}
```
