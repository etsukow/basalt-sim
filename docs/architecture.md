# How the simulator works

Start with the command that matches the data you have.

| Available evidence | Entry point | What the result supports |
|---|---|---|
| Dependencies and effective rates | `run` with graph v1 | Compare hypothetical costs and queue placement |
| Layer waits and mean widths | `run` with summary v1 | Check sensitivity to a range of overlap assumptions |
| Paired host and GPU timestamps | `fit` then `run` | Reprice an observed 28-layer solo path |
| Ordered expert IDs | `cache` | Compare hits and fill traffic |
| Matched hardware samples | `calibrate-gpu` and `replay-gpu` | Estimate aggregate kernel work by card |
| Trusted source and compiler | `catalog`, `symbols`, `machine` | Inspect static differences and explore fixed scenarios |
| Paired binaries and measured ratios | `fit-transfer` then `predict-transfer` | Screen related changes under matching conditions |

## Example dependency graph

```text
                     dense (main GPU) ------------------+
                    /                                   |
draft (main GPU) --+-- host (CPU) ----------------------+--> output (main GPU)
                    \                                   |
                     send --> up (side GPU) --> return -+
                     link                       link
```

`core.py` queues ready operations by predecessor completion time, then by input order. Each queue processes one operation at a time. The output waits for all three branches.

`hybrid.py` turns aggregate constraints into one possible graph. `validation.py` compares predicted rates with separate observations. `capture.py` decodes aligned binary records. `empirical.py` fits and replays the measured overlap. Its version 2 profile stores per-case token and window counts, residual verification and draft nanoseconds, and 28 arrays of events in window order. Each event holds main, path, CPU, projection, DMA and tail durations in nanoseconds followed by payload bytes. A global scale and reference link rate anchor replay. Generate these files with `fit` to keep the counters consistent.

`tape.py` and `frozen.py` hold the path fixed. `tune.py` screens joint choices. `verifier.py` separates information available before verification from hindsight. `virtual.py` validates reports from an external engine bridge. It supplies no CUDA runtime or server.

`catalog.py` and `machine.py` isolate source discovery and static inspection. `cuda.py`, `ops.py`, `kernel.py`, `search.py` and `batch.py` implement specialized adapters. `transfer.py` learns timing ratios. `timings.py` reads hardware measurements collected separately.

## Choosing a validation protocol

1. Measure the baseline on the target machine with a representative prompt, batch, context, transfer size and precision. Record warm-up policy and clock conditions.
2. Fit only on training requests. Reserve other tasks, seeds, shapes or binaries for evaluation. Two repetitions of one synthetic fixture only check repeatability.
3. Compare predicted and measured rates on the holdout. Inspect signed bias, absolute errors and mismatches by case.
4. Alternate original and changed builds in paired trials. Separate profiling runs from uninstrumented end-to-end trials. Report variability alongside changes in first-token latency, decode rate, memory and output correctness.
5. Reject changes within measurement noise. Recalibrate when devices, dispatch, routing, sampling or numerical behavior change.

A faster local kernel can be fully hidden. Summed kernel times can exceed wall time. A measured baseline reproduced by construction provides no evidence of accuracy on a new workload.
