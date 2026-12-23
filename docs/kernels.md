# Optional kernel tools

These workflows require trusted inputs. Compilers, headers and binary inspection utilities run with your permissions. Use a disposable workspace. The portable demo does not invoke them.

## CUDA inventory and native objects

Run `catalog` on a source tree to discover CUDA definitions, including templates in headers. The scanner follows literal includes and ignores comments and forward declarations. It cannot resolve arbitrary macros, configuration flags or runtime dispatch. Use `symbols` to see emitted specializations. Supply a unique name, a demangled signature in quotes, or a full symbol. Paths ending in `.cu`, `.cpp`, `.cc` or `.c` are compiled in temporary storage. Prebuilt CUDA cubins and native ELF objects work too. These commands never run the supplied kernels. Only use sources and objects you trust.

```sh
python -m basalt_sim catalog examples
python -m basalt_sim symbols examples/llm.cu --cuda /path/to/cuda
python -m basalt_sim machine examples/llm.cu silu_product \
  --against examples/llm.cu silu_product_pair --cuda /path/to/cuda \
  --scenario examples/kernel-scenario.json
g++ -std=c++20 -O2 tests/llm_host.cpp -o llm-check
./llm-check
```

The [example](../examples/llm.cu) contains two SiLU products, adjacent-pair RoPE, an RMS affine transform with residual addition using precomputed inverse RMS, and weighted expert reduction. The CPU test runs the scalar bodies with simulated launch indices. It cannot validate device race conditions, CUDA arithmetic or GPU performance.

The optional inspection tools require Linux binutils (`readelf`, `c++filt`, `objdump`). Use `--objdump` with matching binutils for a cross-compiled object. Native compilation uses GCC and `--march` (default `x86-64`). CUDA analysis requires cuobjdump and nvdisasm, plus nvcc for sources. The default `--arch sm_120a` is adjustable. Pass additional include directories with `-I`. For projects with other compiler options, supply the matching prebuilt objects. These inputs are absent from this distribution.

### Try native inspection on Linux without CUDA

On x86-64 Linux with g++ and binutils, these commands compile the portable host test to a temporary object, list its functions and inspect one function. A CUDA installation is unnecessary for this path.

```console
python -m basalt_sim symbols tests/llm_host.cpp
python -m basalt_sim machine tests/llm_host.cpp silu_product
```

Inspect the arch, symbol, instructions and classes fields. Counts depend on compiler version and flags. No kernel benchmark is performed.

### Interpret the comparison

* Without a scenario, inspect static instruction counts, classes, backward branches, register allocation and shared memory where available. Static instructions include alternate paths and slow paths. Reducing the number of static instructions can increase loop trips.
* The [example scenario](../examples/kernel-scenario.json) uses synthetic hardware and 65,536 FP32 elements, two input reads and one write each. It compares 512 blocks of 128 threads against 256 blocks processing two elements per thread. Set `bytes` to estimated total external memory traffic per launch, not allocated memory. The model adds launch time to the larger of bandwidth time and weighted warp issue time. Occupancy is an upper bound based on block limits, registers and shared memory. The model omits dependencies, cache misses, register allocation granularity and inter-kernel contention. A `static_scenario` counts each instruction once per warp and cannot feed an engine projection.
* For a profiled scenario, add `counts` and the matching `code` fingerprint from inspection to both launch entries. Each count maps a decimal byte address relative to the function to its mean execution count per warp. Missing addresses count as zero. Charge real loop iterations, branch paths and any divergence in the profile. The result remains an estimate.
* For supplied measurements, replace each launch entry with `binary`, `symbol` and a nonempty `samples_us` array of positive per-launch measurements. Use the SHA-256 and exact symbol from inspection of the measured object. The ratio uses medians. Match data, shape, clock conditions and device across both sides. A caller can supply inaccurate timings even with matching identifiers.
* An optional `graph` object accepts `hardware`, a version 1 `trace` and `tag`. With paired timing samples or execution profiles, the simulator applies the resulting ratio to the matching operations and recomputes dependency delays. Use a tag specific to the measured work. This projection assumes an unchanged operation graph.

## Predict a CUDA change offline

Use NVCC to compile both source versions for the same target, then run the predictor with a fitted model. The portable tool uses cuobjdump and binutils without a CUDA driver. Supply cubins from trusted sources.

```sh
python -m basalt_sim --output model.json fit-transfer pairs.json --cuda /opt/cuda
python -m basalt_sim predict-transfer model.json original.cubin changed.cubin --symbol kernel --shape launch.json --cuda /opt/cuda
```

The training file is a JSON array with at least six distinct pairs of code bodies. Use relative paths below the working directory or choose a trusted directory with --root. Absolute paths, parent traversal and symlinks in training entries are rejected. Each row has this form.

```json
{"reference":"original.cubin","candidate":"changed.cubin","symbol":"kernel","reference_ns":1900,"candidate_ns":1740,"shape":{"grid":[2,1,1],"block":[256,1,1]}}
```

Use the exact entry symbol or omit it for a single-entry file. The optional `candidate_symbol` selects a renamed entry. The launch file contains just the shape object above. Its default is one block of 256 threads. Reserve separate translation units for validation and verify outputs before including any pair. Varying the shape within a pair helps measure scale effects.

The fitted trees compare instruction classes, loop structure, register usage and launch geometry. Training uses both directions of each pair. The ratio is candidate time divided by reference time. A positive `gain_pct` means higher throughput at fixed workload. The tree percentiles describe disagreement among predictors. They offer no coverage guarantee. Identical instruction bodies can still reference different data. Changes in dynamic branch outcomes, memory locality, synchronization, host dispatch and numerical correctness require separate checks. Fitted models, hardware measurements and engine patches are excluded from the portable archives.

## Compare CUDA source

The optional `kernel` command compiles two trusted local sources using a CUDA toolkit with `nvcc`, CUDA headers, `cuobjdump`, `nvdisasm` and a compatible host compiler. It uses no driver, GPU, weights or remote inference. Compile only sources and headers you trust. Compilation is not sandboxed.

```sh
python -m basalt_sim kernel hardware.json profile.json kernel-model.json \
    reference/ada_up.cu candidate.cu --cuda /path/to/cuda
```

Provide a version 2 event profile from `fit`, a matching machine profile, and the reference and candidate implementations. For UP, include the original sibling `ada_up.cuh`. These project-specific inputs, calibration measurements, CUDA binaries and tools are excluded from the distribution. The synthetic kernel tests (`tests/test_kernel.py` in the source tree) and ops tests (`tests/test_ops.py` in the source tree) exercise the underlying models and replay without the compiler.

The first adapter targets the SM89 `dot` kernel with 128 threads, 12 packed dot iterations and a four-step reduction. Compile flags include `-arch=sm_89 -std=c++20 -O3 -DNDEBUG`. Keep the interface, loop bounds, packing, transfer layout and launch fixed. Try changing the unroll factors, instruction ordering or cache operators. Some equivalent rewrites are deliberately rejected. The checks cannot detect all changes in memory addresses, access locality, branches or arithmetic semantics. Verify numerical parity separately.

* `identical_sass` means the extracted instruction words match the reference.
* `measured_sass` reuses a stored time ratio for the same instruction stream on the calibration GPU.
* `estimated_sass` transfers time ratios from up to three nearby training kernels. The distance uses registers, instruction counts, loop expansion, branches, reduction and load characteristics. A distance above 2.8, unsupported control flow, spills or shared memory trigger rejection. The optional sensitivity range perturbs kernel times by historical prediction errors. It is not a confidence interval.

The curve is indexed by the number of token/expert pairs. For each event, the simulator infers the count from the transfer size of 3,584 + 16,384 × pairs bytes and interpolates inside the sampled range. It changes only the projection duration before recomputing overlap. Cumulative kernel µs per token include hidden work. Negative kernel time changes and positive throughput gains indicate improvements. The result assumes unchanged routing, cache behavior outside the projection, speculation, data distribution and engine configuration.

### Supply a local calibration

Use `basalt_sim.cuda.compile_dot(source, header, cuda_root, output_cubin)` on the reference and vetted training sources. Time them separately on the target device with identical synthetic inputs, checks for equal outputs and interleaved reference/candidate trials. For each pair count, take a median of paired candidate/reference duration ratios. Split by **distinct machine code** before fitting. Reserve additional binaries for independent validation.

Build the following JSON object from the returned dictionaries and the measured curves. The example uses Python variables for the local data.

```python
model = dict(
    kind="sm89-mxfp4-up-v1", gpu=gpu_name, pairs=[2, 4, 6, 9, 13, 20, 30],
    reference={k: base[k] for k in ("sass", "header", "contract", "nvcc")},
    samples=[dict(sass=obj["sass"], features=obj["features"], ratios=ratios)
             for obj, ratios in training_runs],
)
```

Include at least three distinct supported training binaries from the same compiler, device and source contract. To enable sensitivity output, set `validation_error` to a held-out percentile of the absolute relative time ratio error as a fraction below one. Check the kernel ratios and end-to-end throughput separately. Changing device `rate` scales the replay but cannot establish that the same optimization transfers to a different GPU. Recalibrate on the target card. Other kernel families or architectures require a new adapter.

### SM120a decode operations

The same command accepts three more families from a matching Mistral 5 `ops.cu` file. Specify the family with its calibration model. Preserve all code outside the chosen function body, including comments and whitespace. The adapter extracts a small translation unit and compiles it with `-arch=sm_120a`. It includes the source's reduction helpers and fixes the launch assumptions below. Changes in headers, shared helpers, flags, launch geometry, memory placement and templates require a new calibration or adapter.

| Family | Shape | Inferred invocations |
|---|---|---|
| `latent_combine` | 10 experts, width 768, full path | one per recorded verifier or draft layer |
| `mtp_concat` | width 3072 | one per draft plus history of kept rows after first-row reuse |
| `embed_streams` | width 3072, 3 streams | one per verification window |

All three use 256 threads and 1–4 rows. Run `fit` again on older captures to populate each case's `ops_counts`. This model assumes solo decoding, a local draft path with the ring enabled on every step, and MTP key reuse. A change to any of these assumptions invalidates the count estimates.

```sh
python -m basalt_sim kernel hardware.json profile.json latent-model.json \
    reference/ops.cu candidate/ops.cu --cuda /path/to/cuda
```

For calibration use `basalt_sim.ops.compile_ops(path, family, cuda_root, output_cubin)` on each source. Check outputs, then collect paired, interleaved timing samples on the same GPU in CUDA graphs. Use per-launch durations in microseconds. The four values in each array follow ascending row counts. Supply the reference dictionary returned by the compiler and samples from distinct supported binaries.

```python
model = dict(
    kind="sm120a-ops-v1", gpu=gpu_name, reference=base,
    reference_us=median_reference_times,
    samples=[dict(sass=obj["sass"], features=obj["features"], delta_us=deltas)
             for obj, deltas in training_runs],
)
```

Here each delta is the median paired difference in duration (variant minus reference). For unseen SASS the model interpolates between comparable instruction mixes or weights up to three nearby measurements. It rejects distant cases. It adds the predicted time difference for each inferred invocation to the captured duration, scaled by the main device's relative rate. This assumes fully exposed extra work. It does not model changes in overlap or contention. Measure the uncertainty of the complete engine on your workload before ranking small gains.

### Generate and rank trusted source variants

```sh
python -m basalt_sim generate reference grid --cuda /path/to/cuda --jobs 2
python -m basalt_sim tune hardware.json capture metadata.json settings.json bank.json \
    --candidates candidates reference models --cuda /path/to/cuda
```

Use a matching source snapshot with `ada_up.cu`, `ada_up.cuh`, `ops.cu` and `pool.cpp`. The generator emits CUDA sources, isolated binaries and per-family manifests. Compare outputs and collect timings on your hardware before including new binaries in a bank. The distribution excludes engine code, real traces, calibration data and GPU runners. Only compile trusted inputs.

For custom comparisons place full files under `candidates/<family>/*.cu` or `candidates/down128/*.cpp`. Change one kernel body per file. Supply a predictor named `models/<family>.json` for each CUDA family used. For the Zen CPU adapter, only the template parameters of `zen::down128<Lead,Early>` may change. The bank must contain the corresponding key, for example `p3e0`. The search includes the baseline on every axis. Identical machine code shares one option. Check the per-file report for rejections. An extra binary without separate timing repetitions receives no check gain and cannot enter the screened choice.
