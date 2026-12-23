# Basalt-Sim

Find out which part of an inference pipeline is worth speeding up. Basalt-Sim replays a graph of CPU work, GPU work and data transfers on your laptop. Change one timing, link speed or memory budget and see how it affects the whole decode window.

**Python 3.10+ · standard library · no GPU, model, account or network needed for replay**

## Try it in one command

From the repository root or the extracted source zip, run

```console
python -m basalt_sim demo
```

Use `python3` on macOS or Linux if needed, or `py -3` on Windows. The example runs without installation. It writes no results to disk.

```text
Synthetic decode | simulated, no GPU measurements
Variant            us/window    tokens/s     gain    Window time
Baseline             1535.00     1172.64   +0.00%    ###############################
Side GPU x2          1535.00     1172.64   +0.00%    ###############################
CPU x1.2             1435.00     1254.36   +6.97%    #############################
CPU + main x1.2      1351.67     1331.69  +13.56%    ###########################
Shorter is faster. The CPU finishes last until the main GPU takes over.
```

The CPU takes 1,100 µs while the main GPU takes 1,000 µs in parallel. Doubling the side GPU speed saves nothing because it already finishes earlier. Speeding up the CPU by 20% saves 100 µs before the main GPU becomes the limiting branch.

## Use it anywhere

**Single file.** With the standalone release artifact, run `python basalt-sim.pyz demo`. To get editable examples and guides in a new directory, run `python basalt-sim.pyz demo --export tutorial`. Build that file locally with `python package.py` from source.

**Install from source with pip.** From the repository root, create a virtual environment. The build downloads Hatchling unless already cached. For offline installation, give pip the local wheel filename instead of `.` and add `--no-index`.

Linux and macOS

```console
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m basalt_sim demo --export tutorial
```

Windows PowerShell or Command Prompt

```console
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install .
.venv\Scripts\python.exe -m basalt_sim demo --export tutorial
```

Once the environment is active, `basalt-sim` and `python -m basalt_sim` run the same CLI. With a wheel or the single file, change into the exported directory for the example paths below. Keep using the same interpreter or give the full path to the single file.

## Compare a change

```console
python -m basalt_sim run examples/hardware.json examples/decode.json --timeline
python -m basalt_sim run examples/hardware.json examples/decode.json --speed host=1.2
python -m basalt_sim sweep examples/hardware.json examples/decode.json examples/grid.json
```

Edit [hardware.json](examples/hardware.json) to model your queues and capacities. Edit [decode.json](examples/decode.json) to describe their dependencies. A speed factor is an assumption until you measure it. Compare against independent observations with `check`.

## What you can learn

- [Build a workload](docs/workloads.md) and test speedups, memory fit and scheduling trade-offs without CUDA.
- [Replay synthetic captures](docs/replay.md), calibrate observed costs and check for prediction errors.
- [Inspect kernels](docs/kernels.md) with optional Linux tools. Static analysis needs binutils or a CUDA toolkit. Hardware calibration needs separate measurements on the target machine.
- [Look up a command or error](docs/reference.md), explore the [architecture](docs/architecture.md) or [run the tests](CONTRIBUTING.md).

Basalt-Sim models timing. It does not execute LLM arithmetic, predict text quality, infer a new acceptance rate or guarantee the performance of an arbitrary kernel edit. All bundled workloads and example results are synthetic. Real routing traces, compiler toolchains and inference engines are outside the distribution.

Independent project. See the [MIT license](LICENSE), [attributions](NOTICE.md) and [changelog](CHANGELOG.md).
