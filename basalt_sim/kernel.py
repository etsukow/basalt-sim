"""Local performance transfer from paired microbenchmarks to a captured decode."""
import math
from pathlib import Path

from .core import number, require
from .cuda import compile_dot
from .empirical import simulate_events


def distance(a, b):
    # Effective, loop-expanded work and static instruction footprint are distinct.
    weights = dict(instructions=45, static=65, regs=5, math=45, reduction=6,
                   loads=4, branches=15, strong=18, streaming=14)
    d2 = sum(((a[k]-b[k])/scale)**2 for k,scale in weights.items())
    d2 += (3 * math.log2(a["unroll"]/b["unroll"]))**2
    return math.sqrt(d2)


def predict(model, obj):
    require(model["kind"] == "sm89-mxfp4-up-v1", "unknown kernel model")
    require(not obj["unsupported"], "unsupported kernel: " + ", ".join(obj["unsupported"]))
    ref = model["reference"]
    for field in ("header", "contract", "nvcc"):
        require(obj[field] == ref[field], "incompatible "+field)
    shapes = model["pairs"]
    require(shapes == sorted(set(shapes)) and len(shapes) > 1, "invalid shapes")
    for value in shapes:
        number(value, integer=True, positive=True)
    require(shapes[-1] <= 40, "pair count exceeds request capacity")
    rows = model["samples"]
    if obj["sass"] == ref["sass"]:
        return "identical_sass", [1.]*len(shapes), 0.
    options = []
    for row in rows:
        cost = [number(x, positive=True) for x in row["ratios"]]
        require(len(cost) == len(shapes), "incomplete calibration")
        if obj["sass"] == row["sass"]:
            return "measured_sass", cost, 0.
        options.append((distance(obj["features"],row["features"]),cost))
    options.sort()
    require(len(options) >= 3, "too few calibration kernels")
    best = options[0][0]
    require(best <= 2.8, f"out of calibration domain (distance {best:.2f})")
    # Transfer the time ratio, independently for each measured batch shape.
    # An identical vector can still conceal a different instruction schedule.
    nearest = [(1/(.12+d*d)**2, cost) for d,cost in options[:3] if d <= best+1.3]
    denominator = sum(w for w,_ in nearest)
    curve = [sum(w*cost[i] for w,cost in nearest)/denominator for i in range(len(shapes))]
    return "estimated_sass", curve, best


def expand(shapes, curve):
    result = {}
    for n in range(shapes[0], shapes[-1]+1):
        right = next(i for i, size in enumerate(shapes) if size >= n)
        ratio = curve[right]
        if n < shapes[right]:
            before = right-1
            slope = (curve[right]-curve[before])/(shapes[right]-shapes[before])
            ratio -= slope*(shapes[right]-n)
        result[3584 + 16384*n] = number(ratio,positive=True)
    return result


def compare(hardware, trace, model, base, candidate):
    require(trace["version"] == 2, "kernel projection requires a version 2 event profile")
    require(base["sass"] == model["reference"]["sass"], "reference differs from calibration")
    require(predict(model,base)[0] == "identical_sass", "incompatible reference")
    kind, ratios, d = predict(model,candidate)
    original = simulate_events(hardware,trace)
    projected = simulate_events(hardware,trace,up_ratios=expand(model["pairs"],ratios),trusted=True)
    gain = 100*(projected["tok_s"]/original["tok_s"]-1)
    report = dict(method=kind, gpu=model["gpu"], kernel="dot", phase="up", nvcc=base["nvcc"],
                  reference_sass=base["sass"], candidate_sass=candidate["sass"],
                  reference_features=base["features"], candidate_features=candidate["features"],
                  nearest_distance=d, time_ratio_by_pairs=dict(zip(model["pairs"],ratios)),
                  kernel_time_change_pct=projected["kernel_time_change_pct"],
                  reference_kernel_us_per_token=projected["reference_kernel_us_per_token"],
                  projected_kernel_us_per_token=projected["kernel_us_per_token"],
                  reference_tok_s=original["tok_s"], projected_tok_s=projected["tok_s"],
                  gain_pct=gain, cases={k:dict(before=v["tok_s"],after=projected["cases"][k]["tok_s"])
                                      for k,v in original["cases"].items()},
                  note="Fixed routing and launch. No candidate execution or numerical validation in this command.")
    if kind == "estimated_sass" and "validation_error" in model:
        # Descriptive sensitivity to historical kernel prediction errors.
        # This is not a confidence interval for end-to-end throughput.
        error = number(model["validation_error"])
        require(error < 1, "invalid model validation error")
        report["sensitivity_tok_s"] = [simulate_events(hardware,trace,
            up_ratios=expand(model["pairs"],[v/(1+delta) for v in ratios]),
            trusted=True)["tok_s"] for delta in (-error,error)]
        report["sensitivity_includes_baseline"] = (report["sensitivity_tok_s"][0] <=
            original["tok_s"] <= report["sensitivity_tok_s"][1])
    return report


def from_files(hardware, trace, model, reference, candidate, toolkit):
    if model.get("kind") == "sm120a-ops-v1":
        from .ops import compare_ops
        return compare_ops(hardware, trace, model, reference, candidate, toolkit)
    header = Path(reference).with_name("ada_up.cuh")
    sibling = Path(candidate).with_name("ada_up.cuh")
    require(not sibling.exists() or sibling.read_bytes() == header.read_bytes(),
            "modified header outside calibration domain")
    base = compile_dot(reference, header, toolkit)
    new = compile_dot(candidate, header, toolkit)
    return compare(hardware,trace,model,base,new)
