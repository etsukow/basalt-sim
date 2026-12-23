"""Offline SM120a adapter for three Mistral 5 decode kernels."""
import math
import re
import shutil
import tempfile
from pathlib import Path

from .core import number, require
from .cuda import command, digest

FAMILIES = ("latent_combine", "mtp_concat", "embed_streams")


def extract(text, family):
    """Build the translation unit for the fixed 256-thread decode shape."""
    require(family in FAMILIES, "unsupported ops kernel")
    name = family + "_kernel"
    require(text.count(" " + name + "(") == 1, "expected one " + name)
    start = text.index(" " + name + "(")
    brace = text.index("{", start)
    end = text.index("\n}", brace)
    body = text[brace:end]
    require("#" not in re.sub(r"(?m)^\s*#pragma\s+unroll(?:[ \t]+\d+)?[ \t]*$", "", body),
            "unsupported directive")
    require(not re.search(r"\b(?:return|break|continue|while|__shared__|__syncthreads)\b", body),
            "unsupported control flow or shared storage")
    loops = re.findall(r"for\(([^)]*)\)", re.sub(r"\s+", "", body))
    if family == "embed_streams":
        expected = ["intbase=0;base<width;base+=kThreads*kUnroll",
                    "intu=0;u<kUnroll;++u","intu=0;u<kUnroll;++u","ints=0;s<copies;++s"]
        factor = re.search(r"constexpr int kUnroll = (\d+);",body)
        require(factor and 1 <= int(factor[1]) <= 12, "invalid embedding unroll")
    elif family == "mtp_concat":
        expected = ["inti=threadIdx.x;i<width;i+=kThreads"] * 2
    else:
        slots, cols = "intj=0;j<kMaxSlots;++j", "intc=0;c<count;++c"
        expected = [slots, cols, slots, slots, cols]
    require(loops == expected, "changed loop bounds or structure")
    prefix = text[text.index("__device__ __forceinline__ float warp_sum"):text.index("__device__ __forceinline__ float softplusf")]
    code = text[text.rindex("__global__", 0, start):end+2]
    unit = """#include <cuda_runtime.h>
#include <stdint.h>
constexpr int kThreads=256, kMaxSlots=16;
constexpr bool Full=true;
namespace bk {
__device__ __forceinline__ void pdl_wait(){asm volatile("griddepcontrol.wait;" ::: "memory");}
}
""" + prefix + 'extern "C" ' + code
    return digest((text[:brace] + text[end:]).encode()), unit


def analyze(assembly, stats, family):
    symbol = family + "_kernel"
    parts = re.split(r"Function\s*:\s*(\S+)", assembly)
    require(parts[1::2] == [symbol], "unexpected kernel symbols")
    body = parts[2]
    words = re.findall(r"/\*\s*0x([0-9a-f]{16})\s*\*/", body)
    ins = re.findall(r"/\*([0-9a-f]+)\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;\n]*);", body)
    require(ins and len(words) == 2*len(ins), "unsupported SASS encoding")
    require(not any(int(n) for n in re.findall(r"(\d+) bytes spill (?:loads|stores)", stats)),
            "spilling outside calibration")
    reg = re.search(r"Used (\d+) registers", stats)
    require(reg is not None, "no register statistics")
    # Ignore out-of-line libdevice paths following the last exit when
    # characterizing the common path. Hash all instruction words regardless.
    last = max(i for i,(_,op,_) in enumerate(ins) if op == "EXIT")
    ops = [o for _,o,_ in ins[:last+1] if o != "NOP"]
    require(not any(o.startswith(("LDL","STL","ATOM","RED.","BRX")) for o in ops),
            "unsupported instruction")
    def count(*names):
        return sum(op.startswith(names) for op in ops)
    # Static footprint, including peeled tails. Keep back edges separate.
    loops = sum(op == "BRA" and bool(re.fullmatch("0x[0-9a-f]+",arg.strip()))
                and int(arg,16) < int(pc,16) for pc,op,arg in ins[:last+1])
    features = dict(regs=int(reg[1]), static=len(ops), loads=count("LDG"), stores=count("STG"),
                    math=count("FFMA","FMUL","FADD"), branches=count("BRA"),
                    barriers=count("BAR"), shuffles=count("SHFL"), loops=loops,
                    streaming=sum(".EF" in o or ".STRONG" in o for o in ops))
    require(features["stores"] and features["loads"], "missing loads or stores")
    return dict(symbol=symbol,sass=digest(bytes.fromhex("".join(words))),features=features)


def compile_ops(path, family, cuda=None, save=None):
    text = Path(path).read_text(encoding="utf-8")
    contract, unit = extract(text, family)
    nvcc = (Path(cuda)/"bin/nvcc" if cuda else Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")).resolve()
    with tempfile.TemporaryDirectory(prefix="ops-") as tmp:
        root = Path(tmp)
        (root/"ops.cu").write_text(unit, encoding="utf-8", newline="\n")
        version = command([nvcc,"--version"],root)[0]
        release = re.search(r"V([0-9.]+)",version)
        require(release is not None,"unknown CUDA release")
        _,stats = command([nvcc,"-arch=sm_120a","-std=c++20","-O3","-DNDEBUG","-cubin",
                           "ops.cu","-o","ops.cubin","-Xptxas=-v"],root)
        asm,_ = command([nvcc.with_name("cuobjdump"),"-sass","ops.cubin"],root)
        obj = analyze(asm,stats,family)
        obj.update(nvcc=release[1],contract=contract,family=family)
        if save is not None:
            shutil.copyfile(root/"ops.cubin",save)
        return obj


def estimate(model, obj):
    require(model["kind"] == "sm120a-ops-v1" and obj["family"] in FAMILIES, "invalid ops model")
    base = model["reference"]
    for field in ("family","nvcc","contract"):
        require(base[field] == obj[field], "incompatible "+field)
    if base["sass"] == obj["sass"]:
        return "identical_sass", [0.]*4, 0.
    options = []
    x = obj["features"]
    for row in model["samples"]:
        delta = row["delta_us"]
        require(len(delta)==4 and all(type(t) in (int,float) and math.isfinite(t) for t in delta),
                "invalid timing curve")
        if row["sass"] == obj["sass"]:
            return "measured_sass", delta, 0.
        f = row["features"]
        scales = dict(loads=12, stores=3, regs=5, branches=4, loops=1, streaming=24,
                      shuffles=1, barriers=1)
        shape = sum(((f[k]-x[k])/s)**2 for k,s in scales.items())
        work = sum(math.log2((1+f[k])/(1+x[k]))**2 for k in ("math","static"))
        options.append((math.sqrt(shape+work), shape, f["math"], delta))
    options.sort()
    require(len(options)>=3 and options[0][0] <= 1.8, "out of calibration domain")
    # Interpolate related instruction mixes without extrapolating a slope.
    same = sorted((m,y) for _,shape,m,y in options if shape == 0)
    below = [(m,y) for m,y in same if m < x["math"]]
    above = [(m,y) for m,y in same if m > x["math"]]
    if below and above and not any(m==x["math"] for m,_ in same):
        a,u = below[-1]
        b,v = above[0]
        t = (x["math"]-a)/(b-a)
        result = [p+(q-p)*t for p,q in zip(u,v)]
    else:
        neighbors = [(1/(.01+d*d),y) for d,_,_,y in options[:3]]
        result = [sum(w*y[i] for w,y in neighbors)/sum(w for w,_ in neighbors) for i in range(4)]
    return "estimated_sass", result, options[0][0]


def workload(hardware, trace):
    from .empirical import simulate_events
    require(trace["version"] == 2, "expected event profile")
    baseline = simulate_events(hardware,trace)
    cases = {}
    for k,item in baseline["cases"].items():
        require("ops_counts" in trace["cases"][k], "refit capture with version 0.4")
        cases[k] = dict(seconds=item["decode_s"],tokens=item["tokens"],
                        counts=trace["cases"][k]["ops_counts"])
    return dict(cases=cases,rate=hardware["devices"]["main"].get("rate",1))


def project(profile, model, candidate):
    method, delta, distance = estimate(model,candidate)
    family = candidate["family"]
    base = model["reference"]
    ref_us = model["reference_us"]
    require(len(ref_us)==4 and all(number(t,positive=True)+d > 0 for t,d in zip(ref_us,delta)),
            "invalid kernel cost")
    tok = seconds = kernel = change = 0
    cases = {}
    rate = number(profile["rate"],positive=True)
    for k,case in profile["cases"].items():
        counts = case["counts"][family]
        require(len(counts)==4,"expected four widths")
        duration = number(case["seconds"],positive=True)
        n = number(case["tokens"],positive=True,integer=True)
        cost = sum(number(c,integer=True)*t for c,t in zip(counts,ref_us))/rate
        diff = sum(c*t for c,t in zip(counts,delta))/rate
        after = number(duration+diff*1e-6,positive=True)
        require(cost*1e-6 < duration, "kernel cost exceeds case duration")
        cases[k] = dict(before=n/duration,after=n/after,calls=counts)
        tok += n
        seconds += duration
        kernel += cost
        change += diff
    require(kernel > 0,"kernel absent from profile")
    return dict(method=method,gpu=model["gpu"],kernel=family+"_kernel",phase=family,nvcc=base["nvcc"],
                reference_sass=base["sass"],candidate_sass=candidate["sass"],
                reference_features=base["features"],candidate_features=candidate["features"],
                nearest_distance=distance,delta_us_by_rows=delta,cases=cases,
                reference_kernel_us_per_token=kernel/tok,projected_kernel_us_per_token=(kernel+change)/tok,
                kernel_time_change_pct=100*change/kernel,reference_tok_s=tok/seconds,
                projected_tok_s=tok/(seconds+change*1e-6),gain_pct=-100*change/(seconds*1e6+change),
                note="Isolated graph timing delta added per inferred call. Fixed routing and MTP key reuse. "
                     "Overlap, cache and clock changes are unmodeled. Check numerical parity separately.")


def compare_ops(hardware, trace, model, reference, candidate, toolkit):
    family = model["reference"]["family"]
    ref = compile_ops(reference,family,toolkit)
    require(estimate(model,ref)[0]=="identical_sass", "reference differs from calibration")
    obj = compile_ops(candidate,family,toolkit)
    return project(workload(hardware,trace),model,obj)
