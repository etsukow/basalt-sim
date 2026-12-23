"""Command-line entry point."""
import argparse
import itertools
import json
import math
import csv
import struct
import subprocess

from . import __version__
from .inputs import loads, member, read, regular
from pathlib import Path

from .cache import replay
from .capture import inspect, routes
from .empirical import fit, simulate_events
from .kernel import from_files
from .hybrid import reconstruct
from .validation import evaluate
from .core import calibrate, names, number, require, simulate as simulate_graph


def simulate(profile, trace, *args, **kwargs):
    require(type(trace["version"]) is int, "expected integer workload version")
    fn = simulate_events if trace["version"] == 2 else simulate_graph
    return fn(profile, trace, *args, **kwargs)


def grid(profile, trace, axes, cal):
    require(names(axes) and all(type(v) is list and v for v in axes.values()),
            "expected one nonempty list per axis")
    require(math.prod(map(len, axes.values())) <= 10000, "grid exceeds 10000 variants")
    base = simulate(profile, trace, calibration=cal)["tok_s"]
    rows = []
    for values in itertools.product(*axes.values()):
        factors = dict(zip(axes, values))
        if trace["version"] == 2:
            rate = simulate_events(profile, trace, factors, cal, trusted=True)["tok_s"]
        else:
            rate = simulate(profile, trace, factors, cal)["tok_s"]
        rows.append(dict(speedup=factors, tok_s=rate, gain_pct=100*(rate/base-1)))
    return dict(reference_tok_s=base, results=sorted(rows, key=lambda x: -x["tok_s"]))


def execute(args):
    if args.cmd == "demo":
        from .demo import compare
        from .assets import export
        report = compare()
        if args.export:
            export(args.export)
        return report
    if args.cmd in ('fit-transfer','predict-transfer'):
        from .transfer import extract,fit as fit_pairs,forecast,features,canonical
        cache={}
        def item(file,symbol):
            path=Path(file).resolve()
            if path not in cache:
                cache[path]=extract(path,args.cuda)
            entries=cache[path]
            if symbol is None:
                require(len(entries)==1,'choose an exact entry symbol')
                return next(iter(entries.values()))
            return entries[canonical(symbol)]
        if args.cmd=='fit-transfer':
            data=read(args.pairs)
            rows=[]
            require(isinstance(data, list) and data, "expected training pairs")
            for row in data:
                paths = [member(args.root, row[key]) for key in ('reference', 'candidate')]
                a=item(paths[0], row.get('symbol'))
                b=item(paths[1], row.get('candidate_symbol', row.get('symbol')))
                require(a['code']!=b['code'],'unchanged training pair')
                rows.append(dict(pair=a['code']+'/'+b['code'],x=features(a,b,row.get('shape')),
                                ratio=number(row['candidate_ns'],positive=True)/number(row['reference_ns'],positive=True)))
            return fit_pairs(rows)
        a=item(args.reference,args.symbol)
        b=item(args.candidate,args.candidate_symbol or args.symbol)
        shape=read(args.shape) if args.shape else None
        return dict(forecast(read(args.model),a,b,shape),before=a['code'],after=b['code'],
                    assumed_shape=shape is None,fixed_launches=True)

    if args.cmd == "calibrate-gpu":
        from .timings import fit as fit_timings
        return fit_timings(args.directory, args.validate, args.minimum)
    if args.cmd == "replay-gpu":
        from .timings import replay_gpu
        return replay_gpu(read(args.bank), read(args.workload), args.validated)
    if args.cmd == "timings":
        from .timings import lookup
        rows = lookup(read(args.bank), args.symbol, args.case, args.card, args.id, args.validated)
        require(args.top > 0, "positive limit required")
        return {"groups": len(rows), "rows": rows[:args.top]}
    if args.cmd=="catalog":
        from .catalog import sources
        return sources(args.root)
    if args.cmd in ("symbols","machine"):
        import tempfile
        from .catalog import symbols
        from .machine import inspect_binary,compare,compile_source
        context=read(args.scenario) if getattr(args,'scenario',None) else {}
        def inspect_one(path,query,role):
            with tempfile.TemporaryDirectory() as folder:
                binary=compile_source(path,folder,args.cuda,args.arch,args.march,args.include)
                if query is None:
                    return symbols(binary,args.cuda)
                return inspect_binary(binary,query,args.cuda,context.get(role,{}).get("counts"),
                                      objdump=args.objdump)
        if args.cmd=="symbols":
            return inspect_one(args.binary,None,None)
        a=inspect_one(args.binary,args.symbol,"reference")
        if not args.against:
            return a
        b=inspect_one(*args.against,"candidate")
        return compare(a,b,context or None)
    if args.cmd == "tape":
        from .tape import replay_tape
        return replay_tape(args.file,args.sha256)
    if args.cmd == "generate":
        from .search import build
        manifest=build(args.source,args.output,args.cuda,args.jobs)
        return {f:dict(sources=len(rows),unique=sum(k==v.get("alias") for k,v in rows.items()),
                       rejected=sum("rejected" in v for v in rows.values())) for f,rows in manifest.items()}
    if args.cmd == "tune":
        from .tune import profile,search
        settings=read(args.settings)
        require(bool(args.tape)==bool(args.record),"supply both --tape and --record")
        base=(args.directory,read(args.metadata),read(args.hardware),settings)
        if args.tape:
            from .frozen import frozen_profile
            record=read(args.record)
            workload=frozen_profile(*base,args.tape,record)
        else:
            workload=profile(*base)
        bank=read(args.bank)
        if args.candidates:
            from .batch import batch,rank_batch
            narrowed,report=batch(*args.candidates,args.cuda,bank)
            return rank_batch(workload,narrowed,report,args.top,settings.get("density",40))
        return search(workload,bank,args.top,settings.get("density",40))
    if args.cmd == "kernel":
        return from_files(read(args.hardware), read(args.trace), read(args.model),
                          args.reference, args.candidate, args.cuda)
    if args.cmd == "verifier-cost":
        from .verifier import evaluate as check_cost, read_requests
        return check_cost(read_requests(args.directory, read(args.manifest)), args.task, args.seed, args.target)
    if args.cmd == "inspect":
        return inspect(args.directory)
    if args.cmd == "fit":
        return fit(args.directory, read(args.metadata))
    if args.cmd == "cache":
        if Path(args.file).is_dir():
            return replay(routes(args.file), args.slots, args.policy, args.expert_bytes)
        with regular(args.file).open(encoding="utf-8-sig") as f:
            return replay((loads(s) for s in f if s.strip()),
                          args.slots, args.policy, args.expert_bytes)
    profile, trace = read(args.hardware), read(args.trace)
    require(isinstance(trace, dict), "expected a workload object")
    if "widths" in trace:
        require(isinstance(trace["widths"], list) and trace["widths"], "empty width bins")
    assisted = "widths" in trace and "branch_us" in trace["widths"][0]
    if args.overlap is not None:
        require(assisted,
                "--overlap requires an assisted summary")
        trace["overlap"] = args.overlap
    summary = trace if assisted else None
    if isinstance(trace, dict) and "widths" in trace:
        trace = reconstruct(trace)
    cal = calibrate(read(args.samples)) if args.samples else {}
    if args.cmd == "check":
        return evaluate(simulate(profile, trace, calibration=cal), read(args.observations), args.fallback)
    if args.cmd == "sweep":
        result = grid(profile, trace, read(args.grid), cal)
        if assisted:
            result["overlap"] = summary.get("overlap", 1)
        return result
    speed = {}
    for pair in args.speed:
        tag, value = pair.split("=", 1)
        require(tag not in speed, f"duplicate speed for {tag}")
        speed[tag] = number(float(value), positive=True)
    report = simulate(profile, trace, speed, cal, args.timeline)
    if assisted:
        report["overlap"] = summary.get("overlap", 1)
    if speed:
        base = simulate(profile, trace, calibration=cal)["tok_s"]
        report.update(reference_tok_s=base, gain_pct=100*(report["tok_s"]/base-1))
        if assisted:
            report["sensitivity_tok_s"] = {
                str(f): simulate(profile, reconstruct(dict(summary, overlap=f)), speed, cal)["tok_s"]
                for f in (0, 0.5, 1)
            }
    return report


def main():
    parser = argparse.ArgumentParser(prog="basalt-sim", description="Offline inference replay")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("--output", type=Path, help="write to a new UTF-8 file instead of stdout")
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="compare four synthetic variants on the CPU")
    demo.add_argument("--json", action="store_true", help="print machine-readable results")
    demo.add_argument("--export", type=Path, metavar="DIR", help="copy examples and guides into a new directory")
    train = sub.add_parser("fit-transfer", help="learn a CUDA time ratio from trusted local binary pairs")
    train.add_argument("--root", default=".", help="root for relative paths in the training file")
    train.add_argument('pairs')
    train.add_argument('--cuda')
    transfer = sub.add_parser("predict-transfer", help="predict a time ratio for two matching CUDA launches")
    for key in ('model','reference','candidate'):
        transfer.add_argument(key)
    for key in ('--symbol','--candidate-symbol','--shape','--cuda'):
        transfer.add_argument(key)
    gpu = sub.add_parser("calibrate-gpu", help="build an offline bank of observed CUDA launches")
    gpu.add_argument("directory")
    gpu.add_argument("--validate", metavar="HOLDOUT")
    gpu.add_argument("--minimum", type=int, default=5)
    mix = sub.add_parser("replay-gpu", help="estimate summed per-card kernel time for a measured launch mix")
    mix.add_argument("bank")
    mix.add_argument("workload")
    mix.add_argument("--validated", action="store_true")
    times = sub.add_parser("timings", help="query observed launches by exact symbol or id")
    times.add_argument("bank")
    times.add_argument("--card", type=int)
    times.add_argument("--case")
    times.add_argument("--symbol")
    times.add_argument("--id")
    times.add_argument("--validated", action="store_true")
    times.add_argument("--top", type=int, default=10)
    sub.add_parser("catalog",help="list CUDA definitions and including units").add_argument("root")
    for action in ("symbols","machine"):
        binary=sub.add_parser(action,help="inspect trusted CUDA/C/C++ source, cubin or native object")
        binary.add_argument("binary")
        binary.add_argument("--cuda")
        binary.add_argument("--arch",default="sm_120a")
        binary.add_argument("--march",default="x86-64")
        binary.add_argument("-I","--include",action="append",default=[])
    binary.add_argument("symbol")
    binary.add_argument("--against",nargs=2,metavar=("BINARY","SYMBOL"))
    binary.add_argument("--scenario")
    binary.add_argument("--objdump",default="objdump")
    tape = sub.add_parser("tape", help="verify a fixed decode and replay its event counts")
    tape.add_argument("file")
    tape.add_argument("--sha256")
    build = sub.add_parser("generate",help="compile trusted Basalt kernel variants offline")
    build.add_argument("source")
    build.add_argument("output")
    build.add_argument("--cuda")
    build.add_argument("--jobs",type=int,default=1)
    tune = sub.add_parser("tune",help="rank joint CPU/GPU settings on a recorded workload")
    for arg in ("hardware","directory","metadata","settings","bank"):
        tune.add_argument(arg)
    tune.add_argument("--top",type=int,default=10)
    tune.add_argument("--tape")
    tune.add_argument("--record")
    tune.add_argument("--candidates",nargs=3,metavar=("FOLDER","SOURCE","MODELS"))
    tune.add_argument("--cuda")
    kernel = sub.add_parser("kernel", help="compare two trusted CUDA sources offline")
    for arg in ("hardware", "trace", "model", "reference", "candidate"):
        kernel.add_argument(arg)
    kernel.add_argument("--cuda", help="root of the CUDA toolkit")
    for cmd in ("run", "sweep", "check"):
        p = sub.add_parser(cmd, help={"run":"simulate a workload", "sweep":"rank combinations of speed factors", "check":"compare with held-out observations"}[cmd])
        p.add_argument("hardware")
        p.add_argument("trace")
        p.add_argument("--samples", help="isolated calibration samples (JSON)")
        p.add_argument("--overlap", type=float, help="hidden work fraction in an assisted summary (0..1)")
        if cmd == "check":
            p.add_argument("observations")
            p.add_argument("--fallback", action="store_true")
            continue
        if cmd == "sweep":
            p.add_argument("grid")
        else:
            p.add_argument("--speed", action="append", default=[], metavar="TAG=FACTOR")
            p.add_argument("--timeline", action="store_true")
    p = sub.add_parser("verifier-cost", help="compare causal and oracle solo verification costs")
    p.add_argument("--target", choices=("verify","cycle"), default="verify")
    p.add_argument("directory")
    p.add_argument("manifest")
    p.add_argument("--task", required=True)
    p.add_argument("--seed", required=True, type=int)
    sub.add_parser("inspect", help="summarize an aligned solo capture").add_argument("directory")
    fit_parser = sub.add_parser("fit", help="fit an empirical profile from a solo capture")
    fit_parser.add_argument("directory")
    fit_parser.add_argument("metadata")
    p = sub.add_parser("cache", help="replay a layer-local expert cache")
    p.add_argument("file", help="ordered routing events (JSONL) or capture directory")
    p.add_argument("--slots", type=int, required=True)
    p.add_argument("--policy", choices=("lru", "fifo", "static"), default="lru")
    p.add_argument("--expert-bytes", type=int, default=0)
    try:
        args = parser.parse_args()
        if args.output and (args.output.exists() or args.output.is_symlink()):
            parser.error("output already exists, choose a new file")
        result = execute(args)
        if args.cmd == "demo" and not args.json:
            from .demo import render
            output = render(result)
        else:
            output = json.dumps(result, indent=None if args.cmd == "fit" else 2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                print(output, file=stream)
        else:
            print(output)
    except KeyError as err:
        parser.error(f"missing field or unknown key: {err}")
    except (csv.Error, struct.error, subprocess.TimeoutExpired, RuntimeError, ValueError, LookupError, TypeError, OSError, ArithmeticError, RecursionError, AttributeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
