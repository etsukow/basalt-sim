"""Offline compilation and SM89 machine code characterization for the MXFP4 UP kernel."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from .core import require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(argv, cwd):
    try:
        job = subprocess.run(argv, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, timeout=60, errors="replace")
    except subprocess.TimeoutExpired as e:
        raise ValueError(f"{argv[0]} timed out") from e
    require(job.returncode == 0, f"{Path(argv[0]).name} failed: {job.stderr[-1200:]}")
    return job.stdout, job.stderr


def contract(source):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    tokens = re.sub(r"\s+", "", text)
    require(re.findall(r"^\s*#\s*include\s+([^\n]+)", text, re.M) ==
            ['"ada_up.cuh"', '<cuda_fp16.h>'], "unexpected include list")
    require(not re.search(r"^\s*#\s*(?!pragma\s+unroll\b|include\b)\w+", text, re.M),
            "unsupported preprocessor directive")
    # Keep data packing, output geometry and launch fixed. Helper functions
    # and the dot implementation may change.
    prefix, sep, body = tokens.partition("__device__")
    require(sep and body.count("voiddot(") == 1 and
            "dot<<<dim3(lines/8,count),128,0,stream>>>(weights,req,result,lines);" in body,
            "unsupported dot launch")
    require("voidpack(" in body, "missing pack function")
    dot = body.split("voiddot(",1)[1].split("voidpack(",1)[0].replace("__restrict__","")
    require(dot.startswith("constuint8_t*weights,constRequest*req,float*y,intlines){"),
            "unexpected dot interface")
    # The loop expansion below assumes these exact bounds. Never infer them
    # solely from a backward branch and its instruction mix.
    require(re.findall(r"for\(([^)]*)\)",dot) ==
            ["intp=0;p<blocks/2;++p", "intoffset=8;offset;offset>>=1"] and
            not re.search(r"\b(?:break|continue|return|while)\b",re.split(r"\bvoid\s+dot\b",text)[-1]),
            "unsupported dot loop structure")
    suffix = body[body.index("voidpack("):]
    return digest((prefix + "|" + suffix.replace("__restrict__", "")).encode())


def characterize(assembly, ptxas):
    functions = re.split(r"Function\s*:\s*(\S+)", assembly)[1:]
    selected = [(s, a) for s, a in zip(functions[::2], functions[1::2])
                if re.search(r"3dotE", s)]
    require(len(selected) == 1, "expected exactly one dot kernel")
    symbol, body = selected[0]
    info = ptxas.split("Compiling entry function '" + symbol + "'")
    require(len(info) == 2, "missing ptxas kernel statistics")
    stats = info[1].split("Compiling entry function")[0]
    reg = re.search(r"Used (\d+) registers", stats)
    require(reg is not None, "missing register count")
    regs = int(reg[1])
    spills = sum(map(int, re.findall(r"(\d+) bytes spill (?:stores|loads)", stats)))
    shared = sum(map(int, re.findall(r"(\d+) bytes smem", stats)))
    code = re.findall(r"/\*\s*0x([0-9a-f]{16})\s*\*/", body)
    ins = re.findall(r"/\*([0-9a-f]+)\*/\s+(?:@!?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;\n]*);", body)
    require(len(ins) > 0 and len(code) == len(ins)*2, "unsupported cuobjdump encoding")
    ops = [x[1] for x in ins]
    branches = []
    unsupported = []
    for i, (pc, op, args) in enumerate(ins):
        if op == "BRA" and re.fullmatch("0x[0-9a-f]+", args.strip()):
            start = int(args, 16)//16
            if int(pc, 16) == int(args,16):
                continue  # alignment trap after final EXIT
            if start < i and int(ins[start][0], 16) == int(args,16):
                branches.append((start, i))
                continue
        if op.startswith(("BRA", "CALL", "RET", "BRX", "BAR", "LDL", "STL", "LDGSTS", "ATOM")):
            unsupported.append(op)
    # This kernel has 12 DP4A iterations and a 4-step warp reduction.
    # Recover trip counts for constant partially unrolled loops only.
    multiplicity = [1]*len(ops)
    for start, end in branches:
        segment = ops[start:end+1]
        dots = sum(x.startswith("IDP.4A") for x in segment)
        shuffles = sum(x.startswith("SHFL") for x in segment)
        total, per = (12,dots) if dots else (4,shuffles)
        if not per or total % per or max(multiplicity[start:end+1]) != 1:
            unsupported.append("unknown loop")
        else:
            multiplicity[start:end+1] = [total//per]*len(segment)
    counts = Counter()
    for op, times in zip(ops,multiplicity):
        counts[op.split(".")[0]] += times
    if counts["IDP"] != 12 or counts["SHFL"] != 4 or counts["STG"] != 1:
        unsupported.append("different arithmetic or store geometry")
    if spills or shared:
        unsupported.append("spills or shared memory")
    if "EXIT" in ops[:-40]:
        unsupported.append("early exit")
    dp = sum(x.startswith("IDP.4A") for x in ops)
    if dp not in (1, 2, 3, 4, 6, 12):
        unsupported.append("unknown dot unroll")
    streaming = sum(n for op,n in zip(ops,multiplicity) if op.startswith("LDG.") and ".EF" in op)
    strong = sum(n for op,n in zip(ops,multiplicity) if op.startswith("LDG.") and "STRONG" in op)
    features = dict(regs=regs, instructions=sum(counts.values())-counts["NOP"],
                    loads=counts["LDG"], loop=max(multiplicity),
                    reduction=sum(o.startswith("SHFL") for o in ops),
                    static=len(ops)-counts["NOP"], branches=counts["BRA"],
                    math=counts["FFMA"]+counts["FMUL"]+counts["FADD"],
                    unroll=dp, streaming=streaming, strong=strong,
                    spills=spills, shared=shared)
    return dict(symbol=symbol, sass=digest(bytes.fromhex("".join(code))),
                features=features, unsupported=sorted(set(unsupported)))


def compile_dot(source, header, cuda=None, save=None):
    """Compile trusted local CUDA source, without linking or executing application code."""
    source = Path(source).read_bytes()
    header = Path(header).read_bytes()
    signature = contract(source.decode())
    nvcc = Path(cuda, "bin/nvcc") if cuda else Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    nvcc = nvcc.resolve()
    dump = nvcc.with_name("cuobjdump")
    require(nvcc.is_file() and dump.is_file(), "CUDA toolkit not found, specify --cuda")
    with tempfile.TemporaryDirectory(prefix="basalt-dot-") as tmp:
        root = Path(tmp)
        (root/"ada_up.cu").write_bytes(source)
        (root/"ada_up.cuh").write_bytes(header)
        version = command([nvcc,"--version"],root)[0]
        release = re.search(r"V([0-9.]+)",version)
        require(release is not None, "unknown nvcc version")
        flags = ["-arch=sm_89","-std=c++20","-O3","-DNDEBUG","-I"+str(nvcc.parents[1]/"include/cccl"),
                 "-cubin","ada_up.cu","-o","dot.cubin","-Xptxas=-v"]
        _, stats = command([nvcc,*flags],root)
        assembly, _ = command([dump,"-sass","dot.cubin"],root)
        result = characterize(assembly,stats)
        result.update(nvcc=release[1],contract=signature,header=digest(header),source=digest(source))
        if save is not None:
            shutil.copyfile(root/"dot.cubin",save)
        return result
