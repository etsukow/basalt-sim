"""Reproducible, bounded source search on trusted local Basalt sources."""
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import require
from .inputs import member, read
from .cuda import compile_dot, digest
from .ops import compile_ops, FAMILIES


def variants(source,family):
    """Only specialize existing loads and unroll directives. Preserve accumulation order."""
    yield "base",source
    if family == "dot":
        left,body=source.split("__global__ void dot(")
        expr="reinterpret_cast<const uint16_t*>(tile)[p*128+t]"
        for factor,reduce,op in itertools.product((1,2,3,4,6,12),(1,2,4),("plain","ldcs","ldcg")):
            s=body.replace("#pragma unroll\n    for(int p=",f"#pragma unroll {factor}\n    for(int p=")
            s=s.replace("#pragma unroll\n    for(int offset=",f"#pragma unroll {reduce}\n    for(int offset=")
            if op!="plain":
                s=s.replace(expr,f"__{op}(&{expr})")
            yield f"u{factor}r{reduce}{op}",left+"__global__ void dot("+s
        return
    require(family in FAMILIES,"unsupported search family")
    start=source.index(family+"_kernel(")
    end=source.index("\n}",start)
    body=source[start:end]
    if family=="embed_streams":
        for n in (1,2,3,4,6,8,12):
            for op in ("plain","ldcs","ldcg"):
                s=body.replace("kUnroll = 12;",f"kUnroll = {n};")
                if op!="plain":
                    s=s.replace("? row[i] :",f"? __{op}(&row[i]) :")
                if s!=body:
                    yield f"u{n}{op}",source[:start]+s+source[end:]
        return
    if family=="latent_combine":
        anchor="for (int c = 0; c < count; ++c)"
        expr="e[((size_t) r * k + j) * width + i]"
        factors=(0,1,2,3)
    else:
        anchor="for (int i = threadIdx.x; i < width; i += kThreads)"
        expr="er[i]"
        factors=(0,1,2,3,4,6,12)
    for n,op in itertools.product(factors,("plain","ldcs","ldcg","ldg")):
        s=body.replace(anchor,f"\n#pragma unroll {n}\n    "+anchor) if n else body
        if op!="plain":
            s=s.replace(expr,f"__{op}(&{expr})")
        if s!=body:
            yield f"u{n}{op}",source[:start]+s+source[end:]


def build(root, dest, cuda, jobs=1, families=("dot",*FAMILIES)):
    require(1<=jobs<=8,"use 1 to 8 compiler workers")
    root,dest=Path(root),Path(dest)
    items=[]
    for f in families:
        require(f in ("dot",*FAMILIES),"unknown family")
        folder=dest/f
        require(not folder.is_symlink() and not dest.is_symlink(), "unsafe output directory")
        folder.mkdir(parents=True,exist_ok=True)
        require(not (folder/"data.json").is_symlink(), "unsafe manifest")
        src=member(root,"ada_up.cu" if f=="dot" else "ops.cu").read_text(encoding="utf-8")
        items += [(f,key,s) for key,s in variants(src,f)]
    def compile_one(item):
        family,key,source=item
        p=dest/family/(key+".cu")
        cubin=p.with_suffix(".cubin")
        require(not p.is_symlink() and not cubin.is_symlink(), "unsafe compiler output")
        if p.exists():
            require(p.read_text(encoding="utf-8")==source,"refusing to overwrite modified source "+str(p))
        else:
            p.write_text(source, encoding="utf-8", newline="\n")
        try:
            if family=="dot":
                obj=compile_dot(p,member(root,"ada_up.cuh"),cuda,cubin)
                require(not obj["unsupported"],str(obj["unsupported"]))
            else:
                obj=compile_ops(p,family,cuda,cubin)
            obj.update(binary=digest(cubin.read_bytes()),source=digest(p.read_bytes()))
        except ValueError as exc:
            if key=="base":
                raise
            obj={"rejected":str(exc)[:400]}
        return family,key,obj
    manifest={f:{} for f in families}
    known={f:{} for f in families}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for f,key,obj in pool.map(compile_one,items):
            if "sass" in obj:
                obj["alias"]=known[f].setdefault(obj["sass"],key)
            manifest[f][key]=obj
    for f,rows in manifest.items():
        (dest/f/"data.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    return manifest


def cpu_choice(reference, candidate):
    """Recognize the two template parameters of the single-token Zen projection."""
    import re
    pattern=r"zen::down128<\s*([0-9]+)\s*,\s*(true|false)\s*>"
    match=re.findall(pattern,candidate)
    require(len(match)==1 and len(re.findall(pattern,reference))==1 and
            re.sub(pattern,"down128",candidate)==re.sub(pattern,"down128",reference),
            "only down128 template parameters can change in pool.cpp")
    lead,early=match[0]
    return "p"+str(int(lead))+"e"+str(int(early=="true"))


def compose(root,grid,selection):
    """Combine screened disjoint edits after checking every off-line source."""
    root,grid=Path(root),Path(grid)
    result={name:(root/name).read_text(encoding="utf-8") for name in ("ada_up.cu","ops.cu","pool.cpp")}
    import re
    for family in ("dot",*FAMILIES):
        key=selection[family]
        require(key.isalnum(),"invalid candidate name")
        folder=grid/family
        filename="ada_up.cu" if family=="dot" else "ops.cu"
        base=(root/filename).read_text(encoding="utf-8")
        source=member(grid, family+"/"+key+".cu").read_text(encoding="utf-8")
        choices=dict(variants(base,family))
        require(choices.get(key)==source,"recipe mismatch")
        manifest=read(member(grid, family+"/data.json"))
        require(manifest[key]["source"]==digest(source.encode()),"changed candidate")
        if family=="dot":
            result[filename]=source
        else:
            def part(text):
                a=text.index(family+"_kernel(")
                return text[a:text.index("\n}",a)]
            result[filename]=result[filename].replace(part(base),part(source))
    code=re.fullmatch(r"p(\d+)e([01])",selection["down128"])
    require(code and int(code[1]) in (0,1,2,3,4,6,8,12,16,24),"unknown CPU specialization")
    pool=result["pool.cpp"]
    early="true" if code[2]=="1" else "false"
    result["pool.cpp"]=pool.replace("zen::down128<3,false>",f"zen::down128<{code[1]},{early}>")
    require(cpu_choice(pool,result["pool.cpp"])==selection["down128"],"unexpected down128 reference")
    return result
