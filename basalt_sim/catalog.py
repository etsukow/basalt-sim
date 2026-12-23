"""CUDA source discovery and ELF function inventory. No device or model access."""
import hashlib
from pathlib import Path
import re
import subprocess
from collections import defaultdict

from .core import require

# Mask non-code while retaining offsets and line numbers.
NONCODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',re.S)
GLOBAL = re.compile(r'\b__global__\b')
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]',re.M)
SUFFIXES={".cuh",".cu",".cpp",".hpp",".h",".c",".inc",".cc",".hxx"}


def definitions(source):
    text=NONCODE.sub(lambda m: re.sub(r'[^\n]', ' ',m[0]),source)
    # Host-only examples can provide an empty definition of the CUDA qualifier.
    text = re.sub(r"(?m)^[ \t]*#[^\n]*", lambda m: " " * len(m[0]), text)
    for start in GLOBAL.finditer(text):
        end=text.find('{',start.end())
        decl=text[start.end():end if end!=-1 else None]
        if ';' in decl:
            continue
        require(end!=-1,"missing CUDA body")
        while attribute:=re.search(r'__(?:launch_bounds|cluster_dims)__\s*\(',decl):
            depth=1
            i=attribute.end()
            while depth and i<len(decl):
                depth+=(decl[i]=='(')-(decl[i]==')')
                i+=1
            require(depth==0,"unterminated CUDA attribute")
            decl=decl[:attribute.start()]+' '+decl[i:]
        match=re.search(r'\bvoid\s+([A-Za-z_]\w*)\s*\(',decl)
        line=text.count('\n',0,start.start())+1
        require(match, f"unrecognized CUDA entry on line {line}")
        yield dict(name=match[1],line=line)


def sources(root):
    root=Path(root).resolve()
    require(root.is_dir(), "expected a source directory")
    files={p.relative_to(root).as_posix():p for p in root.rglob('*')
           if p.suffix in SUFFIXES and p.is_file() and p.resolve() == p}
    edges=defaultdict(set)
    found=[]
    for name,p in sorted(files.items()):
        text=p.read_text(encoding="utf-8", errors="replace")
        if "__global__" in text:
            for entry in definitions(text):
                found.append(dict(file=name,**entry))
        for dep in INCLUDE.findall(text):
            for folder in (p.parent,root/'include',root/'src',root):
                q=(folder/dep).resolve()
                if q.is_relative_to(root) and q.relative_to(root).as_posix() in files:
                    edges[name].add(q.relative_to(root).as_posix())
                    break
    units=defaultdict(list)
    for name,p in sorted(files.items()):
        if p.suffix not in ('.cu','.cpp','.cc','.c'):
            continue
        seen=set()
        todo=[name]
        while todo:
            rel=todo.pop()
            if rel in seen:
                continue
            seen.add(rel)
            units[rel].append(name)
            todo.extend(edges[rel])
    for entry in found:
        entry["units"]=[f for f in units[entry["file"]] if f.endswith(".cu")]
    return dict(definitions=found,units=dict(units))


def run(argv, data=None):
    cmd=subprocess.run(argv,input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                       timeout=180,text=True,errors="replace")
    require(cmd.returncode==0, f"{argv[0]} failed {cmd.stderr[-800:]}")
    return cmd.stdout


def symbols(path, cuda=None):
    """Use ELF entry bits to exclude device helpers. Keep template argument lists."""
    p=Path(path).resolve()
    gpu=p.suffix=='.cubin'
    elf=run(['readelf','-Ws',p])
    items={}
    for line in elf.splitlines():
        fields=line.split()
        if len(fields)<8 or fields[3]!='FUNC' or fields[-2]=='UND':
            continue
        if gpu and not re.search(r'<other>:\s*1[0-9a-f]\]',line):
            continue
        items[fields[-1]]=dict(bytes=int(fields[2],0))
    if not items:
        return {}
    labels=run(['c++filt'],''.join(k+'\n' for k in items)).splitlines()
    for obj,label in zip(items.values(),labels,strict=True):
        prefix=label.replace('(anonymous namespace)::','').split('(',1)[0].split('<',1)[0]
        obj.update(label=label,name=prefix.split('::')[-1].split(' ')[-1])
    if gpu:
        resources=run([tool(cuda),'-res-usage',p])
        for name,stats in re.findall(r'Function (\S+):\s*\n\s*([^\n]+)',resources):
            if name in items:
                items[name].update({k.lower():int(v) for k,v in re.findall(r'(REG|SHARED|STACK|LOCAL):(\d+)',stats)})
    return items


def tool(cuda):
    return str(Path(cuda).resolve()/'bin/cuobjdump') if cuda else 'cuobjdump'


def bodies(path,entries):
    """Hash text sections in relocatable objects. Data and relocations are separate."""
    p=Path(path).resolve()
    sections=run(['readelf','-WS',p])
    layout={i:(int(offset,16),int(size,16)) for i,offset,size in re.findall(
        r'\[\s*(\d+)\]\s+\S+\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)',sections)}
    raw=p.read_bytes()
    result={}
    for line in run(['readelf','-Ws',p]).splitlines():
        fields=line.split()
        if len(fields)<8 or fields[3]!='FUNC' or fields[-1] not in entries:
            continue
        start,size=layout[fields[-2]]
        off,n=int(fields[1],16),int(fields[2],0)
        require(n>0 and off+n<=size and start+size<=len(raw),"invalid ELF body")
        result[fields[-1]]=hashlib.sha256(raw[start+off:start+off+n]).hexdigest()
    require(len(result)==len(entries),"missing ELF symbols")
    return result


def inventory(root, builds, cuda=None):
    """Map source entries to emitted symbols only within the including translation units."""
    data=sources(root)
    index=defaultdict(list)
    units={}
    for path,binary in sorted(builds.items()):
        entries=symbols(binary,cuda)
        units[path]=dict(sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),entries=entries)
        if path.endswith('.cu'):
            for sym,entry in entries.items():
                index[path,entry['name']].append(sym)
    for d in data["definitions"]:
        d["matches"]={u:index[u,d["name"]] for u in d["units"] if (u,d["name"]) in index}
    data["binaries"]=units
    return data
