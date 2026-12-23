"""Inspect compiled CUDA and native functions. Separate static work from timing."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
from statistics import median

from .catalog import symbols, run, tool
from .core import number, require, simulate

def compile_source(path, folder, cuda=None, arch="sm_120a", march="x86-64", includes=()):
    """Compile a trusted standalone translation unit without linking or executing it."""
    p=Path(path).resolve()
    if p.suffix not in ('.cu','.cpp','.cc','.c'):
        return p
    gpu=p.suffix=='.cu'
    if gpu:
        require(re.fullmatch(r'sm_[0-9]{2,3}[af]?',arch),"invalid CUDA target")
        nvcc=Path(cuda).resolve()/'bin/nvcc' if cuda else 'nvcc'
        args=[nvcc,'-cubin','-arch='+arch,'-std=c++20','--expt-relaxed-constexpr','--extended-lambda']
    else:
        require(re.fullmatch(r'[A-Za-z0-9_-]+',march),"invalid CPU target")
        args=['gcc','-std=gnu11'] if p.suffix=='.c' else ['g++','-std=c++20']
        args.extend(['-c','-march='+march])
    target=Path(folder)/('unit.cubin' if gpu else 'unit.o')
    run(args+['-O3',*['-I'+str(Path(i).resolve()) for i in includes],p,'-o',target])
    return target

SASS=re.compile(r'/\*([0-9a-f]+)\*/\s+(?:@!?[A-Z]\w*\s+)?([A-Z][A-Z0-9_.]*)\s*([^;\n]*);')
NATIVE=re.compile(r'^\s*([0-9a-f]+):\s+([a-z][\w.]*)\s*([^\n]*)$',re.M)


def classify(op, args, gpu):
    if gpu:
        if op.startswith(('LDG','STG','LDL','STL','ATOM','RED','TMA','UTMA')):return 'memory'
        if op.startswith(('LDS','STS','LDSM','STSM')):return 'shared'
        if 'MMA' in op:return 'matrix'
        if op.startswith(('BAR','WARPSYNC','MEMBAR','DEPBAR','GRIDDEP')):return 'sync'
        if op.startswith(('BRA','BRX','JMP','CALL','RET','EXIT','BSSY','BSYNC')):return 'control'
        if op.startswith(('MUFU','RRO','SHFL')):return 'special'
    else:
        if op.startswith(('j','call','ret','loop','b.','cbz','cbnz')):return 'control'
        if '(' in args or op.startswith(('ld','st')):return 'memory'
        if op.startswith('v'):return 'vector'
    return 'alu'


def describe(text, gpu, counts=None):
    """Optional instruction counts are total executions per warp (GPU) or call (CPU)."""
    ins=(SASS if gpu else NATIVE).findall(text)
    require(ins,"empty disassembly")
    freq=Counter()
    kinds=Counter()
    pcs=set()
    loops=[]
    for pc,op,args in ins:
        addr=int(pc,16)
        pcs.add(addr)
        if op.startswith(('BRA','jmp','j','loop','b.')):
            target=re.match(r'(?:0x)?([0-9a-f]+)\b',args.strip())
            if target and int(target[1],16)<addr:
                loops.append([int(target[1],16),addr])
        if op in ('NOP','nop','nopl','nopw'):continue
        n=1 if counts is None else number(counts.get(str(addr),0))
        freq[op]+=n
        kinds[classify(op,args,gpu)]+=n
    if counts is not None:
        require(set(counts)<={str(addr) for addr in pcs} and sum(freq.values())>0,
                "unknown PC or empty execution profile")
    return dict(instructions=sum(freq.values()),classes=dict(kinds),ops=dict(freq),
                back_edges=loops,counts="static" if counts is None else "profile")


def select(entries, query):
    if query in entries:
        return query
    matches=[s for s,v in entries.items() if query in (v['name'],v['label'])]
    require(len(matches)==1, f"{query} matches {len(matches)} entries, use a unique label or symbol")
    return matches[0]


def inspect_binary(path, query, cuda=None, counts=None, entries=None, objdump='objdump'):
    p=Path(path).resolve()
    entries=entries if entries is not None else symbols(p,cuda)
    sym=select(entries,query)
    gpu=p.suffix=='.cubin'
    if gpu:
        asm=run([tool(cuda),'--function',sym,'-sass',p])
        sections=re.split(r'Function\s*:\s*(\S+)',asm)
        require(len(sections)==3 and sections[1]==sym,'ambiguous SASS body')
        raw=''.join(re.findall(r'/\*\s*0x([0-9a-f]{16})\s*\*/',sections[2]))
        require(raw,"no SASS bytes")
        arch=re.search(r'code for (\S+)',asm)[1]
    else:
        asm=run([objdump,'-dr','--no-show-raw-insn','--disassemble='+sym,p])
        require('<'+sym+'>:' in asm,'missing CPU body')
        arch=re.search(r'file format (\S+)',asm)[1]
        raw=asm.split('<'+sym+'>:',1)[1]
        asm=raw
    code=hashlib.sha256(raw.encode()).hexdigest()
    return dict(**entries[sym],symbol=sym,arch=arch,code=code,
                binary=hashlib.sha256(p.read_bytes()).hexdigest(),
                **describe(asm,gpu,counts))


def occupancy(entry, device, launch):
    """Upper bound before register allocation granularity and other resident work."""
    def val(k):return number(device[k],integer=True,positive=True)
    t=number(launch["threads"],integer=True,positive=True)
    require(t<=min(1024,val("threads_per_sm")),"invalid block size")
    warps=math.ceil(t/32)
    blocks=min(val("blocks_per_sm"),val("threads_per_sm")//(32*warps))
    regs=entry['reg']*32*warps
    shared=entry['shared']+number(launch.get("dynamic_shared",0),integer=True)
    if regs:blocks=min(blocks,val("registers_per_sm")//regs)
    if shared:blocks=min(blocks,val("shared_per_sm")//shared)
    require(blocks>0,"block cannot reside")
    return dict(blocks_per_sm=blocks,occupancy_upper=blocks*warps*32/val("threads_per_sm"))


def estimate(entry, device, launch):
    """Throughput model for known execution counts and external traffic."""
    blocks=number(launch['blocks'],integer=True,positive=True)
    warps=math.ceil(number(launch['threads'],integer=True,positive=True)/32)
    sms=number(device['sms'],integer=True,positive=True)
    occ=occupancy(entry,device,launch)
    ops=sum(v*number(device.get('weights',{}).get(k,1),positive=True)
            for k,v in entry['classes'].items())
    work=ops*warps*blocks
    # Charge issue throughput only to SMs with work. No assumed occupancy-to-speed law.
    issue=work/(min(sms,blocks)*number(device['warp_issue_per_cycle'],positive=True)
                *number(device['clock_ghz'],positive=True)*1000)
    transfer=number(launch['bytes'])/(number(device['gb_s'],positive=True)*1000)
    us=number(device['launch_us'])+max(issue,transfer)
    return dict(us=number(us,positive=True),issue_us=issue,transfer_us=transfer,**occ)


def compare(a,b,scenario=None):
    require(a['arch']==b['arch'],"different target architectures")
    result=dict(reference=a,candidate=b,same_code=a['code']==b['code'],
                instruction_delta=b['instructions']-a['instructions'],method="static",
                caveat="Instruction counts alone do not measure throughput or correctness.")
    if scenario is None:
        return result
    require(a['counts']==b['counts'],"execution profiles must be paired")
    measured=['samples_us' in scenario[k] for k in ('reference','candidate')]
    require(measured[0]==measured[1],"cannot mix measurements and estimates")
    times=[]
    for key,entry in (("reference",a),("candidate",b)):
        launch=scenario[key]
        if entry['counts']=='profile':
            require(launch.get("code")==entry["code"],"execution counts for different machine code")
        if "samples_us" in launch:
            require(type(launch['samples_us']) is list and launch['samples_us'],"empty timing samples")
            require(launch["binary"]==entry["binary"] and launch["symbol"]==entry["symbol"],
                    "measurement does not match binary and symbol")
            times.append(dict(us=median(number(v,positive=True) for v in launch['samples_us'])))
        else:
            require(entry["arch"].startswith("sm_"),"supply timing samples for native CPU functions")
            times.append(estimate(entry,scenario["device"],launch))
    factor=times[0]['us']/times[1]['us']
    result.update(reference_cost=times[0],candidate_cost=times[1],factor=factor,
                  duration_change_pct=100*(1/factor-1))
    if measured[0]:
        result.update(method="sample_medians",caveat="Timings supplied by caller for the same workload.")
    elif all(x['counts']=='profile' for x in (a,b)):
        result.update(method="profile_model",caveat="Issue and bandwidth model. Dependencies and contention are omitted.")
    else:
        result.update(method="static_scenario",
                      caveat="Exploratory only. Each static instruction counted once. Loops, branches and stalls can reverse rankings.")
    if 'graph' in scenario:
        require(result['method']!='static_scenario','graph projection requires measured times or execution counts')
        graph=scenario['graph']
        before=simulate(graph['hardware'],graph['trace'])['tok_s']
        after=simulate(graph['hardware'],graph['trace'],{graph['tag']:factor})['tok_s']
        result['projection']=dict(reference_tok_s=before,candidate_tok_s=after,gain_pct=100*(after/before-1))
    return result
