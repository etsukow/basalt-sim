"""Learn changes in time per launch from paired CUDA binaries, without loading CUDA."""
import hashlib
import math
from pathlib import Path
import random
import re
from statistics import median
from .catalog import symbols, run, tool, bodies
from .core import require, number
from .machine import SASS, classify
from .timings import percentile

FORMAT = "basalt-transfer-1"


def canonical(symbol):
    # NVCC's file path component is unstable. Retain the signature and template args.
    return re.sub(r'_GLOBAL__N__[a-f0-9]+_', '_GLOBAL__N__@_', symbol)


def signature(body, entry):
    from collections import Counter
    freq = Counter()
    loops = []
    end = 0
    for pc, op, args in SASS.findall(body):
        if op == 'NOP':
            continue
        addr = int(pc, 16)
        end = max(end, addr)
        freq['total'] += 1
        freq[classify(op, args, True)] += 1
        if op.startswith(('BRA', 'JMP')):
            target = re.match(r'0x([0-9a-f]+)\b', args.strip())
            if target and int(target[1], 16) < addr:
                loops.append((int(target[1], 16), addr))
        if op.startswith(('LDL','STL')):
            freq['spill'] += 1
        if op.startswith(('LDG','STG')):
            freq['wide'] += 4 if '.128' in op else 2 if '.64' in op else 1
            freq['stream'] += int('EVICT_FIRST' in op or '.EF' in op)
            freq['strong'] += int('STRONG' in op)
        freq['fma'] += int('FMA' in op)
    require(freq['total'] > 0, 'no SASS instructions')
    freq.update({k:entry.get(k, 0) for k in ('reg','stack','local','bytes')})
    freq['smem'] = entry.get('shared',0)
    freq['loops'] = len(loops)
    freq['loop_fraction'] = min(1.,sum(b-a for a,b in loops)/max(end,16))
    return dict(code=entry['body'], metrics=dict(freq))


def extract(path, cuda=None, entries=None, only=None):
    """One disassembly per translation unit, including its template specializations."""
    entries = symbols(path, cuda) if entries is None else entries
    if not entries:
        return {}
    if not all('body' in e for e in entries.values()):
        hashes = bodies(path,entries)
        entries = {s:dict(e,body=hashes[s]) for s,e in entries.items()}
    text = run([tool(cuda), '-sass', Path(path).resolve()])
    arch = re.search(r'code for (\S+)', text)
    require(arch,'architecture not found')
    parts = re.split(r'Function\s*:\s*(\S+)',text)
    out = {}
    for symbol, body in zip(parts[1::2],parts[2::2]):
        key = canonical(symbol)
        if symbol not in entries or (only is not None and key not in only):
            continue
        require(key not in out, 'ambiguous CUDA entry')
        out[key] = dict(signature(body,entries[symbol]),arch=arch[1])
    wanted = {canonical(s) for s in entries if only is None or canonical(s) in only}
    require(out.keys()==wanted,'incomplete disassembly')
    return out


KEYS = ('total','alu','memory','matrix','control','shared','sync','special','loops','spill',
        'reg','smem','stack','local','wide','strong','stream','fma','bytes')


def features(a,b,shape=None):
    require(a['arch']==b['arch'],'architecture mismatch')
    x,y = a['metrics'],b['metrics']
    def absolute(m,k):
        return math.log1p(number(m.get(k,0)))
    vector = [absolute(y,k)-absolute(x,k) for k in KEYS]
    vector.extend(absolute(x,k) for k in KEYS)
    vector.extend((x['loop_fraction'],y['loop_fraction'],y['loop_fraction']-x['loop_fraction']))
    for m in (x,y):
        vector.extend(m.get(k,0)/max(1,m['total']) for k in ('memory','matrix','sync','control','wide'))
    if shape is None:
        shape = dict(grid=[1,1,1],block=[256,1,1])
    def volume(key):
        require(len(shape[key])==3,'expected 3D launch')
        return math.prod(number(n,integer=True,positive=True) for n in shape[key])
    blocks,threads = volume('grid'),volume('block')
    require(threads<=1024, 'invalid block size')
    vector.extend([math.log2(blocks),math.log2(threads),float(a['arch']=='sm_89')])
    return vector


def reverse(x):
    """Swap reference and variant, retaining the workload and architecture."""
    n = len(KEYS)
    require(len(x)==2*n+16,'incompatible feature vector')
    d = x[:n]
    tail = x[2*n:]
    return ([-v for v in d] + [v+change for v,change in zip(x[n:2*n],d)] +
            [tail[1],tail[0],-tail[2]] + tail[8:13] + tail[3:8] + tail[13:])


def fit(rows, seed=109, trees=48):
    """Deterministic randomized regression trees. Sample one shape per pair per tree."""
    groups = {}
    for r in rows:
        number(r['ratio'], positive=True)
        require(len(r['x'])>0 and all(math.isfinite(v) for v in r['x']), 'invalid features')
        groups.setdefault(r['pair'],[]).append((r['x'],math.log(r['ratio'])))
    require(len(groups)>=6 and 1<=trees<=256,'insufficient pairs or invalid tree count')
    rng = random.Random(seed)
    def grow(sample,depth):
        n = len(sample)
        if n<6 or depth==8:
            return median(v for _,v in sample)
        best = None
        total = sum(v for _,v in sample)
        for k in rng.sample(range(len(sample[0][0])),min(16,len(sample[0][0]))):
            vals = [x[k] for x,_ in sample]
            cut = rng.uniform(min(vals),max(vals))
            left = [(x,y) for x,y in sample if x[k]<=cut]
            m = len(left)
            if min(m,n-m)<2:
                continue
            score = (n*sum(y for _,y in left)-m*total)**2/(m*(n-m))
            if best is None or score>best[0]:
                best = (score,k,cut,left)
        if best is None or best[0]==0:
            return median(v for _,v in sample)
        _,k,cut,left = best
        return [k,cut,grow(left,depth+1),grow([(x,y) for x,y in sample if x[k]>cut],depth+1)]
    pairs = [groups[k] for k in sorted(groups)]
    forest = []
    for _ in range(trees):
        sample = [rng.choice(g) for g in pairs]
        # Include the reciprocal measurement in the same partition, never as a new control.
        forest.append(grow(sample+[(reverse(x),-v) for x,v in sample],0))
    return dict(format=FORMAT,symmetric=True,trees=forest,pairs=len(groups),observations=len(rows),seed=seed,
                training_digest=hashlib.sha256(repr(pairs).encode()).hexdigest())


def forecast(model,a,b,shape=None):
    require(model['format']==FORMAT and model['trees'],'invalid transfer model')
    x = features(a,b,shape)
    if a['code']==b['code']:
        return dict(method='same_body',ratio=1.,gain_pct=0.,tree_range_pct=[0.,0.])
    def vote(node,vector):
        while isinstance(node,list):
            node = node[2 if vector[node[0]]<=node[1] else 3]
        return node
    backward = features(b,a,shape)
    votes = []
    for node in model['trees']:
        forward = vote(node,x)
        votes.append((forward-vote(node,backward))/2 if model.get('symmetric') else forward)
    ratio = math.exp(sum(votes)/len(votes))
    gains = sorted(100*(math.exp(-v)-1) for v in votes)
    return dict(method='transfer',ratio=ratio,gain_pct=100*(1/ratio-1),
                tree_range_pct=[percentile(gains,f) for f in (.1,.9)])
