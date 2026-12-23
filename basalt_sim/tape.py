"""Read the private engine's bounded solo tape. Never print tokens by default."""
import hashlib
import math
from pathlib import Path
import struct
from .core import require
from .inputs import regular

HEADER=struct.Struct("<II")
STEP=struct.Struct("<13i")
ROUTE=struct.Struct("<42i40f")


def read_tape(path, expected=None):
    path=regular(path)
    require(path.stat().st_size<=HEADER.size+256*STEP.size+8192*ROUTE.size,"oversized tape")
    raw=path.read_bytes()
    signature=hashlib.sha256(raw).hexdigest()
    require(expected is None or expected==signature,"unexpected tape fingerprint")
    require(len(raw)>=HEADER.size,"missing tape header")
    ns,nr=HEADER.unpack_from(raw)
    offset=HEADER.size+ns*STEP.size
    require(1<=ns<=256 and 28*ns<=nr<=8192 and len(raw)==offset+nr*ROUTE.size,"bad tape size")
    steps=[]
    routes=[]
    for pos,n,accepted,kept,want,*tokens in STEP.iter_unpack(raw[HEADER.size:offset]):
        require(pos>=0 and 1<=n<=4 and 0<=accepted<n and 1<=kept<=accepted+1 and 0<=want<=3,"bad step")
        extra=0
        if steps:
            prev=steps[-1]
            extra=pos-prev["position"]-prev["kept"]
            require(0<=extra<=4,"discontinuous positions")
            require(extra or tokens[0]==prev["output"][-1],"anchor mismatch")
        require(all(0<=x<262144 for x in tokens[:n]+tokens[4:4+kept]),"invalid token")
        require(tokens[1:kept]==tokens[4:4+kept-1],"accepted prefix mismatch")
        steps.append(dict(position=pos,width=n,kept=kept,want=want,accepted=accepted,
                          input=tokens[:n],output=tokens[4:4+kept],forced_reads=extra))
    for layer,n,*values in ROUTE.iter_unpack(raw[offset:]):
        require(0<=layer<=28 and 1<=n<=4,"bad route shape")
        ids=values[:10*n]
        weights=values[40:40+10*n]
        require(all(0<=x<512 for x in ids) and all(math.isfinite(x) for x in weights),"invalid route")
        require(all(len(set(ids[i:i+10]))==10 for i in range(0,len(ids),10)),"duplicate expert")
        routes.append(dict(layer=layer,rows=n,experts=ids,weights=weights))
    # The first draft chain (if any) is outside the monitored decode interval.
    at=0
    for step in steps:
        # A forced phase transition can insert single-row reads between windows.
        expected=[(k,1) for _ in range(step["forced_reads"]) for k in range(28)]
        expected+=[(k,step["width"]) for k in range(28)]+[(28,1)]*step["want"]
        length=len(expected)
        require([(v["layer"],v["rows"]) for v in routes[at:at+length]]==expected,"route order or width mismatch")
        step["routes"]=routes[at:at+length]
        at+=length
    require(at==len(routes),"trailing routes")
    return dict(sha256=signature,steps=steps)


def replay_tape(path, expected=None):
    tape=read_tape(path,expected)
    counts=dict(windows=len(tape["steps"]),decoded=0,verifier_rows=0,drafts=0,events=0,references=0,forced_reads=0)
    for step in tape["steps"]:
        counts["decoded"]+=step["kept"]
        counts["forced_reads"]+=step["forced_reads"]
        counts["verifier_rows"]+=step["width"]
        counts["drafts"]+=step["want"]
        counts["events"]+=len(step["routes"])
        counts["references"]+=sum(len(e["experts"]) for e in step["routes"])
    return dict(sha256=tape["sha256"],**counts)
