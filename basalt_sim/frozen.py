"""Use a fixed token/route tape with a matched empirical timing library."""
from collections import Counter, OrderedDict, defaultdict
from .capture import windows
from .core import number, require
from .tape import read_tape
from .tune import profile


def frozen_profile(directory,meta,hardware,settings,tape,record):
    """Match within (layer, width), preserving each observed route and UP call count.

    Timings and device placement are absent from the compressed route tape. Assign
    timing donors from the capture prefix only. The measured solo decode anchors
    the fixed residual, so only *differences* from that anchor are predictions.
    """
    if isinstance(record,list):
        require(len(record)>0,"empty records")
        record=record[0]
    require(isinstance(record,dict) and isinstance(record["signature"],str),"missing record")
    steps=read_tape(tape,record["signature"])["steps"]
    tokens=sum(s["kept"]+s["forced_reads"] for s in steps)
    require(tokens==number(record["jetons"],positive=True,integer=True)-1,"token count mismatch")
    require(record["bad"]==0 and record["steps"]==len(steps) and
            record["routes"]==sum(len(s["routes"]) for s in steps),"invalid record")
    problem=profile(directory,meta,hardware,settings)
    donors=defaultdict(list)
    by_case=defaultdict(list)
    i=0
    popularity=Counter()
    for win in windows(directory):
        name=meta["requests"][i]["case"]
        for layer,n,_,_,_,picks,h in win["events"]:
            if layer==28:
                continue
            by_case[name,layer].append((n,sum(x<32768 for x in picks)))
            for x in picks:
                popularity[layer,x&32767]+=1 if x>=32768 else -1
        i+=int(win["final"])
        if i==len(meta["requests"]):
            break
    ordered=list(dict.fromkeys(r["case"] for r in meta["requests"]))
    keys=((layer,n,miss) for name in ordered for layer in range(28)
          for n,miss in by_case[name,layer])
    for (layer,n,miss),event in zip(keys,problem["events"],strict=True):
        donors[layer,n].append((miss,event[:5]))

    counts={k:[0]*4 for k in problem["counts"]}
    planned=[]
    for step in steps:
        counts["embed_streams"][step["width"]-1]+=1
        if step["kept"]>1:
            counts["mtp_concat"][step["kept"]-2]+=1
        for e in step["routes"]:
            layer,n=e["layer"],e["rows"]
            counts["latent_combine"][n-1]+=1
            if layer==28:
                counts["mtp_concat"][n-1]+=1
            planned.append(e)
    # Allocate the measured number of UP calls over verifier layers by the
    # empirical launch frequency. Use a fixed balanced order within each class.
    visits=Counter((e["layer"],e["rows"]) for e in planned if e["layer"]<28)
    buckets={}
    candidates=[]
    mandatory=set()
    for key,total in visits.items():
        group=donors[key]
        require(group,"no matching donor layer and width")
        for sent in (False,True):
            buckets[key,sent]=sorted((m,event) for m,event in group if bool(event[0])==sent)
        freq=len(buckets[key,True])/len(group)
        for j in range(total):
            if freq==1:
                mandatory.add((key,j))
            elif freq:
                candidates.append(((j+.5)/(total*freq),key,j))
    quota=number(record["dots"],integer=True)-len(mandatory)
    require(0<=quota<=len(candidates),"UP count outside timing support")
    selected=mandatory|{(key,j) for _,key,j in sorted(candidates)[:quota]}
    # Round-robin across calls, rather than putting every launch at the front.
    launch_counts=Counter(key for key,j in selected)
    cache=OrderedDict()
    stats=Counter()
    seen=Counter()
    chosen=Counter()
    events=[]
    for e in planned:
        key=e["layer"],e["rows"]
        stats["references"]+=len(e["experts"])
        if key[0]==28:
            continue
        i=seen[key]
        seen[key]+=1
        total=visits[key]
        count=launch_counts[key]
        sent=((i+1)*count)//total > (i*count)//total
        population=count if sent else total-count
        group=buckets[key,sent]
        rank=int((chosen[key,sent]+.5)*len(group)/population)
        chosen[key,sent]+=1
        miss,event=group[rank]
        # The exact expert IDs are pinned. Approximate their changing device
        # residency by the donor's miss count and per-layer residency frequency.
        ids=sorted(e["experts"],key=lambda x:popularity[key[0],x])
        jobs=Counter(ids[:miss])
        hot=cold=0
        for expert,n in jobs.items():
            entry=key[0],expert
            hit=entry in cache
            if hit:
                if settings["policy"]=="lru":
                    cache.move_to_end(entry)
                stats["cache_hits"]+=1
            elif settings["slots"]:
                if len(cache)>=settings["slots"]:
                    cache.popitem(last=False)
                cache[entry]=1
            stats["groups"]+=1
            if n==1:
                hot+=hit
                cold+=not hit
        stats["singletons"]+=hot+cold
        events.append((*event,hot,cold))
    require(sum(bool(x[0]) for x in events)==record["dots"],"UP allocation")
    seconds=number(record["decode_s"],positive=True)
    fixed=seconds*1e9/problem["scale"]-sum(max(a,b+t+x) for _,a,b,t,x,_,_ in events)
    require(fixed>=0,"inconsistent duration budget")
    problem.update(events=events,counts=counts,cache=dict(stats,slots=settings["slots"],policy=settings["policy"]),
                   fixed=fixed,tokens=tokens,tape=dict(sha256=record["signature"],windows=len(steps),
                   routes=len(planned),dots=record["dots"],tokens=tokens,decode_s=seconds,
                   note="Anchored baseline. Event timings and device placement are estimated."))
    return problem
