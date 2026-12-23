"""Joint inference search with exact top-k on a separable cost model."""
from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
from heapq import heappop, heappush
from itertools import accumulate
import math

from .capture import windows
from .core import number, require
from .empirical import fit, simulate_events
from .kernel import expand
from .ops import FAMILIES


def annotate(directory,meta,trace,slots,policy):
    """Count single-token DOWN jobs per verifier event, with a CPU cache proxy."""
    number(slots,integer=True)
    require(policy in ("lru","fifo"),"invalid replacement policy")
    counts=Counter()
    resident=OrderedDict()
    routes=defaultdict(list)
    i=0
    for win in windows(directory):
        if not counts["in_request"]:
            resident.clear()
        counts["in_request"]=not win["final"]
        for layer,rows,_,_,_,picks,_ in win["events"]:
            missed=Counter(x for x in picks if x<32768)
            hot=cold=0
            counts["card_hits"]+=len(picks)-sum(missed.values())
            counts["references"]+=len(picks)
            for x,n in missed.items():
                key=(layer,x)
                hit=key in resident
                if hit:
                    counts["cache_hits"]+=1
                    if policy=="lru":
                        resident.move_to_end(key)
                elif slots:
                    if len(resident)>=slots:
                        resident.popitem(last=False)
                    resident[key]=True
                counts["groups"]+=1
                if n==1:
                    hot+=hit
                    cold+=not hit
            if layer!=28:
                routes[meta["requests"][i]["case"],layer].append((hot,cold))
                counts["singletons"]+=hot+cold
        i+=int(win["final"])
        if i==len(meta["requests"]):
            break
    require(i==len(meta["requests"]),"short capture")
    counts.pop("in_request")
    for name,c in trace["cases"].items():
        for layer,events in enumerate(c["layers"]):
            require(len(events)==len(routes[name,layer]),"route count mismatch")
    return routes,dict(counts,slots=slots,policy=policy)


def profile(directory,metadata,hardware,settings):
    """Freeze the capture and topology into a deterministic simulation input."""
    trace=fit(directory,metadata)
    ref=simulate_events(hardware,trace)
    routes,cache=annotate(directory,metadata,trace,settings["slots"],settings["policy"])
    devices=hardware["devices"]
    rate={k:devices[k].get("rate",1) for k in ("cpu","side","main","link")}
    link=devices["link"]["gb_s"]
    up=number(settings.get("upload_gb_s",link),positive=True)
    down=number(settings.get("download_gb_s",link),positive=True)
    workers=number(settings["workers"],positive=True,integer=True)
    layers=[]
    fixed=0.
    counts={f:[0]*4 for f in FAMILIES}
    for name,c in trace["cases"].items():
        for family,v in c["ops_counts"].items():
            counts[family]=[a+b for a,b in zip(counts[family],v)]
        fixed+=(c["verify"]+c["draft"])/rate["main"]
        for layer,events in enumerate(c["layers"]):
            for event,(hot,cold) in zip(events,routes[name,layer]):
                main,path,cpu,kernel,dma,tail,size=event
                host=cpu+kernel+dma+tail
                gap=max(0,path-host) if path-main>1000 and host else 0
                fixed+=path-max(main,gap+host)
                payload=(3584/up+(size-3584)/down)/size if size else 1/link
                transfer=dma*payload*trace["reference_gb_s"]/rate["link"]
                layers.append((size,main/rate["main"],gap+transfer,(cpu+tail)/rate["cpu"],
                               kernel/rate["side"],hot,cold))
    return dict(fixed=fixed,events=layers,counts=counts,scale=trace["scale"],tokens=ref["tokens"],
                rate=rate,workers=workers,cache=cache)


def top_k(axes,limit):
    """Merge sorted cost axes. A frontier point is reachable from a cheaper parent."""
    number(limit,integer=True,positive=True)
    ordered=[sorted(axis) for axis in axes]
    require(ordered and all(ordered),"empty search space")
    origin=(0,)*len(ordered)
    heap=[(sum(a[0][0] for a in ordered),origin)]
    seen={origin}
    while heap and limit:
        cost,point=heappop(heap)
        yield cost,tuple(a[i][1] for a,i in zip(ordered,point))
        limit-=1
        for j,axis in enumerate(ordered):
            if point[j]+1>=len(axis):
                continue
            nxt=point[:j]+(point[j]+1,)+point[j+1:]
            if nxt not in seen:
                seen.add(nxt)
                heappush(heap,(sum(a[i][0] for a,i in zip(ordered,nxt)),nxt))


def critical_axis(problem,bank,split,density):
    # For each CPU setting and payload, the slack thresholds are sorted once.
    # sum(max(a,b+x*r)) = sum(a) + sum(x * max(0, r-(a-b)/x)).
    cpu,up=bank["down128"],bank["dot"]
    hot_idx=cpu["widths"].index(density*10)
    cold_idx=cpu["widths"].index(density*10+1)
    curves={k:expand(up["widths"],r[split]) for k,r in up["options"].items()}
    unit=1000/(problem["workers"]*problem["rate"]["cpu"])
    for key,entry in cpu["options"].items():
        hot,cold=(entry[split][j]*unit for j in (hot_idx,cold_idx))
        const=problem["fixed"]
        groups=defaultdict(list)
        for size,a,b,host,x,h,c in problem["events"]:
            branch=b+max(0.,host+h*hot+c*cold)
            if x:
                const+=a
                groups[size].append(((a-branch)/x,x,a-branch))
            else:
                const+=max(a,branch)
        tables={}
        for size,vals in groups.items():
            t,w,z=zip(*sorted(vals))
            tables[size]=(t,list(accumulate(w,initial=0.)),list(accumulate(z,initial=0.)))
        for dot,curve in curves.items():
            ns=const
            for size,(t,w,z) in tables.items():
                require(size in curve,"uncalibrated payload")
                r=curve[size]
                i=bisect_right(t,r)
                ns+=w[i]*r-z[i]
            yield ns*problem["scale"],(dot,key)


def search(problem,bank,limit=10,density=40):
    require(density in (10,40,120),"unsupported activation density")
    number(limit,integer=True,positive=True)
    require(limit<=10000,"too many finalists")
    for family in ("dot", "down128", *FAMILIES):
        group=bank[family]
        widths=group["widths"]
        require(widths and all(type(n) is int and n>0 for n in widths)
                and widths==sorted(set(widths)), "invalid calibration widths")
        require(family!="dot" or widths[-1]<=40, "invalid UP pair count")
        require(group["base"] in group["options"], "missing reference")
        for key,row in group["options"].items():
            for split in ("train","check"):
                values=row[split]
                require(len(values)==len(widths) and all(type(v) in (float,int)
                        and math.isfinite(v) for v in values), "invalid calibration samples")
                if key==group["base"]:
                    require(all(v==int(family=="dot") for v in values), "invalid reference curve")
    def axes(split):
        out=[dict((pair,cost) for cost,pair in critical_axis(problem,bank,split,density))]
        for f in FAMILIES:
            require(bank[f]["widths"]==[1,2,3,4],"unexpected launch shapes")
            out.append({k:sum(n*delta for n,delta in zip(problem["counts"][f],r[split],strict=True))
                        *1000/problem["rate"]["main"] for k,r in bank[f]["options"].items()})
        return out
    train,check=axes("train"),axes("check")
    base=[(bank["dot"]["base"],bank["down128"]["base"])]+[bank[f]["base"] for f in FAMILIES]
    def cost(keys,axis):
        return number(sum(a[k] for a,k in zip(axis,keys,strict=True)),positive=True)
    ref=cost(base,train)
    require(ref==cost(base,check),"inconsistent baseline")
    def report(keys):
        ns=cost(keys,train)
        hold=cost(keys,check)
        return dict(variants=dict(zip(("dot","down128",*FAMILIES),(*keys[0],*keys[1:]))),
                    tok_s=problem["tokens"]*1e9/ns,gain_pct=100*(ref/ns-1),
                    check_gain_pct=100*(ref/hold-1))
    axes_list=[[(cost,k) for k,cost in axis.items()] for axis in train]
    top=[report(keys) for _,keys in top_k(axes_list,limit)]
    # Select on training data, then remove changes that fail to improve in
    # either split. This is a screening rule, not independent engine validation.
    picks=base.copy()
    for i,axis in enumerate(train):
        k=min(axis,key=axis.get)
        if axis[k]<axis[base[i]] and (i==0 or check[i][k]<check[i][base[i]]):
            picks[i]=k
    for j in (0,1):
        trial=picks.copy()
        trial[0]=tuple(base[0][i] if j==i else picks[0][i] for i in range(2))
        if any(cost(trial,a)<=cost(picks,a) for a in (train,check)):
            picks=trial
    if any(a[0][picks[0]]>=a[0][base[0]] for a in (train,check)):
        picks[0]=base[0]
    ablations={}
    for i,f in enumerate(("dot","down128",*FAMILIES)):
        alone=base.copy()
        if i<2:
            alone[0]=tuple(picks[0][j] if i==j else base[0][j] for j in range(2))
        else:
            alone[i-1]=picks[i-1]
        ablations[f]=report(alone)
    return dict(combinations=math.prod(map(len,train)),cache=problem["cache"],
                **({"tape":problem["tape"]} if "tape" in problem else {}),
                reference=report(base),screened=report(picks),top=top,isolated=ablations,
                note="Factorized search. Check gains replay held-out microbenchmarks, not real decode.")
