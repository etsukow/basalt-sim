"""Calibrate and replay paired verifier/host paths at each recorded layer."""
from collections import defaultdict
from statistics import median

from .capture import windows
from .core import fields, hardware, names, number, require

TAGS = ("parallel", "cpu", "up", "pcie", "tail")
DEVICE = ("main", "cpu", "side", "link", "cpu")


def fit(directory, metadata):
    """Fit on an ordered prefix of captured requests. No holdout costs are read."""
    fields(metadata, "requests resident_mib link_gb_s", "reference_s description")
    samples = defaultdict(list)
    train = metadata["requests"]
    require(type(train) is list and train, "training prefix required")
    i = 0
    for win in windows(directory):
        for layer, _, _, _, _, _, h in win["events"]:
            if layer < 28 and h and h[8] > 0:
                samples[h[6]].append((h[8]*1000, (h[7]+h[9])*1000))
        i += int(win["final"])
        if i == len(train):
            break
    require(samples and i == len(train), "missing CUDA samples or training requests")
    table = {}
    for pairs, samples_by_size in samples.items():
        kernel, transfers = zip(*samples_by_size)
        table[pairs] = round(median(kernel)), round(median(transfers))
    groups = {}
    i = 0
    first = None
    clipped = 0
    for win in windows(directory):
        meta = train[i]
        fields(meta, "case tokens gpu host")
        if first is None:
            first = win["start"]
        case = groups.setdefault(meta["case"], dict(tokens=0, windows=0, verify=0, draft=0,
                                                   layers=[[] for _ in range(28)]))
        case["windows"] += 1
        # Solo MTP, one draft per recorded layer 28. With key reuse the
        # first kept row is normally already in the drafter's history.
        ops = case.setdefault("ops_counts", dict(latent_combine=[0]*4, mtp_concat=[0]*4, embed_streams=[0]*4))
        ops["embed_streams"][win["width"]-1] += 1
        for layer, rows, *_ in win["events"]:
            require(1 <= rows <= 4, "unsupported decode width")
            ops["latent_combine"][rows-1] += 1
            if layer == 28:
                ops["mtp_concat"][rows-1] += 1
        if win["kept"] > 1:
            ops["mtp_concat"][win["kept"]-2] += 1
        used = 0
        for layer, _, ring, merge, wait, _, h in win["events"]:
            if layer == 28:
                continue
            main = merge-ring
            path = main+wait
            used += path
            cpu = up = dma = tail = payload = 0
            if h:
                start, launch, receipt, done, end, _, sent = h[:7]
                cpu = end-start
                if sent:
                    payload = 3584 + 16384*sent
                    up, dma = table[min(table, key=lambda x: (abs(sent-x), x))]
                    # CUDA events sample stream intervals. Bound their sum
                    # by this call's observed dispatch-to-receipt span.
                    room = receipt-launch
                    up, dma = split(room, up, dma)
                    tail = end-receipt
                    cpu -= up+dma+tail
                if end-start > path:
                    clipped += 1
                    cpu, up, dma, tail = split(path, cpu, up, dma, tail)
            case["layers"][layer].append([main, path, cpu, up, dma, tail, payload])
        verify = win["checked"]-win["start"]
        require(verify >= used, "negative verifier residual")
        case["verify"] += verify-used
        if win["final"]:
            require((win["gpu"],win["host"]) == (meta["gpu"],meta["host"]), "request alignment")
            case["tokens"] += number(meta["tokens"], integer=True, positive=True)
            case["draft"] += win["end"]-first
            first = None
            i += 1
            if i == len(train):
                break
    total = sum(g["draft"] for g in groups.values())
    for case in groups.values():
        case["draft"] -= case["verify"] + sum(r[1] for l in case["layers"] for r in l)
        require(case["draft"] >= 0, "negative draft residual")
    scale = number(metadata.get("reference_s", total/1e9), positive=True) * 1e9 / total
    return dict(version=2, cases=groups, scale=scale, clipped=clipped, samples=sum(map(len,samples.values())),
                reference_gb_s=number(metadata["link_gb_s"], positive=True),
                resident_mib=metadata["resident_mib"], description=metadata.get("description","Captured solo decode"))


def split(limit, *parts):
    total = sum(parts)
    if total <= limit:
        return parts
    out = [x*limit//total for x in parts]
    out[out.index(max(out))] += limit-sum(out)
    return out


def simulate_events(profile, trace, speed=None, calibration=None, timeline=False, *, trusted=False,
                    up_ratios=None):
    """Preserve measured slack. Keep synchronization time fixed when the host wins."""
    fields(trace, "version cases scale clipped samples reference_gb_s resident_mib description")
    free = hardware(profile, trace["resident_mib"])
    devices = profile["devices"]
    require(set(DEVICE) <= set(devices), "expected main, cpu, side and link")
    require(not any(devices[d].get("latency_us", 0) for d in DEVICE),
            "capture durations already include latency")
    rate = {d: devices[d].get("rate",1) for d in DEVICE}
    rate["link"] *= devices["link"]["gb_s"] / number(trace["reference_gb_s"],positive=True)
    speed = {} if speed is None else names(speed)
    cal = {} if calibration is None else names(calibration)
    tags = {*TAGS, "verify", "draft"}
    for k in cal:
        require(k in tags, f"unknown calibration tag {k}")
        number(cal[k], positive=True)
    for k in speed:
        require(k in tags or k in {f"@{t}{i}" for t in TAGS for i in range(28)}, f"unknown speed {k}")
        number(speed[k], positive=True)

    def factor(t,d,i):
        return cal.get(t,1) / (rate[d]*speed.get(t,1)*speed.get(f"@{t}{i}",1))

    factors = [tuple(factor(t,d,i) for t,d in zip(TAGS, DEVICE)) for i in range(28)]
    scale = number(trace["scale"], positive=True)
    cases = {}
    total = tokens = traffic = waits = 0
    up_before = up_after = 0
    for name, g in names(trace["cases"]).items():
        fields(g, "tokens windows verify draft layers", "ops_counts")
        require(len(g["layers"]) == 28, "expected 28 layers")
        n = number(g["tokens"], integer=True, positive=True)
        w = number(g["windows"], integer=True, positive=True)
        ns = sum(number(g[t])*factor(t,"main","") for t in ("verify","draft"))
        detail = []
        for i, events in enumerate(g["layers"]):
            layer_ns = exposed = 0
            require(len(events) == w, "missing layer events")
            a,b,c,d,e = factors[i]
            for main, path, cpu, up, dma, tail, size in events:
                if not trusted:
                    for x in (main,path,cpu,up,dma,tail,size):
                        number(x,integer=True)
                    require(path >= max(main, cpu+up+dma+tail), "invalid branch budget")
                # Only expose a fixed handoff residual for a measurable wait.
                # Sub-microsecond spin time is treated as synchronization noise.
                host = cpu+up+dma+tail
                gap = max(0,path-host) if path-main>1000 and host else 0
                kernel = up*c
                if up_ratios is not None and (size or up):
                    require(size in up_ratios, "missing projection cost for payload")
                    up_before += kernel
                    kernel *= up_ratios[size]
                    up_after += kernel
                critical = max(main*a, gap+cpu*b+kernel+dma*d+tail*e)
                overhead = path-max(main, gap+host)
                waits += critical-main*a
                if timeline:
                    layer_ns += critical+overhead
                    exposed += critical-main*a
                ns += critical+overhead
                traffic += size
            if timeline:
                detail.append(dict(layer=i, mean_path_us=layer_ns*scale/1000/w,
                                   mean_exposed_us=exposed*scale/1000/w))
        seconds = number(ns*scale/1e9,positive=True)
        cases[name] = dict(tokens=n,windows=w,decode_s=seconds,tok_s=n/seconds,
                           ms_per_token=seconds*1000/n,window_us=seconds*1e6/w)
        if timeline:
            cases[name]["layer_means"] = detail
        total += seconds
        tokens += n
    require(tokens, "empty profile")
    result = dict(tok_s=tokens/total,ms_per_token=1000*total/tokens,decode_s=total,tokens=tokens,
                cases=cases,scale=scale,speedup=speed,calibration=cal,remaining_mib=free,
                exposed_wait_us_per_token=waits*scale/1000/tokens,
                traffic_bytes_per_token={"link":traffic/tokens},scope=trace["description"])
    if up_ratios is not None:
        require(up_before > 0, "no UP calls in profile")
        result.update(kernel_time_change_pct=100*(up_after/up_before-1),
                      reference_kernel_us_per_token=up_before*scale/1000/tokens,
                      kernel_us_per_token=up_after*scale/1000/tokens)
    return result
