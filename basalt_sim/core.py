"""Deterministic resource scheduling and latency accounting."""
import heapq
import math
from collections import Counter, defaultdict
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x, *, positive=False, integer=False):
    require(type(x) in (int, float) and math.isfinite(x) and x >= 0
            and (not positive or x > 0) and (not integer or type(x) is int),
            f"invalid numeric value {x!r}")
    return x


def fields(obj, required, optional=""):
    require(isinstance(obj, dict), "expected an object")
    missing = set(required.split()) - obj.keys()
    extra = obj.keys() - set((required + " " + optional).split())
    require(not missing and not extra, f"missing {sorted(missing)}, unknown {sorted(extra)}")


def names(mapping):
    require(isinstance(mapping, dict) and all(type(k) is str and k for k in mapping),
            "expected a mapping with nonempty string keys")
    return mapping


def hardware(profile, resident):
    fields(profile, "version devices", "description")
    require(type(profile["version"]) is int and profile["version"] == 1, "unsupported hardware version")
    devices = names(profile["devices"])
    require(devices and names(resident).keys() <= devices.keys(), "unknown memory device")
    free = {}
    for key, device in devices.items():
        fields(device, "", "gb_s gflops latency_us capacity_mib description rate")
        for field in ("gb_s", "gflops", "latency_us", "capacity_mib", "rate"):
            if field in device:
                number(device[field], positive=field != "latency_us")
        if key in resident:
            require("capacity_mib" in device, f"{key} needs capacity_mib")
            free[key] = device["capacity_mib"] - number(resident[key])
            require(free[key] >= 0, f"{key} exceeds capacity by {-free[key]:.2f} MiB")
    return free


# Cost model: non-overlapped overhead + max(memory time, compute time).
# An empirical duration can instead be normalized to a reference service rate.
def duration(op, device, factor, calibration):
    fields(op, "id device tag", "after us ref_gb_s ref_gflops bytes flops overhead_us traffic_bytes")
    fixed = number(op.get("overhead_us", 0)) + device.get("latency_us", 0)
    if "us" in op:
        require("bytes" not in op and "flops" not in op, "mixed duration models")
        require(not ("ref_gb_s" in op and "ref_gflops" in op), "ambiguous reference")
        work = number(op["us"])
        for field in ("gb_s", "gflops"):
            if "ref_" + field in op:
                work *= number(op["ref_" + field], positive=True) / device[field]
    else:
        require(not ({"ref_gb_s", "ref_gflops"} & op.keys()), "reference requires us")
        require("bytes" in op or "flops" in op, "operation needs us, bytes or flops")
        memory = number(op["bytes"]) / (device["gb_s"] * 1000) if "bytes" in op else 0
        compute = number(op["flops"]) / (device["gflops"] * 1000) if "flops" in op else 0
        work = max(memory, compute)
    return number(fixed + work * calibration / (factor * device.get("rate", 1)))


def schedule(ops, devices, speed, calibration):
    """List schedule. A ready event joins its resource queue at dependency completion."""
    require(isinstance(ops, list) and ops, "expected nonempty ops")
    waiting = {}
    children = defaultdict(list)
    index = {}
    events = []
    for i, op in enumerate(ops):
        key = op["id"]
        require(all(type(s) is str and s for s in (key, op["tag"], op["device"])),
                "expected nonempty id, tag and device")
        require(key not in index, f"duplicate id {key}")
        index[key] = i
        deps = op.get("after", [])
        require(isinstance(deps, list) and len(set(deps)) == len(deps), "invalid after")
        waiting[key] = len(deps)
        for parent in deps:
            children[parent].append(key)
        if not deps:
            heapq.heappush(events, (0, i))
    require(children.keys() <= index.keys(), "unknown dependency")
    available = Counter()
    finish = {}
    timeline = []
    while events:
        ready, i = heapq.heappop(events)
        op = ops[i]
        key, dev, tag = op["id"], op["device"], op["tag"]
        require(dev in devices, f"unknown device {dev}")
        start = max(ready, available[dev])
        require(not tag.startswith("@"), "tags cannot start with @")
        factor = speed.get(tag, 1) * speed.get("@" + key, 1)
        us = duration(op, devices[dev], factor, calibration.get(tag, 1))
        end = finish[key] = available[dev] = start + us
        timeline.append(dict(id=key, device=dev, tag=tag, start_us=start, end_us=end,
                             queue_us=start-ready, us=us,
                             traffic_bytes=number(op.get("traffic_bytes", 0))))
        for child in children[key]:
            waiting[child] -= 1
            if not waiting[child]:
                # A parent can be scheduled first but finish last on a different resource.
                t = max(finish[p] for p in ops[index[child]]["after"])
                heapq.heappush(events, (t, index[child]))
    require(len(timeline) == len(ops), "dependency cycle")
    return max(available.values()), timeline


def simulate(profile, trace, speed=None, calibration=None, timeline=False):
    fields(trace, "version cases", "resident_mib description")
    require(type(trace["version"]) is int and trace["version"] == 1 and names(trace["cases"]), "invalid trace version or cases")
    free = hardware(profile, trace.get("resident_mib", {}))
    speed = {} if speed is None else names(speed)
    calibration = {} if calibration is None else names(calibration)
    tags = {op["tag"] for case in trace["cases"].values() for op in case["ops"]}
    identifiers = {"@" + op["id"] for case in trace["cases"].values() for op in case["ops"]}
    for key, value in speed.items():
        require(key in tags or key in identifiers, f"unknown tag or operation {key}")
        number(value, positive=True)
    for key, value in calibration.items():
        require(key in tags, f"unknown tag {key}")
        number(value, positive=True)
    total_us = total_tokens = 0
    busy, costs, traffic = Counter(), Counter(), Counter()
    cases = {}
    for name, case in trace["cases"].items():
        fields(case, "ops windows tokens", "ttft_us proposed accepted")
        windows = number(case["windows"], integer=True, positive=True)
        tokens = number(case["tokens"], integer=True, positive=True)
        window, events = schedule(case["ops"], profile["devices"], speed, calibration)
        number(window, positive=True)
        elapsed = number(window * windows, positive=True)
        total_us += elapsed
        total_tokens += tokens
        result = dict(tokens=tokens, windows=windows, window_us=window,
                      decode_s=elapsed / 1e6, tok_s=tokens * 1e6 / elapsed,
                      ms_per_token=elapsed / tokens / 1000)
        if "ttft_us" in case:
            result["input_ttft_ms"] = number(case["ttft_us"]) / 1000
        if "proposed" in case or "accepted" in case:
            proposals = number(case["proposed"], positive=True, integer=True)
            accepted = number(case["accepted"], integer=True)
            require(accepted <= proposals, "accepted > proposed")
            result["input_acceptance_pct"] = 100 * accepted / proposals
        if timeline:
            result["window_events"] = events
        for event in events:
            busy[event["device"]] += event["us"] * windows
            costs[event["tag"]] += event["us"] * windows
            if event["traffic_bytes"]:
                traffic[event["device"]] += event["traffic_bytes"] * windows
        cases[name] = result
    return dict(tok_s=total_tokens * 1e6 / total_us, ms_per_token=total_us / total_tokens / 1000,
                tokens=total_tokens, decode_s=total_us / 1e6, cases=cases,
                busy_pct={k: 100*v/total_us for k, v in busy.items()},
                work_us_per_token={k: v/total_tokens for k, v in costs.items()},
                traffic_bytes_per_token={k: v/total_tokens for k, v in traffic.items()},
                remaining_mib=free, speedup=speed, calibration=calibration,
                scope=trace.get("description", "decode only"))


def calibrate(samples):
    """Median measured/expected ratios for isolated variable work, grouped by tag."""
    ratios = defaultdict(list)
    require(isinstance(samples, list) and samples, "missing calibration samples")
    for row in samples:
        fields(row, "tag expected_us measured_us")
        ratios[row["tag"]].append(number(row["measured_us"], positive=True) /
                                  number(row["expected_us"], positive=True))
    return {k: median(values) for k, values in names(dict(ratios)).items()}
