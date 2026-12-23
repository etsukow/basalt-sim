"""Read the bounded solo trace written by the optional Mistral 5 diagnostic build."""
import csv
from .inputs import member
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median

from .core import require

GPU = struct.Struct("<QQQIHH40H")
HOST = struct.Struct("<QQQQQIIfffHH")


def records(stream, fmt, n):
    require(0 <= n < 262144, "counter regression or overflow")
    data = stream.read(n * fmt.size)
    require(len(data) == n * fmt.size, "truncated capture")
    return fmt.iter_unpack(data)


def windows(path):
    directory = Path(path)
    with member(directory, "gpu.bin").open("rb") as gpu, member(directory, "host.bin").open("rb") as cpu, \
            member(directory, "windows.csv").open(newline="", encoding="utf-8-sig") as stream:
        pos = hp = previous = 0
        complete = False
        for line in csv.reader(stream):
            slot, width, kept, accepted, produced, final, start, checked, end, ng, nh = map(int, line)
            require(0 <= start <= checked <= end and produced >= 0 and 1 <= width <= 4 and 0 <= slot < 4 and
                    final in (0, 1) and 1 <= kept <= width and 0 <= accepted < width, "bad window")
            hosts = iter(records(cpu, HOST, nh-hp))
            events = []
            for ring, merge, wait, ticket, layer, rows, *picks in records(gpu, GPU, ng-pos):
                require(previous < ring <= merge and layer <= 28 and rows >= 1, "bad GPU order")
                previous = ring
                picks = picks[:rows*10]
                require(all(x & 32767 < 512 for x in picks), "bad expert")
                misses = sum(x < 32768 for x in picks)
                if rows <= 4:
                    require(bool(misses) == bool(ticket), "ticket/residency mismatch")
                host = None
                if ticket:
                    host = next(hosts, None)
                    require(host and (host[5], host[-2], host[-1]) == (ticket, layer, rows),
                            "host/GPU event mismatch")
                    begin, launch, received, done, finish, _, sent, up, kernel, down, _, _ = host
                    require(0 < begin <= finish and sent <= misses, "host timing or pair count")
                    require(not sent or begin <= launch <= received <= done <= finish, "UP timing")
                    require(all(math.isfinite(x) and x >= 0 for x in (up, kernel, down)), "CUDA timing")
                events.append((layer, rows, ring, merge, wait, picks, host))
            require(next(hosts, None) is None, "unmatched host event")
            pos, hp = ng, nh
            complete = bool(final)
            # The prompt and restarts can also use the ring. Only the last
            # verifier pass belongs to this decode window. Wider reads store
            # at most the first 40 IDs and must never enter cache statistics.
            verify = [e for e in events if e[0] != 28][-28:]
            require([(e[0], e[1]) for e in verify] == [(l, width) for l in range(28)],
                    "incomplete verifier pass")
            offset = events.index(verify[0])
            yield dict(width=width, kept=kept, accepted=accepted, produced=produced, final=complete,
                       start=start, checked=checked, end=end, gpu=ng, host=nh,
                       excluded=sum(e[0] != 28 for e in events[:offset]),
                       events=[e for e in events[:offset] if e[0] == 28]+events[offset:])
        require(complete and not cpu.read(1) and not gpu.read(1), "incomplete capture")


def routes(path):
    for win in windows(path):
        for layer, rows, _, _, _, picks, _ in win["events"]:
            for i in range(rows):
                yield dict(layer=layer, experts=[x & 32767 for x in picks[i*10:i*10+10]])


def inspect(path):
    counts, widths, layers = Counter(), Counter(), Counter()
    samples = []
    for win in windows(path):
        counts["windows"] += 1
        counts["excluded_reads"] += win["excluded"]
        counts["requests"] += int(win["final"])
        widths[win["width"]] += 1
        for layer, rows, ring, merge, wait, picks, host in win["events"]:
            counts["events"] += 1
            counts["references"] += len(picks)
            counts["hits"] += sum(x >= 32768 for x in picks)
            counts["merge_wait_ns"] += wait
            counts["missing_merge"] += int(merge < ring)
            layers[layer] += 1
            if host:
                counts["host_calls"] += 1
                if host[6]:
                    counts["up_calls"] += 1
                    counts["up_pairs"] += host[6]
                    counts["payload_bytes"] += 3584 + 16384*host[6]
                if host[8] > 0:
                    samples.append(host[7:10])
    require(counts["references"] > 0, "no expert references")
    return dict(counts=dict(counts), layers=dict(layers), widths=dict(widths),
                measured_hit_pct=counts["hits"]*100/counts["references"],
                cuda_samples=len(samples),
                cuda_median_us=dict(zip(("upload", "kernel", "download"),map(median,zip(*samples)))))
