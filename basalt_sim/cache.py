"""Layer-local expert cache replay. Access order is supplied by the caller."""
from collections import Counter, OrderedDict, defaultdict

from .core import fields, number, require


def replay(rows, slots, policy, expert_bytes=0):
    number(slots, integer=True)
    number(expert_bytes, integer=True)
    require(policy in ("lru", "fifo", "static"), "unknown cache policy")
    layers = defaultdict(OrderedDict)
    counts = Counter()
    for row in rows:
        fields(row, "layer experts")
        cache = layers[number(row["layer"], integer=True)]
        experts = row["experts"]
        require(type(experts) is list and experts, "missing experts")
        for expert in experts:
            number(expert, integer=True)
            counts["references"] += 1
            if policy == "static":
                # Input IDs are ranks, with rank zero most popular.
                counts["hits"] += int(expert < slots)
            elif expert in cache:
                counts["hits"] += 1
                if policy == "lru":
                    cache.move_to_end(expert)
            elif slots:
                if len(cache) == slots:
                    cache.popitem(last=False)
                    counts["evictions"] += 1
                cache[expert] = None
                counts["fills"] += 1
    n = counts["references"]
    require(n > 0, "empty routing stream")
    return dict(policy=policy, slots_per_layer=slots, layers=len(layers),
                references=n, hits=counts["hits"], misses=n-counts["hits"],
                hit_pct=100*counts["hits"]/n, evictions=counts["evictions"],
                fill_bytes=counts["fills"]*expert_bytes,
                reserved_bytes=len(layers)*slots*expert_bytes)
