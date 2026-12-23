"""Import hardware timings from a trusted harness. No CUDA dependencies."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from .core import require
from .inputs import member, read

FORMAT = "basalt-timings-1"


def percentile(ordered, fraction):
    """Linear interpolation between adjacent order statistics."""
    index = (len(ordered) - 1) * fraction
    low = int(index)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (index - low)


def parse(path):
    """Reject the entire capture on any CUPTI loss, duplicate or incomplete row."""
    cards, rows, seen = {}, [], set()
    with Path(path).open(encoding="utf-8") as f:
        require(f.readline() == "V1\t0\t0\t0\n", "invalid header, loss or flush error")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "END":
                require(parts == ["END", str(len(rows))] and not f.read(1), "invalid footer")
                return rows
            if parts[0] == "D":
                require(len(parts) == 3 and parts[2] and not rows, "invalid GPU")
                card = int(parts[1])
                require(card >= 0 and card not in cards, "duplicate GPU")
                cards[card] = parts[2]
                continue
            require(parts[0] == "K" and len(parts) >= 19 and parts[1], "invalid kernel")
            symbol = parts[1]
            card, *shape = map(int, parts[2:16])
            n, total, *samples = map(int, parts[16:])
            require(card in cards and min(shape[:6]) > 0 and min(shape) >= 0
                    and shape[-1] in (0, 1), "invalid launch")
            key = (symbol, card, *shape)
            require(key not in seen, "duplicate launch group")
            seen.add(key)
            require(n > 0 and len(samples) == min(n, 512) and min(samples) > 0,
                    "incomplete reservoir")
            require(total >= sum(samples) + n - len(samples)
                    and (n > len(samples) or total == sum(samples)), "invalid total")
            samples.sort()
            rows.append(dict(symbol=symbol, device=cards[card], card=card, grid=shape[:3],
                             block=shape[3:6], registers=shape[6], static_bytes=shape[7],
                             dynamic_bytes=shape[8], cluster=shape[9:12], graph=bool(shape[12]),
                             launches=n, retained=len(samples), total_ns=total,
                             p10_ns=percentile(samples, .1), median_ns=median(samples),
                             p90_ns=percentile(samples, .9)))
    raise ValueError("missing footer")


def identity(row):
    """A stable key for the same executable, scenario, device and launch configuration."""
    values = [row[k] for k in ("case", "sha256", "symbol", "device", "card", "grid", "block",
                               "registers", "static_bytes", "dynamic_bytes", "cluster", "graph")]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def series(directory):
    """Only import successful cases with matching byte count and binary provenance."""
    root = Path(directory)
    hashes = root / "binaries.sha"
    binaries = read(member(root, hashes.name)) if hashes.exists() else {}
    rows, skipped = {}, {}
    manifests = sorted(root.glob("*.json"))
    require(manifests, "no case manifests")
    for item in manifests:
        name = item.stem
        meta = read(member(root, item.name))
        require(meta["name"] == name, "manifest identity mismatch")
        if type(meta["code"]) is not int or meta["code"] != 0:
            skipped[name] = f"exit {meta['code']}"
            continue
        path = item.with_suffix(".tsv")
        binary = binaries.get(meta["executable"], meta.get("sha256", ""))
        try:
            require(re.fullmatch("[a-f0-9]{64}", binary) and meta.get("sha256", binary) == binary,
                    "missing or conflicting binary SHA256")
            path = member(root, path.name)
            require(path.stat().st_size == meta["bytes"], "capture size mismatch")
            group = parse(path)
            require(group, "no launches")
        except (ValueError, OSError) as exc:
            skipped[name] = str(exc)
            continue
        for row in group:
            row.update(case=name, sha256=binary)
            key = identity(row)
            require(key not in rows, "duplicate measurement")
            rows[key] = row
    return rows, skipped


def fit(train, holdout=None, minimum=5):
    require(minimum > 0, "positive minimum required")
    base, skipped = series(train)
    require(base, "no valid measurements")
    check, excluded = {}, {}
    if holdout is not None:
        require(not Path(train).samefile(holdout), "separate validation series required")
        check, excluded = series(holdout)
    errors = []
    for key, row in base.items():
        row["id"] = key
        row["sparse"] = row["launches"] < minimum
        other = check.get(key)
        if other and min(row["launches"], other["launches"]) >= minimum:
            error = abs(row["median_ns"] / other["median_ns"] - 1) * 100
            row.update(validation_ns=other["median_ns"], validation_n=other["launches"],
                       validation_total_ns=other["total_ns"], ape_pct=error)
            errors.append(error)
    errors.sort()
    return dict(format=FORMAT, minimum=minimum, skipped=skipped, excluded=excluded,
                validation=dict(groups=len(errors), unmatched=len(check.keys() - base.keys()),
                                median_ape_pct=median(errors) if errors else None,
                                p90_ape_pct=percentile(errors, .9) if errors else None),
                rows=list(base.values()))


def lookup(bank, symbol=None, case=None, card=None, key=None, validated=False):
    require(bank["format"] == FORMAT, "invalid timings format")
    result = []
    for row in bank["rows"]:
        if symbol is not None and row["symbol"] != symbol:
            continue
        if case is not None and row["case"] != case or card is not None and row["card"] != card:
            continue
        if key is not None and row["id"] != key or validated and "ape_pct" not in row:
            continue
        require(identity(row) == row["id"], "launch identity mismatch")
        result.append(row)
    require(result, "no matching hardware measurement")
    return sorted(result, key=lambda x: -x["total_ns"])



def replay_gpu(bank, workload, validated=False):
    """Replay a measured launch mix. Report GPU work by card, never wall time."""
    require(bank["format"] == FORMAT, "invalid timings format")
    indexed = {r["id"]: r for r in bank["rows"]}
    require(len(indexed) == len(bank["rows"]), "duplicate calibration")
    require(isinstance(workload, dict) and workload, "expected {group_id: launch_count}")
    totals = {}
    for key, n in workload.items():
        require(type(n) is int and n > 0, "positive integer launch count required")
        require(key in indexed, "unmeasured launch configuration")
        r = indexed[key]
        require(key == identity(r) and not r["sparse"], "sparse or mismatched measurement")
        require(not validated or "ape_pct" in r, "unvalidated launch configuration")
        card = totals.setdefault(r["card"], dict(device=r["device"], launches=0,
                                 validated_launches=0, mean_work_us=0., median_work_us=0.))
        require(card["device"] == r["device"], "GPU identity mismatch")
        card["launches"] += n
        card["validated_launches"] += n * ("ape_pct" in r)
        card["mean_work_us"] += n * (r["total_ns"] / r["launches"]) / 1000
        card["median_work_us"] += n * r["median_ns"] / 1000
    return dict(cards=totals, scope="Summed kernel durations. Concurrent work can overlap. No CPU, copies or throughput.")
