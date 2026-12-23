"""Compile trusted candidate files and restrict each search axis to the supplied variants."""
from pathlib import Path
from .inputs import member, read
from .core import require
from .kernel import predict
from .cuda import compile_dot
from .ops import compile_ops, estimate, FAMILIES
from .search import cpu_choice


def batch(folder, source, models, cuda, bank):
    folder, source, models = map(Path, (folder, source, models))
    require(folder.is_dir(), "expected a candidate directory")
    result = {}
    report = []
    for family in ("dot", *FAMILIES, "down128"):
        cpu = family == "down128"
        original = bank[family]
        base = original["base"]
        options = {base: original["options"][base]}
        result[family] = dict(original, options=options)
        index = {v["sass"]: k for k, v in original["options"].items()}
        files = sorted((folder/family).glob("*.cpp" if cpu else "*.cu"))
        if not files:
            continue
        if not cpu:
            model = read(member(models, family+".json"))
            require(model["reference"]["sass"] == original["options"][base]["sass"],
                    "bank and predictor reference differ")
            if family == "dot":
                require(model["pairs"] == original["widths"], "UP shape mismatch")
        for path in files:
            path = member(folder, family + "/" + path.name)
            info = dict(family=family, file=path.name)
            report.append(info)
            try:
                if cpu:
                    key = cpu_choice(member(source,"pool.cpp").read_text(encoding="utf-8"), path.read_text(encoding="utf-8"))
                    require(key in original["options"], "uncalibrated CPU template")
                    method = "measured_template"
                else:
                    if family == "dot":
                        header = member(source,"ada_up.cuh")
                        sibling = path.with_name(header.name)
                        require(not sibling.exists() or sibling.read_bytes() == header.read_bytes(),
                                "modified header")
                        obj = compile_dot(path, header, cuda)
                        method, values, distance = predict(model, obj)
                    else:
                        obj = compile_ops(path, family, cuda)
                        method, values, distance = estimate(model, obj)
                    info.update(sass=obj["sass"], distance=distance)
                    key = index.get(obj["sass"])
                    if key is None:
                        key = "extra-"+obj["sass"]
                        # No split exists. Only use this vector for exploratory ranking.
                        options[key] = dict(train=values, check=values, sass=obj["sass"])
                if key in original["options"]:
                    options[key] = original["options"][key]
                info.update(key=key, method=method, split=key in original["options"])
            except (ValueError, OSError) as exc:
                info["rejected"] = str(exc)[:400]
    require(report, "no candidate files in supported subdirectories")
    return result, report


def rank_batch(workload, bank, report, top, density):
    from .tune import search
    ranking = search(workload, bank, top, density)
    ranking["files"] = report
    if any(row.get("split") is False for row in report):
        # Re-run the actual screen on measured candidates only. Don't give a
        # model prediction a fictional confirmation from held-out measurements.
        measured = {f: dict(v, options={k: x for k,x in v["options"].items()
                                       if not k.startswith("extra-")}) for f,v in bank.items()}
        screened = search(workload, measured, 1, density)
        for key in ("isolated", "screened"):
            ranking[key] = screened[key]
        for row in ranking["top"]:
            if any(k.startswith("extra-") for k in row["variants"].values()):
                row["check_gain_pct"] = None
        ranking["note"] += " Extra binaries participate only in exploratory ranking."
    return ranking
