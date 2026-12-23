"""Reconstruct a representative decode window from aggregate hybrid MoE counters.

This is an identifiable critical path but not a unique decomposition into kernels.
Vary overlap and link assumptions when comparing new hardware.
"""
from statistics import mean

from .core import fields, number, require


def reconstruct(summary):
    fields(summary, "version cases widths resident_mib", "description link_gb_s overlap")
    require(type(summary["version"]) is int and summary["version"] == 1, "unsupported summary version")
    widths = summary["widths"]
    require(isinstance(widths, list) and widths, "missing width bins")
    layers = len(widths[0]["wait_us"])
    require(layers > 0, "missing layers")
    assisted = "branch_us" in widths[0]
    for row in widths:
        fields(row, "wait_us" + (" branch_us receive_us upload_bytes download_bytes" if assisted else ""))
        require(len(row["wait_us"]) == layers, "inconsistent layer count")
        for value in row["wait_us"]:
            number(value)
        if assisted:
            for field in ("branch_us", "receive_us", "upload_bytes", "download_bytes"):
                number(row[field])
            require(row["branch_us"] >= row["receive_us"], "receipt after branch completion")
    overlap = number(summary.get("overlap", 1))
    require(overlap <= 1, "overlap exceeds one")
    link = number(summary["link_gb_s"], positive=True) if assisted else None
    cases = {}
    for name, case in summary["cases"].items():
        fields(case, "windows tokens width total_us verify_us", "proposed accepted ttft_us")
        width = number(case["width"])
        require(1 <= width <= len(widths), "width outside measured bins")
        lo = int(width)-1
        left, right = widths[lo], widths[min(lo+1, len(widths)-1)]
        fraction = width-int(width)

        def mix(a, b):
            return a + fraction * (b-a)

        waits = list(map(mix, left["wait_us"], right["wait_us"]))
        hidden = 0
        if assisted:
            avg = {k: mix(left[k], right[k]) for k in left if k != "wait_us"}
            max_hidden = avg["branch_us"] - mean(waits)
            require(max_hidden >= 0, "observed waits exceed branch budget")
            upload, download = avg["upload_bytes"], avg["download_bytes"]
            payload = (upload + download) / (1000*link)
            require(payload <= avg["receive_us"], "link assumption slower than receipt")
            # Keep enough overlap for the minimum physically possible branch.
            lower = max(0, payload-min(waits))
            require(lower <= max_hidden, "layer too short for link payload")
            hidden = lower + overlap * (max_hidden-lower)
        verify = number(case["verify_us"])
        serial = verify - sum(waits) - layers*hidden
        require(serial >= 0, "branch budget exceeds verification time")
        draft = number(case["total_us"]) - verify
        require(draft >= 0, "verification exceeds window")
        ops = [dict(id="draft", tag="draft", device="main", us=draft)]
        previous = ["draft"]
        for i, wait in enumerate(waits):
            before = f"main{i}"
            ops.append(dict(id=before, tag="verify", device="main",
                            us=serial/layers, after=previous))
            if not assisted:
                ops.append(dict(id=f"wait{i}", tag="wait", device="cpu",
                                us=wait, after=[before]))
                previous = [f"wait{i}"]
                continue
            # A critical-path-equivalent reconstruction. Cap the pre-receipt
            # portion by the layer budget and keep the link payload intact.
            branch = hidden + wait
            receive = min(branch, avg["receive_us"])
            require(receive + 1e-9 >= payload, "layer too short for link payload")
            ops.extend([
                dict(id=f"parallel{i}", tag="parallel", device="main",
                     us=hidden, after=[before]),
                dict(id=f"send{i}", tag="pcie", device="link", bytes=upload,
                     traffic_bytes=upload, after=[before]),
                dict(id=f"up{i}", tag="up", device="side",
                     us=max(0, receive-payload), after=[f"send{i}"]),
                dict(id=f"return{i}", tag="pcie", device="link", bytes=download,
                     traffic_bytes=download, after=[f"up{i}"]),
                dict(id=f"tail{i}", tag="tail", device="cpu",
                     us=branch-receive, after=[f"return{i}"]),
            ])
            previous = [f"parallel{i}", f"tail{i}"]
        cases[name] = {k: v for k, v in case.items() if k not in ("width", "verify_us", "total_us")}
        cases[name]["ops"] = ops
    return dict(version=1, cases=cases, resident_mib=summary["resident_mib"],
                description=summary.get("description", "Reconstructed mean windows, fixed routing"))
