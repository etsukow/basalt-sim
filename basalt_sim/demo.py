"""Synthetic CPU-only comparison. Times come from the scheduler."""
from .assets import resource
from .core import simulate
from .inputs import loads


def compare():
    hardware = loads(resource("examples/hardware.json"))
    trace = loads(resource("examples/decode.json"))
    rows = []
    for label, factors in [("Baseline", {}), ("Side GPU x2", {"up": 2}),
                           ("CPU x1.2", {"host": 1.2}),
                           ("CPU + main x1.2", {"host": 1.2, "dense": 1.2})]:
        result = simulate(hardware, trace, factors, timeline=True)
        case = result["cases"]["short"]
        events = {e["id"]: e for e in case["window_events"]}
        last = max(("host", "dense", "return"), key=lambda k: events[k]["end_us"])
        rows.append(dict(variant=label, speed=factors, window_us=case["window_us"],
                         tok_s=result["tok_s"], last_branch=last,
                         gain_pct=100 * (result["tok_s"] / rows[0]["tok_s"] - 1) if rows else 0))
    return dict(synthetic=True, results=rows)


def render(report):
    lines = ["Synthetic decode | simulated, no GPU measurements",
             "Variant            us/window    tokens/s     gain    Window time"]
    for row in report["results"]:
        bar = "#" * round(row["window_us"] / 50)
        lines.append(f"{row['variant']:<17} {row['window_us']:>10.2f} {row['tok_s']:>11.2f}"
                     f" {row['gain_pct']:>+7.2f}%    {bar}")
    lines.append("Shorter is faster. The CPU finishes last until the main GPU takes over.")
    return "\n".join(lines)
