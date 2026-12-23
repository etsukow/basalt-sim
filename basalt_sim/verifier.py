"""Cost of the recorded solo verifier. Future routes are for diagnosis only."""
from dataclasses import dataclass, replace
from math import sqrt, isfinite
from statistics import fmean

from .capture import windows
from .core import require

# Width is a categorical variable. Counts are layer-local, never deduplicated
# across layers. The side card accelerates only part of the host work.
COUNTS = ("union", "host_union", "host_pairs", "host_layers", "peak_host",
          "side_pairs", "side_calls")
HISTORY = ("warmup", "last_cost", "recent_cost")
PAST = HISTORY + tuple("recent_" + k for k in COUNTS) + ("recent_wait",)
MODELS = {
    "width": (), "timing": HISTORY, "past": PAST,
    "oracle_union": ("union",),
    "oracle_host": COUNTS[:5],
    "oracle_placement": COUNTS,
    "oracle_history": PAST + COUNTS,
}


@dataclass(frozen=True)
class Window:
    width: int
    verify: float
    cycle: float
    kept: int
    counts: tuple
    wait: float


@dataclass(frozen=True)
class Request:
    task: str
    seed: int
    rows: tuple


def extract(w):
    width = w["width"]
    union = host = pairs = calls = peak = sent = sends = delay = 0
    events = [e for e in w["events"] if e[0] != 28]
    require([e[0] for e in events] == list(range(28)), "expected one verifier pass")
    for _, n, _, _, wait, picks, h in events:
        require(n == width and len(picks) == 10*n, "invalid routing width")
        # A high bit means resident on the main device. Hosts can also
        # dispatch UP projections to the side card. Use actual dispatches.
        misses = [x for x in picks if x < 32768]
        main = {x & 32767 for x in picks if x >= 32768}
        cold = set(misses)
        require(not cold & main and bool(h) == bool(cold), "inconsistent residence")
        side = h[6] if h else 0
        require(0 <= side <= len(misses), "bad UP dispatch")
        union += len(main) + len(cold)
        host += len(cold)
        pairs += len(misses)
        calls += bool(cold)
        peak = max(peak, len(misses))
        sent += side
        sends += bool(side)
        delay += wait
    verify = (w["checked"] - w["start"]) / 1e6
    cycle = (w["end"] - w["start"]) / 1e6
    require(0 < verify <= cycle and delay/1e6 <= verify, "invalid verifier timing")
    return Window(width, verify, cycle, w["kept"],
                  (union, host, pairs, calls, peak, sent, sends), delay/1e6)


def read_requests(directory, manifest):
    require(isinstance(manifest, list) and manifest, "ordered request list required")
    result, rows, seen = [], [], set()
    for w in windows(directory):
        if rows:
            require(w["start"] >= end, "overlapping solo windows")
            rows[-1] = replace(rows[-1], cycle=(w["start"] - start)/1e6)
        start, end = w["start"], w["end"]
        rows.append(extract(w))
        if w["final"]:
            require(len(result) < len(manifest), "request list too short")
            m = manifest[len(result)]
            task, seed = m["task"], m["seed"]
            require(isinstance(task, str) and task and type(seed) is int, "invalid task or seed")
            require((task, seed) not in seen, "duplicate task and seed")
            seen.add((task, seed))
            require(m["active"] == 1 and type(m["active"]) is int, "only solo traces supported")
            require((w["gpu"], w["host"], sum(r.kept for r in rows)) ==
                    (m["gpu"], m["host"], m["committed"]), "capture boundary mismatch")
            result.append(Request(task, seed, tuple(rows)))
            rows = []
    require(not rows and len(result) == len(manifest), "incomplete manifest")
    return result


class History:
    """One fresh state per request. Update only after committing a window."""
    def __init__(self):
        self.n = 0
        self.last = 0.
        self.recent = [0.] * (2 + len(COUNTS))

    def features(self):
        return (1./(1+self.n), self.last, *self.recent)

    def observe(self, row, means):
        # Normalize by training means at the *previous* width. No prompt,
        # seed, chosen width history from another request, or current route.
        values = (row.verify, *row.counts, row.wait)
        scaled = [v / max(m, 1.e-9) - 1 if m else 0. for v, m in zip(values, means)]
        self.last = scaled[0]
        self.recent = [old + .2*(v-old) for old, v in zip(self.recent, scaled)]
        self.n += 1


def solve(matrix):
    # Positive diagonal penalty in standardized units. Tiny systems only.
    for j in range(len(matrix)):
        pivot = matrix[j][j]
        require(pivot > 0 and isfinite(pivot), "invalid normal equations")
        matrix[j] = [x/pivot for x in matrix[j]]
        for k, row in enumerate(matrix):
            if k != j:
                matrix[k] = [x-row[j]*v for x, v in zip(row, matrix[j])]
    return [row[-1] for row in matrix]


def regression(xs, ys):
    """Fit standardized ridge with a fixed 5% penalty, flat intercept."""
    base = fmean(ys)
    centers, scales, columns = [], [], []
    for col in zip(*xs):
        c = fmean(col)
        sd = sqrt(fmean((v-c)**2 for v in col)) or 1.
        centers.append(c)
        scales.append(sd)
        columns.append([(v-c)/sd for v in col])
    def cov(x, y):
        return sum(a*b for a, b in zip(x, y))/len(ys)
    dy = [v-base for v in ys]
    beta = solve([[cov(a, b) + (.05 if i == j else 0.)
                   for j, b in enumerate(columns)] + [cov(a, dy)]
                  for i, a in enumerate(columns)])
    weights = tuple(b/s for b, s in zip(beta, scales))
    return base, tuple(centers), weights


def estimate(fit, x):
    base, center, weights = fit
    return max(.1*base, base + sum(b*(v-c) for v, c, b in zip(x, center, weights)))


class Cost:
    """Fixed coefficients, separate from the per-stream history."""
    def __init__(self, train, target="verify"):
        require(target in ("verify", "cycle"), "unknown cost target")
        self.means, self.fits = {}, {}
        grouped = {t: [] for t in range(1, 5)}
        for request in train:
            for row in request.rows:
                grouped[row.width].append((row.verify, *row.counts, row.wait))
        for t, rows in grouped.items():
            require(len(rows) >= 16, "need >=16 training windows per width")
            self.means[t] = tuple(map(fmean, zip(*rows)))
        data = {t: [] for t in grouped}
        for request in train:
            state = History()
            for row in request.rows:
                data[row.width].append((dict(zip(PAST + COUNTS, state.features()+row.counts)), getattr(row, target)))
                self.observe(state, row)
        for t, rows in data.items():
            values, y = zip(*rows)
            for name, keys in MODELS.items():
                self.fits[t, name] = regression([tuple(x[k] for k in keys) for x in values], y)

    def before(self, state, width, model="past", active=1):
        require(active == 1 and type(active) is int, "uncalibrated concurrency")
        require(type(width) is int and width in self.means, "uncalibrated width")
        require(model in ("width", "timing", "past"), "oracle unavailable before verification")
        return estimate(self.fits[width, model], state.features()[:len(MODELS[model])])

    def observe(self, state, row):
        state.observe(row, self.means[row.width])

    def diagnose(self, state, row):
        values = dict(zip(PAST + COUNTS, state.features()+row.counts))
        return {name: estimate(self.fits[row.width, name], (values[k] for k in keys))
                for name, keys in MODELS.items() if name.startswith("oracle_")}


def replay(train, test, target="verify"):
    require(train and test, "empty split")
    require(not {(r.task, r.seed) for r in train} & {(r.task, r.seed) for r in test},
            "training and test overlap")
    model = Cost(train, target)
    out = []
    for req in test:
        state = History()
        for row in req.rows:
            estimates = {m: model.before(state, row.width, m) for m in ("width", "timing", "past")}
            estimates.update(model.diagnose(state, row))
            # For full cycles the next start follows selection of its width.
            # Score against this label, but never feed it into history.
            scored = row if target == "verify" else replace(row, verify=row.cycle)
            out.append((req.task, req.seed, scored, estimates))
            model.observe(state, row)
    return out


def metrics(rows):
    require(rows, "no evaluation windows")
    actual = [r.verify for _, _, r, _ in rows]
    committed = sum(r.kept for _, _, r, _ in rows)
    cycle = sum(r.cycle for _, _, r, _ in rows)
    fixed = cycle - sum(actual)
    mean = fmean(actual)
    sst = sum((x-mean)**2 for x in actual)
    widths = {}
    for _, _, r, _ in rows:
        widths.setdefault(r.width, []).append(r.verify)
    within = sum(sum((x-m)**2 for x in vals) for vals in widths.values() for m in [fmean(vals)])
    groups = {}
    for task, seed, r, p in rows:
        groups.setdefault((task, seed), []).append((r, p))
    report = {}
    for name in rows[0][3]:
        preds = [p[name] for _, _, _, p in rows]
        errors = [x-y for x, y in zip(preds, actual)]
        sse = sum(v*v for v in errors)
        mae = fmean(map(abs, errors))
        tps = committed*1000/(fixed+sum(preds))
        req_errors = []
        for g in groups.values():
            total = sum(r.cycle for r, _ in g)
            diff = sum(p[name]-r.verify for r, p in g)
            req_errors.append(abs(total/(total+diff)-1)*100)
        report[name] = dict(r2=1-sse/sst if sst else None,
                            r2_vs_within_width=1-sse/within if within else None,
                            mae_ms=mae, rmse_ms=sqrt(sse/len(rows)), bias_ms=fmean(errors),
                            p95_abs_ms=sorted(map(abs, errors))[(95*len(rows)-1)//100],
                            replay_tok_s=tps, request_mape_pct=fmean(req_errors))
    return dict(requests=len(groups), windows=len(rows), committed=committed,
                widths={k:len(v) for k,v in widths.items()}, verify_ms=mean,
                cycle_ms=cycle/len(rows), observed_tok_s=1000*committed/cycle, models=report)


def evaluate(requests, task, seed, target="verify"):
    train = [r for r in requests if r.task != task and r.seed != seed]
    test = [r for r in requests if r.task == task or r.seed == seed]
    require(any(r.task == task and r.seed == seed for r in test), "need double holdout")
    out = replay(train, test, target)
    return dict(target=target, train_requests=len(train), train_windows=sum(len(r.rows) for r in train),
                task=task, seed=seed, all_test=metrics(out),
                task_only=metrics([x for x in out if x[1] != seed]),
                seed_only=metrics([x for x in out if x[0] != task]),
                both=metrics([x for x in out if x[0] == task and x[1] == seed]))
