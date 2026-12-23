"""Small constructed solo windows. No CUDA runtime or private data."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from basalt_sim.verifier import (Cost, History, Request, Window, evaluate, extract,
                                 metrics, read_requests, replay)


def example():
    picks = [0, 1, *range(32770, 32778)]*2
    h = (0,)*6 + (3,)
    events = [(l, 2, 0, 0, 100, picks, h) for l in range(28)]
    return dict(width=2, kept=2, start=0, checked=90000, end=130000,
                events=events+[(28, 1, 0, 0, 0, [], None)], gpu=29, host=28, final=True)


def group(task, seed):
    return Request(task, seed, tuple(
        Window(t, t+0.1*(i%2), t+1., 1, (100+t, i, 30, 20, 7, 5, 1), .2)
        for i in range(16) for t in range(1, 5)))


class VerifyTest(TestCase):
    def test_duplicates_and_placement(self):
        w = example()
        r = extract(w)
        self.assertEqual(r.counts, (280, 56, 112, 28, 4, 84, 28))
        self.assertAlmostEqual(r.wait, .0028)
        w["events"][0][5][0] = 32769
        with self.assertRaises(ValueError):
            extract(w)

    def test_boundaries(self):
        first, last = example(), example()
        first.update(final=False)
        last.update(start=200000, checked=300000, end=350000)
        m = dict(task="a", seed=1, gpu=29, host=28, committed=4, active=1)
        with patch("basalt_sim.verifier.windows", return_value=[first, last]):
            req, = read_requests(None, [m])
            self.assertEqual([w.cycle for w in req.rows], [.2, .15])
            for bad in [dict(host=20), dict(committed=2), dict(active=4)]:
                with self.assertRaises(ValueError):
                    read_requests(None, [dict(m, **bad)])
            last.update(start=110000)
            with self.assertRaises(ValueError):
                read_requests(None, [m])

    def test_no_current_or_future_leak(self):
        train, target = group("a", 0), group("b", 1)
        i = 12
        changed = replace(target, rows=target.rows[:i]+tuple(
            replace(w, verify=90., cycle=100., wait=12., kept=w.width, counts=(33,)*7)
            for w in target.rows[i:]))
        left = replay([train], [target, group("c", 2)])
        right = replay([train], [changed, group("c", 2)])
        for k in ("past", "timing", "width"):
            for j in [*range(i+1), *range(64, 128)]:
                self.assertEqual(left[j][3][k], right[j][3][k])
        self.assertNotEqual(left[i+1][3]["timing"], right[i+1][3]["timing"])

    def test_guardrails(self):
        g = group("a", 0)
        model = Cost([g])
        for bad in [dict(width=5), dict(width=2, active=4), dict(width=2, model="oracle_union")]:
            with self.assertRaises(ValueError):
                model.before(History(), **bad)
        with self.assertRaises(ValueError):
            replay([g], [g])
        with self.assertRaises(ValueError):
            Cost([replace(g, rows=g.rows[:8])])

    def test_splits(self):
        req = [group(t, s) for t in "ab" for s in (1, 2)]
        report = evaluate(req, "b", 2)
        self.assertEqual(report["train_windows"], 64)
        self.assertEqual(report["all_test"]["requests"], 3)
        self.assertEqual(report["both"]["committed"], 64)
        self.assertAlmostEqual(report["both"]["models"]["width"]["mae_ms"], .05)
        p = metrics([("b", 2, Window(1, 5., 8., 1, (), 0.), dict(x=5.))])
        self.assertEqual(p["models"]["x"]["replay_tok_s"], 125.)
        self.assertIsNone(p["models"]["x"]["r2"])


    def test_cycle_does_not_read_next_start(self):
        g = group("a", 0)
        t = group("b", 1)
        shifted = replace(t, rows=tuple(replace(w, cycle=w.cycle+2.) for w in t.rows))
        a, b = [replay([g], [target], "cycle") for target in (t, shifted)]
        self.assertEqual([x[3] for x in a], [x[3] for x in b])
        self.assertNotEqual(metrics(a)["observed_tok_s"], metrics(b)["observed_tok_s"])
        with self.assertRaises(ValueError):
            Cost([g], "wait")
