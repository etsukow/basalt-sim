import json
from pathlib import Path
import tempfile
import unittest

from basalt_sim.timings import fit, lookup, parse, series


def trace(values, name="k", gpu=0, graph=0):
    dims = [gpu, 4, 1, 1, 32, 1, 1, 16, 0, 0, 0, 0, 0, graph]
    kernel = ["K", name, *dims, len(values), sum(values), *values[:512]]
    return "V1\t0\t0\t0\nD\t0\tGPU\n" + "\t".join(map(str, kernel)) + "\nEND\t1\n"


class Hardware(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def case(self, name, data, code=0, binary="a"):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        (folder / "test.tsv").write_bytes(data.encode())
        meta = dict(name="test", code=code, bytes=len(data.encode()), executable="kernel",
                    sha256=binary * 64)
        (folder / "test.json").write_text(json.dumps(meta))
        return folder

    def test_strict(self):
        ok = trace([20])
        for bad in [ok[:-6], ok.replace("V1\t0", "V1\t1"), ok.replace("END", "x"),
                    ok.replace("\t20\t20", "\t21\t20"), ok + ok,
                    trace([0]), trace([1], gpu=3), trace([10], graph=3)]:
            with self.subTest(data=bad), self.assertRaises(ValueError):
                parse(self.case("broken", bad) / "test.tsv")

    def test_counts(self):
        row = parse(self.case("ok", trace(range(1, 901))) / "test.tsv")[0]
        self.assertEqual((row["retained"], row["launches"], row["total_ns"]), (512, 900, 405450))
        self.assertEqual(row["median_ns"], 256.5)

    def test_failed_or_truncated(self):
        for code in (-6, 77, 124):
            self.assertFalse(series(self.case("skip", trace([5]), code))[0])
        folder = self.case("size", trace([5]))
        (folder / "test.tsv").write_text(trace([900]))
        self.assertFalse(series(folder)[0])
        (folder / "binaries.sha").write_text(json.dumps({"kernel": "b" * 64}))
        self.assertFalse(series(folder)[0])

    def test_holdout(self):
        a = self.case("a", trace([12] * 5))
        b = self.case("b", trace([10] * 5))
        with self.assertRaises(ValueError):
            fit(a, a)
        bank = fit(a, b)
        self.assertAlmostEqual(bank["validation"]["median_ape_pct"], 20)
        row, = lookup(bank, symbol="k", card=0, case="test", validated=True)
        self.assertEqual(row["median_ns"], 12)
        self.assertEqual(lookup(bank, key=row["id"]), [row])
        for options in [dict(card=1), dict(symbol="other"), dict(key="bad")]:
            with self.assertRaises(ValueError):
                lookup(bank, **options)
        row["block"][0] += 1
        with self.assertRaises(ValueError):
            lookup(bank)

    def test_distinct_workloads(self):
        a = self.case("a", trace([2] * 6))
        for b in [self.case("binary", trace([1] * 5), binary="b"),
                  self.case("graph", trace([1] * 5, graph=1)), self.case("short", trace([1]))]:
            self.assertEqual(fit(a, b)["validation"]["groups"], 0)
        self.assertTrue(fit(self.root / "short")["rows"][0]["sparse"])


    def test_mix(self):
        from basalt_sim.timings import replay_gpu
        bank = fit(self.case("a", trace([100, 100, 100, 100, 600])))
        key = bank["rows"][0]["id"]
        result = replay_gpu(bank, {key: 10})["cards"][0]
        self.assertEqual((result["mean_work_us"], result["median_work_us"]), (2, 1))
        for workload in [{}, {key: -1}, {key: True}, {"other": 1}]:
            with self.assertRaises(ValueError):
                replay_gpu(bank, workload)
        with self.assertRaises(ValueError):
            replay_gpu(bank, {key: 1}, validated=True)
        bank["rows"][0]["sparse"] = True
        with self.assertRaises(ValueError):
            replay_gpu(bank, {key: 1})
