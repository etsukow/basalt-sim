import json
import subprocess
import sys
import unittest
from pathlib import Path

from basalt_sim.__main__ import grid, read
from basalt_sim.cache import replay
from basalt_sim.core import calibrate, simulate
from basalt_sim.hybrid import reconstruct
from basalt_sim.validation import evaluate

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.hardware = read(EX / "hardware.json")
        self.trace = read(EX / "decode.json")
        self.case = self.trace["cases"]["short"]
        self.ops = self.case["ops"]

    def run_model(self, **kw):
        return simulate(self.hardware, self.trace, **kw)

    def test_overlap_and_weighting(self):
        r = self.run_model(timeline=True)
        self.assertEqual(r["cases"]["short"]["window_us"], 1535)
        self.assertAlmostEqual(r["tok_s"], 180/.1535)
        self.assertEqual(r["remaining_mib"]["main"], 4384)
        self.assertAlmostEqual(r["traffic_bytes_per_token"]["link"], 69632/1.8)
        self.assertEqual(self.run_model(speed={"up": 10})["tok_s"], r["tok_s"])
        self.assertEqual(self.run_model(speed={"host": 10})["cases"]["short"]["window_us"], 1435)
        self.assertEqual(self.run_model(speed={"@finish": 2})["cases"]["short"]["window_us"], 1445)
        self.trace["cases"]["tiny"] = dict(tokens=1, windows=1, ops=[
            dict(id="one", tag="one", device="cpu", us=100)])
        self.assertAlmostEqual(self.run_model()["tok_s"], 181/.1536)

    def test_queue_and_dependency_order(self):
        self.case["ops"] = [
            dict(id="join", tag="c", device="main", after=["long", "later"], us=1),
            dict(id="long", tag="a", device="main", us=100),
            dict(id="short", tag="b", device="cpu", us=2),
            dict(id="later", tag="b", device="cpu", after=["short"], us=3),
            dict(id="other", tag="b", device="cpu", us=6)]
        events = self.run_model(timeline=True)["cases"]["short"]["window_events"]
        by_id = {e["id"]: e for e in events}
        self.assertEqual(by_id["later"]["queue_us"], 6)
        self.assertEqual(by_id["join"]["end_us"], 101)

    def test_compute_and_bandwidth(self):
        self.hardware["devices"]["cpu"]["gflops"] = 1
        self.ops[2]["flops"] = 2000000
        self.assertEqual(self.run_model()["cases"]["short"]["window_us"], 2435)
        self.hardware["devices"]["main"]["gb_s"] = 300
        self.assertEqual(self.run_model()["cases"]["short"]["window_us"], 2685)
        self.hardware["devices"]["link"]["latency_us"] = 5000
        self.assertGreater(self.run_model()["cases"]["short"]["window_us"], 10000)

    def test_bad_graph(self):
        for deps in (["bad"], ["finish"], ["dense", "dense"]):
            self.ops[0]["after"] = deps
            with self.assertRaises(ValueError):
                self.run_model()
        del self.ops[0]["after"]
        self.ops.append(self.ops[0])
        with self.assertRaises(ValueError):
            self.run_model()

    def test_bad_input(self):
        for speed in ({"typo": 2}, {"@missing": 2}, {"host": 0}, {"host": False},
                      {"host": float("inf")}, {"host": float("nan")}):
            with self.assertRaises(ValueError):
                self.run_model(speed=speed)
        self.trace["resident_mib"]["main"] = 16385
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            self.run_model()
        self.trace["resident_mib"].clear()
        self.ops[0]["bytes"] = 1
        with self.assertRaisesRegex(ValueError, "mixed"):
            self.run_model()

    def test_validate(self):
        r = self.run_model()
        data = [dict(case="short", tokens=180, decode_s=.1535)]
        self.assertAlmostEqual(evaluate(r, data)["mape_pct"], 0)
        data.append(dict(case="unknown", tokens=180, decode_s=.307))
        with self.assertRaises(ValueError):
            evaluate(r, data)
        x = evaluate(r, data, True)
        self.assertEqual(x["fallback_cases"], ["unknown"])
        self.assertAlmostEqual(x["mape_pct"], 50)
        self.assertAlmostEqual(x["p95_abs_pct"], 100)

    def test_calibration_and_grid(self):
        cal = calibrate(read(EX / "samples.json"))
        self.assertAlmostEqual(cal["host"], 1060/1100)
        self.assertAlmostEqual(self.run_model(calibration=cal)["cases"]["short"]["window_us"], 1495)
        x = grid(self.hardware, self.trace, read(EX / "grid.json"), cal)
        self.assertEqual(len(x["results"]), 12)
        self.assertEqual(x["results"][-1]["gain_pct"], 0)
        self.assertGreater(x["results"][0]["gain_pct"], 10)

    def test_reconstruction(self):
        s = read(EX / "summary.json")
        for overlap in (0, .25, .6, 1):
            s["overlap"] = overlap
            self.trace = reconstruct(s)
            self.assertAlmostEqual(self.run_model()["cases"]["example"]["window_us"], 650)
        self.assertGreater(self.run_model(speed={"tail": 2})["tok_s"], self.run_model()["tok_s"])
        self.hardware["devices"]["link"]["gb_s"] /= 2
        self.assertGreater(self.run_model()["cases"]["example"]["window_us"], 650)
        s["widths"] = [dict(wait_us=w["wait_us"]) for w in s["widths"]]
        self.trace = reconstruct(s)
        self.assertAlmostEqual(self.run_model()["cases"]["example"]["window_us"], 650)
        s["cases"]["example"]["width"] = 3
        with self.assertRaises(ValueError):
            reconstruct(s)

    def test_cache(self):
        rows = [dict(layer=1, experts=[0, 1, 0, 2, 0]), dict(layer=0, experts=[0])]
        self.assertEqual(replay(rows, 2, "lru")["hits"], 2)
        self.assertEqual(replay(rows, 2, "fifo")["hits"], 1)
        self.assertEqual(replay(rows, 2, "static")["hits"], 5)
        self.assertEqual(replay(rows, 0, "lru")["hits"], 0)
        self.assertEqual(replay(rows, 2, "lru", 100)["fill_bytes"], 400)
        with self.assertRaises(ValueError):
            replay([], 1, "lru")

    def test_cli_examples(self):
        for args in ("run hardware.json decode.json --speed host=2 --timeline",
                     "run hardware.json summary.json --speed tail=1.1 --overlap 0.5",
                     "check hardware.json decode.json observations.json",
                     "sweep hardware.json decode.json grid.json --samples samples.json",
                     "cache routes.jsonl --slots 2"):
            command = [str(EX / s) if ".json" in s else s for s in args.split()]
            result = subprocess.check_output([sys.executable, "-B", "-m", "basalt_sim", *command], cwd=ROOT)
            self.assertTrue(json.loads(result))


if __name__ == "__main__":
    unittest.main()
