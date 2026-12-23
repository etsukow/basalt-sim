"""Synthetic fixtures. No hardware, weights or real traces."""
import json
from pathlib import Path
import tempfile
import unittest

from basalt_sim.capture import inspect, windows, routes, GPU, HOST
from basalt_sim.empirical import fit, simulate_events


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = dict(requests=[dict(case="demo", tokens=1, gpu=28, host=28)],
                         resident_mib={}, link_gb_s=10)
        self.profile = dict(version=1, devices=dict(cpu={}, main={}, side={}, link=dict(gb_s=10)))
        with (self.root/"gpu.bin").open("wb") as gpu, (self.root/"host.bin").open("wb") as host:
            for layer in range(28):
                t = 100000 * (layer+1)
                gpu.write(GPU.pack(t, t+10000, 20000, layer+1, layer, 1,
                                   *([0, 1] + list(range(32770, 32778)) + [0]*30)))
                host.write(HOST.pack(t, t+1000, t+16000, t+23000, t+26000,
                                     layer+1, 2, 1., 9., 2., layer, 1))
        (self.root/"windows.csv").write_text("0,1,1,0,2,1,1,1000001,1100001,28,28\n")

    def test_exact_replay(self):
        info = inspect(self.root)
        self.assertEqual(info["counts"]["references"], 280)
        self.assertEqual(info["measured_hit_pct"], 80)
        self.assertEqual(info["cuda_samples"], 28)
        self.assertEqual(next(routes(self.root))["experts"], list(range(10)))
        fitted = fit(self.root, self.meta)
        out = simulate_events(self.profile, fitted, timeline=True)
        self.assertAlmostEqual(out["decode_s"], .0011)
        self.assertEqual(out["cases"]["demo"]["layer_means"][0]["mean_exposed_us"], 20)
        faster = simulate_events(self.profile, fitted, {"up": 2})
        self.assertAlmostEqual(faster["decode_s"], .0011-28*4.5e-6)
        hidden = simulate_events(self.profile, fitted, {"parallel": 2})
        self.assertAlmostEqual(hidden["decode_s"], .0011)
        self.profile["devices"]["link"]["gb_s"] = 5
        self.assertAlmostEqual(simulate_events(self.profile, fitted)["decode_s"], .0011+28*3e-6)

    def test_calibration(self):
        fitted = fit(self.root, dict(self.meta, reference_s=.001))
        r = simulate_events(self.profile, json.loads(json.dumps(fitted)))
        self.assertAlmostEqual(r["tok_s"], 1000)
        fitted["cases"]["demo"]["layers"][0][0][2] = 100000
        with self.assertRaisesRegex(ValueError, "budget"):
            simulate_events(self.profile, fitted)

    def test_corruption(self):
        with (self.root/"host.bin").open("r+b") as f:
            f.seek(40)
            f.write(bytes(4))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            list(windows(self.root))

    def test_truncation(self):
        with (self.root/"gpu.bin").open("r+b") as f:
            f.truncate(100)
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(windows(self.root))

    def test_alignment(self):
        self.meta["requests"][0]["gpu"] += 1
        with self.assertRaisesRegex(ValueError, "alignment"):
            fit(self.root, self.meta)


if __name__ == "__main__":
    unittest.main()
