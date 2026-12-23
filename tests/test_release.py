"""Public entry points, malformed files and filesystem boundaries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import package
from basalt_sim.assets import PUBLIC, resource
from basalt_sim.inputs import loads, member
from examples.tuning import demo


ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "examples/hardware.json"
GRAPH = ROOT / "examples/decode.json"


def cli(*args, ok=True):
    p = subprocess.run([sys.executable, "-B", "-m", "basalt_sim", *args],
                       cwd=ROOT, capture_output=True, timeout=30)
    if p.returncode != (0 if ok else 2) or b"Traceback" in p.stderr:
        raise AssertionError((p.returncode, p.stderr))
    return p.stdout if ok else p.stderr


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_tutorial(self):
        out = self.root / "example folder"
        first = cli("demo", "--json", "--export", out)
        self.assertEqual(cli("demo", "--json"), first)
        rows = json.loads(first)["results"]
        self.assertEqual([r["window_us"] for r in rows[:3]], [1535, 1535, 1435])
        self.assertEqual(rows[1]["gain_pct"], 0)
        cli("demo", "--export", out, ok=False)
        for key in PUBLIC:
            self.assertEqual((out / key).read_bytes(), resource(key))
        with self.assertRaises(ValueError):
            resource("../README.md")
        self.assertIn(cli("demo").decode().replace("\r\n", "\n").strip(),
                      resource("README.md").decode().replace("\r\n", "\n"))

    def test_catalog_host_macro(self):
        result = json.loads(cli("catalog", "examples"))
        self.assertEqual(len(result["definitions"]), 5)
        cli("catalog", self.root / "missing", ok=False)

    def test_capture_cli(self):
        folder = self.root / "capture"
        demo(folder)
        profile = folder / "result.json"
        args = ["--output", profile, "fit", folder, folder / "metadata.json"]
        self.assertFalse(cli(*args))
        old = profile.read_bytes()
        cli(*args, ok=False)
        self.assertEqual(profile.read_bytes(), old)
        self.assertEqual(json.loads(old)["version"], 2)
        self.assertEqual(json.loads(cli("inspect", folder))["counts"]["requests"], 1)
        result = json.loads(cli("run", folder / "hardware.json", profile, "--speed", "up=1.1"))
        self.assertAlmostEqual(result["tok_s"], 928.426739, places=5)
        (folder / "windows.csv").write_bytes(b"invalid")
        cli("inspect", folder, ok=False)

    def test_timing_cli(self):
        for run in ("train", "holdout"):
            folder = self.root / run
            folder.mkdir()
            line = ["K", "sample", 0, 4, 1, 1, 32, 1, 1, 16, 0, 0, 0, 0, 0, 0,
                    5, 500, 100, 100, 100, 100, 100]
            data = ("V1\t0\t0\t0\nD\t0\tSynthetic\n"
                    + "\t".join(map(str, line)) + "\nEND\t1\n").encode()
            (folder / "test.tsv").write_bytes(data)
            meta = dict(name="test", sha256="d"*64, executable="sample", code=0, bytes=len(data))
            (folder / "test.json").write_text(json.dumps(meta), encoding="utf-8")
        bank = self.root / "bank.json"
        cli("--output", bank, "calibrate-gpu", self.root / "train",
            "--validate", self.root / "holdout")
        row, = json.loads(cli("timings", bank, "--validated"))["rows"]
        mix = self.root / "mix.json"
        mix.write_text(json.dumps({row["id"]: 10}), encoding="utf-8")
        card = json.loads(cli("replay-gpu", bank, mix, "--validated"))["cards"]["0"]
        self.assertEqual(card["mean_work_us"], 1)

    def test_invalid_versions(self):
        for v in (True, 1.0, "1", 99):
            trace = dict(json.loads(GRAPH.read_bytes()), version=v)
            path = self.root / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            cli("run", HW, path, ok=False)

    def test_json(self):
        for raw in ('{"x":0,"x":1}', '{"y":{"x":2,"x":1}}', "NaN", "-Infinity", "1e9999"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                loads(raw)
        bad = self.root / "bad.json"
        for raw in [b"{}", b"null", b'{"version":1,"widths":[]}', b'\xff', b'{"version":NaN}']:
            bad.write_bytes(raw)
            cli("run", HW, bad, ok=False)
        bad.write_bytes(b"\xef\xbb\xbf" + GRAPH.read_bytes())
        self.assertEqual(cli("run", HW, bad), cli("run", HW, GRAPH))
        cli("run", HW, GRAPH, "--speed", "host=nan", ok=False)
        cli("run", HW, GRAPH, "--speed", "host=1", "--speed", "host=1", ok=False)

    def test_relative_inputs(self):
        for name in ("../a", "/a", "C:/a", "test:stream", r"..\b", r"\\machine\share"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                member(self.root, name)
        pairs = self.root / "pairs.json"
        pairs.write_text('[{"reference":"../x","candidate":"y"}]', encoding="utf-8")
        self.assertIn(b"invalid relative path", cli("fit-transfer", pairs, "--root", self.root, ok=False))

    def test_symlinks(self):
        folder = self.root / "capture"
        demo(folder)
        file = folder / "gpu.bin"
        outside = self.root / "outside"
        file.rename(outside)
        try:
            file.symlink_to(outside)
        except OSError:
            self.skipTest("symlink creation unavailable")
        cli("inspect", folder, ok=False)
        (folder / "release-files.txt").write_text("gpu.bin\n", encoding="ascii")
        with self.assertRaises(ValueError):
            package.manifest(folder)

    def test_manifest(self):
        names = package.manifest()
        self.assertTrue(set(PUBLIC) <= set(names))
        self.assertEqual({name for name, dst in package.runtime(names) if "/resources/" in dst},
                         set(PUBLIC))
        for filename in ("../oops", "/oops", "C:/oops", "missing", "a\na"):
            (self.root / "release-files.txt").write_text(filename, encoding="ascii")
            with self.assertRaises(ValueError):
                package.manifest(self.root)
