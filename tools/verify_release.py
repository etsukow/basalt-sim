"""Verify the four local artifacts and smoke-test each outside the source tree."""
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import package
from basalt_sim import __version__
from basalt_sim.assets import PUBLIC

DIST = ROOT / "dist"
STEM = "basalt_sim-" + __version__
INFO = STEM + ".dist-info/"
WHEEL = DIST / (STEM + "-py3-none-any.whl")
APP = DIST / "basalt-sim.pyz"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def zipdata(path):
    with zipfile.ZipFile(path) as z:
        check(len(z.namelist()) == len(set(z.namelist())), "duplicate zip name")
        check(all((i.external_attr >> 28) in (0, 8) and i.file_size < 1_000_000
                  for i in z.infolist()), "non-regular or oversized member")
        return {key: z.read(key) for key in z.namelist()}


def same(actual, expected):
    check(actual.keys() == expected.keys(), f"unexpected files: {actual.keys() ^ expected.keys()}")
    for name in actual:
        check(actual[name] == expected[name], "payload mismatch " + name)


def metadata(data):
    message = BytesParser().parsebytes(data)
    for field, value in {"Name": "basalt-sim", "Version": __version__,
                         "License-Expression": "MIT", "Requires-Python": ">=3.10"}.items():
        check(message[field] == value, f"bad metadata: {field}")
    check(not message.get_all("Requires-Dist"), "unexpected runtime dependency")


def verify():
    files = package.manifest()
    source = {key: (ROOT / key).read_bytes() for key in files}
    runtime = {dest: source[key] for key, dest in package.runtime(files)}
    same(zipdata(DIST / "basalt-sim-source.zip"), source)
    same(zipdata(APP), {**runtime, "__main__.py": package.MAIN})
    with tarfile.open(DIST / (STEM + ".tar.gz"), "r:gz") as t:
        tree = {}
        for m in t:
            check(m.isfile() and m.size < 1_000_000 and m.name.startswith(STEM + "/"),
                  "unsafe sdist member")
            key = m.name[len(STEM) + 1:]
            check(key not in tree, "duplicate sdist name")
            tree[key] = t.extractfile(m).read()
        metadata(tree.pop("PKG-INFO"))
        same(tree, source)

    wheel = zipdata(WHEEL)
    record = csv.reader(io.StringIO(wheel[INFO + "RECORD"].decode("utf-8")))
    seen = set()
    for path, digest, size in record:
        check(path not in seen, "duplicate RECORD entry")
        seen.add(path)
        if path == INFO + "RECORD":
            check(not digest and not size, "unexpected RECORD digest")
            continue
        data = wheel[path]
        actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        check(digest == "sha256=" + actual and size == str(len(data)), "bad RECORD digest")
    check(seen == set(wheel), "RECORD mismatch")
    metadata(wheel.pop(INFO + "METADATA"))
    check(b"Tag: py3-none-any" in wheel.pop(INFO + "WHEEL"), "wrong wheel tag")
    check(wheel.pop(INFO + "entry_points.txt").decode().split() ==
          ["[console_scripts]", "basalt-sim", "=", "basalt_sim.__main__:main"], "entry point")
    del wheel[INFO + "RECORD"]
    for name in ("LICENSE", "licenses/Basalt.txt", "licenses/Strata.txt"):
        runtime[INFO + "licenses/" + name] = source[name]
    same(wheel, runtime)
    for name in PUBLIC:
        if name.endswith(".md"):
            for ref in re.findall(r"\]\(([^)]+)\)", source[name].decode()):
                if not ref.startswith(("https://", "#")):
                    target = (ROOT / name).parent / ref.split("#")[0]
                    check(target.resolve().relative_to(ROOT).as_posix() in PUBLIC,
                          f"broken exported link in {name}: {ref}")
    return source, tree


def command(cwd, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PIP_NO_INDEX="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    return subprocess.check_output(args, cwd=cwd, env=env, timeout=120)


def smoke(root, cmd):
    version = command(root, *cmd, "--version").decode().strip()
    check(version == "basalt-sim " + __version__, version)
    kit = root / "example folder"
    result = command(root, *cmd, "demo", "--json", "--export", kit)
    check(json.loads(result)["synthetic"], "missing simulation label")
    graph = json.loads(command(kit, *cmd, "run", "examples/hardware.json",
                               "examples/decode.json", "--speed", "host=1.2"))
    check(graph["cases"]["short"]["window_us"] == 1435, "unexpected example result")
    return result


def main():
    source, tree = verify()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        for folder, contents in [("zip", source), ("sdist", tree)]:
            root = base / folder
            for key, data in contents.items():
                target = root / key
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            result = command(root, sys.executable, "-m", "basalt_sim", "demo", "--json")
            check(json.loads(result)["results"][0]["window_us"] == 1535, folder)
        app = base / "portable"
        app.mkdir()
        (app / APP.name).write_bytes(APP.read_bytes())
        check(smoke(app, [sys.executable, "-I", app / APP.name]) == result, "zipapp mismatch")
        command(base, sys.executable, "-m", "venv", "venv")
        bins = base / "venv" / ("Scripts" if os.name == "nt" else "bin")
        python = bins / ("python.exe" if os.name == "nt" else "python")
        console = bins / ("basalt-sim.exe" if os.name == "nt" else "basalt-sim")
        command(base, python, "-m", "pip", "install", "--no-index", "--no-deps", WHEEL)
        check(smoke(base, [python, "-I", "-m", "basalt_sim"]) == result, "wheel mismatch")
        check(command(base, console, "demo", "--json") == result, "console mismatch")
    print(f"OK {__version__} | {len(source)} source files | wheel, sdist, source zip, pyz and CLI")


if __name__ == "__main__":
    main()
