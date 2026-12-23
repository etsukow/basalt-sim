"""Build the portable app and source zip using the same allowlist as Hatch."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
MAIN = b"from basalt_sim.__main__ import main\nmain()\n"


def manifest(root=ROOT):
    listing = root / "release-files.txt"
    if listing.is_symlink() or not listing.is_file():
        raise ValueError("missing or unsafe release manifest")
    names = listing.read_text(encoding="ascii").splitlines()
    if not names or names != sorted(set(names)):
        raise ValueError("manifest must be sorted and unique")
    for name in names:
        path = root / name
        if (not name or "\\" in name or ":" in name or Path(name).is_absolute()
                or ".." in Path(name).parts or ".git" in Path(name).parts
                or path.resolve() != path or not path.is_file() or not path.is_relative_to(root)):
            raise ValueError(f"unsafe or missing file: {name}")
    return names


def runtime(names):
    for name in names:
        if name.startswith("basalt_sim/"):
            yield name, name
        elif (name.startswith(("docs/", "licenses/", "examples/"))
              or name in {"tests/llm_host.cpp", "tools/collect.cpp", "LICENSE",
                          "README.md", "CONTRIBUTING.md", "CHANGELOG.md", "NOTICE.md"}):
            yield name, "basalt_sim/resources/" + name


def archive(target, entries):
    if target.is_symlink():
        raise ValueError("symlinked output")
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with ZipFile(path, "w") as z:
            for name, data in entries:
                info = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


def build():
    names = manifest()
    out = ROOT / "dist"
    if out.resolve() != out:
        raise ValueError("unsafe dist directory")
    out.mkdir(exist_ok=True)
    entries = [(target, (ROOT / src).read_bytes()) for src, target in runtime(names)]
    archive(out / "basalt-sim.pyz", [("__main__.py", MAIN), *entries])
    archive(out / "basalt-sim-source.zip", ((n, (ROOT / n).read_bytes()) for n in names))


if __name__ == "__main__":
    build()
