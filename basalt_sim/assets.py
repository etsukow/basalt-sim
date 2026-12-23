"""Public resources shared by the source tree, zipapp and installed package."""
from importlib.resources import files
from pathlib import Path

from .inputs import member

EXAMPLES = "hardware.json decode.json summary.json samples.json observations.json grid.json routes.jsonl tuning.py llm.cu kernel-scenario.json".split()
GUIDES = "workloads.md reference.md replay.md kernels.md architecture.md".split()
PUBLIC = ["README.md", "LICENSE", "NOTICE.md", "CHANGELOG.md", "CONTRIBUTING.md",
          "licenses/Basalt.txt", "licenses/Strata.txt", "tools/collect.cpp", "tests/llm_host.cpp"]
PUBLIC += ["examples/" + name for name in EXAMPLES]
PUBLIC += ["docs/" + name for name in GUIDES]


def resource(name):
    if name not in PUBLIC:
        raise ValueError("unknown resource")
    base = files("basalt_sim").joinpath("resources")
    if base.is_dir():
        for part in name.split("/"):
            base = base.joinpath(part)
        return base.read_bytes()
    return member(Path(__file__).resolve().parents[1], name).read_bytes()


def export(directory):
    root = Path(directory)
    content = [(name, resource(name)) for name in PUBLIC]
    root.mkdir()
    for name, data in content:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
