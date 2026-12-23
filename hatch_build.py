"""Only files explicitly approved for the distribution enter either build."""
from pathlib import Path
import runpy

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class ReleaseFiles(BuildHookInterface):
    def initialize(self, version, build_data):
        rules = runpy.run_path(str(Path(self.root) / "package.py"))
        names = rules["manifest"]()
        entries = rules["runtime"](names) if self.target_name == "wheel" else zip(names, names)
        for src, dst in entries:
            if src != "basalt_sim/__init__.py":
                build_data["force_include"][src] = dst
