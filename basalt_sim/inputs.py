"""Shared file and JSON checks for user-supplied data."""
import json
from math import isfinite
from pathlib import Path, PureWindowsPath

from .core import require


def regular(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"expected a regular file: {path}")
    return path


def member(directory, name):
    """Resolve a file selected by an importer inside its input directory."""
    root = Path(directory).resolve(strict=True)
    require(root.is_dir(), "expected an input directory")
    require(isinstance(name, str) and name and ":" not in name
            and "\\" not in name and not PureWindowsPath(name).anchor
            and ".." not in name.split("/"), "invalid relative path")
    path = root / name
    require(path.resolve() == path and path.is_relative_to(root), f"unsafe member: {name}")
    return regular(path)


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate JSON key")
    return result


def finite(token):
    value = float(token)
    require(isfinite(value), "non-finite JSON number")
    return value


def loads(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def read(path):
    try:
        return loads(regular(path).read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
