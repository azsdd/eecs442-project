"""Check the active Python environment against requirements.txt.

  python -I src/check_env.py [--requirements requirements.txt]

Prints one row per requirement (the optional, commented-out packages included) with the installed version and
whether it satisfies the specifier, then the output of `pip check` (conflicts between installed packages, such as
open-clip-torch 3+ requiring a newer timm than the pin), and the PyTorch build. Exit code 1 if a required
package is missing or outside its specifier.
"""
from __future__ import annotations

import argparse
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ = re.compile(r"^\s*(#\s*)?([A-Za-z0-9][A-Za-z0-9._-]*)\s*([<>=!~][^#]*)?\s*(#.*)?$")


def parse(path: Path) -> list[tuple[str, str, bool]]:
    """(name, specifier, optional) for each requirement line; commented lines after an 'optional' note count."""
    out, optional = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("#") and "optional" in line.lower():
            optional = True
            continue
        m = REQ.match(line)
        if not m or (m.group(1) and not optional):
            continue
        name, spec = m.group(2), (m.group(3) or "").strip()
        if m.group(1) and " " in line.split("#", 1)[1].strip():
            continue  # a prose comment, not a package
        out.append((name, spec, bool(m.group(1))))
    return out


def satisfies(version: str, spec: str) -> bool:
    if not spec:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
    except ImportError:  # packaging ships with pip's dependencies in practice; fall back to exact pins only
        return not spec.startswith("==") or version == spec[2:]
    return Version(version) in SpecifierSet(spec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requirements", type=Path, default=ROOT / "requirements.txt")
    args = ap.parse_args()
    bad = 0
    print(f"Python {platform.python_version()} ({sys.executable})")
    print("| package | requirement | installed | status |")
    print("| --- | --- | --- | --- |")
    for name, spec, optional in parse(args.requirements):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = ""
        if not version:
            status = "not installed (optional)" if optional else "MISSING"
            bad += not optional
        elif satisfies(version, spec):
            status = "ok"
        else:
            status = "OUTSIDE SPEC"
            bad += 1
        print(f"| {name}{' (optional)' if optional else ''} | {spec or 'any'} | {version or '-'} | {status} |")
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    print("\npip check:", (check.stdout.strip() or check.stderr.strip() or "no output"))
    try:
        import torch

        print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, CUDA available {torch.cuda.is_available()}")
    except ImportError:
        print("torch not importable")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
