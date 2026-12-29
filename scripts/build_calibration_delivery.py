"""Assemble code, pinned author archives and a verified Linux 3.14 wheelhouse."""

import argparse
import email
import hashlib
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
BASE = {"numpy", "scipy", "torch", "pyyaml", "pip", "setuptools", "wheel"}


def wheel_inventory(directory):
    records = {}
    requirements = {}
    environment = dict(
        python_version="3.14",
        python_full_version="3.14.4",
        implementation_name="cpython",
        implementation_version="3.14.4",
        platform_python_implementation="CPython",
        platform_machine="x86_64",
        platform_system="Linux",
        sys_platform="linux",
        os_name="posix",
        extra="",
    )
    for path in sorted(directory.glob("*.whl")):
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            meta = email.message_from_bytes(archive.read(name))
        key = canonicalize_name(meta["Name"])
        if key in records:
            raise ValueError(f"duplicate wheel {key}")
        records[key] = {
            "name": meta["Name"],
            "version": meta["Version"],
            "path": "offline/wheels/" + path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
        requirements[key] = [Requirement(r) for r in meta.get_all("Requires-Dist", [])]
    foundation = {"torch>=2.2", "PyYAML>=6.0"}
    for reqs in requirements.values():
        for req in reqs:
            if req.marker and not req.marker.evaluate(environment):
                continue
            key = canonicalize_name(req.name)
            if key in BASE:
                foundation.add(str(req))
            elif key not in records:
                raise ValueError(f"offline dependency missing: {req}")
            elif not req.specifier.contains(records[key]["version"], prereleases=True):
                raise ValueError(f"offline version mismatch: {req}")
    if not records:
        raise ValueError("wheelhouse is empty")
    return list(records.values()), sorted(foundation)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheels", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("fresh output required")
    records, base = wheel_inventory(args.wheels)
    manifest = {
        "target": {
            "system": "Linux",
            "architecture": "x86_64",
            "python": "3.14.4",
            "abi": "cp314",
            "glibc_min": "2.28",
        },
        "base_environment_requirements": base,
        "files": records,
        "validation": "wheel dependency closure and SHA256 verified; binaries not executed on macOS",
    }
    (ROOT / "offline").mkdir(exist_ok=True)
    (ROOT / "offline/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lock = (
        "\n".join(
            r["name"] + "==" + r["version"] + " --hash=sha256:" + r["sha256"] for r in records
        )
        + "\n"
    )
    (ROOT / "requirements/calibration-extra-linux314.lock").write_text(lock)
    raw = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    )
    paths = [Path(s) for s in raw.decode().split("\0") if s]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w:gz") as archive:
        for path in sorted(paths):
            if path.parts[0] in ("outputs", "deliveries", ".git", ".baseline_sources"):
                continue
            if path.parts[:2] == ("offline", "wheels"):
                continue  # Added below from the verified wheel inventory.
            file = ROOT / path
            if file.is_file():
                archive.add(
                    file, arcname="calibration-followup/" + path.as_posix(), recursive=False
                )
        for record in records:
            file = args.wheels / Path(record["path"]).name
            archive.add(file, arcname="calibration-followup/" + record["path"], recursive=False)
    checksum = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(
        checksum + "  " + args.output.name + "\n"
    )
    print(
        json.dumps(
            {
                "archive": str(args.output),
                "bytes": args.output.stat().st_size,
                "sha256": checksum,
                "wheel_count": len(records),
                "foundation": base,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
