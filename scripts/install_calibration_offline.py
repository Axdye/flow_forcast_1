"""Verify and install bundled extras, then unpack pinned official sources without git."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {path}")


def unpack_sources(root, destination):
    directory = root / "third_party/calibration_archives"
    lock = json.loads((directory / "sources.lock.json").read_text())
    for name, record in lock.items():
        archive = directory / record["archive"]
        verify(archive, record["sha256"])
        target = destination / name
        if target.exists():
            marker = target / ".source.json"
            if not marker.exists() or json.loads(marker.read_text()) != record:
                raise ValueError(f"source directory is unverified: {target}")
            continue
        with zipfile.ZipFile(archive) as z:
            files = [m for m in z.infolist() if not m.is_dir()]
            top = {Path(m.filename).parts[0] for m in files}
            if len(top) != 1:
                raise ValueError("expected one source root")
            for m in files:
                rel = Path(*Path(m.filename).parts[1:])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("unsafe archive member")
            target.mkdir(parents=True)
            for m in files:
                rel = Path(*Path(m.filename).parts[1:])
                path = target / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(m))
        (target / ".source.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"verified {name} {record['revision']} -> {target}")
    return lock


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources-only", action="store_true")
    p.add_argument("--sources-output", type=Path, default=ROOT / ".baseline_sources")
    args = p.parse_args(argv)
    if not args.sources_only:
        manifest = json.loads((ROOT / "offline/manifest.json").read_text())
        expected = manifest["target"]
        if (
            platform.system() != "Linux"
            or platform.machine() not in ("x86_64", "AMD64")
            or sys.version_info[:2] != (3, 14)
        ):
            p.error(f"wheel target is {expected}; use --sources-only on other systems")
        try:
            from packaging.requirements import Requirement
        except ImportError:
            from pip._vendor.packaging.requirements import Requirement
        for requirement in manifest["base_environment_requirements"]:
            req = Requirement(requirement)
            version = importlib.metadata.version(req.name)
            if not req.specifier.contains(version, prereleases=True):
                raise ValueError(f"base environment needs {requirement}, found {version}")
        for item in manifest["files"]:
            verify(ROOT / item["path"], item["sha256"])
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(ROOT / "offline/wheels"),
                "--no-deps",
                "-r",
                str(ROOT / "requirements/calibration-extra-linux314.lock"),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-e",
                str(ROOT),
                "--no-deps",
                "--no-build-isolation",
            ],
            check=True,
        )
    unpack_sources(ROOT, args.sources_output.resolve())


if __name__ == "__main__":
    main()
