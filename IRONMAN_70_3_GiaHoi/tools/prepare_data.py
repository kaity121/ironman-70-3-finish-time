"""Check or stage exact input files from an authorized, extracted project copy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    return json.loads((ROOT / "data/inputs.json").read_text(encoding="utf-8"))


def matches(path, entry):
    return (path.is_file() and path.stat().st_size == entry["bytes"]
            and sha256(path) == entry["sha256"])


def check_inputs(archive=None, require_inventory=False):
    problems = []
    skipped = []
    entries = inputs()
    for entry in entries:
        dest = ROOT / entry["path"]
        if dest.exists() and not matches(dest, entry):
            problems.append(f"Size/SHA-256 mismatch: {entry['path']} ({entry['steps']})")
            continue
        if dest.is_file():
            continue
        source = archive / entry["archive_root_path"] if archive else None
        if source is not None and source.is_file():
            if not matches(source, entry):
                problems.append(f"Source mismatch: {entry['archive_root_path']} ({entry['steps']})")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_name(dest.name + ".input-tmp")
            shutil.copyfile(source, pending)
            if not matches(pending, entry):
                problems.append(f"Copy verification failed: {entry['path']}")
                continue
            pending.replace(dest)
        elif entry["usage"] == "inventory_only" and not require_inventory:
            skipped.append(entry["path"])
        else:
            problems.append(f"Missing: {entry['path']} ({entry['steps']})")
    if skipped:
        print("Optional files for V01 inventory:", ", ".join(skipped))
    if problems:
        raise SystemExit("\n".join(problems) + "\nSee data/inputs.csv for exact sources and SHA-256.")
    print(f"Input SHA-256 check passed: {len(entries) - len(skipped)}/{len(entries)} files.")
    return [entry for entry in entries if entry["path"] not in skipped]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, help="Authorized copy with the original layout")
    parser.add_argument("--require-inventory", action="store_true", help="Require additional V01 inventory CSVs")
    options = parser.parse_args()
    if options.archive_root is not None and not options.archive_root.is_dir():
        parser.error("--archive-root must be an existing directory")
    check_inputs(options.archive_root, options.require_inventory)
