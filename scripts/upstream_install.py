"""Does an installed wheel hold the upstream commit, file for file? Writes or checks the install record.

    <venv>/bin/python -I scripts/upstream_install.py record|check --package NAME --version V --source DIR
        --commit SHA --prefix DIR_IN_REPO --lock FILE --out FILE

Every file the distribution installed under its own packages is compared with the blob of the same path in the commit
(``git ls-tree``: the git object id of the installed bytes, so no object has to be fetched; the commit is read, never
the checkout's working tree). A Python file that the commit does not hold, or any file it holds with other bytes (the
prompts, templates and other resources the package reads at run time), fails. Files only the wheel has (built
extensions, extension binaries it fetched at release, console scripts) are counted, not compared. ``record`` writes the
record the adapter reads (package, version, commit, patches, lock digest, the counts); ``check`` compares an existing
record with what is installed now. Exit code 0 passed, 1 failed. Standard library only."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree(source, commit, prefix):
    listed = subprocess.run(["git", "--no-optional-locks", "-C", str(source), "ls-tree", "-r", "-z", commit, "--",
                             prefix or "."], stdout=subprocess.PIPE, check=True).stdout
    found = {}
    for entry in listed.split(b"\0"):
        if entry:
            info, _, path = entry.partition(b"\t")
            path = path.decode()
            found[path[len(prefix) + 1:] if prefix else path] = info.split()[2].decode()
    return found


def compare(package, source, commit, prefix):
    dist = metadata.distribution(package)
    tops = set((dist.read_text("top_level.txt") or "").split())
    files = [f for f in dist.files or [] if ".dist-info" not in f.parts[0] and not f.parts[0].endswith(".data")
             and "__pycache__" not in f.parts]
    if not tops:
        tops = {f.parts[0] for f in files if len(f.parts) > 1}
    known, python, resources, wheel_only, wrong = tree(source, commit, prefix), 0, 0, 0, []
    for file in files:
        if file.parts[0] == ".." or file.parts[0] not in tops and file.parts[0].removesuffix(".py") not in tops:
            wheel_only += file.parts[0] == ".."  # a console script the installer wrote outside the packages
            continue
        path = file.as_posix()
        if file.suffix != ".py" and path not in known:
            wheel_only += 1
            continue
        if known.get(path) != blob_id(Path(file.locate()).read_bytes()):
            wrong.append(path)
        python += file.suffix == ".py"
        resources += file.suffix != ".py"
    return dist.version, python, resources, wheel_only, wrong


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("record", "check"))
    for name in ("package", "version", "source", "commit", "lock", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args(argv)
    version, compared, resources, wheel_only, wrong = compare(args.package, args.source, args.commit, args.prefix)
    failed = []
    if version != args.version:
        failed.append(f"{args.package} {version} is installed, expected {args.version}")
    if not compared:
        failed.append(f"{args.package} installed no Python file to compare")
    if wrong:
        failed.append(f"{len(wrong)} files differ from commit {args.commit[:12]} or are not in it, e.g. {wrong[:3]}")
    record = {"package": args.package, "version": version, "commit": args.commit, "patches": [],
              "lock_sha256": hashlib.sha256(Path(args.lock).read_bytes()).hexdigest(),
              "python_files_compared": compared, "resource_files_compared": resources, "wheel_only_files": wheel_only}
    out = Path(args.out)
    if args.mode == "check":
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        if existing != record:
            failed.append(f"install record {out} is {existing}, expected {record}")
    elif not failed:
        part = out.with_name(out.name + ".part")
        part.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        part.replace(out)
    for line in failed:
        print(f"FAIL  {line}", file=sys.stderr)
    if not failed:
        print(f"ok    {args.package} {version} = commit {args.commit[:12]} ({compared} Python files and {resources} "
              f"resources compared; {wheel_only} files only in the wheel)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
