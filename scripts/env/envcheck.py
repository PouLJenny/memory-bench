"""Checks for scripts/env-setup.sh: what an environment or a copied asset really holds. Reads only; standard library only.

  envcheck.py lock LOCK PYTHON [--skip NAME ...]     installed packages == the lock (names, versions, URLs), nothing more
  envcheck.py links VENV --allow PREFIX ...           no .pth / direct_url.json / pyvenv.cfg leads outside the allowed places
  envcheck.py source PYTHON PACKAGE DIR COMMIT KIND   the package is installed from DIR at COMMIT (KIND: editable | git)
  envcheck.py tree SOURCE_REPO COMMIT SUBDIR DEST     DEST holds exactly SUBDIR of the commit (and nothing else)
  envcheck.py client PYTHON PACKAGE REPO COMMIT SUB   the installed package's .py files below SUB equal the commit's
  envcheck.py make ROOT NAME ... [--out FILE]         the manifest of ROOT/NAME... (sha256 per file, target per symlink)
  envcheck.py data-manifest DATA --out FILE           the manifest of the four BEAM sizes, with the dataset versions in its header
  envcheck.py make-lock PYTHON NAME VERSION --note TEXT --out FILE [--drop REGEX]   a lock file from `uv pip freeze` of PYTHON
  envcheck.py verify ROOT MANIFEST                    ROOT holds exactly the files of the manifest
  envcheck.py data-versions DATA MANIFEST             the dataset digests recorded in the manifest header
  envcheck.py compare OLD_VENV NEW_VENV [--files]     the same distributions with the same RECORD hashes (and bytes)
"""

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit


def canon(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def freeze(python):
    out = subprocess.run(["uv", "pip", "freeze", "--python", str(python)], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"uv pip freeze failed: {out.stderr.strip()}")
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def requirement(line):
    """(canonical name, "==version" or "@ url") of a pinned or URL requirement; (None, line) for anything else."""
    match = re.match(r"^([A-Za-z0-9_.-]+)\s*(==|@)\s*(.+)$", line)
    if not match:
        return None, line
    return canon(match.group(1)), match.group(2) + ("" if match.group(2) == "==" else " ") + match.group(3).strip()


def lock_lines(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def cmd_lock(args):
    want = {n: r for n, r in map(requirement, lock_lines(args.lock)) if n}
    skip = {canon(name) for name in args.skip}
    have = {n: r for n, r in map(requirement, freeze(args.python)) if n}  # editable lines have no name: `source` checks them
    bad = []
    for name in sorted(set(want) | set(have)):
        if name in skip:
            if name not in have:
                bad.append(f"missing {name}")
            continue
        if name not in have:
            bad.append(f"missing {name} {want[name]}")
        elif name not in want:
            bad.append(f"extra {name} {have[name]}")
        elif want[name] != have[name]:
            bad.append(f"differs {name}: lock {want[name]}, installed {have[name]}")
    for line in bad:
        print(line, file=sys.stderr)
    return 1 if bad else 0


def inside(path, prefixes):
    path = os.path.realpath(path)
    return any(path == p or path.startswith(p.rstrip("/") + "/") for p in prefixes)


def interpreter_chain(item, allowed):
    path = item
    for _ in range(41):
        location = Path(os.path.abspath(path))
        if not any(location.is_relative_to(prefix) for prefix in allowed):
            raise ValueError(f"leads to {path}, outside the venv and allowed base directories")
        # Follow directory links too, before looking at the interpreter link itself.
        link = next((part for part in (*reversed(path.parents), path) if part.is_symlink()), None)
        if link is None:
            return location
        link_location = Path(os.path.abspath(link))
        if not any(link_location.is_relative_to(prefix) or prefix.is_relative_to(link_location) for prefix in allowed):
            raise ValueError(f"passes through {link}, outside the venv and allowed base directories")
        path = link.parent / link.readlink() / path.relative_to(link)
    raise ValueError("has too many symbolic links")


def cmd_links(args):
    venv = Path(args.venv).resolve()
    prefixes = [os.path.realpath(p) for p in args.allow] + [str(venv)]
    bases = [os.path.realpath(p) for p in args.python_base if p]
    allowed = [venv, *(Path(p) for p in bases), *(Path(os.path.abspath(p)) for p in args.python_base if p)]
    found = []
    for site in venv.glob("lib/python*/site-packages"):
        for pth in site.glob("*.pth"):
            for line in pth.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.startswith("/") and not inside(line, prefixes):
                    found.append(f"{pth.name}: {line}")
        for direct in site.glob("*.dist-info/direct_url.json"):
            url = urlsplit(json.loads(direct.read_text(encoding="utf-8")).get("url", ""))
            if url.scheme == "file" and not inside(unquote(url.path), prefixes):
                found.append(f"{direct.parent.name}: {url.geturl()}")
    # The interpreter underneath: uv's own or the system's, and not itself the interpreter of some environment.
    for item in sorted(venv.glob("bin/python*")):
        try:
            final = interpreter_chain(item, allowed)
        except (OSError, ValueError) as error:
            found.append(f"base interpreter: {item.name} {error}")
            continue
        if not final.exists():
            found.append(f"base interpreter: {item.name} is dangling")
        elif not inside(final, bases):
            found.append(f"base interpreter: {item.name} leads to {final}, outside {', '.join(bases) or 'any allowed place'}")
        elif (final.parent.parent / "pyvenv.cfg").is_file():
            found.append(f"base interpreter: {final} belongs to a virtual environment")
    for line in (venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(" = ")
        if key in {"home", "executable"} and not inside(value, bases):
            found.append(f"base interpreter: pyvenv.cfg {key} {value} is outside {', '.join(bases) or 'any allowed place'}")
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


def git(repo, *argv, binary=False):
    # --no-optional-locks: a check must not refresh the index of a checkout it only looks at.
    out = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *argv], capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode().strip()


def cmd_source(args):
    out = subprocess.run([args.python, "-I", "-B", "-c", (
        "import importlib.metadata as m, json, sys; d = m.distribution(sys.argv[1]); "
        "print(json.dumps({'version': d.version, 'direct': json.loads(d.read_text('direct_url.json') or '{}')}))"),
        args.package], capture_output=True, text=True)
    if out.returncode:
        print(f"{args.package} is not installed", file=sys.stderr)
        return 1
    info = json.loads(out.stdout)
    direct, bad = info["direct"], []
    url = unquote(urlsplit(direct.get("url", "")).path)
    if args.kind == "editable":
        if direct.get("dir_info", {}).get("editable") is not True:
            bad.append("not an editable install")
        if os.path.realpath(url) != os.path.realpath(args.dir):
            bad.append(f"installed from {url}, expected {args.dir}")
        head = git(args.dir, "rev-parse", "HEAD")
        if head != args.commit:
            bad.append(f"{args.dir} is at {head}, expected {args.commit}")
        if git(args.dir, "status", "--porcelain", "--untracked-files=no"):
            bad.append(f"{args.dir} has uncommitted changes")
    elif args.kind == "export":
        if os.path.realpath(url) != os.path.realpath(args.dir):
            bad.append(f"installed from {url}, expected {args.dir}")
    else:
        commit = direct.get("vcs_info", {}).get("commit_id")
        if commit != args.commit:
            bad.append(f"installed from commit {commit}, expected {args.commit}")
        if os.path.realpath(url) != os.path.realpath(args.dir):
            bad.append(f"installed from {url}, expected {args.dir}")
    for line in bad:
        print(f"{args.package}: {line}", file=sys.stderr)
    return 1 if bad else 0


def cmd_tree(args):
    whole = args.sub in {".", ""}
    names = git(args.repo, "ls-tree", "-r", "--name-only", args.commit, *([] if whole else [args.sub])).splitlines()
    below = lambda name: Path(name) if whole else Path(name).relative_to(args.sub)
    dest, bad = Path(args.dest), []
    for name in names:
        path = dest / below(name)
        want = hashlib.sha256(git(args.repo, "show", f"{args.commit}:{name}", binary=True)).hexdigest()
        if not path.is_file() or sha256(path) != want:
            bad.append(f"differs {name}")
    # What a build leaves in the tree it builds from is not part of the export.
    leftovers = lambda p: "__pycache__" in p.parts or "build" in p.relative_to(dest).parts[:1] \
        or any(part.endswith(".egg-info") for part in p.relative_to(dest).parts)
    have = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file() and not leftovers(p)}
    want_names = {below(n).as_posix() for n in names}
    bad.extend(f"extra {n}" for n in sorted(have - want_names))
    for line in bad[:20]:
        print(line, file=sys.stderr)
    return 1 if bad else 0


def cmd_client(args):
    out = subprocess.run([args.python, "-I", "-B", "-c", (
        "import importlib.metadata as m, sys; d = m.distribution(sys.argv[1]); print(d.locate_file(''))"),
        args.package], capture_output=True, text=True, check=True)
    site = Path(out.stdout.strip())
    bad = []
    for name in git(args.repo, "ls-tree", "-r", "--name-only", args.commit, args.sub).splitlines():
        if not name.endswith(".py"):
            continue
        want = hashlib.sha256(git(args.repo, "show", f"{args.commit}:{name}", binary=True)).hexdigest()
        path = site / name
        if not path.is_file() or sha256(path) != want:
            bad.append(name)
    for name in bad:
        print(f"differs {name}", file=sys.stderr)
    return 1 if bad else 0


def entries(root, names):
    for name in names:
        base = Path(root) / name
        if base.is_symlink() or base.is_file():
            yield name, base
            continue
        for path in sorted(base.rglob("*")):
            if path.is_symlink() or path.is_file():
                yield path.relative_to(root).as_posix(), path


MANIFEST_HEAD = "# sha256<TAB>path  |  link<TAB>path<TAB>target   (relative to the asset root; made from the source copy)"


def manifest_lines(root, names):
    yield MANIFEST_HEAD
    for rel, path in entries(root, names):
        yield f"link\t{rel}\t{os.readlink(path)}" if path.is_symlink() else f"{sha256(path)}\t{rel}"


def emit(lines, out):
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def cmd_make(args):
    emit(manifest_lines(args.root, args.names), args.out)
    return 0


def cmd_data_manifest(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from memory_bench.benchmarks import beam
    heads = [f"# data_version {size} {version_digest([sha256(f) for f in beam.data_files(args.data, size=size)])}"
             for size in SIZES]
    emit([*heads, *manifest_lines(args.data, SIZES)], args.out)
    return 0


def cmd_make_lock(args):
    """What `uv pip freeze` says of an environment, without the lines `--drop` matches (the packages installed from a
    pinned source), sorted, under a header that says where it came from."""
    drop = re.compile(args.drop) if args.drop else None
    lines = sorted((line for line in freeze(args.python) if not (drop and drop.match(line))), key=str.lower)
    emit([f"# {args.name}: Python {args.version}", f"# {args.note}.",
          f"# Installed with --no-deps by scripts/env-setup.sh {args.name}; `--check` demands exactly these packages.", *lines], args.out)
    return 0


def cmd_verify(args):
    root, bad, listed = Path(args.root), [], set()
    names = set()
    for line in Path(args.manifest).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if fields[0] == "link":
            _, rel, target = fields
            listed.add(rel)
            path = root / rel
            if not path.is_symlink() or os.readlink(path) != target:
                bad.append(f"link differs {rel}")
        else:
            digest, rel = fields
            listed.add(rel)
            path = root / rel
            if path.is_symlink() or not path.is_file():
                bad.append(f"missing {rel}")
            elif sha256(path) != digest:
                bad.append(f"differs {rel}")
        names.add(rel.split("/")[0])
    tops = sorted(names)
    if args.exact:
        present = {rel for rel, _ in entries(root, [n for n in tops if (root / n).exists()])}
        bad.extend(f"extra {rel}" for rel in sorted(present - listed))
    for line in bad[:20]:
        print(line, file=sys.stderr)
    if len(bad) > 20:
        print(f"... and {len(bad) - 20} more", file=sys.stderr)
    return 1 if bad else 0


def version_digest(hashes):
    encoded = json.dumps(sorted(hashes), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


SIZES = ("100K", "500K", "1M", "10M")


def cmd_data_versions(args):
    """Header lines `# data_version SIZE DIGEST`: the dataset digest memory_bench.runner records for each BEAM size."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from memory_bench.benchmarks import beam
    recorded = {}
    for line in Path(args.manifest).read_text(encoding="utf-8").splitlines():
        match = re.match(r"# data_version (\S+) ([0-9a-f]{64})$", line)
        if match:
            recorded[match.group(1)] = match.group(2)
    if args.make:
        for size in SIZES:
            files = beam.data_files(args.data, size=size)
            print(f"# data_version {size} {version_digest([sha256(f) for f in files])}")
        return 0
    bad = []
    for size, want in recorded.items():
        files = beam.data_files(args.data, size=size)
        if version_digest([sha256(f) for f in files]) != want:
            bad.append(f"dataset version differs for {size}")
    if not recorded:
        bad.append("the manifest records no dataset versions")
    for line in bad:
        print(line, file=sys.stderr)
    return 1 if bad else 0


def records(venv):
    """{canonical name: (version, {file: hash}, site-packages)}: the files below site-packages of each RECORD
    (not the dist-info itself, scripts outside it or bytecode)."""
    result = {}
    for site in Path(venv).glob("lib/python*/site-packages"):
        for info in site.glob("*.dist-info"):
            name, _, version = info.name[:-len(".dist-info")].rpartition("-")
            files = {}
            record = info / "RECORD"
            if record.is_file():
                for row in csv.reader(record.read_text(encoding="utf-8").splitlines()):
                    if len(row) == 3 and not row[0].startswith(("../", "/")) and not row[0].endswith(".pyc") \
                            and not row[0].startswith("_editable_impl_") \
                            and not row[0].startswith(info.name + "/"):
                        files[row[0]] = row[1]
            result[canon(name)] = (version, files, site)
    return result


def cmd_compare(args):
    old, new, bad = records(args.old), records(args.new), []
    for name in sorted(set(old) | set(new)):
        if name not in old or name not in new:
            bad.append(f"only in {'old' if name in old else 'new'}: {name}")
        elif old[name][0] != new[name][0]:
            bad.append(f"version {name}: {old[name][0]} / {new[name][0]}")
        elif old[name][1] != new[name][1]:
            diff = set(old[name][1].items()) ^ set(new[name][1].items())
            bad.append(f"files {name}: {len(diff) // 2 or 1} differ, e.g. {sorted(diff)[0][0]}")
        elif args.files:
            site = new[name][2]
            for rel, recorded in new[name][1].items():
                if recorded:
                    want = base64.urlsafe_b64encode(bytes.fromhex(sha256(site / rel))).rstrip(b"=").decode()
                    if recorded != f"sha256={want}":
                        bad.append(f"bytes {name}: {rel}")
                        break
    print(f"compared {len(set(old) & set(new))} distributions; {len(bad)} differences")
    for line in bad[:40]:
        print(line, file=sys.stderr)
    return 1 if bad else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="envcheck.py")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("lock"); p.add_argument("lock"); p.add_argument("python"); p.add_argument("--skip", nargs="*", default=[])
    p = sub.add_parser("links"); p.add_argument("venv"); p.add_argument("--allow", nargs="*", default=[])
    p.add_argument("--python-base", nargs="*", default=[])
    p = sub.add_parser("source"); [p.add_argument(n) for n in ("python", "package", "dir", "commit", "kind")]
    p = sub.add_parser("tree"); [p.add_argument(n) for n in ("repo", "commit", "sub", "dest")]
    p = sub.add_parser("client"); [p.add_argument(n) for n in ("python", "package", "repo", "commit", "sub")]
    p = sub.add_parser("make"); p.add_argument("root"); p.add_argument("names", nargs="+"); p.add_argument("--out")
    p = sub.add_parser("data-manifest"); p.add_argument("data"); p.add_argument("--out", required=True)
    p = sub.add_parser("make-lock"); [p.add_argument(n) for n in ("python", "name", "version")]
    p.add_argument("--note", required=True); p.add_argument("--out", required=True); p.add_argument("--drop")
    p = sub.add_parser("verify"); p.add_argument("root"); p.add_argument("manifest"); p.add_argument("--exact", action="store_true")
    p = sub.add_parser("data-versions"); p.add_argument("data"); p.add_argument("manifest"); p.add_argument("--make", action="store_true")
    p = sub.add_parser("compare"); p.add_argument("old"); p.add_argument("new"); p.add_argument("--files", action="store_true")
    args = parser.parse_args(argv)
    return globals()["cmd_" + args.command.replace("-", "_")](args)


if __name__ == "__main__":
    sys.exit(main())
