"""Which build wrote a store (docs/spec-p2-adapters.md, "版本戳"). Standard library only.

Cognee and Hindsight migrate a database in place the moment their engine opens it, and the directory of a store does
not depend on the version. So every store gets a stamp before its engine first opens it, and nothing opens a store
whose stamp is missing or names another adapter or upstream build: an old store is rebuilt, never upgraded.

The installed build comes from the package metadata and the install record that the setup script leaves beside the
interpreter (``<venv>/../install.json``); a record of another package or version says nothing about the commit."""

import importlib.metadata as metadata
import json
from pathlib import Path
import sys

NAME = ".memory-bench-store.json"
MISMATCH = "store_version_mismatch"


class StoreVersionMismatch(RuntimeError):
    pass


def install_record():
    try:
        record = json.loads((Path(sys.prefix).parent / "install.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def installed(package):
    """``{package, version, commit}`` of what this interpreter would import; None where it cannot be told."""
    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError:
        version = None
    record = install_record() or {}
    commit = record.get("commit") if version is not None and record.get("package") == package \
        and record.get("version") == version and isinstance(record.get("commit"), str) else None
    return {"package": package, "version": version, "commit": commit}


def stamp(adapter_version, upstream):
    return {"adapter_version": adapter_version, **{k: upstream.get(k) for k in ("package", "version", "commit")}}


def write(store, expected):
    path = Path(store) / NAME
    part = path.with_name(NAME + ".part")
    part.write_text(json.dumps(expected, sort_keys=True), encoding="utf-8")
    part.replace(path)


def check(store, expected, label):
    """Raise StoreVersionMismatch unless the store's stamp is exactly ``expected``. Reads one file, opens nothing."""
    try:
        found = json.loads((Path(store) / NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        found = "no stamp"
    except (OSError, ValueError):
        found = "an unreadable stamp"
    if found != expected:
        raise StoreVersionMismatch(f"{MISMATCH}: the {label} store {Path(store).name} was written by "
                                   f"{_describe(found)}, this is {_describe(expected)}; it is not opened (opening "
                                   f"would migrate it); build it again in a fresh cache")


def _describe(value):
    if not isinstance(value, dict):
        return str(value)
    return (f"adapter {value.get('adapter_version')} with {value.get('package')} {value.get('version')} "
            f"({str(value.get('commit'))[:12]})")
