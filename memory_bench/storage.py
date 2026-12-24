"""Durable checkpoints, content-addressed ingest receipts, and an advisory run lock."""

from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def run_lock(cache_dir):
    directory = Path(cache_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run lock is held: {directory / 'run.lock'}") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    # Never unlink: waiters must continue locking the same inode.


def receipt_path(cache_dir, method_identity, history):
    key = digest([*method_identity, digest(history.to_dict())])
    return Path(cache_dir).expanduser() / "ingest" / f"{key}.json"


def ingest_cached(method, history, cache_dir, *, method_identity=None, measure=None, guard=None):
    """Ingest or restore a history. `measure(cached)` may return a context manager yielding an object
    whose `timing`/`usage` are set on exit; they are kept next to new receipts (never inside them,
    so `restore` always receives the method's own receipt). `guard` is the trace: when a request of the build was
    refused because its detail could not be written, the memory is incomplete and must not get a receipt. A memory
    whose requests were all sent is complete and keeps it, whatever else failed to be written: building it again
    would cost the user the same money twice."""
    refused = guard.refused if guard is not None else 0

    def refuse():
        if guard is not None and guard.refused > refused:
            guard.check_written()
            raise RuntimeError("Requests of this build were refused; its memory is incomplete")

    if method_identity is None:
        method_identity = (method.name, digest(getattr(method, "config", {})))
    path = receipt_path(cache_dir, method_identity, history)
    sidecar = path.with_name(f"{path.stem}.telemetry.json")
    cached = path.is_file()
    result = {"cached": cached}
    original = None
    if cached:
        try:
            original = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # receipts written before P3 have no telemetry
        if not isinstance(original, dict):
            original = None
    context = measure(cached) if measure is not None else nullcontext()
    with context as measured:
        if cached:
            if measured is not None:
                measured.original = original
            receipt = json.loads(path.read_text(encoding="utf-8"))
            method.restore(history, receipt)
        else:
            receipt = method.ingest(history)
            if not isinstance(receipt, dict):
                raise TypeError("ingest must return a JSON object")
            refuse()
            atomic_json(path, receipt)
    if not cached:
        try:
            refuse()  # work that went on in the background after the method had returned
        except BaseException:
            path.unlink(missing_ok=True)
            _sync_directory(path.parent)
            raise
    if measured is not None:
        result.update(timing=measured.timing, usage=measured.usage)
        detail = getattr(measured, "detail", None)
        if detail is not None:
            result.update(detail.as_dict())
    if cached:
        if original is not None:
            result.update({f"original_{k}": original[k] for k in ("timing", "usage") if k in original})
            result["cold_build"] = original
    elif measured is not None:
        # `build` names the run and trace stage of this build, for runs that will restore it.
        atomic_json(sidecar, {**{k: v for k, v in result.items() if k != "cached"}, **(getattr(measured, "build", None) or {})})
    return result


class Checkpoint:
    def __init__(self, path, key="question_id"):
        self.path = Path(path)
        self.key = key
        self.rows = {}
        if not self.path.exists():
            atomic_text(self.path, "")
        data = self.path.read_bytes()
        lines = data.splitlines(keepends=True)
        valid_bytes = 0
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                # An interrupted final append may leave an unfinished record.
                if index != len(lines) - 1 or line.endswith(b"\n"):
                    raise ValueError(f"Corrupt checkpoint: {self.path}, line {index + 1}")
                atomic_text(self.path, data[:valid_bytes].decode("utf-8"))
                break
            qid = row[self.key]
            if qid in self.rows:
                raise ValueError(f"Duplicate question in checkpoint: {qid}")
            self.rows[qid] = row
            valid_bytes += len(line)
        if data and lines and not lines[-1].endswith(b"\n") and valid_bytes == len(data):
            atomic_text(self.path, data.decode("utf-8") + "\n")

    def put(self, row):
        qid = row[self.key]
        encoded = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        if qid in self.rows:
            updated = {**self.rows, qid: row}
            atomic_text(self.path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                                           for r in updated.values()))
            self.rows = updated
        else:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            self.rows[qid] = row

    def get(self, qid):
        return self.rows.get(qid)


def data_identity(hashes):
    """What a run's data was, apart from where it lay: the sha256 of each file by its name below the files' common
    directory, so the same data in another directory is the same data. Anything but a mapping is returned as is."""
    if not isinstance(hashes, dict) or not hashes:
        return hashes
    root = os.path.commonpath([os.path.dirname(path) for path in hashes])
    return {os.path.relpath(path, root): sha for path, sha in hashes.items()}
