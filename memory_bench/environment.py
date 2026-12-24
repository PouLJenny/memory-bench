"""Read evaluation environment metadata before the runner starts timing."""

import ast
from contextlib import redirect_stdout, suppress
import hashlib
import importlib
from importlib import machinery, metadata, util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryFile
import time
import tomllib
from urllib.parse import unquote, urlsplit

from . import paths
from .intervals import upstream_valid
from .storage import digest

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 15
MODEL_FIELDS = ("memory", "embedding", "reranker", "reader", "judge", "native_reader")
ROLE_FIELDS = ("model", "temperature", "reasoning_effort")
NOT_APPLICABLE = "not_applicable"
NOT_PUBLIC = "not_public"
UNAVAILABLE = "probe_unavailable"
COLUMNS = ("Run ID", "Framework", "Version", "Git Commit", "Storage Backend", "Memory Model", "Embedding Model",
           "Reranker Model", "Reader Model", "Judge Model", "Evaluation Date", "Native Reader Model", "Model Settings",
           "Reported Models", "Dirty", "Patches", "Notes", "Status")
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+@=-]{0,199}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
CREDENTIAL = re.compile(r"(?i)sk-[a-z0-9_-]{6,}|bearer[-_][a-z0-9_-]+")
USERINFO = re.compile(r"[^/]*:[^/]*@(?!sha256:)")  # user:password@host; an image digest is not one
WITHHELD = "withheld:credentials"  # stands in for a declared variable whose value is a connection string with credentials
UNUSABLE_DSN = "withheld:unusable-dsn"
CREDENTIAL_KEY = re.compile(r"(?i)(?:^|[\s&;?'])(?:password|passfile|sslpassword)\s*=")
PG_URI_CREDENTIALS = re.compile(r"^postgres(?:ql)?://[^/@:]*:[^/@]*@")
PG_DSN_VALUE = r"[A-Za-z0-9_.+-]+"
PG_DSN_PAIR = rf"(?:host|hostaddr|port|dbname|user|sslmode)[ \t]*=[ \t]*{PG_DSN_VALUE}"
PG_DSN_PAIRS = re.compile(rf"[ \t]*{PG_DSN_PAIR}(?:[ \t]+{PG_DSN_PAIR})*[ \t]*")
PG_DSN_URI = re.compile(rf"postgres(?:ql)?://(?:{PG_DSN_VALUE}@)?{PG_DSN_VALUE}"
                        rf"(?::[0-9]+)?(?:/{PG_DSN_VALUE})?(?:\?sslmode={PG_DSN_VALUE})?")
DECLARATION = "ENVIRONMENT_PROBE_ENV"  # the variables an adapter's probe needs, a literal at the top of its module
VARIABLE = re.compile(r"[A-Z][A-Z0-9_]*")
REASONS = {NOT_APPLICABLE, NOT_PUBLIC, UNAVAILABLE, "distribution_missing", "source_mismatch", "no_source_commit",
           "source_unreadable", "unsafe_repository", "credential_missing", "model_not_configured", "artifact_not_found", "timeout", "driver_unavailable",
           "service_unreachable", "probe_not_registered", "invalid_probe", "source_version_unreadable",
           "dsn_unusable", "dsn_has_credentials", "sslmode_unsupported",
           "record_unreadable", "record_field_missing"}
CONFIG_FIELDS = ("embedder_path", "embedder_large_path", "embedding_model", "pg0_installation_dir", "max_context_tokens",
                 "variant", "top_k", "recall_limit", "recall_max_tokens", "topic_segment", "compress", "compress_rate",
                 "offline_top_k", "offline_keep_top_n", "offline_score_threshold", "image", "min_score", "neo4j_uri", "neo4j_user",
                 "postgres_host", "postgres_port", "postgres_user", "postgres_database", "qdrant_url", "graph_memory",
                 "autodream", "context_window", "max_steps", "offline_update", "benchmark", "everos_source_dir",
                 "workers", "native", "embedding_path", "service_home")
GIT_EXCLUDES = tuple(f":(exclude,glob)**/{directory}/**"
                     for directory in ("__pycache__", ".cache", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                                       "build", "dist", ".venv"))


def _object(value):
    return value if isinstance(value, dict) else {}


def safe_label(value):
    if not isinstance(value, str) or not value:
        return None
    if SAFE.fullmatch(value) and "://" not in value and not CREDENTIAL.search(value) and not USERINFO.match(value):
        if not Path(value).is_absolute():
            return value
    return "sha256:" + hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]


def model(settings, *, dimensions=None, source="role_config"):
    """Extract the settings that may be published for a model."""
    settings = _object(settings)
    temperature = settings.get("temperature")
    if type(temperature) not in (float, int) or not math.isfinite(temperature):
        temperature = None
    name = safe_label(settings.get("model"))
    if name is None:
        return {"reason": "model_not_configured"}
    result = {"model": name, "source": source}
    if source == "role_config":
        result.update(temperature=temperature, reasoning_effort=safe_label(settings.get("reasoning_effort")))
    if type(dimensions) is int and dimensions > 0:
        result["dimensions"] = dimensions
    return result


def role_model(config, role, *, dimensions=None, parameters=None):
    settings = _object(_object(config.get("llm_roles")).get(role))
    if parameters is not None:
        settings = {**settings, **parameters(settings)}
    return model(settings, dimensions=dimensions)


def reasoning_parameters(settings):
    """Effective request settings for adapters that set temperature to one when reasoning is enabled."""
    effort = settings.get("reasoning_effort") or _object(settings.get("extra_body")).get("reasoning_effort") or "none"
    temperature = settings.get("temperature")
    return {"temperature": 1 if effort != "none" else (0 if temperature is None else temperature),
            "reasoning_effort": effort}


def local_model(path, dimensions=None, *, source="adapter_config"):
    """Use the path's identity without publishing the local absolute path."""
    path = str(Path(path).expanduser())
    from_file = None
    if dimensions is None and Path(path).is_dir():
        try:
            config = Path(path) / "1_Pooling" / "config.json"
            pool = _object(json.loads(config.read_text(encoding="utf-8")))
            from_file = pool.get("word_embedding_dimension")
            if type(from_file) is int and from_file > 0:
                dimensions = from_file * (sum(v is True for k, v in pool.items() if k.startswith("pooling_mode_")) or 1)
        except (OSError, ValueError):
            pass
    if Path(path).is_absolute():
        parts = Path(path).parts
        if "models" in parts and len(parts) - parts.index("models") == 3:
            path = "/".join(parts[-2:])
    result = model({"model": path}, dimensions=dimensions, source=source)
    if "dimensions" in result:
        result["dimensions_source"] = "model_file" if from_file else "adapter_config"
    return result


def _field(value):
    return {"reason": value}


def _version(text):
    return safe_label(text) if isinstance(text, str) and text.strip() == text else None


def _git(directory, *args, check=True):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(directory), "-c", "core.fsmonitor=false",
                           "-c", "core.attributesFile=/dev/null", *args],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=check, env={**os.environ, "LC_ALL": "C"})


def _source_version(origin, project=None):
    paths = [origin, origin.parent / "_version.py", origin.parent / "version.py"] if origin else []
    for path in paths:
        try:
            tree = ast.parse(path.read_bytes())
        except (OSError, SyntaxError, ValueError):
            continue
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            if any(isinstance(t, ast.Name) and t.id == "__version__" for t in targets):
                if isinstance(node.value, ast.Constant):
                    return _version(node.value.value), "source_literal"
    if project is not None:
        try:
            with (project / "pyproject.toml").open("rb") as data:
                return _version(tomllib.load(data).get("project", {}).get("version")), "source_project"
        except (OSError, ValueError):
            pass
    return None, None


def _origin(module, paths=()):
    """The file `import module` would run, found without importing it or a package above it. `paths` come first."""
    if not isinstance(module, str):
        return None
    top, *rest = module.split(".")
    try:
        spec = (machinery.PathFinder.find_spec(top, list(paths)) if paths else None) or util.find_spec(top)
        for part in rest:
            spec = spec and spec.submodule_search_locations and \
                machinery.PathFinder.find_spec(part, list(spec.submodule_search_locations))
        return Path(spec.origin).resolve() if spec and spec.origin and Path(spec.origin).is_file() else None
    except (ImportError, OSError, ValueError):
        return None


def _declared(module, paths):
    """The variable names in the module's `ENVIRONMENT_PROBE_ENV`, read from its source: the process that starts the
    probe does not import adapters."""
    origin = _origin(module, paths)
    try:
        for node in ast.parse(origin.read_bytes()).body if origin else ():
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == DECLARATION
                                                    for t in node.targets):
                return tuple(n for n in ast.literal_eval(node.value) if isinstance(n, str) and VARIABLE.fullmatch(n))
    except (OSError, SyntaxError, TypeError, ValueError):
        pass
    return ()


def _distribution(package, module, origin):
    """Prefer the distribution tied to the module Python would actually import."""
    path = module.replace(".", "/")
    for dist in metadata.distributions(name=package):
        try:
            direct = _object(json.loads(dist.read_text("direct_url.json") or "{}"))
            url = urlsplit(direct.get("url", ""))
        except (ValueError, TypeError, OSError):
            direct, url = {}, urlsplit("")
        editable = _object(direct.get("dir_info")).get("editable") is True
        source = (Path(unquote(url.path)).resolve() if editable and url.scheme == "file"
                  and not url.netloc and Path(url.path).is_absolute() else None)
        if origin is not None and source is not None and origin.is_relative_to(source):
            return dist, direct, source
        if origin is not None and not editable:
            if any(origin == dist.locate_file(candidate).resolve()
                   for candidate in (path + ".py", path + "/__init__.py")):
                return dist, direct, None
    return None, {}, None


def _git_info(scope, patches):
    repo = Path(_git(scope.parent, "rev-parse", "--show-toplevel").stdout.decode().strip())
    commit = _git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    if not COMMIT.fullmatch(commit):
        raise ValueError("unknown commit format")
    pathspec = scope.relative_to(repo).as_posix()
    diff = _git(repo, "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames", "--binary",
                "HEAD", "--", pathspec, *GIT_EXCLUDES).stdout
    applied = []
    tracked = set(_git(repo, "ls-files", "-z", "--", pathspec, *GIT_EXCLUDES).stdout.split(b"\0")) if patches else set()
    tracked.discard(b"")
    for patch in patches:
        summary = _git(repo, "apply", "--numstat", "-z", str(patch), check=False)
        touched = {item.partition(b"\t")[2].partition(b"\t")[2] for item in summary.stdout.split(b"\0") if item}
        if summary.returncode or not touched or not touched <= tracked:
            continue
        result = _git(repo, "apply", "--reverse", "--check", str(patch), check=False)
        if result.returncode == 0:
            applied.append({"name": patch.name, "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()})
    return {"commit": commit, "commit_source": "git", "dirty": bool(diff),
            "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None, "patches": applied,
            "patch_catalog": [patch.name for patch in patches]}


def _known(reason, default):
    """A reason an adapter gave, if it is one of the published words; never its own text."""
    return reason if isinstance(reason, str) and reason in REASONS else default


def _software(spec, publish):
    package, module = spec["package"], spec.get("module")
    if module is None and spec.get("source") in ("service", "deployment_record"):
        source = spec["source"]
        item = {"package": safe_label(package), "missing": {}}
        given = _object(spec.get("missing")) if source == "deployment_record" else {}
        why = lambda field, default: _known(given.get(field), default)
        if version := _version(spec.get("version")):
            item.update(version=version, version_source=source)
        else:
            item["missing"]["version"] = why("version", UNAVAILABLE)
        listed = spec.get("patches")
        if isinstance(listed, list):  # a record that lists its patches, even none, is complete about them
            rows = [{"name": patch} if isinstance(patch, str) else patch for patch in listed]
            patches = [{key: patch[key] for key in ("name", "sha256") if key in patch} for patch in rows
                       if isinstance(patch, dict) and isinstance(patch.get("name"), str) and SAFE.fullmatch(patch["name"])
                       and (patch.get("sha256") is None or isinstance(patch["sha256"], str)
                            and re.fullmatch(r"[0-9a-f]{64}", patch["sha256"]))]
            item.update(patches=patches, patch_catalog=[patch["name"] for patch in patches], patches_complete=True,
                        patches_source=source)
        elif "patches" in given:
            item["missing"]["patches"] = why("patches", UNAVAILABLE)
        commit = spec.get("commit")
        if isinstance(commit, str) and COMMIT.fullmatch(commit):
            item.update(commit=commit, commit_source=source)
        else:
            item["missing"]["commit"] = why("commit", "no_source_commit")
        if source == "deployment_record":
            patch_digest = spec.get("patch_digest")
            if isinstance(patch_digest, str) and re.fullmatch(r"[0-9a-f]{12}", patch_digest):
                item["patch_digest"] = patch_digest
            elif "patch_digest" in given:
                item["missing"]["patch_digest"] = why("patch_digest", UNAVAILABLE)
        publish(item)
        return
    origin = _origin(module)
    missing = {"version": "distribution_missing", "commit": "no_source_commit"}
    item = {"package": safe_label(package), "missing": missing}
    dist, direct, project = _distribution(package, module, origin) if package and module else (None, {}, None)
    if dist is None and module:
        for alternative in spec.get("alternatives", ()):
            dist, direct, project = _distribution(alternative, module, origin)
            if dist is not None:
                item["package"] = safe_label(alternative)
                break
    if spec.get("builtin"):
        missing["version"] = NOT_APPLICABLE
    elif dist is not None:
        version = _version(dist.version)
        if version:
            item.update(version=version, version_source="installed_metadata")
            missing.pop("version")
    elif origin is not None:
        missing["version"] = "source_mismatch"
    reported, source = _source_version(origin, project)
    if reported:
        item.update(reported_version=reported, reported_version_source=source)
    elif package and origin is not None:
        missing["reported_version"] = "source_version_unreadable"
    publish(item)
    if origin and (project is not None or spec.get("builtin") or
                   (dist is None and not origin.is_relative_to(Path(sys.prefix)) and "site-packages" not in origin.parts)):
        scope = origin.parent if origin.name == "__init__.py" else origin
        catalog = spec.get("patch_set")
        patches = sorted((ROOT / "third_party" / catalog).glob("*.patch")) \
            if isinstance(catalog, str) and re.fullmatch(r"[a-z0-9_-]+", catalog) else ()
        try:
            item.update(_git_info(scope, patches))
            missing.pop("commit")
        except (OSError, UnicodeError, ValueError, subprocess.SubprocessError) as error:
            refused = b"dubious ownership" in (getattr(error, "stderr", None) or b"")
            missing["commit"] = "unsafe_repository" if refused else "source_unreadable"
    elif isinstance(commit := _object(direct.get("vcs_info")).get("commit_id"), str) and COMMIT.fullmatch(commit):
        item.update(commit=commit, commit_source="installed_vcs_metadata")
        missing.pop("commit")
    publish(item)


def _installed_version(*packages):
    for package in packages:
        try:
            return _version(metadata.version(package))
        except metadata.PackageNotFoundError:
            continue
    return None


def _pg0_artifact(directory, kind, deadline):
    root = Path(directory)
    relative = "bin/postgres" if kind == "postgres" else "share/extension/vector.control"
    choices = [path for path in (root / relative, *root.glob("*/" + relative)) if path.is_file()]
    if len(choices) != 1:
        return None
    path = choices[0]
    if kind == "postgres":
        output = subprocess.check_output([str(path), "--version"], stderr=subprocess.DEVNULL,
                                         timeout=max(.01, deadline - time.monotonic()), text=True)
        match = re.search(r"\b(\d+(?:\.\d+)+)\b", output)
    else:
        match = re.search(r"^default_version\s*=\s*'([^']+)'", path.read_text(encoding="utf-8"), re.MULTILINE)
    return _version(match[1]) if match else None


def _storage(spec, deadline, variables):
    kind = spec["kind"]
    item = {"name": safe_label(spec["name"])}
    if spec.get("source") == "deployment_record":  # what the record says; the live server is not asked
        if version := _version(spec.get("version")):
            return dict(item, version=version, source="deployment_record")
        return dict(item, reason=_known(spec.get("reason"), UNAVAILABLE))
    if kind in REASONS:
        return dict(item, reason=kind)
    if kind == "sqlite":
        import sqlite3
        return dict(item, version=sqlite3.sqlite_version, source="runtime_library")
    if kind == "distribution":
        version = _installed_version(*spec["distributions"])
        return dict(item, version=version, source="installed_metadata") if version else dict(item, reason="distribution_missing")
    if kind in ("pg0_postgres", "pg0_vector"):
        try:
            version = _pg0_artifact(spec["directory"], "postgres" if kind == "pg0_postgres" else "vector", deadline)
        except (OSError, subprocess.SubprocessError):
            version = None
        return dict(item, version=version, source="installed_pg0_artifact") if version else dict(item, reason="artifact_not_found")
    from .environment_services import service_version
    version, reason = service_version(kind, spec, deadline, variables)
    return dict(item, version=_version(version), source="service") if version else dict(item, reason=reason)


def _probe_process(module, config, deadline, publish):
    adapter = importlib.import_module(module) if module else None
    hook = getattr(adapter, "environment_probe", None)
    if hook is None:
        publish("probe_status", "probe_not_registered")
        return
    spec = hook(config, deadline)
    # Nothing started from here on (git, a version program) inherits what the adapter declared.
    variables = {name: os.environ.pop(name) for name in getattr(adapter, DECLARATION, ()) if name in os.environ}
    publish("availability", spec.get("availability"))
    models = {}
    for role, value in _object(spec.get("models")).items():
        if role in MODEL_FIELDS:
            models[role] = [_model_value(v) for v in value] if isinstance(value, list) else _model_value(value)
    publish("models", models)
    publish("options", {safe_label(key): safe_label(value) if isinstance(value, str) else value
                        for key, value in _object(spec.get("options")).items() if isinstance(key, str)
                        and (isinstance(value, (str, bool)) or type(value) in (float, int) and math.isfinite(value))})
    for number, backend in enumerate(spec.get("storage", ())):
        publish(f"storage:{number}", {"name": safe_label(backend["name"]), "reason": UNAVAILABLE})
    for number, package in enumerate(spec.get("software", ())):
        _software(package, lambda item: publish(f"software:{number}", item))
    for number, backend in enumerate(spec.get("storage", ())):
        publish(f"storage:{number}", _storage(backend, deadline, variables))


def _model_value(value):
    value = _object(value)
    if value.get("reason") in REASONS:
        return _field(value["reason"])
    source = value.get("source")
    if source not in ("role_config", "adapter_config", "service"):
        source = "adapter_config"
    result = model(value, dimensions=value.get("dimensions"), source=source)
    if value.get("dimensions_source") in ("model_file", "adapter_config"):
        result["dimensions_source"] = value["dimensions_source"]
    return result


def _child(input_fd):
    protocol = sys.stdout

    def publish(key, value):
        print(json.dumps([key, value], ensure_ascii=True, allow_nan=False), file=protocol, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            with os.fdopen(input_fd, encoding="utf-8") as stream:
                data = json.load(stream)
            _probe_process(data["module"], data["config"], data["deadline"], publish)
        except Exception:
            publish("probe_status", "invalid_probe")
        else:
            publish("complete", True)


def _has_credentials(value):
    """Whether a connection string (URI or key=value list) carries a password or a way to one."""
    if PG_URI_CREDENTIALS.match(value):
        return True
    try:
        if re.match(r"[A-Za-z][A-Za-z0-9+.-]*://", value):
            url = urlsplit(value)
            return bool(url.password) or bool(CREDENTIAL_KEY.search(unquote(url.query)))
    except ValueError:
        pass  # not parseable as a URI: look at the text
    return bool(CREDENTIAL_KEY.search(value))


def _probe_environment(overrides, module):
    keys = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "LD_LIBRARY_PATH", "PYTHONPATH",
            "EVEROS_INDEX__BACKEND", "EVEROS_SOURCE_DIR")
    pythonpath = overrides.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    declared = _declared(module, [str(ROOT), *filter(None, pythonpath.split(os.pathsep))])
    keys += declared
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env.update({key: overrides[key] for key in keys if key in overrides})
    for key in declared:
        if key not in env:
            continue
        value = env[key]
        if _has_credentials(value):
            env[key] = WITHHELD  # the probe is told something was there, never what
        elif key == "MEMGPT_PG_DSN" and not (PG_DSN_PAIRS.fullmatch(value) or PG_DSN_URI.fullmatch(value)):
            env[key] = UNUSABLE_DSN
    extra = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), extra)) if extra else str(ROOT)
    env["MEMORY_BENCH_HOME"] = str(paths.DATA_ROOT)
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0", PYTHONDONTWRITEBYTECODE="1")
    return env


def _probe_output(entry, config, overrides, timeout):
    executable = entry.get("python") or sys.executable
    deadline = time.monotonic() + timeout
    selected = {k: config[k] for k in CONFIG_FIELDS if k in config and type(config[k]) in (str, int, float, bool)}
    selected.update({k: v for k, v in config.items() if type(v) in (int, float, bool) and isinstance(k, str)
                     and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", k)
                     and not re.search(r"(key|token|secret|password|credential)", k)})
    selected["llm_roles"] = {}
    for key in ("neo4j_uri", "qdrant_url"):
        if key in selected:
            url = urlsplit(selected[key]) if isinstance(selected[key], str) else None
            if url is None or url.username or url.password or url.query or url.fragment:
                selected[key] = ""  # not absent: an adapter would look at its default server in its place
    for role, settings in _object(config.get("llm_roles")).items():
        if not isinstance(settings, dict):
            continue
        effective = {k: settings[k] for k in ROLE_FIELDS if k in settings}
        effective["extra_body"] = {k: v for k, v in _object(settings.get("extra_body")).items() if k in ROLE_FIELDS}
        selected["llm_roles"][role] = effective
    payload = json.dumps({"module": entry.get("module"), "config": selected, "deadline": deadline}).encode()
    # The selected interpreter may be a wrapper that logs worker stdin. Give the probe its own input channel.
    with TemporaryFile() as data:
        data.write(payload)
        data.seek(0)
        fd = data.fileno()
        command = [executable, "-B", "-m", "memory_bench.environment", str(fd)]
        with subprocess.Popen(command, env=_probe_environment(overrides, entry.get("module")), pass_fds=(fd,),
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              start_new_session=True) as child:
            try:
                written, _ = child.communicate(timeout=max(.01, deadline - time.monotonic()))
                status = None if child.returncode == 0 else UNAVAILABLE
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                written, _ = child.communicate()
                status = "timeout"
    found = {}
    for line in written.splitlines():
        try:
            key, value = json.loads(line)
            if isinstance(key, str):
                found[key] = value
        except (ValueError, TypeError):
            continue
    return found, status or found.get("probe_status") or (None if found.get("complete") else UNAVAILABLE)


def _upstream_warnings(declared, software):
    if not upstream_valid(declared):
        return []
    package, _, version = declared["package"].partition("==")
    primary = next(iter(software), {})
    actual = primary.get("package")
    warnings = []
    normalize = lambda value: re.sub(r"[-_.]+", "-", value).lower()
    if actual and normalize(actual) != normalize(package):
        warnings.append("upstream_mismatch_package")
    if version and primary.get("version") and version != primary["version"]:
        warnings.append("upstream_mismatch_version")
    if primary.get("commit") and declared["commit"].lower() != primary["commit"]:
        warnings.append("upstream_mismatch_commit")
    patches = primary.get("patches")
    known = set(primary.get("patch_catalog", []))
    expected = set(declared.get("patches", []))
    actual_patches = {p["name"] for p in patches or []}
    # An install record lists every patch applied: any difference is one. A source tree is only checked against the
    # patches it can be told to hold.
    listed = patches is not None and primary.get("patches_complete") is True
    if "patches" in declared and (listed and actual_patches != expected if listed else (
            actual_patches - expected or (expected & known) - actual_patches
            or primary.get("dirty") is False and expected)):
        warnings.append("upstream_mismatch_patches")
    if not actual or not primary.get("commit") or (version and not primary.get("version")) \
            or ("patches" in declared and (patches is None or primary.get("dirty") and expected - known)):
        warnings.append("upstream_unverified")
    return warnings


def collect_environment(entry, config, overrides, roles, *, timeout=TIMEOUT):
    """Probe only in the selected interpreter. A partial response survives a timeout."""
    try:
        found, status = _probe_output(entry or {}, config or {}, overrides or {}, timeout)
    except (OSError, TypeError, ValueError, subprocess.SubprocessError):
        found, status = {}, UNAVAILABLE
    availability = found.get("availability")
    fallback = availability if availability in (NOT_APPLICABLE, NOT_PUBLIC) else status or UNAVAILABLE
    software = [value for key, value in found.items() if key.startswith("software:")]
    stores = [value for key, value in found.items() if key.startswith("storage:")]
    if status == "timeout":
        for store in stores:
            if store.get("reason") == UNAVAILABLE:
                store["reason"] = "timeout"
    models = _object(found.get("models"))
    for field in MODEL_FIELDS:
        models.setdefault(field, _field(fallback))
    for role in ("reader", "judge"):
        if role in roles:
            models[role] = model(roles[role])
    return {"software": software, "storage": stores, "models": models, "options": _object(found.get("options")),
            "availability": availability, "probe_status": status,
            "warnings": _upstream_warnings((entry or {}).get("upstream"), software)}


def _builtin(item):
    """Code of memory_bench itself (no version applies to it): the runs' code hashes already compare it."""
    return _object(item.get("missing")).get("version") == NOT_APPLICABLE


def _facts(snapshot):
    """Only comparable, positive observations may establish a change on resume."""
    def leaves(path, value):
        if isinstance(value, dict):
            for key, v in value.items():
                if key not in ("reason", "missing", "patch_catalog") and not key.endswith("source"):
                    yield from leaves((*path, key), v)
        elif isinstance(value, list):
            if value:
                yield path, value
        elif value is not None:
            yield path, value

    def identified(rows):
        return {r.get("name") or r.get("package") or str(i): r for i, r in enumerate(rows)}

    compared = [{k: v for k, v in item.items() if k not in ("commit", "dirty", "diff_sha256", "patches")}
                if _builtin(item) else item for item in snapshot.get("software", [])]
    software, storage = identified(compared), identified(snapshot.get("storage", []))
    return dict(leaves((), {"software": software, "packages": sorted(software) if not snapshot.get("probe_status") else [],
                            "storage": storage, "backends": sorted(storage) if not snapshot.get("probe_status") else [],
                            "models": snapshot.get("models", {}), "options": snapshot.get("options", {})}))


def record_launch(previous, snapshot, *, resumed):
    previous = _object(previous)
    if previous.get("schema") != 1:
        previous = {}
    recorded = snapshots({"environment": previous})
    launches = [*recorded, snapshot]
    current = _facts(snapshot)
    mixed = previous.get("mixed", False) or any(
        any(current[key] != before[key] for key in current.keys() & before.keys())
        for before in map(_facts, launches[:-1]))
    return {"schema": 1, "launches": launches, "mixed": mixed,
            "prior_unrecorded": previous.get("prior_unrecorded", False) or (resumed and not recorded)}


def snapshot_ok(snapshot):
    """Whether one recorded launch has the shape every reader of it relies on. The group of a run and its row of the
    environment table both ask this, so a snapshot one cannot read is never trusted by the other."""
    def rows(value, fields):
        return isinstance(value, list) and all(
            isinstance(row, dict) and all(check(row[key]) for key, check in fields.items() if key in row)
            for row in value)

    text = lambda value: value is None or isinstance(value, str)
    names = lambda value: isinstance(value, list) and all(isinstance(row, dict) and isinstance(row.get("name"), str)
                                                          for row in value)
    reasons = lambda value: isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items())
    try:
        return (isinstance(snapshot, dict) and rows(snapshot.get("software"), {
                    "package": text, "version": text, "commit": text, "reported_version": text,
                    "reported_version_source": text, "version_source": text, "missing": reasons,
                    "patches": names, "patch_catalog": lambda v: v is None or (
                        isinstance(v, list) and all(isinstance(n, str) for n in v))})
                and rows(snapshot.get("storage"), {"name": lambda v: isinstance(v, str) or v is None,
                                                   "version": text, "reason": text, "source": text})
                and isinstance(snapshot.get("models"), dict) and isinstance(snapshot.get("options"), dict)
                and all(isinstance(v, (dict, list)) and all(
                    isinstance(row, dict) and text(row.get("reason")) and text(row.get("model"))
                    for row in (v if isinstance(v, list) else [v])) for v in snapshot["models"].values())
                and text(snapshot.get("probe_status")) and text(snapshot.get("availability"))
                and isinstance(snapshot.get("warnings", []), list)
                and all(isinstance(w, str) for w in snapshot.get("warnings", [])))
    except (AttributeError, TypeError):
        return False


def snapshots(manifest):
    env = _object(manifest.get("environment"))
    launches = env.get("launches")
    if env.get("schema") != 1 or not isinstance(launches, list):
        return []
    for item in launches:
        if not isinstance(item, dict) or any(not isinstance(item.get(key), dict) for key in ("models", "options")):
            return []
        for field in ("software", "storage"):
            if not isinstance(item.get(field), list) or any(not isinstance(row, dict) for row in item[field]):
                return []
    return launches


def group_environment(manifest):
    """Comparable evidence for a group, or None for an incomplete, mixed or damaged environment."""
    try:
        return _fingerprint(manifest)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _fingerprint(manifest):
    env = _object(manifest.get("environment"))
    reported = snapshots(manifest)
    if env.get("mixed") or env.get("prior_unrecorded") or not reported:
        return None
    fingerprints = []
    for snapshot in reported:
        if not snapshot_ok(snapshot):
            return None
        software = snapshot.get("software", [])
        if snapshot.get("probe_status") or not software and snapshot.get("availability") not in (NOT_PUBLIC, NOT_APPLICABLE):
            return None
        if any(not (item.get("version") or item.get("commit") or _builtin(item)) for item in software):
            return None
        if any(not item.get("version") and item.get("reason") not in (NOT_APPLICABLE, NOT_PUBLIC)
               for item in snapshot["storage"]):
            return None
        fingerprints.append(digest(sorted(_facts(snapshot).items())))
    return fingerprints[0] if len(set(fingerprints)) == 1 else None


if __name__ == "__main__":
    _child(int(sys.argv[1]))
