"""Check the MIRIX adapter against the real service started by scripts/mirix-service.sh (Postgres).

No real model is called: a loopback stand-in model (tests/mirix_upstream_probe.py's) answers every
chat request, embeddings are the real local bge-small. The service home (default
<data root>/mirix) is only read for service.json and api-key, which are never printed.
At the end the check deletes the memories of exactly the users this run built (unless --keep): the users the
adapter's build registry ($MB_MIRIX_HOME/builds) assigns to this run's store and start time.
Each invocation has a new directory under WORK for logs, cleanup state and, in runner mode, its own cache.

  python -I scripts/mirix_service_check.py method WORK OUT.json     # with MIRIX's venv (<data root>/mirix/venv)
      the adapter itself: write, settle, recall, native answer, restore after a restart, isolation, a new
      user per cold build, cleanup after a failed build, detected changes, failures vs. counted mistakes
  python scripts/mirix_service_check.py runner WORK OUT.json        # with memory-bench's venv
      the whole runner on small LoCoMo, LongMemEval and BEAM histories, then trace-check and export

For an explicit method resume, set MB_MIRIX_CHECK_FROM to restore or after and pass the prior run directory as WORK.
Exit codes: 0 passed, 1 failed, 3 no service.
"""

import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "tests"))
from memory_bench import method_paths  # noqa: E402
SERVICE_HOME = Path(os.environ.get("MB_MIRIX_HOME") or method_paths.home("mirix")).expanduser().resolve()
KEY_ENV = "MB_MIRIX_CHECK_KEY"
MIRIX_PYTHON = str(method_paths.python("mirix"))
TYPES = ("episodic", "semantic", "procedural", "resource", "knowledge_vault", "core")


def skip(reason):
    print(f"SKIP: {reason}")
    raise SystemExit(3)


def service():
    try:
        info = json.loads((SERVICE_HOME / "service.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        skip(f"no service.json in {SERVICE_HOME}; run scripts/mirix-service.sh up")
    from urllib.request import urlopen
    try:
        with urlopen(info["api_url"] + "/health", timeout=5) as response:
            if response.status != 200:
                skip(f"MIRIX API at {info['api_url']} is not healthy")
    except OSError as error:
        skip(f"MIRIX API at {info['api_url']} unreachable: {type(error).__name__}")
    return info


# --------------------------------------------------------------------------- stand-in model
AGENTS = (("Meta Memory Manager", "meta"), ("Episodic Memory", "episodic"), ("Semantic Memory", "semantic"),
          ("Core Memory", "core"), ("Resource Memory", "resource"), ("Knowledge Vault", "knowledge_vault"),
          ("Procedural Memory", "procedural"))


def agent_of(body):
    """Which MIRIX agent sent a request: the agent named first in its system prompt (the semantic prompt also
    names the others); a forced update_topic call is topic extraction, search_memory tools the TaskAgent."""
    import mirix_upstream_probe as probe

    choice = body.get("tool_choice")
    if isinstance(choice, dict) and choice.get("function", {}).get("name", "").startswith("update_topic"):
        return "topic_extraction"
    tools = [t["function"]["name"] for t in body.get("tools") or []]
    if "search_memory" in tools:
        return "task_agent"
    system = probe._identity(body).replace("*", "")
    found = sorted((system.find(key), name) for key, name in AGENTS if key in system)
    return found[0][1] if found else "other:" + system[:48].replace("\n", " ")


def reply(body, mistake):
    """The probe's model; with ``mistake`` the meta agent first asks for an unknown memory type, then corrects."""
    import mirix_upstream_probe as probe

    tools = {t["function"]["name"]: t["function"] for t in body.get("tools") or []}
    if mistake and "trigger_memory_update" in tools and not isinstance(body.get("tool_choice"), dict):
        triggers = sum(1 for m in body.get("messages") or [] if m.get("role") == "assistant"
                       for c in (m.get("tool_calls") or []) if c["function"]["name"] == "trigger_memory_update")
        if triggers < 2:
            arguments = probe._fill(tools["trigger_memory_update"]["parameters"], "trigger_memory_update",
                                    probe._last_user_text(body))
            if triggers == 0:
                arguments["memory_types"] = ["no_such_memory_type"]
            call = {"id": f"call_{time.monotonic_ns()}", "type": "function",
                    "function": {"name": "trigger_memory_update", "arguments": json.dumps(arguments)}}
            return {"id": "check", "object": "chat.completion", "created": 0, "model": body.get("model"),
                    "choices": [{"index": 0, "finish_reason": "tool_calls",
                                 "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
    return probe.fake_completion(body)


class Model:
    """Stands in for the runner's counting proxy (/u/<role>/chat/completions) or, in runner mode, for the
    providers behind it (/v1/chat/completions; reader and judge answer as tests/fixtures/datasets.py's)."""

    def __init__(self, dataset=None):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.requests, self.lock = [], threading.Lock()
        self.gold_seen = []  # roles of requests that carried the probe questions' gold marker
        self.fail_agent, self.mistake, self.dataset = None, False, dataset
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, answer = model.answer(self.path, body, self.headers.get("Authorization"))
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, path, body, authorization):
        import mirix_upstream_probe as probe

        role = path.split("/")[2] if path.startswith("/u/") else body.get("model", "").removeprefix("check-")
        if probe.GOLD_MARKER in json.dumps(body) and role != "judge":
            with self.lock:
                self.gold_seen.append(role)
        agent = agent_of(body) if body.get("tools") or role == "memory" else role
        called = None
        failing = self.fail_agent is not None and agent == self.fail_agent
        if failing:
            status, answer = 500, {"error": {"message": "check failure"}}
        elif self.dataset is not None and not body.get("tools") and role in ("reader", "judge"):
            from tests.telemetry_support import tolerant_judge

            text = (self.dataset.reader if role == "reader" else tolerant_judge(self.dataset))(body["messages"])
            status, answer = 200, {"id": "check", "object": "chat.completion", "created": 0, "model": body["model"],
                                   "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant", "content": text}}],
                                   "usage": {"prompt_tokens": 30, "completion_tokens": 3, "total_tokens": 33}}
        else:
            status, answer = 200, reply(body, self.mistake and agent == "meta")
            calls = answer["choices"][0]["message"].get("tool_calls") or []
            called = calls[0]["function"]["name"] if calls else None
        with self.lock:
            self.requests.append({"role": role, "agent": agent, "tool": called, "status": status,
                                  "key_ok": authorization == f"Bearer {os.environ[KEY_ENV]}",
                                  "model": body.get("model")})
        return status, answer

    def url(self, role):
        return f"http://127.0.0.1:{self.server.server_address[1]}/u/{role}"

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def mark(self):
        with self.lock:
            return len(self.requests)

    def since(self, mark):
        with self.lock:
            return list(self.requests[mark:])


# --------------------------------------------------------------------------- method mode
class Api:
    """Direct calls to the service, for checks and for changing memories behind the adapter's back."""

    def __init__(self, info):
        import httpx

        key = (SERVICE_HOME / "api-key").read_text(encoding="utf-8").strip()
        self.http = httpx.Client(base_url=info["api_url"], headers={"X-API-Key": key}, trust_env=False, timeout=60)

    def components(self, user, limit=1000):
        response = self.http.get("/memory/components", params={"user_id": user, "limit": limit})
        response.raise_for_status()
        return response.json()["memories"]

    def counts(self, user):
        return {kind: int((self.components(user, 1).get(kind) or {}).get("total_count") or 0) for kind in TYPES}

    def first(self, user, kind):
        items = (self.components(user).get(kind) or {}).get("items") or []
        return items[0] if items else None

    def edit_semantic(self, user):
        # PATCH /memory/episodic/{id} fails upstream at df4dacd (update_event() got an unexpected keyword 'user')
        item = self.first(user, "semantic")
        self.http.patch(f"/memory/semantic/{item['id']}", params={"user_id": user},
                        json={"summary": "changed behind the adapter's back"}).raise_for_status()

    def delete(self, user, kind, item_id):
        self.http.delete(f"/memory/{kind}/{item_id}", params={"user_id": user}).raise_for_status()

    def wipe(self, user):
        response = self.http.delete(f"/users/{user}/memories")
        if response.status_code == 404 and self.http.get(f"/users/{user}").status_code == 404:
            return False
        response.raise_for_status()
        return True

    def time_samples(self, user):
        memories = self.components(user, 2)
        return {kind: {field: (memories[kind]["items"][0].get(field)) for field in ("created_at", "updated_at",
                                                                                      "occurred_at")}
                for kind in TYPES if kind != "core" and (memories.get(kind) or {}).get("items")}


def make_method(work, model, store="stores", **extra):
    from memory_bench.methods import mirix

    roles = {role: {"model": f"check-{role}-model", "base_url": model.url(role), "api_key_env": KEY_ENV,
                    "temperature": 0} for role in ("memory", "reader")}
    return mirix.create({"store_root": str(work / store), "llm_roles": roles, "service_home": str(SERVICE_HOME),
                         "quiet_seconds": 1.0, **extra})


def histories():
    import mirix_upstream_probe as probe
    from memory_bench.neutral import neutral_history, rebuild_history
    from memory_bench.types import History, Message, Session

    locomo, lme = probe.histories()
    beam = rebuild_history(neutral_history(History("check-beam", "beam", [
        Session("check-beam-0", "May-07-2023", [
            Message("b0", "check-beam-0", "user", "user", "The lighthouse lantern has two panes.", None),
            Message("b1", "check-beam-0", "assistant", "assistant", "I'll remember the lighthouse.", None)]),
        Session("check-beam-1", None, [
            Message("b2", "check-beam-1", "user", "user", "Mara wrote a note on the parcel.", None)])])))
    return {"locomo": locomo, "longmemeval": lme, "beam": beam}


def renamed(history, name):
    from dataclasses import replace

    return replace(history, id=name)


def record_users(work, *users):
    path = work / "users.json"
    known = json.loads(path.read_text()) if path.exists() else []
    known += [u for u in users if u and u not in known]
    path.write_text(json.dumps(known))


def counting_adds(method, model, out):
    add = method.backend.add

    def counted(user_id, text, occurred_at):
        mark = model.mark()
        result = add(user_id, text, occurred_at)
        sent = model.since(mark)
        out.append({"requests": len(sent), "by_agent": [f"{r['agent']}:{r['tool']}" for r in sent]})
        return result

    method.backend.add = counted


def expect_error(fn, *needles):
    try:
        fn()
    except Exception as error:  # noqa: BLE001  (any failure counts; its text must say why)
        text = str(error)
        return all(n in text for n in needles), text[:300]
    return False, "no error"


def phase_build(work, info):
    api, model, out = Api(info), Model(), {"checks": {}}
    checks = out["checks"]
    method = make_method(work, model)
    adds = []
    counting_adds(method, model, adds)
    receipts = {}
    for name, history in histories().items():
        start = len(adds)
        receipts[name] = method.ingest(history)
        record_users(work, receipts[name]["user_id"])
        out.setdefault("adds", {})[name] = adds[start:]
    out["time_samples"] = {name: api.time_samples(r["user_id"]) for name, r in receipts.items()}
    import mirix_upstream_probe as probe

    # recall and native answer, isolation between histories
    hs = histories()
    for name, history in hs.items():
        mark = model.mark()
        evidence = method.recall(probe.question(history, "What is the name of the cat?"))
        recall_sent = model.since(mark)
        own = {str(i["id"]) for kind in TYPES if kind != "core"
               for i in (api.components(receipts[name]["user_id"]).get(kind) or {}).get("items") or []}
        ids = {item["id"] for item in evidence.items if "id" in item}
        checks[f"recall_{name}_has_items"] = bool(evidence.items)
        checks[f"recall_{name}_only_own_memories"] = ids <= own
        mark = model.mark()
        answer = method.native_answer(probe.question(history, "What is the name of the cat?", as_of="2023/06/01"))
        native_sent = model.since(mark)
        checks[f"native_{name}_answered"] = bool(answer)
        # exactly what MIRIX sends: one topic extraction for recall; the same plus the TaskAgent's two reader calls
        checks[f"recall_{name}_exact_requests"] = [r["role"] for r in recall_sent] == ["memory"]
        checks[f"native_{name}_exact_requests"] = [r["role"] for r in native_sent] == ["memory", "reader", "reader"]
        out.setdefault("questions", {})[name] = {
            "recall_requests": [f"{r['role']}:{r['agent']}" for r in recall_sent],
            "native_requests": [f"{r['role']}:{r['agent']}:{r['tool']}" for r in native_sent],
            "recall_items": len(evidence.items),
            "sources": sorted({item["sources"]["reason"] for item in evidence.items})}

    # a cold build of the same history gets a new user and leaves the old one alone
    lme = hs["longmemeval"]
    old = receipts["longmemeval"]["user_id"]
    before = api.components(old)
    again = method.ingest(lme)
    record_users(work, again["user_id"])
    checks["cold_build_new_user"] = again["user_id"] != old
    checks["cold_build_old_user_untouched"] = api.components(old) == before
    receipts["longmemeval_again"] = again

    # model mistakes are counted, the build goes on
    model.mistake = True
    mistaken = method.ingest(renamed(lme, "check-mistake"))
    model.mistake = False
    record_users(work, mistaken["user_id"])
    out["mistake_receipt"] = {k: mistaken[k] for k in ("failed_tool_calls", "unwritten_agents", "counts")}
    checks["mistake_counted_build_goes_on"] = mistaken["failed_tool_calls"] > receipts["longmemeval"]["failed_tool_calls"]

    # a 500 from one memory agent fails the build and leaves no receipt; the next build removes what it left
    failing = renamed(lme, "check-fail")
    request_start = model.mark()
    model.fail_agent = "episodic"
    passed, message = expect_error(lambda: method.ingest(failing), "failed")
    model.fail_agent = None
    building = work / "stores" / "check-fail" / "building.json"
    left = json.loads(building.read_text())["user_id"] if building.exists() else None
    record_users(work, left)
    checks["episodic_request_returned_500"] = any(
        request["agent"] == "episodic" and request["status"] == 500 for request in model.since(request_start))
    checks["model_500_fails_build"] = passed and left is not None and checks["episodic_request_returned_500"]
    out["model_500_message"] = message
    left_counts = api.counts(left) if left else None
    rebuilt = method.ingest(failing)
    record_users(work, rebuilt["user_id"])
    checks["leftover_user_cleaned"] = left is not None and sum(api.counts(left).values()) == 0
    checks["leftover_user_had_memories"] = bool(left_counts) and sum(left_counts.values()) > 0
    checks["rebuild_is_new_user"] = rebuilt["user_id"] != left
    receipts["fail_rebuilt"] = rebuilt

    # histories that later phases change behind the adapter's back
    for name in ("check-edit", "check-close", "check-native"):
        receipts[name] = method.ingest(renamed(lme, name))
        record_users(work, receipts[name]["user_id"])
    method.close()
    normal = [a for name in ("locomo", "longmemeval", "beam") for a in out["adds"][name]]
    checks["normal_adds_send_nine_requests"] = bool(normal) and all(a["requests"] == 9 for a in normal)
    checks["gold_marker_never_sent"] = not model.gold_seen
    out["receipts"] = receipts
    out["keys_ok"] = all(r["key_ok"] for r in model.requests)
    out["models_ok"] = all(r["model"] == f"check-{r['role']}-model" for r in model.requests)
    (work / "receipts.json").write_text(json.dumps(receipts))
    return out


def phase_restore(work, info):
    import mirix_upstream_probe as probe

    api, model, out = Api(info), Model(), {"checks": {}}
    checks = out["checks"]
    receipts = json.loads((work / "receipts.json").read_text())
    hs = histories()
    by_receipt = {**{n: hs[n] for n in ("locomo", "longmemeval", "beam")}, "longmemeval_again": hs["longmemeval"],
                  "fail_rebuilt": renamed(hs["longmemeval"], "check-fail")}
    method = make_method(work, model)
    mark = model.mark()
    for name, history in by_receipt.items():
        method.restore(history, receipts[name])
    checks["restore_after_restart"] = True
    checks["restore_sends_no_model_request"] = not model.since(mark)
    checks["restore_then_recall"] = bool(method.recall(probe.question(hs["locomo"], "Where did Caroline move?")).items)

    # changed content is found at restore
    edit = renamed(hs["longmemeval"], "check-edit")
    api.edit_semantic(receipts["check-edit"]["user_id"])
    checks["restore_finds_edited_memory"], out["edit_message"] = expect_error(
        lambda: method.restore(edit, receipts["check-edit"]), "semantic content differs")

    # a count change during a native answer fails that question (and the later ones)
    native = renamed(hs["longmemeval"], "check-native")
    method.restore(native, receipts["check-native"])
    user = receipts["check-native"]["user_id"]
    api.delete(user, "semantic", api.first(user, "semantic")["id"])
    ask = probe.question(native, "What is the name of the cat?")
    checks["native_fails_on_changed_count"], out["native_message"] = expect_error(
        lambda: method.native_answer(ask), "changed")
    checks["native_later_question_fails_too"] = expect_error(lambda: method.native_answer(ask), "changed")[0]

    # a change while the run holds a history is found at close and marked
    close = renamed(hs["longmemeval"], "check-close")
    method.restore(close, receipts["check-close"])
    user = receipts["check-close"]["user_id"]
    api.edit_semantic(user)
    checks["close_finds_change"], out["close_message"] = expect_error(method.close, "changed")
    checks["close_marker_in_service_home"] = (SERVICE_HOME / "changed" / f"{user}.json").exists()
    checks["gold_marker_never_sent"] = not model.gold_seen
    out["keys_ok"] = all(r["key_ok"] for r in model.requests)
    out["models_ok"] = all(r["model"] == f"check-{r['role']}-model" for r in model.requests)
    return out


def phase_after(work, info):
    """A later run with another cache_dir meets the marks of the earlier ones."""
    model, out = Model(), {"checks": {}}
    receipts = json.loads((work / "receipts.json").read_text())
    hs = histories()
    method = make_method(work, model, store="other-cache")
    checks = out["checks"]
    checks["marker_fails_restore_from_other_cache"], out["after_close_message"] = expect_error(
        lambda: method.restore(renamed(hs["longmemeval"], "check-close"), receipts["check-close"]), "changed")
    checks["native_marker_fails_restore"] = expect_error(
        lambda: method.restore(renamed(hs["longmemeval"], "check-native"), receipts["check-native"]), "changed")[0]
    method.restore(hs["locomo"], receipts["locomo"])
    checks["untouched_history_restores_from_other_cache"] = True
    method.close()
    return out


def users_built_since(service_home, work, since):
    """The users the adapter's build registry has as built (complete or not) into a store under ``work`` from
    ``since`` (epoch seconds) on: what one run of this check built, and nothing else."""
    work = Path(work).resolve()
    users = []
    for path in sorted((Path(service_home) / "builds").glob("*.json")):
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        root = Path(str(entry.get("store_root") or "/nonexistent")).resolve()
        user_id, started = entry.get("user_id"), entry.get("started")
        if (user_id == path.stem and user_id.startswith("mb-") and isinstance(started, (float, int))
                and (root == work or work in root.parents) and started >= since):
            users.append(user_id)
    return sorted(users)


def start_run(work, mode):
    run = Path(tempfile.mkdtemp(prefix="run-", dir=work))
    store = run / "cache" / "stores" / "mirix" if mode == "runner" else run
    existing = sorted(path.stem for path in (SERVICE_HOME / "builds").glob("*.json"))
    (run / "run.json").write_text(json.dumps({"store": str(store), "started": time.time(),
                                             "existing": existing, "service_home": str(SERVICE_HOME)}))
    return run


def run_users(work):
    run = json.loads((work / "run.json").read_text())
    if run["service_home"] != str(SERVICE_HOME):
        raise ValueError("MIRIX check run belongs to another service home")
    return sorted(set(users_built_since(SERVICE_HOME, run["store"], run["started"])) - set(run["existing"]))


def clean_ok(result):
    return result.get("cleaned_all") is True and result.get("registry_has_every_recorded_user") is True


def deleted(api, user):
    """Whether the service confirms that nothing of ``user`` is left; any doubt is a no."""
    try:
        if api.wipe(user) is False:
            return True
        try:
            return not sum(api.counts(user).values())
        except Exception as error:  # a 404 counts only if the user itself is then 404 too
            if getattr(getattr(error, "response", None), "status_code", None) != 404:
                raise
            return api.http.get(f"/users/{user}").status_code == 404
    except Exception as error:
        print(f"cleanup of {user} not confirmed: {type(error).__name__}", file=sys.stderr)
        return False


def cleanup(work, info):
    api = Api(info)
    users = run_users(work)
    recorded = json.loads((work / "users.json").read_text()) if (work / "users.json").exists() else []
    registered = set(recorded) <= set(users)
    cleaned = 0
    if registered:
        for user in users:
            if not deleted(api, user):
                continue
            (SERVICE_HOME / "changed" / f"{user}.json").unlink(missing_ok=True)
            (SERVICE_HOME / "builds" / f"{user}.json").unlink(missing_ok=True)
            cleaned += 1
    return {"cleaned_users": cleaned, "cleaned_all": registered and cleaned == len(users),
            "registry_has_every_recorded_user": registered}


def output_secrets():
    try:
        service_key = (SERVICE_HOME / "api-key").read_text(encoding="utf-8").strip()
    except OSError:
        service_key = None
    return service_key, os.environ.get(KEY_ENV)


def redact(text):
    import mirix_upstream_probe as probe

    return probe.redact(text, output_secrets())


def write_result(output, result):
    import mirix_upstream_probe as probe

    secrets = output_secrets()

    def scrub(value):
        if isinstance(value, dict):
            return {probe.redact(str(k), secrets): scrub(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [scrub(v) for v in value]
        if isinstance(value, str):
            return probe.redact(value, secrets)
        return value

    output.write_text(json.dumps(scrub(result), indent=1, default=str))


def run_method(work, output, keep):
    info = service()
    result = {"run_dir": str(work), "checks": {}}
    phases = ("build", "restore", "after")
    start = os.environ.get("MB_MIRIX_CHECK_FROM", "build")
    for name in phases:
        target = work / f"{name}.json"
        if phases.index(name) < phases.index(start):
            part = json.loads(target.read_text())
            result["checks"].update({f"{name}.{k}": v for k, v in part.pop("checks").items()})
            result[name] = part
            continue
        process = subprocess.run([sys.executable, "-I", __file__, "_phase", name, str(work), str(target)],
                                 capture_output=True, text=True, timeout=1500)
        log = redact(process.stdout + process.stderr)
        (work / f"{name}.log").write_text(log)
        if process.returncode != 0:
            print(f"phase {name} failed with exit {process.returncode}; log in {work / (name + '.log')}")
            print(log[-4000:])
            result.update(status="failed", failed_phase=name, phase_exit=process.returncode)
            if not keep:
                result["cleanup"] = cleanup(work, info)
            write_result(output, result)
            return 1
        part = json.loads(target.read_text())
        result["checks"].update({f"{name}.{k}": v for k, v in part.pop("checks").items()})
        result[name] = part
    if not keep:
        result["cleanup"] = cleanup(work, info)
    models = all(result[name].get(flag) is True for name in ("build", "restore") for flag in ("keys_ok", "models_ok"))
    held = all(result["checks"].values()) and models and (keep or clean_ok(result["cleanup"]))
    result["status"] = "ok" if held else "failed"
    write_result(output, result)
    print(json.dumps({"status": result["status"], "failed": [k for k, v in result["checks"].items() if not v]}))
    return 0 if held else 1


# --------------------------------------------------------------------------- runner mode
def run_runner(work, output, keep):
    from tests.fixtures.datasets import make_multisession_dataset

    service()
    os.environ[KEY_ENV] = "check-key-not-a-secret"
    result, cache = {"runs": {}, "run_dir": str(work)}, work / "cache"  # a receipt of an earlier check builds nothing
    for benchmark in ("locomo", "longmemeval", "beam"):
        dataset = make_multisession_dataset((work / "data" / benchmark), benchmark)
        model = Model(dataset)
        roles = {role: {"model": f"check-{role}", "base_url": model.base_url, "api_key_env": KEY_ENV, "temperature": 0}
                 for role in ("reader", "judge", "memory")}
        roles_file = work / f"roles-{benchmark}.json"
        roles_file.write_text(json.dumps(roles))
        out = work / "runs" / benchmark
        command = [sys.executable, "-m", "memory_bench", "run", "--benchmark", benchmark, "--method", "mirix",
                   "--method_config", json.dumps({"quiet_seconds": 1.0, "service_home": str(SERVICE_HOME)}), "--llm_config", str(roles_file),
                   "--data", str(dataset.path), "--out", str(out), "--limit", "2", "--cache_dir", str(cache)]
        started = time.monotonic()
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=1500)
        (work / f"run-{benchmark}.log").write_text(redact(process.stdout + process.stderr))
        run = {"exit": process.returncode, "seconds": round(time.monotonic() - started, 1),
               "provider_requests": {}}
        for request in model.requests:
            run["provider_requests"][request["role"]] = run["provider_requests"].get(request["role"], 0) + 1
        check = subprocess.run([sys.executable, "-m", "memory_bench", "trace-check", str(out), "--json"], cwd=ROOT,
                               capture_output=True, text=True, timeout=600)
        run["trace_check_exit"] = check.returncode
        try:
            report = json.loads(check.stdout.strip().splitlines()[-1])
            run["trace_check_ok"] = report.get("ok")
            run["trace_check_errors"] = report.get("errors", [])[:5]
        except (ValueError, IndexError):
            run["trace_check_ok"], run["trace_check_output"] = None, redact(check.stdout + check.stderr)[-1500:]
        exported = work / "export" / benchmark
        export = subprocess.run([sys.executable, "-m", "memory_bench", "export", str(out), "--out", str(exported),
                                 "--data", f"{benchmark}={dataset.path}"], cwd=ROOT, capture_output=True, text=True,
                                timeout=600)
        run["export_exit"] = export.returncode
        if export.returncode != 0:
            run["export_output"] = redact(export.stdout + export.stderr)[-1500:]
        else:
            run.update(summarize_export(exported))
        result["runs"][benchmark] = run
    result["users_built"] = len(run_users(work))
    if not keep:
        result["cleanup"] = cleanup_from_main_venv(work)
    held = all(r["exit"] == 0 and r["trace_check_exit"] == 0 and r["export_exit"] == 0 and r.get("recorded_ok")
               for r in result["runs"].values())
    held = held and result["users_built"] > 0 and (keep or clean_ok(result["cleanup"]))
    result["status"] = "ok" if held else "failed"
    write_result(output, result)
    print(json.dumps({"status": result["status"],
                      **{b: {k: r.get(k) for k in ("exit", "trace_check_exit", "export_exit", "recorded_ok")}
                         for b, r in result["runs"].items()}}))
    return 0 if held else 1


def cleanup_from_main_venv(work):
    """The runner's venv has no httpx guarantee; clean with MIRIX's interpreter."""
    process = subprocess.run([MIRIX_PYTHON, "-I", __file__, "_cleanup", str(work)], capture_output=True, text=True,
                             timeout=600)
    log = redact(process.stdout + process.stderr)
    if process.returncode == 0:
        try:
            return json.loads(process.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            pass
    return {"cleanup_exit": process.returncode, "cleanup_error": log[-800:]}


def summarize_export(folder):
    """What the export holds per stage: timings, requests with tokens by role, local embeddings."""
    def rows(name):
        path = folder / name
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    stages, requests, local = rows("stages.csv"), rows("requests.csv"), rows("local_models.csv")
    kind_of = {row["stage_id"]: row["kind"] for row in stages}
    timed = {}
    for row in stages:
        key = row["kind"] + (f"/{row['phase']}" if row["phase"] else "")
        entry = timed.setdefault(key, {"stages": 0, "seconds": 0.0})
        entry["stages"] += 1
        entry["seconds"] = round(entry["seconds"] + float(row["total_s"] or 0), 3)
    used = {}
    for row in requests:
        key = f"{row['stage_kind']}/{row['role']}"
        entry = used.setdefault(key, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
        entry["requests"] += 1
        entry["prompt_tokens"] += int(row["prompt_tokens"] or 0)
        entry["completion_tokens"] += int(row["completion_tokens"] or 0)
    embeds = {}
    for row in local:
        key = f"{kind_of.get(row['stage_id'], '?')}/{row['phase']}/{row['kind']}"
        embeds[key] = embeds.get(key, 0) + 1
    tokens = lambda key: used.get(key, {}).get("prompt_tokens", 0) > 0  # noqa: E731
    recorded = (all(k in timed for k in ("build", "build/settle", "recall", "native_answer"))
                and all(tokens(k) for k in ("build/memory", "recall/memory", "native_answer/memory",
                                            "native_answer/reader"))
                and all(any(k.startswith(stage + "/") and k.endswith("/embed") for k in embeds)
                        for stage in ("build", "recall", "native_answer")))
    return {"timed": timed, "requests": used, "local_models": embeds, "local_model_rows": len(local),
            "recorded_ok": recorded}


def main():
    mode = sys.argv[1]
    if mode == "_phase":
        os.environ.setdefault(KEY_ENV, "check-key-not-a-secret")
        name, work, target = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
        phase = {"build": phase_build, "restore": phase_restore, "after": phase_after}[name]
        write_result(target, phase(work, service()))
        return 0
    if mode == "_cleanup":
        print(json.dumps(cleanup(Path(sys.argv[2]), service())))
        return 0
    work, output = (Path(arg).expanduser().resolve() for arg in sys.argv[2:4])
    keep = "--keep" in sys.argv[4:]
    resume = mode == "method" and os.environ.get("MB_MIRIX_CHECK_FROM", "build") != "build"
    root = work.parent if resume else work
    root.mkdir(parents=True, exist_ok=True)
    with (root / "check.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if resume:
            run_users(work)  # require a recorded run for this service before resuming any phase
        else:
            work = start_run(root, mode)
        os.environ["MB_MIRIX_HOME"] = str(SERVICE_HOME)
        try:
            return {"method": run_method, "runner": run_runner}[mode](work, output, keep)
        except Exception as error:
            result = {"status": "failed", "run_dir": str(work), "error": type(error).__name__}
            if not keep:
                try:
                    result["cleanup"] = cleanup_from_main_venv(work) if mode == "runner" else cleanup(work, service())
                except (Exception, SystemExit) as cleanup_error:
                    result["cleanup"] = {"cleanup_error": type(cleanup_error).__name__}
            write_result(output, result)
            print(json.dumps({"status": "failed", "error": result["error"]}))
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
