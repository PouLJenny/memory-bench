"""past.dev retrieval adapter (docs/spec-p2-pastdev.md).

Every data point is written with a per-history ``fixed`` audience; nothing is ever
written without one, and no delete endpoint is used. Identifiers sent to the server
are neutral (content hash based) so question/history metadata never leaks.
"""

import hashlib
import json
import os
import time
from datetime import timedelta

import httpx

from ..dates import fmt_utc, parse_time as _parse_time
from ..neutral import history_key
from ..telemetry import count_raw_tokens
from ..types import Evidence, History, Question
from .base import MemoryMethod

DEFAULTS = {
    "base_url": "https://app.past.dev",
    "key_file": "~/.config/beam/pastdev-membench.env",
    "key_var": "PAST_MEMBENCH_PROJECT_KEY",
    "recall_limit": 100,
    "recall_max_tokens": 8000,
    "poll_seconds": 2,
    "settle_timeout_seconds": 3600,
    "min_credits_left": 1000,
}
MAX_BATCH_ITEMS = 100
MAX_BATCH_BYTES = 8 * 1024 * 1024
MAX_RETRIES = 5
MAX_QUERY_CHARS = 1000
RECALL_PENDING_RETRIES = 3


class PastDevError(RuntimeError):
    def __init__(self, message, status=None, code=""):
        super().__init__(message)
        self.status = status
        self.code = code


class BalanceGuardError(PastDevError):
    """The adapter's own limit (min_credits_left) refused a write. past.dev itself did not refuse anything."""
    balance_guard = True


def parse_time(text):
    """Keep past.dev timestamp failures in the adapter's error type."""
    try:
        return _parse_time(text)
    except ValueError as error:
        raise PastDevError(str(error)) from None


class PastDevMethod(MemoryMethod):
    name = "pastdev"
    settle_overlap = True
    request_retries = MAX_RETRIES

    def __init__(self, config=None, *, transport=None, key=None, sleep=None):
        self.config = dict(config or {})
        self._opts = {**DEFAULTS, **self.config}
        self._transport = transport
        self._key = key
        self._sleep = sleep or time.sleep
        self._client = None
        self._histories = {}  # original history id -> receipt-like dict (in-process only)

    # ------------------------------------------------------------------ http
    def _read_key(self):
        path = os.path.expanduser(str(self._opts["key_file"]))
        var = self._opts["key_var"]
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            raise PastDevError("Cannot read past.dev key file") from None
        for line in lines:
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            name, sep, value = line.partition("=")
            if sep and name.strip() == var:
                value = value.strip().strip("'\"").strip()
                if value:
                    return value
                break
        raise PastDevError(f"Key variable {var} missing or empty in key file")

    def _request(self, method, path, body=None, retries=MAX_RETRIES):
        if self._key is None:
            self._key = self._read_key()
        if self._client is None:
            kwargs = {"transport": self._transport} if self._transport is not None else {}
            self._client = httpx.Client(base_url=self._opts["base_url"], timeout=120, **kwargs)
        headers = {"Authorization": f"Bearer {self._key}"}
        kwargs = {}
        if body is not None:
            kwargs["content"] = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        chain = []  # detail ids of the attempts of this call
        for attempt in range(retries + 1):
            last = attempt == retries
            try:
                resp = self._send(method, path, attempt, chain, headers=headers, **kwargs)
            except httpx.TransportError as e:
                if last:
                    raise PastDevError(f"{method} {path}: transport error {type(e).__name__}") from None
                self._sleep(2 ** attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                if last:
                    raise self._http_error(method, path, resp)
                self._sleep(2 ** attempt)
                continue
            if resp.status_code >= 300:
                raise self._http_error(method, path, resp)
            try:
                return resp.json()
            except ValueError:
                raise PastDevError(f"{method} {path}: invalid JSON response", resp.status_code) from None

    def _send(self, method, path, attempt, chain, **kwargs):
        """One attempt, with its own record in the run detail. past.dev reports no token usage."""
        traced = self._trace_request(role=self.name, path=path, retry_index=attempt, body=kwargs.get("content"),
                                     retry_of=chain[-1] if chain else None)
        if not (method == "GET" and path == "/api/v1/usage"):
            self._api_call()  # an attempt whose detail could not be written is not sent and not counted
        if traced is None:
            return self._client.request(method, path, **kwargs)
        chain.append(traced.id)
        traced.mark("forward")
        try:
            resp = self._client.request(method, path, extensions={"trace": traced.hook}, **kwargs)
        except BaseException as error:
            traced.end(complete=False, error=error, usage_status="not_provided")
            raise
        traced.mark("last_chunk")
        traced.stop()
        body = None
        if resp.status_code >= 400:
            try:
                body = resp.json()
            except ValueError:
                pass
        traced.end(status=resp.status_code, body=body, response_bytes=len(resp.content), headers=resp.headers,
                   usage_status="not_provided")
        return resp

    def credits_balance(self):
        """Credits left (``GET /api/v1/usage`` -> balance.left), one attempt; raises when unavailable.
        Used by the runner to measure each operation's credit spend (docs/spec-p3-telemetry.md section 4)."""
        usage = self._request("GET", "/api/v1/usage", retries=0)
        left = (usage.get("balance") or {}).get("left") if isinstance(usage, dict) else None
        if not isinstance(left, (int, float)) or isinstance(left, bool):
            raise PastDevError("past.dev usage response has no balance")
        return left

    @staticmethod
    def _http_error(method, path, resp):
        code = ""
        try:
            data = resp.json()
            if isinstance(data, dict):
                code = data.get("code") or data.get("error") or ""
                if not isinstance(code, str):
                    code = str(code)
        except ValueError:
            pass
        return PastDevError(f"{method} {path}: HTTP {resp.status_code} {code}".strip(), resp.status_code, code)

    # ------------------------------------------------------------- ingest
    @staticmethod
    def _names(hkey):
        return f"mb-{hkey}", {"user": f"mb-{hkey}-user", "assistant": f"mb-{hkey}-assistant"}

    def _build_points(self, history, hkey):
        audience, ids = self._names(hkey)
        points, prev = [], None
        n = 0
        for session in history.sessions:
            for message in session.messages:
                raw = message.timestamp or session.date
                if not raw:
                    raise PastDevError("Message has neither timestamp nor session date")
                dt = parse_time(raw).replace(microsecond=0)
                if prev is not None and dt <= prev:
                    dt = prev + timedelta(seconds=1)
                prev = dt
                points.append({
                    "id": f"mb-{hkey}-{n:06d}",
                    "content": message.content,
                    "label": "conversation",
                    "timestamp": fmt_utc(dt),
                    "audience": audience,
                    "identity": ids[message.role],
                    "metadata": {"role": message.role, "speaker": message.speaker},
                })
                n += 1
        return points

    @staticmethod
    def _batches(points):
        batch, size = [], 0
        for p in points:
            nbytes = len(p["content"].encode("utf-8"))
            if batch and (len(batch) >= MAX_BATCH_ITEMS or size + nbytes > MAX_BATCH_BYTES):
                yield batch
                batch, size = [], 0
            batch.append(p)
            size += nbytes
        if batch:
            yield batch

    def ingest(self, history: History) -> dict:
        usage = self._request("GET", "/api/v1/usage")
        left = (usage.get("balance") or {}).get("left") if isinstance(usage, dict) else None
        if left is not None and left < self._opts["min_credits_left"]:
            raise BalanceGuardError(f"Insufficient past.dev credits: {left} left")

        hkey = history_key(history)
        audience, identities = self._names(hkey)
        points = self._build_points(history, hkey)  # may raise before any write
        if not points:
            raise PastDevError("History has no messages")

        self._request("PUT", f"/api/v1/audiences/{audience}", {
            "kind": "fixed", "name": audience,
            "identities": [identities["user"], identities["assistant"]],
        })
        ingestion_ids = []
        for batch in self._batches(points):
            assert all(p["audience"] == audience for p in batch)
            canon = json.dumps(batch, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            key = hashlib.sha256(canon.encode("utf-8")).hexdigest()
            with self.unit("batch", key,
                           raw_tokens=count_raw_tokens("\n".join(p["content"] for p in batch))):
                resp = self._request("POST", "/api/v1/ingest/batch", {"idempotencyKey": key, "items": batch})
            got = sorted(str(i.get("sourceId")) for i in (resp.get("items") or []) if isinstance(i, dict))
            if got != sorted(p["id"] for p in batch) or not resp.get("ingestionId"):
                raise PastDevError("Ingest receipt does not match the items sent")
            ingestion_ids.append(resp["ingestionId"])
        with self.phase("settle"):
            self._settle(ingestion_ids[-1])

        receipt = {
            "hkey": hkey,
            "audience": audience,
            "identities": dict(identities),
            "ingestion_ids": ingestion_ids,
            "items": len(points),
            "last_timestamp": points[-1]["timestamp"],
        }
        self._histories[history.id] = receipt
        return json.loads(json.dumps(receipt))

    def _settle(self, ingestion_id):
        poll = self._opts["poll_seconds"]
        deadline = time.monotonic() + self._opts["settle_timeout_seconds"]
        while True:
            st = self._request("GET", f"/api/v1/ingest/{ingestion_id}")
            status = st.get("status")
            if status in ("failed", "blocked"):
                raise PastDevError(f"Ingestion {status}")
            if status == "completed" and st.get("settled"):
                return
            if time.monotonic() >= deadline:
                raise PastDevError("Timed out waiting for ingestion to settle")
            self._sleep(poll)
            if time.monotonic() >= deadline:
                raise PastDevError("Timed out waiting for ingestion to settle")

    def restore(self, history: History, receipt: dict) -> None:
        hkey = history_key(history)
        if receipt.get("hkey") != hkey:
            raise PastDevError("Cached receipt does not match history content")
        audience, identities = self._names(hkey)
        self._histories[history.id] = {
            "hkey": hkey, "audience": audience, "identities": identities,
            "ingestion_ids": list(receipt.get("ingestion_ids", [])),
            "items": receipt.get("items"),
            "last_timestamp": receipt.get("last_timestamp"),
        }

    # ------------------------------------------------------------- recall
    def recall(self, question: Question) -> Evidence:
        rec = self._histories.get(question.history_id)
        if rec is None:
            raise PastDevError("No ingested or restored history for this question")
        text = question.text
        if len(text) > MAX_QUERY_CHARS:
            raise PastDevError(f"Query text exceeds {MAX_QUERY_CHARS} characters")
        if question.as_of is not None:
            at = fmt_utc(parse_time(question.as_of))
        else:
            last = rec.get("last_timestamp")
            if not last:
                raise PastDevError("No last timestamp available for queryTimestamp")
            at = fmt_utc(parse_time(last) + timedelta(seconds=1))
        body = {
            "query": text,
            "identity": rec["identities"]["user"],
            "limit": self._opts["recall_limit"],
            "maxTokens": self._opts["recall_max_tokens"],
            "queryTimestamp": at,
        }
        for attempt in range(RECALL_PENDING_RETRIES + 1):
            resp = self._request("POST", "/api/v1/recall", body)
            if not (isinstance(resp, dict) and resp.get("pending")):
                break
            if attempt == RECALL_PENDING_RETRIES:
                raise PastDevError("Recall still pending after retries")
            self._sleep(self._opts["poll_seconds"])
        items = []
        for r in (resp.get("results") or []) if isinstance(resp, dict) else []:
            items.append({
                "id": r.get("id"),
                "rank": r.get("rank"),
                "kind": (r.get("artifact") or {}).get("kind"),
                "occurred_at": r.get("occurredAt"),
                "source_ids": [s.get("sourceId") for s in (r.get("sources") or [])],
            })
        return Evidence(json.dumps(resp, ensure_ascii=False, separators=(",", ":")), items)

    def native_answer(self, question: Question) -> str | None:
        return None


def create(config=None):
    return PastDevMethod(config)


def environment_probe(config, deadline):
    from ..environment import NOT_APPLICABLE, NOT_PUBLIC

    return {"availability": NOT_PUBLIC,
            "models": {"native_reader": {"reason": NOT_APPLICABLE}},
            "options": {key: config.get(key, DEFAULTS[key]) for key in ("recall_limit", "recall_max_tokens")}}
