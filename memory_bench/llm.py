"""BEAM-compatible role configuration; network clients are constructed on first invoke."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

from .telemetry import DEFAULT_REQUEST_TIMEOUT, _retry_index, add_call, check_request_timeout, empty_usage, usage_from_object
from .trace import TraceError, origin, timeout_kind

SDK_MAX_RETRIES = 2  # openai.DEFAULT_MAX_RETRIES, without importing the SDK for it


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class _NotSent(BaseException):
    """Carries a TraceError past the SDK, which would retry any ordinary exception."""


class RoleClient:
    def __init__(self, settings, client=None):
        self.settings = dict(settings)
        self.model = settings["model"]
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("Role configuration must specify a model")
        self.temperature = settings.get("temperature")
        if self.temperature is None:
            self.temperature = 0
        self.reasoning_effort = (settings.get("extra_body") or {}).get("reasoning_effort", settings.get("reasoning_effort"))
        self.client = client
        # Seconds without data after which an attempt is stopped, unless the role's own `timeout` says otherwise.
        # Never part of `settings`: those are hashed.
        self.request_timeout = DEFAULT_REQUEST_TIMEOUT
        self._openai = None
        self._meter = None
        self.prices = {}
        self.role = None
        self._attempt_sent = False
        self.trace = None  # a trace.Trace: record every HTTP attempt
        self.stage = None  # the trace stage the runner has open for this client

    @contextmanager
    def metered(self):
        """Collect the usage of every invocation inside the block into the yielded usage record."""
        record, previous = empty_usage(), self._meter
        self._meter = record
        try:
            yield record
        finally:
            self._meter = previous

    def _count(self, tokens):
        if self._meter is not None:
            add_call(self._meter, self.model, tokens, self.prices)

    def _traced(self, **fields):
        place = origin(self.stage, attribution="in_stage" if self.stage is not None else "unattributed")
        request = self.trace.request(place, role=self.role, model=self.model, **fields)
        request.mark("forward")
        return request

    def _traced_http_client(self):
        """The SDK's own HTTP client, with every attempt recorded around `send`. The SDK sees the same responses
        and exceptions as without it, so its retries do not change."""
        import openai
        owner = self

        class TracedClient(openai.DefaultHttpxClient):
            def send(self, request, **kwargs):
                try:
                    traced = owner._traced(path=request.url.path, body=request.read(),
                                           retry_index=_retry_index(request.headers))
                except TraceError as error:
                    raise _NotSent(error) from None
                owner._attempt_sent = True
                request.extensions = {**request.extensions, "trace": traced.hook}
                try:
                    response = super().send(request, **kwargs)
                except BaseException as error:
                    traced.stop()
                    limit = owner.settings.get("timeout") or owner.request_timeout
                    traced.end(complete=False, error=error,
                               **({"timeout_seconds": limit} if timeout_kind(error) and isinstance(limit, (int, float))
                                  and not isinstance(limit, bool) else {}))
                    raise
                traced.mark("last_chunk")
                traced.stop()
                if kwargs.get("stream"):
                    traced.end(status=response.status_code, parsed=False, headers=response.headers)
                    return response
                try:
                    body = response.json()
                except ValueError:
                    body = None
                traced.end(status=response.status_code, body=body, parsed=body is not None,
                           response_bytes=response.num_bytes_downloaded, headers=response.headers)
                return response

            def __del__(self):  # as the SDK's default client
                try:
                    self.close()
                except Exception:
                    pass

        return TracedClient()

    def _invoke_injected(self, prompt_or_messages):
        if self.trace is None:
            return self.client.invoke(prompt_or_messages)
        traced = self._traced(path="", transport="injected")
        self._attempt_sent = True
        try:
            reply = self.client.invoke(prompt_or_messages)
        except BaseException as error:
            traced.end(error=error)
            raise
        traced.end()
        return reply

    def invoke(self, prompt_or_messages):
        self._attempt_sent = False
        if self.trace is not None:
            self.trace.check_written()  # no paid call without its detail
        if self.client is not None:
            try:
                return self._invoke_injected(prompt_or_messages)
            finally:
                # Injected clients return text only: the call is counted, its tokens are unknown.
                if self._attempt_sent or self.trace is None:
                    self._count(None)
        if self._openai is None:
            from openai import OpenAI
            key_env = self.settings.get("api_key_env")
            key = self.settings.get("api_key") or (os.environ.get(key_env) if key_env else None) or "EMPTY"
            kwargs = {"api_key": key}
            for setting in ("base_url", "timeout", "organization"):
                if self.settings.get(setting):
                    kwargs[setting] = self.settings[setting]
            kwargs.setdefault("timeout", self.request_timeout)  # a float is a limit on every wait, not on the whole call
            if self.trace is not None:
                kwargs["http_client"] = self._traced_http_client()
            self._openai = OpenAI(**kwargs)
        messages = [{"role": "user", "content": prompt_or_messages}] if isinstance(prompt_or_messages, str) else prompt_or_messages
        kwargs = {"model": self.model, "temperature": self.temperature, "messages": messages}
        for setting in ("extra_body", "max_tokens", "max_completion_tokens", "reasoning_effort"):
            if setting in self.settings:
                kwargs[setting] = self.settings[setting]
        try:
            try:
                response = self._openai.chat.completions.create(**kwargs)
            except _NotSent as refused:
                raise refused.args[0] from None
        except BaseException:
            if self._attempt_sent or self.trace is None:
                self._count(None)
            raise
        try:
            tokens = usage_from_object(getattr(response, "usage", None))
        except Exception:
            tokens = None
        self._count(tokens)
        reply = response.choices[0].message.content
        if not isinstance(reply, str):
            raise TypeError("Model returned non-text content")
        return reply


def build_role_client(role, config, client=None, request_timeout=DEFAULT_REQUEST_TIMEOUT):
    built = RoleClient(config[role], client)
    built.request_timeout = check_request_timeout(request_timeout)
    built.role = role
    return built
