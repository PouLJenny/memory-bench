"""Read metadata from an already running local backend without loading the framework."""

import asyncio
import http.client
import json
import re
import time
from urllib.parse import urlsplit


def _loopback(host):
    return host in ("127.0.0.1", "localhost", "::1")


def _neo4j(spec, timeout, password=None):
    from neo4j import GraphDatabase

    url = urlsplit(spec["uri"])
    if url.scheme != "bolt" or not _loopback(url.hostname) or url.username or url.password or url.query or url.fragment:
        return None
    auth = None if password is None else (spec.get("user", "neo4j"), password)
    with GraphDatabase.driver(f"bolt://{url.netloc}", auth=auth, connection_timeout=timeout,
                              connection_acquisition_timeout=timeout, max_transaction_retry_time=0) as driver:
        with driver.session() as session:
            return session.run("CALL dbms.components() YIELD versions RETURN versions[0] AS version").single()["version"]


def _postgres(kind, spec, timeout, password=None):
    import asyncpg

    if not _loopback(spec["host"]):
        return None

    async def query():
        database = await asyncpg.connect(host=spec["host"], port=spec.get("port", 5432), user=spec["user"],
                                         database=spec["database"], password=password or "", passfile="/dev/null",
                                         timeout=timeout, command_timeout=timeout, ssl=spec.get("sslmode", False))
        try:
            if kind == "pgvector":
                # The maintenance database has no extension installed; the server says which version it offers.
                return await database.fetchval(
                    "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'")
            return await database.fetchval("SHOW server_version")
        finally:
            await database.close(timeout=timeout)

    return asyncio.run(query())


def _qdrant(spec, timeout):
    url = urlsplit(spec["url"])
    if url.scheme != "http" or not _loopback(url.hostname) or url.username or url.password:
        return None
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        return json.loads(response.read(16384)).get("version") if response.status == 200 else None
    finally:
        connection.close()


def service_version(kind, spec, deadline, variables=()):
    """(version, None) or (None, reason). A service that wants a password names the variable in `password_env`; its
    value is taken from `variables`, which holds only what the adapter declared."""
    password = None
    if "password_env" in spec:
        password = dict(variables).get(spec["password_env"])
        if not password:
            return None, "credential_missing"
    timeout = min(2, max(.01, deadline - time.monotonic()))
    try:
        if kind == "neo4j":
            value = _neo4j(spec, timeout, password)
        elif kind in ("postgres", "pgvector"):
            value = _postgres(kind, spec, timeout, password)
            if kind == "postgres" and isinstance(value, str):
                match = re.match(r"[0-9][A-Za-z0-9._+-]*", value)
                value = match[0] if match else None
        elif kind == "qdrant":
            value = _qdrant(spec, timeout)
        else:
            return None, "invalid_probe"
    except ImportError:
        return None, "driver_unavailable"
    except Exception:
        return None, "service_unreachable"
    return value, None if value else "service_unreachable"
