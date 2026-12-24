"""The fixed order in which methods are compared, and the names they are shown under (docs/spec-hm1-metrics.md, "新方法的公共部分").

`ORDER` is the list of this round. A method that is not in it (BM25, LIGHT, OpenClaw, anything later) is not left out:
it comes after the list, by its key."""

ORDER = ("fullctx", "pastdev", "everos", "hindsight", "mem0", "memgpt", "cognee", "zep", "lightmem", "mirix")

DISPLAY = {"fullctx": "fullctx", "pastdev": "past.dev", "everos": "EverOS", "hindsight": "Hindsight", "mem0": "Mem0",
           "memgpt": "MemGPT（Letta V1）", "cognee": "Cognee", "zep": "Zep（Graphiti）", "lightmem": "LightMem", "mirix": "MIRIX",
           "bm25": "BM25", "light": "LIGHT", "openclaw": "OpenClaw"}
# What a reader of a table must know about what ran under the name (shown in the notes of benchmark-costs.csv, in
# export.json and, in other words, in the README).
NOTES = {"memgpt": "使用已退役的 Letta V1 服务端 0.16.8 和 letta_v1_agent，简化了原版 MemGPT 的 heartbeat 和强制工具调用机制",
         "zep": "开源 Graphiti 加本地 Neo4j，非 Zep 云端服务"}


def note(key):
    """What ran under this name, for the methods whose name alone would mislead; None for the others."""
    return NOTES.get(key)


def rank(key):
    """A sort key: the place in `ORDER`; after it, the others by their keys; a missing key last of all."""
    if not isinstance(key, str):
        return (len(ORDER) + 1, "")
    return (ORDER.index(key), "") if key in ORDER else (len(ORDER), key)


def display(key):
    """The name to show; a key that is not known is shown as it is."""
    return DISPLAY.get(key, key)
