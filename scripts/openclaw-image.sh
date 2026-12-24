#!/usr/bin/env bash
# Build the OpenClaw image used by memory_bench.methods.openclaw (docs/spec-p4-openclaw.md)
# from a local source checkout with OpenClaw's own Dockerfile. Needs network access.
# memory-core ships in the default build, so no OPENCLAW_EXTENSIONS build arg is needed.
set -euo pipefail

SOURCE_DIR="${OPENCLAW_SOURCE_DIR:-$HOME/.local/share/memory-bench/upstreams/openclaw}"
COMMIT=8182c6b67
IMAGE="memory-bench/openclaw:${COMMIT}"

head="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
if [[ "$head" != "$COMMIT"* ]]; then
  echo "openclaw-image: $SOURCE_DIR is at $head, expected $COMMIT" >&2
  exit 1
fi

if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "openclaw-image: $IMAGE already exists, skipping"
  exit 0
fi

# The Dockerfile uses RUN --mount, which requires BuildKit.
DOCKER_BUILDKIT=1 docker build --build-arg "GIT_COMMIT=${head}" -t "$IMAGE" "$SOURCE_DIR"
