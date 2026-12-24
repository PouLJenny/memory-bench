# mem0 (memory_bench/methods/mem0.py): mem0ai from its own pinned clone, not from a working copy.
ENV_PYTHON=3.12.12
ENV_TORCH="torch==2.7.1+cpu"
ENV_SOURCE_PKG=mem0ai
ENV_SOURCE_KIND=editable
ENV_SOURCE_DIR="$MB_ROOT/mem0/source"
ENV_SOURCE_COMMIT=fff8a6472512d1bc1a4bccab8c645b65a1df7fe5
ENV_SOURCE_ORIGIN=https://github.com/mem0ai/mem0.git
ENV_SOURCE_REPO="${MEM0_SOURCE_REPO:-$ENV_SOURCE_ORIGIN}"  # a local clone makes it offline; origin is set to the GitHub URL either way
