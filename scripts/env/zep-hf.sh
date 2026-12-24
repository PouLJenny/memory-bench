# Zep's Hugging Face cache (the bge-reranker-v2-m3 of Graphiti's cross-encoder): only hub/, whose blobs are relative symlinks.
# The one place that knows the layout of the checkout the cache is copied out of.
ASSET_ROOT="$MB_ROOT/zep/hf"
ASSET_NAMES="hub"
ASSET_FROM=".graphiti-home/hf"
