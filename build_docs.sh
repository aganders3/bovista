#!/bin/bash
set -e

# Build the website: the guide, the API reference and the live examples.
# It's in docs/guide/book. serve_docs.sh serves it, and CI publishes it.

BOOK_DIR="docs/guide/book"
LIVE_DIR="$BOOK_DIR/examples/live"

# Always, since an old build that doesn't match the source is confusing
./build_wasm.sh

if ! command -v mdbook &> /dev/null; then
    echo "mdbook not found, installing it..."
    cargo install mdbook --locked
fi
echo "Building the guide..."
mdbook build docs/guide

echo "Building the Rust API reference..."
cargo doc --no-deps -p bovista
rm -rf "$BOOK_DIR/api"
cp -r target/doc "$BOOK_DIR/api"

# In the same places as in examples/, so that the same links and imports work
echo "Copying the live examples..."
rm -rf "$LIVE_DIR"
for path in index.html pkg common/web {slice,volume}_renderer/{index.html,web}; do
    mkdir -p "$(dirname "$LIVE_DIR/$path")"
    cp -r "examples/$path" "$LIVE_DIR/$path"
done
