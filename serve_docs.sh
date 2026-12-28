#!/bin/bash
set -e

# Build the website, and serve it locally.

PORT=8000

./build_docs.sh

echo ""
echo "Serving at http://localhost:$PORT"
echo "  Guide:            http://localhost:$PORT"
echo "  Live examples:    http://localhost:$PORT/examples/live/"
echo "  Rust API:         http://localhost:$PORT/api/bovista/"
echo ""
echo "Press Ctrl-C to stop."
python3 -m http.server $PORT --directory docs/guide/book
