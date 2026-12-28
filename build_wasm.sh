#!/bin/bash
set -e

# Build the JavaScript package: WebAssembly, and the code and types to use it
# Usage: ./build_wasm.sh [output directory]
# For npm, the directory is bovista-wasm/pkg. Then run `npm pack` or `npm publish` in bovista-wasm.

OUTPUT_DIR="${1:-examples/pkg}"
OUTPUT_NAME="bovista"

echo "🔨 Building WASM library: bovista"

# Add the wasm32 target if not already added
rustup target add wasm32-unknown-unknown 2>/dev/null || true

# Find wasm-bindgen (check multiple locations)
WASM_BINDGEN=""
if command -v wasm-bindgen &> /dev/null; then
    WASM_BINDGEN="wasm-bindgen"
elif [ -f "$HOME/.cargo/bin/wasm-bindgen" ]; then
    WASM_BINDGEN="$HOME/.cargo/bin/wasm-bindgen"
else
    echo "❌ wasm-bindgen not found. Installing..."
    cargo install wasm-bindgen-cli
    WASM_BINDGEN="$HOME/.cargo/bin/wasm-bindgen"
fi

# Build for wasm32
echo "📦 Compiling to WebAssembly..."
cargo build -p bovista-wasm --target wasm32-unknown-unknown --release

# Generate JS bindings
echo "🔗 Generating JavaScript bindings..."
$WASM_BINDGEN \
    --out-dir $OUTPUT_DIR \
    --out-name $OUTPUT_NAME \
    --target web \
    target/wasm32-unknown-unknown/release/bovista_wasm.wasm

echo ""
echo "✅ Build complete!"
echo "📦 Output: $OUTPUT_DIR/${OUTPUT_NAME}.js"
echo "📦 WASM: $OUTPUT_DIR/${OUTPUT_NAME}_bg.wasm"
echo ""
echo "To test locally:"
echo "  python3 -m http.server 8000 --directory examples"
echo "  open http://localhost:8000/slice_renderer/web/  (or volume_renderer/web/)"
echo ""
