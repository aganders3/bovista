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

# wasm-bindgen must have the same version as the crate. If there's no such one, install it
# for this repository only.
VERSION=$(awk '/^name = "wasm-bindgen"$/{getline; print}' Cargo.lock | sed 's/.*"\(.*\)"/\1/')
WASM_BINDGEN=""
for candidate in wasm-bindgen "$HOME/.cargo/bin/wasm-bindgen" target/tools/bin/wasm-bindgen; do
    if [ "$("$candidate" --version 2>/dev/null)" = "wasm-bindgen $VERSION" ]; then
        WASM_BINDGEN="$candidate"
        break
    fi
done
if [ -z "$WASM_BINDGEN" ]; then
    echo "Installing wasm-bindgen $VERSION in target/tools..."
    cargo install wasm-bindgen-cli --version "$VERSION" --locked --root target/tools
    WASM_BINDGEN="target/tools/bin/wasm-bindgen"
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
echo "  open http://localhost:8000/"
echo ""
