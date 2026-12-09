#!/usr/bin/env bash
# Builds the web app into apps/desktop/web/dist/ (served as it is: `lucem runtime --web <dist>`, or
# by any file server alone, as GitHub Pages does). As dsp-kitchen's apps/desktop/web/build.sh:
#
#   index.html     kitchen's start page (kitchen-web `web/start/`, branded by app.json): it checks
#                  the browser (hardware drawing, WebGPU, threads) while the app downloads, with
#                  its progress, then starts the app; it loads kitchen-web's page scripts (the
#                  page's link to its runtime, picking files and folders, drops)
#   mt/            the app, threaded (tile reads wait for the server on web workers); needs the
#                  page cross-origin isolated (`lucem runtime --web` sends the headers; elsewhere
#                  isolate-sw.js adds them)
#   engine/        the engine (lucem-engine-web) for a page that runs alone (GitHub Pages): a
#                  single-thread module in kitchen-web's engine worker, reading the files the user
#                  picked and answering kitchen's runtime API as a server would
#   helper/        the helpers' module (lucem-chunk-helper): kitchen-web's helper workers decode
#                  the chunks around the view with it, on the device's other cores
#   samples/       the sample images, as files the page opens
#
# Each .wasm and .js is also written compressed: .br, which `lucem runtime --web` sends to
# browsers that accept it, and .gz, which the start page inflates itself on a host that sends files
# as they are (GitHub Pages, a plain file server).
#
# Needs: the pinned nightly below with rust-src and the wasm32-unknown-unknown target (GPUI's web
# platform needs nightly, and threads need -Z build-std), wasm-bindgen-cli of the version in
# Cargo.lock, wasm-opt (binaryen), brotli, gzip, python3 and jq.
#
#   apps/desktop/web/build.sh            the app and the engine (GitHub Pages)
#   apps/desktop/web/build.sh mt         the app only (the container's: its runtime computes)
set -euo pipefail

# Pinned so a build can be repeated (the same as dsp-kitchen's: one toolchain for both)
TOOLCHAIN="${LUCEM_WEB_TOOLCHAIN:-nightly-2026-11-14}"
WHICH="${1:-all}"

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
dist="$here/dist"
target="${CARGO_TARGET_DIR:-$root/target}"

bindgen_version=$(awk '/^name = "wasm-bindgen"$/ { getline; gsub(/version = |"/, ""); print; exit }' "$root/Cargo.lock")
bindgen=$(command -v wasm-bindgen || true)
if [ -z "$bindgen" ] || ! "$bindgen" --version | grep -q " $bindgen_version\$"; then
    bindgen=$(ls ~/.cache/.wasm-pack/wasm-bindgen-*/wasm-bindgen 2>/dev/null | while read -r b; do "$b" --version | grep -q " $bindgen_version\$" && echo "$b" && break; done || true)
fi
[ -n "$bindgen" ] || { echo "wasm-bindgen $bindgen_version not found: cargo install wasm-bindgen-cli --version $bindgen_version"; exit 1; }
wasm_opt=$(command -v wasm-opt || ls -t ~/.cache/.wasm-pack/wasm-opt-*/bin/wasm-opt 2>/dev/null | head -1 || true)
[ -n "$wasm_opt" ] || { echo "wasm-opt not found (binaryen)"; exit 1; }
command -v brotli > /dev/null || { echo "brotli not found"; exit 1; }
command -v jq > /dev/null || { echo "jq not found"; exit 1; }
# kitchen-web's scripts and start page, from the kitchen Cargo builds with
kitchen_web=$(cd "$root" && cargo metadata --format-version 1 | jq -r '.packages[] | select(.name == "kitchen-web") | .manifest_path')
kitchen_web=$(dirname "$kitchen_web")
start="$kitchen_web/web/start"
[ -x "$start/stage.sh" ] || { echo "kitchen's start page not found at $start (kitchen >= 0.0.13)"; exit 1; }
rustup run "$TOOLCHAIN" rustc --version > /dev/null 2>&1 || rustup toolchain install "$TOOLCHAIN" --profile minimal --component rust-src --target wasm32-unknown-unknown

# $1: the folder under dist/; $2: the crate's library name; the rest: the cargo command
build() {
    local kind=$1 lib=$2 dir="$dist/$1" wasm
    shift 2
    echo "== $kind"
    (cd "$root" && "$@")
    wasm="$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/$lib.wasm"
    rm -rf "$dir"
    "$bindgen" "$wasm" --out-dir "$dir" --target web
    "$wasm_opt" -O2 --enable-threads --enable-bulk-memory --enable-mutable-globals --enable-simd --enable-nontrapping-float-to-int --enable-sign-ext \
        "$dir/${lib}_bg.wasm" -o "$dir/${lib}_bg.wasm"
    du -h "$dir/${lib}_bg.wasm" | sed 's/^/   /'
}

mkdir -p "$dist"
# What the old loader left
rm -f "$dist/loader.js" "$dist/loader.js.br"
rm -f "$dist"/page.js* "$dist"/kitchen-serve.json
cp "$here/matemasie-lucem.woff2" "$dist/"
# A page on its own says so; `lucem runtime --web` answers this address itself
echo '{"server": null}' > "$dist/lucem-serve.json"

if [ "$WHICH" = all ] || [ "$WHICH" = mt ]; then
    # Shared memory and atomics, and a standard library built with them (-Z build-std); the
    # exports wasm-bindgen's thread support needs
    export CARGO_TARGET_DIR="$target/web-mt"
    RUSTFLAGS='-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128' \
    build mt lucem_app_web rustup run "$TOOLCHAIN" cargo rustc -p lucem-app-web --lib --target wasm32-unknown-unknown --release \
        -Z build-std=std,panic_abort -- \
        -C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=4294967296 \
        -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base
fi
if [ "$WHICH" = all ] || [ "$WHICH" = engine ]; then
    # The samples, as files the page opens (written once on this computer by lucem's samples
    # example; again when they are not zstd-compressed yet; never generated in the browser)
    if ! grep -qs zstd "$dist/samples/sample-volume.ome.zarr/0/.zarray"; then
        (cd "$root" && CARGO_TARGET_DIR="$target" cargo run -q --release -p lucem --features io --example samples -- "$dist/samples")
    fi
    # Single thread: CubeCL's wgpu backend does not build with atomics (0.11.4: its storage and
    # server hold the browser's GPU objects, which are not Send); wgpu only
    export CARGO_TARGET_DIR="$target/web-engine"
    RUSTFLAGS='-C target-feature=+simd128' \
    build engine lucem_engine_web rustup run "$TOOLCHAIN" cargo build -p lucem-engine-web --lib --target wasm32-unknown-unknown --release
    # The helpers' module (decodes chunks on the device's other cores; no GPU), one thread each
    RUSTFLAGS='-C target-feature=+simd128' \
    build helper lucem_chunk_helper rustup run "$TOOLCHAIN" cargo build -p lucem-chunk-helper --lib --target wasm32-unknown-unknown --release
    cp "$kitchen_web/web/engine-worker.js" "$kitchen_web/web/helpers.js" "$kitchen_web/web/helper-worker.js" "$dist/engine/"
fi
# The start page, the compressed copies and app.json with the module's sizes
"$start/stage.sh" "$dist" "$here/app.json"
echo "Built into $dist (serve it: lucem runtime --data <images> --web $dist; or alone, as GitHub Pages)"
