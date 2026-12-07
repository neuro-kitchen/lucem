#!/usr/bin/env bash
# Smoke test of the lucem server image, end to end, with nothing on the host but Podman: the image
# is the server and the client.
#
#   build → doctor → data → runtime → pair (once; revoke) → the page → run a pipeline → stop
#
# Usage (from the repository root):
#   deploy/smoke-test.sh                 # target picked from the host: nvidia (CDI), mesa (/dev/dri), cpu
#   deploy/smoke-test.sh --target cpu    # or nvidia, mesa, gpu
#   deploy/smoke-test.sh --no-build      # test the image already built
#
# Settings (environment): PORT=50079, WORK=$XDG_CACHE_HOME/lucem-smoke-test
# Exits non-zero at the first failure; its containers are always removed.
set -euo pipefail

TARGET=""
BUILD=1
while [ $# -gt 0 ]; do
    case "$1" in
        --target) TARGET="$2"; shift 2 ;;
        --no-build) BUILD=0; shift ;;
        -h | --help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
PORT="${PORT:-50079}"
WORK="${WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/lucem-smoke-test}"
NAME="lucem-smoke-$$"
# The working folder is removed and recreated: refuse anything not named for this test
case "$(basename "$WORK")" in *lucem-smoke*) ;; *) echo "WORK must be a folder named *lucem-smoke*: $WORK" >&2; exit 2 ;; esac

if [ -z "$TARGET" ]; then
    if [ -e /etc/cdi/nvidia.yaml ] || [ -e /var/run/cdi/nvidia.yaml ]; then TARGET=nvidia
    elif [ -e /dev/dri ]; then TARGET=mesa
    else TARGET=cpu; fi
fi
case "$TARGET" in
    nvidia) DEVICE=(--device nvidia.com/gpu=all --security-opt=label=disable) ;;
    mesa) DEVICE=(--device /dev/dri --group-add keep-groups --security-opt=label=disable) ;;
    gpu)
        if [ -e /etc/cdi/nvidia.yaml ] || [ -e /var/run/cdi/nvidia.yaml ]; then
            DEVICE=(--device nvidia.com/gpu=all --security-opt=label=disable)
        elif [ -e /dev/dri ]; then
            DEVICE=(--device /dev/dri --group-add keep-groups --security-opt=label=disable)
        else
            DEVICE=()
        fi
        ;;
    cpu) DEVICE=() ;;
    *) echo "unknown target: $TARGET" >&2; exit 2 ;;
esac
IMAGE="lucem-runtime:$TARGET"
step() { echo "--- $*"; }
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
cleanup() { podman rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

if [ "$BUILD" = 1 ]; then
    step "build $IMAGE"
    podman build -f deploy/Containerfile --ignorefile deploy/.containerignore --target "$TARGET" -t "$IMAGE" .
fi
rm -rf "$WORK"
mkdir -p "$WORK"
# The data folder is shared by several containers (the runtime, its clients): `:z`, a label they
# all may use. `:Z` (private) would relabel it for each new container.
RUN=(podman run --rm --userns=keep-id:uid=10001,gid=10001 "${DEVICE[@]}" -v "$WORK:/data:z" -v lucem-smoke-cache:/home/lucem/.cache "$IMAGE")

step "doctor"
"${RUN[@]}" doctor && pass "doctor" || fail "doctor found no usable runtime"

step "data"
"${RUN[@]}" sample /data/image.ome.zarr --size 256 || fail "sample"
pass "synthetic image"

step "runtime (hardened)"
podman run -d --name "$NAME" -p "$PORT:4443/udp" -p "127.0.0.1:$PORT:4443/tcp" --userns=keep-id:uid=10001,gid=10001 "${DEVICE[@]}" \
    --read-only --cap-drop=all --security-opt=no-new-privileges --pids-limit=1024 \
    -v "$WORK:/data:z" -v lucem-smoke-cache:/home/lucem/.cache "$IMAGE" runtime --data /data --bind 0.0.0.0:4443 --name localhost \
    --web /usr/share/lucem/web --pair >/dev/null
sleep 3
podman ps --filter "name=$NAME" --format '{{.Status}}' | grep -q Up || { podman logs "$NAME"; fail "the runtime did not start"; }
pass "serving"
podman logs "$NAME" 2>&1 | grep -qE "pairing code [0-9]" && fail "a pairing code reached the log" || pass "no pairing code in the log"
CERT=$(podman logs "$NAME" 2>&1 | awk '/certificate/ {print $2; exit}')
[ ${#CERT} = 64 ] && pass "the certificate's hash is printed" || fail "no certificate hash in the log"

step "pair"
podman exec "$NAME" lucem clients pair --data /data >/dev/null 2>&1 && fail "a code was shown with no terminal" || pass "no terminal: no code"
podman exec "$NAME" lucem clients pair --data /data --out /data/code.txt || fail "clients pair --out"
[ "$(stat -c %a "$WORK/code.txt")" = 600 ] && pass "the code's file is the owner's only" || fail "the code's file is readable by others"
# The link names the container's own port; the code is taken from it
CODE=$(sed -n 's/.*#pair=\([^&]*\).*/\1/p' "$WORK/code.txt" | head -1)
[ -n "$CODE" ] || fail "no pairing code"
PAIR=(podman run --rm --network=host --userns=keep-id:uid=10001,gid=10001 -v "$WORK:/data:z" -e XDG_CONFIG_HOME=/data/client "$IMAGE")
"${PAIR[@]}" pair "https://127.0.0.1:$PORT/lucem" "$CODE" --certificate "$CERT" --name alice && pass "paired" || fail "pairing"
"${PAIR[@]}" pair "https://127.0.0.1:$PORT/lucem" "$CODE" --certificate "$CERT" --name eve >/dev/null 2>&1 && fail "a code worked twice" || pass "a code works once"
podman exec "$NAME" lucem clients --data /data | grep -q alice && pass "alice is listed" || fail "alice is not listed"
podman exec "$NAME" lucem clients --data /data revoke alice && pass "revoked" || fail "revoke"

step "the page"
code=$(curl -sk -o /dev/null -w "%{http_code}" "https://127.0.0.1:$PORT/")
[ "$code" = 200 ] && pass "the page is served" || fail "the page: HTTP $code"
code=$(curl -sk --path-as-is -o /dev/null -w "%{http_code}" "https://127.0.0.1:$PORT/../.lucem/authority/ca.key.pem")
[ "$code" = 404 ] && pass "nothing outside the page's folder" || fail "a path out of the web folder: HTTP $code"

step "run a pipeline"
cat > "$WORK/spec.json" <<'SPEC'
{"sources": {"image": 0},
 "nodes": {"blur": {"op": {"op": "gaussian_blur", "sigma": 1.0}, "inputs": ["image"]},
           "mask": {"op": {"op": "threshold", "value": 0.3}, "inputs": ["blur"]},
           "objects": {"op": {"op": "label"}, "inputs": ["mask"]}},
 "target": "objects"}
SPEC
"${RUN[@]}" run /data/spec.json /data/image.ome.zarr /data/objects.ome.zarr | tee "$WORK/run.log"
grep -q objects "$WORK/run.log" && [ -f "$WORK/objects.ome.zarr.spec.json" ] && pass "pipeline and its spec" || fail "pipeline"

step "stop"
podman stop -t 10 "$NAME" >/dev/null && pass "stopped cleanly"
rm -rf "$WORK"
echo "All passed ($TARGET)."
