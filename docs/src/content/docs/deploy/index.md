---
title: Deploy
description: Run lucem as a server and batch runner with Podman.
sidebar:
  order: 0
---

`lucem runtime` serves a data folder through kitchen's runtime API: WebTransport on UDP port 4443,
and Connect, gRPC and the page on TCP 4443. Paired computers (the desktop app) and pages view its
images, and it computes for them: pipelines on tiles, histology, whole-image runs. The same image
runs `lucem run` (a pipeline over a whole image) and `lucem doctor`.

| File | What it is |
|---|---|
| `Containerfile` | The image: the `lucem` command line on Debian slim, run as a non-root user |
| `.containerignore` | Keeps build output, data and notes out of the build context |
| `lucem-runtime.container` | A Podman Quadlet: the runtime as a systemd service |
| `smoke-test.sh` | Checks an image end to end |

## Build

One `Containerfile`, three targets. They hold the same `lucem` (CUDA, wgpu and CPU compiled in) and
differ only in the system libraries each GPU needs:

| Target | For | Run with |
|---|---|---|
| `cpu` (default) | no GPU | — |
| `nvidia` | NVIDIA: CUDA and Vulkan; the driver comes from the host | `--device nvidia.com/gpu=all` |
| `mesa` | AMD, Intel: Vulkan (wgpu) | `--device /dev/dri` |

From the repository root:

```bash
podman build -f deploy/Containerfile --ignorefile deploy/.containerignore --target nvidia -t lucem-runtime:nvidia .
```

## Smoke test

```bash
deploy/smoke-test.sh                    # target from the host: nvidia, mesa or cpu
deploy/smoke-test.sh --target cpu --no-build
```

## Run

```bash
mkdir -p ~/lucem-data
podman run --rm --name lucem-runtime -p 4443:4443/udp -p 4443:4443/tcp \
  --device nvidia.com/gpu=all --security-opt=label=disable \
  --userns=keep-id:uid=10001,gid=10001 --read-only --cap-drop=all --security-opt=no-new-privileges \
  --pids-limit=1024 -v ~/lucem-data:/data:Z -v lucem-cache:/home/lucem/.cache lucem-runtime:nvidia \
  runtime --data /data --bind 0.0.0.0:4443 --name $(hostname) --web /usr/share/lucem/web
```

On start it prints its WebTransport URL, its Connect URL and its certificate's SHA-256.

A pipeline over a whole image (`spec.json` is described in `domain/lucem-operations/src/spec.rs`; it is
written next to the output as a record). When the runtime is running on the same folder, mount it
with `:z` in both (shared SELinux label): `:Z` gives the folder to one container only.

```bash
podman run --rm --device nvidia.com/gpu=all --security-opt=label=disable --userns=keep-id:uid=10001,gid=10001 \
  -v ~/lucem-data:/data:z lucem-runtime:nvidia run /data/spec.json /data/slide.ome.zarr /data/mask.ome.zarr
```

## Who can connect

Only computers and pages that paired with a one-time code. Codes exist only when asked for, and
never reach a log: they are written to the terminal itself (`-it`), or with `--out` to a file only
its owner can read. A code works once, for 10 minutes; it never crosses the network (SPAKE2). The
runtime keeps its authority and the paired clients in `/data/.lucem/authority`: back it up.

```bash
podman exec -it lucem-runtime lucem runtime-pair --data /data            # a code, on your terminal
podman exec -it lucem-runtime lucem runtime-pair --data /data --page URL # and the page's sign-in link
podman exec lucem-runtime lucem runtime-pair --data /data --out /data/code.txt  # a script: a file only you can read
podman exec lucem-runtime lucem runtime-clients --data /data         # who is paired
podman exec lucem-runtime lucem runtime-clients --data /data revoke alice
```

A computer pairs with the URL and certificate the runtime printed; the desktop app then lists its
images under `lucem://host:4443/…`:

```bash
lucem pair https://<server>:4443/kitchen <code> --certificate <sha-256 hex>
```

A page served by the runtime (`--web`) signs in with a code once and keeps a token. Off loopback,
the TCP side uses TLS from the runtime's own authority, which browsers do not trust: give the page
a real certificate with a proxy in front (`tailscale serve`, or a reverse proxy on the lab network),
or reach it through `ssh -L 4443:localhost:4443 node` and open `http://localhost:4443` (a browser
counts localhost as secure).

## Hardening

The image runs as a non-root user (uid 10001). The service file adds a read-only root, no Linux
capabilities, no privilege gain and a process cap. Open the port only to the network that needs it, or
reach the runtime through a VPN.

## GPU

- **NVIDIA:** install the NVIDIA Container Toolkit and run once `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
- **AMD, Intel:** `--device /dev/dri` with the `mesa` target; rootless containers also need `--group-add keep-groups`.
- **SELinux:** device files are not labelled for containers, so GPU containers use `--security-opt=label=disable`.
