---
title: lucem runtime
description: Serve a folder's images and compute to paired computers and pages.
sidebar:
  order: 4
---

```text
lucem runtime [--data DIR] [--bind ADDR] [--name HOST]... [--web DIST] [--workers N] [--runtime NAME]
lucem runtime-pair [--data DIR] [--page URL] [--out FILE]
lucem runtime-clients [--data DIR] [list | revoke NAME]
lucem pair <url> <code> --certificate HEX [--name NAME]
```

`runtime` serves the folder `--data` through kitchen's runtime API: WebTransport on UDP, and
Connect and gRPC on TCP, on the same port (`--bind`, `127.0.0.1:4443` by default); `--web` serves
the page too. Paired computers and pages view its images and run its ops and scripts; runs and
results are kept in `DIR/.lucem`. On start it prints its URLs and its certificate's SHA-256.

A computer or a page pairs once with a one-time code, then comes back with its token. Codes are
secrets and never reach a log: `runtime` shows one at start on a terminal only (written to the
terminal itself, not standard output or error); `runtime-pair` makes a new one for the running
runtime (`--page URL` or `LUCEM_PAGE_URL`: the page's sign-in link too; `--out FILE`: to a file
only its owner can read, for a script). A code works
once, for 10 minutes, and never crosses the network (SPAKE2). `runtime-clients` lists who is
paired; `revoke` refuses one from its next connection on.

On another computer, `lucem pair` pairs with the URL, code and certificate the runtime printed;
the desktop app then lists its images under `lucem://host:port/…`.

See [Deploy](/lucem/deploy/).
