---
title: lucem runtime
description: Serve a folder's images and compute to paired computers and pages.
sidebar:
  order: 4
---

```text
lucem runtime [--data DIR] [--bind ADDR] [--name HOST]... [--web DIST] [--workers N] [--runtime NAME] [--pair]
lucem clients [--data DIR] [list | enroll NAME [--read] [--out FILE] | pair [--read] [--page URL] [--out FILE] | revoke NAME]
lucem pair
lucem pair <url> <code> --certificate HEX [--name NAME]
lucem pair <url> --identity FILE --certificate HEX
```

`runtime` serves the folder `--data` through kitchen's runtime API: WebTransport on UDP, and
Connect and gRPC on TCP, on the same port (`--bind`, `127.0.0.1:4443` by default); `--web` serves
the page too. Computers and pages it lets in view its images and run its ops and scripts; runs and
results are kept in `DIR/.lucem`. On start it prints its URLs and its certificate's SHA-256.

Who it lets in is its authority's (`DIR/.lucem/authority`): a computer holds a client certificate
the authority signed and presents it in the handshake; a page, which cannot, keeps a token.

- `runtime --pair`, on a terminal, shows a
  **pairing link**: `https://host:port/#pair=<code>&cert=<sha-256 hex>`, the address (the first
  `--name`), a one-time code and the certificate's hash in one line. A browser opens it and signs
  in. On a computer, `lucem pair` asks for it (so the code is in neither the shell's history nor
  the process list), proves it has the code (SPAKE2: the code
  never crosses the network), makes its own key pair, sends only the public half and gets its
  certificate back: the private key never leaves the computer. A page signs in with a code too.
- `clients pair` makes a new link for the running runtime (it reads the address and hash the
  runtime keeps in `DIR/.lucem/serve.json`; `--page URL` or `LUCEM_PAGE_URL`: a page behind a
  proxy, with its own address; `--out FILE`: to a file only its owner can read, for a script).
- `clients enroll NAME` writes a certificate and key to one file (mode 0600) to hand over; the
  computer keeps it with `lucem pair <url> --identity FILE`.
- `--read`: the client may view but not run.
- `clients` lists who is let in; `revoke` refuses one from its next connection on.

Codes and links are secrets and never reach a log. The part after `#` is never sent to a server.
Links are pasted, never opened as a `lucem://` address the system hands to a program (any program
could claim that scheme). Codes never reach a log: they go to the terminal itself (not standard output or
error) or to a private file. A code works once, for 10 minutes.

`lucem pair` keeps the identity in `~/.config/lucem/servers/` (readable by its user only); the
desktop app then lists the runtime's images under `lucem://host:port/…`.

See [Deploy](/lucem/deploy/).
