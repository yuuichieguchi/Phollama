# Security Policy

## Local-First Security Architecture

Phollama is designed to run safely on developer workstations and private LANs with zero external telemetry:

1. **Loopback-Only by Default**: `Phollama serve` binds to `127.0.0.1:11435` unless explicitly configured otherwise.
2. **Hardened LAN Mode (`--access lan`)**: Automatically binds to `0.0.0.0` and generates a 128-bit cryptographic API key (`phk_<32 hex>`) when `--api-key` is not supplied.
3. **Constant-Time Authentication**: `Authorization: Bearer <key>` and `x-api-key` verification uses `phollama::constant_time_equals()` to prevent timing side-channel leaks.
4. **DNS-Rebinding Defense**: HTTP `Host` headers on TCP listeners are validated against the bound host/loopback aliases (`127.0.0.1`, `localhost`, `[::1]`). Mismatched `Host` headers are rejected with `403 Forbidden`.
5. **Strict Opt-In CORS**: No `Access-Control-Allow-Origin` header is emitted unless `--cors-origin <origin>` is explicitly configured.
6. **Sandboxed Web UI Preview**: The embedded Web UI (`GET /`) runs 100% offline with zero third-party scripts and renders HTML/JS previews inside `<iframe sandbox="allow-scripts">`. API keys entered in the UI are stored only in browser `sessionStorage`.
7. **Zero Telemetry**: Phollama never phones home or sends usage analytics.
8. **Loopback-Bound SSH Tunnels & 0600 Credentials**: Remote SSH mode (`Phollama remote`, `--remote`) validates SSH targets and paths against option injection, stores `daemon.json`, `remotes.json`, and `remote_tunnels.json` with owner-only `0600` permissions on POSIX, binds forwarded ports strictly to `127.0.0.1` on both client and remote daemon, and authenticates proxied requests with the remote daemon's API key.

## Reporting a Vulnerability

If you discover a security vulnerability in Phollama, please report it privately via GitHub Security Advisories on the `yuuichieguchi/Phollama` repository rather than opening a public issue. Include reproduction steps, affected version (`Phollama --version`), and platform details.
