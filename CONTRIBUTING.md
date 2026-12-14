# Contributing to Phollama

Thank you for your interest in contributing to Phollama!

## Development Setup

```sh
git clone --recursive https://github.com/yuuichieguchi/Phollama.git
cd Phollama
make -j
make test
```

For fast iteration without `llama.cpp`:

```sh
make photon-only
make test-photon-only
```

## Coding Standards

- **Standard**: Modern C++20 (`-std=c++20`).
- **Zero Warnings**: All code must compile cleanly under `-Wall -Wextra -Wpedantic`.
- **Zero Runtime Dependencies**: Do not add Python, Node.js, or external shared-library requirements to the core runtime.
- **Security**: Keep localhost-only defaults, constant-time secret comparisons, DNS-rebinding checks, and opt-in CORS intact.

## Pull Request Checklist

1. Build cleanly with `make -j` (zero compiler warnings in modified files).
2. Pass the full test suite (`make test`).
3. Verify CLI smoke tests (`Phollama doctor`, `Phollama connect`, `Phollama --help`).
4. Update relevant documentation (`README.md`, `docs/`) if adding CLI flags or endpoints.
5. Never fabricate benchmark numbers—only report verified measurements with exact hardware and flags.
