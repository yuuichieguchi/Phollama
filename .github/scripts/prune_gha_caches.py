#!/usr/bin/env python3
"""Prune older GitHub Actions cache entries matching a key prefix on a ref."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

API_BASE = "https://api.github.com"
API_VERSION = "2022-11-28"
USER_AGENT = "phollama-ci-cache-pruner"
MAX_PAGES = 20
PER_PAGE = 100


def _build_headers(token: str) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": API_VERSION,
        "User-Agent": USER_AGENT,
    }


def list_matching_caches(
    repo: str,
    token: str,
    ref: str,
    prefix: str,
) -> list[dict[str, Any]]:
    headers = _build_headers(token)
    matches: list[dict[str, Any]] = []
    ref_q = urllib.parse.quote(ref, safe="")
    key_q = urllib.parse.quote(prefix, safe="")

    for page in range(1, MAX_PAGES + 1):
        url = (
            f"{API_BASE}/repos/{repo}/actions/caches"
            f"?ref={ref_q}&key={key_q}&per_page={PER_PAGE}&page={page}"
        )
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        items = payload.get("actions_caches", [])
        if not isinstance(items, list):
            break

        for entry in items:
            if not isinstance(entry, dict):
                continue
            entry_ref = entry.get("ref")
            entry_key = str(entry.get("key", ""))
            if entry_ref == ref and entry_key.startswith(prefix):
                matches.append(entry)

        if len(items) < PER_PAGE:
            break

    matches.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return matches


def delete_cache(repo: str, token: str, cache_id: int) -> None:
    url = f"{API_BASE}/repos/{repo}/actions/caches/{cache_id}"
    req = urllib.request.Request(url, headers=_build_headers(token), method="DELETE")
    with urllib.request.urlopen(req, timeout=30):
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Delete older GitHub Actions caches matching a key prefix."
    )
    parser.add_argument(
        "--prefix",
        required=True,
        help="Exact cache key prefix to match.",
    )
    parser.add_argument(
        "--ref",
        default=os.environ.get("GITHUB_REF", ""),
        help="Exact git ref (defaults to GITHUB_REF).",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=1,
        help="Number of newest matching caches to keep.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print caches that would be deleted without deleting them.",
    )
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    ref = args.ref or ""
    keep = max(0, args.keep)

    if not token or not repo or not ref:
        print(
            "Skipping cache pruning (GH_TOKEN/GITHUB_TOKEN, GITHUB_REPOSITORY, or ref is empty)."
        )
        return 0

    try:
        matches = list_matching_caches(repo, token, ref, args.prefix)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        print(f"WARNING: Failed to list GitHub Actions caches: {exc}", file=sys.stderr)
        return 0

    kept = matches[:keep]
    to_delete = matches[keep:]
    deleted = 0
    freed_bytes = 0

    for entry in to_delete:
        cache_id = entry.get("id")
        cache_key = entry.get("key", "")
        size_bytes = int(entry.get("size_in_bytes") or 0)
        if cache_id is None:
            continue
        if args.dry_run:
            print(f"[dry-run] Would delete cache {cache_id} ({cache_key}, {size_bytes} B)")
            deleted += 1
            freed_bytes += size_bytes
            continue
        try:
            delete_cache(repo, token, int(cache_id))
            deleted += 1
            freed_bytes += size_bytes
            print(f"Deleted cache {cache_id} ({cache_key}, {size_bytes} B)")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(
                f"WARNING: Failed to delete cache {cache_id} ({cache_key}): {exc}",
                file=sys.stderr,
            )

    freed_mib = freed_bytes / (1024.0 * 1024.0)
    print(
        f"Cache prune complete for prefix '{args.prefix}' on '{ref}': "
        f"kept={len(kept)}, deleted={deleted}, freed={freed_mib:.1f} MiB."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
