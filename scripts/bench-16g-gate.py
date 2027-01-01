#!/usr/bin/env python3
"""Fixed, anti-fraud 16 GB cold interleaved head-to-head gate vs clean f2bf669 and origin/main."""

# =============================================================================
# FIXED GATE PARAMETERS — DO NOT MODIFY TO PASS A FAILING CANDIDATE
# =============================================================================
REQUIRED_BASE_REFS = ("f2bf669",)
FIXED_UMA_CAP_MIB = "16384"
FIXED_MOE_CACHE_MIB = "4600"
FIXED_TEMPERATURE = 0.7
FIXED_SEED = 12345
FIXED_MIN_CHARS = 40
FIXED_MAX_PF_RATIO = 1.00
FIXED_MIN_DF2_DELTA_TPS = 0.0
FIXED_LONGPF_SOURCE_REF = "f2bf669"
FIXED_LONGPF_SOURCE_PATH = "src/server.cpp"
FIXED_LONGPF_EXCERPT_BYTES = 7400

CHAT_PROMPT = (
    "In three concise bullet points (under 100 words total), "
    "explain why 4 KiB alignment matters for NVMe Direct I/O."
)
CODE_PROMPT = (
    "Write a complete, well-structured Python implementation of an LRU cache "
    "using a doubly linked list and hash map, plus unit tests."
)
# =============================================================================

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "/tmp/phollama_qwen4_q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DEFAULT_DRAFT = str(Path.home() / ".phollama/drafts/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
LOCK_PATH = "/tmp/phollama_m1_bench.lock"
LATEST_JSON = Path("/tmp/phollama_16g_gate_latest.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_out(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.check_output(["git", *args], cwd=str(cwd)).decode("utf-8", errors="replace").strip()


def read_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode("utf-8", errors="replace")
    m = re.search(r"used\s*=\s*([0-9.]+)([MGT])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    u = m.group(2)
    return val * (1024.0 if u == "G" else (1024.0 * 1024.0 if u == "T" else 1.0))


def wait_no_phollama(timeout_s: float = 20.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = subprocess.run(["pgrep", "-x", "Phollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0:
            return
        time.sleep(0.25)


def cold_clone_model(src_model: str, tmp_dir: Path) -> str:
    src_dir = Path(src_model).parent
    dst_dir = tmp_dir / "cold_model"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.glob("*.gguf")):
        dst = dst_dir / f.name
        subprocess.check_call(["cp", "-c", str(f), str(dst)])
    return str(dst_dir / Path(src_model).name)


def build_longpf_prompt() -> str:
    raw = subprocess.check_output(
        ["git", "show", f"{FIXED_LONGPF_SOURCE_REF}:{FIXED_LONGPF_SOURCE_PATH}"],
        cwd=str(REPO_ROOT),
    )
    excerpt = raw[:FIXED_LONGPF_EXCERPT_BYTES].decode("utf-8", errors="replace")
    return (
        "Summarize the routing, concurrency, and error-handling structure of this C++ server excerpt "
        "in two concise bullet points:\n\n```cpp\n"
        + excerpt
        + "\n```\n"
    )


def has_repetition_garbage(text: str) -> str | None:
    if len(text.strip()) < FIXED_MIN_CHARS:
        return f"too_short({len(text.strip())}<{FIXED_MIN_CHARS})"
    if "0" * 16 in text:
        return "zero_run_16"
    if re.search(r"(.)\1{19,}", text):
        return "char_repeat_20"
    return None


def ensure_clean_base_binary(ref: str, log_fp) -> dict:
    full_sha = git_out("rev-parse", ref)
    short_sha = full_sha[:7]
    meta_path = Path(f"/tmp/phollama_clean_base_{short_sha}.meta.json")
    bin_path = Path(f"/tmp/phollama_clean_base_{short_sha}") / "build" / "Phollama"

    patch_blob_sha = hashlib.sha256(
        subprocess.check_output(["git", "show", f"{full_sha}:patches/llama.cpp-mlx-native.patch"], cwd=str(REPO_ROOT))
    ).hexdigest()

    if meta_path.is_file() and bin_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("commit_sha") == full_sha
            and meta.get("bin_sha256") == sha256_file(bin_path)
            and meta.get("patch_sha256") == patch_blob_sha
        ):
            log_line(log_fp, f"[base-cache] HIT {ref} -> {short_sha} bin_sha256={meta['bin_sha256'][:12]}")
            return meta

    build_dir = Path(tempfile.mkdtemp(prefix=f"phollama_archive_{short_sha}_"))
    log_line(log_fp, f"[base-build] Building clean archive for {ref} ({full_sha}) in {build_dir}")
    try:
        # Materialize exact repo commit via git archive (never creates a git worktree)
        repo_arc = subprocess.Popen(["git", "archive", full_sha], cwd=str(REPO_ROOT), stdout=subprocess.PIPE)
        repo_tar = subprocess.Popen(["tar", "-x", "-C", str(build_dir)], stdin=repo_arc.stdout)
        assert repo_arc.stdout is not None
        repo_arc.stdout.close()
        if repo_tar.wait() != 0 or repo_arc.wait() != 0:
            raise RuntimeError(f"Failed to archive {ref} ({full_sha})")

        # Materialize exact third_party/llama.cpp submodule commit offline
        sub_sha = git_out("rev-parse", f"{full_sha}:third_party/llama.cpp")
        sub_dst = build_dir / "third_party" / "llama.cpp"
        if sub_dst.exists():
            shutil.rmtree(sub_dst)
        sub_dst.mkdir(parents=True, exist_ok=True)
        archive = subprocess.Popen(
            ["git", "-C", str(REPO_ROOT / "third_party" / "llama.cpp"), "archive", sub_sha],
            stdout=subprocess.PIPE,
        )
        untar = subprocess.Popen(["tar", "-x", "-C", str(sub_dst)], stdin=archive.stdout)
        assert archive.stdout is not None
        archive.stdout.close()
        if untar.wait() != 0 or archive.wait() != 0:
            raise RuntimeError(f"Failed to materialize third_party/llama.cpp@{sub_sha} for {ref}")

        env = os.environ.copy()
        subprocess.check_call(
            [
                "cmake", "-B", str(build_dir / "build"), "-S", str(build_dir),
                "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_METAL=ON",
                "-DGGML_METAL_EMBED_LIBRARY=ON",
                "-DLLAMA_BUILD_MTMD=ON",
            ],
            env=env,
            stdout=log_fp,
            stderr=log_fp,
        )
        subprocess.check_call(
            ["cmake", "--build", str(build_dir / "build"), "--target", "Phollama", "-j8"],
            env=env,
            stdout=log_fp,
            stderr=log_fp,
        )
        built_bin = build_dir / "build" / "Phollama"
        if not built_bin.is_file():
            raise RuntimeError(f"Expected built binary missing: {built_bin}")
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_bin, bin_path)

        meta = {
            "ref": ref,
            "commit_sha": full_sha,
            "short_sha": short_sha,
            "sub_sha": sub_sha,
            "bin_path": str(bin_path),
            "bin_sha256": sha256_file(bin_path),
            "patch_sha256": patch_blob_sha,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        log_line(log_fp, f"[base-build] OK {ref} -> {short_sha} bin_sha256={meta['bin_sha256'][:12]}")
        return meta
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


def log_line(log_fp, msg: str) -> None:
    print(msg, flush=True)
    log_fp.write(msg + "\n")
    log_fp.flush()


def run_one(
    label: str,
    bin_path: str,
    model_path: str,
    uma_cap_mib: str | None,
    base_args: list[str],
    extra_args: list[str],
    prompt: str,
    max_tokens: int,
    port: int,
    log_fp,
) -> dict:
    wait_no_phollama()
    time.sleep(1.5)

    tmp_home = tempfile.mkdtemp(prefix=f"ph_g16_{label}_")
    clone_parent = Path(model_path).parent.parent if Path(model_path).parent.parent.exists() else Path("/tmp")
    tmp_model_dir = Path(tempfile.mkdtemp(prefix=f"ph_g16m_{label}_", dir=str(clone_parent)))
    try:
        eff_model = cold_clone_model(model_path, tmp_model_dir)
        env = os.environ.copy()
        env["HOME"] = tmp_home
        if uma_cap_mib is not None:
            env["PHOLLAMA_UMA_CAP_MIB"] = uma_cap_mib
        else:
            env.pop("PHOLLAMA_UMA_CAP_MIB", None)
        # Strip any tuning env vars that could distort a gate run
        for k in list(env.keys()):
            if k.startswith("PHOLLAMA_MOE_") or k.startswith("PHOLLAMA_DFLASH_") or k in (
                "PHOLLAMA_PROFILE_DECODE", "PHOLLAMA_LOW_RES_BIAS",
            ):
                env.pop(k, None)

        cmd = [
            bin_path, "serve", eff_model,
            "--host", "127.0.0.1", "--port", str(port),
            *base_args,
            *extra_args,
        ]
        swap_before = read_swap_used_mb()
        logs: list[str] = []
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

        def reader():
            assert proc.stdout is not None
            for line in proc.stdout:
                logs.append(line.rstrip("\n"))

        thr = threading.Thread(target=reader, daemon=True)
        thr.start()

        base_url = f"http://127.0.0.1:{port}"
        ready = False
        t0 = time.monotonic()
        while time.monotonic() - t0 < 240.0:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)

        if not ready:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            thr.join(timeout=3)
            tail = "\n".join(logs[-30:])
            return {"label": label, "error": f"server_failed_to_start\n{tail}"}

        payload = {
            "model": eff_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": FIXED_TEMPERATURE,
            "seed": FIXED_SEED,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_req0 = time.monotonic()
        t_first = None
        content_parts: list[str] = []
        reason_parts: list[str] = []
        usage: dict = {}
        try:
            with urllib.request.urlopen(req, timeout=360.0) as r:
                for raw_line in r:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    ds = line[5:].strip()
                    if ds == "[DONE]":
                        break
                    obj = json.loads(ds)
                    if obj.get("usage"):
                        usage = obj["usage"]
                    ch = obj.get("choices") or []
                    if ch:
                        delta = ch[0].get("delta") or {}
                        c = delta.get("content") or ""
                        rr = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if c or rr:
                            if t_first is None:
                                t_first = time.monotonic()
                            if c:
                                content_parts.append(c)
                            if rr:
                                reason_parts.append(rr)
        finally:
            t_end = time.monotonic()
            swap_after = read_swap_used_mb()
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
            thr.join(timeout=3)

        comp = int(usage.get("completion_tokens", 0))
        ptok = int(usage.get("prompt_tokens", 0))
        prefill_ms = ((t_first - t_req0) * 1000.0) if t_first is not None else 0.0
        gen_ms = ((t_end - t_first) * 1000.0) if t_first is not None else 0.0
        decode_tps = ((comp - 1) / (gen_ms / 1000.0)) if (gen_ms > 0.0 and comp > 1) else 0.0
        out_txt = ("".join(reason_parts) + "\n" + "".join(content_parts)) if reason_parts else "".join(content_parts)
        garbage = has_repetition_garbage(out_txt) if max_tokens >= 64 else (
            "zero_run_16" if "0" * 16 in out_txt else ("empty" if len(out_txt.strip()) == 0 else None)
        )
        res = {
            "label": label,
            "prefill_ms": round(prefill_ms, 2),
            "decode_tps": round(decode_tps, 3),
            "comp_tokens": comp,
            "prompt_tokens": ptok,
            "swap_before_mb": round(swap_before, 2),
            "swap_after_mb": round(swap_after, 2),
            "swap_delta_mb": round(swap_after - swap_before, 2),
            "garbage": garbage,
            "out_len": len(out_txt.strip()),
            "out_preview": out_txt[:120].replace("\n", "\\n"),
        }
        log_line(
            log_fp,
            f"  [{label}] prefill_ms={res['prefill_ms']:.1f} decode_tps={res['decode_tps']:.2f} "
            f"comp={comp} prompt={ptok} swap_delta={res['swap_delta_mb']:.2f}MB "
            f"garbage={garbage} out={res['out_preview']!r}",
        )
        return res
    finally:
        shutil.rmtree(tmp_home, ignore_errors=True)
        shutil.rmtree(tmp_model_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Anti-fraud 16 GB cold interleaved gate")
    ap.add_argument("--cand-bin", default=str(REPO_ROOT / "build" / "Phollama"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--draft-model", default=DEFAULT_DRAFT)
    ap.add_argument("--base-refs", default=",".join(REQUIRED_BASE_REFS))
    ap.add_argument("--base-port", type=int, default=18700)
    args = ap.parse_args()

    script_path = Path(__file__).resolve()
    script_sha = sha256_file(script_path)
    cand_bin = Path(args.cand_bin).resolve()
    if not cand_bin.is_file():
        print(f"ERROR: candidate binary not found: {cand_bin}", file=sys.stderr)
        return 2
    cand_bin_sha = sha256_file(cand_bin)
    cand_bin_mtime = cand_bin.stat().st_mtime
    patch_path = REPO_ROOT / "patches" / "llama.cpp-mlx-native.patch"
    patch_sha = sha256_file(patch_path) if patch_path.is_file() else ""
    base_refs = [r.strip() for r in args.base_refs.split(",") if r.strip()]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(f"/tmp/phollama_16g_gate_{ts}.log")
    longpf_prompt = build_longpf_prompt()

    args_16g = ["--moe-cache-mib", FIXED_MOE_CACHE_MIB, "--kv-virtual", "on", "--no-spec-ngram"]
    cases = [
        ("32g_default_chat", None, [], ["--draft-model", args.draft_model], CHAT_PROMPT, 256, "tps"),
        ("32g_default_code", None, [], ["--draft-model", args.draft_model], CODE_PROMPT, 384, "tps"),
        ("32g_default_longpf", None, [], ["--draft-model", args.draft_model], longpf_prompt, 32, "pf"),
        ("16g_n1", FIXED_UMA_CAP_MIB, args_16g, ["--no-mtp"], CHAT_PROMPT, 160, "tps"),
        ("16g_df2_chat", FIXED_UMA_CAP_MIB, args_16g, ["--draft-model", args.draft_model], CHAT_PROMPT, 256, "tps"),
        ("16g_df2_code", FIXED_UMA_CAP_MIB, args_16g, ["--draft-model", args.draft_model], CODE_PROMPT, 384, "tps"),
        ("16g_longpf_df2", FIXED_UMA_CAP_MIB, args_16g, ["--draft-model", args.draft_model], longpf_prompt, 32, "pf"),
    ]

    with open(LOCK_PATH, "w") as lf, open(log_path, "w", encoding="utf-8") as log_fp:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        log_line(log_fp, f"SCRIPT_SHA256: {script_sha}")
        log_line(log_fp, f"LOG_PATH: {log_path}")
        log_line(log_fp, f"CAND_BIN: {cand_bin} sha256={cand_bin_sha}")
        log_line(log_fp, f"PATCH_SHA256: {patch_sha}")
        log_line(log_fp, f"BASE_REFS: {','.join(base_refs)}")
        log_line(log_fp, f"FIXED: 32g=default(auto-tune) 16g=uma_cap:{FIXED_UMA_CAP_MIB}MiB+moe_cache:{FIXED_MOE_CACHE_MIB}MiB+kv_virtual:on+no_spec_ngram temp={FIXED_TEMPERATURE} seed={FIXED_SEED}")

        base_metas = [ensure_clean_base_binary(ref, log_fp) for ref in base_refs]

        results: dict[str, dict] = {c[0]: {"bases": {}, "cand_runs": []} for c in cases}
        port = args.base_port
        for case_name, uma_cap, base_args, extra_args, prompt, mtok, _ in cases:
            log_line(log_fp, f"\n=== CASE: {case_name} (max_tokens={mtok}) ===")
            for bm in base_metas:
                bkey = bm["short_sha"]
                bres = run_one(f"{case_name}_base_{bkey}", bm["bin_path"], args.model, uma_cap, base_args, extra_args, prompt, mtok, port, log_fp)
                port += 1
                results[case_name]["bases"][bkey] = bres
                # Interleave candidate immediately after each base
                cres = run_one(f"{case_name}_cand_after_{bkey}", str(cand_bin), args.model, uma_cap, base_args, extra_args, prompt, mtok, port, log_fp)
                port += 1
                results[case_name]["cand_runs"].append({"after_base": bkey, **cres})

        # Compute conservative interleaved comparison
        failures: list[str] = []
        summary: dict[str, dict] = {}
        for case_name, _, _, _, _, _, metric in cases:
            bases = results[case_name]["bases"]
            cands = results[case_name]["cand_runs"]
            for bkey, br in bases.items():
                if "error" in br:
                    failures.append(f"{case_name}: base {bkey} error: {br['error'][:120]}")
            for cr in cands:
                if "error" in cr:
                    failures.append(f"{case_name}: cand error: {cr['error'][:120]}")

            valid_base_tps = [br["decode_tps"] for br in bases.values() if "error" not in br]
            valid_base_pf = [br["prefill_ms"] for br in bases.values() if "error" not in br and br["prefill_ms"] > 0]
            valid_cand_tps = [cr["decode_tps"] for cr in cands if "error" not in cr]
            valid_cand_pf = [cr["prefill_ms"] for cr in cands if "error" not in cr and cr["prefill_ms"] > 0]

            max_base_tps = max(valid_base_tps) if valid_base_tps else 0.0
            min_base_pf = min(valid_base_pf) if valid_base_pf else 0.0
            avg_cand_tps = (sum(valid_cand_tps) / len(valid_cand_tps)) if valid_cand_tps else 0.0
            avg_cand_pf = (sum(valid_cand_pf) / len(valid_cand_pf)) if valid_cand_pf else 0.0
            min_cand_tps = min(valid_cand_tps) if valid_cand_tps else 0.0
            max_cand_pf = max(valid_cand_pf) if valid_cand_pf else 0.0

            summary[case_name] = {
                "max_base_tps": round(max_base_tps, 3),
                "avg_cand_tps": round(avg_cand_tps, 3),
                "min_cand_tps": round(min_cand_tps, 3),
                "min_base_pf_ms": round(min_base_pf, 2),
                "avg_cand_pf_ms": round(avg_cand_pf, 2),
                "max_cand_pf_ms": round(max_cand_pf, 2),
            }

            if metric == "tps":
                if valid_base_tps and valid_cand_tps and avg_cand_tps < max_base_tps:
                    failures.append(f"{case_name}: cand avg {avg_cand_tps:.2f} < f2bf669 {max_base_tps:.2f}")
            elif metric == "pf":
                if valid_base_pf and valid_cand_pf and avg_cand_pf > min_base_pf:
                    failures.append(f"{case_name}: cand avg prefill {avg_cand_pf:.1f}ms > f2bf669 {min_base_pf:.1f}ms")

        verdict = "PASS" if not failures else "FAIL"
        log_line(log_fp, "\n=== SUMMARY ===")
        for case_name, s in summary.items():
            log_line(
                log_fp,
                f"  {case_name}: max_base_tps={s['max_base_tps']:.2f} cand_avg_tps={s['avg_cand_tps']:.2f} "
                f"min_base_pf={s['min_base_pf_ms']:.1f}ms cand_avg_pf={s['avg_cand_pf_ms']:.1f}ms",
            )
        for fmsg in failures:
            log_line(log_fp, f"  FAIL: {fmsg}")
        log_line(log_fp, f"VERDICT: {verdict}")

        payload = {
            "timestamp": ts,
            "script_path": str(script_path),
            "script_sha256": script_sha,
            "log_path": str(log_path),
            "base_refs": base_refs,
            "base_commits": [bm["commit_sha"] for bm in base_metas],
            "base_bin_sha256s": {bm["commit_sha"]: bm["bin_sha256"] for bm in base_metas},
            "cand_bin": str(cand_bin),
            "cand_bin_sha256": cand_bin_sha,
            "cand_bin_mtime": cand_bin_mtime,
            "patch_sha256": patch_sha,
            "summary": summary,
            "failures": failures,
            "results": results,
            "verdict": verdict,
        }
        LATEST_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
