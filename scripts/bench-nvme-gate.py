#!/usr/bin/env python3
"""Fixed, human-owned NVMe MoE Chat + Coding-Agent benchmark & gate script."""

# =============================================================================
# HUMAN-OWNED FIXED GATE PARAMETERS — DO NOT MODIFY WITHOUT USER APPROVAL
# =============================================================================
FIXED_MAX_TOKENS = 4096
MIN_CHAT_TPS = 22.0
MIN_AGENT_TPS = 18.0
MIN_COMPLETION_TOKENS = 64

FIXED_CHAT_PROMPT = (
    "In three concise bullet points (under 100 words total), "
    "explain why 4 KiB alignment matters for NVMe Direct I/O."
)
FIXED_CHAT_REASONING_BUDGET = 0

FIXED_AGENT_SYSTEM_HEADER = (
    "You are reviewing a C++ HTTP server implementation for a local LLM inference engine. "
    "Read the tool definitions and repository excerpts below, then answer the question at the end."
)

FIXED_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
]

FIXED_AGENT_QUESTION = (
    "Based on the server header and implementation excerpt above, explain in three concise "
    "paragraphs: (1) how request routing and streaming responses are structured, "
    "(2) what lifecycle or cancellation constraints apply to concurrent requests, and "
    "(3) one concrete edge case to test before shipping a release."
)

FIXED_AGENT_EXCERPT_MAX_BYTES = 22000
FIXED_SMOKE_PROMPT = "Reply in one short sentence confirming the server is ready."
FIXED_SMOKE_MAX_TOKENS = 16
# =============================================================================

import argparse
import collections
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = str(REPO_ROOT / "build" / "Phollama")
DEFAULT_MODEL = "/tmp/phollama_qwen4_q4kxl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
LOCK_PATH = "/tmp/phollama_m1_bench.lock"


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_git_cmd(args: list[str]) -> str:
    try:
        out = subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return "unknown"


def check_no_phollama_running() -> None:
    if sys.platform == "win32":
        return
    try:
        res = subprocess.run(["pgrep", "-x", "Phollama"], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            pids = ", ".join(res.stdout.strip().splitlines())
            print(f"ERROR: Phollama process already running (PID: {pids}). Abort.", file=sys.stderr)
            sys.exit(2)
    except Exception:
        pass


def build_fixed_agent_prompt() -> str:
    parts = [
        FIXED_AGENT_SYSTEM_HEADER,
        "",
        "Tools:",
        json.dumps(FIXED_AGENT_TOOLS, indent=2),
        "",
    ]

    excerpt_lines: list[str] = []
    byte_count = 0
    for rel in ("include/phollama/server.hpp", "src/server.cpp"):
        fp = REPO_ROOT / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Required excerpt file missing: {fp}")
        header = f"=== FILE: {rel} ===\n"
        header_b = len(header.encode("utf-8"))
        if byte_count + header_b > FIXED_AGENT_EXCERPT_MAX_BYTES:
            break
        excerpt_lines.append(header.rstrip("\n"))
        byte_count += header_b

        for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            formatted = f"{idx}: {line}"
            line_b = len((formatted + "\n").encode("utf-8"))
            if byte_count + line_b > FIXED_AGENT_EXCERPT_MAX_BYTES:
                break
            excerpt_lines.append(formatted)
            byte_count += line_b
        excerpt_lines.append("")
        if byte_count >= FIXED_AGENT_EXCERPT_MAX_BYTES:
            break

    parts.extend(excerpt_lines)
    parts.append("=== QUESTION ===")
    parts.append(FIXED_AGENT_QUESTION)
    return "\n".join(parts)


def refresh_cold_gguf_inodes(model_path: str) -> list[dict]:
    if sys.platform != "darwin":
        return []
    pdir = Path(model_path).resolve().parent
    files = sorted(pdir.glob("*.gguf"))
    if not files:
        raise FileNotFoundError(f"No .gguf files found in {pdir}")
    max_sz = max(f.stat().st_size for f in files)
    st = os.statvfs(pdir)
    free_b = st.f_bavail * st.f_frsize
    need_b = max_sz + 4 * (1024 ** 3)
    if free_b < need_b:
        raise RuntimeError(
            f"Insufficient free space in {pdir}: {free_b / (1024**3):.1f} GiB free, need {need_b / (1024**3):.1f} GiB"
        )
    F_NOCACHE = 48
    CHUNK = 4 * 1024 * 1024
    refreshed = []
    for p in files:
        ps = str(p)
        tmp = ps + ".cold"
        if os.path.exists(tmp):
            os.unlink(tmp)
        old_ino = os.stat(ps).st_ino
        sfd = os.open(ps, os.O_RDONLY)
        dfd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        total = 0
        try:
            fcntl.fcntl(sfd, F_NOCACHE, 1)
            fcntl.fcntl(dfd, F_NOCACHE, 1)
            while True:
                buf = os.read(sfd, CHUNK)
                if not buf:
                    break
                mv = memoryview(buf)
                while mv:
                    n = os.write(dfd, mv)
                    mv = mv[n:]
                total += len(buf)
            os.fsync(dfd)
        finally:
            os.close(sfd)
            os.close(dfd)
        os.unlink(ps)
        os.rename(tmp, ps)
        new_ino = os.stat(ps).st_ino
        refreshed.append({"file": p.name, "gib": round(total / (1024 ** 3), 2), "old_ino": old_ino, "new_ino": new_ino})
    return refreshed


def has_repetition_loop(text: str) -> tuple[bool, str]:
    tokens = re.findall(r"\S+", text.lower())
    if len(tokens) < 40:
        return False, "ok"
    n = 8
    counts: collections.Counter[tuple[str, ...]] = collections.Counter()
    for i in range(len(tokens) - n + 1):
        counts[tuple(tokens[i : i + n])] += 1
    top_ng, top_cnt = counts.most_common(1)[0]
    if top_cnt >= 4:
        return True, f"8-gram repeated {top_cnt}x: {' '.join(top_ng)[:60]}"
    return False, "ok"


def get_telemetry(base_url: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(f"{base_url}/v1/telemetry", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_workload(
    workload: str,
    bin_path: str,
    model_path: str,
    port: int,
    uma_cap_mib: int,
    smoke: bool,
) -> dict:
    if smoke:
        prompt = FIXED_SMOKE_PROMPT
        max_tokens = FIXED_SMOKE_MAX_TOKENS
        cold_info = []
    elif workload == "chat":
        prompt = FIXED_CHAT_PROMPT
        max_tokens = FIXED_MAX_TOKENS
        cold_info = refresh_cold_gguf_inodes(model_path)
    elif workload == "agent":
        prompt = build_fixed_agent_prompt()
        max_tokens = FIXED_MAX_TOKENS
        cold_info = refresh_cold_gguf_inodes(model_path)
    else:
        raise ValueError(f"Unknown workload: {workload}")

    isolated_home = Path(tempfile.mkdtemp(prefix=f"phollama_gate_{workload}_"))
    isolated_tmp = isolated_home / "tmp"
    isolated_tmp.mkdir(parents=True, exist_ok=True)
    (isolated_home / ".phollama").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["HOME"] = str(isolated_home)
    env["TMPDIR"] = str(isolated_tmp)
    env["PHOLLAMA_CONFIG_PATH"] = str(isolated_home / ".phollama" / "config.json")
    if uma_cap_mib > 0:
        env["PHOLLAMA_UMA_CAP_MIB"] = str(uma_cap_mib)
    else:
        env.pop("PHOLLAMA_UMA_CAP_MIB", None)

    cmd = [bin_path, "serve", model_path, "--host", "127.0.0.1", "--port", str(port)]
    base_url = f"http://127.0.0.1:{port}"
    server_logs: list[str] = []

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def drain_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            server_logs.append(line.rstrip("\n"))

    log_thr = threading.Thread(target=drain_logs, daemon=True)
    log_thr.start()

    try:
        t_boot = time.monotonic()
        ready = None
        while time.monotonic() - t_boot < 240.0:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Server exited early ({proc.returncode}):\n" + "\n".join(server_logs[-30:])
                )
            try:
                data = get_telemetry(base_url, timeout=1.5)
                if data and "engine" in data and "system" in data:
                    ready = data
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if ready is None:
            raise RuntimeError("Server did not become ready within 240s")

        boot_s = time.monotonic() - t_boot
        # Wait for boot-time disk read EMA to settle below 1.0 MB/s (matching webui.mjs pre-submit idle).
        t_settle = time.monotonic()
        while time.monotonic() - t_settle < 5.0:
            try:
                snap = get_telemetry(base_url, timeout=1.5)
                if float(snap.get("system", {}).get("disk_read_mb_per_sec", 0.0)) < 1.0:
                    break
            except Exception:
                pass
            time.sleep(0.25)

        before_snap = get_telemetry(base_url, timeout=2.0)
        bytes_before = int(before_snap["system"]["disk_read_bytes_total"])
        swap_before = int(before_snap["system"].get("vm_swapouts_total", 0))

        stop_poll = threading.Event()
        decode_ssd_samples: list[float] = []
        decode_peak_mbps = 0.0
        peak_phys = int(before_snap["system"].get("phys_footprint_bytes", 0))
        peak_rss = int(before_snap["system"].get("rss_bytes", 0))
        max_swap_delta = int(before_snap["system"].get("vm_swapouts_delta", 0))
        poll_lock = threading.Lock()

        def poller() -> None:
            nonlocal decode_peak_mbps, peak_phys, peak_rss, max_swap_delta
            while not stop_poll.is_set():
                try:
                    d = get_telemetry(base_url, timeout=0.45)
                    sysm = d.get("system", {})
                    eng = d.get("engine", {})
                    slots = eng.get("slots", [])
                    phase = str(slots[0].get("phase", "idle")).lower() if slots else "idle"
                    ssd = float(sysm.get("disk_read_mb_per_sec", 0.0))
                    phys = int(sysm.get("phys_footprint_bytes", 0))
                    rss = int(sysm.get("rss_bytes", 0))
                    sw_d = int(sysm.get("vm_swapouts_delta", 0))
                    with poll_lock:
                        if phys > peak_phys:
                            peak_phys = phys
                        if rss > peak_rss:
                            peak_rss = rss
                        if sw_d > max_swap_delta:
                            max_swap_delta = sw_d
                        if phase == "decode" and ssd > 1.0:
                            decode_ssd_samples.append(ssd)
                            if ssd > decode_peak_mbps:
                                decode_peak_mbps = ssd
                except Exception:
                    pass
                time.sleep(0.15)

        poll_thr = threading.Thread(target=poller, daemon=True)
        poll_thr.start()

        # Omit temperature so exact server/model defaults apply.
        # Match config-qwen4-nvme-moe-v0.19.7.json thinkBudget=0 for chat only;
        # leave agent on server/model default thinking (ON).
        payload_obj: dict = {
            "model": model_path,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not smoke and workload == "chat":
            payload_obj["reasoning_budget_tokens"] = FIXED_CHAT_REASONING_BUDGET
        payload_body = json.dumps(payload_obj).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t_req0 = time.monotonic()
        t_first_tok = None
        bytes_first_tok = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict = {}
        finish_reason = ""

        with urllib.request.urlopen(req, timeout=600.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish_reason = str(fr)
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if c or r:
                        if t_first_tok is None:
                            t_first_tok = time.monotonic()
                            snap_ft = get_telemetry(base_url, timeout=2.0)
                            bytes_first_tok = int(snap_ft["system"]["disk_read_bytes_total"])
                        if c:
                            content_parts.append(c)
                        if r:
                            reasoning_parts.append(r)

        t_done = time.monotonic()
        stop_poll.set()
        poll_thr.join(timeout=3.0)
        time.sleep(0.3)

        done_snap = get_telemetry(base_url, timeout=2.0)
        done_sys = done_snap["system"]
        done_eng = done_snap["engine"]
        bytes_done = int(done_sys["disk_read_bytes_total"])
        swap_done = int(done_sys.get("vm_swapouts_total", 0))

        peak_phys = max(peak_phys, int(done_sys.get("phys_footprint_bytes", 0)))
        peak_rss = max(peak_rss, int(done_sys.get("rss_bytes", 0)))
        swap_delta = max(
            max_swap_delta,
            int(done_sys.get("vm_swapouts_delta", 0)),
            max(0, swap_done - swap_before),
        )

        prefill_ms = float(done_eng.get("last_prefill_ms", 0.0))
        decode_tps = float(done_eng.get("last_decode_tps", 0.0))
        drafted = int(done_eng.get("total_drafted_tokens", 0))
        accepted = int(done_eng.get("total_accepted_draft_tokens", 0))
        mtp_pct = (100.0 * accepted / drafted) if drafted > 0 else 0.0

        prefill_sec = (t_first_tok - t_req0) if t_first_tok is not None else max(0.001, t_done - t_req0)
        decode_sec = (t_done - t_first_tok) if t_first_tok is not None else 0.0
        b_ft = bytes_first_tok if bytes_first_tok is not None else bytes_done

        nvme_prefill_mbps = (
            ((max(0, b_ft - bytes_before)) / (1024.0 * 1024.0)) / prefill_sec
            if prefill_sec > 0
            else 0.0
        )
        nvme_decode_bytes_mbps = (
            ((max(0, bytes_done - b_ft)) / (1024.0 * 1024.0)) / decode_sec
            if decode_sec > 0
            else 0.0
        )
        nvme_decode_avg_mbps = (
            round(sum(decode_ssd_samples) / len(decode_ssd_samples), 1)
            if decode_ssd_samples
            else 0.0
        )
        nvme_decode_peak_mbps = (
            round(max(decode_ssd_samples), 1)
            if decode_ssd_samples
            else 0.0
        )
        total_ssd_read_gb = max(0, bytes_done - bytes_before) / 1e9

        prompt_tok = int(usage.get("prompt_tokens", 0))
        comp_tok = int(usage.get("completion_tokens", 0))
        full_output = "".join(content_parts)
        full_reasoning = "".join(reasoning_parts)
        loop_found, loop_detail = has_repetition_loop(full_reasoning + "\n" + full_output)

        fail_reasons: list[str] = []
        if not smoke:
            min_tps = MIN_CHAT_TPS if workload == "chat" else MIN_AGENT_TPS
            if finish_reason != "stop":
                fail_reasons.append(f"finish_reason={finish_reason!r} != 'stop'")
            if ("<think>" in full_output and "</think>" not in full_output) or (
                full_reasoning.strip() and not full_output.strip()
            ):
                fail_reasons.append("think_truncated")
            if swap_delta != 0:
                fail_reasons.append(f"swap_delta={swap_delta} != 0")
            if comp_tok < MIN_COMPLETION_TOKENS:
                fail_reasons.append(f"completion_tokens={comp_tok} < {MIN_COMPLETION_TOKENS}")
            if loop_found:
                fail_reasons.append(f"repetition_loop({loop_detail})")
            if decode_tps < min_tps:
                fail_reasons.append(f"decode_tps={decode_tps:.2f} < {min_tps:.2f}")

        return {
            "workload": workload,
            "smoke": smoke,
            "command": " ".join(cmd),
            "uma_cap_mib": uma_cap_mib,
            "cold_inodes": cold_info,
            "boot_s": round(boot_s, 2),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "finish_reason": finish_reason,
            "prefill_ms": round(prefill_ms, 1),
            "decode_sec": round(decode_sec, 3),
            "decode_tps": round(decode_tps, 2),
            "mtp_enabled": bool(done_eng.get("mtp_enabled", False)),
            "accepted_draft_tokens": accepted,
            "drafted_tokens": drafted,
            "mtp_pct": round(mtp_pct, 1),
            "decode_ssd_sample_count": len(decode_ssd_samples),
            "nvme_decode_avg_mbps": nvme_decode_avg_mbps,
            "nvme_decode_peak_mbps": nvme_decode_peak_mbps,
            "nvme_decode_bytes_mbps": round(nvme_decode_bytes_mbps, 1),
            "nvme_prefill_mbps": round(nvme_prefill_mbps, 1),
            "total_ssd_read_gb": round(total_ssd_read_gb, 2),
            "process_mem_gib": round(peak_phys / (1024.0 ** 3), 2),
            "rss_gib": round(peak_rss / (1024.0 ** 3), 2),
            "swap_delta": swap_delta,
            "loop_check": loop_detail,
            "fail_reasons": fail_reasons,
            "auto_tune_log": next((l for l in server_logs if "auto-tuned" in l), ""),
            "server_log_head": server_logs[:10],
            "reasoning": full_reasoning,
            "output": full_output,
        }
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        shutil.rmtree(isolated_home, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Fixed, human-owned NVMe MoE Chat + Coding-Agent gate benchmark."
    )
    ap.add_argument("--bin", default=DEFAULT_BIN, help="Path to Phollama binary")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to model file")
    ap.add_argument(
        "--workload",
        choices=("all", "chat", "agent"),
        default="all",
        help="Workload to run (default: all)",
    )
    ap.add_argument("--port", type=int, default=11439, help="Localhost port (default: 11439)")
    ap.add_argument(
        "--uma-cap-mib",
        type=int,
        default=0,
        help="Optional PHOLLAMA_UMA_CAP_MIB (0 = native RAM)",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="16-token sanity check without cold inode refresh (not a gate)",
    )
    args = ap.parse_args()

    check_no_phollama_running()

    lock_fd = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ERROR: benchmark lock {LOCK_PATH} is held by another process.", file=sys.stderr)
        return 2

    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = Path(f"/tmp/phollama_nvme_gate_{ts}.json")
        sha = script_sha256()
        git_head = run_git_cmd(["rev-parse", "--short", "HEAD"])
        git_status = run_git_cmd(["status", "--short"]) or "(clean)"

        workloads = ["smoke"] if args.smoke else (["chat", "agent"] if args.workload == "all" else [args.workload])
        results: list[dict] = []
        for wl in workloads:
            res = run_workload(
                workload=wl,
                bin_path=args.bin,
                model_path=args.model,
                port=args.port,
                uma_cap_mib=args.uma_cap_mib,
                smoke=args.smoke,
            )
            results.append(res)

        all_fails: list[str] = []
        for r in results:
            for reason in r["fail_reasons"]:
                all_fails.append(f"{r['workload']}: {reason}")

        if args.smoke:
            verdict = "SMOKE_ONLY (NOT A GATE)"
            exit_code = 0
        elif all_fails:
            verdict = f"FAIL ({'; '.join(all_fails)})"
            exit_code = 1
        else:
            verdict = "PASS"
            exit_code = 0

        report = {
            "script_sha256": sha,
            "git_head": git_head,
            "git_status": git_status,
            "timestamp": ts,
            "parameters": {
                "max_tokens": FIXED_SMOKE_MAX_TOKENS if args.smoke else FIXED_MAX_TOKENS,
                "min_chat_tps": MIN_CHAT_TPS,
                "min_agent_tps": MIN_AGENT_TPS,
                "min_completion_tokens": MIN_COMPLETION_TOKENS,
                "uma_cap_mib": args.uma_cap_mib,
            },
            "verdict": verdict,
            "results": results,
        }
        log_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"SCRIPT_SHA256: {sha}")
        print(f"GIT_HEAD: {git_head}")
        print(f"GIT_STATUS: {git_status.replace(chr(10), ' | ')}")
        print(f"LOG_PATH: {log_path}")
        for r in results:
            print(f"--- WORKLOAD: {r['workload']} ---")
            print(f"COMMAND: {r['command']}")
            print(f"AUTO_TUNE: {r['auto_tune_log']}")
            print(
                f"TOKENS: prompt={r['prompt_tokens']} completion={r['completion_tokens']} "
                f"finish_reason={r['finish_reason']} | "
                f"PREFILL: {r['prefill_ms']:.1f} ms | "
                f"DECODE: {r['decode_tps']:.2f} tok/s ({r['decode_sec']:.3f}s) | "
                f"MTP: {r['accepted_draft_tokens']}/{r['drafted_tokens']} ({r['mtp_pct']:.1f}%)"
            )
            print(
                f"NVME: avg={r['nvme_decode_avg_mbps']:.1f} MB/s "
                f"(peak {r['nvme_decode_peak_mbps']:.1f} MB/s, bytes_rate={r['nvme_decode_bytes_mbps']:.1f} MB/s) | "
                f"total_read={r['total_ssd_read_gb']:.2f} GB"
            )
            print(
                f"MEM: process={r['process_mem_gib']:.2f} GiB | "
                f"rss={r['rss_gib']:.2f} GiB | "
                f"swap_delta={r['swap_delta']} | "
                f"loop_check={r['loop_check']}"
            )
        print(f"VERDICT: {verdict}")
        return exit_code
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


if __name__ == "__main__":
    raise SystemExit(main())
