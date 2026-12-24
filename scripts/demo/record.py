#!/usr/bin/env python3
"""Record a real-time (1.0x) split-pane Phollama serve --tui + chat session."""

from __future__ import annotations

import argparse
import codecs
import copy
import errno
import fcntl
import json
import os
import pty
import re
import select
import shlex
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ANSI_16 = (
    "#1e222a",
    "#f38ba8",
    "#a6e3a1",
    "#f9e2af",
    "#89b4fa",
    "#cba6f7",
    "#94e2d5",
    "#cdd6f4",
    "#585b70",
    "#f38ba8",
    "#a6e3a1",
    "#f9e2af",
    "#89b4fa",
    "#cba6f7",
    "#94e2d5",
    "#ffffff",
)


def color256_to_hex(idx: int) -> str:
    idx &= 0xFF
    if idx < 16:
        return ANSI_16[idx]
    if idx < 232:
        offset = idx - 16
        r = offset // 36
        g = (offset % 36) // 6
        b = offset % 6
        ch = lambda v: 0 if v == 0 else 55 + v * 40
        return f"#{ch(r):02x}{ch(g):02x}{ch(b):02x}"
    gray = 8 + (idx - 232) * 10
    return f"#{gray:02x}{gray:02x}{gray:02x}"


def char_cell_width(ch: str) -> int:
    cp = ord(ch)
    if cp < 32 or cp == 0x7F:
        return 0
    if 0x2500 <= cp <= 0x259F:
        # Box-drawing & block elements are 1 cell wide in monospace terminals.
        return 1
    if (0x1F300 <= cp <= 0x1FAFF) or (0x2600 <= cp <= 0x27BF):
        return 2
    eaw = unicodedata.east_asian_width(ch)
    if eaw in ("W", "F"):
        return 2
    return 1


@dataclass
class Cell:
    ch: str = " "
    width: int = 1
    fg: str = ""
    bg: str = ""
    bold: bool = False
    dim: bool = False
    italic: bool = False
    underline: bool = False
    inverse: bool = False


class VirtualTerminal:
    """Minimal ANSI/TrueColor VT100 terminal emulator for PTY capture."""

    def __init__(self, cols: int = 80, rows: int = 34, on_query=None) -> None:
        self.cols = cols
        self.rows = rows
        self.on_query = on_query
        self.lock = threading.Lock()
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")

        self.main_grid = self._blank_grid()
        self.alt_grid = self._blank_grid()
        self.using_alt = False
        self.grid = self.main_grid

        self.cx = 0
        self.cy = 0
        self.wrap_pending = False
        self.saved_cursor = (0, 0)

        self.fg = ""
        self.bg = ""
        self.bold = False
        self.dim = False
        self.italic = False
        self.underline = False
        self.inverse = False
        self.cursor_visible = True

        self.sync_active = False
        self.sync_started_at = 0.0
        self._committed_snapshot: dict[str, Any] | None = None

        self._state = "NORMAL"  # NORMAL, ESC, CSI, OSC, OSC_ESC
        self._csi_buf = ""
        self._osc_buf = ""

    def _blank_cell(self) -> Cell:
        return Cell(ch=" ", width=1)

    def _blank_row(self) -> list[Cell]:
        return [self._blank_cell() for _ in range(self.cols)]

    def _blank_grid(self) -> list[list[Cell]]:
        return [self._blank_row() for _ in range(self.rows)]

    def feed_bytes(self, data: bytes) -> None:
        text = self.utf8.decode(data, final=False)
        if not text:
            return
        with self.lock:
            for ch in text:
                self._process_char(ch)
            if not self.sync_active:
                self._committed_snapshot = self._build_snapshot_locked()
            elif time.monotonic() - self.sync_started_at > 0.25:
                # Safety valve in case an app forgets ?2026l
                self.sync_active = False
                self._committed_snapshot = self._build_snapshot_locked()

    def _scroll_up(self) -> None:
        self.grid.pop(0)
        self.grid.append(self._blank_row())

    def _newline(self) -> None:
        self.wrap_pending = False
        if self.cy + 1 >= self.rows:
            self._scroll_up()
            self.cy = self.rows - 1
        else:
            self.cy += 1

    def _put_char(self, ch: str) -> None:
        w = char_cell_width(ch)
        if w == 0:
            return
        if self.wrap_pending:
            self.cx = 0
            self._newline()
        if w == 2 and self.cx >= self.cols - 1:
            self.grid[self.cy][self.cx] = self._blank_cell()
            self.cx = 0
            self._newline()

        row = self.grid[self.cy]
        # Clean split double-width neighbor if overwriting right half
        if row[self.cx].width == 0 and self.cx > 0:
            row[self.cx - 1] = self._blank_cell()
        if w == 1 and self.cx + 1 < self.cols and row[self.cx + 1].width == 0:
            row[self.cx + 1] = self._blank_cell()

        row[self.cx] = Cell(
            ch=ch,
            width=w,
            fg=self.fg,
            bg=self.bg,
            bold=self.bold,
            dim=self.dim,
            italic=self.italic,
            underline=self.underline,
            inverse=self.inverse,
        )
        if w == 2 and self.cx + 1 < self.cols:
            row[self.cx + 1] = Cell(
                ch="",
                width=0,
                fg=self.fg,
                bg=self.bg,
                bold=self.bold,
                dim=self.dim,
                italic=self.italic,
                underline=self.underline,
                inverse=self.inverse,
            )

        if self.cx + w >= self.cols:
            self.cx = self.cols - 1
            self.wrap_pending = True
        else:
            self.cx += w

    def _process_char(self, ch: str) -> None:
        st = self._state
        if st == "NORMAL":
            if ch == "\x1b":
                self._state = "ESC"
            elif ch == "\r":
                self.cx = 0
                self.wrap_pending = False
            elif ch == "\n":
                self.cx = 0
                self._newline()
            elif ch == "\x08":
                self.wrap_pending = False
                if self.cx > 0:
                    self.cx -= 1
            elif ch == "\t":
                self.wrap_pending = False
                nxt = min(self.cols - 1, ((self.cx // 8) + 1) * 8)
                self.cx = nxt
            elif ord(ch) >= 32:
                self._put_char(ch)
            return

        if st == "ESC":
            if ch == "[":
                self._state = "CSI"
                self._csi_buf = ""
            elif ch == "]":
                self._state = "OSC"
                self._osc_buf = ""
            elif ch == "7":
                self.saved_cursor = (self.cx, self.cy)
                self._state = "NORMAL"
            elif ch == "8":
                self.cx, self.cy = self.saved_cursor
                self.wrap_pending = False
                self._state = "NORMAL"
            elif ch in ("(", ")", "*", "+"):
                # Character set designation takes 1 more byte; drop back gracefully
                self._state = "ESC_SKIP1"
            else:
                self._state = "NORMAL"
            return

        if st == "ESC_SKIP1":
            self._state = "NORMAL"
            return

        if st == "OSC":
            if ch == "\x07":
                self._handle_osc(self._osc_buf)
                self._state = "NORMAL"
            elif ch == "\x1b":
                self._state = "OSC_ESC"
            elif len(self._osc_buf) < 512:
                self._osc_buf += ch
            else:
                self._state = "NORMAL"
            return

        if st == "OSC_ESC":
            if ch == "\\":
                self._handle_osc(self._osc_buf)
            self._state = "NORMAL"
            return

        if st == "CSI":
            if 0x40 <= ord(ch) <= 0x7E:
                self._handle_csi(self._csi_buf, ch)
                self._state = "NORMAL"
            elif len(self._csi_buf) < 128:
                self._csi_buf += ch
            else:
                self._state = "NORMAL"
            return

    def _handle_osc(self, body: str) -> None:
        if body == "11;?" and self.on_query is not None:
            self.on_query(b"\x1b]11;rgb:1f1f/1e1e/2d2d\x1b\\")

    def _parse_params(self, raw: str, default: int = 0) -> list[int]:
        if not raw:
            return [default]
        out: list[int] = []
        for part in raw.split(";"):
            if part == "":
                out.append(default)
            else:
                try:
                    out.append(int(part))
                except ValueError:
                    out.append(default)
        return out

    def _handle_csi(self, raw: str, final: str) -> None:
        private = raw.startswith("?")
        body = raw[1:] if private else raw

        if private:
            modes = self._parse_params(body, 0)
            enable = final == "h"
            disable = final == "l"
            if enable or disable:
                for m in modes:
                    if m == 25:
                        self.cursor_visible = enable
                    elif m == 1049:
                        if enable and not self.using_alt:
                            self.using_alt = True
                            self.alt_grid = self._blank_grid()
                            self.grid = self.alt_grid
                            self.cx = 0
                            self.cy = 0
                            self.wrap_pending = False
                        elif disable and self.using_alt:
                            self.using_alt = False
                            self.grid = self.main_grid
                            self.wrap_pending = False
                    elif m == 2026:
                        if enable:
                            self.sync_active = True
                            self.sync_started_at = time.monotonic()
                        else:
                            self.sync_active = False
                            self._committed_snapshot = self._build_snapshot_locked()
            return

        if body.endswith(" ") or body.startswith(">") or body.startswith("="):
            return

        if final in ("H", "f"):
            params = self._parse_params(body, 1)
            row = (params[0] if len(params) >= 1 else 1) - 1
            col = (params[1] if len(params) >= 2 else 1) - 1
            self.cy = max(0, min(self.rows - 1, row))
            self.cx = max(0, min(self.cols - 1, col))
            self.wrap_pending = False
        elif final == "A":
            n = max(1, self._parse_params(body, 1)[0])
            self.cy = max(0, self.cy - n)
            self.wrap_pending = False
        elif final == "B":
            n = max(1, self._parse_params(body, 1)[0])
            self.cy = min(self.rows - 1, self.cy + n)
            self.wrap_pending = False
        elif final == "C":
            n = max(1, self._parse_params(body, 1)[0])
            self.cx = min(self.cols - 1, self.cx + n)
            self.wrap_pending = False
        elif final == "D":
            n = max(1, self._parse_params(body, 1)[0])
            self.cx = max(0, self.cx - n)
            self.wrap_pending = False
        elif final == "G":
            col = max(1, self._parse_params(body, 1)[0]) - 1
            self.cx = max(0, min(self.cols - 1, col))
            self.wrap_pending = False
        elif final == "d":
            row = max(1, self._parse_params(body, 1)[0]) - 1
            self.cy = max(0, min(self.rows - 1, row))
            self.wrap_pending = False
        elif final == "J":
            mode = self._parse_params(body, 0)[0]
            if mode == 2 or mode == 3:
                for r in range(self.rows):
                    self.grid[r] = self._blank_row()
            elif mode == 0:
                for c in range(self.cx, self.cols):
                    self.grid[self.cy][c] = self._blank_cell()
                for r in range(self.cy + 1, self.rows):
                    self.grid[r] = self._blank_row()
            elif mode == 1:
                for r in range(0, self.cy):
                    self.grid[r] = self._blank_row()
                for c in range(0, self.cx + 1):
                    self.grid[self.cy][c] = self._blank_cell()
        elif final == "K":
            mode = self._parse_params(body, 0)[0]
            if mode == 2:
                self.grid[self.cy] = self._blank_row()
            elif mode == 0:
                for c in range(self.cx, self.cols):
                    self.grid[self.cy][c] = self._blank_cell()
            elif mode == 1:
                for c in range(0, self.cx + 1):
                    self.grid[self.cy][c] = self._blank_cell()
        elif final == "m":
            self._apply_sgr(self._parse_params(body, 0))
        elif final == "n" and body == "6" and self.on_query is not None:
            reply = f"\x1b[{self.cy + 1};{self.cx + 1}R".encode("ascii")
            self.on_query(reply)
        elif final == "c" and self.on_query is not None:
            self.on_query(b"\x1b[?62;22c")

    def _apply_sgr(self, params: list[int]) -> None:
        i = 0
        n = len(params)
        while i < n:
            p = params[i]
            if p == 0:
                self.fg = ""
                self.bg = ""
                self.bold = False
                self.dim = False
                self.italic = False
                self.underline = False
                self.inverse = False
            elif p == 1:
                self.bold = True
            elif p == 2:
                self.dim = True
            elif p == 3:
                self.italic = True
            elif p == 4:
                self.underline = True
            elif p == 7:
                self.inverse = True
            elif p == 22:
                self.bold = False
                self.dim = False
            elif p == 23:
                self.italic = False
            elif p == 24:
                self.underline = False
            elif p == 27:
                self.inverse = False
            elif 30 <= p <= 37:
                self.fg = ANSI_16[p - 30]
            elif p == 39:
                self.fg = ""
            elif 40 <= p <= 47:
                self.bg = ANSI_16[p - 40]
            elif p == 49:
                self.bg = ""
            elif 90 <= p <= 97:
                self.fg = ANSI_16[p - 90 + 8]
            elif 100 <= p <= 107:
                self.bg = ANSI_16[p - 100 + 8]
            elif p in (38, 48) and i + 1 < n:
                is_fg = p == 38
                kind = params[i + 1]
                if kind == 5 and i + 2 < n:
                    hx = color256_to_hex(params[i + 2])
                    if is_fg:
                        self.fg = hx
                    else:
                        self.bg = hx
                    i += 2
                elif kind == 2 and i + 4 < n:
                    r = max(0, min(255, params[i + 2]))
                    g = max(0, min(255, params[i + 3]))
                    b = max(0, min(255, params[i + 4]))
                    hx = f"#{r:02x}{g:02x}{b:02x}"
                    if is_fg:
                        self.fg = hx
                    else:
                        self.bg = hx
                    i += 4
            i += 1

    def _build_snapshot_locked(self) -> dict[str, Any]:
        lines: list[list[dict[str, Any]]] = []
        for row in self.grid:
            spans: list[dict[str, Any]] = []
            cur_style: tuple[str, str, bool, bool, bool, bool, bool] | None = None
            cur_text: list[str] = []
            for cell in row:
                if cell.width == 0:
                    continue
                style = (
                    cell.fg,
                    cell.bg,
                    cell.bold,
                    cell.dim,
                    cell.italic,
                    cell.underline,
                    cell.inverse,
                )
                if cur_style == style:
                    cur_text.append(cell.ch)
                else:
                    if cur_style is not None:
                        spans.append(self._pack_span(cur_style, "".join(cur_text)))
                    cur_style = style
                    cur_text = [cell.ch]
            if cur_style is not None:
                spans.append(self._pack_span(cur_style, "".join(cur_text)))

            while spans:
                last = spans[-1]
                if last.get("bg", "") == "" and not last.get("inverse", False):
                    trimmed = last["text"].rstrip(" ")
                    if trimmed == "":
                        spans.pop()
                        continue
                    last["text"] = trimmed
                break
            lines.append(spans)
        return {
            "lines": lines,
            "cursor": {
                "x": self.cx,
                "y": self.cy,
                "visible": self.cursor_visible,
            },
        }

    @staticmethod
    def _pack_span(style: tuple[str, str, bool, bool, bool, bool, bool], text: str) -> dict[str, Any]:
        fg, bg, bold, dim, italic, underline, inverse = style
        d: dict[str, Any] = {"text": text}
        if fg:
            d["fg"] = fg
        if bg:
            d["bg"] = bg
        if bold:
            d["bold"] = True
        if dim:
            d["dim"] = True
        if italic:
            d["italic"] = True
        if underline:
            d["underline"] = True
        if inverse:
            d["inverse"] = True
        return d

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            if self._committed_snapshot is None:
                self._committed_snapshot = self._build_snapshot_locked()
            return copy.deepcopy(self._committed_snapshot)

    def plain_lines(self) -> list[str]:
        with self.lock:
            snap = self._committed_snapshot if self._committed_snapshot is not None else self._build_snapshot_locked()
            return ["".join(s["text"] for s in row) for row in snap["lines"]]


class PtyProcess:
    """Manage a child process inside a sized PTY with live VirtualTerminal updates."""

    def __init__(self, cmd: list[str], cols: int, rows: int, env: dict[str, str], cwd: str) -> None:
        self.master_fd, self.slave_fd = pty.openpty()
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(self.slave_fd, termios.TIOCSWINSZ, winsize)
        fcntl.ioctl(self.master_fd, termios.TIOCSWINSZ, winsize)

        def write_back(payload: bytes) -> None:
            try:
                os.write(self.master_fd, payload)
            except OSError:
                pass

        self.vt = VirtualTerminal(cols=cols, rows=rows, on_query=write_back)

        def preexec() -> None:
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        self.proc = subprocess.Popen(
            cmd,
            stdin=self.slave_fd,
            stdout=self.slave_fd,
            stderr=self.slave_fd,
            env=env,
            cwd=cwd,
            preexec_fn=preexec,
            close_fds=True,
        )
        os.close(self.slave_fd)
        self.slave_fd = -1

        flags = fcntl.fcntl(self.master_fd, fcntl.F_GETFL)
        fcntl.fcntl(self.master_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                rlist, _, _ = select.select([self.master_fd], [], [], 0.05)
            except (OSError, ValueError):
                break
            if not rlist:
                continue
            try:
                chunk = os.read(self.master_fd, 65536)
            except BlockingIOError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EIO, errno.EBADF):
                    break
                continue
            if not chunk:
                break
            self.vt.feed_bytes(chunk)

    def send(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            try:
                n = os.write(self.master_fd, view)
                view = view[n:]
            except BlockingIOError:
                time.sleep(0.005)
            except OSError:
                break

    def type_text(self, text: str, delay_ms: float = 28.0) -> None:
        for ch in text:
            self.send(ch.encode("utf-8"))
            time.sleep(delay_ms / 1000.0)

    def close(self, quit_bytes: bytes | None = None) -> None:
        if quit_bytes:
            self.send(quit_bytes)
            for _ in range(25):
                if self.proc.poll() is not None:
                    break
                time.sleep(0.08)
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                self.proc.terminate()
            for _ in range(30):
                if self.proc.poll() is not None:
                    break
                time.sleep(0.1)
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                self.proc.kill()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass
        self._stop.set()
        self._reader.join(timeout=1.0)
        if self.master_fd >= 0:
            try:
                os.close(self.master_fd)
            except OSError:
                pass
            self.master_fd = -1


def http_get_json(url: str, timeout: float = 0.6) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def read_repo_version() -> str:
    ver_file = Path(__file__).resolve().parents[2] / "VERSION"
    if ver_file.is_file():
        val = ver_file.read_text(encoding="utf-8").strip().lstrip("v")
        if val:
            return val
    return "0.6.0"


def derive_short_model(model_path: str) -> str:
    parts = [p for p in Path(model_path).parts if p and p != "/"]
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return parts[-1] if parts else model_path


def main() -> int:
    default_config_path = Path(__file__).resolve().with_name("config.json")
    parser = argparse.ArgumentParser(description="Record real-time Phollama TUI + chat demo session.")
    parser.add_argument("--config", default=str(default_config_path) if default_config_path.is_file() else "", help="Path to demo config JSON")
    parser.add_argument("--bin", default="./build/Phollama", help="Path to Phollama binary")
    parser.add_argument("--model", default="", help="Model path or manifest (overrides config)")
    parser.add_argument("--model-label", default="", help="Human-readable model name (overrides config)")
    parser.add_argument("--serve-args", default="", help="Extra serve flags as shell string (overrides config)")
    parser.add_argument("--prompt", action="append", default=[], help="Prompt to type (repeatable; overrides config)")
    parser.add_argument("--version", default="", help="Override release version string (e.g. 0.6.0)")
    parser.add_argument("--port", type=int, default=11437, help="Server port")
    parser.add_argument("--out", default="dist/demo/recording.json", help="Output recording JSON path")
    parser.add_argument("--cols", type=int, default=80, help="Columns per pane")
    parser.add_argument("--rows", type=int, default=34, help="Rows per pane")
    parser.add_argument("--fps", type=int, default=30, help="Sampling rate (Hz)")
    parser.add_argument("--ready-timeout", type=float, default=180.0, help="Timeout seconds waiting for serve --tui readiness")
    parser.add_argument("--turn-timeout", type=float, default=120.0, help="Timeout seconds waiting for each chat turn")
    parser.add_argument("--chat-args", default="", help="Extra flags appended to Phollama chat")
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.config:
        cfg_file = Path(args.config)
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    model_path = args.model or str(cfg.get("model") or "/Volumes/AI/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b")
    model_label = args.model_label or str(cfg.get("modelLabel") or derive_short_model(model_path))
    short_model = derive_short_model(model_path)

    if args.serve_args:
        serve_args = shlex.split(args.serve_args)
    else:
        raw_sa = cfg.get("serveArgs")
        if isinstance(raw_sa, list):
            serve_args = [str(x) for x in raw_sa]
        elif isinstance(raw_sa, str):
            serve_args = shlex.split(raw_sa)
        else:
            serve_args = ["--fast", "--moe-quant", "q2_k"]

    prompts = list(args.prompt) if args.prompt else [str(p) for p in (cfg.get("prompts") or ["Hi", "Show a 2-line Python mmap snippet."])]
    if not prompts:
        print("ERROR: At least one prompt is required.", file=sys.stderr)
        return 1

    bin_path = str(Path(args.bin).resolve())
    if not os.path.exists(bin_path):
        print(f"ERROR: Phollama binary not found: {bin_path}", file=sys.stderr)
        return 1

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TERM"] = "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env["LANG"] = "en_US.UTF-8"

    serve_cmd = [bin_path, "serve", model_path, *serve_args]
    if "--port" not in serve_args:
        serve_cmd.extend(["--port", str(args.port)])
    if "--tui" not in serve_args:
        serve_cmd.append("--tui")
    chat_cmd = [bin_path, "chat", "--port", str(args.port)]
    if args.chat_args:
        chat_cmd.extend(shlex.split(args.chat_args))

    base_flags_str = " ".join(serve_args)
    flags_with_tui = f"{base_flags_str} --tui".strip() if "--tui" not in serve_args else base_flags_str

    repo_ver = read_repo_version()
    cli_ver = args.version.strip().lstrip("v") if args.version else ""

    left_pty: PtyProcess | None = None
    right_pty: PtyProcess | None = None
    telemetry_stop = threading.Event()
    telemetry_lock = threading.Lock()
    telemetry_state: dict[str, Any] = {
        "live_tps": 0.0,
        "last_decode_tps": 0.0,
        "phase": "idle",
        "version": cli_ver or repo_ver,
        "total_requests": 0,
        "active_slots": 0,
        "process_mem_gib": 0.0,
        "rss_gib": 0.0,
        "swap_delta": 0,
    }

    def poll_telemetry() -> None:
        url = f"http://127.0.0.1:{args.port}/v1/telemetry"
        while not telemetry_stop.is_set():
            data = http_get_json(url, timeout=0.4)
            if data is not None:
                eng = data.get("engine") or {}
                sys_m = data.get("system") or {}
                slots = eng.get("slots") or []
                slot0 = slots[0] if slots else {}
                phase = str(slot0.get("phase") or "idle")
                cur_tps = float(slot0.get("current_tok_per_sec") or 0.0)
                last_tps = float(eng.get("last_decode_tps") or 0.0)
                live = cur_tps if (phase == "decode" and cur_tps > 0.0) else (last_tps if last_tps > 0.0 else cur_tps)
                phys_gib = float(sys_m.get("phys_footprint_bytes") or 0) / (1024.0 ** 3)
                rss_gib = float(sys_m.get("rss_bytes") or 0) / (1024.0 ** 3)
                swap_d = int(sys_m.get("vm_swapouts_delta") or 0)
                with telemetry_lock:
                    telemetry_state["live_tps"] = round(live, 2)
                    telemetry_state["last_decode_tps"] = round(last_tps, 2)
                    telemetry_state["phase"] = phase
                    telemetry_state["version"] = cli_ver or str(data.get("version") or repo_ver)
                    telemetry_state["total_requests"] = int(eng.get("total_requests") or 0)
                    telemetry_state["active_slots"] = int(eng.get("active_slots") or 0)
                    if phys_gib > 0:
                        telemetry_state["process_mem_gib"] = round(phys_gib, 2)
                    if rss_gib > 0:
                        telemetry_state["rss_gib"] = round(rss_gib, 2)
                    telemetry_state["swap_delta"] = swap_d
            telemetry_stop.wait(0.10)

    try:
        print(f"[demo:record] Starting server on port {args.port} ({args.cols}x{args.rows})...", flush=True)
        left_pty = PtyProcess(serve_cmd, args.cols, args.rows, env, os.getcwd())

        deadline = time.monotonic() + args.ready_timeout
        ready = False
        while time.monotonic() < deadline:
            if left_pty.proc.poll() is not None:
                lines = "\n".join(left_pty.vt.plain_lines())
                print(f"ERROR: Phollama serve exited prematurely ({left_pty.proc.returncode}):\n{lines}", file=sys.stderr)
                return 1
            health = http_get_json(f"http://127.0.0.1:{args.port}/health", timeout=0.5)
            left_text = "\n".join(left_pty.vt.plain_lines())
            if health is not None and "Waiting for requests" in left_text:
                ready = True
                break
            time.sleep(0.25)

        if not ready:
            print("ERROR: Timed out waiting for Phollama serve --tui readiness.", file=sys.stderr)
            return 1
        time.sleep(0.4)

        print("[demo:record] Launching Phollama chat...", flush=True)
        right_pty = PtyProcess(chat_cmd, args.cols, args.rows, env, os.getcwd())

        chat_deadline = time.monotonic() + 20.0
        while time.monotonic() < chat_deadline:
            if right_pty.proc.poll() is not None:
                print("ERROR: Phollama chat exited prematurely.", file=sys.stderr)
                return 1
            if any(">>>" in ln for ln in right_pty.vt.plain_lines()):
                break
            time.sleep(0.05)
        else:
            print("ERROR: Timed out waiting for >>> prompt in Phollama chat.", file=sys.stderr)
            return 1

        tel_thread = threading.Thread(target=poll_telemetry, daemon=True)
        tel_thread.start()

        t0 = time.monotonic()
        snapshots: list[dict[str, Any]] = []
        capture_stop = threading.Event()
        interval = 1.0 / max(1, args.fps)

        def capture_loop() -> None:
            last_digest = None
            last_saved_at = -1.0
            while not capture_stop.is_set():
                now = time.monotonic()
                t_ms = int(round((now - t0) * 1000.0))
                left_snap = left_pty.vt.snapshot()
                right_snap = right_pty.vt.snapshot()
                with telemetry_lock:
                    live_tps = telemetry_state["live_tps"]
                    phase = telemetry_state["phase"]
                digest = (
                    json.dumps(left_snap, separators=(",", ":"), ensure_ascii=False)
                    + "|"
                    + json.dumps(right_snap, separators=(",", ":"), ensure_ascii=False)
                    + f"|{live_tps}|{phase}"
                )
                if digest != last_digest or (now - last_saved_at) >= 0.12:
                    snapshots.append(
                        {
                            "t_ms": t_ms,
                            "left": left_snap,
                            "right": right_snap,
                            "live_tps": live_tps,
                            "phase": phase,
                        }
                    )
                    last_digest = digest
                    last_saved_at = now
                next_wake = t0 + ((now - t0) // interval + 1) * interval
                delay = next_wake - time.monotonic()
                if delay > 0:
                    capture_stop.wait(delay)

        cap_thread = threading.Thread(target=capture_loop, daemon=True)
        cap_thread.start()

        stats_re = re.compile(
            r"prefill\s+([0-9.]+)\s*(ms|s)\s*\|\s*cached\s+([^|]+)\|\s*decode\s+([0-9.]+)\s*tok/s[^|]*(?:\|\s*[^|]*\|\s*spec\s+\d+/\d+\s+\(([0-9.]+)%\))?"
        )

        def join_wrapped_rows(raw_rows: list[str], cols: int) -> str:
            if not raw_rows:
                return ""
            parts: list[str] = [raw_rows[0].strip()]
            for j in range(len(raw_rows) - 1):
                nxt = raw_rows[j + 1].strip()
                if not nxt:
                    continue
                if len(raw_rows[j]) >= cols and not raw_rows[j + 1][:1].isspace():
                    parts.append(nxt)
                else:
                    parts.append(" " + nxt)
            return "".join(parts)

        def find_stats_matches() -> list[tuple[int, re.Match[str]]]:
            lines = right_pty.vt.plain_lines()
            found: list[tuple[int, re.Match[str]]] = []
            idx = 0
            while idx < len(lines):
                head = lines[idx].strip()
                if "[" not in head and "prefill" not in head:
                    idx += 1
                    continue
                matched = False
                for k in (1, 2, 3, 4):
                    if idx + k > len(lines):
                        break
                    joined = join_wrapped_rows(lines[idx : idx + k], args.cols)
                    m = stats_re.search(joined)
                    if m and (k == 1 or "prefill" in joined):
                        found.append((idx, m))
                        idx += k
                        matched = True
                        break
                if not matched:
                    idx += 1
            return found

        def wait_for_turn_done(expected_count: int, prev_sig: str | None = None, timeout_s: float = 120.0) -> tuple[int, re.Match[str], str]:
            end = time.monotonic() + timeout_s
            while time.monotonic() < end:
                with telemetry_lock:
                    tot_req = telemetry_state["total_requests"]
                    act_slots = telemetry_state["active_slots"]
                matches = find_stats_matches()
                if tot_req >= expected_count and act_slots == 0 and matches:
                    last_row, last_m = matches[-1]
                    sig = last_m.group(0)
                    lines = right_pty.vt.plain_lines()
                    has_prompt = any(">>>" in lines[r] for r in range(last_row, len(lines)))
                    if has_prompt and (len(matches) >= expected_count or sig != prev_sig):
                        return last_row, last_m, sig
                time.sleep(0.05)
            tail = [ln.strip() for ln in right_pty.vt.plain_lines() if ln.strip()][-12:]
            raise TimeoutError(f"Timed out waiting for turn {expected_count} completion. Tail:\n" + "\n".join(tail))

        # Hold initial idle ready state
        time.sleep(0.6)

        turns: list[dict[str, Any]] = []
        prev_sig: str | None = None
        for idx_turn, prompt_text in enumerate(prompts, start=1):
            type_start_ms = int(round((time.monotonic() - t0) * 1000.0))
            right_pty.type_text(prompt_text, delay_ms=28.0)
            submit_ms = int(round((time.monotonic() - t0) * 1000.0))
            right_pty.send(b"\r")

            stats_row, m_turn, sig_turn = wait_for_turn_done(idx_turn, prev_sig=prev_sig, timeout_s=args.turn_timeout)
            prev_sig = sig_turn
            done_ms = int(round((time.monotonic() - t0) * 1000.0))
            tps_val = float(m_turn.group(4))
            spec_val = float(m_turn.group(5)) if m_turn.group(5) else 0.0
            prefill_str = f"{m_turn.group(1)} {m_turn.group(2)}"
            plain_tail = [ln for ln in right_pty.vt.plain_lines() if ln.strip()][-20:]
            print(f"[demo:record] Turn {idx_turn} done: decode {tps_val:.2f} tok/s (spec {spec_val:.1f}%)", flush=True)
            turns.append(
                {
                    "turn": idx_turn,
                    "prompt": prompt_text,
                    "type_start_ms": type_start_ms,
                    "submit_ms": submit_ms,
                    "done_ms": done_ms,
                    "stats_row": stats_row,
                    "prefill": prefill_str,
                    "decode_tps": tps_val,
                    "spec_pct": spec_val,
                    "plain_tail": plain_tail,
                }
            )
            time.sleep(2.4 if idx_turn == len(prompts) else 2.1)

        duration_ms = int(round((time.monotonic() - t0) * 1000.0))
        capture_stop.set()
        cap_thread.join(timeout=2.0)

        left_plain = "\n".join(left_pty.vt.plain_lines())
        with telemetry_lock:
            tel_copy = dict(telemetry_state)

        t1 = turns[0]
        t2 = turns[1] if len(turns) >= 2 else turns[0]
        tps_list = [float(t["decode_tps"]) for t in turns]

        payload = {
            "meta": {
                "version": tel_copy["version"],
                "model": model_path,
                "model_label": model_label,
                "short_model": short_model,
                "serve_args": serve_args,
                "flags": flags_with_tui,
                "cols": args.cols,
                "rows": args.rows,
                "fps": args.fps,
                "duration_ms": duration_ms,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "turns": turns,
            "events": {
                "turn1_type_start_ms": t1["type_start_ms"],
                "turn1_submit_ms": t1["submit_ms"],
                "turn1_done_ms": t1["done_ms"],
                "turn1_stats_row": t1["stats_row"],
                "turn2_type_start_ms": t2["type_start_ms"],
                "turn2_submit_ms": t2["submit_ms"],
                "turn2_done_ms": t2["done_ms"],
                "turn2_stats_row": t2["stats_row"],
            },
            "metrics": {
                "turn1_prefill": t1["prefill"],
                "turn1_decode_tps": t1["decode_tps"],
                "turn1_spec_pct": t1["spec_pct"],
                "turn2_prefill": t2["prefill"],
                "turn2_decode_tps": t2["decode_tps"],
                "turn2_spec_pct": t2["spec_pct"],
                "min_decode_tps": min(tps_list),
                "max_decode_tps": max(tps_list),
                "process_mem_gib": tel_copy["process_mem_gib"],
                "rss_gib": tel_copy["rss_gib"],
                "swap_delta": tel_copy["swap_delta"],
                "tui_snapshot_excerpt": [ln.strip() for ln in left_plain.splitlines() if "Process Mem" in ln or "Swap" in ln or "Request Log" in ln],
            },
            "cols": args.cols,
            "rows": args.rows,
            "snapshots": snapshots,
        }

        tmp_out = out_path.with_suffix(".tmp")
        tmp_out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        tmp_out.rename(out_path)
        print(f"[demo:record] Saved {len(snapshots)} snapshots ({duration_ms / 1000.0:.2f}s) to {out_path}", flush=True)
        return 0
    finally:
        telemetry_stop.set()
        if right_pty is not None:
            right_pty.close(b"/exit\r")
        if left_pty is not None:
            left_pty.close(b"q")


if __name__ == "__main__":
    raise SystemExit(main())
