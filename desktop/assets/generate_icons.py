#!/usr/bin/env python3
"""Generate restrained dark-charcoal/white/blue Phollama icons (PNG/ICNS/ICO) using stdlib only."""
import os
import struct
import subprocess
import sys
import zlib


def render_icon_rgba(size: int) -> bytes:
    buf = bytearray(size * size * 4)
    radius = size * 0.22
    pad = size * 0.04
    lo = pad
    hi = size - pad
    for y in range(size):
        for x in range(size):
            px = x + 0.5
            py = y + 0.5
            # Rounded rectangle SDF
            cx = max(lo + radius, min(hi - radius, px))
            cy = max(lo + radius, min(hi - radius, py))
            dx = px - cx
            dy = py - cy
            dist = (dx * dx + dy * dy) ** 0.5 - radius
            if dist > 0.7:
                continue
            alpha = max(0.0, min(1.0, 0.7 - dist))

            t = py / size
            # Restrained Apple-style dark charcoal gradient (#2c2c32 -> #141418)
            r = 44.0 * (1.0 - t) + 20.0 * t
            g = 44.0 * (1.0 - t) + 20.0 * t
            b = 50.0 * (1.0 - t) + 24.0 * t

            # Subtle border highlight
            if abs(dist) < size * 0.015:
                r = min(255.0, r + 32.0)
                g = min(255.0, g + 32.0)
                b = min(255.0, b + 36.0)

            # Stylized geometric "P" in normalized [0..64] coordinates
            nx = px * 64.0 / size
            ny = py * 64.0 / size
            in_p = False
            if 18.0 <= nx <= 26.2 and 18.0 <= ny <= 46.0:
                in_p = True
            elif 18.0 <= nx <= 34.0 and 18.0 <= ny <= 25.0:
                in_p = True
            elif 18.0 <= nx <= 34.0 and 30.0 <= ny <= 37.0:
                in_p = True
            else:
                od = ((nx - 34.0) ** 2 + (ny - 27.5) ** 2) ** 0.5
                if od <= 9.5 and nx >= 33.5 and od >= 2.8:
                    in_p = True
            if in_p:
                pg = (nx - 18.0) / 28.0
                r = 245.0 * (1.0 - pg) + 190.0 * pg
                g = 245.0 * (1.0 - pg) + 194.0 * pg
                b = 247.0 * (1.0 - pg) + 204.0 * pg

            # Restrained blue dot (#0a84ff)
            dot_d = ((nx - 45.5) ** 2 + (ny - 42.5) ** 2) ** 0.5
            if dot_d <= 4.4:
                r, g, b = 10.0, 132.0, 255.0

            idx = (y * size + x) * 4
            buf[idx] = int(max(0, min(255, r)))
            buf[idx + 1] = int(max(0, min(255, g)))
            buf[idx + 2] = int(max(0, min(255, b)))
            buf[idx + 3] = int(max(0, min(255, alpha * 255.0)))
    return bytes(buf)


def png_bytes(size: int, rgba: bytes) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def write_ico(path: str, png256: bytes) -> None:
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png256), 22)
    with open(path, "wb") as f:
        f.write(header + entry + png256)


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)
    png_256 = png_bytes(256, render_icon_rgba(256))
    with open(os.path.join(out_dir, "phollama.png"), "wb") as f:
        f.write(png_256)
    write_ico(os.path.join(out_dir, "phollama.ico"), png_256)

    if sys.platform == "darwin":
        iconset = os.path.join(out_dir, "phollama.iconset")
        os.makedirs(iconset, exist_ok=True)
        for sz in (16, 32, 128, 256, 512):
            p1 = png_bytes(sz, render_icon_rgba(sz))
            with open(os.path.join(iconset, f"icon_{sz}x{sz}.png"), "wb") as f:
                f.write(p1)
            if sz <= 256:
                p2 = png_bytes(sz * 2, render_icon_rgba(sz * 2))
                with open(os.path.join(iconset, f"icon_{sz}x{sz}@2x.png"), "wb") as f:
                    f.write(p2)
        subprocess.run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(out_dir, "phollama.icns")], check=True)
        for fn in os.listdir(iconset):
            os.remove(os.path.join(iconset, fn))
        os.rmdir(iconset)
    print(f"Generated icons in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
