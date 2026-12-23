#!/usr/bin/env python3
"""Generate multi-resolution Phollama icons (PNG/ICO/ICNS) from desktop/assets/phollama-logo-dark.png using stdlib only.

On macOS, sips and iconutil are used when available (unless --pure-python is passed).
On Linux and Windows (or with --pure-python), a built-in PNG decoder and premultiplied
area downsampler produce crisp icons with zero third-party dependencies.
Falls back to a procedural icon if phollama-logo-dark.png is not present.
"""
import os
import struct
import subprocess
import sys
import zlib


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgba_bytes(data: bytes, source: str = "<bytes>") -> tuple[int, int, bytes]:
    """Decode a non-interlaced 8-bit RGB or RGBA PNG byte buffer into (width, height, rgba_bytes)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {source}")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat = bytearray()
    while pos < len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        pos += 8
        chunk = data[pos : pos + length]
        pos += length + 4
        if tag == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break

    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        raise ValueError(
            f"Unsupported PNG format in {source}: bit_depth={bit_depth} color_type={color_type} interlace={interlace}"
        )

    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    expected = height * (1 + stride)
    if len(raw) != expected:
        raise ValueError(f"Unexpected decompressed size in {source}: {len(raw)} != {expected}")

    prev = bytearray(stride)
    out = bytearray(width * height * 4)
    in_pos = 0
    for y in range(height):
        flt = raw[in_pos]
        in_pos += 1
        row = bytearray(raw[in_pos : in_pos + stride])
        in_pos += stride
        if flt == 0:
            pass
        elif flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter {flt} in {source}")

        base = y * width * 4
        if bpp == 4:
            out[base : base + width * 4] = row
        else:
            for x in range(width):
                si = x * 3
                di = base + x * 4
                out[di] = row[si]
                out[di + 1] = row[si + 1]
                out[di + 2] = row[si + 2]
                out[di + 3] = 255
        prev = row

    return width, height, bytes(out)


def decode_png_rgba(path: str) -> tuple[int, int, bytes]:
    """Decode a non-interlaced 8-bit RGB or RGBA PNG into (width, height, rgba_bytes)."""
    with open(path, "rb") as f:
        data = f.read()
    return decode_png_rgba_bytes(data, source=path)


def dib_icon_bytes(size: int, rgba: bytes) -> bytes:
    """Encode an RGBA image as a standard Windows 32-bit BGRA BMP/DIB ICO entry (with 1bpp AND mask)."""
    if len(rgba) != size * size * 4:
        raise ValueError(f"Expected {size * size * 4} RGBA bytes, got {len(rgba)}")
    and_stride = ((size + 31) // 32) * 4
    xor_size = size * size * 4
    and_size = and_stride * size
    header = struct.pack(
        "<IiiHHIIiiII",
        40,
        size,
        size * 2,
        1,
        32,
        0,
        xor_size + and_size,
        0,
        0,
        0,
        0,
    )
    xor_buf = bytearray(xor_size)
    and_buf = bytearray(and_size)
    dst_row_off = 0
    for y in range(size - 1, -1, -1):
        src_row_off = y * size * 4
        and_row_off = (size - 1 - y) * and_stride
        for x in range(size):
            si = src_row_off + x * 4
            r, g, b, a = rgba[si], rgba[si + 1], rgba[si + 2], rgba[si + 3]
            xor_buf[dst_row_off] = b
            xor_buf[dst_row_off + 1] = g
            xor_buf[dst_row_off + 2] = r
            xor_buf[dst_row_off + 3] = a
            dst_row_off += 4
            if a == 0:
                and_buf[and_row_off + (x >> 3)] |= 0x80 >> (x & 7)
    return header + bytes(xor_buf) + bytes(and_buf)


def downsample_rgba(src_w: int, src_h: int, src: bytes, dst_size: int) -> bytes:
    """High-quality premultiplied-alpha area/box downsampler."""
    if src_w == dst_size and src_h == dst_size:
        return src
    dst = bytearray(dst_size * dst_size * 4)
    scale_x = src_w / dst_size
    scale_y = src_h / dst_size
    src_stride = src_w * 4

    for dy in range(dst_size):
        sy0 = dy * scale_y
        sy1 = (dy + 1) * scale_y
        iy0 = int(sy0)
        iy1 = min(src_h, int(sy1) + (1 if sy1 > int(sy1) else 0))
        y_weights = []
        for sy in range(iy0, iy1):
            wy = min(sy + 1.0, sy1) - max(float(sy), sy0)
            if wy > 0.0:
                y_weights.append((sy, wy))

        for dx in range(dst_size):
            sx0 = dx * scale_x
            sx1 = (dx + 1) * scale_x
            ix0 = int(sx0)
            ix1 = min(src_w, int(sx1) + (1 if sx1 > int(sx1) else 0))
            pr = pg = pb = pa = wsum = 0.0
            for sy, wy in y_weights:
                row_off = sy * src_stride
                for sx in range(ix0, ix1):
                    wx = min(sx + 1.0, sx1) - max(float(sx), sx0)
                    if wx <= 0.0:
                        continue
                    w = wx * wy
                    idx = row_off + sx * 4
                    a = src[idx + 3]
                    aw = a * w
                    pr += src[idx] * aw
                    pg += src[idx + 1] * aw
                    pb += src[idx + 2] * aw
                    pa += aw
                    wsum += w

            out_idx = (dy * dst_size + dx) * 4
            if pa > 0.0 and wsum > 0.0:
                alpha = pa / wsum
                dst[out_idx] = int(max(0, min(255, round(pr / pa))))
                dst[out_idx + 1] = int(max(0, min(255, round(pg / pa))))
                dst[out_idx + 2] = int(max(0, min(255, round(pb / pa))))
                dst[out_idx + 3] = int(max(0, min(255, round(alpha))))
    return bytes(dst)


def render_fallback_icon_rgba(size: int) -> bytes:
    """Procedural fallback icon used only when phollama-logo-dark.png is absent."""
    buf = bytearray(size * size * 4)
    radius = size * 0.22
    pad = size * 0.04
    lo = pad
    hi = size - pad
    for y in range(size):
        for x in range(size):
            px = x + 0.5
            py = y + 0.5
            cx = max(lo + radius, min(hi - radius, px))
            cy = max(lo + radius, min(hi - radius, py))
            dx = px - cx
            dy = py - cy
            dist = (dx * dx + dy * dy) ** 0.5 - radius
            if dist > 0.7:
                continue
            alpha = max(0.0, min(1.0, 0.7 - dist))

            t = py / size
            r = 44.0 * (1.0 - t) + 20.0 * t
            g = 44.0 * (1.0 - t) + 20.0 * t
            b = 50.0 * (1.0 - t) + 24.0 * t

            if abs(dist) < size * 0.015:
                r = min(255.0, r + 32.0)
                g = min(255.0, g + 32.0)
                b = min(255.0, b + 36.0)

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
                b = 245.0 * (1.0 - pg) + 204.0 * pg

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


def write_ico(path: str, images: list[tuple[int, bytes]]) -> None:
    """Write a multi-size ICO file (BMP/DIB for <256px for NSIS compatibility, PNG for 256px)."""
    count = len(images)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    entries = bytearray()
    payload = bytearray()
    for size, data in images:
        if size < 256 and data[:8] == b"\x89PNG\r\n\x1a\n":
            w, h, rgba = decode_png_rgba_bytes(data, source=f"ico-{size}")
            if w != size or h != size:
                raise ValueError(f"Expected {size}x{size} icon image, got {w}x{h}")
            entry_data = dib_icon_bytes(size, rgba)
        else:
            entry_data = data
        dim = 0 if size >= 256 else size
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(entry_data), offset))
        payload.extend(entry_data)
        offset += len(entry_data)
    with open(path, "wb") as f:
        f.write(header)
        f.write(entries)
        f.write(payload)


def sips_resize(master_path: str, out_path: str, size: int) -> bytes:
    subprocess.run(
        ["sips", "-z", str(size), str(size), master_path, "--out", out_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(out_path, "rb") as f:
        return f.read()


def main() -> int:
    args = sys.argv[1:]
    pure_python = False
    if "--pure-python" in args:
        pure_python = True
        args = [a for a in args if a != "--pure-python"]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args[0] if args else script_dir
    os.makedirs(out_dir, exist_ok=True)

    master_path = os.path.join(script_dir, "phollama-logo-dark.png")
    if not os.path.isfile(master_path):
        master_path = os.path.join(out_dir, "phollama-logo-dark.png")
    use_master = os.path.isfile(master_path)
    use_sips = use_master and sys.platform == "darwin" and not pure_python

    cache: dict[int, bytes] = {}
    decoded_master: tuple[int, int, bytes] | None = None

    def get_png(size: int) -> bytes:
        nonlocal decoded_master
        if size in cache:
            return cache[size]
        if use_sips:
            tmp_path = os.path.join(out_dir, f".tmp_icon_{size}.png")
            try:
                data = sips_resize(master_path, tmp_path, size)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        elif use_master:
            if decoded_master is None:
                decoded_master = decode_png_rgba(master_path)
            mw, mh, mrgba = decoded_master
            data = png_bytes(size, downsample_rgba(mw, mh, mrgba, size))
        else:
            data = png_bytes(size, render_fallback_icon_rgba(size))
        cache[size] = data
        return data

    # 1. Linux AppImage / hicolor icon (256x256 RGBA PNG)
    with open(os.path.join(out_dir, "phollama.png"), "wb") as f:
        f.write(get_png(256))

    # 2. Windows multi-size PNG-in-ICO
    ico_sizes = (16, 32, 48, 64, 128, 256)
    write_ico(os.path.join(out_dir, "phollama.ico"), [(sz, get_png(sz)) for sz in ico_sizes])

    # 3. macOS Retina ICNS (16..512 + @2x up to 1024x1024)
    if sys.platform == "darwin":
        iconset = os.path.join(out_dir, "phollama.iconset")
        os.makedirs(iconset, exist_ok=True)
        for sz in (16, 32, 128, 256, 512):
            with open(os.path.join(iconset, f"icon_{sz}x{sz}.png"), "wb") as f:
                f.write(get_png(sz))
            with open(os.path.join(iconset, f"icon_{sz}x{sz}@2x.png"), "wb") as f:
                f.write(get_png(sz * 2))
        subprocess.run(
            ["iconutil", "-c", "icns", iconset, "-o", os.path.join(out_dir, "phollama.icns")],
            check=True,
        )
        for fn in os.listdir(iconset):
            os.remove(os.path.join(iconset, fn))
        os.rmdir(iconset)

    mode = "sips+master" if use_sips else ("pure-python+master" if use_master else "procedural-fallback")
    print(f"Generated icons in {out_dir} (mode={mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
