#include "phollama/computer_use.hpp"
#include "phollama/computer_use_platform.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#ifndef PHOLLAMA_VERSION
#define PHOLLAMA_VERSION "0.17.0"
#endif

namespace phollama::computer_use {

namespace {

constexpr int kMinMaxDim = 64;
constexpr int kMaxMaxDim = 4096;

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

int clamp_int(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double clamp_double(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

void write_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    static std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = crc;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c;
}

uint32_t adler32_compute(const uint8_t* data, size_t len) {
    uint32_t a = 1;
    uint32_t b = 0;
    constexpr uint32_t kMod = 65521u;
    size_t i = 0;
    while (i < len) {
        size_t chunk = std::min<size_t>(5552, len - i);
        for (size_t j = 0; j < chunk; ++j) {
            a += data[i + j];
            b += a;
        }
        a %= kMod;
        b %= kMod;
        i += chunk;
    }
    return (b << 16) | a;
}

void append_png_chunk(std::vector<uint8_t>& png, const char type[4], const uint8_t* data, size_t len) {
    write_be32(png, static_cast<uint32_t>(len));
    size_t type_pos = png.size();
    png.insert(png.end(), type, type + 4);
    if (len > 0 && data) {
        png.insert(png.end(), data, data + len);
    }
    uint32_t crc = 0xFFFFFFFFu;
    crc = crc32_update(crc, png.data() + type_pos, 4 + len);
    crc ^= 0xFFFFFFFFu;
    write_be32(png, crc);
}

// ---------------------------------------------------------------------------
// Fast RFC 1950/1951 DEFLATE Encoder (Fixed Huffman + Hash LZ77)
// ---------------------------------------------------------------------------
struct BitWriter {
    std::vector<uint8_t> bytes;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    void write_bits_lsb(uint32_t val, int nbits) {
        bit_buf |= (val << bit_cnt);
        bit_cnt += nbits;
        while (bit_cnt >= 8) {
            bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
    }

    void write_bits_msb(uint32_t code, int nbits) {
        uint32_t rev = 0;
        for (int i = 0; i < nbits; ++i) {
            rev = (rev << 1) | ((code >> i) & 1u);
        }
        write_bits_lsb(rev, nbits);
    }

    void flush_byte() {
        if (bit_cnt > 0) {
            bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
            bit_buf = 0;
            bit_cnt = 0;
        }
    }
};

void emit_fixed_litlen(BitWriter& bw, uint32_t sym) {
    if (sym <= 143) {
        bw.write_bits_msb(0x30u + sym, 8);
    } else if (sym <= 255) {
        bw.write_bits_msb(0x190u + (sym - 144), 9);
    } else if (sym <= 279) {
        bw.write_bits_msb(sym - 256, 7);
    } else {
        bw.write_bits_msb(0xC0u + (sym - 280), 8);
    }
}

constexpr int kLenBase[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
constexpr int kLenExtra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
constexpr int kDistBase[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
constexpr int kDistExtra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};

void emit_fixed_match(BitWriter& bw, int len, int dist) {
    int li = 0;
    for (int i = 28; i >= 0; --i) {
        if (len >= kLenBase[i]) {
            li = i;
            break;
        }
    }
    emit_fixed_litlen(bw, static_cast<uint32_t>(257 + li));
    if (kLenExtra[li] > 0) {
        bw.write_bits_lsb(static_cast<uint32_t>(len - kLenBase[li]), kLenExtra[li]);
    }
    int di = 0;
    for (int i = 29; i >= 0; --i) {
        if (dist >= kDistBase[i]) {
            di = i;
            break;
        }
    }
    bw.write_bits_msb(static_cast<uint32_t>(di), 5);
    if (kDistExtra[di] > 0) {
        bw.write_bits_lsb(static_cast<uint32_t>(dist - kDistBase[di]), kDistExtra[di]);
    }
}

std::vector<uint8_t> zlib_compress_fast(const uint8_t* data, size_t len) {
    BitWriter bw;
    bw.bytes.reserve(len / 2 + 64);
    // zlib header: CM=8, CINFO=7 (32K window), FCHECK satisfies mod 31 == 0 -> 0x78 0x01
    bw.bytes.push_back(0x78);
    bw.bytes.push_back(0x01);

    // Single final fixed-Huffman DEFLATE block (BFINAL=1, BTYPE=01)
    bw.write_bits_lsb(1u, 1);
    bw.write_bits_lsb(1u, 2);

    constexpr size_t kHashBits = 15;
    constexpr size_t kHashSize = 1u << kHashBits;
    constexpr int kWindow = 32768;
    std::vector<int32_t> head(kHashSize, -1);

    auto hash3 = [&](size_t pos) -> size_t {
        uint32_t v = (static_cast<uint32_t>(data[pos]) << 16) |
                     (static_cast<uint32_t>(data[pos + 1]) << 8) |
                     static_cast<uint32_t>(data[pos + 2]);
        return ((v * 2654435761u) >> (32 - kHashBits)) & (kHashSize - 1);
    };

    size_t pos = 0;
    while (pos < len) {
        int best_len = 0;
        int best_dist = 0;
        if (pos + 3 <= len) {
            size_t h = hash3(pos);
            int32_t ref = head[h];
            head[h] = static_cast<int32_t>(pos);
            if (ref >= 0 && static_cast<size_t>(ref) < pos &&
                (pos - static_cast<size_t>(ref)) <= static_cast<size_t>(kWindow)) {
                size_t max_l = std::min<size_t>(258, len - pos);
                size_t l = 0;
                while (l < max_l && data[static_cast<size_t>(ref) + l] == data[pos + l]) {
                    ++l;
                }
                if (l >= 3) {
                    best_len = static_cast<int>(l);
                    best_dist = static_cast<int>(pos - static_cast<size_t>(ref));
                }
            }
        }
        if (best_len >= 3) {
            emit_fixed_match(bw, best_len, best_dist);
            size_t end = pos + static_cast<size_t>(best_len);
            for (size_t k = pos + 1; k < end && k + 3 <= len; ++k) {
                head[hash3(k)] = static_cast<int32_t>(k);
            }
            pos = end;
        } else {
            emit_fixed_litlen(bw, data[pos]);
            ++pos;
        }
    }

    // End of block
    emit_fixed_litlen(bw, 256);
    bw.flush_byte();
    write_be32(bw.bytes, adler32_compute(data, len));
    return bw.bytes;
}

// ---------------------------------------------------------------------------
// Complete RFC 1950/1951 DEFLATE Decoder (stored, fixed, dynamic Huffman)
// ---------------------------------------------------------------------------
struct BitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    bool ensure(int n) {
        while (bit_cnt < n) {
            if (pos >= size) return false;
            bit_buf |= static_cast<uint32_t>(data[pos++]) << bit_cnt;
            bit_cnt += 8;
        }
        return true;
    }

    bool read_bits(int n, uint32_t& out) {
        if (n == 0) {
            out = 0;
            return true;
        }
        if (!ensure(n)) return false;
        out = bit_buf & ((1u << n) - 1u);
        bit_buf >>= n;
        bit_cnt -= n;
        return true;
    }

    void align_byte() {
        int drop = bit_cnt & 7;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    bool read_bytes(uint8_t* dst, size_t n) {
        align_byte();
        while (bit_cnt >= 8 && n > 0) {
            *dst++ = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8;
            bit_cnt -= 8;
            --n;
        }
        if (pos + n > size) return false;
        std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
};

struct HuffmanTable {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<int> symbols;

    bool build(const int* lengths, int num_syms) {
        count.fill(0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] < 0 || lengths[i] > kMaxBits) return false;
            count[lengths[i]]++;
        }
        if (count[0] == num_syms) {
            symbols.clear();
            return true;
        }
        int left = 1;
        for (int len = 1; len <= kMaxBits; ++len) {
            left <<= 1;
            left -= count[len];
            if (left < 0) return false;
        }
        std::array<int, kMaxBits + 1> offs{};
        for (int len = 1; len < kMaxBits; ++len) {
            offs[len + 1] = offs[len] + count[len];
        }
        symbols.assign(static_cast<size_t>(num_syms), 0);
        for (int sym = 0; sym < num_syms; ++sym) {
            int l = lengths[sym];
            if (l != 0) {
                symbols[static_cast<size_t>(offs[l]++)] = sym;
            }
        }
        return true;
    }

    bool decode(BitReader& br, int& sym_out) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            uint32_t bit = 0;
            if (!br.read_bits(1, bit)) return false;
            code |= static_cast<int>(bit);
            int c = count[len];
            if (code - c < first) {
                size_t idx = static_cast<size_t>(index + (code - first));
                if (idx >= symbols.size()) return false;
                sym_out = symbols[idx];
                return true;
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        return false;
    }
};

bool zlib_decompress(const uint8_t* data, size_t size, std::vector<uint8_t>& out, std::string& err_out) {
    out.clear();
    if (size < 6) {
        err_out = "zlib stream too short";
        return false;
    }
    uint8_t cmf = data[0];
    uint8_t flg = data[1];
    if (((static_cast<uint32_t>(cmf) << 8) | flg) % 31u != 0 || (cmf & 0x0Fu) != 8u || (flg & 0x20u) != 0) {
        err_out = "invalid or unsupported zlib header";
        return false;
    }
    BitReader br{data + 2, size - 6, 0, 0, 0};

    constexpr size_t kMaxOutput = 128u * 1024u * 1024u;
    HuffmanTable fixed_lit, fixed_dist;
    {
        int ll[288];
        for (int i = 0; i <= 143; ++i) ll[i] = 8;
        for (int i = 144; i <= 255; ++i) ll[i] = 9;
        for (int i = 256; i <= 279; ++i) ll[i] = 7;
        for (int i = 280; i <= 287; ++i) ll[i] = 8;
        fixed_lit.build(ll, 288);
        int dl[32];
        for (int i = 0; i < 32; ++i) dl[i] = 5;
        fixed_dist.build(dl, 32);
    }

    auto inflate_codes = [&](const HuffmanTable& lit_tab, const HuffmanTable& dist_tab) -> bool {
        while (true) {
            int sym = 0;
            if (!lit_tab.decode(br, sym)) {
                err_out = "corrupt Huffman literal/length code";
                return false;
            }
            if (sym < 256) {
                if (out.size() >= kMaxOutput) {
                    err_out = "PNG image exceeds max decoded size";
                    return false;
                }
                out.push_back(static_cast<uint8_t>(sym));
            } else if (sym == 256) {
                return true;
            } else {
                int li = sym - 257;
                if (li < 0 || li >= 29) {
                    err_out = "invalid DEFLATE length symbol";
                    return false;
                }
                uint32_t extra = 0;
                if (!br.read_bits(kLenExtra[li], extra)) return false;
                size_t match_len = static_cast<size_t>(kLenBase[li] + static_cast<int>(extra));

                int dsym = 0;
                if (!dist_tab.decode(br, dsym) || dsym < 0 || dsym >= 30) {
                    err_out = "invalid DEFLATE distance code";
                    return false;
                }
                uint32_t dextra = 0;
                if (!br.read_bits(kDistExtra[dsym], dextra)) return false;
                size_t dist = static_cast<size_t>(kDistBase[dsym] + static_cast<int>(dextra));
                if (dist == 0 || dist > out.size() || out.size() + match_len > kMaxOutput) {
                    err_out = "invalid DEFLATE back-reference";
                    return false;
                }
                for (size_t i = 0; i < match_len; ++i) {
                    out.push_back(out[out.size() - dist]);
                }
            }
        }
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            err_out = "truncated DEFLATE block header";
            return false;
        }
        if (btype == 0) {
            uint8_t hdr[4];
            if (!br.read_bytes(hdr, 4)) {
                err_out = "truncated stored DEFLATE block";
                return false;
            }
            uint16_t blen = static_cast<uint16_t>(hdr[0] | (hdr[1] << 8));
            uint16_t bnlen = static_cast<uint16_t>(hdr[2] | (hdr[3] << 8));
            if (static_cast<uint16_t>(blen ^ bnlen) != 0xFFFFu || out.size() + blen > kMaxOutput) {
                err_out = "corrupt stored DEFLATE block length";
                return false;
            }
            size_t prev = out.size();
            out.resize(prev + blen);
            if (!br.read_bytes(out.data() + prev, blen)) {
                err_out = "truncated stored DEFLATE payload";
                return false;
            }
        } else if (btype == 1) {
            if (!inflate_codes(fixed_lit, fixed_dist)) return false;
        } else if (btype == 2) {
            uint32_t hlit = 0, hdist = 0, hclen = 0;
            if (!br.read_bits(5, hlit) || !br.read_bits(5, hdist) || !br.read_bits(4, hclen)) {
                err_out = "truncated dynamic Huffman header";
                return false;
            }
            int nlen = static_cast<int>(hlit + 257);
            int ndist = static_cast<int>(hdist + 1);
            int ncode = static_cast<int>(hclen + 4);
            if (nlen > 286 || ndist > 30) {
                err_out = "invalid dynamic Huffman table sizes";
                return false;
            }
            static constexpr int kOrder[19] = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
            };
            int code_lens[19] = {};
            for (int i = 0; i < ncode; ++i) {
                uint32_t v = 0;
                if (!br.read_bits(3, v)) return false;
                code_lens[kOrder[i]] = static_cast<int>(v);
            }
            HuffmanTable cl_tab;
            if (!cl_tab.build(code_lens, 19)) {
                err_out = "invalid code-length Huffman tree";
                return false;
            }
            std::vector<int> lengths(static_cast<size_t>(nlen + ndist), 0);
            int idx = 0;
            while (idx < nlen + ndist) {
                int sym = 0;
                if (!cl_tab.decode(br, sym)) {
                    err_out = "corrupt dynamic code length";
                    return false;
                }
                if (sym < 16) {
                    lengths[static_cast<size_t>(idx++)] = sym;
                } else {
                    int rep_val = 0;
                    uint32_t extra = 0;
                    int rep_cnt = 0;
                    if (sym == 16) {
                        if (idx == 0 || !br.read_bits(2, extra)) return false;
                        rep_val = lengths[static_cast<size_t>(idx - 1)];
                        rep_cnt = 3 + static_cast<int>(extra);
                    } else if (sym == 17) {
                        if (!br.read_bits(3, extra)) return false;
                        rep_cnt = 3 + static_cast<int>(extra);
                    } else if (sym == 18) {
                        if (!br.read_bits(7, extra)) return false;
                        rep_cnt = 11 + static_cast<int>(extra);
                    } else {
                        return false;
                    }
                    if (idx + rep_cnt > nlen + ndist) {
                        err_out = "dynamic Huffman code length overflow";
                        return false;
                    }
                    for (int k = 0; k < rep_cnt; ++k) {
                        lengths[static_cast<size_t>(idx++)] = rep_val;
                    }
                }
            }
            HuffmanTable lit_tab, dist_tab;
            if (!lit_tab.build(lengths.data(), nlen) ||
                !dist_tab.build(lengths.data() + nlen, ndist)) {
                err_out = "invalid dynamic Huffman literal/distance tree";
                return false;
            }
            if (!inflate_codes(lit_tab, dist_tab)) return false;
        } else {
            err_out = "invalid DEFLATE block type";
            return false;
        }
    } while (!bfinal);

    return true;
}

uint8_t paeth_predictor(uint8_t a, uint8_t b, uint8_t c) {
    int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
    int pa = std::abs(p - static_cast<int>(a));
    int pb = std::abs(p - static_cast<int>(b));
    int pc = std::abs(p - static_cast<int>(c));
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

bool is_container_role(std::string_view role_lc) {
    return role_lc == "axapplication" || role_lc == "axwindow" || role_lc == "axmenubar" ||
           role_lc == "axtoolbar" || role_lc == "application" || role_lc == "window" ||
           role_lc == "frame" || role_lc == "root pane";
}

bool is_interactive_role(std::string_view role_lc) {
    return role_lc == "axbutton" || role_lc == "button" || role_lc == "push button" ||
           role_lc == "axtextfield" || role_lc == "axtextarea" || role_lc == "axcheckbox" ||
           role_lc == "axradiobutton" || role_lc == "axpopupbutton" || role_lc == "axmenuitem" ||
           role_lc == "axtab" || role_lc == "edit" || role_lc == "check box" ||
           role_lc == "radio button" || role_lc == "combo box" || role_lc == "menu item";
}

bool is_static_text_role(std::string_view role_lc) {
    return role_lc == "axstatictext" || role_lc == "text" || role_lc == "label";
}

int find_alias_group(std::string_view label_lc) {
    static constexpr const char* const kMultiply[] = {"*", "×", "✕", "✖", "multiply", "multiplybutton", "乗算", nullptr};
    static constexpr const char* const kDivide[] = {"/", "÷", "divide", "dividebutton", "除算", nullptr};
    static constexpr const char* const kAdd[] = {"+", "＋", "add", "plus", "plusbutton", "加算", nullptr};
    static constexpr const char* const kSubtract[] = {"-", "−", "–", "subtract", "minus", "minusbutton", "減算", nullptr};
    static constexpr const char* const kEquals[] = {"=", "＝", "equals", "equal", "equalbutton", "計算実行", nullptr};
    static constexpr const char* const kClear[] = {"ac", "c", "clear", "allclear", "all clear", "clearbutton", "clearentrybutton", "消去", "すべて消去", nullptr};
    static constexpr const char* const kDelete[] = {"backspace", "delete", "del", "⌫", "backbutton", "削除", nullptr};
    static constexpr const char* const kPercent[] = {"%", "％", "percent", "percentbutton", "パーセント", nullptr};
    static constexpr const char* const kDecimal[] = {".", "decimal", "decimalseparatorbutton", "小数点", nullptr};
    static constexpr const char* const kNegate[] = {"+/-", "±", "negate", "negatebutton", "記号を変更", nullptr};
    static constexpr const char* const kD0[] = {"0", "zero", "num0button", nullptr};
    static constexpr const char* const kD1[] = {"1", "one", "num1button", nullptr};
    static constexpr const char* const kD2[] = {"2", "two", "num2button", nullptr};
    static constexpr const char* const kD3[] = {"3", "three", "num3button", nullptr};
    static constexpr const char* const kD4[] = {"4", "four", "num4button", nullptr};
    static constexpr const char* const kD5[] = {"5", "five", "num5button", nullptr};
    static constexpr const char* const kD6[] = {"6", "six", "num6button", nullptr};
    static constexpr const char* const kD7[] = {"7", "seven", "num7button", nullptr};
    static constexpr const char* const kD8[] = {"8", "eight", "num8button", nullptr};
    static constexpr const char* const kD9[] = {"9", "nine", "num9button", nullptr};
    static constexpr const char* const* const kGroups[] = {
        kMultiply, kDivide, kAdd, kSubtract, kEquals, kClear, kDelete, kPercent, kDecimal, kNegate,
        kD0, kD1, kD2, kD3, kD4, kD5, kD6, kD7, kD8, kD9
    };
    for (size_t g = 0; g < sizeof(kGroups) / sizeof(kGroups[0]); ++g) {
        for (size_t i = 0; kGroups[g][i] != nullptr; ++i) {
            if (label_lc == kGroups[g][i]) return static_cast<int>(g);
        }
    }
    return -1;
}

bool find_ax_target_node_impl(const std::vector<AxNodeInfo>& nodes,
                              std::string_view target_query,
                              AxNodeInfo& out_node,
                              std::vector<std::string>* available_targets_out) {
    const std::string q_trim = trim_ascii(target_query);
    if (q_trim.empty()) {
        if (available_targets_out) available_targets_out->clear();
        return false;
    }
    const std::string q_lc = to_lower_ascii(q_trim);
    const int q_group = find_alias_group(q_lc);

    auto pick_role_rank = [](const AxNodeInfo& n) -> int {
        std::string r = to_lower_ascii(n.role);
        if (is_interactive_role(r)) return 0;
        if (is_static_text_role(r)) return 2;
        return 1;
    };

    const AxNodeInfo* best_node = nullptr;
    int best_tier = 99;
    int best_role_rank = 99;

    auto consider = [&](const AxNodeInfo& n, int tier) {
        int rr = pick_role_rank(n);
        if (tier < best_tier || (tier == best_tier && rr < best_role_rank)) {
            best_node = &n;
            best_tier = tier;
            best_role_rank = rr;
        }
    };

    for (const auto& n : nodes) {
        if (!n.has_bounds || n.screen_bounds.width <= 0 || n.screen_bounds.height <= 0 || !n.enabled) {
            continue;
        }
        std::string role_lc = to_lower_ascii(n.role);
        if (is_container_role(role_lc)) continue;

        const std::string* fields[3] = {&n.title, &n.description, &n.automation_id};
        // Tier 1: Exact match
        for (const std::string* f : fields) {
            if (!f->empty() && *f == q_trim) {
                consider(n, 1);
                break;
            }
        }
        // Tier 2: Case-insensitive exact match or canonical alias group match
        for (const std::string* f : fields) {
            if (f->empty()) continue;
            std::string flc = to_lower_ascii(*f);
            if (flc == q_lc || (q_group >= 0 && find_alias_group(flc) == q_group)) {
                consider(n, 2);
                break;
            }
        }
        // Tier 3: Substring match only when query has >= 2 bytes
        if (q_trim.size() >= 2) {
            for (const std::string* f : fields) {
                if (f->empty()) continue;
                std::string flc = to_lower_ascii(*f);
                if (flc.find(q_lc) != std::string::npos) {
                    consider(n, 3);
                    break;
                }
            }
        }
    }

    if (best_node) {
        out_node = *best_node;
        return true;
    }

    if (available_targets_out) {
        available_targets_out->clear();
        for (const auto& n : nodes) {
            if (!n.has_bounds || n.screen_bounds.width <= 0 || n.screen_bounds.height <= 0 || !n.enabled) {
                continue;
            }
            if (is_container_role(to_lower_ascii(n.role))) continue;
            const std::string& lbl = !n.description.empty() ? n.description
                                     : (!n.title.empty() ? n.title : n.automation_id);
            if (lbl.empty()) continue;
            if (std::find(available_targets_out->begin(), available_targets_out->end(), lbl) ==
                available_targets_out->end()) {
                available_targets_out->push_back(lbl);
                if (available_targets_out->size() >= 24) break;
            }
        }
    }
    return false;
}

} // namespace

bool find_ax_target_node(const std::vector<AxNodeInfo>& nodes,
                         std::string_view target_query,
                         AxNodeInfo& out_node,
                         std::vector<std::string>* available_targets_out) {
    return find_ax_target_node_impl(nodes, target_query, out_node, available_targets_out);
}

int pick_display_for_screen_point(const std::vector<DisplayInfo>& displays, int sx, int sy) {
    if (displays.empty()) return 0;
    int best_idx = displays[0].index;
    int64_t best_dist2 = std::numeric_limits<int64_t>::max();
    for (const auto& d : displays) {
        const int64_t max_x = static_cast<int64_t>(d.logical_x) + std::max(1, d.logical_width) - 1;
        const int64_t max_y = static_cast<int64_t>(d.logical_y) + std::max(1, d.logical_height) - 1;
        const int64_t dx = (sx < d.logical_x) ? (static_cast<int64_t>(d.logical_x) - sx)
                                              : (sx > max_x ? static_cast<int64_t>(sx) - max_x : 0);
        const int64_t dy = (sy < d.logical_y) ? (static_cast<int64_t>(d.logical_y) - sy)
                                              : (sy > max_y ? static_cast<int64_t>(sy) - max_y : 0);
        const int64_t dist2 = dx * dx + dy * dy;
        if (dist2 == 0) {
            return d.index;
        }
        if (dist2 < best_dist2) {
            best_dist2 = dist2;
            best_idx = d.index;
        }
    }
    return best_idx;
}

// ---------------------------------------------------------------------------
// Public Pure Helpers
// ---------------------------------------------------------------------------
std::vector<uint8_t> encode_rgba_to_png(const RgbaImage& img) {
    if (img.width <= 0 || img.height <= 0 ||
        img.pixels.size() < static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * 4u) {
        return {};
    }
    const size_t w = static_cast<size_t>(img.width);
    const size_t h = static_cast<size_t>(img.height);
    const size_t row_bytes = w * 4u;
    std::vector<uint8_t> raw(h * (1u + row_bytes));

    // PNG Sub filter (type 1) significantly improves DEFLATE compression on UI screenshots.
    for (size_t y = 0; y < h; ++y) {
        uint8_t* dst = raw.data() + y * (1u + row_bytes);
        const uint8_t* src = img.pixels.data() + y * row_bytes;
        dst[0] = 1; // Sub
        for (size_t x = 0; x < row_bytes; ++x) {
            uint8_t left = (x >= 4) ? src[x - 4] : 0;
            dst[1 + x] = static_cast<uint8_t>(src[x] - left);
        }
    }

    std::vector<uint8_t> idat = zlib_compress_fast(raw.data(), raw.size());

    std::vector<uint8_t> png;
    png.reserve(64 + idat.size());
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), kSig, kSig + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    write_be32(ihdr, static_cast<uint32_t>(img.width));
    write_be32(ihdr, static_cast<uint32_t>(img.height));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(6); // RGBA
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_png_chunk(png, "IDAT", idat.data(), idat.size());
    append_png_chunk(png, "IEND", nullptr, 0);
    return png;
}

bool decode_png_to_rgba(const uint8_t* data, size_t size, RgbaImage& out, std::string& err_out) {
    out = RgbaImage{};
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (!data || size < 33 || std::memcmp(data, kSig, 8) != 0) {
        err_out = "invalid PNG signature";
        return false;
    }
    int width = 0, height = 0, bit_depth = 0, color_type = 0, interlace = 0;
    bool got_ihdr = false;
    std::vector<uint8_t> idat;
    size_t pos = 8;
    while (pos + 12 <= size) {
        uint32_t clen = read_be32(data + pos);
        const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
        pos += 8;
        if (pos + clen + 4 > size) {
            err_out = "truncated PNG chunk";
            return false;
        }
        const uint8_t* cdata = data + pos;
        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (clen != 13) {
                err_out = "invalid IHDR chunk";
                return false;
            }
            width = static_cast<int>(read_be32(cdata));
            height = static_cast<int>(read_be32(cdata + 4));
            bit_depth = cdata[8];
            color_type = cdata[9];
            interlace = cdata[12];
            got_ihdr = true;
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += clen + 4;
    }
    if (!got_ihdr || width <= 0 || height <= 0 || width > 16384 || height > 16384) {
        err_out = "invalid PNG dimensions";
        return false;
    }
    if (bit_depth != 8 || (color_type != 2 && color_type != 6) || interlace != 0) {
        err_out = "unsupported PNG format (only non-interlaced 8-bit RGB/RGBA supported)";
        return false;
    }
    const size_t bpp = (color_type == 6) ? 4u : 3u;
    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    std::vector<uint8_t> raw;
    if (!zlib_decompress(idat.data(), idat.size(), raw, err_out)) {
        return false;
    }
    const size_t expected = static_cast<size_t>(height) * (1u + row_bytes);
    if (raw.size() < expected) {
        err_out = "PNG scanline buffer truncated";
        return false;
    }
    std::vector<uint8_t> recon(static_cast<size_t>(height) * row_bytes, 0);
    for (size_t y = 0; y < static_cast<size_t>(height); ++y) {
        const uint8_t filter = raw[y * (1u + row_bytes)];
        const uint8_t* src = raw.data() + y * (1u + row_bytes) + 1u;
        uint8_t* dst = recon.data() + y * row_bytes;
        const uint8_t* prev = (y > 0) ? (recon.data() + (y - 1u) * row_bytes) : nullptr;
        for (size_t x = 0; x < row_bytes; ++x) {
            uint8_t a = (x >= bpp) ? dst[x - bpp] : 0;
            uint8_t b = prev ? prev[x] : 0;
            uint8_t c = (prev && x >= bpp) ? prev[x - bpp] : 0;
            uint8_t v = src[x];
            switch (filter) {
                case 0: dst[x] = v; break;
                case 1: dst[x] = static_cast<uint8_t>(v + a); break;
                case 2: dst[x] = static_cast<uint8_t>(v + b); break;
                case 3: dst[x] = static_cast<uint8_t>(v + ((static_cast<int>(a) + static_cast<int>(b)) >> 1)); break;
                case 4: dst[x] = static_cast<uint8_t>(v + paeth_predictor(a, b, c)); break;
                default:
                    err_out = "invalid PNG filter byte";
                    return false;
            }
        }
    }
    out.width = width;
    out.height = height;
    out.pixels.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
    if (color_type == 6) {
        std::memcpy(out.pixels.data(), recon.data(), out.pixels.size());
    } else {
        for (size_t i = 0; i < static_cast<size_t>(width) * static_cast<size_t>(height); ++i) {
            out.pixels[i * 4u + 0] = recon[i * 3u + 0];
            out.pixels[i * 4u + 1] = recon[i * 3u + 1];
            out.pixels[i * 4u + 2] = recon[i * 3u + 2];
            out.pixels[i * 4u + 3] = 255;
        }
    }
    return true;
}

RgbaImage downscale_rgba_box(const RgbaImage& src, int max_dim) {
    if (src.width <= 0 || src.height <= 0) return {};
    if (max_dim <= 0) return src;
    int max_side = std::max(src.width, src.height);
    if (max_side <= max_dim) return src;
    double scale = static_cast<double>(max_dim) / static_cast<double>(max_side);
    int dst_w = std::max(1, static_cast<int>(std::lround(src.width * scale)));
    int dst_h = std::max(1, static_cast<int>(std::lround(src.height * scale)));

    RgbaImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.pixels.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u);

    const double sx_ratio = static_cast<double>(src.width) / static_cast<double>(dst_w);
    const double sy_ratio = static_cast<double>(src.height) / static_cast<double>(dst_h);

    for (int y = 0; y < dst_h; ++y) {
        int y0 = clamp_int(static_cast<int>(std::floor(y * sy_ratio)), 0, src.height - 1);
        int y1 = clamp_int(static_cast<int>(std::ceil((y + 1) * sy_ratio)), y0 + 1, src.height);
        for (int x = 0; x < dst_w; ++x) {
            int x0 = clamp_int(static_cast<int>(std::floor(x * sx_ratio)), 0, src.width - 1);
            int x1 = clamp_int(static_cast<int>(std::ceil((x + 1) * sx_ratio)), x0 + 1, src.width);
            uint64_t r = 0, g = 0, b = 0, a = 0, cnt = 0;
            for (int sy = y0; sy < y1; ++sy) {
                const uint8_t* row = src.pixels.data() + static_cast<size_t>(sy) * static_cast<size_t>(src.width) * 4u;
                for (int sx = x0; sx < x1; ++sx) {
                    const uint8_t* p = row + static_cast<size_t>(sx) * 4u;
                    r += p[0];
                    g += p[1];
                    b += p[2];
                    a += p[3];
                    ++cnt;
                }
            }
            uint8_t* dp = dst.pixels.data() + (static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)) * 4u;
            dp[0] = static_cast<uint8_t>(r / cnt);
            dp[1] = static_cast<uint8_t>(g / cnt);
            dp[2] = static_cast<uint8_t>(b / cnt);
            dp[3] = static_cast<uint8_t>(a / cnt);
        }
    }
    return dst;
}

void draw_cursor_crosshair(RgbaImage& img, int px, int py) {
    if (img.width <= 0 || img.height <= 0) return;
    if (px < 0 || py < 0 || px >= img.width || py >= img.height) return;
    auto put_px = [&](int x, int y, uint8_t r, uint8_t g, uint8_t b) {
        if (x < 0 || y < 0 || x >= img.width || y >= img.height) return;
        size_t off = (static_cast<size_t>(y) * static_cast<size_t>(img.width) + static_cast<size_t>(x)) * 4u;
        img.pixels[off + 0] = r;
        img.pixels[off + 1] = g;
        img.pixels[off + 2] = b;
        img.pixels[off + 3] = 255;
    };
    // Restrained high-contrast dark-slate + crisp-white double ring (no neon colors).
    for (int d = -9; d <= 9; ++d) {
        if (std::abs(d) >= 3) {
            put_px(px + d, py - 1, 24, 24, 28);
            put_px(px + d, py + 1, 24, 24, 28);
            put_px(px + d, py, 248, 248, 250);
            put_px(px - 1, py + d, 24, 24, 28);
            put_px(px + 1, py + d, 24, 24, 28);
            put_px(px, py + d, 248, 248, 250);
        }
    }
    for (int dy = -6; dy <= 6; ++dy) {
        for (int dx = -6; dx <= 6; ++dx) {
            int d2 = dx * dx + dy * dy;
            if (d2 >= 20 && d2 <= 30) {
                put_px(px + dx, py + dy, 24, 24, 28);
            } else if (d2 >= 31 && d2 <= 42) {
                put_px(px + dx, py + dy, 248, 248, 250);
            }
        }
    }
    put_px(px, py, 248, 248, 250);
}

std::string base64_encode_bytes(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTbl[(v >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTbl[v & 0x3Fu] : '=');
    }
    return out;
}

ScreenPoint map_to_os_point(double x,
                            double y,
                            std::string_view coordinate_space,
                            const ScreenshotViewport& vp) {
    if (vp.logical_width <= 0 || vp.logical_height <= 0) {
        return {vp.logical_x, vp.logical_y};
    }
    const int max_x = vp.logical_x + vp.logical_width - 1;
    const int max_y = vp.logical_y + vp.logical_height - 1;
    if (!std::isfinite(x)) x = 0.0;
    if (!std::isfinite(y)) y = 0.0;

    if (coordinate_space == "screen") {
        return {
            clamp_int(static_cast<int>(std::floor(x + 0.5)), vp.logical_x, max_x),
            clamp_int(static_cast<int>(std::floor(y + 0.5)), vp.logical_y, max_y),
        };
    }
    if (coordinate_space == "normalized_1000") {
        double nx = clamp_double(x, 0.0, 1000.0);
        double ny = clamp_double(y, 0.0, 1000.0);
        int ox = vp.logical_x + static_cast<int>(std::floor((nx / 1000.0) * std::max(0, vp.logical_width - 1) + 0.5));
        int oy = vp.logical_y + static_cast<int>(std::floor((ny / 1000.0) * std::max(0, vp.logical_height - 1) + 0.5));
        return {clamp_int(ox, vp.logical_x, max_x), clamp_int(oy, vp.logical_y, max_y)};
    }
    // Default: "image" space
    if (vp.image_width <= 0 || vp.image_height <= 0) {
        return {vp.logical_x, vp.logical_y};
    }
    double ix = clamp_double(x, 0.0, static_cast<double>(std::max(0, vp.image_width - 1)));
    double iy = clamp_double(y, 0.0, static_cast<double>(std::max(0, vp.image_height - 1)));
    int ox = (vp.image_width == 1)
                 ? (vp.logical_x + (vp.logical_width - 1) / 2)
                 : (vp.logical_x + static_cast<int>(std::floor((ix / static_cast<double>(vp.image_width - 1)) *
                                                              static_cast<double>(std::max(0, vp.logical_width - 1)) +
                                                              0.5)));
    int oy = (vp.image_height == 1)
                 ? (vp.logical_y + (vp.logical_height - 1) / 2)
                 : (vp.logical_y + static_cast<int>(std::floor((iy / static_cast<double>(vp.image_height - 1)) *
                                                              static_cast<double>(std::max(0, vp.logical_height - 1)) +
                                                              0.5)));
    return {clamp_int(ox, vp.logical_x, max_x), clamp_int(oy, vp.logical_y, max_y)};
}

ScreenRect project_screen_rect_to_image(const ScreenRect& r, const ScreenshotViewport& vp) {
    if (vp.logical_width <= 0 || vp.logical_height <= 0 || vp.image_width <= 0 || vp.image_height <= 0) {
        return {};
    }
    double sx = (vp.logical_width > 1 && vp.image_width > 1)
                    ? static_cast<double>(vp.image_width - 1) / static_cast<double>(vp.logical_width - 1)
                    : 1.0;
    double sy = (vp.logical_height > 1 && vp.image_height > 1)
                    ? static_cast<double>(vp.image_height - 1) / static_cast<double>(vp.logical_height - 1)
                    : 1.0;
    int x0 = clamp_int(static_cast<int>(std::floor((r.x - vp.logical_x) * sx + 0.5)), 0, vp.image_width - 1);
    int y0 = clamp_int(static_cast<int>(std::floor((r.y - vp.logical_y) * sy + 0.5)), 0, vp.image_height - 1);
    int x1 = clamp_int(static_cast<int>(std::floor((r.x + r.width - vp.logical_x) * sx + 0.5)), x0, vp.image_width);
    int y1 = clamp_int(static_cast<int>(std::floor((r.y + r.height - vp.logical_y) * sy + 0.5)), y0, vp.image_height);
    return {x0, y0, x1 - x0, y1 - y0};
}

ScreenRect project_screen_rect_to_norm1000(const ScreenRect& r, const ScreenshotViewport& vp) {
    if (vp.logical_width <= 0 || vp.logical_height <= 0) return {};
    int x0 = clamp_int(static_cast<int>(std::floor(((r.x - vp.logical_x) / static_cast<double>(std::max(1, vp.logical_width - 1))) * 1000.0 + 0.5)), 0, 1000);
    int y0 = clamp_int(static_cast<int>(std::floor(((r.y - vp.logical_y) / static_cast<double>(std::max(1, vp.logical_height - 1))) * 1000.0 + 0.5)), 0, 1000);
    int x1 = clamp_int(static_cast<int>(std::floor(((r.x + r.width - vp.logical_x) / static_cast<double>(std::max(1, vp.logical_width - 1))) * 1000.0 + 0.5)), x0, 1000);
    int y1 = clamp_int(static_cast<int>(std::floor(((r.y + r.height - vp.logical_y) / static_cast<double>(std::max(1, vp.logical_height - 1))) * 1000.0 + 0.5)), y0, 1000);
    return {x0, y0, x1 - x0, y1 - y0};
}

std::string default_halt_sentinel_path() {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path tmp = fs::temp_directory_path(ec);
    if (ec || tmp.empty()) {
#if defined(_WIN32)
        tmp = fs::path("C:\\Windows\\Temp");
#else
        tmp = fs::path("/tmp");
#endif
    }
#if defined(_WIN32)
    return (tmp / "phollama_computer_use.halt").string();
#else
    return (tmp / ("phollama_computer_use_" + std::to_string(static_cast<unsigned long>(::getuid())) + ".halt")).string();
#endif
}

// ---------------------------------------------------------------------------
// ComputerUseDriver
// ---------------------------------------------------------------------------
ComputerUseDriver::ComputerUseDriver(ComputerUseConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.halt_sentinel_path.empty()) {
        cfg_.halt_sentinel_path = default_halt_sentinel_path();
    }
}

void ComputerUseDriver::trigger_emergency_stop(std::string_view reason) {
    emergency_halted_.store(true, std::memory_order_release);
    std::string path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        halt_reason_ = std::string(reason);
        path = cfg_.halt_sentinel_path;
    }
    if (!path.empty()) {
        std::ofstream f(path, std::ios::trunc);
        if (f.good()) {
            f << reason << "\n";
        }
    }
}

void ComputerUseDriver::reset_emergency_stop() {
    std::string path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        halt_reason_.clear();
        human_interrupted_ = false;
        has_last_agent_cursor_ = false;
        last_target_pid_ = 0;
        last_target_window_id_ = 0;
        last_target_display_ = -1;
        path = cfg_.halt_sentinel_path;
    }
    if (!path.empty()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    emergency_halted_.store(false, std::memory_order_release);
}

void ComputerUseDriver::reset_turn_cursor_baseline() {
    std::lock_guard<std::mutex> lk(mu_);
    human_interrupted_ = false;
    has_last_agent_cursor_ = false;
    last_target_pid_ = 0;
    last_target_window_id_ = 0;
    last_target_display_ = -1;
}

bool ComputerUseDriver::is_emergency_halted() const noexcept {
    if (emergency_halted_.load(std::memory_order_acquire)) return true;
    return sentinel_file_exists();
}

std::string ComputerUseDriver::halt_reason() const {
    std::lock_guard<std::mutex> lk(mu_);
    return halt_reason_;
}

ComputerUseConfig ComputerUseDriver::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

void ComputerUseDriver::set_config(const ComputerUseConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    if (cfg_.halt_sentinel_path.empty()) {
        cfg_.halt_sentinel_path = default_halt_sentinel_path();
    }
}

bool ComputerUseDriver::sentinel_file_exists() const {
    std::string path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        path = cfg_.halt_sentinel_path;
    }
    if (path.empty()) return false;
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

bool ComputerUseDriver::write_sentinel_file(const std::string& reason) const {
    if (cfg_.halt_sentinel_path.empty()) return false;
    std::ofstream f(cfg_.halt_sentinel_path, std::ios::trunc);
    if (!f.good()) return false;
    f << reason << "\n";
    return true;
}

void ComputerUseDriver::remove_sentinel_file() const {
    if (cfg_.halt_sentinel_path.empty()) return;
    std::error_code ec;
    std::filesystem::remove(cfg_.halt_sentinel_path, ec);
}

bool ComputerUseDriver::check_and_latch_halt_locked(std::string& reason_out) {
    if (platform::is_emergency_hotkey_pressed()) {
        emergency_halted_.store(true, std::memory_order_release);
        halt_reason_ = "Emergency stop hotkey pressed";
        write_sentinel_file(halt_reason_);
        reason_out = halt_reason_;
        return true;
    }
    if (!cfg_.halt_sentinel_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(cfg_.halt_sentinel_path, ec)) {
            emergency_halted_.store(true, std::memory_order_release);
            if (halt_reason_.empty()) {
                std::ifstream f(cfg_.halt_sentinel_path);
                std::getline(f, halt_reason_);
                if (halt_reason_.empty()) halt_reason_ = "Emergency stop active (sentinel file present)";
            }
            reason_out = halt_reason_;
            return true;
        }
    }
    if (emergency_halted_.load(std::memory_order_acquire)) {
        reason_out = halt_reason_.empty() ? "Emergency stop active" : halt_reason_;
        return true;
    }
    return false;
}

bool ComputerUseDriver::resolve_display(int display_index, DisplayInfo& out, std::string& err_out) const {
    auto displays = platform::list_displays();
    if (displays.empty()) {
        err_out = "No active displays available";
        return false;
    }
    if (display_index < 0 || display_index >= static_cast<int>(displays.size())) {
        err_out = "Display index out of range: " + std::to_string(display_index) +
                  " (available: 0.." + std::to_string(displays.size() - 1) + ")";
        return false;
    }
    out = displays[static_cast<size_t>(display_index)];
    return true;
}

ScreenshotViewport ComputerUseDriver::ensure_viewport_locked(int display_index, int max_dim, std::string& err_out) {
    if (last_viewport_.valid && last_viewport_.display_index == display_index &&
        last_viewport_.logical_width > 0 && last_viewport_.image_width > 0) {
        return last_viewport_;
    }
    DisplayInfo d;
    if (!resolve_display(display_index, d, err_out)) {
        return {};
    }
    ScreenshotViewport vp;
    vp.valid = true;
    vp.display_index = d.index;
    vp.logical_x = d.logical_x;
    vp.logical_y = d.logical_y;
    vp.logical_width = std::max(1, d.logical_width);
    vp.logical_height = std::max(1, d.logical_height);
    int max_side = std::max(d.pixel_width > 0 ? d.pixel_width : d.logical_width,
                            d.pixel_height > 0 ? d.pixel_height : d.logical_height);
    double scale = (max_side > max_dim) ? (static_cast<double>(max_dim) / static_cast<double>(max_side)) : 1.0;
    int pw = d.pixel_width > 0 ? d.pixel_width : d.logical_width;
    int ph = d.pixel_height > 0 ? d.pixel_height : d.logical_height;
    vp.image_width = std::max(1, static_cast<int>(std::lround(pw * scale)));
    vp.image_height = std::max(1, static_cast<int>(std::lround(ph * scale)));
    last_viewport_ = vp;
    return vp;
}

bool ComputerUseDriver::check_human_interrupt_locked(std::string& err_out) {
    if (human_interrupted_) {
        err_out = "Paused because manual pointer movement was detected. Call computer(action=\"resume\") or click Resume to continue.";
        return true;
    }
    if (!cfg_.human_interrupt_guard || !has_last_agent_cursor_) {
        return false;
    }
    ScreenPoint cur;
    std::string perr;
    if (!platform::get_cursor_position(cur, perr)) {
        return false;
    }
    int dx = cur.x - last_agent_cursor_.x;
    int dy = cur.y - last_agent_cursor_.y;
    int thr = std::max(8, cfg_.human_interrupt_threshold_px);
    if (dx * dx + dy * dy > thr * thr) {
        human_interrupted_ = true;
        err_out = "Paused because manual pointer movement was detected (" +
                  std::to_string(dx) + "," + std::to_string(dy) +
                  " px from last agent position). Call computer(action=\"resume\") or click Resume to continue.";
        return true;
    }
    return false;
}

bool ComputerUseDriver::parse_coord(const JsonValue& args,
                                    const char* pair_key,
                                    const char* x_key,
                                    const char* y_key,
                                    double& x_out,
                                    double& y_out) const {
    const JsonValue& pair = args.at_or_null(pair_key);
    if (pair.is_array() && pair.as_array().size() >= 2) {
        const auto& a = pair.as_array();
        if (a[0].is_number() && a[1].is_number()) {
            x_out = a[0].as_double();
            y_out = a[1].as_double();
            return true;
        }
    }
    const JsonValue& vx = args.at_or_null(x_key);
    const JsonValue& vy = args.at_or_null(y_key);
    if (vx.is_number() && vy.is_number()) {
        x_out = vx.as_double();
        y_out = vy.as_double();
        return true;
    }
    return false;
}

ComputerUseResult ComputerUseDriver::make_status_result_locked(bool request_permissions) {
    ComputerUseResult res;
    std::string hreason;
    bool halted = check_and_latch_halt_locked(hreason);
    PlatformStatus st = platform::query_status(request_permissions);

    JsonArray displays_arr;
    for (const auto& d : st.displays) {
        JsonObject doj;
        doj["index"] = static_cast<int64_t>(d.index);
        doj["os_id"] = static_cast<int64_t>(d.os_id);
        doj["name"] = d.name;
        doj["is_primary"] = d.is_primary;
        doj["logical_x"] = static_cast<int64_t>(d.logical_x);
        doj["logical_y"] = static_cast<int64_t>(d.logical_y);
        doj["logical_width"] = static_cast<int64_t>(d.logical_width);
        doj["logical_height"] = static_cast<int64_t>(d.logical_height);
        doj["pixel_width"] = static_cast<int64_t>(d.pixel_width);
        doj["pixel_height"] = static_cast<int64_t>(d.pixel_height);
        doj["scale_factor"] = d.scale_factor;
        displays_arr.emplace_back(std::move(doj));
    }

    JsonObject out;
    out["os"] = st.os_name;
    out["backend"] = st.backend;
    out["screen_recording_granted"] = st.screen_recording_granted;
    out["accessibility_granted"] = st.accessibility_granted;
    out["screen_capture_available"] = st.screen_capture_available;
    out["input_injection_available"] = st.input_injection_available;
    out["window_inspection_available"] = st.window_inspection_available;
    out["ax_tree_available"] = st.ax_tree_available;
    out["emergency_halted"] = halted;
    out["human_interrupted"] = human_interrupted_;
    if (halted && !hreason.empty()) out["halt_reason"] = hreason;
    out["emergency_hotkey"] = (st.os_name == "macOS") ? "Cmd+Shift+Escape" : "Ctrl+Alt+Escape";
    if (!st.permission_hint.empty()) out["permission_hint"] = st.permission_hint;
    out["displays"] = std::move(displays_arr);
    if (last_viewport_.valid) {
        JsonObject vp;
        vp["display_index"] = static_cast<int64_t>(last_viewport_.display_index);
        vp["logical_x"] = static_cast<int64_t>(last_viewport_.logical_x);
        vp["logical_y"] = static_cast<int64_t>(last_viewport_.logical_y);
        vp["logical_width"] = static_cast<int64_t>(last_viewport_.logical_width);
        vp["logical_height"] = static_cast<int64_t>(last_viewport_.logical_height);
        vp["image_width"] = static_cast<int64_t>(last_viewport_.image_width);
        vp["image_height"] = static_cast<int64_t>(last_viewport_.image_height);
        out["last_viewport"] = std::move(vp);
    }

    res.ok = true;
    res.content = JsonValue(std::move(out)).dump(2);
    return res;
}

ComputerUseResult ComputerUseDriver::capture_screenshot_locked(int display_index, int max_dim, bool request_perm) {
    ComputerUseResult res;
    RgbaImage raw;
    DisplayInfo disp;
    std::string err;
    if (!platform::capture_display_rgba(display_index, request_perm, raw, disp, err)) {
        res.ok = false;
        res.error = err.empty() ? "Screenshot capture failed" : err;
        return res;
    }

    RgbaImage scaled = downscale_rgba_box(raw, max_dim);
    ScreenshotViewport vp;
    vp.valid = true;
    vp.display_index = disp.index;
    vp.logical_x = disp.logical_x;
    vp.logical_y = disp.logical_y;
    vp.logical_width = std::max(1, disp.logical_width);
    vp.logical_height = std::max(1, disp.logical_height);
    vp.image_width = scaled.width;
    vp.image_height = scaled.height;
    last_viewport_ = vp;

    if (cfg_.draw_cursor_overlay) {
        ScreenPoint cur;
        std::string cerr;
        if (platform::get_cursor_position(cur, cerr)) {
            if (cur.x >= disp.logical_x && cur.x < disp.logical_x + disp.logical_width &&
                cur.y >= disp.logical_y && cur.y < disp.logical_y + disp.logical_height) {
                ScreenRect r{cur.x, cur.y, 0, 0};
                ScreenRect ir = project_screen_rect_to_image(r, vp);
                draw_cursor_crosshair(scaled, ir.x, ir.y);
            }
        }
    }

    std::vector<uint8_t> png = encode_rgba_to_png(scaled);
    if (png.empty()) {
        res.ok = false;
        res.error = "Failed to encode screenshot as PNG";
        return res;
    }

    ComputerUseImage img;
    img.mime_type = "image/png";
    img.data_base64 = base64_encode_bytes(png.data(), png.size());
    img.width = scaled.width;
    img.height = scaled.height;
    res.images.push_back(std::move(img));

    JsonObject out;
    out["action"] = "screenshot";
    out["display_index"] = static_cast<int64_t>(disp.index);
    out["image_width"] = static_cast<int64_t>(scaled.width);
    out["image_height"] = static_cast<int64_t>(scaled.height);
    out["logical_x"] = static_cast<int64_t>(disp.logical_x);
    out["logical_y"] = static_cast<int64_t>(disp.logical_y);
    out["logical_width"] = static_cast<int64_t>(disp.logical_width);
    out["logical_height"] = static_cast<int64_t>(disp.logical_height);
    out["scale_factor"] = disp.scale_factor;
    out["png_bytes"] = static_cast<int64_t>(png.size());
    res.ok = true;
    res.content = JsonValue(std::move(out)).dump(2);
    return res;
}

ComputerUseResult ComputerUseDriver::make_cursor_position_result_locked(int display_index) {
    ComputerUseResult res;
    ScreenPoint pt;
    std::string err;
    if (!platform::get_cursor_position(pt, err)) {
        res.ok = false;
        res.error = err;
        return res;
    }
    JsonObject out;
    out["screen_x"] = static_cast<int64_t>(pt.x);
    out["screen_y"] = static_cast<int64_t>(pt.y);
    if (last_viewport_.valid && last_viewport_.display_index == display_index) {
        ScreenRect ir = project_screen_rect_to_image({pt.x, pt.y, 0, 0}, last_viewport_);
        ScreenRect nr = project_screen_rect_to_norm1000({pt.x, pt.y, 0, 0}, last_viewport_);
        out["image_x"] = static_cast<int64_t>(ir.x);
        out["image_y"] = static_cast<int64_t>(ir.y);
        out["norm1000_x"] = static_cast<int64_t>(nr.x);
        out["norm1000_y"] = static_cast<int64_t>(nr.y);
        out["display_index"] = static_cast<int64_t>(last_viewport_.display_index);
    }
    res.ok = true;
    res.content = JsonValue(std::move(out)).dump(2);
    return res;
}

ComputerUseResult ComputerUseDriver::make_list_windows_result_locked(const JsonValue& args) {
    ComputerUseResult res;
    bool include_min = args.at_or_null("include_minimized").as_bool(false);
    int max_w = clamp_int(static_cast<int>(args.at_or_null("max_windows").as_int(50)), 1, 200);
    std::string err;
    auto wins = platform::list_windows(include_min, max_w, err);
    auto displays = platform::list_displays();
    JsonArray arr;
    for (const auto& w : wins) {
        JsonObject o;
        o["window_id"] = static_cast<int64_t>(w.window_id);
        o["pid"] = w.pid;
        o["app_name"] = w.app_name;
        o["title"] = w.title;
        o["is_active"] = w.is_active;
        JsonObject b;
        b["x"] = static_cast<int64_t>(w.screen_bounds.x);
        b["y"] = static_cast<int64_t>(w.screen_bounds.y);
        b["width"] = static_cast<int64_t>(w.screen_bounds.width);
        b["height"] = static_cast<int64_t>(w.screen_bounds.height);
        o["screen_bounds"] = std::move(b);
        int cx = w.screen_bounds.x + w.screen_bounds.width / 2;
        int cy = w.screen_bounds.y + w.screen_bounds.height / 2;
        JsonArray cs;
        cs.emplace_back(static_cast<int64_t>(cx));
        cs.emplace_back(static_cast<int64_t>(cy));
        o["center_screen"] = std::move(cs);
        for (const auto& d : displays) {
            if (cx >= d.logical_x && cx < d.logical_x + d.logical_width &&
                cy >= d.logical_y && cy < d.logical_y + d.logical_height) {
                o["display_index"] = static_cast<int64_t>(d.index);
                break;
            }
        }
        if (last_viewport_.valid) {
            ScreenRect ir = project_screen_rect_to_image(w.screen_bounds, last_viewport_);
            JsonObject ib;
            ib["x"] = static_cast<int64_t>(ir.x);
            ib["y"] = static_cast<int64_t>(ir.y);
            ib["width"] = static_cast<int64_t>(ir.width);
            ib["height"] = static_cast<int64_t>(ir.height);
            o["image_bounds"] = std::move(ib);
        }
        arr.emplace_back(std::move(o));
    }
    JsonObject out;
    out["windows"] = std::move(arr);
    if (!err.empty()) out["note"] = err;
    res.ok = true;
    res.content = JsonValue(std::move(out)).dump(2);
    return res;
}

ComputerUseResult ComputerUseDriver::make_ax_tree_result_locked(const JsonValue& args) {
    ComputerUseResult res;
    int64_t pid = args.at_or_null("pid").as_int(0);
    uint64_t wid = static_cast<uint64_t>(std::max<int64_t>(0, args.at_or_null("window_id").as_int(0)));
    int max_depth = clamp_int(static_cast<int>(args.at_or_null("max_depth").as_int(10)), 1, 16);
    int max_nodes = clamp_int(static_cast<int>(args.at_or_null("max_nodes").as_int(160)), 1, 500);
    std::string err;
    auto nodes = platform::inspect_ax_tree(pid, wid, max_depth, max_nodes, err);
    if (nodes.empty() && !err.empty()) {
        res.ok = false;
        res.error = err;
        return res;
    }
    if (!nodes.empty()) {
        if (pid > 0) last_target_pid_ = pid;
        if (wid > 0) last_target_window_id_ = wid;
    }
    JsonArray arr;
    for (const auto& n : nodes) {
        JsonObject o;
        o["depth"] = static_cast<int64_t>(n.depth);
        if (!n.role.empty()) o["role"] = n.role;
        if (!n.title.empty()) o["title"] = n.title;
        if (!n.description.empty()) o["description"] = n.description;
        if (!n.value.empty()) o["value"] = n.value;
        if (!n.automation_id.empty()) o["automation_id"] = n.automation_id;
        o["enabled"] = n.enabled;
        if (n.focused) o["focused"] = true;
        if (n.has_bounds) {
            JsonObject b;
            b["x"] = static_cast<int64_t>(n.screen_bounds.x);
            b["y"] = static_cast<int64_t>(n.screen_bounds.y);
            b["width"] = static_cast<int64_t>(n.screen_bounds.width);
            b["height"] = static_cast<int64_t>(n.screen_bounds.height);
            o["screen_bounds"] = std::move(b);
            JsonArray cs;
            cs.emplace_back(static_cast<int64_t>(n.screen_bounds.x + n.screen_bounds.width / 2));
            cs.emplace_back(static_cast<int64_t>(n.screen_bounds.y + n.screen_bounds.height / 2));
            o["center_screen"] = std::move(cs);
            if (last_viewport_.valid) {
                ScreenRect ir = project_screen_rect_to_image(n.screen_bounds, last_viewport_);
                JsonObject ib;
                ib["x"] = static_cast<int64_t>(ir.x);
                ib["y"] = static_cast<int64_t>(ir.y);
                ib["width"] = static_cast<int64_t>(ir.width);
                ib["height"] = static_cast<int64_t>(ir.height);
                o["image_bounds"] = std::move(ib);
            }
        }
        arr.emplace_back(std::move(o));
    }
    JsonObject out;
    out["count"] = static_cast<int64_t>(arr.size());
    out["nodes"] = std::move(arr);
    if (!err.empty()) out["note"] = err;
    res.ok = true;
    res.content = JsonValue(std::move(out)).dump();
    return res;
}

void ComputerUseDriver::append_post_action_screenshot_locked(const JsonValue& args,
                                                             int display_index,
                                                             int max_dim,
                                                             JsonObject& payload,
                                                             ComputerUseResult& result) {
    bool include_ss = args.at_or_null("include_screenshot").as_bool(true);
    if (!include_ss) return;
    int settle_ms = clamp_int(static_cast<int>(args.at_or_null("settle_ms").as_int(cfg_.default_settle_ms)), 0, 5000);
    if (settle_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(settle_ms));
    }
    ComputerUseResult ss = capture_screenshot_locked(display_index, max_dim, false);
    if (ss.ok && !ss.images.empty()) {
        payload["screenshot_display_index"] = static_cast<int64_t>(display_index);
        payload["screenshot_width"] = static_cast<int64_t>(ss.images[0].width);
        payload["screenshot_height"] = static_cast<int64_t>(ss.images[0].height);
        result.images.push_back(std::move(ss.images[0]));
    } else if (!ss.ok) {
        payload["screenshot_error"] = ss.error;
    }
}

ComputerUseResult ComputerUseDriver::execute_tool(std::string_view tool_name, const JsonValue& args_in) {
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&](ComputerUseResult r) {
        const auto t1 = std::chrono::steady_clock::now();
        r.duration_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return r;
    };

    const JsonValue args = args_in.is_object() ? args_in : JsonValue(JsonObject{});
    const std::string action = to_lower_ascii(args.at_or_null("action").as_string());

    if (tool_name != "computer_inspect" && tool_name != "computer") {
        ComputerUseResult r;
        r.error = "Unknown computer use tool: " + std::string(tool_name);
        return finish(std::move(r));
    }

    if (tool_name == "computer_inspect") {
        std::string eff = action.empty() ? "screenshot" : action;
        if (eff != "status" && eff != "screenshot" && eff != "list_windows" &&
            eff != "ax_tree" && eff != "cursor_position") {
            ComputerUseResult r;
            r.error = "Unsupported computer_inspect action '" + eff +
                      "'. Allowed: status, screenshot, list_windows, ax_tree, cursor_position.";
            return finish(std::move(r));
        }
        std::lock_guard<std::mutex> lk(mu_);
        int disp_idx = static_cast<int>(std::max<int64_t>(0, args.at_or_null("display").as_int(0)));
        int max_dim = clamp_int(static_cast<int>(args.at_or_null("max_image_dim").as_int(cfg_.max_image_dim)), kMinMaxDim, kMaxMaxDim);
        bool req_perm = args.at_or_null("request_permissions").as_bool(false);
        if (eff == "status") return finish(make_status_result_locked(req_perm));
        if (eff == "screenshot") return finish(capture_screenshot_locked(disp_idx, max_dim, req_perm));
        if (eff == "list_windows") return finish(make_list_windows_result_locked(args));
        if (eff == "ax_tree") return finish(make_ax_tree_result_locked(args));
        return finish(make_cursor_position_result_locked(disp_idx));
    }

    // tool_name == "computer"
    if (action.empty()) {
        ComputerUseResult r;
        r.error = "Missing required 'action' field for computer tool.";
        return finish(std::move(r));
    }

    // Sequential action batching (executes before locking mu_ so each sub-action re-checks INV-S1..S4 cleanly).
    if (action == "batch") {
        const JsonValue& arr_v = args.at_or_null("actions");
        if (!arr_v.is_array() || arr_v.as_array().empty()) {
            ComputerUseResult r;
            r.error = "action='batch' requires a non-empty 'actions' array.";
            return finish(std::move(r));
        }
        const auto& arr = arr_v.as_array();
        if (arr.size() > 32) {
            ComputerUseResult r;
            r.error = "action='batch' supports at most 32 sub-actions.";
            return finish(std::move(r));
        }
        const bool top_approved = args.at_or_null("user_approved").as_bool(false);
        const bool final_ss = args.at_or_null("include_screenshot").as_bool(true);
        const int step_delay = clamp_int(static_cast<int>(args.at_or_null("step_delay_ms").as_int(220)), 0, 2000);

        ComputerUseResult br;
        JsonArray steps_arr;
        int64_t active_pid = args.at_or_null("pid").as_int(0);
        int64_t active_wid = std::max<int64_t>(0, args.at_or_null("window_id").as_int(0));
        for (size_t i = 0; i < arr.size(); ++i) {
            if (!arr[i].is_object()) {
                br.error = "batch sub-action at index " + std::to_string(i) + " must be an object.";
                return finish(std::move(br));
            }
            JsonObject sub = arr[i].as_object();
            const std::string sub_act = to_lower_ascii(JsonValue(sub).at_or_null("action").as_string());
            if (sub_act.empty() || sub_act == "batch") {
                br.error = "Invalid batch sub-action at index " + std::to_string(i) + " (empty or nested batch).";
                return finish(std::move(br));
            }
            if (!sub.count("pid") && active_pid > 0) {
                sub["pid"] = active_pid;
            }
            if (!sub.count("window_id") && active_wid > 0) {
                sub["window_id"] = active_wid;
            }
            for (const char* k : {"display", "coordinate_space"}) {
                if (!sub.count(k) && args.contains(k)) {
                    sub[k] = args.at_or_null(k);
                }
            }
            if (i == 0 && top_approved) {
                sub["user_approved"] = true;
            }
            if (!sub.count("include_screenshot")) {
                sub["include_screenshot"] = (i + 1 == arr.size()) ? final_ss : false;
            }
            ComputerUseResult sr = execute_tool("computer", JsonValue(std::move(sub)));
            if (!sr.ok) {
                return finish(std::move(sr));
            }
            try {
                JsonValue step_json = JsonValue::parse(sr.content);
                if (sub_act == "focus_window") {
                    int64_t fpid = step_json.at_or_null("pid").as_int(0);
                    int64_t fwid = std::max<int64_t>(0, step_json.at_or_null("window_id").as_int(0));
                    if (fpid > 0) active_pid = fpid;
                    if (fwid > 0) active_wid = fwid;
                }
                steps_arr.emplace_back(std::move(step_json));
            } catch (...) {
                steps_arr.emplace_back(sr.content);
            }
            if (i + 1 == arr.size() && !sr.images.empty()) {
                br.images = std::move(sr.images);
            }
            if (i + 1 < arr.size() && step_delay > 0) {
                int rem = step_delay;
                while (rem > 0) {
                    int sl = std::min(rem, 100);
                    std::this_thread::sleep_for(std::chrono::milliseconds(sl));
                    rem -= sl;
                    if (platform::is_emergency_hotkey_pressed()) {
                        trigger_emergency_stop("Emergency stop hotkey pressed during batch");
                        br.error = "Blocked by emergency stop hotkey during batch.";
                        return finish(std::move(br));
                    }
                }
            }
        }
        JsonObject out;
        out["action"] = "batch";
        out["completed_steps"] = static_cast<int64_t>(steps_arr.size());
        out["steps"] = std::move(steps_arr);
        br.ok = true;
        br.content = JsonValue(std::move(out)).dump();
        return finish(std::move(br));
    }

    std::lock_guard<std::mutex> lk(mu_);
    int disp_idx = static_cast<int>(std::max<int64_t>(0, args.at_or_null("display").as_int(0)));
    int max_dim = clamp_int(static_cast<int>(args.at_or_null("max_image_dim").as_int(cfg_.max_image_dim)), kMinMaxDim, kMaxMaxDim);
    bool req_perm = args.at_or_null("request_permissions").as_bool(false);

    // Control actions (always allowed)
    if (action == "emergency_stop") {
        std::string reason = args.at_or_null("reason").as_string_or("Emergency stop triggered via tool");
        emergency_halted_.store(true, std::memory_order_release);
        halt_reason_ = reason;
        write_sentinel_file(reason);
        ComputerUseResult r;
        r.ok = true;
        JsonObject o;
        o["action"] = "emergency_stop";
        o["emergency_halted"] = true;
        o["reason"] = reason;
        r.content = JsonValue(std::move(o)).dump(2);
        return finish(std::move(r));
    }
    if (action == "resume") {
        if (platform::is_emergency_hotkey_pressed()) {
            ComputerUseResult r;
            r.ok = false;
            r.error = "Cannot resume while emergency stop hotkey is still held down.";
            return finish(std::move(r));
        }
        remove_sentinel_file();
        halt_reason_.clear();
        human_interrupted_ = false;
        has_last_agent_cursor_ = false;
        emergency_halted_.store(false, std::memory_order_release);
        ComputerUseResult r;
        r.ok = true;
        JsonObject o;
        o["action"] = "resume";
        o["emergency_halted"] = false;
        o["human_interrupted"] = false;
        r.content = JsonValue(std::move(o)).dump(2);
        return finish(std::move(r));
    }

    // Read-only actions (permitted even when halted)
    if (action == "status") return finish(make_status_result_locked(req_perm));
    if (action == "screenshot") return finish(capture_screenshot_locked(disp_idx, max_dim, req_perm));
    if (action == "cursor_position") return finish(make_cursor_position_result_locked(disp_idx));
    if (action == "list_windows") return finish(make_list_windows_result_locked(args));
    if (action == "ax_tree") return finish(make_ax_tree_result_locked(args));

    // Mutating actions: strictly enforce INV-S1, INV-S2, INV-S3 before any OS side effect.
    std::string halt_err;
    if (check_and_latch_halt_locked(halt_err)) {
        ComputerUseResult r;
        r.ok = false;
        r.error = "Blocked by emergency stop: " + halt_err +
                  ". Call computer(action=\"resume\") or click Resume in Phollama to clear.";
        return finish(std::move(r));
    }
    if (args.at_or_null("user_approved").as_bool(false)) {
        human_interrupted_ = false;
        has_last_agent_cursor_ = false;
    }
    std::string hi_err;
    if (check_human_interrupt_locked(hi_err)) {
        ComputerUseResult r;
        r.ok = false;
        r.error = hi_err;
        return finish(std::move(r));
    }

    const bool has_explicit_cs = args.contains("coordinate_space") && args.at_or_null("coordinate_space").is_string();
    const bool has_explicit_disp = args.contains("display") && args.at_or_null("display").is_number();
    if (has_explicit_disp) {
        last_target_display_ = disp_idx;
    }
    auto update_disp_from_point = [&](int sx, int sy) {
        if (!has_explicit_disp) {
            auto ds = platform::list_displays();
            if (!ds.empty()) {
                disp_idx = pick_display_for_screen_point(ds, sx, sy);
                last_target_display_ = disp_idx;
            }
        }
    };
    auto update_disp_from_window = [&](const WindowInfo& w) {
        if (w.screen_bounds.width > 0 && w.screen_bounds.height > 0) {
            update_disp_from_point(w.screen_bounds.x + w.screen_bounds.width / 2,
                                   w.screen_bounds.y + w.screen_bounds.height / 2);
        }
    };
    std::string coord_space = has_explicit_cs
                                  ? to_lower_ascii(args.at_or_null("coordinate_space").as_string())
                                  : "image";
    if (coord_space != "image" && coord_space != "normalized_1000" && coord_space != "screen") {
        coord_space = "image";
    }

    auto resolve_target_pt = [&](const char* pair_key,
                                 const char* x_key,
                                 const char* y_key,
                                 ScreenPoint& out_pt,
                                 std::string& err_out) -> bool {
        double raw_x = 0.0, raw_y = 0.0;
        std::string eff_cs = coord_space;
        bool has_coords = parse_coord(args, pair_key, x_key, y_key, raw_x, raw_y);
        if (!has_coords && std::string(pair_key) == "coordinate") {
            const std::string target_lbl = args.at_or_null("target").as_string();
            if (!target_lbl.empty()) {
                const int64_t req_pid = args.at_or_null("pid").as_int(0);
                const uint64_t req_wid = static_cast<uint64_t>(std::max<int64_t>(0, args.at_or_null("window_id").as_int(0)));
                std::string ax_err;
                auto nodes = platform::inspect_ax_tree(req_pid, req_wid, 12, 240, ax_err);
                AxNodeInfo matched;
                std::vector<std::string> avail;
                bool found = find_ax_target_node(nodes, target_lbl, matched, &avail);
                if (!found && req_pid <= 0 && req_wid == 0 && (last_target_pid_ > 0 || last_target_window_id_ > 0)) {
                    std::string fb_err;
                    auto fb_nodes = platform::inspect_ax_tree(last_target_pid_, last_target_window_id_, 12, 240, fb_err);
                    std::vector<std::string> fb_avail;
                    found = find_ax_target_node(fb_nodes, target_lbl, matched, &fb_avail);
                    if (!found && !fb_avail.empty()) avail = std::move(fb_avail);
                }
                if (!found) {
                    std::string msg = "Could not find UI element matching target '" + target_lbl + "' in ax_tree";
                    if (!avail.empty()) {
                        msg += ". Available targets: [";
                        for (size_t i = 0; i < avail.size(); ++i) {
                            if (i > 0) msg += ", ";
                            msg += avail[i];
                        }
                        msg += "]";
                    }
                    err_out = std::move(msg);
                    return false;
                }
                raw_x = matched.screen_bounds.x + matched.screen_bounds.width * 0.5;
                raw_y = matched.screen_bounds.y + matched.screen_bounds.height * 0.5;
                eff_cs = "screen";
                has_coords = true;
            }
        }
        if (!has_coords) {
            err_out = std::string("Missing coordinates (provide ") + pair_key + ": [x, y], " + x_key + "/" + y_key + ", or target)";
            return false;
        }
        if (!has_explicit_cs && eff_cs != "screen" && (!last_viewport_.valid || raw_x < 0.0 || raw_y < 0.0)) {
            eff_cs = "screen";
        }
        if (eff_cs == "screen" && !has_explicit_disp) {
            auto displays = platform::list_displays();
            if (!displays.empty()) {
                disp_idx = pick_display_for_screen_point(
                    displays,
                    static_cast<int>(std::floor(raw_x + 0.5)),
                    static_cast<int>(std::floor(raw_y + 0.5)));
                last_target_display_ = disp_idx;
            }
        }
        ScreenshotViewport vp = ensure_viewport_locked(disp_idx, max_dim, err_out);
        if (!vp.valid) return false;
        out_pt = map_to_os_point(raw_x, raw_y, eff_cs, vp);
        return true;
    };

    auto record_agent_cursor = [&](const ScreenPoint& pt) {
        last_agent_cursor_ = pt;
        has_last_agent_cursor_ = true;
    };

    ComputerUseResult res;
    JsonObject payload;
    payload["action"] = action;
    std::string err;

    if (action == "mouse_move") {
        ScreenPoint pt;
        if (!resolve_target_pt("coordinate", "x", "y", pt, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        if (!platform::mouse_move(pt.x, pt.y, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        record_agent_cursor(pt);
        payload["screen_x"] = static_cast<int64_t>(pt.x);
        payload["screen_y"] = static_cast<int64_t>(pt.y);
    } else if (action == "left_click" || action == "right_click" || action == "middle_click" ||
               action == "double_click" || action == "triple_click") {
        ScreenPoint pt;
        double rx = 0.0, ry = 0.0;
        if (parse_coord(args, "coordinate", "x", "y", rx, ry) || !args.at_or_null("target").as_string().empty()) {
            if (!resolve_target_pt("coordinate", "x", "y", pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            const std::string tlbl = args.at_or_null("target").as_string();
            if (!tlbl.empty()) payload["target"] = tlbl;
        } else {
            if (!platform::get_cursor_position(pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            update_disp_from_point(pt.x, pt.y);
        }
        int btn = 0;
        int clicks = 1;
        if (action == "right_click") btn = 1;
        else if (action == "middle_click") btn = 2;
        else if (action == "double_click") clicks = 2;
        else if (action == "triple_click") clicks = 3;
        if (!platform::mouse_click(pt.x, pt.y, btn, clicks, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        record_agent_cursor(pt);
        payload["screen_x"] = static_cast<int64_t>(pt.x);
        payload["screen_y"] = static_cast<int64_t>(pt.y);
    } else if (action == "left_mouse_down" || action == "left_mouse_up") {
        ScreenPoint pt;
        double rx = 0.0, ry = 0.0;
        if (parse_coord(args, "coordinate", "x", "y", rx, ry) || !args.at_or_null("target").as_string().empty()) {
            if (!resolve_target_pt("coordinate", "x", "y", pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            const std::string tlbl = args.at_or_null("target").as_string();
            if (!tlbl.empty()) payload["target"] = tlbl;
        } else {
            if (!platform::get_cursor_position(pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            update_disp_from_point(pt.x, pt.y);
        }
        bool ok = (action == "left_mouse_down")
                      ? platform::mouse_button_down(pt.x, pt.y, 0, 1, err)
                      : platform::mouse_button_up(pt.x, pt.y, 0, 1, err);
        if (!ok) {
            res.error = err;
            return finish(std::move(res));
        }
        record_agent_cursor(pt);
        payload["screen_x"] = static_cast<int64_t>(pt.x);
        payload["screen_y"] = static_cast<int64_t>(pt.y);
    } else if (action == "left_click_drag") {
        ScreenPoint start_pt, end_pt;
        if (!resolve_target_pt("start_coordinate", "start_x", "start_y", start_pt, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        if (!resolve_target_pt("coordinate", "x", "y", end_pt, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        int dur = clamp_int(static_cast<int>(args.at_or_null("duration_ms").as_int(250)), 10, 5000);
        if (!platform::mouse_drag(start_pt.x, start_pt.y, end_pt.x, end_pt.y, 0, dur, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        record_agent_cursor(end_pt);
        payload["start_screen_x"] = static_cast<int64_t>(start_pt.x);
        payload["start_screen_y"] = static_cast<int64_t>(start_pt.y);
        payload["screen_x"] = static_cast<int64_t>(end_pt.x);
        payload["screen_y"] = static_cast<int64_t>(end_pt.y);
    } else if (action == "scroll") {
        ScreenPoint pt;
        double rx = 0.0, ry = 0.0;
        if (parse_coord(args, "coordinate", "x", "y", rx, ry) || !args.at_or_null("target").as_string().empty()) {
            if (!resolve_target_pt("coordinate", "x", "y", pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            const std::string tlbl = args.at_or_null("target").as_string();
            if (!tlbl.empty()) payload["target"] = tlbl;
        } else {
            if (!platform::get_cursor_position(pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            update_disp_from_point(pt.x, pt.y);
        }
        int amount = clamp_int(static_cast<int>(args.at_or_null("scroll_amount").as_int(5)), 1, 100);
        std::string dir = to_lower_ascii(args.at_or_null("scroll_direction").as_string_or("down"));
        int dx = 0, dy = 0;
        if (dir == "up") dy = amount;
        else if (dir == "down") dy = -amount;
        else if (dir == "left") dx = amount;
        else if (dir == "right") dx = -amount;
        else {
            res.error = "Invalid scroll_direction '" + dir + "'. Use up, down, left, or right.";
            return finish(std::move(res));
        }
        if (!platform::mouse_scroll(pt.x, pt.y, dx, dy, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        record_agent_cursor(pt);
        payload["scroll_direction"] = dir;
        payload["scroll_amount"] = static_cast<int64_t>(amount);
    } else if (action == "type") {
        std::string text = args.at_or_null("text").as_string();
        if (text.empty()) {
            res.error = "Missing required 'text' argument for type action.";
            return finish(std::move(res));
        }
        if (text.size() > 16384) {
            res.error = "Text too long for type action (max 16384 bytes).";
            return finish(std::move(res));
        }
        const uint64_t wid = static_cast<uint64_t>(std::max<int64_t>(0, args.at_or_null("window_id").as_int(0)));
        const int64_t pid = args.at_or_null("pid").as_int(0);
        std::string query = args.at_or_null("app_name").as_string();
        if (query.empty()) query = args.at_or_null("title").as_string();
        bool resolved_win_disp = false;
        if (wid != 0 || pid != 0 || !query.empty()) {
            WindowInfo focused_win;
            if (!platform::focus_window(wid, pid, query, focused_win, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            if (focused_win.pid > 0) last_target_pid_ = focused_win.pid;
            if (focused_win.window_id > 0) last_target_window_id_ = focused_win.window_id;
            update_disp_from_window(focused_win);
            resolved_win_disp = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            payload["pid"] = focused_win.pid;
            payload["window_id"] = static_cast<int64_t>(focused_win.window_id);
        }
        double rx = 0.0, ry = 0.0;
        bool clicked_pt = false;
        if (parse_coord(args, "coordinate", "x", "y", rx, ry) || !args.at_or_null("target").as_string().empty()) {
            ScreenPoint pt;
            if (!resolve_target_pt("coordinate", "x", "y", pt, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            if (!platform::mouse_click(pt.x, pt.y, 0, 1, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            record_agent_cursor(pt);
            clicked_pt = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            payload["screen_x"] = static_cast<int64_t>(pt.x);
            payload["screen_y"] = static_cast<int64_t>(pt.y);
        }
        if (!has_explicit_disp && !resolved_win_disp && !clicked_pt) {
            std::string lerr;
            auto wins = platform::list_windows(false, 60, lerr);
            const WindowInfo* chosen = nullptr;
            if (last_target_window_id_ > 0) {
                for (const auto& w : wins) {
                    if (w.window_id == last_target_window_id_) { chosen = &w; break; }
                }
            }
            if (!chosen && last_target_pid_ > 0) {
                for (const auto& w : wins) {
                    if (w.pid == last_target_pid_) { chosen = &w; break; }
                }
            }
            if (!chosen) {
                for (const auto& w : wins) {
                    if (w.is_active) { chosen = &w; break; }
                }
            }
            if (chosen) {
                update_disp_from_window(*chosen);
            } else if (last_target_display_ >= 0) {
                disp_idx = last_target_display_;
            }
        }
        if (!platform::type_text(text, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        payload["typed_bytes"] = static_cast<int64_t>(text.size());
    } else if (action == "key") {
        std::string key = args.at_or_null("text").as_string();
        if (key.empty()) key = args.at_or_null("key").as_string();
        if (key.empty()) {
            res.error = "Missing required 'key' (or 'text') argument for key action.";
            return finish(std::move(res));
        }
        const uint64_t wid = static_cast<uint64_t>(std::max<int64_t>(0, args.at_or_null("window_id").as_int(0)));
        const int64_t pid = args.at_or_null("pid").as_int(0);
        std::string query = args.at_or_null("app_name").as_string();
        if (query.empty()) query = args.at_or_null("title").as_string();
        bool resolved_win_disp = false;
        if (wid != 0 || pid != 0 || !query.empty()) {
            WindowInfo focused_win;
            if (!platform::focus_window(wid, pid, query, focused_win, err)) {
                res.error = err;
                return finish(std::move(res));
            }
            if (focused_win.pid > 0) last_target_pid_ = focused_win.pid;
            if (focused_win.window_id > 0) last_target_window_id_ = focused_win.window_id;
            update_disp_from_window(focused_win);
            resolved_win_disp = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            payload["pid"] = focused_win.pid;
            payload["window_id"] = static_cast<int64_t>(focused_win.window_id);
        }
        if (!has_explicit_disp && !resolved_win_disp) {
            std::string lerr;
            auto wins = platform::list_windows(false, 60, lerr);
            const WindowInfo* chosen = nullptr;
            if (last_target_window_id_ > 0) {
                for (const auto& w : wins) {
                    if (w.window_id == last_target_window_id_) { chosen = &w; break; }
                }
            }
            if (!chosen && last_target_pid_ > 0) {
                for (const auto& w : wins) {
                    if (w.pid == last_target_pid_) { chosen = &w; break; }
                }
            }
            if (!chosen) {
                for (const auto& w : wins) {
                    if (w.is_active) { chosen = &w; break; }
                }
            }
            if (chosen) {
                update_disp_from_window(*chosen);
            } else if (last_target_display_ >= 0) {
                disp_idx = last_target_display_;
            }
        }
        if (!platform::press_key_combo(key, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        payload["key"] = key;
    } else if (action == "wait") {
        if (!has_explicit_disp && last_target_display_ >= 0) {
            disp_idx = last_target_display_;
        }
        double secs = args.at_or_null("duration").as_double(1.0);
        int ms = args.at_or_null("duration_ms").is_number()
                     ? static_cast<int>(args.at_or_null("duration_ms").as_int(1000))
                     : static_cast<int>(std::lround(secs * 1000.0));
        ms = clamp_int(ms, 0, 15000);
        if (ms > 0) {
            int remaining = ms;
            while (remaining > 0) {
                int step = std::min(remaining, 100);
                std::this_thread::sleep_for(std::chrono::milliseconds(step));
                remaining -= step;
                if (platform::is_emergency_hotkey_pressed()) {
                    emergency_halted_.store(true, std::memory_order_release);
                    halt_reason_ = "Emergency stop hotkey pressed during wait";
                    write_sentinel_file(halt_reason_);
                    res.error = halt_reason_;
                    return finish(std::move(res));
                }
            }
        }
        payload["waited_ms"] = static_cast<int64_t>(ms);
    } else if (action == "focus_window") {
        uint64_t wid = static_cast<uint64_t>(std::max<int64_t>(0, args.at_or_null("window_id").as_int(0)));
        int64_t pid = args.at_or_null("pid").as_int(0);
        std::string query = args.at_or_null("app_name").as_string();
        if (query.empty()) query = args.at_or_null("title").as_string();
        if (wid == 0 && pid == 0 && query.empty()) {
            res.error = "focus_window requires window_id, pid, app_name, or title.";
            return finish(std::move(res));
        }
        WindowInfo target;
        if (!platform::focus_window(wid, pid, query, target, err)) {
            res.error = err;
            return finish(std::move(res));
        }
        if (target.pid > 0) last_target_pid_ = target.pid;
        if (target.window_id > 0) last_target_window_id_ = target.window_id;
        update_disp_from_window(target);
        payload["window_id"] = static_cast<int64_t>(target.window_id);
        payload["pid"] = target.pid;
        payload["app_name"] = target.app_name;
        payload["title"] = target.title;
    } else {
        res.error = "Unsupported computer action '" + action + "'.";
        return finish(std::move(res));
    }

    append_post_action_screenshot_locked(args, disp_idx, max_dim, payload, res);
    res.ok = true;
    res.content = JsonValue(std::move(payload)).dump(2);
    return finish(std::move(res));
}

ComputerUseDriver& shared_computer_use_driver() {
    static ComputerUseDriver g_driver;
    return g_driver;
}

// ---------------------------------------------------------------------------
// Tool Schemas & Shared MCP Protocol Helpers
// ---------------------------------------------------------------------------
JsonObject computer_inspect_parameters_schema() {
    JsonObject props;

    JsonObject action_p;
    action_p["type"] = "string";
    JsonArray a_enum;
    for (const char* v : {"status", "screenshot", "list_windows", "ax_tree", "cursor_position"}) {
        a_enum.emplace_back(v);
    }
    action_p["enum"] = std::move(a_enum);
    action_p["description"] = "Read-only inspection action to perform.";
    props["action"] = std::move(action_p);

    JsonObject disp_p;
    disp_p["type"] = "integer";
    disp_p["description"] = "Target display index (0 = primary).";
    props["display"] = std::move(disp_p);

    JsonObject maxd_p;
    maxd_p["type"] = "integer";
    maxd_p["description"] = "Maximum width or height for captured screenshot (default 1280).";
    props["max_image_dim"] = std::move(maxd_p);

    JsonObject pid_p;
    pid_p["type"] = "integer";
    pid_p["description"] = "Optional target PID for ax_tree.";
    props["pid"] = std::move(pid_p);

    JsonObject wid_p;
    wid_p["type"] = "integer";
    wid_p["description"] = "Optional target window ID for ax_tree.";
    props["window_id"] = std::move(wid_p);

    JsonObject md_p;
    md_p["type"] = "integer";
    md_p["description"] = "Max depth for ax_tree traversal (default 10).";
    props["max_depth"] = std::move(md_p);

    JsonObject mn_p;
    mn_p["type"] = "integer";
    mn_p["description"] = "Max nodes returned by ax_tree (default 160).";
    props["max_nodes"] = std::move(mn_p);

    JsonObject inc_min;
    inc_min["type"] = "boolean";
    inc_min["description"] = "Include minimized windows in list_windows.";
    props["include_minimized"] = std::move(inc_min);

    JsonObject req_perm;
    req_perm["type"] = "boolean";
    req_perm["description"] = "Request OS Screen Recording/Accessibility permissions if missing (macOS).";
    props["request_permissions"] = std::move(req_perm);

    JsonObject schema;
    schema["type"] = "object";
    schema["properties"] = std::move(props);
    JsonArray req;
    req.emplace_back("action");
    schema["required"] = std::move(req);
    return schema;
}

JsonObject computer_control_parameters_schema() {
    JsonObject props;

    JsonObject action_p;
    action_p["type"] = "string";
    JsonArray a_enum;
    for (const char* v : {
             "left_click", "right_click", "middle_click", "double_click", "triple_click",
             "mouse_move", "left_mouse_down", "left_mouse_up", "left_click_drag",
             "scroll", "type", "key", "wait", "focus_window", "batch",
             "resume", "emergency_stop",
             "screenshot", "status", "cursor_position", "list_windows", "ax_tree"}) {
        a_enum.emplace_back(v);
    }
    action_p["enum"] = std::move(a_enum);
    action_p["description"] = "Desktop GUI action to execute.";
    props["action"] = std::move(action_p);

    JsonObject coord_p;
    coord_p["type"] = "array";
    JsonObject num_item;
    num_item["type"] = "number";
    coord_p["items"] = num_item;
    coord_p["description"] = "Target [x, y] coordinate pair.";
    props["coordinate"] = std::move(coord_p);

    JsonObject start_p;
    start_p["type"] = "array";
    start_p["items"] = num_item;
    start_p["description"] = "Starting [x, y] coordinate pair for left_click_drag.";
    props["start_coordinate"] = std::move(start_p);

    JsonObject x_p;
    x_p["type"] = "number";
    x_p["description"] = "Alternative flat X coordinate.";
    props["x"] = std::move(x_p);
    JsonObject y_p;
    y_p["type"] = "number";
    y_p["description"] = "Alternative flat Y coordinate.";
    props["y"] = std::move(y_p);

    JsonObject sx_p;
    sx_p["type"] = "number";
    sx_p["description"] = "Alternative flat start X coordinate for drag.";
    props["start_x"] = std::move(sx_p);
    JsonObject sy_p;
    sy_p["type"] = "number";
    sy_p["description"] = "Alternative flat start Y coordinate for drag.";
    props["start_y"] = std::move(sy_p);

    JsonObject cs_p;
    cs_p["type"] = "string";
    JsonArray cs_enum;
    cs_enum.emplace_back("image");
    cs_enum.emplace_back("normalized_1000");
    cs_enum.emplace_back("screen");
    cs_p["enum"] = std::move(cs_enum);
    cs_p["description"] = "Coordinate space: image pixels (default), normalized_1000 (0..1000), or OS logical screen (use 'screen' with center_screen from ax_tree or list_windows).";
    props["coordinate_space"] = std::move(cs_p);

    JsonObject text_p;
    text_p["type"] = "string";
    text_p["description"] = "Text to type (for type) or key combination such as 'Return', 'cmd+l', 'ctrl+c' (for key).";
    props["text"] = std::move(text_p);

    JsonObject key_p;
    key_p["type"] = "string";
    key_p["description"] = "Key or combo alias for action='key'.";
    props["key"] = std::move(key_p);

    JsonObject sdir_p;
    sdir_p["type"] = "string";
    JsonArray sd_enum;
    for (const char* v : {"up", "down", "left", "right"}) sd_enum.emplace_back(v);
    sdir_p["enum"] = std::move(sd_enum);
    sdir_p["description"] = "Scroll direction.";
    props["scroll_direction"] = std::move(sdir_p);

    JsonObject samt_p;
    samt_p["type"] = "integer";
    samt_p["description"] = "Scroll ticks (default 5).";
    props["scroll_amount"] = std::move(samt_p);

    JsonObject dur_p;
    dur_p["type"] = "number";
    dur_p["description"] = "Wait duration in seconds.";
    props["duration"] = std::move(dur_p);

    JsonObject dms_p;
    dms_p["type"] = "integer";
    dms_p["description"] = "Drag or wait duration in milliseconds.";
    props["duration_ms"] = std::move(dms_p);

    JsonObject disp_p;
    disp_p["type"] = "integer";
    disp_p["description"] = "Target display index (0 = primary).";
    props["display"] = std::move(disp_p);

    JsonObject maxd_p;
    maxd_p["type"] = "integer";
    maxd_p["description"] = "Maximum width/height for returned screenshot (default 1280).";
    props["max_image_dim"] = std::move(maxd_p);

    JsonObject inc_ss;
    inc_ss["type"] = "boolean";
    inc_ss["description"] = "Attach a post-action screenshot after settling (default true).";
    props["include_screenshot"] = std::move(inc_ss);

    JsonObject settle_p;
    settle_p["type"] = "integer";
    settle_p["description"] = "Wait milliseconds before post-action screenshot (default 350).";
    props["settle_ms"] = std::move(settle_p);

    JsonObject wid_p;
    wid_p["type"] = "integer";
    wid_p["description"] = "Target window ID for focus_window or ax_tree.";
    props["window_id"] = std::move(wid_p);

    JsonObject pid_p;
    pid_p["type"] = "integer";
    pid_p["description"] = "Target PID for focus_window or ax_tree.";
    props["pid"] = std::move(pid_p);

    JsonObject app_p;
    app_p["type"] = "string";
    app_p["description"] = "App name substring for focus_window.";
    props["app_name"] = std::move(app_p);

    JsonObject title_p;
    title_p["type"] = "string";
    title_p["description"] = "Window title substring for focus_window.";
    props["title"] = std::move(title_p);

    JsonObject reason_p;
    reason_p["type"] = "string";
    reason_p["description"] = "Optional reason text for emergency_stop.";
    props["reason"] = std::move(reason_p);

    JsonObject target_p;
    target_p["type"] = "string";
    target_p["description"] = "UI element title or description from ax_tree to click at its center_screen (alternative to coordinate; pass pid too).";
    props["target"] = std::move(target_p);

    JsonObject actions_p;
    actions_p["type"] = "array";
    JsonObject act_item;
    act_item["type"] = "object";
    actions_p["items"] = std::move(act_item);
    actions_p["description"] = "Ordered sub-actions to execute sequentially when action='batch'.";
    props["actions"] = std::move(actions_p);

    JsonObject delay_p;
    delay_p["type"] = "integer";
    delay_p["description"] = "Delay in ms between batch sub-actions (default 220).";
    props["step_delay_ms"] = std::move(delay_p);

    JsonObject schema;
    schema["type"] = "object";
    schema["properties"] = std::move(props);
    JsonArray req;
    req.emplace_back("action");
    schema["required"] = std::move(req);
    return schema;
}

bool is_computer_use_tool_name(std::string_view name) {
    return name == "computer_inspect" || name == "computer";
}

JsonArray build_computer_use_mcp_tools_list() {
    JsonArray tools;
    {
        JsonObject ann;
        ann["readOnlyHint"] = true;
        ann["destructiveHint"] = false;
        ann["idempotentHint"] = true;
        ann["openWorldHint"] = false;

        JsonObject t;
        t["name"] = "computer_inspect";
        t["description"] = "Read-only desktop inspection: call list_windows to find window pid/window_id, ax_tree(pid=...) to inspect controls and readouts, screenshot for visual state, status for permissions, or cursor_position.";
        t["inputSchema"] = computer_inspect_parameters_schema();
        t["annotations"] = std::move(ann);
        tools.emplace_back(std::move(t));
    }
    {
        JsonObject ann;
        ann["readOnlyHint"] = false;
        ann["destructiveHint"] = true;
        ann["idempotentHint"] = false;
        ann["openWorldHint"] = true;

        JsonObject t;
        t["name"] = "computer";
        t["description"] = "Native desktop GUI control. Prefer list_windows -> ax_tree(pid) -> computer(action='batch', pid=..., include_screenshot=false, actions=[...]) for multi-step flows (such as calculator clicks or focus_window + type). Use left_click with target (element label) or coordinate + coordinate_space='screen'.";
        t["inputSchema"] = computer_control_parameters_schema();
        t["annotations"] = std::move(ann);
        tools.emplace_back(std::move(t));
    }
    return tools;
}

JsonValue execute_computer_use_mcp_call(ComputerUseDriver& drv,
                                        std::string_view tool_name,
                                        const JsonValue& args) {
    ComputerUseResult res = drv.execute_tool(tool_name, args);
    JsonArray content;
    {
        JsonObject txt;
        txt["type"] = "text";
        txt["text"] = res.ok ? res.content : (res.error.empty() ? res.content : res.error);
        content.emplace_back(std::move(txt));
    }
    for (const auto& img : res.images) {
        JsonObject ib;
        ib["type"] = "image";
        ib["mimeType"] = img.mime_type;
        ib["data"] = img.data_base64;
        content.emplace_back(std::move(ib));
    }
    JsonObject result;
    result["content"] = std::move(content);
    result["isError"] = !res.ok;
    return JsonValue(std::move(result));
}

namespace {

bool handle_standalone_mcp_line(const std::string& line, std::string& reply_out) {
    reply_out.clear();
    JsonValue req;
    try {
        req = JsonValue::parse(line);
    } catch (const std::exception& e) {
        JsonObject err;
        err["code"] = static_cast<int64_t>(-32700);
        err["message"] = std::string("Parse error: ") + e.what();
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = JsonValue();
        r["error"] = std::move(err);
        reply_out = JsonValue(std::move(r)).dump();
        return true;
    }
    if (!req.is_object()) {
        JsonObject err;
        err["code"] = static_cast<int64_t>(-32600);
        err["message"] = "Invalid Request";
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = JsonValue();
        r["error"] = std::move(err);
        reply_out = JsonValue(std::move(r)).dump();
        return true;
    }
    const std::string method = req.at_or_null("method").as_string();
    const bool has_id = req.contains("id");
    const JsonValue id_val = has_id ? req.at_or_null("id") : JsonValue();
    if (!has_id || method.rfind("notifications/", 0) == 0) {
        return false;
    }

    auto make_ok = [&](JsonValue result) {
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = id_val;
        r["result"] = std::move(result);
        reply_out = JsonValue(std::move(r)).dump();
        return true;
    };
    auto make_err = [&](int64_t code, const std::string& msg) {
        JsonObject err;
        err["code"] = code;
        err["message"] = msg;
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = id_val;
        r["error"] = std::move(err);
        reply_out = JsonValue(std::move(r)).dump();
        return true;
    };

    if (method == "initialize") {
        JsonObject caps;
        caps["tools"] = JsonObject{};
        JsonObject info;
        info["name"] = "phollama-computer-use";
        info["version"] = PHOLLAMA_VERSION;
        JsonObject res;
        res["protocolVersion"] = "2024-11-05";
        res["capabilities"] = std::move(caps);
        res["serverInfo"] = std::move(info);
        return make_ok(JsonValue(std::move(res)));
    }
    if (method == "ping") {
        return make_ok(JsonValue(JsonObject{}));
    }
    if (method == "tools/list") {
        JsonObject res;
        res["tools"] = build_computer_use_mcp_tools_list();
        return make_ok(JsonValue(std::move(res)));
    }
    if (method == "tools/call") {
        const JsonValue& params = req.at_or_null("params");
        const std::string tname = params.at_or_null("name").as_string();
        const JsonValue& args = params.at_or_null("arguments");
        if (!is_computer_use_tool_name(tname)) {
            return make_err(-32601, "Unknown tool: " + tname);
        }
        return make_ok(execute_computer_use_mcp_call(shared_computer_use_driver(), tname, args));
    }
    return make_err(-32601, "Method not found: " + method);
}

} // namespace

int run_computer_use_mcp_stdio(int argc, char** argv) {
    (void)argc;
    (void)argv;
#if defined(_WIN32)
    // WIN32 subsystem binaries (like PhollamaDesktop.exe) do not bind C++ std::cin/std::cout
    // to inherited pipes automatically; read/write STD_*_HANDLE directly.
    HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
    HANDLE h_out = GetStdHandle(STD_OUTPUT_HANDLE);
    if (!h_in || h_in == INVALID_HANDLE_VALUE || !h_out || h_out == INVALID_HANDLE_VALUE) {
        return 1;
    }
    std::string pending;
    char buf[4096];
    auto write_reply = [&](const std::string& r) {
        std::string line = r + "\n";
        size_t off = 0;
        while (off < line.size()) {
            DWORD written = 0;
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(line.size() - off, 65536));
            if (!WriteFile(h_out, line.data() + off, chunk, &written, nullptr) || written == 0) break;
            off += written;
        }
        FlushFileBuffers(h_out);
    };
    while (true) {
        DWORD nread = 0;
        if (!ReadFile(h_in, buf, sizeof(buf), &nread, nullptr) || nread == 0) break;
        pending.append(buf, nread);
        size_t nl = 0;
        while ((nl = pending.find('\n')) != std::string::npos) {
            std::string line = pending.substr(0, nl);
            pending.erase(0, nl + 1);
            while (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::string reply;
            if (handle_standalone_mcp_line(line, reply)) {
                write_reply(reply);
            }
        }
    }
    if (!pending.empty()) {
        while (!pending.empty() && pending.back() == '\r') pending.pop_back();
        if (!pending.empty()) {
            std::string reply;
            if (handle_standalone_mcp_line(pending, reply)) {
                write_reply(reply);
            }
        }
    }
    return 0;
#else
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        std::string reply;
        if (handle_standalone_mcp_line(line, reply)) {
            std::cout << reply << "\n" << std::flush;
        }
    }
    return 0;
#endif
}

} // namespace phollama::computer_use
