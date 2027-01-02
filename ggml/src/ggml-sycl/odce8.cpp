// OctaQuanta (ODCE8) native Intel Arc SYCL kernels (all 7 types 44..50 + all 6 ops).
#include "odce8.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

static constexpr uint8_t E8P12_TAB[2048] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,3,1,1,1,1,1,1,3,1,1,1,1,1,1,3,1,1,
    1,1,1,1,3,1,1,1,1,1,1,3,1,1,1,1,1,1,3,1,1,1,1,1,1,3,1,1,1,1,1,1,
    3,1,1,1,1,1,1,1,1,1,1,1,1,1,3,3,1,1,1,1,1,3,1,3,1,1,1,1,1,3,3,1,
    1,1,1,1,3,1,1,3,1,1,1,1,3,1,3,1,1,1,1,1,3,3,1,1,1,1,1,3,1,1,1,3,
    1,1,1,3,1,1,3,1,1,1,1,3,1,3,1,1,1,1,1,3,3,1,1,1,1,1,3,1,1,1,1,3,
    1,1,3,1,1,1,3,1,1,1,3,1,1,3,1,1,1,1,3,1,3,1,1,1,1,1,3,3,1,1,1,1,
    1,3,1,1,1,1,1,3,1,3,1,1,1,1,3,1,1,3,1,1,1,3,1,1,1,3,1,1,3,1,1,1,
    1,3,1,3,1,1,1,1,1,3,3,1,1,1,1,1,3,1,1,1,1,1,1,3,3,1,1,1,1,1,3,1,
    3,1,1,1,1,3,1,1,3,1,1,1,3,1,1,1,3,1,1,3,1,1,1,1,3,1,3,1,1,1,1,1,
    3,3,1,1,1,1,1,1,1,1,1,1,1,1,1,5,1,1,1,1,1,1,5,1,1,1,1,1,1,3,3,3,
    1,1,1,1,1,5,1,1,1,1,1,1,3,1,3,3,1,1,1,1,3,3,1,3,1,1,1,1,3,3,3,1,
    1,1,1,1,5,1,1,1,1,1,1,3,1,1,3,3,1,1,1,3,1,3,1,3,1,1,1,3,1,3,3,1,
    1,1,1,3,3,1,1,3,1,1,1,3,3,1,3,1,1,1,1,3,3,3,1,1,1,1,1,5,1,1,1,1,
    1,1,3,1,1,1,3,3,1,1,3,1,1,3,1,3,1,1,3,1,1,3,3,1,1,1,3,1,3,1,1,3,
    1,1,3,1,3,1,3,1,1,1,3,1,3,3,1,1,1,1,3,3,1,1,1,3,1,1,3,3,1,1,3,1,
    1,1,3,3,1,3,1,1,1,1,3,3,3,1,1,1,1,1,5,1,1,1,1,1,1,3,1,1,1,1,3,3,
    1,3,1,1,1,3,1,3,1,3,1,1,1,3,3,1,1,3,1,1,3,1,1,3,1,3,1,1,3,1,3,1,
    1,3,1,1,3,3,1,1,1,3,1,3,1,1,1,3,1,3,1,3,1,1,3,1,1,3,1,3,1,3,1,1,
    1,3,1,3,3,1,1,1,1,3,3,1,1,1,1,3,1,3,3,1,1,1,3,1,1,3,3,1,1,3,1,1,
    1,3,3,1,3,1,1,1,1,3,3,3,1,1,1,1,1,5,1,1,1,1,1,1,3,1,1,1,1,1,3,3,
    3,1,1,1,1,3,1,3,3,1,1,1,1,3,3,1,3,1,1,1,3,1,1,3,3,1,1,1,3,1,3,1,
    3,1,1,1,3,3,1,1,3,1,1,3,1,1,1,3,3,1,1,3,1,1,3,1,3,1,1,3,1,3,1,1,
    3,1,1,3,3,1,1,1,3,1,3,1,1,1,1,3,3,1,3,1,1,1,3,1,3,1,3,1,1,3,1,1,
    3,1,3,1,3,1,1,1,3,1,3,3,1,1,1,1,3,3,1,1,1,1,1,3,3,3,1,1,1,1,3,1,
    3,3,1,1,1,3,1,1,3,3,1,1,3,1,1,1,3,3,1,3,1,1,1,1,3,3,3,1,1,1,1,1,
    5,1,1,1,1,1,1,1,1,1,1,1,1,1,3,5,1,1,1,1,1,1,5,3,1,1,1,1,1,3,1,5,
    1,1,1,1,1,3,5,1,1,1,1,1,1,5,1,3,1,1,1,1,1,5,3,1,1,1,1,1,3,1,1,5,
    1,1,1,1,3,1,5,1,1,1,1,1,3,3,3,3,1,1,1,1,3,5,1,1,1,1,1,1,5,1,1,3,
    1,1,1,1,5,1,3,1,1,1,1,1,5,3,1,1,1,1,1,3,1,1,1,5,1,1,1,3,1,1,5,1,
    1,1,1,3,1,3,3,3,1,1,1,3,1,5,1,1,1,1,1,3,3,1,3,3,1,1,1,3,3,3,1,3,
    1,1,1,3,3,3,3,1,1,1,1,3,5,1,1,1,1,1,1,5,1,1,1,3,1,1,1,5,1,1,3,1,
    1,1,1,5,1,3,1,1,1,1,1,5,3,1,1,1,1,1,3,1,1,1,1,5,1,1,3,1,1,1,5,1,
    1,1,3,1,1,3,3,3,1,1,3,1,1,5,1,1,1,1,3,1,3,1,3,3,1,1,3,1,3,3,1,3,
    1,1,3,1,3,3,3,1,1,1,3,1,5,1,1,1,1,1,3,3,1,1,3,3,1,1,3,3,1,3,1,3,
    1,1,3,3,1,3,3,1,1,1,3,3,3,1,1,3,1,1,3,3,3,1,3,1,1,1,3,3,3,3,1,1,
    1,1,3,5,1,1,1,1,1,1,5,1,1,1,1,3,1,1,5,1,1,1,3,1,1,1,5,1,1,3,1,1,
    1,1,5,1,3,1,1,1,1,1,5,3,1,1,1,1,1,3,1,1,1,1,1,5,1,3,1,1,1,1,5,1,
    1,3,1,1,1,3,3,3,1,3,1,1,1,5,1,1,1,3,1,1,3,1,3,3,1,3,1,1,3,3,1,3,
    1,3,1,1,3,3,3,1,1,3,1,1,5,1,1,1,1,3,1,3,1,1,3,3,1,3,1,3,1,3,1,3,
    1,3,1,3,1,3,3,1,1,3,1,3,3,1,1,3,1,3,1,3,3,1,3,1,1,3,1,3,3,3,1,1,
    1,3,1,5,1,1,1,1,1,3,3,1,1,1,3,3,1,3,3,1,1,3,1,3,1,3,3,1,1,3,3,1,
    1,3,3,1,3,1,1,3,1,3,3,1,3,1,3,1,1,3,3,1,3,3,1,1,1,3,3,3,1,1,1,3,
    1,3,3,3,1,1,3,1,1,3,3,3,1,3,1,1,1,3,3,3,3,1,1,1,1,3,5,1,1,1,1,1,
    1,5,1,1,1,1,1,3,1,5,1,1,1,1,3,1,1,5,1,1,1,3,1,1,1,5,1,1,3,1,1,1,
    1,5,1,3,1,1,1,1,1,5,3,1,1,1,1,1,3,1,1,1,1,1,1,5,3,1,1,1,1,1,5,1,
    3,1,1,1,1,3,3,3,3,1,1,1,1,5,1,1,3,1,1,1,3,1,3,3,3,1,1,1,3,3,1,3,
    3,1,1,1,3,3,3,1,3,1,1,1,5,1,1,1,3,1,1,3,1,1,3,3,3,1,1,3,1,3,1,3,
    3,1,1,3,1,3,3,1,3,1,1,3,3,1,1,3,3,1,1,3,3,1,3,1,3,1,1,3,3,3,1,1,
    3,1,1,5,1,1,1,1,3,1,3,1,1,1,3,3,3,1,3,1,1,3,1,3,3,1,3,1,1,3,3,1,
    3,1,3,1,3,1,1,3,3,1,3,1,3,1,3,1,3,1,3,1,3,3,1,1,3,1,3,3,1,1,1,3,
    3,1,3,3,1,1,3,1,3,1,3,3,1,3,1,1,3,1,3,3,3,1,1,1,3,1,5,1,1,1,1,1,
    3,3,1,1,1,1,3,3,3,3,1,1,1,3,1,3,3,3,1,1,1,3,3,1,3,3,1,1,3,1,1,3,
    3,3,1,1,3,1,3,1,3,3,1,1,3,3,1,1,3,3,1,3,1,1,1,3,3,3,1,3,1,1,3,1,
    3,3,1,3,1,3,1,1,3,3,1,3,3,1,1,1,3,3,3,1,1,1,1,3,3,3,3,1,1,1,3,1,
    3,3,3,1,1,3,1,1,3,3,3,1,3,1,1,1,3,3,3,3,1,1,1,1,3,5,1,1,1,1,1,1,
    5,1,1,1,1,1,1,3,5,1,1,1,1,1,3,1,5,1,1,1,1,3,1,1,5,1,1,1,3,1,1,1,
    5,1,1,3,1,1,1,1,5,1,3,1,1,1,1,1,5,3,1,1,1,1,1,1,1,1,1,1,1,3,3,5,
    1,1,1,1,1,3,5,3,1,1,1,1,1,5,3,3,1,1,1,1,3,1,3,5,1,1,1,1,3,1,5,3,
    1,1,1,1,3,3,1,5,1,1,1,1,3,3,5,1,1,1,1,1,3,5,1,3,1,1,1,1,3,5,3,1,
    1,1,1,1,5,1,3,3,1,1,1,1,5,3,1,3,1,1,1,1,5,3,3,1,1,1,1,3,1,1,3,5,
    1,1,1,3,1,1,5,3,1,1,1,3,1,3,1,5,1,1,1,3,1,3,5,1,1,1,1,3,1,5,1,3,
    1,1,1,3,1,5,3,1,1,1,1,3,3,1,1,5,1,1,1,3,3,1,5,1,1,1,1,3,3,3,3,3,
    1,1,1,3,3,5,1,1,1,1,1,3,5,1,1,3,1,1,1,3,5,1,3,1,1,1,1,3,5,3,1,1,
    1,1,1,5,1,1,3,3,1,1,1,5,1,3,1,3,1,1,1,5,1,3,3,1,1,1,1,5,3,1,1,3
};

static constexpr uint8_t E8P12_PAR[256] = {
    0,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,1,0,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,0,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,0,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,0,1,0,0,0,1,1,1,1,1,1,1,
    0,1,0,0,0,1,0,0,0,0,0,0,1,1,1,1,1,1,1,1,0,1,0,0,0,1,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,0,1,0,0,0,1,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,
    1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0
};

static constexpr int8_t QTIP_LUT[256] = {
    -127, -111, -103,  -97,  -93,  -89,  -86,  -83,  -81,  -79,  -77,  -75,  -73,  -71,  -70,  -68,
     -67,  -65,  -64,  -63,  -62,  -61,  -60,  -59,  -57,  -57,  -56,  -55,  -54,  -53,  -52,  -51,
     -50,  -49,  -49,  -48,  -47,  -46,  -46,  -45,  -44,  -43,  -43,  -42,  -41,  -41,  -40,  -39,
     -39,  -38,  -37,  -37,  -36,  -36,  -35,  -34,  -34,  -33,  -33,  -32,  -32,  -31,  -31,  -30,
     -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,  -25,  -25,  -24,  -24,  -23,  -23,  -22,  -22,
     -21,  -21,  -20,  -20,  -19,  -19,  -18,  -18,  -17,  -17,  -17,  -16,  -16,  -15,  -15,  -14,
     -14,  -13,  -13,  -12,  -12,  -12,  -11,  -11,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,
      -7,   -6,   -6,   -5,   -5,   -5,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,    0,
       0,    1,    1,    2,    2,    2,    3,    3,    4,    4,    5,    5,    5,    6,    6,    7,
       7,    8,    8,    8,    9,    9,   10,   10,   11,   11,   12,   12,   12,   13,   13,   14,
      14,   15,   15,   16,   16,   17,   17,   17,   18,   18,   19,   19,   20,   20,   21,   21,
      22,   22,   23,   23,   24,   24,   25,   25,   26,   26,   27,   27,   28,   28,   29,   29,
      30,   31,   31,   32,   32,   33,   33,   34,   34,   35,   36,   36,   37,   37,   38,   39,
      39,   40,   41,   41,   42,   43,   43,   44,   45,   46,   46,   47,   48,   49,   49,   50,
      51,   52,   53,   54,   55,   56,   57,   57,   59,   60,   61,   62,   63,   64,   65,   67,
      68,   70,   71,   73,   75,   77,   79,   81,   83,   86,   89,   93,   97,  103,  111,  127
};


static inline void odce8_d8(const float x[8], float z[8]) {
    float s = 0.0f; int best = 0; float best_d = -1.0f;
    for (int i = 0; i < 8; ++i) {
        const float r = sycl::rint(x[i]); z[i] = r; s += r;
        const float d = sycl::fabs(x[i] - r);
        if (d > best_d) { best_d = d; best = i; }
    }
    if ((static_cast<int>(sycl::rint(s)) & 1) != 0) z[best] += (x[best] >= z[best]) ? 1.0f : -1.0f;
}

static inline void odce8_e8(const float x[8], float p[8]) {
    float p1[8], xm[8], p2[8];
    odce8_d8(x, p1);
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5f;
    odce8_d8(xm, p2);
    float d1 = 0.0f, d2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        p2[i] += 0.5f;
        const float a = x[i] - p1[i], b = x[i] - p2[i];
        d1 += a * a; d2 += b * b;
    }
    for (int i = 0; i < 8; ++i) p[i] = (d1 <= d2) ? p1[i] : p2[i];
}

static inline void odce8_dec_3b(uint8_t b0, uint8_t b1, uint8_t b2, float out8[8]) {
    const uint32_t bits = uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16);
    float u[8], q[8], q8[8], c[8];
    for (int i = 0; i < 8; ++i) u[i] = float((bits >> (3 * i)) & 7u);
    const float h = 0.5f * u[7];
    q[0] = (2.0f * u[0] - u[1]) + h; q[1] = (u[1] - u[2]) + h; q[2] = (u[2] - u[3]) + h; q[3] = (u[3] - u[4]) + h;
    q[4] = (u[4] - u[5]) + h; q[5] = (u[5] - u[6]) + h; q[6] = u[6] + h; q[7] = h;
    for (int i = 0; i < 8; ++i) q8[i] = q[i] * 0.125f;
    odce8_e8(q8, c);
    for (int i = 0; i < 8; ++i) out8[i] = sycl::rint(2.0f * (q[i] - 8.0f * c[i]));
}

static inline void odce8_dec_2b(uint8_t b0, uint8_t b1, float out8[8]) {
    const uint32_t bits = uint32_t(b0) | (uint32_t(b1) << 8);
    float u[8], q[8], q4[8], c[8];
    for (int i = 0; i < 8; ++i) u[i] = float((bits >> (2 * i)) & 3u);
    const float h = 0.5f * u[7];
    q[0] = (2.0f * u[0] - u[1]) + h; q[1] = (u[1] - u[2]) + h; q[2] = (u[2] - u[3]) + h; q[3] = (u[3] - u[4]) + h;
    q[4] = (u[4] - u[5]) + h; q[5] = (u[5] - u[6]) + h; q[6] = u[6] + h; q[7] = h;
    for (int i = 0; i < 8; ++i) q4[i] = q[i] * 0.25f;
    odce8_e8(q4, c);
    for (int i = 0; i < 8; ++i) out8[i] = sycl::rint(2.0f * (q[i] - 4.0f * c[i]));
}

static inline void odce8_dec_e8p12(uint16_t pr, float out8[8]) {
    const uint32_t idx = pr & 255u;
    const uint32_t flags = pr >> 8;
    const uint32_t sg7 = flags & 127u;
    const uint32_t bit7 = (static_cast<uint32_t>(sycl::popcount(sg7)) ^ uint32_t(E8P12_PAR[idx])) & 1u;
    const uint32_t sg = sg7 | (bit7 << 7);
    const float shift = (flags & 128u) ? -1.0f : 1.0f;
    for (int j = 0; j < 8; ++j) {
        const float m2 = float(E8P12_TAB[idx * 8 + j]) * 2.0f;
        out8[j] = (((sg >> j) & 1u) ? -m2 : m2) + shift;
    }
}

static inline uint32_t odce8_qtip_hash(uint32_t u) {
    uint32_t h = u * 0x9E3779B1u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    return h;
}

static inline int odce8_qtip_half_lut_i8(uint32_t idx) {
    const bool neg = (idx >= 128u);
    const uint32_t j = neg ? (255u - idx) : idx;
    const int v = int(QTIP_LUT[j]);
    return neg ? -v : v;
}

template <int K>
static inline void odce8_dec_qtip(const uint8_t * pl, int lane, float out8[8]) {
    uint32_t e[6];
    if constexpr (K == 5) {
        uint32_t win;
        if (lane == 0) {
            const uint32_t u = uint32_t(pl[0]) | (uint32_t(pl[1]) << 8) | (uint32_t(pl[2]) << 16);
            win = (u & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const uint32_t w_lo = uint32_t(pl[h0 * 2]) | (uint32_t(pl[h0 * 2 + 1]) << 8) |
                                  (uint32_t(pl[h0 * 2 + 2]) << 16) | (uint32_t(pl[h0 * 2 + 3]) << 24);
            if (sh <= 2) {
                win = (w_lo >> sh) & 0x3FFFFFFFu;
            } else {
                const uint32_t w_hi = uint32_t(pl[h0 * 2 + 4]) | (uint32_t(pl[h0 * 2 + 5]) << 8);
                win = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFFFFFFu;
            }
        }
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        uint64_t win64;
        if (lane == 0) {
            const uint32_t u = uint32_t(pl[0]) | (uint32_t(pl[1]) << 8) | (uint32_t(pl[2]) << 16);
            win64 = uint64_t(u & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const uint64_t raw =
                uint64_t(pl[h0 * 2]) | (uint64_t(pl[h0 * 2 + 1]) << 8) |
                (uint64_t(pl[h0 * 2 + 2]) << 16) | (uint64_t(pl[h0 * 2 + 3]) << 24) |
                (uint64_t(pl[h0 * 2 + 4]) << 32) | (uint64_t(pl[h0 * 2 + 5]) << 40);
            win64 = raw >> sh;
        }
        for (int i = 0; i < 6; ++i) e[i] = uint32_t((win64 >> (6 * i)) & 0x3Full);
    }
    for (int s = 0; s < 4; ++s) {
        const uint32_t prev_s = ((e[s] << K) | e[s + 1]) & 0xFFu;
        const uint32_t h = odce8_qtip_hash((prev_s << K) | e[s + 2]);
        out8[2 * s + 0] = float(odce8_qtip_half_lut_i8(h & 0xFFu));
        out8[2 * s + 1] = float(odce8_qtip_half_lut_i8((h >> 8) & 0xFFu));
    }
}

static inline void odce8_dec_s4k(const uint8_t * pl, int lane, float out8[8]) {
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = pl[lane * 4 + i];
        out8[2 * i + 0] = float(int(b & 0x0Fu) * 2 - 15);
        out8[2 * i + 1] = float(int(b >> 4) * 2 - 15);
    }
}

static inline float odce8_fp16_to_f32(const uint8_t * p) {
    uint16_t bits = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    sycl::half h;
    std::memcpy(&h, &bits, sizeof(h));
    return float(h);
}

static inline float odce8_dot_sb_t2(const uint8_t * blk, int lane, int type_id, const float * x_sb) {
    const float D = odce8_fp16_to_f32(blk);
    const int g = lane >> 3;
    const float eff = D * (float(blk[2 + g]) * (1.0f / 255.0f)) * ((type_id == 50) ? 0.5f : 1.0f);
    const uint8_t * pl = blk + 6;
    float w8[8];
    if (type_id == 47)      odce8_dec_e8p12(uint16_t(pl[lane * 2]) | (uint16_t(pl[lane * 2 + 1]) << 8), w8);
    else if (type_id == 48) odce8_dec_qtip<5>(pl, lane, w8);
    else if (type_id == 49) odce8_dec_qtip<6>(pl, lane, w8);
    else                    odce8_dec_s4k(pl, lane, w8);
    float acc = 0.0f;
    for (int j = 0; j < 8; ++j) acc = sycl::fma(w8[j], x_sb[lane * 8 + j], acc);
    return acc * eff;
}

static inline float odce8_dot_blk_t1(const uint8_t * blk, int lane, int type_id, const float * x_blk) {
    const float d = odce8_fp16_to_f32(blk);
    const uint8_t * pl = blk + 2;
    const int ng = (type_id == 46) ? 16 : 64;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        float w8[8];
        if (type_id == 45) odce8_dec_2b(pl[2 * g], pl[2 * g + 1], w8);
        else               odce8_dec_3b(pl[3 * g], pl[3 * g + 1], pl[3 * g + 2], w8);
        for (int j = 0; j < 8; ++j) acc = sycl::fma(w8[j], x_blk[g * 8 + j], acc);
    }
    return acc * d;
}

static inline float odce8_act_fn(float g, float u, int act_type) {
    if (act_type == 1) {
        const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + sycl::tanh(c)) * u;
    }
    return (g / (1.0f + sycl::exp(-g))) * u;
}

static inline void odce8_launch_mm_common(
        queue_ptr q,
        const uint8_t * src0, const float * src1, const int32_t * ids, float * dst,
        int type_id, int K, int M, int T, int n_used, int n_exp, int ne11, bool has_ids,
        size_t nb01, size_t nb02, size_t nb11, size_t nb12, size_t nb20, size_t nb21,
        size_t nbd1, size_t nbd2) {
    const bool use_tiled = !has_ids && T > 8 && (K % 256 == 0) && (type_id >= 47 && type_id <= 50);
    if (use_tiled) {
        const size_t gx = (M + 31) / 32;
        const size_t gy = (T + 31) / 32;
        q->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> sa(sycl::range<1>(32 * 68), cgh);
            sycl::local_accessor<float, 1> sb(sycl::range<1>(32 * 68), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(gy, gx * 256), sycl::range<2>(1, 256)),
                [=](sycl::nd_item<2> item) {
                    const int tx = static_cast<int>(item.get_group(1));
                    const int ty = static_cast<int>(item.get_group(0));
                    const int tid = static_cast<int>(item.get_local_id(1));
                    const int r_base = tx * 32;
                    const int t_base = ty * 32;
                    const int nsb = K >> 8;
                    const int sbb = (type_id == 47) ? 70 : (type_id == 48) ? 86 : (type_id == 49) ? 102 : 134;
                    const float sm = (type_id == 50) ? 0.5f : 1.0f;
                    const int rr = tid >> 3;
                    const int cc = tid & 7;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int sb_i = 0; sb_i < nsb; ++sb_i) {
                        for (int g = 0; g < 4; ++g) {
                            const int r_l = tid >> 3;
                            const int c_l = tid & 7;
                            const int gr = r_base + r_l;
                            if (gr < M) {
                                const uint8_t * blk = src0 + size_t(gr) * nb01 + size_t(sb_i * sbb);
                                const float eff = odce8_fp16_to_f32(blk) * (float(blk[2 + g]) * (1.0f / 255.0f)) * sm;
                                const uint8_t * pl = blk + 6;
                                const int lane = g * 8 + c_l;
                                float w8[8];
                                if (type_id == 47)      odce8_dec_e8p12(uint16_t(pl[lane * 2]) | (uint16_t(pl[lane * 2 + 1]) << 8), w8);
                                else if (type_id == 48) odce8_dec_qtip<5>(pl, lane, w8);
                                else if (type_id == 49) odce8_dec_qtip<6>(pl, lane, w8);
                                else                    odce8_dec_s4k(pl, lane, w8);
                                for (int j = 0; j < 8; ++j) sa[r_l * 68 + c_l * 8 + j] = w8[j] * eff;
                            } else {
                                for (int j = 0; j < 8; ++j) sa[r_l * 68 + c_l * 8 + j] = 0.0f;
                            }
                            const int gt = t_base + r_l;
                            if (gt < T) {
                                const float * xr = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(src1) + size_t(gt) * nb11) + sb_i * 256 + g * 64 + c_l * 8;
                                for (int j = 0; j < 8; ++j) sb[r_l * 68 + c_l * 8 + j] = xr[j];
                            } else {
                                for (int j = 0; j < 8; ++j) sb[r_l * 68 + c_l * 8 + j] = 0.0f;
                            }
                            item.barrier(sycl::access::fence_space::local_space);
                            for (int k = 0; k < 64; ++k) {
                                const float av = sa[rr * 68 + k];
                                for (int j = 0; j < 4; ++j) acc[j] = sycl::fma(av, sb[(cc * 4 + j) * 68 + k], acc[j]);
                            }
                            item.barrier(sycl::access::fence_space::local_space);
                        }
                    }
                    const int gr = r_base + rr;
                    if (gr < M) {
                        for (int j = 0; j < 4; ++j) {
                            const int gt = t_base + cc * 4 + j;
                            if (gt < T) *reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(dst) + size_t(gt) * nbd1 + size_t(gr) * 4) = acc[j];
                        }
                    }
                });
        });
        return;
    }

    const size_t n_sg_groups = (M + 3) / 4;
    q->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(n_used, T, n_sg_groups * 128), sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int row = static_cast<int>(item.get_group(2)) * 4 + sgid;
            if (row >= M) return;
            const int tok = static_cast<int>(item.get_group(1));
            const int slot = static_cast<int>(item.get_group(0));
            const int exp_id = has_ids ? *reinterpret_cast<const int32_t *>(reinterpret_cast<const uint8_t *>(ids) + size_t(slot) * nb20 + size_t(tok) * nb21) : 0;
            if (has_ids && (exp_id < 0 || exp_id >= n_exp)) {
                if (lane == 0) {
                    const size_t d_off = size_t(tok) * nbd2 + size_t(slot) * nbd1 + size_t(row) * 4;
                    *reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(dst) + d_off) = 0.0f;
                }
                return;
            }
            const uint8_t * wrow = src0 + size_t(exp_id) * nb02 + size_t(row) * nb01;
            const size_t x_off = has_ids ? (size_t(tok) * nb12 + size_t(slot % ne11) * nb11) : (size_t(tok) * nb11);
            const float * x = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(src1) + x_off);
            float acc = 0.0f;
            if (type_id >= 47) {
                const int nsb = K >> 8;
                const int sbb = (type_id == 47) ? 70 : (type_id == 48) ? 86 : (type_id == 49) ? 102 : 134;
                for (int sb = 0; sb < nsb; ++sb) acc += odce8_dot_sb_t2(wrow + sb * sbb, lane, type_id, x + sb * 256);
            } else {
                const int qk = (type_id == 46) ? 128 : 512;
                const int sbb = (type_id == 44) ? 194 : (type_id == 45) ? 130 : 50;
                const int nblk = K / qk;
                for (int b = 0; b < nblk; ++b) acc += odce8_dot_blk_t1(wrow + b * sbb, lane, type_id, x + b * qk);
            }
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                const size_t d_off = has_ids ? (size_t(tok) * nbd2 + size_t(slot) * nbd1 + size_t(row) * 4)
                                             : (size_t(tok) * nbd1 + size_t(row) * 4);
                *reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(dst) + d_off) = sum;
            }
        });
}

} // namespace

bool ggml_sycl_is_odce8_type(ggml_type type) {
    return type == GGML_TYPE_ODCE8_3B || type == GGML_TYPE_ODCE8_2B || type == GGML_TYPE_ODCE8_3B_128 ||
           type == GGML_TYPE_ODCE8_E8P12 || type == GGML_TYPE_ODCE8_QTIP25 || type == GGML_TYPE_ODCE8_QTIP30 ||
           type == GGML_TYPE_ODCE8_S4K;
}

bool ggml_sycl_odce8_supports_op(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_ODCE8_RHT: {
            const int64_t dim = op->src[0]->ne[0];
            const int32_t blk = ggml_get_op_params_i32(op, 1);
            if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) return false;
            if (blk == 256) return dim > 0 && (dim % 256) == 0;
            const int64_t p2 = dim > 0 ? (dim & -dim) : 0;
            const int64_t m  = p2 > 0 ? (dim / p2) : 0;
            return dim > 0 && (m == 1 || m == 3) && dim <= 8192;
        }
        case GGML_OP_ODCE8_RHT_SWIGLU_RHT: {
            const int64_t I = op->src[0]->ne[0];
            const int32_t blk = ggml_get_op_params_i32(op, 1);
            if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) return false;
            if (blk == 256) return I > 0 && (I % 256) == 0;
            return I > 0 && (I & (I - 1)) == 0 && I <= 4096;
        }
        case GGML_OP_ODCE8_MOE_GATE_UP:
        case GGML_OP_ODCE8_MOE_DOWN_ACCUM:
            return op->type == GGML_TYPE_F32 && ggml_sycl_is_odce8_type(op->src[0]->type);
        case GGML_OP_ODCE8_MOE_ROUTER:
        case GGML_OP_ODCE8_RHT_INV_ADD_HSVD: {
            const int64_t M = op->src[0]->ne[0];
            const int32_t blk = ggml_get_op_params_i32(op, 0);
            if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32) return false;
            if (blk == 256) return M > 0 && (M % 256) == 0;
            const int64_t p2 = M > 0 ? (M & -M) : 0;
            const int64_t m  = p2 > 0 ? (M / p2) : 0;
            return M > 0 && (m == 1 || m == 3) && M <= 8192;
        }
        default:
            return false;
    }
}

void ggml_sycl_op_odce8_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;
    for (int64_t i3 = 0; i3 < ne13; ++i3) {
        for (int64_t i2 = 0; i2 < ne12; ++i2) {
            const int64_t i20 = i2 / r2;
            const int64_t i30 = i3 / r3;
            const uint8_t * s0 = static_cast<const uint8_t *>(src0->data) + size_t(i20) * src0->nb[2] + size_t(i30) * src0->nb[3];
            const float * s1 = reinterpret_cast<const float *>(static_cast<const uint8_t *>(src1->data) + size_t(i2) * src1->nb[2] + size_t(i3) * src1->nb[3]);
            float * d = reinterpret_cast<float *>(static_cast<uint8_t *>(dst->data) + size_t(i2) * dst->nb[2] + size_t(i3) * dst->nb[3]);
            odce8_launch_mm_common(
                ctx.stream(), s0, s1, nullptr, d, static_cast<int>(src0->type),
                static_cast<int>(src0->ne[0]), static_cast<int>(src0->ne[1]), static_cast<int>(src1->ne[1]),
                1, 1, 1, false, src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], 0, 0, dst->nb[1], dst->nb[2]);
        }
    }
}

void ggml_sycl_op_odce8_mul_mat_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    odce8_launch_mm_common(
        ctx.stream(), static_cast<const uint8_t *>(src0->data), static_cast<const float *>(src1->data),
        static_cast<const int32_t *>(ids->data), static_cast<float *>(dst->data), static_cast<int>(src0->type),
        static_cast<int>(src0->ne[0]), static_cast<int>(src0->ne[1]), static_cast<int>(ids->ne[1]),
        static_cast<int>(ids->ne[0]), static_cast<int>(src0->ne[2]), static_cast<int>(src1->ne[1]), true,
        src0->nb[1], src0->nb[2], src1->nb[1], src1->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2]);
}

void ggml_sycl_op_odce8_rht(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const float * x = static_cast<const float *>(dst->src[0]->data);
    const int8_t * signs = static_cast<const int8_t *>(dst->src[1]->data);
    float * y = static_cast<float *>(dst->data);
    const int dim = static_cast<int>(dst->src[0]->ne[0]);
    const int n_rows = static_cast<int>(ggml_nelements(dst->src[0]) / dim);
    const int inv = ggml_get_op_params_i32(dst, 0);
    const int blk = ggml_get_op_params_i32(dst, 1);
    const int sz = (blk == 256) ? 256 : dim;
    const int gx = (blk == 256) ? (dim / 256) : 1;
    const float inv_s = 1.0f / std::sqrt(float(sz));
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(sz), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_rows, gx * 256), sycl::range<2>(1, 256)),
            [=](sycl::nd_item<2> item) {
                const int row = static_cast<int>(item.get_group(0));
                const int off = (blk == 256) ? (static_cast<int>(item.get_group(1)) * 256) : 0;
                const int tid = static_cast<int>(item.get_local_id(1));
                const size_t base = size_t(row) * dim + size_t(off);
                for (int i = tid; i < sz; i += 256) {
                    const float v = x[base + i];
                    sh[i] = inv ? v : (v * float(signs[off + i]));
                }
                item.barrier(sycl::access::fence_space::local_space);
                if (blk == 256 || (sz & (sz - 1)) == 0) {
                    for (int step = 1; step < sz; step <<= 1) {
                        for (int k = tid; k < (sz >> 1); k += 256) {
                            const int i0 = ((k & ~(step - 1)) << 1) | (k & (step - 1));
                            const int i1 = i0 + step;
                            const float a = sh[i0], b = sh[i1];
                            sh[i0] = a + b; sh[i1] = a - b;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                } else {
                    const int p2 = sz / 3;
                    const float inv_p2 = 1.0f / std::sqrt(float(p2));
                    const float c00 = 0.5773502691896258f;
                    const float c10 = 0.7071067811865475f;
                    const float c20 = 0.4082482904638630f;
                    const float c21 = -0.8164965809277260f;
                    if (inv) {
                        for (int i = tid; i < p2; i += 256) {
                            const float y0 = sh[i], y1 = sh[i + p2], y2 = sh[i + 2 * p2];
                            sh[i]          = c00 * y0 + c10 * y1 + c20 * y2;
                            sh[i + p2]     = c00 * y0            + c21 * y2;
                            sh[i + 2 * p2] = c00 * y0 - c10 * y1 + c20 * y2;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                    for (int b = 0; b < 3; ++b) {
                        for (int step = 1; step < p2; step <<= 1) {
                            for (int k = tid; k < (p2 >> 1); k += 256) {
                                const int i0 = b * p2 + (((k & ~(step - 1)) << 1) | (k & (step - 1)));
                                const int i1 = i0 + step;
                                const float a = sh[i0], c = sh[i1];
                                sh[i0] = a + c; sh[i1] = a - c;
                            }
                            item.barrier(sycl::access::fence_space::local_space);
                        }
                    }
                    if (inv) {
                        for (int i = tid; i < sz; i += 256) {
                            y[base + i] = sh[i] * inv_p2 * float(signs[off + i]);
                        }
                    } else {
                        for (int i = tid; i < p2; i += 256) {
                            const float v0 = sh[i] * inv_p2;
                            const float v1 = sh[i + p2] * inv_p2;
                            const float v2 = sh[i + 2 * p2] * inv_p2;
                            y[base + i]          = c00 * (v0 + v1 + v2);
                            y[base + i + p2]     = c10 * (v0 - v2);
                            y[base + i + 2 * p2] = c20 * (v0 + v2) + c21 * v1;
                        }
                    }
                    return;
                }
                for (int i = tid; i < sz; i += 256) {
                    const float v = sh[i] * inv_s;
                    y[base + i] = inv ? (v * float(signs[off + i])) : v;
                }
            });
    });
}

void ggml_sycl_op_odce8_rht_swiglu_rht(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const float * gu = static_cast<const float *>(dst->src[0]->data);
    const int8_t * signs = static_cast<const int8_t *>(dst->src[1]->data);
    const float * up_rot = dst->src[2] ? static_cast<const float *>(dst->src[2]->data) : nullptr;
    float * out = static_cast<float *>(dst->data);
    const int I = static_cast<int>(dst->src[0]->ne[0]);
    const int n_rows = static_cast<int>(dst->src[0]->ne[1] * dst->src[0]->ne[2]);
    const int act_type = ggml_get_op_params_i32(dst, 0);
    const int blk = ggml_get_op_params_i32(dst, 1);
    const int sz = (blk == 256) ? 256 : I;
    const int gx = (blk == 256) ? (I / 256) : 1;
    const float inv_s = 1.0f / std::sqrt(float(sz));
    const bool has_up = (up_rot != nullptr);
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sh_g(sycl::range<1>(sz), cgh);
        sycl::local_accessor<float, 1> sh_u(sycl::range<1>(sz), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_rows, gx * 256), sycl::range<2>(1, 256)),
            [=](sycl::nd_item<2> item) {
                const int row = static_cast<int>(item.get_group(0));
                const int off = (blk == 256) ? (static_cast<int>(item.get_group(1)) * 256) : 0;
                const int tid = static_cast<int>(item.get_local_id(1));
                const float * gp = gu + size_t(row) * I + size_t(off);
                const float * up = has_up ? (up_rot + size_t(row) * I + size_t(off))
                                          : (gu + size_t(n_rows + row) * I + size_t(off));
                for (int i = tid; i < sz; i += 256) { sh_g[i] = gp[i]; sh_u[i] = up[i]; }
                item.barrier(sycl::access::fence_space::local_space);
                for (int step = 1; step < sz; step <<= 1) {
                    for (int k = tid; k < (sz >> 1); k += 256) {
                        const int i0 = ((k & ~(step - 1)) << 1) | (k & (step - 1));
                        const int i1 = i0 + step;
                        const float ga = sh_g[i0], gb = sh_g[i1]; sh_g[i0] = ga + gb; sh_g[i1] = ga - gb;
                        const float ua = sh_u[i0], ub = sh_u[i1]; sh_u[i0] = ua + ub; sh_u[i1] = ua - ub;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }
                for (int i = tid; i < sz; i += 256) {
                    const float sg = float(signs[off + i]);
                    sh_g[i] = odce8_act_fn(sh_g[i] * inv_s * sg, sh_u[i] * inv_s * sg, act_type) * sg;
                }
                item.barrier(sycl::access::fence_space::local_space);
                for (int step = 1; step < sz; step <<= 1) {
                    for (int k = tid; k < (sz >> 1); k += 256) {
                        const int i0 = ((k & ~(step - 1)) << 1) | (k & (step - 1));
                        const int i1 = i0 + step;
                        const float a = sh_g[i0], b = sh_g[i1]; sh_g[i0] = a + b; sh_g[i1] = a - b;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }
                float * op = out + size_t(row) * I + size_t(off);
                for (int i = tid; i < sz; i += 256) op[i] = sh_g[i] * inv_s;
            });
    });
}

void ggml_sycl_op_odce8_moe_gate_up(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * wh = dst->src[0];
    const ggml_tensor * wc = dst->src[1];
    const bool has_cold = (wc != nullptr && wc != wh);
    const uint8_t * ph = static_cast<const uint8_t *>(wh->data);
    const uint8_t * pc = has_cold ? static_cast<const uint8_t *>(wc->data) : ph;
    const float * x = static_cast<const float *>(dst->src[2]->data);
    const int32_t * ids = static_cast<const int32_t *>(dst->src[3]->data);
    float * out = static_cast<float *>(dst->data);
    const int K = static_cast<int>(wh->ne[0]), M = static_cast<int>(wh->ne[1]);
    const int n_hot = static_cast<int>(wh->ne[2]);
    const int top_k = static_cast<int>(dst->src[3]->ne[0]), T = static_cast<int>(dst->src[3]->ne[1]);
    const int t_hot = static_cast<int>(wh->type), t_cold = has_cold ? static_cast<int>(wc->type) : 0;
    const size_t n_sg = (M + 3) / 4;
    ctx.stream()->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(top_k, T, n_sg * 128), sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group(2)) * 4 + static_cast<int>(sg.get_group_linear_id());
            if (row >= M) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int tok = static_cast<int>(item.get_group(1));
            const int slot = static_cast<int>(item.get_group(0));
            const int eid = ids[tok * top_k + slot];
            if (eid < 0) {
                if (lane == 0) out[(size_t(tok) * top_k + slot) * M + row] = 0.0f;
                return;
            }
            const bool is_cold = has_cold && eid >= n_hot;
            const int tv = is_cold ? t_cold : t_hot;
            const int le = is_cold ? (eid - n_hot) : eid;
            const int sbb = (tv == 47) ? 70 : (tv == 48) ? 86 : (tv == 49) ? 102 : (tv == 50) ? 134 : (tv == 44) ? 194 : (tv == 45) ? 130 : 50;
            const int qk = (tv >= 47) ? 256 : (tv == 46) ? 128 : 512;
            const int nblk = K / qk;
            const uint8_t * base = (is_cold ? pc : ph) + (size_t(le) * M + row) * size_t(nblk) * sbb;
            const float * xr = x + size_t(tok) * K;
            float acc = 0.0f;
            if (tv >= 47) for (int b = 0; b < nblk; ++b) acc += odce8_dot_sb_t2(base + b * sbb, lane, tv, xr + b * 256);
            else          for (int b = 0; b < nblk; ++b) acc += odce8_dot_blk_t1(base + b * sbb, lane, tv, xr + b * qk);
            const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) out[(size_t(tok) * top_k + slot) * M + row] = sum;
        });
}

void ggml_sycl_op_odce8_moe_down_accum(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * wh = dst->src[0];
    const ggml_tensor * wc = dst->src[1];
    const bool has_cold = (wc != nullptr && wc != wh);
    const uint8_t * ph = static_cast<const uint8_t *>(wh->data);
    const uint8_t * pc = has_cold ? static_cast<const uint8_t *>(wc->data) : ph;
    const float * x = static_cast<const float *>(dst->src[2]->data);
    const int32_t * ids = static_cast<const int32_t *>(dst->src[3]->data);
    const float * wts = static_cast<const float *>(dst->src[4]->data);
    float * out = static_cast<float *>(dst->data);
    const int K = static_cast<int>(wh->ne[0]), M = static_cast<int>(wh->ne[1]);
    const int n_hot = static_cast<int>(wh->ne[2]);
    const int top_k = static_cast<int>(dst->src[3]->ne[0]), T = static_cast<int>(dst->src[3]->ne[1]);
    const int t_hot = static_cast<int>(wh->type), t_cold = has_cold ? static_cast<int>(wc->type) : 0;
    const size_t n_sg = (M + 3) / 4;
    ctx.stream()->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(T, n_sg * 128), sycl::range<2>(1, 128)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group(1)) * 4 + static_cast<int>(sg.get_group_linear_id());
            if (row >= M) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int tok = static_cast<int>(item.get_group(0));
            float total = 0.0f;
            for (int slot = 0; slot < top_k; ++slot) {
                const int eid = ids[tok * top_k + slot];
                if (eid < 0) continue;
                const float w = wts[tok * top_k + slot];
                const bool is_cold = has_cold && eid >= n_hot;
                const int tv = is_cold ? t_cold : t_hot;
                const int le = is_cold ? (eid - n_hot) : eid;
                const int sbb = (tv == 47) ? 70 : (tv == 48) ? 86 : (tv == 49) ? 102 : (tv == 50) ? 134 : (tv == 44) ? 194 : (tv == 45) ? 130 : 50;
                const int qk = (tv >= 47) ? 256 : (tv == 46) ? 128 : 512;
                const int nblk = K / qk;
                const uint8_t * base = (is_cold ? pc : ph) + (size_t(le) * M + row) * size_t(nblk) * sbb;
                const float * xr = x + (size_t(tok) * top_k + slot) * K;
                float acc = 0.0f;
                if (tv >= 47) for (int b = 0; b < nblk; ++b) acc += odce8_dot_sb_t2(base + b * sbb, lane, tv, xr + b * 256);
                else          for (int b = 0; b < nblk; ++b) acc += odce8_dot_blk_t1(base + b * sbb, lane, tv, xr + b * qk);
                total = sycl::fma(w, sycl::reduce_over_group(sg, acc, sycl::plus<float>()), total);
            }
            if (lane == 0) out[size_t(tok) * M + row] = total;
        });
}

void ggml_sycl_op_odce8_moe_router(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const float * logits = static_cast<const float *>(dst->src[0]->data);
    float * out = static_cast<float *>(dst->data);
    const int E = static_cast<int>(dst->src[0]->ne[0]);
    const int T = static_cast<int>(dst->src[0]->ne[1]);
    const int tk = ggml_get_op_params_i32(dst, 0);
    ctx.stream()->parallel_for(sycl::range<1>(T), [=](sycl::id<1> id) {
        const int tok = static_cast<int>(id[0]);
        const float * lg = logits + tok * E;
        float mx = -INFINITY;
        for (int e = 0; e < E; ++e) mx = sycl::fmax(mx, lg[e]);
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) sum += sycl::exp(lg[e] - mx);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        int32_t * o_ids = reinterpret_cast<int32_t *>(out + tok * tk * 2);
        float * o_wts = out + tok * tk * 2 + tk;
        float wsum = 0.0f;
        for (int k = 0; k < tk; ++k) {
            float bv = -INFINITY; int bi = 0;
            for (int e = 0; e < E; ++e) {
                bool used = false;
                for (int j = 0; j < k; ++j) if (o_ids[j] == e) { used = true; break; }
                if (!used && lg[e] > bv) { bv = lg[e]; bi = e; }
            }
            o_ids[k] = bi;
            const float pv = sycl::exp(bv - mx) * inv;
            o_wts[k] = pv;
            wsum += pv;
        }
        const float wn = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < tk; ++k) o_wts[k] *= wn;
    });
}

void ggml_sycl_op_odce8_rht_inv_add_hsvd(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const float * y_rot = static_cast<const float *>(dst->src[0]->data);
    const int8_t * signs = static_cast<const int8_t *>(dst->src[1]->data);
    const float * x = static_cast<const float *>(dst->src[2]->data);
    const sycl::half * B = static_cast<const sycl::half *>(dst->src[3]->data);
    const sycl::half * A = static_cast<const sycl::half *>(dst->src[4]->data);
    float * out = static_cast<float *>(dst->data);
    const int M = static_cast<int>(dst->src[0]->ne[0]);
    const int T = static_cast<int>(ggml_nelements(dst->src[0]) / M);
    const int K = static_cast<int>(dst->src[2]->ne[0]);
    const int R = static_cast<int>(dst->src[3]->ne[1]);
    const int blk = ggml_get_op_params_i32(dst, 0);
    const int sz = (blk == 256) ? 256 : M;
    const int gx = (blk == 256) ? (M / 256) : 1;
    const float inv_s = 1.0f / std::sqrt(float(sz));
    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(sz), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(T, gx * 256), sycl::range<2>(1, 256)),
            [=](sycl::nd_item<2> item) {
                const int tok = static_cast<int>(item.get_group(0));
                const int off = (blk == 256) ? (static_cast<int>(item.get_group(1)) * 256) : 0;
                const int tid = static_cast<int>(item.get_local_id(1));
                for (int i = tid; i < sz; i += 256) sh[i] = y_rot[size_t(tok) * M + off + i];
                item.barrier(sycl::access::fence_space::local_space);
                float eff_inv_s = inv_s;
                if ((sz & (sz - 1)) == 0) {
                    for (int step = 1; step < sz; step <<= 1) {
                        for (int k = tid; k < (sz >> 1); k += 256) {
                            const int i0 = ((k & ~(step - 1)) << 1) | (k & (step - 1));
                            const int i1 = i0 + step;
                            const float a = sh[i0], b = sh[i1]; sh[i0] = a + b; sh[i1] = a - b;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                    }
                } else {
                    const int p2 = sz / 3;
                    eff_inv_s = 1.0f / std::sqrt(float(p2));
                    const float c00 = 0.5773502691896258f;
                    const float c10 = 0.7071067811865475f;
                    const float c20 = 0.4082482904638630f;
                    const float c21 = -0.8164965809277260f;
                    for (int i = tid; i < p2; i += 256) {
                        const float y0 = sh[i], y1 = sh[i + p2], y2 = sh[i + 2 * p2];
                        sh[i]          = c00 * y0 + c10 * y1 + c20 * y2;
                        sh[i + p2]     = c00 * y0            + c21 * y2;
                        sh[i + 2 * p2] = c00 * y0 - c10 * y1 + c20 * y2;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                    for (int b = 0; b < 3; ++b) {
                        for (int step = 1; step < p2; step <<= 1) {
                            for (int k = tid; k < (p2 >> 1); k += 256) {
                                const int i0 = b * p2 + (((k & ~(step - 1)) << 1) | (k & (step - 1)));
                                const int i1 = i0 + step;
                                const float a = sh[i0], c = sh[i1];
                                sh[i0] = a + c; sh[i1] = a - c;
                            }
                            item.barrier(sycl::access::fence_space::local_space);
                        }
                    }
                }
                const float * xr = x + size_t(tok) * K;
                for (int i = tid; i < sz; i += 256) {
                    const int row = off + i;
                    float res = sh[i] * eff_inv_s * float(signs[row]);
                    for (int r = 0; r < R; ++r) {
                        float bx = 0.0f;
                        for (int k = 0; k < K; ++k) bx = sycl::fma(float(B[r * K + k]), xr[k], bx);
                        res = sycl::fma(float(A[row * R + r]), bx, res);
                    }
                    out[size_t(tok) * M + row] = res;
                }
            });
    });
}
