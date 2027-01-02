// OctaQuanta (ODCE8) native Apple Silicon Metal kernels (all 7 types: 44..50 + all 6 ops)
#include "common.h"

using namespace metal;

constant uchar ODCE8_E8P12_TAB[2048] = {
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

constant uchar ODCE8_E8P12_PAR[256] = {
    0,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,1,0,1,1,1,0,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,0,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,0,1,1,1,1,1,1,1,1,0,1,1,1,1,1,1,0,1,0,0,0,1,1,1,1,1,1,1,
    0,1,0,0,0,1,0,0,0,0,0,0,1,1,1,1,1,1,1,1,0,1,0,0,0,1,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,0,1,0,0,0,1,0,0,0,0,0,0,
    1,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,
    1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0
};

constant char ODCE8_QTIP_LUT[256] = {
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


inline void odce8_nearest_d8_f(thread const float* x, thread float* z) {
    float s = 0.0f; int best = 0; float best_d = -1.0f;
    for (int i = 0; i < 8; ++i) {
        const float r = rint(x[i]); z[i] = r; s += r;
        const float d = fabs(x[i] - r);
        if (d > best_d) { best_d = d; best = i; }
    }
    if ((int(rint(s)) & 1) != 0) z[best] += (x[best] >= z[best]) ? 1.0f : -1.0f;
}

inline void odce8_nearest_e8_f(thread const float* x, thread float* p) {
    float p1[8], xm[8], p2[8];
    odce8_nearest_d8_f(x, p1);
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5f;
    odce8_nearest_d8_f(xm, p2);
    float d1 = 0.0f, d2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        p2[i] += 0.5f;
        const float a = x[i] - p1[i], b = x[i] - p2[i];
        d1 += a * a; d2 += b * b;
    }
    for (int i = 0; i < 8; ++i) p[i] = (d1 <= d2) ? p1[i] : p2[i];
}

inline void odce8_decode_3b_f(uchar b0, uchar b1, uchar b2, thread float* out8) {
    const uint bits = uint(b0) | (uint(b1) << 8) | (uint(b2) << 16);
    float u[8], q[8], q8[8], c[8];
    for (int i = 0; i < 8; ++i) u[i] = float((bits >> (3 * i)) & 7u);
    const float h = 0.5f * u[7];
    q[0] = (2.0f * u[0] - u[1]) + h; q[1] = (u[1] - u[2]) + h; q[2] = (u[2] - u[3]) + h; q[3] = (u[3] - u[4]) + h;
    q[4] = (u[4] - u[5]) + h; q[5] = (u[5] - u[6]) + h; q[6] = u[6] + h; q[7] = h;
    for (int i = 0; i < 8; ++i) q8[i] = q[i] * 0.125f;
    odce8_nearest_e8_f(q8, c);
    for (int i = 0; i < 8; ++i) out8[i] = rint(2.0f * (q[i] - 8.0f * c[i]));
}

inline void odce8_decode_2b_f(uchar b0, uchar b1, thread float* out8) {
    const uint bits = uint(b0) | (uint(b1) << 8);
    float u[8], q[8], q4[8], c[8];
    for (int i = 0; i < 8; ++i) u[i] = float((bits >> (2 * i)) & 3u);
    const float h = 0.5f * u[7];
    q[0] = (2.0f * u[0] - u[1]) + h; q[1] = (u[1] - u[2]) + h; q[2] = (u[2] - u[3]) + h; q[3] = (u[3] - u[4]) + h;
    q[4] = (u[4] - u[5]) + h; q[5] = (u[5] - u[6]) + h; q[6] = u[6] + h; q[7] = h;
    for (int i = 0; i < 8; ++i) q4[i] = q[i] * 0.25f;
    odce8_nearest_e8_f(q4, c);
    for (int i = 0; i < 8; ++i) out8[i] = rint(2.0f * (q[i] - 4.0f * c[i]));
}

inline void odce8_decode_e8p12_f(ushort pr, thread float* out8) {
    const uint idx = pr & 255u;
    const uint flags = pr >> 8;
    const uint sg7 = flags & 127u;
    const uint bit7 = (popcount(sg7) ^ uint(ODCE8_E8P12_PAR[idx])) & 1u;
    const uint sg = sg7 | (bit7 << 7);
    const float shift = (flags & 128u) ? -1.0f : 1.0f;
    for (int j = 0; j < 8; ++j) {
        const float m2 = float(ODCE8_E8P12_TAB[idx * 8 + j]) * 2.0f;
        out8[j] = (((sg >> j) & 1u) ? -m2 : m2) + shift;
    }
}

inline uint odce8_qtip_hash(uint u) {
    uint h = u * 0x9E3779B1u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    return h;
}

constant uint ODCE8_QTIP_HALF_LUT_U32[32] = {
    0x9F999181u, 0xADAAA7A3u, 0xB5B3B1AFu, 0xBCBAB9B7u, 0xC1C0BFBDu, 0xC5C4C3C2u, 0xC9C8C7C7u, 0xCDCCCBCAu,
    0xD0CFCFCEu, 0xD3D2D2D1u, 0xD6D5D5D4u, 0xD9D8D7D7u, 0xDBDBDAD9u, 0xDEDDDCDCu, 0xE0DFDFDEu, 0xE2E1E1E0u,
    0xE4E4E3E3u, 0xE6E6E5E5u, 0xE8E8E7E7u, 0xEAEAE9E9u, 0xECECEBEBu, 0xEEEEEDEDu, 0xF0EFEFEFu, 0xF2F1F1F0u,
    0xF4F3F3F2u, 0xF5F5F4F4u, 0xF7F7F6F6u, 0xF9F8F8F8u, 0xFBFAFAF9u, 0xFCFCFBFBu, 0xFEFEFDFDu, 0x00FFFFFEu,
};

inline int odce8_qtip_reglut_i8(uint idx, uint reg_word) {
    const bool neg = (idx >= 128u);
    const uint j = neg ? (255u - idx) : idx;
    const uint w = simd_shuffle(reg_word, ushort(j >> 2));
    const int v = int(char((w >> ((j & 3u) * 8u)) & 0xFFu));
    return neg ? -v : v;
}

template <int K>
inline void odce8_decode_qtip_f(device const uchar* pl, int lane, thread float* out8) {
    uint e[6];
    if (K == 5) {
        uint win;
        if (lane == 0) {
            const uint u = uint(pl[0]) | (uint(pl[1]) << 8) | (uint(pl[2]) << 16);
            win = (u & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const uint w_lo = uint(pl[h0 * 2]) | (uint(pl[h0 * 2 + 1]) << 8) |
                              (uint(pl[h0 * 2 + 2]) << 16) | (uint(pl[h0 * 2 + 3]) << 24);
            if (sh <= 2) {
                win = (w_lo >> sh) & 0x3FFFFFFFu;
            } else {
                const uint w_hi = uint(pl[h0 * 2 + 4]) | (uint(pl[h0 * 2 + 5]) << 8);
                win = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFFFFFFu;
            }
        }
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        ulong win64;
        if (lane == 0) {
            const uint u = uint(pl[0]) | (uint(pl[1]) << 8) | (uint(pl[2]) << 16);
            win64 = ulong(u & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const ulong raw =
                ulong(pl[h0 * 2]) | (ulong(pl[h0 * 2 + 1]) << 8) |
                (ulong(pl[h0 * 2 + 2]) << 16) | (ulong(pl[h0 * 2 + 3]) << 24) |
                (ulong(pl[h0 * 2 + 4]) << 32) | (ulong(pl[h0 * 2 + 5]) << 40);
            win64 = raw >> sh;
        }
        for (int i = 0; i < 6; ++i) e[i] = uint((win64 >> (6 * i)) & 0x3Full);
    }
    for (int s = 0; s < 4; ++s) {
        const uint prev_s = ((e[s] << K) | e[s + 1]) & 0xFFu;
        const uint h = odce8_qtip_hash((prev_s << K) | e[s + 2]);
        out8[2 * s + 0] = float(ODCE8_QTIP_LUT[h & 0xFFu]);
        out8[2 * s + 1] = float(ODCE8_QTIP_LUT[(h >> 8) & 0xFFu]);
    }
}

// Simdgroup-uniform variant ONLY: simd_lane MUST be thread_index_in_simdgroup and all 32 lanes active.
template <int K>
inline void odce8_decode_qtip_reglut_f(device const uchar* pl, uint simd_lane, uint reg_word, thread float* out8) {
    const int lane = int(simd_lane);
    uint e[6];
    if (K == 5) {
        uint win;
        if (lane == 0) {
            const uint u = uint(pl[0]) | (uint(pl[1]) << 8) | (uint(pl[2]) << 16);
            win = (u & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const uint w_lo = uint(pl[h0 * 2]) | (uint(pl[h0 * 2 + 1]) << 8) |
                              (uint(pl[h0 * 2 + 2]) << 16) | (uint(pl[h0 * 2 + 3]) << 24);
            if (sh <= 2) {
                win = (w_lo >> sh) & 0x3FFFFFFFu;
            } else {
                const uint w_hi = uint(pl[h0 * 2 + 4]) | (uint(pl[h0 * 2 + 5]) << 8);
                win = ((w_lo >> sh) | (w_hi << (32 - sh))) & 0x3FFFFFFFu;
            }
        }
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        ulong win64;
        if (lane == 0) {
            const uint u = uint(pl[0]) | (uint(pl[1]) << 8) | (uint(pl[2]) << 16);
            win64 = ulong(u & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12;
            const int h0 = bit0 >> 4;
            const int sh = bit0 & 15;
            const ulong raw =
                ulong(pl[h0 * 2]) | (ulong(pl[h0 * 2 + 1]) << 8) |
                (ulong(pl[h0 * 2 + 2]) << 16) | (ulong(pl[h0 * 2 + 3]) << 24) |
                (ulong(pl[h0 * 2 + 4]) << 32) | (ulong(pl[h0 * 2 + 5]) << 40);
            win64 = raw >> sh;
        }
        for (int i = 0; i < 6; ++i) e[i] = uint((win64 >> (6 * i)) & 0x3Full);
    }
    for (int s = 0; s < 4; ++s) {
        const uint prev_s = ((e[s] << K) | e[s + 1]) & 0xFFu;
        const uint h = odce8_qtip_hash((prev_s << K) | e[s + 2]);
        out8[2 * s + 0] = float(odce8_qtip_reglut_i8(h & 0xFFu, reg_word));
        out8[2 * s + 1] = float(odce8_qtip_reglut_i8((h >> 8) & 0xFFu, reg_word));
    }
}

inline void odce8_decode_s4k_f(device const uchar* pl, int lane, thread float* out8) {
    for (int i = 0; i < 4; ++i) {
        const uchar b = pl[lane * 4 + i];
        out8[2 * i + 0] = float(int(b & 0x0Fu) * 2 - 15);
        out8[2 * i + 1] = float(int(b >> 4) * 2 - 15);
    }
}

inline float odce8_dot_sb_tier2(device const uchar* blk, int lane, int type_id, device const float* x_sb) {
    const float D = float(*(device const half*)blk);
    const uint g = uint(lane) >> 3;
    const float eff = D * (float(blk[2 + g]) * (1.0f / 255.0f));
    const float scale_mul = (type_id == 50) ? 0.5f : 1.0f;
    device const uchar* pl = blk + 6;
    float w8[8];
    if (type_id == 47) {
        const ushort pr = ushort(pl[lane * 2]) | (ushort(pl[lane * 2 + 1]) << 8);
        odce8_decode_e8p12_f(pr, w8);
    } else if (type_id == 48) {
        const uint reg_word = ODCE8_QTIP_HALF_LUT_U32[lane & 31];
        odce8_decode_qtip_reglut_f<5>(pl, uint(lane), reg_word, w8);
    } else if (type_id == 49) {
        const uint reg_word = ODCE8_QTIP_HALF_LUT_U32[lane & 31];
        odce8_decode_qtip_reglut_f<6>(pl, uint(lane), reg_word, w8);
    } else {
        odce8_decode_s4k_f(pl, lane, w8);
    }
    float acc = 0.0f;
    const int base = lane * 8;
    for (int j = 0; j < 8; ++j) acc = fma(w8[j], x_sb[base + j], acc);
    return acc * eff * scale_mul;
}

inline float odce8_dot_blk_tier1(device const uchar* blk, int lane, int type_id, device const float* x_blk) {
    const float d = float(*(device const half*)blk);
    device const uchar* pl = blk + 2;
    const int ng = (type_id == 46) ? 16 : 64;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        float w8[8];
        if (type_id == 45) odce8_decode_2b_f(pl[2 * g], pl[2 * g + 1], w8);
        else               odce8_decode_3b_f(pl[3 * g], pl[3 * g + 1], pl[3 * g + 2], w8);
        for (int j = 0; j < 8; ++j) acc = fma(w8[j], x_blk[g * 8 + j], acc);
    }
    return acc * d;
}

inline void odce8_mv_impl(
        constant ggml_metal_kargs_odce8_mm& args,
        device const uchar* src0,
        device const float* src1,
        device const int* ids,
        device float* dst,
        int type_id,
        uint3 tgpig,
        uint sgid,
        uint lane) {
    const int row = int(tgpig.x) * 4 + int(sgid);
    if (row >= args.M) return;
    const int tok = int(tgpig.y);
    const int slot = int(tgpig.z);
    const int exp_id = args.has_ids ? *(device const int*)((device const uchar*)ids + ulong(slot) * args.nb20 + ulong(tok) * args.nb21) : 0;
    if (args.has_ids && (exp_id < 0 || exp_id >= args.n_exp)) {
        if (lane == 0) {
            const ulong d_off = ulong(tok) * args.nbd2 + ulong(slot) * args.nbd1 + ulong(row) * 4;
            *(device float*)((device uchar*)dst + d_off) = 0.0f;
        }
        return;
    }
    device const uchar* wrow = src0 + ulong(exp_id) * args.nb02 + ulong(row) * args.nb01;
    const ulong x_off = args.has_ids ? (ulong(tok) * args.nb12 + ulong(slot % args.ne11) * args.nb11)
                                     : (ulong(tok) * args.nb11);
    device const float* x = (device const float*)((device const uchar*)src1 + x_off);
    float acc = 0.0f;
    if (type_id >= 47) {
        const int nsb = args.K >> 8;
        const int sbb = (type_id == 47) ? 70 : (type_id == 48) ? 86 : (type_id == 49) ? 102 : 134;
        for (int sb = 0; sb < nsb; ++sb) acc += odce8_dot_sb_tier2(wrow + sb * sbb, int(lane), type_id, x + sb * 256);
    } else {
        const int qk = (type_id == 46) ? 128 : 512;
        const int sbb = (type_id == 44) ? 194 : (type_id == 45) ? 130 : 50;
        const int nblk = args.K / qk;
        for (int b = 0; b < nblk; ++b) acc += odce8_dot_blk_tier1(wrow + b * sbb, int(lane), type_id, x + b * qk);
    }
    const float sum = simd_sum(acc);
    if (lane == 0) {
        const ulong d_off = args.has_ids ? (ulong(tok) * args.nbd2 + ulong(slot) * args.nbd1 + ulong(row) * 4)
                                         : (ulong(tok) * args.nbd1 + ulong(row) * 4);
        *(device float*)((device uchar*)dst + d_off) = sum;
    }
}

#define ODCE8_MV_KERN(name, tid_val) \
kernel void kernel_mul_mv_odce8_##name##_f32( \
        constant ggml_metal_kargs_odce8_mm& args [[buffer(0)]], \
        device const uchar* src0 [[buffer(1)]], \
        device const float* src1 [[buffer(2)]], \
        device const int* ids [[buffer(3)]], \
        device float* dst [[buffer(4)]], \
        uint3 tgpig [[threadgroup_position_in_grid]], \
        uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]]) { \
    odce8_mv_impl(args, src0, src1, ids, dst, tid_val, tgpig, sgid, lane); \
}

ODCE8_MV_KERN(3b,     44)
ODCE8_MV_KERN(2b,     45)
ODCE8_MV_KERN(3b128,  46)
ODCE8_MV_KERN(e8p12,  47)
ODCE8_MV_KERN(qtip25, 48)
ODCE8_MV_KERN(qtip30, 49)
ODCE8_MV_KERN(s4k,    50)

// Tiled 32x32 simdgroup_float8x8 prefill GEMM for Tier 2 (47..50)
inline void odce8_mm_t2_impl(
        constant ggml_metal_kargs_odce8_mm& args,
        device const uchar* src0,
        device const float* src1,
        device float* dst,
        int type_id,
        uint3 tgpig,
        uint tid,
        uint sgid) {
    threadgroup float sa[32][68];
    threadgroup float sb[32][68];
    const int r_base = int(tgpig.x) * 32;
    const int t_base = int(tgpig.y) * 32;
    const int nsb = args.K >> 8;
    const int sbb = (type_id == 47) ? 70 : (type_id == 48) ? 86 : (type_id == 49) ? 102 : 134;
    const float scale_mul = (type_id == 50) ? 0.5f : 1.0f;
    const int wm = int(sgid >> 1);
    const int wn = int(sgid & 1);

    simdgroup_float8x8 acc[2][2];
    for (int mi = 0; mi < 2; ++mi)
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = simdgroup_float8x8(0.0f);

    for (int sb_i = 0; sb_i < nsb; ++sb_i) {
        for (int g = 0; g < 4; ++g) {
            const int r_l = int(tid >> 2);
            const int q_l = int(tid & 3);
            const int gr = r_base + r_l;
            if (gr < args.M) {
                device const uchar* blk = src0 + ulong(gr) * args.nb01 + ulong(sb_i * sbb);
                const float D = float(*(device const half*)blk);
                const float eff = D * (float(blk[2 + g]) * (1.0f / 255.0f)) * scale_mul;
                device const uchar* pl = blk + 6;
                for (int sub = 0; sub < 2; ++sub) {
                    const int lane = g * 8 + q_l * 2 + sub;
                    float w8[8];
                    if (type_id == 47) {
                        const ushort pr = ushort(pl[lane * 2]) | (ushort(pl[lane * 2 + 1]) << 8);
                        odce8_decode_e8p12_f(pr, w8);
                    } else if (type_id == 48) {
                        odce8_decode_qtip_f<5>(pl, lane, w8);
                    } else if (type_id == 49) {
                        odce8_decode_qtip_f<6>(pl, lane, w8);
                    } else {
                        odce8_decode_s4k_f(pl, lane, w8);
                    }
                    const int c0 = (q_l * 2 + sub) * 8;
                    for (int j = 0; j < 8; ++j) sa[r_l][c0 + j] = w8[j] * eff;
                }
            } else {
                const int c0 = q_l * 16;
                for (int j = 0; j < 16; ++j) sa[r_l][c0 + j] = 0.0f;
            }
            const int gt = t_base + r_l;
            const int c0 = q_l * 16;
            if (gt < args.T) {
                device const float* xr = (device const float*)((device const uchar*)src1 + ulong(gt) * args.nb11) + sb_i * 256 + g * 64 + c0;
                for (int j = 0; j < 16; ++j) sb[r_l][c0 + j] = xr[j];
            } else {
                for (int j = 0; j < 16; ++j) sb[r_l][c0 + j] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_float8x8 ma[2], mb[2];
                for (int mi = 0; mi < 2; ++mi)
                    simdgroup_load(ma[mi], &sa[wm * 16 + mi * 8][kk], 68);
                for (int ni = 0; ni < 2; ++ni)
                    simdgroup_load(mb[ni], &sb[wn * 16 + ni * 8][kk], 68, 0, true);
                for (int mi = 0; mi < 2; ++mi)
                    for (int ni = 0; ni < 2; ++ni)
                        simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* sc = &sa[0][0];
    for (int mi = 0; mi < 2; ++mi)
        for (int ni = 0; ni < 2; ++ni)
            simdgroup_store(acc[mi][ni], sc + (wm * 16 + mi * 8) * 32 + (wn * 16 + ni * 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < 1024; i += 128) {
        const int rl = i >> 5;
        const int cl = i & 31;
        const int gr = r_base + rl;
        const int gt = t_base + cl;
        if (gr < args.M && gt < args.T)
            *(device float*)((device uchar*)dst + ulong(gt) * args.nbd1 + ulong(gr) * 4) = sc[rl * 32 + cl];
    }
}

#define ODCE8_MM_KERN(name, tid_val) \
kernel void kernel_mul_mm_odce8_##name##_f32( \
        constant ggml_metal_kargs_odce8_mm& args [[buffer(0)]], \
        device const uchar* src0 [[buffer(1)]], \
        device const float* src1 [[buffer(2)]], \
        device const int* ids [[buffer(3)]], \
        device float* dst [[buffer(4)]], \
        uint3 tgpig [[threadgroup_position_in_grid]], \
        uint tid [[thread_index_in_threadgroup]], \
        uint sgid [[simdgroup_index_in_threadgroup]]) { \
    (void)ids; \
    odce8_mm_t2_impl(args, src0, src1, dst, tid_val, tgpig, tid, sgid); \
}

ODCE8_MM_KERN(e8p12,  47)
ODCE8_MM_KERN(qtip25, 48)
ODCE8_MM_KERN(qtip30, 49)
ODCE8_MM_KERN(s4k,    50)

inline void odce8_fwht_tg(threadgroup float* sh, int n, uint tid, uint nt) {
    for (int step = 1; step < n; step <<= 1) {
        const int half_n = n >> 1;
        for (int k = int(tid); k < half_n; k += int(nt)) {
            const int i0 = ((k & ~(step - 1)) << 1) | (k & (step - 1));
            const int i1 = i0 + step;
            const float a = sh[i0], b = sh[i1];
            sh[i0] = a + b; sh[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_odce8_rht_b256_f32(
        constant ggml_metal_kargs_odce8_rht& args [[buffer(0)]],
        device const float* x [[buffer(1)]],
        device const char* signs [[buffer(2)]],
        device float* y [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[256];
    const int off = int(tgpig.x) * 256;
    const int row = int(tgpig.y);
    const ulong base = ulong(row) * ulong(args.dim) + ulong(off);
    const float v = x[base + tid];
    sh[tid] = args.inv ? v : (v * float(signs[off + tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    odce8_fwht_tg(sh, 256, tid, 256);
    const float out_v = sh[tid] * 0.0625f;
    y[base + tid] = args.inv ? (out_v * float(signs[off + tid])) : out_v;
}

kernel void kernel_odce8_rht_full_f32(
        constant ggml_metal_kargs_odce8_rht& args [[buffer(0)]],
        device const float* x [[buffer(1)]],
        device const char* signs [[buffer(2)]],
        device float* y [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[8192];
    const int dim = args.dim;
    const int row = int(tgpig.x);
    const ulong base = ulong(row) * ulong(dim);
    for (int i = int(tid); i < dim; i += int(nt)) {
        const float v = x[base + i];
        sh[i] = args.inv ? v : (v * float(signs[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((dim & (dim - 1)) == 0) {
        const float inv_s = rsqrt(float(dim));
        odce8_fwht_tg(sh, dim, tid, nt);
        for (int i = int(tid); i < dim; i += int(nt)) {
            const float v = sh[i] * inv_s;
            y[base + i] = args.inv ? (v * float(signs[i])) : v;
        }
    } else {
        const int p2 = dim / 3;
        const float inv_sqrt_p2 = rsqrt(float(p2));
        const float c00 = 0.5773502691896258f;
        const float c10 = 0.7071067811865475f;
        const float c20 = 0.4082482904638630f;
        const float c21 = -0.8164965809277260f;
        if (args.inv) {
            for (int j = int(tid); j < p2; j += int(nt)) {
                const float y0 = sh[j], y1 = sh[p2 + j], y2 = sh[2 * p2 + j];
                sh[j]          = c00 * y0 + c10 * y1 + c20 * y2;
                sh[p2 + j]     = c00 * y0            + c21 * y2;
                sh[2 * p2 + j] = c00 * y0 - c10 * y1 + c20 * y2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int b = 0; b < 3; ++b) odce8_fwht_tg(sh + b * p2, p2, tid, nt);
        if (args.inv) {
            for (int i = int(tid); i < dim; i += int(nt)) {
                y[base + i] = sh[i] * inv_sqrt_p2 * float(signs[i]);
            }
        } else {
            for (int j = int(tid); j < p2; j += int(nt)) {
                const float v0 = sh[j] * inv_sqrt_p2;
                const float v1 = sh[p2 + j] * inv_sqrt_p2;
                const float v2 = sh[2 * p2 + j] * inv_sqrt_p2;
                y[base + j]          = c00 * (v0 + v1 + v2);
                y[base + p2 + j]     = c10 * (v0 - v2);
                y[base + 2 * p2 + j] = c20 * (v0 + v2) + c21 * v1;
            }
        }
    }
}

inline float odce8_act_fn(float g, float u, int act_type) {
    if (act_type == 1) {
        const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanh(c)) * u;
    }
    return (g / (1.0f + exp(-g))) * u;
}

kernel void kernel_odce8_rht_swiglu_rht_f32(
        constant ggml_metal_kargs_odce8_act& args [[buffer(0)]],
        device const float* gu [[buffer(1)]],
        device const char* signs [[buffer(2)]],
        device const float* up_rot [[buffer(3)]],
        device float* out [[buffer(4)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh_g[4096];
    threadgroup float sh_u[4096];
    const int I = args.I;
    const int row = int(tgpig.y);
    const int blk = (args.blk == 256) ? 256 : I;
    const int off = (args.blk == 256) ? (int(tgpig.x) * 256) : 0;
    const float inv_s = rsqrt(float(blk));
    device const float* g_ptr = gu + ulong(row) * ulong(I) + ulong(off);
    device const float* u_ptr = args.has_up_rot ? (up_rot + ulong(row) * ulong(I) + ulong(off))
                                                : (gu + ulong(args.n_rows + row) * ulong(I) + ulong(off));
    for (int i = int(tid); i < blk; i += int(nt)) {
        sh_g[i] = g_ptr[i];
        sh_u[i] = u_ptr[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    odce8_fwht_tg(sh_g, blk, tid, nt);
    odce8_fwht_tg(sh_u, blk, tid, nt);
    for (int i = int(tid); i < blk; i += int(nt)) {
        const float sg = float(signs[off + i]);
        sh_g[i] = odce8_act_fn(sh_g[i] * inv_s * sg, sh_u[i] * inv_s * sg, args.act_type) * sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    odce8_fwht_tg(sh_g, blk, tid, nt);
    device float* o_ptr = out + ulong(row) * ulong(I) + ulong(off);
    for (int i = int(tid); i < blk; i += int(nt)) o_ptr[i] = sh_g[i] * inv_s;
}

kernel void kernel_odce8_moe_gate_up_f32(
        constant ggml_metal_kargs_odce8_moe& args [[buffer(0)]],
        device const uchar* wh [[buffer(1)]],
        device const uchar* wc [[buffer(2)]],
        device const float* x [[buffer(3)]],
        device const int* ids [[buffer(4)]],
        device const float* unused_wts [[buffer(5)]],
        device float* out [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    (void)unused_wts;
    const int row = int(tgpig.x) * 4 + int(sgid);
    if (row >= args.M) return;
    const int tok = int(tgpig.y);
    const int slot = int(tgpig.z);
    const int eid = ids[tok * args.top_k + slot];
    if (eid < 0) {
        if (lane == 0) out[(ulong(tok) * ulong(args.top_k) + ulong(slot)) * ulong(args.M) + ulong(row)] = 0.0f;
        return;
    }
    const bool is_cold = args.has_cold && eid >= args.n_hot;
    const int tid_v = is_cold ? args.type_cold : args.type_hot;
    const int loc_e = is_cold ? (eid - args.n_hot) : eid;
    const int sbb = (tid_v == 47) ? 70 : (tid_v == 48) ? 86 : (tid_v == 49) ? 102 : (tid_v == 50) ? 134 : (tid_v == 44) ? 194 : (tid_v == 45) ? 130 : 50;
    const int qk = (tid_v >= 47) ? 256 : (tid_v == 46) ? 128 : 512;
    const int nblk = args.K / qk;
    device const uchar* base = (is_cold ? wc : wh) + (ulong(loc_e) * ulong(args.M) + ulong(row)) * ulong(nblk) * ulong(sbb);
    device const float* xr = x + ulong(tok) * ulong(args.K);
    float acc = 0.0f;
    if (tid_v >= 47) {
        for (int b = 0; b < nblk; ++b) acc += odce8_dot_sb_tier2(base + b * sbb, int(lane), tid_v, xr + b * 256);
    } else {
        for (int b = 0; b < nblk; ++b) acc += odce8_dot_blk_tier1(base + b * sbb, int(lane), tid_v, xr + b * qk);
    }
    const float sum = simd_sum(acc);
    if (lane == 0) out[(ulong(tok) * ulong(args.top_k) + ulong(slot)) * ulong(args.M) + ulong(row)] = sum;
}

kernel void kernel_odce8_moe_down_accum_f32(
        constant ggml_metal_kargs_odce8_moe& args [[buffer(0)]],
        device const uchar* wh [[buffer(1)]],
        device const uchar* wc [[buffer(2)]],
        device const float* x [[buffer(3)]],
        device const int* ids [[buffer(4)]],
        device const float* wts [[buffer(5)]],
        device float* out [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tgpig.x) * 4 + int(sgid);
    if (row >= args.M) return;
    const int tok = int(tgpig.y);
    float total = 0.0f;
    for (int slot = 0; slot < args.top_k; ++slot) {
        const int eid = ids[tok * args.top_k + slot];
        if (eid < 0) continue;
        const float w = wts[tok * args.top_k + slot];
        const bool is_cold = args.has_cold && eid >= args.n_hot;
        const int tid_v = is_cold ? args.type_cold : args.type_hot;
        const int loc_e = is_cold ? (eid - args.n_hot) : eid;
        const int sbb = (tid_v == 47) ? 70 : (tid_v == 48) ? 86 : (tid_v == 49) ? 102 : (tid_v == 50) ? 134 : (tid_v == 44) ? 194 : (tid_v == 45) ? 130 : 50;
        const int qk = (tid_v >= 47) ? 256 : (tid_v == 46) ? 128 : 512;
        const int nblk = args.K / qk;
        device const uchar* base = (is_cold ? wc : wh) + (ulong(loc_e) * ulong(args.M) + ulong(row)) * ulong(nblk) * ulong(sbb);
        device const float* xr = x + (ulong(tok) * ulong(args.top_k) + ulong(slot)) * ulong(args.K);
        float acc = 0.0f;
        if (tid_v >= 47) {
            for (int b = 0; b < nblk; ++b) acc += odce8_dot_sb_tier2(base + b * sbb, int(lane), tid_v, xr + b * 256);
        } else {
            for (int b = 0; b < nblk; ++b) acc += odce8_dot_blk_tier1(base + b * sbb, int(lane), tid_v, xr + b * qk);
        }
        total = fma(w, simd_sum(acc), total);
    }
    if (lane == 0) out[ulong(tok) * ulong(args.M) + ulong(row)] = total;
}

kernel void kernel_odce8_moe_router_f32(
        constant ggml_metal_kargs_odce8_moe& args [[buffer(0)]],
        device const float* logits [[buffer(1)]],
        device float* out [[buffer(2)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (lane != 0) return;
    const int E = args.K;
    const int tk = args.top_k;
    const int tok = int(tgpig.x);
    device const float* lg = logits + tok * E;
    float mx = -INFINITY;
    for (int e = 0; e < E; ++e) mx = max(mx, lg[e]);
    float sum = 0.0f;
    for (int e = 0; e < E; ++e) sum += exp(lg[e] - mx);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    device int* o_ids = (device int*)(out + tok * tk * 2);
    device float* o_wts = out + tok * tk * 2 + tk;
    float wsum = 0.0f;
    for (int k = 0; k < tk; ++k) {
        float bv = -INFINITY; int bi = 0;
        for (int e = 0; e < E; ++e) {
            bool used = false;
            for (int j = 0; j < k; ++j) if (o_ids[j] == e) { used = true; break; }
            if (!used && lg[e] > bv) { bv = lg[e]; bi = e; }
        }
        o_ids[k] = bi;
        const float pv = exp(bv - mx) * inv;
        o_wts[k] = pv;
        wsum += pv;
    }
    const float wn = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    for (int k = 0; k < tk; ++k) o_wts[k] *= wn;
}

kernel void kernel_odce8_rht_inv_add_hsvd_f32(
        constant ggml_metal_kargs_odce8_hsvd& args [[buffer(0)]],
        device const float* y_rot [[buffer(1)]],
        device const char* signs [[buffer(2)]],
        device const float* x [[buffer(3)]],
        device const half* B [[buffer(4)]],
        device const half* A [[buffer(5)]],
        device float* out [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint nt [[threads_per_threadgroup]]) {
    threadgroup float sh[8192];
    const int blk = (args.blk == 256) ? 256 : args.M;
    const int off = (args.blk == 256) ? (int(tgpig.x) * 256) : 0;
    const int tok = int(tgpig.y);
    device const float* yr = y_rot + ulong(tok) * ulong(args.M) + ulong(off);
    for (int i = int(tid); i < blk; i += int(nt)) sh[i] = yr[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = rsqrt(float(blk));
    if ((blk & (blk - 1)) == 0) {
        odce8_fwht_tg(sh, blk, tid, nt);
    } else {
        const int p2 = blk / 3;
        inv_s = rsqrt(float(p2));
        const float c00 = 0.5773502691896258f;
        const float c10 = 0.7071067811865475f;
        const float c20 = 0.4082482904638630f;
        const float c21 = -0.8164965809277260f;
        for (int j = int(tid); j < p2; j += int(nt)) {
            const float y0 = sh[j], y1 = sh[p2 + j], y2 = sh[2 * p2 + j];
            sh[j]          = c00 * y0 + c10 * y1 + c20 * y2;
            sh[p2 + j]     = c00 * y0            + c21 * y2;
            sh[2 * p2 + j] = c00 * y0 - c10 * y1 + c20 * y2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < 3; ++b) odce8_fwht_tg(sh + b * p2, p2, tid, nt);
    }
    device const float* xr = x + ulong(tok) * ulong(args.K);
    device float* o = out + ulong(tok) * ulong(args.M) + ulong(off);
    for (int i = int(tid); i < blk; i += int(nt)) {
        const int row = off + i;
        float res = sh[i] * inv_s * float(signs[row]);
        for (int r = 0; r < args.R; ++r) {
            float bx = 0.0f;
            for (int k = 0; k < args.K; ++k) bx = fma(float(B[r * args.K + k]), xr[k], bx);
            res = fma(float(A[row * args.R + r]), bx, res);
        }
        o[i] = res;
    }
}
