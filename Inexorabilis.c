/*
 * Inexorabilis 1 - a UCI chess engine written in C17
 * Copyright (c) 2026 BH12963
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#endif
#if defined(__BMI2__) && defined(__x86_64__)
#define USE_PEXT
#endif

#if defined(_WIN32)
static inline void *alloc64(size_t sz) { return _aligned_malloc((sz + 63u) & ~(size_t)63u, 64); }
static inline void free64(void *p) { _aligned_free(p); }
#else
static inline void *alloc64(size_t sz) { return aligned_alloc(64, (sz + 63u) & ~(size_t)63u); }
static inline void free64(void *p) { free(p); }
#endif

#define HL 1344
#define QA 255
#define QB 64
#define SCALE 400
#define EVAL_MAX 20000
#define ADJ_MAX 10000
#define NET_BYTES (((size_t)768 * HL + HL + 2 * HL + 1) * 2)

#define BIT(s) (1ULL << (s))
#define LSB(x) __builtin_ctzll(x)
#define POP(x) __builtin_popcountll(x)
#define FROM(m) ((m) & 63)
#define TO(m) (((m) >> 6) & 63)
#define PROMO(m) (((m) >> 12) & 7)
#define MK_MV(f, t, p) ((Move)((f) | ((t) << 6) | ((p) << 12)))

#define INF 30000
#define MATE 29000
#define MAX_PLY 120
#define MAX_DEPTH (MAX_PLY - 5)
#define MATE_BND (MATE - MAX_PLY)
#define DEF_HASH 64
#define DEF_OH 10
#define MAX_OH 5000
#define NO_TLIM 1000000000000LL
#define MAX_TH 1024
#define MAX_HASH 1048576
#define MAX_MPV 64
#define MAX_PV 64
#define MAX_MOVES 324
#define MAX_BAD 128
#define HK_CAP 2048
#define HIST_KEYS (HK_CAP - MAX_PLY - 8)
#define STK_BYTES ((size_t)8 << 20)
#define NONE (-32000)
#define LOW_SC_TM 1.5
#define BENCH_DEPTH 13

#define ALOAD(x) atomic_load_explicit(&(x), memory_order_relaxed)
#define ASTORE(x, v) atomic_store_explicit(&(x), (v), memory_order_relaxed)
#define AL_ACQ(x) atomic_load_explicit(&(x), memory_order_acquire)
#define AS_REL(x, v) atomic_store_explicit(&(x), (v), memory_order_release)

#define ZOBRIST_SEED 0x4C9B3F1D82A7E513ULL
#define EXCL_MULT 0xA37D19E54B6C8F2BULL

#define TT_FMASK 3
#define TT_AMASK 31
#define TT_PV 128

static inline int cl_i(long long v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : (int)v); }

static inline int min_i(int a, int b) { return a < b ? a : b; }

static const char *nxt_tok(const char *p, char *tok, size_t cap) {
    p += strspn(p, " \t");
    size_t n = strcspn(p, " \t");
    if (!n)
        return NULL;
    size_t c = n < cap ? n : cap - 1;
    memcpy(tok, p, c);
    tok[c] = 0;
    return p + n;
}

typedef uint64_t Bb;
typedef uint16_t Move;

enum { P, N, B, R, Q, K, EMPTY };
enum { WHITE, BLACK };
enum { TT_EXACT = 1, TT_BETA = 2, TT_ALPHA = 3 };
enum { GEN_ALL, GEN_NOISY, GEN_QUIET };

typedef struct {
    Bb pt[6];
    Bb occ[2];
    uint64_t key;
    uint64_t pk;
    uint64_t npk[2];
    uint8_t sq[64];
    int stm;
    int ep;
    int cs;
    int hm;
    int pfn;
    int npm[2];
} Head;

typedef struct {
    Head h;
    _Alignas(64) int16_t acc[2][HL];
    int a_ok;
    int n_add;
    int n_sub;
    uint16_t add[2][2];
    uint16_t sub[2][2];
} Node;

typedef struct {
    _Atomic uint64_t k;
    _Atomic uint64_t d;
} TTEntry;

typedef struct {
    int sc;
    int ev;
    Move mv;
    int dep;
    int flg;
    int age;
    int pv;
} TTInfo;

typedef struct {
    Move list[MAX_MOVES];
    int sc[MAX_MOVES];
    int16_t see[MAX_MOVES];
    Move bad[MAX_BAD];
    int b_sc[MAX_BAD];
    int16_t b_se[MAX_BAD];
    int n_bad;
    int bad_idx;
    Move tt_m;
    Move excl;
    int tt_done;
    int next_gen;
    int cur_gen;
    int last_gen;
    int cnt;
    int idx;
    int ply;
} MP;

typedef struct {
    int sc;
    int sd;
    int len;
    Move pv[MAX_PV];
} PVLine;

static uint64_t Z_PC[2][6][64], Z_EP[64], Z_CS[16], Z_STM;
static uint64_t Z_PAWN[2][64], Z_NP[2][5][64];
static Bb N_ATK[64], K_ATK[64], P_ATK[2][64], LINE_MSK[3][64];
static uint8_t RANK_TAB[8][64], CS_MSK[64];
static int LMR_TAB[64][64];

static const char *PIECES = "pnbrqk";
static const char *PROMOS = "?nbrq";
static const int PVAL[7] = {100, 320, 330, 500, 900, 20000, 0};

static TTEntry *tt;
static uint64_t tt_mask;
static int tt_age;

static int opt_th = 1;
static int opt_oh = DEF_OH;
static int opt_mpv = 1;
static _Atomic int opt_pnd;

static _Atomic int stp;
static _Atomic int pnd_f;
static int srch_on;
static int pft_on;
static int perft_d;
static pthread_t m_tid;
static int64_t st_ms;
static _Atomic int64_t clk_ms;
static int64_t hard_ms;
static double soft_ms;
static int64_t nod_lim;
static int max_dep = MAX_DEPTH;
static int verb = 1;
static int go_inf;
static int timed;
static int mate_lim;
static Move sm_list[MAX_MOVES];
static int sm_n;
static int sm_on;

typedef struct {
    Node stk[MAX_PLY + 8];
    uint64_t hk[HK_CAP];
    int hn;
    int r0;
    int16_t hist[2][64][64];
    Move kill[MAX_PLY + 8][2];
    int ev[MAX_PLY + 8];
    int dbl_ext[MAX_PLY + 8];
    Move cm[2][6][64];
    int16_t c1[2][6][64][6][64];
    int16_t c2[2][6][64][6][64];
    int16_t c4[2][6][64][6][64];
    int16_t ph[2][512][6][64];
    int16_t caph[6][64][6];
    uint8_t ply_mv[MAX_PLY + 8][2];
    int16_t cp_p[2][16384];
    int16_t cp_np[2][2][16384];
    int16_t cp_m[2][64][64];
    int16_t cp_c[2][6][64];
    Move pv_t[MAX_PLY + 8][MAX_PLY + 8];
    int pv_l[MAX_PLY + 8];
    int64_t ntbl[64][64];
    int64_t lnod;
    _Atomic int64_t nod;
    int sd;
    int n_ply;
    int rd;
    int tid;
    Move rt_excl[MAX_MPV];
    int n_excl;
} Thread;

static Thread *ths[MAX_TH];
static int n_th;
static pthread_t hlp[MAX_TH - 1];

#ifndef NET_FILE
#define NET_FILE "net.bin"
#endif
#if defined(__APPLE__)
#define NET_SEC ".section __TEXT,__const\n"
#define NET_RST ".text\n"
#elif defined(_WIN32)
#define NET_SEC ".section .rodata\n"
#define NET_RST ".text\n"
#else
#define NET_SEC ".section .rodata\n"
#define NET_RST ".previous\n"
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#define NET_SYM(n) STR(__USER_LABEL_PREFIX__) n
#define NET_LBL(n) ".globl " NET_SYM(n) "\n" NET_SYM(n) ":\n"

__asm__(NET_SEC ".balign 64\n" NET_LBL("net_start") ".incbin \"" NET_FILE "\"\n" NET_LBL("net_end")
            NET_RST);
extern const unsigned char net_start[], net_end[];

static const int16_t *FT_W, *FT_B, *OUT_W;
static int OUT_B;

/* TT data: score|eval|move|depth|flags (bound+age+pv) packed into 64 bits */
static inline uint64_t pk_te(const TTInfo *ti) {
    int d = cl_i(ti->dep, -128, 127);
    uint64_t u = (uint16_t)ti->sc;
    u |= (uint64_t)(uint16_t)ti->ev << 16;
    u |= (uint64_t)(uint16_t)ti->mv << 32;
    u |= (uint64_t)(uint8_t)d << 48;
    uint8_t f =
        (uint8_t)((ti->flg & TT_FMASK) | ((ti->age & TT_AMASK) << 2) | (ti->pv ? TT_PV : 0));
    u |= (uint64_t)f << 56;
    return u;
}

static inline void upk_te(uint64_t d, TTInfo *ti) {
    ti->sc = (int16_t)d;
    ti->ev = (int16_t)(d >> 16);
    ti->mv = (Move)(d >> 32);
    ti->dep = (int8_t)(d >> 48);
    uint8_t f = (uint8_t)(d >> 56);
    ti->flg = f & TT_FMASK;
    ti->age = (f >> 2) & TT_AMASK;
    ti->pv = (f & TT_PV) != 0;
}

static int cmp_dsc(const void *a, const void *b) { return *(const int *)b - *(const int *)a; }

/* check that feature weights for one accumulator lane cannot overflow int16
   (max 32 pieces, one per square) */
static int acc_ok(int i) {
    int up[64] = {0}, dn[64] = {0};
    for (int f = 0; f < 768; f++) {
        int w = FT_W[(size_t)f * HL + (size_t)i], s = f & 63;
        if (w > up[s])
            up[s] = w;
        if (-w > dn[s])
            dn[s] = -w;
    }
    qsort(up, 64, sizeof(int), cmp_dsc);
    qsort(dn, 64, sizeof(int), cmp_dsc);
    int hi = FT_B[i], lo = FT_B[i];
    for (int k = 0; k < 32; k++) {
        hi += up[k];
        lo -= dn[k];
    }
    return hi <= INT16_MAX && lo >= INT16_MIN;
}

static void ld_net(void) {
    size_t sz = (size_t)((uintptr_t)net_end - (uintptr_t)net_start);
    if (sz != NET_BYTES) {
        fprintf(stderr, "bad net: %zu bytes, expected %zu\n", sz, NET_BYTES);
        exit(1);
    }
    FT_W = (const int16_t *)net_start;
    FT_B = FT_W + 768 * HL;
    OUT_W = FT_B + HL;
    OUT_B = OUT_W[2 * HL];

    for (int i = 0; i < HL; i++) {
        if (!acc_ok(i)) {
            fprintf(stderr, "bad net: feature weights can overflow the accumulator\n");
            exit(1);
        }
    }

    /* output weights must stay within +/-128 so 255*w fits int16 */
    for (int i = 0; i < 2 * HL; i++) {
        if (OUT_W[i] > 128 || OUT_W[i] < -128) {
            fprintf(stderr, "bad net: output weight out of range\n");
            exit(1);
        }
    }
}

static inline int f_idx(int v, int c, int p, int s) {
    return (c != v) * 384 + p * 64 + (v == BLACK ? s ^ 56 : s);
}

static inline void acc_d(const int16_t *src, int16_t *dst, const uint16_t *add, int n_add,
                         const uint16_t *sub, int n_sub) {
    if (__builtin_expect(n_add == 0 && n_sub == 0, 0)) {
        memcpy(dst, src, HL * sizeof(int16_t));
        return;
    }

#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (int i = 0; i < HL; i += 64) {
        __m512i x0 = _mm512_load_si512((const void *)(src + i));
        __m512i x1 = _mm512_load_si512((const void *)(src + i + 32));
        for (int j = 0; j < n_add; j++) {
            const int16_t *w = FT_W + (size_t)add[j] * HL + i;
            x0 = _mm512_add_epi16(x0, _mm512_load_si512((const void *)w));
            x1 = _mm512_add_epi16(x1, _mm512_load_si512((const void *)(w + 32)));
        }
        for (int j = 0; j < n_sub; j++) {
            const int16_t *w = FT_W + (size_t)sub[j] * HL + i;
            x0 = _mm512_sub_epi16(x0, _mm512_load_si512((const void *)w));
            x1 = _mm512_sub_epi16(x1, _mm512_load_si512((const void *)(w + 32)));
        }
        _mm512_store_si512((void *)(dst + i), x0);
        _mm512_store_si512((void *)(dst + i + 32), x1);
    }
#elif defined(__AVX2__)
    for (int i = 0; i < HL; i += 16) {
        __m256i x = _mm256_load_si256((const __m256i *)(src + i));
        for (int j = 0; j < n_add; j++)
            x = _mm256_add_epi16(
                x, _mm256_load_si256((const __m256i *)(FT_W + (size_t)add[j] * HL + i)));
        for (int j = 0; j < n_sub; j++)
            x = _mm256_sub_epi16(
                x, _mm256_load_si256((const __m256i *)(FT_W + (size_t)sub[j] * HL + i)));
        _mm256_store_si256((__m256i *)(dst + i), x);
    }
#else
    for (int i = 0; i < HL; i++) {
        int x = src[i];
        for (int j = 0; j < n_add; j++)
            x += FT_W[(size_t)add[j] * HL + (size_t)i];
        for (int j = 0; j < n_sub; j++)
            x -= FT_W[(size_t)sub[j] * HL + (size_t)i];
        dst[i] = (int16_t)x;
    }
#endif
}

static inline void ens_acc(Thread *th, int ply) {
    if (__builtin_expect(th->stk[ply].a_ok, 1))
        return;
    int p = ply - 1;
    while (p > 0 && !th->stk[p].a_ok)
        p--;
    for (int q = p + 1; q <= ply; q++) {
        acc_d(th->stk[q - 1].acc[0], th->stk[q].acc[0], th->stk[q].add[0], th->stk[q].n_add,
              th->stk[q].sub[0], th->stk[q].n_sub);
        acc_d(th->stk[q - 1].acc[1], th->stk[q].acc[1], th->stk[q].add[1], th->stk[q].n_add,
              th->stk[q].sub[1], th->stk[q].n_sub);
        th->stk[q].a_ok = 1;
    }
}

static inline void acc_a(Node *nd, int c, int p, int s) {
    for (int v = 0; v < 2; v++) {
        uint16_t f = (uint16_t)f_idx(v, c, p, s);
        acc_d(nd->acc[v], nd->acc[v], &f, 1, NULL, 0);
    }
}

/* damp eval by remaining 50-move clock (TT key ignores hm) */
static inline int sc_hm(int v, int hm) { return v * (200 - min_i(hm, 100)) / 200; }

/* raw NNUE eval for side to move (no 50-move scale yet) */
static int ev_ply(Thread *th, int ply) {
    ens_acc(th, ply);
    const Node *nd = &th->stk[ply];
    const int16_t *side[2] = {nd->acc[nd->h.stm], nd->acc[nd->h.stm ^ 1]};
    int64_t sum = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(QA);
    __m512i a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    const int16_t *p0 = side[0], *w0p = OUT_W;
    const int16_t *p1 = side[1], *w1p = OUT_W + HL;

    for (int i = 0; i < HL; i += 64) {
        __m512i v0 =
            _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const void *)(p0 + i)), zero), qa);
        __m512i v1 = _mm512_min_epi16(
            _mm512_max_epi16(_mm512_load_si512((const void *)(p0 + i + 32)), zero), qa);
        __m512i w0 = _mm512_load_si512((const void *)(w0p + i));
        __m512i w1 = _mm512_load_si512((const void *)(w0p + i + 32));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_mullo_epi16(v0, w0), v0));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_mullo_epi16(v1, w1), v1));

        __m512i u0 =
            _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512((const void *)(p1 + i)), zero), qa);
        __m512i u1 = _mm512_min_epi16(
            _mm512_max_epi16(_mm512_load_si512((const void *)(p1 + i + 32)), zero), qa);
        __m512i z0 = _mm512_load_si512((const void *)(w1p + i));
        __m512i z1 = _mm512_load_si512((const void *)(w1p + i + 32));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_mullo_epi16(u0, z0), u0));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_mullo_epi16(u1, z1), u1));
    }
    a0 = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
    __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(a0));
    __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(a0, 1));
    sum = _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(QA);

    for (int k = 0; k < 2; k++) {
        const int16_t *a = side[k], *w = OUT_W + k * HL;
        __m256i acc = zero;
        for (int i = 0; i < HL; i += 16) {
            __m256i v = _mm256_load_si256((const __m256i *)(a + i));
            __m256i ww = _mm256_load_si256((const __m256i *)(w + i));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_mullo_epi16(v, ww), v));
        }
        int32_t tmp[8];
        _mm256_storeu_si256((__m256i *)tmp, acc);
        for (int j = 0; j < 8; j++)
            sum += tmp[j];
    }
#else
    for (int k = 0; k < 2; k++) {
        const int16_t *a = side[k], *w = OUT_W + k * HL;
        for (int i = 0; i < HL; i++) {
            int v = cl_i(a[i], 0, QA);
            sum += (int64_t)(v * w[i]) * v;
        }
    }
#endif

    int64_t out = (sum / QA + OUT_B) * SCALE / ((int64_t)QA * QB);
    return cl_i((int)out, -EVAL_MAX, EVAL_MAX);
}

static Bb sld_a(int sq, Bb occ, int k) {
    Bb m = LINE_MSK[k][sq];
    Bb f = occ & m;
    Bb r = __builtin_bswap64(f);
    f -= BIT(sq);
    r -= __builtin_bswap64(BIT(sq));
    f ^= __builtin_bswap64(r);
    return f & m;
}

static Bb rk_sl(int sq, Bb occ) {
    return sld_a(sq, occ, 0) | ((Bb)RANK_TAB[sq & 7][(occ >> ((sq & 56) + 1)) & 63] << (sq & 56));
}

static Bb bs_sl(int sq, Bb occ) { return sld_a(sq, occ, 1) | sld_a(sq, occ, 2); }

#ifdef USE_PEXT
static Bb B_MSK[64], R_MSK[64], B_ATK[64][512], R_ATK[64][4096];

static void init_px(void) {
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        Bb bm = 0, rm = 0;
        for (int t = 0; t < 64; t++) {
            int tf = t & 7, tr = t >> 3;
            if (t == s)
                continue;
            if ((tf - tr == f - r || tf + tr == f + r) && tf > 0 && tf < 7 && tr > 0 && tr < 7)
                bm |= BIT(t);
            if (tf == f && tr > 0 && tr < 7)
                rm |= BIT(t);
            if (tr == r && tf > 0 && tf < 7)
                rm |= BIT(t);
        }
        B_MSK[s] = bm;
        R_MSK[s] = rm;

        Bb sub = 0;
        do {
            B_ATK[s][_pext_u64(sub, bm)] = bs_sl(s, sub);
            sub = (sub - bm) & bm;
        } while (sub);

        sub = 0;
        do {
            R_ATK[s][_pext_u64(sub, rm)] = rk_sl(s, sub);
            sub = (sub - rm) & rm;
        } while (sub);
    }
}

static inline Bb bs_a(int sq, Bb occ) { return B_ATK[sq][_pext_u64(occ, B_MSK[sq])]; }
static inline Bb rk_a(int sq, Bb occ) { return R_ATK[sq][_pext_u64(occ, R_MSK[sq])]; }
#else
#define bs_a bs_sl
#define rk_a rk_sl
#endif

static inline Bb a_to(const Head *h, int sq, Bb occ) {
    return (N_ATK[sq] & h->pt[N]) | (K_ATK[sq] & h->pt[K]) |
           (P_ATK[BLACK][sq] & h->pt[P] & h->occ[WHITE]) |
           (P_ATK[WHITE][sq] & h->pt[P] & h->occ[BLACK]) | (bs_a(sq, occ) & (h->pt[B] | h->pt[Q])) |
           (rk_a(sq, occ) & (h->pt[R] | h->pt[Q]));
}

static inline int is_at(const Head *h, int sq, int by) {
    Bb occ = h->occ[0] | h->occ[1];
    Bb m = h->occ[by];
    return (N_ATK[sq] & h->pt[N] & m) || (K_ATK[sq] & h->pt[K] & m) ||
           (P_ATK[by ^ 1][sq] & h->pt[P] & m) || (bs_a(sq, occ) & (h->pt[B] | h->pt[Q]) & m) ||
           (rk_a(sq, occ) & (h->pt[R] | h->pt[Q]) & m);
}

static inline int in_chk(const Head *h) {
    return is_at(h, LSB(h->pt[K] & h->occ[h->stm]), h->stm ^ 1);
}

static inline Bb pc_a(int pt, int from, Bb occ) {
    if (pt == N)
        return N_ATK[from];
    if (pt == B)
        return bs_a(from, occ);
    if (pt == R)
        return rk_a(from, occ);
    return bs_a(from, occ) | rk_a(from, occ);
}

static inline int can_cs(const Head *h, int ks) {
    int stm = h->stm, ntm = stm ^ 1, rank0 = stm * 56;
    int rt = (ks ? 1 : 2) << (stm * 2);
    Bb btw = (ks ? 0x60ULL : 0x0EULL) << rank0;
    Bb occ = h->occ[0] | h->occ[1];
    return (h->cs & rt) && !(occ & btw) && !is_at(h, 4 + rank0, ntm) &&
           !is_at(h, (ks ? 5 : 3) + rank0, ntm);
}

/* true if any legal en-passant capture exists on this ep square */
static int ep_leg(const Head *h, int ep) {
    int us = h->stm, them = us ^ 1, vic = ep ^ 8;
    if (h->sq[ep] != EMPTY || !(h->pt[P] & h->occ[them] & BIT(vic)))
        return 0;
    int ksq = LSB(h->pt[K] & h->occ[us]);
    Bb pawns = P_ATK[them][ep] & h->pt[P] & h->occ[us];
    while (pawns) {
        int f = LSB(pawns);
        pawns &= pawns - 1;
        Bb occ = ((h->occ[0] | h->occ[1]) ^ BIT(f) ^ BIT(vic)) | BIT(ep);
        if (!(a_to(h, ksq, occ) & h->occ[them] & ~BIT(vic)))
            return 1;
    }
    return 0;
}

static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void init_tbl(void) {
    uint64_t seed = ZOBRIST_SEED;
    for (int c = 0; c < 2; c++) {
        for (int p = 0; p < 6; p++) {
            for (int i = 0; i < 64; i++) {
                Z_PC[c][p][i] = xs64(&seed);
                if (p != P)
                    Z_NP[c][p - 1][i] = xs64(&seed);
            }
        }
        for (int i = 0; i < 64; i++)
            Z_PAWN[c][i] = xs64(&seed);
    }
    for (int i = 1; i < 64; i++)
        Z_EP[i] = xs64(&seed);
    for (int i = 1; i < 16; i++)
        Z_CS[i] = xs64(&seed);
    Z_STM = xs64(&seed);

    static const int kn[8][2] = {{1, 2},  {2, 1},  {-1, 2},  {-2, 1},
                                 {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
    for (int i = 0; i < 64; i++) {
        int f = i & 7, r = i >> 3;
        for (int k = 0; k < 8; k++) {
            int rr = r + kn[k][0], ff = f + kn[k][1];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                N_ATK[i] |= BIT(rr * 8 + ff);
        }
        for (int j = -1; j <= 1; j++) {
            for (int k = -1; k <= 1; k++) {
                int rr = r + j, ff = f + k;
                if ((j || k) && rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                    K_ATK[i] |= BIT(rr * 8 + ff);
            }
        }
        for (int k = -1; k <= 1; k += 2) {
            if (f + k < 0 || f + k >= 8)
                continue;
            if (r < 7)
                P_ATK[WHITE][i] |= BIT((r + 1) * 8 + f + k);
            if (r > 0)
                P_ATK[BLACK][i] |= BIT((r - 1) * 8 + f + k);
        }
        for (int j = 0; j < 64; j++) {
            if (j == i)
                continue;
            int rr = j >> 3, ff = j & 7;
            if (ff == f)
                LINE_MSK[0][i] |= BIT(j);
            if (rr - ff == r - f)
                LINE_MSK[1][i] |= BIT(j);
            if (rr + ff == r + f)
                LINE_MSK[2][i] |= BIT(j);
        }
    }

    for (int f = 0; f < 8; f++) {
        for (int i = 0; i < 64; i++) {
            int o = i << 1, a = 0;
            for (int k = f + 1; k < 8; k++) {
                a |= 1 << k;
                if (o & (1 << k))
                    break;
            }
            for (int k = f - 1; k >= 0; k--) {
                a |= 1 << k;
                if (o & (1 << k))
                    break;
            }
            RANK_TAB[f][i] = (uint8_t)a;
        }
    }

    /* which castling rights a move from/to this square clears */
    memset(CS_MSK, 15, 64);
    CS_MSK[0] = 13;
    CS_MSK[7] = 14;
    CS_MSK[4] = 12;
    CS_MSK[56] = 7;
    CS_MSK[63] = 11;
    CS_MSK[60] = 3;

    for (int i = 1; i < 64; i++)
        for (int j = 1; j < 64; j++)
            LMR_TAB[i][j] = (int)(0.75 + log(i) * log(j) / 2.15);

#ifdef USE_PEXT
    init_px();
#endif
}

static inline void put_hd(Head *h, int c, int p, int s) {
    h->pt[p] |= BIT(s);
    h->occ[c] |= BIT(s);
    h->sq[s] = (uint8_t)p;
    h->key ^= Z_PC[c][p][s];
    if (p == P) {
        h->pk ^= Z_PAWN[c][s];
    } else {
        h->npk[c] ^= Z_NP[c][p - 1][s];
        if (p != K)
            h->npm[c] += PVAL[p];
    }
}

static inline void del_hd(Head *h, int c, int p, int s) {
    h->pt[p] &= ~BIT(s);
    h->occ[c] &= ~BIT(s);
    h->sq[s] = EMPTY;
    h->key ^= Z_PC[c][p][s];
    if (p == P) {
        h->pk ^= Z_PAWN[c][s];
    } else {
        h->npk[c] ^= Z_NP[c][p - 1][s];
        if (p != K)
            h->npm[c] -= PVAL[p];
    }
}

static inline void put_pc(Node *nd, int *n_add, int c, int p, int s) {
    put_hd(&nd->h, c, p, s);
    nd->add[0][*n_add] = (uint16_t)f_idx(0, c, p, s);
    nd->add[1][*n_add] = (uint16_t)f_idx(1, c, p, s);
    (*n_add)++;
}

static inline void del_pc(Node *nd, int *n_sub, int c, int p, int s) {
    del_hd(&nd->h, c, p, s);
    nd->sub[0][*n_sub] = (uint16_t)f_idx(0, c, p, s);
    nd->sub[1][*n_sub] = (uint16_t)f_idx(1, c, p, s);
    (*n_sub)++;
}

static inline int mk_mv(const Node *par, Node *child, Move mv) {
    int n_add = 0, n_sub = 0;
    Head *h = &child->h;
    *h = par->h;

    int f = FROM(mv), t = TO(mv), pr = PROMO(mv);
    int stm = h->stm, ntm = stm ^ 1;
    int pt = h->sq[f], cap = h->sq[t], oep = h->ep, nep = 0;

    h->key ^= Z_EP[oep] ^ Z_CS[h->cs];
    h->ep = 0;
    h->hm++;
    h->pfn++;

    if (cap < EMPTY) {
        del_pc(child, &n_sub, ntm, cap, t);
        h->hm = 0;
    }

    del_pc(child, &n_sub, stm, pt, f);
    if (pt == P) {
        h->hm = 0;
        if (oep && t == oep)
            del_pc(child, &n_sub, ntm, P, t ^ 8);
        else if (t - f == 16 || f - t == 16)
            nep = (f + t) >> 1;
    }
    put_pc(child, &n_add, stm, pr ? pr : pt, t);

    if (pt == K && (t - f == 2 || f - t == 2)) {
        del_pc(child, &n_sub, stm, R, t > f ? t + 1 : t - 2);
        put_pc(child, &n_add, stm, R, t > f ? t - 1 : t + 1);
    }

    h->cs &= CS_MSK[f] & CS_MSK[t];
    h->key ^= Z_CS[h->cs] ^ Z_STM;
    h->stm = ntm;

    if (is_at(h, LSB(h->pt[K] & h->occ[stm]), ntm))
        return 0;

    if (nep && ep_leg(h, nep)) {
        h->ep = nep;
        h->key ^= Z_EP[nep];
    }

    child->n_add = n_add;
    child->n_sub = n_sub;
    child->a_ok = 0;
    return 1;
}

static const char START_FEN[] = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static int fld_end(char c) { return c == ' ' || !c; }

/* FEN fields after board may be missing, but any present field must be valid */
static int set_fen(Node *out, const char *s) {
    static const char *rights = "KQkq";
    Node tmp;
    memset(&tmp, 0, sizeof(tmp));
    memset(tmp.h.sq, EMPTY, 64);
    memcpy(tmp.acc[0], FT_B, sizeof(tmp.acc[0]));
    memcpy(tmp.acc[1], FT_B, sizeof(tmp.acc[1]));
    Head *h = &tmp.h;

    int r = 7, f = 0;
    for (; !fld_end(*s); s++) {
        if (*s == '/') {
            if (f != 8 || r == 0)
                return 0;
            r--;
            f = 0;
            continue;
        }
        if (*s >= '1' && *s <= '8') {
            f += *s - '0';
            if (f > 8)
                return 0;
            continue;
        }
        const char *pp = strchr(PIECES, *s | 32);
        if (!pp || f > 7)
            return 0;
        int c = *s < 'a' ? WHITE : BLACK;
        int p = (int)(pp - PIECES);
        put_hd(h, c, p, r * 8 + f);
        acc_a(&tmp, c, p, r * 8 + f);
        f++;
    }
    if (r != 0 || f != 8)
        return 0;

    s += strspn(s, " ");
    if (*s) {
        if ((*s != 'w' && *s != 'b') || !fld_end(s[1]))
            return 0;
        h->stm = (*s++ == 'b');
    }

    s += strspn(s, " ");
    if (*s == '-') {
        if (!fld_end(*++s))
            return 0;
    } else {
        for (; !fld_end(*s); s++) {
            const char *cr = strchr(rights, *s);
            if (!cr)
                return 0;
            h->cs |= 1 << (cr - rights);
        }
    }

    int ep = 0;
    s += strspn(s, " ");
    if (*s == '-') {
        if (!fld_end(*++s))
            return 0;
    } else if (*s) {
        if (s[0] < 'a' || s[0] > 'h' || (s[1] != '3' && s[1] != '6') || !fld_end(s[2]))
            return 0;
        ep = (s[1] - '1') * 8 + (s[0] - 'a');
        s += 2;
    }

    for (int i = 0; i < 2; i++) {
        s += strspn(s, " ");
        size_t len = strspn(s, "0123456789");
        if (!fld_end(s[len]))
            return 0;
        if (i == 0 && len)
            h->hm = cl_i(strtoll(s, NULL, 10), 0, 1000);
        s += len;
    }
    if (s[strspn(s, " ")])
        return 0;

    if (POP(h->pt[K] & h->occ[WHITE]) != 1 || POP(h->pt[K] & h->occ[BLACK]) != 1 ||
        (h->pt[P] & 0xFF000000000000FFULL) || is_at(h, LSB(h->pt[K] & h->occ[h->stm ^ 1]), h->stm))
        return 0;

    for (int c = 0; c < 2; c++) {
        /* max 16 pieces; extras beyond starting set must replace pawns */
        Bb own = h->occ[c];
        int pawns = POP(h->pt[P] & own), extra = 0;
        for (int p = N; p <= Q; p++)
            extra += cl_i(POP(h->pt[p] & own) - (p == Q ? 1 : 2), 0, 64);
        if (POP(own) > 16 || pawns + extra > 8)
            return 0;

        int rank0 = c * 56;
        Bb rk = h->pt[R] & own;
        if (!(h->pt[K] & own & BIT(4 + rank0)))
            h->cs &= ~(3 << (c * 2));
        if (!(rk & BIT(7 + rank0)))
            h->cs &= ~(1 << (c * 2));
        if (!(rk & BIT(rank0)))
            h->cs &= ~(2 << (c * 2));
    }
    if (ep && (ep >> 3) == (h->stm ? 2 : 5) && ep_leg(h, ep))
        h->ep = ep;

    h->key ^= Z_CS[h->cs] ^ Z_EP[h->ep] ^ (h->stm ? Z_STM : 0);
    tmp.a_ok = 1;
    *out = tmp;
    return 1;
}

/* Q-promo is noisy; underpromos are quiet */
static inline int add_pr(Move *list, int n, int mode, int f, int t) {
    if (mode != GEN_QUIET)
        list[n++] = MK_MV(f, t, Q);
    if (mode != GEN_NOISY) {
        list[n++] = MK_MV(f, t, N);
        list[n++] = MK_MV(f, t, B);
        list[n++] = MK_MV(f, t, R);
    }
    return n;
}

static int gen_p(const Head *h, Move *list, int mode) {
    int n = 0;
    int stm = h->stm, ntm = stm ^ 1;
    Bb occ = h->occ[0] | h->occ[1], op = h->occ[ntm];
    Bb pawns = h->pt[P] & h->occ[stm];
    int up = stm ? -8 : 8;

    while (pawns) {
        int f = LSB(pawns);
        pawns &= pawns - 1;
        int r = f >> 3;
        int p7 = stm ? (r == 1) : (r == 6);
        int on_start = stm ? (r == 6) : (r == 1);
        int t = f + up;

        if (!(occ & BIT(t))) {
            if (p7) {
                n = add_pr(list, n, mode, f, t);
            } else if (mode != GEN_NOISY) {
                list[n++] = MK_MV(f, t, 0);
                if (on_start && !(occ & BIT(t + up)))
                    list[n++] = MK_MV(f, t + up, 0);
            }
        }

        Bb caps = P_ATK[stm][f] & (op | (h->ep ? BIT(h->ep) : 0));
        while (caps) {
            t = LSB(caps);
            caps &= caps - 1;
            if (p7)
                n = add_pr(list, n, mode, f, t);
            else if (mode != GEN_QUIET)
                list[n++] = MK_MV(f, t, 0);
        }
    }
    return n;
}

static int gen_mv(const Head *h, Move *list, int mode) {
    int n = gen_p(h, list, mode);
    int stm = h->stm, ntm = stm ^ 1;
    Bb occ = h->occ[0] | h->occ[1], mi = h->occ[stm], op = h->occ[ntm];
    Bb tg = mode == GEN_NOISY ? op : (mode == GEN_QUIET ? ~occ : ~mi);

    for (int pt = N; pt <= Q; pt++) {
        Bb x = h->pt[pt] & mi;
        while (x) {
            int f = LSB(x);
            x &= x - 1;
            Bb atk = pc_a(pt, f, occ) & tg;
            while (atk) {
                int t = LSB(atk);
                atk &= atk - 1;
                list[n++] = MK_MV(f, t, 0);
            }
        }
    }

    int ksq = LSB(h->pt[K] & mi);
    Bb ka = K_ATK[ksq] & tg;
    while (ka) {
        int t = LSB(ka);
        ka &= ka - 1;
        list[n++] = MK_MV(ksq, t, 0);
    }

    if (mode != GEN_NOISY) {
        int rank0 = stm * 56;
        if (can_cs(h, 1))
            list[n++] = MK_MV(4 + rank0, 6 + rank0, 0);
        if (can_cs(h, 0))
            list[n++] = MK_MV(4 + rank0, 2 + rank0, 0);
    }
    return n;
}

static int cnt_leg(const Node *par, Move *first) {
    Move list[MAX_MOVES];
    Node child;
    int n = gen_mv(&par->h, list, GEN_ALL), leg = 0;
    if (first)
        *first = 0;
    for (int i = 0; i < n; i++) {
        if (!mk_mv(par, &child, list[i]))
            continue;
        if (first && !leg)
            *first = list[i];
        leg++;
    }
    return leg;
}

static void m_str(Move mv, char *s) {
    if (!mv) {
        memcpy(s, "0000", 5);
        return;
    }
    s[0] = (char)('a' + (FROM(mv) & 7));
    s[1] = (char)('1' + (FROM(mv) >> 3));
    s[2] = (char)('a' + (TO(mv) & 7));
    s[3] = (char)('1' + (TO(mv) >> 3));
    s[4] = PROMO(mv) ? PROMOS[PROMO(mv)] : 0;
    s[5] = 0;
}

static Move find_mv(const Node *par, Node *child, const char *str) {
    Move list[MAX_MOVES];
    int n = gen_mv(&par->h, list, GEN_ALL);
    for (int i = 0; i < n; i++) {
        char ms[8];
        m_str(list[i], ms);
        if (!strcmp(ms, str))
            return mk_mv(par, child, list[i]) ? list[i] : 0;
    }
    return 0;
}

static uint64_t pft(const Node *par, int d) {
    Move list[MAX_MOVES];
    Node child;
    uint64_t tot = 0;
    int n = gen_mv(&par->h, list, GEN_ALL);
    for (int i = 0; i < n && !ALOAD(stp); i++)
        if (mk_mv(par, &child, list[i]))
            tot += d <= 1 ? 1 : pft(&child, d - 1);
    return tot;
}

/* SEE: expected material gain of the capture sequence on the target square */
static int see(const Head *h, Move mv) {
    int f = FROM(mv), t = TO(mv), pr = PROMO(mv);
    int pt = h->sq[f], stm = h->stm;
    int gain[34], d = 0;
    Bb occ = h->occ[0] | h->occ[1], fb = BIT(f);

    gain[0] = PVAL[h->sq[t]];
    if (pt == P && h->ep && t == h->ep) {
        gain[0] = PVAL[P];
        occ ^= BIT(t ^ 8);
    }
    if (pr) {
        gain[0] += PVAL[pr] - PVAL[P];
        pt = pr;
    }

    while (1) {
        if (++d >= 33)
            break;
        gain[d] = PVAL[pt] - gain[d - 1];
        if (gain[d - 1] > 0 && gain[d] < 0)
            break;

        occ ^= fb;
        stm ^= 1;
        Bb s = a_to(h, t, occ) & occ & h->occ[stm];
        if (!s)
            break;

        pt = P;
        while (!(s & h->pt[pt]))
            pt++;
        fb = s & h->pt[pt];
        fb &= -fb;
    }

    while (--d)
        if (-gain[d] < gain[d - 1])
            gain[d - 1] = -gain[d];
    return gain[0];
}

static int64_t n_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000LL + (int64_t)(t.tv_nsec / 1000000L);
}

static int64_t tot_nod(void) {
    int64_t tot = 0;
    for (int t = 0; t < opt_th; t++)
        tot += ALOAD(ths[t]->nod);
    return tot;
}

static void chk_tm(void) {
    if (AL_ACQ(pnd_f))
        return;
    if (n_ms() - ALOAD(clk_ms) >= hard_ms)
        ASTORE(stp, 1);
}

static inline void cnt_nod(Thread *th) {
    th->lnod++;
    if (!(th->lnod & 255))
        ASTORE(th->nod, th->lnod);

    int64_t nlim = nod_lim;
    if (nlim && th->tid == 0) {
        if (opt_th == 1) {
            if (th->lnod >= nlim)
                ASTORE(stp, 1);
        } else if (!(th->lnod & 255) && tot_nod() >= nlim) {
            ASTORE(stp, 1);
        }
    }
    if (!(th->lnod & 2047))
        chk_tm();
}

static inline int is_cp(const Head *h, Move mv) {
    return h->sq[TO(mv)] < EMPTY || (h->sq[FROM(mv)] == P && h->ep && TO(mv) == h->ep);
}

/* victim piece (ep lands on empty, so treat as pawn) */
static inline int vic_pt(const Head *h, int to) { return h->sq[to] < EMPTY ? h->sq[to] : P; }

static inline int pl_mv(const Head *h, Move mv) {
    if (!mv)
        return 0;
    int f = FROM(mv), t = TO(mv), pr = PROMO(mv);
    int stm = h->stm, ntm = stm ^ 1, pt = h->sq[f];

    if (pt == EMPTY || !(h->occ[stm] & BIT(f)) || (h->occ[stm] & BIT(t)))
        return 0;
    if (pr && (pt != P || pr < N || pr > Q))
        return 0;

    Bb occ = h->occ[0] | h->occ[1];
    if (pt == P) {
        int r = f >> 3, up = stm ? -8 : 8;
        int p7 = stm ? (r == 1) : (r == 6);
        if (p7 != (pr != 0))
            return 0;
        if (t == f + up && !(occ & BIT(t)))
            return 1;
        if (t == f + 2 * up && (stm ? (r == 6) : (r == 1)) && !(occ & (BIT(f + up) | BIT(t))))
            return 1;
        return (P_ATK[stm][f] & BIT(t)) && ((h->occ[ntm] & BIT(t)) || (h->ep && t == h->ep));
    }

    if (pt != K)
        return (pc_a(pt, f, occ) & BIT(t)) != 0;
    if (K_ATK[f] & BIT(t))
        return 1;

    int rank0 = stm * 56;
    if (f != 4 + rank0)
        return 0;
    if (t == 6 + rank0)
        return can_cs(h, 1);
    if (t == 2 + rank0)
        return can_cs(h, 0);
    return 0;
}

/* five corr-hist buckets for this position; last is null after null-move/root */
static inline void corr_at(Thread *th, const Head *h, int ply, int16_t *c[5]) {
    int stm = h->stm;
    c[0] = &th->cp_p[stm][h->pk & 16383];
    c[1] = &th->cp_np[stm][0][h->npk[0] & 16383];
    c[2] = &th->cp_np[stm][1][h->npk[1] & 16383];
    c[3] = &th->cp_m[stm][(h->npm[stm] >> 8) & 63][(h->npm[stm ^ 1] >> 8) & 63];
    c[4] = NULL;
    if (ply >= 1 && th->ply_mv[ply - 1][0] < EMPTY)
        c[4] = &th->cp_c[stm][th->ply_mv[ply - 1][0]][th->ply_mv[ply - 1][1]];
}

static inline int adj_ev(Thread *th, const Head *h, int raw, int ply) {
    int16_t *c[5];
    corr_at(th, h, ply, c);
    int sum = *c[0] * 2 + *c[1] + *c[2] + *c[3];
    if (c[4])
        sum += *c[4];
    return cl_i(sc_hm(raw, h->hm) + sum / 512, -ADJ_MAX, ADJ_MAX);
}

static inline void upd_h(int16_t *h, int g) {
    int v = *h;
    v += g - v * (g < 0 ? -g : g) / 16384;
    *h = (int16_t)v;
}

static inline void set_ply_mv(Thread *th, int ply, int pc, int to) {
    th->ply_mv[ply][0] = (uint8_t)pc;
    th->ply_mv[ply][1] = (uint8_t)to;
}

static inline Move *cm_at(Thread *th, int stm, int ply) {
    if (ply < 1 || th->ply_mv[ply - 1][0] >= EMPTY)
        return NULL;
    return &th->cm[stm][th->ply_mv[ply - 1][0]][th->ply_mv[ply - 1][1]];
}

/* cont-hist for (pt,to) after the move k plies ago (k=1/2/4) */
static inline int16_t *ch_at(Thread *th, int stm, int ply, int k, int pt, int to) {
    if (ply < k || th->ply_mv[ply - k][0] >= EMPTY)
        return NULL;
    int ppt = th->ply_mv[ply - k][0], psq = th->ply_mv[ply - k][1];
    int16_t(*tab)[6][64][6][64] = k == 1 ? th->c1 : (k == 2 ? th->c2 : th->c4);
    return &tab[stm][ppt][psq][pt][to];
}

/* combined history score (butterfly + pawn + cont); divisors weight them */
static int h_sum(Thread *th, const Head *h, int ply, int f, int t, int pawn_div, int cont_div) {
    int stm = h->stm, pt = h->sq[f];
    int s = th->hist[stm][f][t] + th->ph[stm][h->pk & 511][pt][t] / pawn_div;
    for (int k = 1; k <= 4; k *= 2) {
        const int16_t *e = ch_at(th, stm, ply, k, pt, t);
        if (e)
            s += *e / (k == 4 ? 2 * cont_div : cont_div);
    }
    return s;
}

static void sc_mv(Thread *th, const Head *h, MP *mp) {
    int ply = mp->ply;
    int sv_see = mp->cur_gen == GEN_NOISY;
    const Move *cm = cm_at(th, h->stm, ply);

    for (int i = 0; i < mp->cnt; i++) {
        Move mv = mp->list[i];
        int f = FROM(mv), t = TO(mv), pt = h->sq[f], pr = PROMO(mv);
        if (sv_see)
            mp->see[i] = NONE;

        if (pr && pr != Q) {
            mp->sc[i] = -3000000;
        } else if (is_cp(h, mv)) {
            int vv = PVAL[vic_pt(h, t)];
            int ex = pr == Q || vv < PVAL[pt];
            int sv = ex ? see(h, mv) : vv - PVAL[pt];
            if (sv_see && ex)
                mp->see[i] = (int16_t)sv;
            int s = (sv >= 0 ? 2000000 : -1000000) + vv * 32 - pt;
            s += th->caph[pt][t][vic_pt(h, t)];
            if (pr == Q)
                s += 200000;
            mp->sc[i] = s;
        } else if (pr) {
            mp->sc[i] = 2100000;
        } else if (mv == th->kill[ply][0]) {
            mp->sc[i] = 1500000;
        } else if (mv == th->kill[ply][1]) {
            mp->sc[i] = 1400000;
        } else if (cm && mv == *cm) {
            mp->sc[i] = 1300000;
        } else {
            mp->sc[i] = h_sum(th, h, ply, f, t, 2, 1);
        }
    }
}

static inline void mp_pick(MP *mp, int i, int u_see) {
    int j = i;
    for (int k = i + 1; k < mp->cnt; k++)
        if (mp->sc[k] > mp->sc[j])
            j = k;
    Move tm = mp->list[j];
    mp->list[j] = mp->list[i];
    mp->list[i] = tm;
    int ts = mp->sc[j];
    mp->sc[j] = mp->sc[i];
    mp->sc[i] = ts;
    if (u_see) {
        int16_t sv = mp->see[j];
        mp->see[j] = mp->see[i];
        mp->see[i] = sv;
    }
}

static inline void mp_init(MP *mp, Move tt_m, Move excl, int ply, int last_gen) {
    mp->tt_m = tt_m;
    mp->excl = excl;
    mp->tt_done = 0;
    mp->next_gen = GEN_NOISY;
    mp->last_gen = last_gen;
    mp->cnt = 0;
    mp->idx = 0;
    mp->n_bad = 0;
    mp->bad_idx = 0;
    mp->ply = ply;
}

static Move mp_next(MP *mp, Thread *th, const Head *h, int *sc_out, int16_t *see_out) {
    while (1) {
        if (!mp->tt_done) {
            mp->tt_done = 1;
            if (!mp->tt_m || mp->tt_m == mp->excl)
                continue;
            *sc_out = 100000000;
            if (see_out)
                *see_out = NONE;
            return mp->tt_m;
        }

        if (mp->idx >= mp->cnt) {
            if (mp->next_gen > mp->last_gen) {
                if (mp->bad_idx >= mp->n_bad)
                    return 0;
                int b = mp->bad_idx++;
                *sc_out = mp->b_sc[b];
                if (see_out)
                    *see_out = mp->b_se[b];
                return mp->bad[b];
            }
            mp->cur_gen = mp->next_gen++;
            mp->cnt = gen_mv(h, mp->list, mp->cur_gen);
            sc_mv(th, h, mp);
            mp->idx = 0;
            continue;
        }

        int cap = (mp->cur_gen == GEN_NOISY);
        mp_pick(mp, mp->idx, cap);
        int i = mp->idx++;
        Move mv = mp->list[i];
        if (mv == mp->tt_m || mv == mp->excl)
            continue;
        int16_t sv = cap ? mp->see[i] : (int16_t)NONE;
        if (cap && mp->sc[i] < 0 && mp->n_bad < MAX_BAD) {
            mp->bad[mp->n_bad] = mv;
            mp->b_sc[mp->n_bad] = mp->sc[i];
            mp->b_se[mp->n_bad] = sv;
            mp->n_bad++;
            continue;
        }
        *sc_out = mp->sc[i];
        if (see_out)
            *see_out = sv;
        return mv;
    }
}

static inline TTEntry *tt_bk(uint64_t key) { return &tt[key & tt_mask & ~3ULL]; }
static void tt_cl(void) { memset(tt, 0, (tt_mask + 1) * sizeof(TTEntry)); }

static inline int to_t(int sc, int ply) {
    if (sc > MATE_BND)
        return sc + ply;
    if (sc < -MATE_BND)
        return sc - ply;
    return sc;
}

static inline int fm_t(int sc, int ply) {
    if (sc > MATE_BND)
        return sc - ply;
    if (sc < -MATE_BND)
        return sc + ply;
    return sc;
}

static inline int tt_cuts(const TTInfo *t, int a, int b) {
    return t->flg == TT_EXACT || (t->flg == TT_BETA && t->sc >= b) ||
           (t->flg == TT_ALPHA && t->sc <= a);
}

static inline int bnd_of(int best, int oa, int b) {
    return best >= b ? TT_BETA : (best > oa ? TT_EXACT : TT_ALPHA);
}

/* lock-free TT: key stored as key^data so a torn read fails the check */
static inline int tt_probe(const Head *h, uint64_t key, int ply, TTInfo *ti) {
    TTEntry *bkt = tt_bk(key);
    for (int i = 0; i < 4; i++) {
        uint64_t k = AL_ACQ(bkt[i].k);
        uint64_t d = ALOAD(bkt[i].d);
        if ((k ^ d) != key)
            continue;
        upk_te(d, ti);
        if (!pl_mv(h, ti->mv))
            ti->mv = 0;
        ti->sc = fm_t(ti->sc, ply);
        return 1;
    }
    return 0;
}

static inline void tt_store(uint64_t key, TTInfo ti, int ply) {
    ti.sc = to_t(ti.sc, ply);
    ti.age = tt_age;
    TTEntry *bkt = tt_bk(key);
    int rep = 0, bval = 1000000;

    for (int i = 0; i < 4; i++) {
        uint64_t k = AL_ACQ(bkt[i].k);
        uint64_t d = ALOAD(bkt[i].d);
        if ((k ^ d) == key) {
            TTInfo old;
            upk_te(d, &old);
            if (!ti.mv)
                ti.mv = old.mv;
            if (ti.ev == NONE)
                ti.ev = old.ev;
            if (ti.flg != TT_EXACT && ti.dep + 2 < old.dep && old.age == ti.age)
                return;
            rep = i;
            break;
        }
        if (k == 0 && d == 0) {
            rep = i;
            break;
        }
        TTInfo cur;
        upk_te(d, &cur);
        int val = cur.dep - 4 * ((ti.age - cur.age) & TT_AMASK);
        if (val < bval) {
            bval = val;
            rep = i;
        }
    }

    uint64_t data = pk_te(&ti);
    ASTORE(bkt[rep].d, data);
    AS_REL(bkt[rep].k, key ^ data);
}

static int tt_full(void) {
    int used = 0, age = tt_age;
    const int lim = 4000; /* sample size; smallest TT is 64k entries */
    for (int i = 0; i < lim; i++) {
        uint64_t d = ALOAD(tt[i].d);
        if (d && (int)((d >> 58) & TT_AMASK) == age)
            used++;
    }
    return (int)((int64_t)used * 1000 / lim);
}

static void upd_qh(Thread *th, const Head *h, int ply, Move mv, int g) {
    int stm = h->stm;
    int f = FROM(mv), t = TO(mv), pc = h->sq[f];
    upd_h(&th->hist[stm][f][t], g);
    upd_h(&th->ph[stm][h->pk & 511][pc][t], g);
    for (int k = 1; k <= 4; k *= 2) {
        int16_t *e = ch_at(th, stm, ply, k, pc, t);
        if (e)
            upd_h(e, g);
    }
}

static void upd_cr(Thread *th, const Head *h, int ply, int d, int diff) {
    diff = cl_i(diff, -300, 300);
    int g = diff * min_i(d + 1, 16);
    int16_t *c[5];
    corr_at(th, h, ply, c);
    for (int i = 0; i < 5; i++)
        if (c[i])
            upd_h(c[i], g);
}

static int rt_skip(const Thread *th, Move mv) {
    for (int i = 0; i < th->n_excl; i++)
        if (th->rt_excl[i] == mv)
            return 1;
    for (int i = 0; i < sm_n; i++)
        if (sm_list[i] == mv)
            return 0;
    return sm_on;
}

static int rule_drw(const Node *nd) {
    const Head *h = &nd->h;
    if (h->hm >= 100 && (!in_chk(h) || cnt_leg(nd, NULL)))
        return 1;
    return !(h->pt[P] | h->pt[R] | h->pt[Q]) && POP(h->pt[N] | h->pt[B]) < 2;
}

static int is_drw(const Thread *th, const Node *nd, int ply) {
    const Head *h = &nd->h;
    if (rule_drw(nd))
        return 1;
    int back = h->hm < h->pfn ? h->hm : h->pfn;
    int cur = ply + th->r0, seen = 0;
    for (int i = cur - 4; i >= 0 && i >= cur - back; i -= 2)
        if (th->hk[i] == h->key && (i >= th->r0 || ++seen >= 2))
            return 1;
    return 0;
}

static int qs(Thread *th, int ply, int a, int b) {
    Node *nd = &th->stk[ply];
    Head *h = &nd->h;

    if (ply > th->sd)
        th->sd = ply;
    cnt_nod(th);
    if (ALOAD(stp))
        return 0;
    if (rule_drw(nd))
        return 0;
    if (ply >= MAX_PLY - 1)
        return adj_ev(th, h, ev_ply(th, ply), ply);

    TTInfo tti = {0};
    int hit = tt_probe(h, h->key, ply, &tti);

    int chk = in_chk(h);
    int best = -INF, spat = 0;
    int raw = hit ? tti.ev : NONE;

    if (hit && !chk && b - a <= 1 && tt_cuts(&tti, a, b))
        return tti.sc;

    if (!chk) {
        if (raw == NONE)
            raw = ev_ply(th, ply);
        best = spat = adj_ev(th, h, raw, ply);
        if (hit && abs(tti.sc) < MATE_BND && tt_cuts(&tti, best, best))
            best = tti.sc;
        if (best >= b)
            return best;
        if (best > a)
            a = best;
        if (tti.mv && !is_cp(h, tti.mv) && PROMO(tti.mv) != Q)
            tti.mv = 0;
    }

    MP mp;
    mp_init(&mp, tti.mv, 0, ply, chk ? GEN_QUIET : GEN_NOISY);

    int leg = 0, m_sc = 0;
    Move mv, bmv = 0;
    while ((mv = mp_next(&mp, th, h, &m_sc, NULL)) != 0) {
        if (!chk) {
            if (m_sc < 0)
                continue;
            int cv = PVAL[vic_pt(h, TO(mv))];
            if (!PROMO(mv) && spat + cv + 200 < a)
                continue;
        }
        set_ply_mv(th, ply, h->sq[FROM(mv)], TO(mv));
        if (!mk_mv(nd, &th->stk[ply + 1], mv))
            continue;

        __builtin_prefetch(tt_bk(th->stk[ply + 1].h.key));
        leg++;
        int s = -qs(th, ply + 1, -b, -a);
        if (ALOAD(stp))
            return 0;
        if (s <= best)
            continue;

        best = s;
        bmv = mv;
        if (s > a) {
            a = s;
            if (a >= b)
                break;
        }
    }

    if (chk && !leg)
        return -MATE + ply;
    if (!chk) {
        TTInfo ent = {.sc = best,
                      .ev = raw,
                      .mv = bmv,
                      .dep = 0,
                      .flg = best >= b ? TT_BETA : TT_ALPHA,
                      .pv = tti.pv};
        tt_store(h->key, ent, ply);
    }
    return best;
}

/* singular search when excl != 0 (search same position without that move) */
static int srch(Thread *th, int ply, int d, int a, int b, int nmp, int cut, Move excl) {
    int pv_f = b - a > 1;
    int oa = a;
    Node *nd = &th->stk[ply];
    Head *h = &nd->h;

    if (pv_f)
        th->pv_l[ply] = ply;
    if (ply > th->sd)
        th->sd = ply;

    if (ply) {
        if (is_drw(th, nd, ply))
            return 0;
        if (a < -MATE + ply)
            a = -MATE + ply;
        if (b > MATE - ply - 1)
            b = MATE - ply - 1;
        if (a >= b)
            return a;
    }
    th->hk[th->r0 + ply] = h->key;
    th->dbl_ext[ply] = ply ? th->dbl_ext[ply - 1] : 0;

    int chk = in_chk(h);
    if (chk)
        d++;
    if (d <= 0)
        return qs(th, ply, a, b);
    if (ply >= MAX_PLY - 1)
        return adj_ev(th, h, ev_ply(th, ply), ply);
    cnt_nod(th);
    if (ALOAD(stp))
        return 0;

    uint64_t tkey = excl ? h->key ^ EXCL_MULT * (uint64_t)excl : h->key;
    TTInfo tti = {0};
    int hit = tt_probe(h, tkey, ply, &tti);

    int ttpv = pv_f || (hit && tti.pv);
    if (hit && !pv_f && tti.dep >= d && tt_cuts(&tti, a, b))
        return tti.sc;

    int raw = hit ? tti.ev : NONE;
    int sev = -INF;
    if (!chk) {
        if (raw == NONE)
            raw = ev_ply(th, ply);
        sev = adj_ev(th, h, raw, ply);
    }
    th->ev[ply] = sev;
    int imp = ply >= 2 && !chk && th->ev[ply - 2] > -INF && sev > th->ev[ply - 2];

    if (!pv_f && !chk && ply) {
        if (!excl && d <= 8 && abs(b) < MATE_BND && sev - 70 * (d - imp) >= b)
            return sev;

        if (nmp && ply >= th->n_ply && d >= 3 && sev >= b && !excl &&
            (h->occ[h->stm] & ~(h->pt[P] | h->pt[K]))) {
            Node *nx = &th->stk[ply + 1];
            nx->h = *h;
            nx->h.key ^= Z_EP[h->ep] ^ Z_STM;
            nx->h.ep = 0;
            nx->h.stm ^= 1;
            nx->h.hm++;
            nx->h.pfn = 0;
            nx->n_add = nx->n_sub = nx->a_ok = 0;
            set_ply_mv(th, ply, EMPTY, 0);

            int r = 3 + d / 3 + cl_i((sev - b) / 200, 0, 3);
            int s = -srch(th, ply + 1, d - 1 - r, -b, -b + 1, 0, !cut, 0);
            if (ALOAD(stp))
                return 0;
            if (s >= b) {
                if (s > MATE_BND)
                    s = b;
                if (d < 12)
                    return s;

                int pnmp = th->n_ply, pext = th->dbl_ext[ply];
                th->n_ply = ply + (d - r) * 3 / 4;
                int vs = srch(th, ply, d - r, b - 1, b, 0, 0, 0);
                th->ev[ply] = sev;
                th->dbl_ext[ply] = pext;
                th->n_ply = pnmp;
                if (ALOAD(stp))
                    return 0;
                if (vs >= b)
                    return s;
            }
        }
    }

    if (!tti.mv && d >= 4 && (!pv_f || d >= 5))
        d--;

    MP mp;
    mp_init(&mp, tti.mv, excl, ply, GEN_QUIET);

    Move q[64], qc[64];
    int nq = 0, nqc = 0, played = 0;
    int best = -INF, m_sc = 0;
    int16_t m_see = NONE;
    Move mv, bmv = 0;
    Move *cm = cm_at(th, h->stm, ply);

    while ((mv = mp_next(&mp, th, h, &m_sc, &m_see)) != 0) {
        if (!ply && rt_skip(th, mv))
            continue;

        int f = FROM(mv), t = TO(mv), pr = PROMO(mv);
        int cap = is_cp(h, mv), qt = !cap && !pr;

        int prn = !pv_f && !chk && best > -MATE_BND && played > 0;
        if (prn) {
            if (qt && d <= 8 && played >= (3 + d * d) / (2 - imp))
                continue;
            if (qt && d <= 5 && h_sum(th, h, ply, f, t, 2, 1) < -2000 * d)
                continue;
            if (cap && !pr && d <= 6 && m_sc < 0 && m_see < -90 * d)
                continue;
        }

        int ext = 0;
        if (mv == tti.mv && ply && !excl && d >= 8 && tti.flg != TT_ALPHA && tti.dep >= d - 3 &&
            abs(tti.sc) < MATE_BND) {
            int sb = tti.sc - 3 * d;
            if (sb > -MATE_BND && sb < MATE_BND) {
                /* just verify the TT move is legal; the recursive call reuses
                   this ply and will overwrite the child node */
                if (!mk_mv(nd, &th->stk[ply + 1], mv))
                    continue;

                int se = srch(th, ply, (d - 1) >> 1, sb - 1, sb, 1, cut, tti.mv);
                th->ev[ply] = sev;
                if (ALOAD(stp))
                    return 0;

                if (se < sb) {
                    ext = 1;
                    if (!pv_f && se < sb - 20 && ply < 2 * th->rd && th->dbl_ext[ply] < 6) {
                        ext = 2;
                        th->dbl_ext[ply]++;
                    }
                } else if (sb >= b) {
                    return sb;
                } else if (tti.sc >= b) {
                    ext = -1;
                }
            }
        }

        if (!mk_mv(nd, &th->stk[ply + 1], mv))
            continue;
        __builtin_prefetch(tt_bk(th->stk[ply + 1].h.key));

        int gchk = in_chk(&th->stk[ply + 1].h);
        if (prn && !gchk && qt && d <= 6 && (sev + 120 + 90 * d <= a || see(h, mv) < -25 * d * d))
            continue;

        int64_t nod0 = th->lnod;
        played++;
        if (qt && nq < 64)
            q[nq++] = mv;
        if (cap && nqc < 64)
            qc[nqc++] = mv;
        set_ply_mv(th, ply, h->sq[f], t);
        if (pv_f)
            th->pv_l[ply + 1] = ply + 1;

        int r = 0;
        if (d >= 3 && played > 1 && (qt || (cap && m_sc < 0))) {
            r = LMR_TAB[d < 64 ? d : 63][played < 64 ? played : 63];
            if (!pv_f)
                r++;
            if (cut)
                r++;
            if (ttpv)
                r--;
            if (imp)
                r--;
            if (gchk || chk)
                r--;

            if (qt) {
                if (mv == th->kill[ply][0] || mv == th->kill[ply][1] || (cm && mv == *cm))
                    r--;
                r -= cl_i(h_sum(th, h, ply, f, t, 4, 2) / 6144, -2, 2);
            }
            r = cl_i(r, 0, d - 2);
        }

        int s;
        if (played == 1) {
            s = -srch(th, ply + 1, d - 1 + ext, -b, -a, 1, pv_f ? 0 : !cut, 0);
        } else {
            s = -srch(th, ply + 1, d - 1 - r, -a - 1, -a, 1, !cut, 0);
            int ndep = d - 1;
            if (s > a && r) {
                if (s > best + 40 + 10 * d)
                    ndep++;
                s = -srch(th, ply + 1, ndep, -a - 1, -a, 1, !cut, 0);
            }
            if (s > a && s < b)
                s = -srch(th, ply + 1, ndep, -b, -a, 1, 0, 0);
        }

        if (!ply)
            th->ntbl[f][t] += th->lnod - nod0;
        if (ALOAD(stp))
            return 0;

        if (s <= best)
            continue;
        best = s;
        bmv = mv;
        if (s <= a)
            continue;

        a = s;
        if (pv_f) {
            th->pv_t[ply][ply] = mv;
            for (int k = ply + 1; k < th->pv_l[ply + 1]; k++)
                th->pv_t[ply][k] = th->pv_t[ply + 1][k];
            th->pv_l[ply] = th->pv_l[ply + 1];
        }

        if (a >= b) {
            int bon = min_i(16 * d * d + 128 * d - 128, 2000);
            int mal = bon * 3 / 4;

            if (cap) {
                upd_h(&th->caph[h->sq[f]][t][vic_pt(h, t)], bon);
            } else if (!pr) {
                if (th->kill[ply][0] != mv) {
                    th->kill[ply][1] = th->kill[ply][0];
                    th->kill[ply][0] = mv;
                }
                if (cm)
                    *cm = mv;
                upd_qh(th, h, ply, mv, bon);
            }

            for (int i = 0; i < nq; i++)
                if (q[i] != mv)
                    upd_qh(th, h, ply, q[i], -mal);
            for (int i = 0; i < nqc; i++) {
                if (qc[i] == mv)
                    continue;
                int to = TO(qc[i]);
                upd_h(&th->caph[h->sq[FROM(qc[i])]][to][vic_pt(h, to)], -mal);
            }
            break;
        }
    }

    if (!played)
        return excl ? a : (chk ? -MATE + ply : 0);

    /* never store root searches that only looked at a subset of moves */
    if (ply || (th->n_excl == 0 && sm_n == 0)) {
        if (!excl && !chk && (!bmv || (!is_cp(h, bmv) && !PROMO(bmv))) && abs(best) < MATE_BND) {
            if (!((best >= b && best <= sev) || (best <= oa && best >= sev)))
                upd_cr(th, h, ply, d, best - sev);
        }
        TTInfo ent = {
            .sc = best, .ev = raw, .mv = bmv, .dep = d, .flg = bnd_of(best, oa, b), .pv = ttpv};
        tt_store(tkey, ent, ply);
    }
    return best;
}

static void set_hash(int mb) {
    uint64_t want = ((uint64_t)mb << 20) / sizeof(TTEntry);
    size_t n = 4;
    while (n <= want / 2 && n <= SIZE_MAX / (4 * sizeof(TTEntry)))
        n *= 2;
    free64(tt);
    size_t full = n;
    while (!(tt = alloc64(n * sizeof(TTEntry))) && n > (1u << 16))
        n /= 2;
    if (!tt) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    if (n < full)
        printf("info string not enough memory, hash is %zu MB\n", (n * sizeof(TTEntry)) >> 20);
    tt_mask = n - 1;
    tt_cl();
}

/* resize thread pool; may end up with fewer threads if OOM */
static void init_th(int nt) {
    while (n_th > nt)
        free64(ths[--n_th]);
    while (n_th < nt) {
        Thread *th = alloc64(sizeof(Thread));
        if (!th)
            break;
        memset(th, 0, sizeof(Thread));
        th->tid = n_th;
        atomic_init(&th->nod, 0);
        ths[n_th++] = th;
    }
}

static int spawn(pthread_t *t, void *(*fn)(void *), void *arg) {
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, STK_BYTES);
    int rc = pthread_create(t, &at, fn, arg);
    pthread_attr_destroy(&at);
    return rc == 0;
}

static void clr_h(Thread *th) {
    memset(th->hist, 0, sizeof(th->hist));
    memset(th->cm, 0, sizeof(th->cm));
    memset(th->c1, 0, sizeof(th->c1));
    memset(th->c2, 0, sizeof(th->c2));
    memset(th->c4, 0, sizeof(th->c4));
    memset(th->ph, 0, sizeof(th->ph));
    memset(th->caph, 0, sizeof(th->caph));
    memset(th->cp_p, 0, sizeof(th->cp_p));
    memset(th->cp_np, 0, sizeof(th->cp_np));
    memset(th->cp_m, 0, sizeof(th->cp_m));
    memset(th->cp_c, 0, sizeof(th->cp_c));
}

static void new_gm(void) {
    tt_cl();
    for (int i = 0; i < n_th; i++)
        clr_h(ths[i]);
    tt_age = 0;
}

static void rst_th(Thread *th) {
    memset(th->kill, 0, sizeof(th->kill));
    memset(th->ntbl, 0, sizeof(th->ntbl));
    th->lnod = 0;
    ASTORE(th->nod, 0);
    th->sd = 0;
    th->n_ply = 0;
    th->n_excl = 0;
    th->rd = 0;
}

static void sync_th(Thread *th) {
    Thread *m = ths[0];
    th->stk[0] = m->stk[0];
    th->hn = m->hn;
    th->r0 = m->r0;
    memcpy(th->hk, m->hk, (size_t)m->hn * sizeof(uint64_t));
    rst_th(th);
}

static int asp(Thread *th, int d, int prev, int u_asp, double *lim) {
    int a = u_asp ? prev - 16 : -INF;
    int b = u_asp ? prev + 16 : INF;
    int w = 16;

    while (1) {
        int s = srch(th, 0, d, a, b, 0, 0, 0);
        if (ALOAD(stp))
            return s;
        if (s <= a) {
            a = s - w;
            w *= 2;
            if (w > 400)
                a = -INF;
            if (lim && d >= 6)
                *lim = soft_ms * LOW_SC_TM;
        } else if (s >= b) {
            b = s + w;
            w *= 2;
            if (w > 400)
                b = INF;
        } else {
            return s;
        }
    }
}

static void *srch_hlp(void *arg) {
    Thread *th = arg;
    int sc = 0;
    for (int d = 1 + (th->tid & 1); d <= max_dep; d++) {
        if (ALOAD(stp))
            break;
        th->rd = d - 1;
        int s = asp(th, d, sc, d >= 5, NULL);
        ASTORE(th->nod, th->lnod);
        if (ALOAD(stp))
            break;
        sc = s;
    }
    return NULL;
}

static int cmp_pv(const void *pa, const void *pb) {
    const PVLine *a = pa, *b = pb;
    return (b->sc > a->sc) - (b->sc < a->sc);
}

static void pr_pv(const PVLine *ls, int mpv, int d) {
    int64_t nod = tot_nod();
    int64_t el = n_ms() - st_ms;
    int64_t nps = nod * 1000 / (el > 0 ? el : 1);
    int hf = tt_full();

    for (int i = 0; i < mpv; i++) {
        char buf[MAX_PV * 6] = {0};
        int pos = 0;
        for (int k = 0; k < ls[i].len; k++) {
            char ms[8];
            m_str(ls[i].pv[k], ms);
            pos += snprintf(buf + pos, sizeof(buf) - (size_t)pos, "%s%s", k ? " " : "", ms);
        }

        int s = ls[i].sc;
        const char *unit = "cp";
        if (abs(s) > MATE_BND) {
            unit = "mate";
            s = s > 0 ? (MATE - s + 1) / 2 : -(MATE + s) / 2;
        }
        printf("info depth %d seldepth %d multipv %d score %s %d nodes %lld "
               "nps %lld hashfull %d time %lld pv %s\n",
               d, ls[i].sd, i + 1, unit, s, (long long)nod, (long long)nps, hf, (long long)el, buf);
    }
}

static int srch_rt(Thread *th, int d, int prev, int u_asp, double *lim, PVLine *out) {
    int s = asp(th, d, prev, u_asp, lim);
    ASTORE(th->nod, th->lnod);
    if (ALOAD(stp))
        return 0;

    out->sc = s;
    out->sd = th->sd;
    out->len = th->pv_l[0] < MAX_PV ? th->pv_l[0] : MAX_PV;
    for (int k = 0; k < out->len; k++)
        out->pv[k] = th->pv_t[0][k];
    if (out->len)
        th->rt_excl[th->n_excl++] = out->pv[0];
    return 1;
}

static void *srch_m(void *unused) {
    (void)unused;
    Thread *th = ths[0];
    Move bm, pm = 0;
    int nl = cnt_leg(&th->stk[0], &bm);
    if (sm_on) {
        nl = sm_n;
        bm = sm_n ? sm_list[0] : 0;
    }

    int run = nl > 1 || (nl == 1 && !timed);
    int n_hlp = 0;
    int mpv = opt_mpv < nl ? opt_mpv : nl;
    if (run) {
        PVLine pvl[MAX_MPV];
        rst_th(th);
        tt_age = (tt_age + 1) & TT_AMASK;

        for (int i = 1; i < opt_th; i++) {
            sync_th(ths[i]);
            if (spawn(&hlp[n_hlp], srch_hlp, ths[i]))
                n_hlp++;
        }
        if (n_hlp < opt_th - 1)
            printf("info string only %d of %d threads started\n", n_hlp + 1, opt_th);

        int sc = 0, stab = 0, chg = 0;
        Move p_bm = 0;
        for (int d = 1; d <= max_dep; d++) {
            th->n_excl = 0;
            double lim = soft_ms;
            int ok = 1;
            for (int i = 0; i < mpv; i++) {
                if (!srch_rt(th, d, sc, d >= 5 && mpv == 1, &lim, &pvl[i])) {
                    ok = 0;
                    break;
                }
            }
            if (!ok)
                break;
            if (mpv > 1)
                qsort(pvl, (size_t)mpv, sizeof(PVLine), cmp_pv);

            int p_sc = sc;
            sc = pvl[0].sc;
            if (pvl[0].len)
                bm = pvl[0].pv[0];
            pm = pvl[0].len > 1 ? pvl[0].pv[1] : 0;
            if (bm == p_bm) {
                stab++;
            } else {
                if (d >= 4)
                    chg++;
                stab = 0;
                p_bm = bm;
            }
            if (d >= 6 && sc < p_sc - 25)
                lim = soft_ms * LOW_SC_TM;
            if (verb)
                pr_pv(pvl, mpv, d);

            th->rd = d;
            if (mate_lim && sc >= MATE - 2 * mate_lim + 1)
                break;
            if (!timed || AL_ACQ(pnd_f))
                continue;

            /* time control: stop early if best move is stable + high node share */
            double el = (double)(n_ms() - ALOAD(clk_ms));
            double node_f = 1.0;
            if (d >= 6)
                node_f = (1.5 - (double)th->ntbl[FROM(bm)][TO(bm)] / (double)th->lnod) * 1.35;
            double stab_f = stab >= 4 ? 0.58 : (stab >= 2 ? 0.78 : 1.10);
            double fall_f = (lim <= soft_ms && d >= 6 && sc < p_sc - 15) ? 1.15 : 1.0;
            double chg_f = (d >= 6 && chg >= 2) ? 1.10 : 1.0;
            if (el > lim * node_f * stab_f * fall_f * chg_f)
                break;
            if (d >= 8 && mpv == 1 && abs(sc) > MATE_BND)
                break;
        }
    }

    while ((go_inf || AL_ACQ(pnd_f)) && !ALOAD(stp)) {
        struct timespec ts = {0, 1000000L};
        nanosleep(&ts, NULL);
    }

    ASTORE(stp, 1);
    for (int i = 0; i < n_hlp; i++)
        pthread_join(hlp[i], NULL);

    if (verb) {
        char best_s[8];
        m_str(bm, best_s);
        if (ALOAD(opt_pnd) && pm) {
            char ponder_s[8];
            m_str(pm, ponder_s);
            printf("bestmove %s ponder %s\n", best_s, ponder_s);
        } else {
            printf("bestmove %s\n", best_s);
        }
    }
    return NULL;
}

/* wait for search to finish; only stop/quit abort a running perft */
static void stp_srch(void) {
    if (!srch_on)
        return;
    if (!pft_on)
        ASTORE(stp, 1);
    pthread_join(m_tid, NULL);
    srch_on = 0;
    pft_on = 0;
}

static void *pft_m(void *unused) {
    (void)unused;
    unsigned long long n = pft(&ths[0]->stk[0], perft_d);
    if (ALOAD(stp))
        puts("info string perft stopped");
    else
        printf("perft %d nodes %llu\n", perft_d, n);
    return NULL;
}

static void run_pft(int d) {
    perft_d = d;
    ASTORE(stp, 0);
    srch_on = pft_on = spawn(&m_tid, pft_m, NULL);
    if (!srch_on) {
        fprintf(stderr, "thread error\n");
        exit(1);
    }
}

static void arm_srch(int pnd) {
    int64_t now = n_ms();
    st_ms = now;
    ASTORE(clk_ms, now);
    ASTORE(stp, 0);
    ASTORE(pnd_f, pnd);
}

static void cmd_go(const char *p) {
    stp_srch();

    Thread *th = ths[0];
    int stm = th->stk[0].h.stm;
    int inf = 0, pnd = 0, in_moves = 0;
    enum {
        A_WTIME,
        A_BTIME,
        A_WINC,
        A_BINC,
        A_MOVETIME,
        A_MOVESTOGO,
        A_DEPTH,
        A_NODES,
        A_MATE,
        A_PERFT,
        A_COUNT
    };
    static const char *const keys[A_COUNT] = {"wtime",     "btime", "winc",  "binc", "movetime",
                                              "movestogo", "depth", "nodes", "mate", "perft"};
    long long val[A_COUNT] = {0};
    int has[A_COUNT] = {0};

    char tok[32];
    sm_n = 0;
    sm_on = 0;
    while ((p = nxt_tok(p, tok, sizeof(tok)))) {
        if (in_moves && tok[0] >= 'a' && tok[0] <= 'h' && tok[1] >= '1' && tok[1] <= '8') {
            sm_on = 1;
            Move mv = find_mv(&th->stk[0], &th->stk[1], tok);
            if (!mv) {
                printf("info string illegal searchmove %s\n", tok);
                continue;
            }
            int i = 0;
            while (i < sm_n && sm_list[i] != mv)
                i++;
            if (i == sm_n)
                sm_list[sm_n++] = mv;
            continue;
        }
        in_moves = !strcmp(tok, "searchmoves");
        if (in_moves)
            continue;
        if (!strcmp(tok, "infinite")) {
            inf = 1;
            continue;
        }
        if (!strcmp(tok, "ponder")) {
            pnd = 1;
            continue;
        }

        int i = 0;
        while (i < A_COUNT && strcmp(tok, keys[i]))
            i++;
        char num[32];
        char *end = num;
        const char *next = nxt_tok(p, num, sizeof(num));
        long long v = next ? strtoll(num, &end, 10) : 0;
        if (i == A_COUNT || !next || *end) {
            printf("info string ignored go token %s\n", tok);
            continue;
        }
        p = next;
        val[i] = v;
        has[i] = 1;
    }

    if (has[A_PERFT]) {
        run_pft(cl_i(val[A_PERFT], 1, 10));
        return;
    }

    int h_ck = has[stm ? A_BTIME : A_WTIME];
    int64_t rem = val[stm ? A_BTIME : A_WTIME], inc = val[stm ? A_BINC : A_WINC];
    int64_t mtg = val[A_MOVESTOGO], nlim = val[A_NODES];

    max_dep = has[A_DEPTH] ? cl_i(val[A_DEPTH], 1, MAX_DEPTH) : MAX_DEPTH;
    nod_lim = nlim > 0 ? nlim : 0;
    mate_lim = has[A_MATE] ? cl_i(val[A_MATE], 1, MAX_PLY / 2) : 0;
    go_inf = inf;
    timed = 0;

    double soft = NO_TLIM, hard = NO_TLIM;
    if (!inf && has[A_MOVETIME]) {
        double t = (double)val[A_MOVETIME] - opt_oh;
        soft = hard = t < 1 ? 1 : t;
    } else if (!inf && h_ck) {
        /* default 26 moves left; hard = 3.8 * soft, never more than a slice of remaining time */
        double av = (double)rem - opt_oh;
        if (av < 1)
            av = 1;
        soft = av / (double)(mtg > 0 ? mtg : 26) + (double)(inc > 0 ? inc : 0) * 0.80;
        hard = soft * 3.8;
        double cap = av * (mtg == 1 ? 0.8 : 0.35);
        if (hard > cap)
            hard = cap;
        if (hard < 1)
            hard = 1;
        if (soft > hard)
            soft = hard;
        if (soft < 1)
            soft = 1;
        timed = 1;
    }

    soft_ms = soft;
    hard_ms = hard < (double)NO_TLIM ? (int64_t)hard : NO_TLIM;
    arm_srch(pnd);
    srch_on = spawn(&m_tid, srch_m, NULL);
    if (!srch_on) {
        fprintf(stderr, "thread error\n");
        exit(1);
    }
}

static void psh_hk(Thread *th) {
    if (!th->stk[0].h.hm)
        th->hn = 0;
    if (th->hn >= HIST_KEYS) {
        memmove(th->hk, th->hk + HIST_KEYS / 2, (HIST_KEYS - HIST_KEYS / 2) * sizeof(uint64_t));
        th->hn = HIST_KEYS - HIST_KEYS / 2;
    }
    th->hk[th->hn++] = th->stk[0].h.key;
}

static void rst_hk(Thread *th) {
    th->hn = 0;
    th->hk[th->hn++] = th->stk[0].h.key;
    th->r0 = 0;
}

static void cmd_pos(const char *p) {
    Thread *th = ths[0];
    char tok[128];

    if (!(p = nxt_tok(p, tok, sizeof(tok))))
        return;

    if (!strcmp(tok, "startpos")) {
        set_fen(&th->stk[0], START_FEN);
        p = nxt_tok(p, tok, sizeof(tok));
        if (p && strcmp(tok, "moves")) {
            printf("info string ignored position token %s\n", tok);
            p = NULL;
        }
    } else if (!strcmp(tok, "fen")) {
        char fen[128];
        size_t flen = 0;
        while ((p = nxt_tok(p, tok, sizeof(tok))) && strcmp(tok, "moves")) {
            size_t tl = strlen(tok);
            if (flen + tl + 2 > sizeof(fen)) {
                flen = 0;
                break;
            }
            if (flen)
                fen[flen++] = ' ';
            memcpy(fen + flen, tok, tl);
            flen += tl;
        }
        fen[flen] = 0;
        if (!set_fen(&th->stk[0], fen)) {
            puts("info string invalid FEN ignored");
            return;
        }
    } else {
        printf("info string unknown position type %s\n", tok);
        return;
    }

    rst_hk(th);
    while (p && (p = nxt_tok(p, tok, sizeof(tok)))) {
        if (!find_mv(&th->stk[0], &th->stk[1], tok)) {
            printf("info string illegal move %s, rest ignored\n", tok);
            break;
        }
        ens_acc(th, 1);
        th->stk[0] = th->stk[1];
        psh_hk(th);
    }
    th->r0 = th->hn - 1;
}

static void cmd_opt(const char *p) {
    char tok[128], name[128] = "", val[128] = "";
    size_t len = 0;

    if (!(p = nxt_tok(p, tok, sizeof(tok))) || strcasecmp(tok, "name"))
        return;
    while ((p = nxt_tok(p, tok, sizeof(tok)))) {
        if (!strcasecmp(tok, "value")) {
            nxt_tok(p, val, sizeof(val));
            break;
        }
        if (len + strlen(tok) + 2 > sizeof(name))
            return;
        len += (size_t)snprintf(name + len, sizeof(name) - len, "%s%s", len ? " " : "", tok);
    }

    if (!strcasecmp(name, "Clear Hash")) {
        stp_srch();
        tt_cl();
        return;
    }
    if (!*val)
        return;
    if (!strcasecmp(name, "Ponder")) {
        ASTORE(opt_pnd, !strcasecmp(val, "true"));
        return;
    }
    char *end;
    long long v = strtoll(val, &end, 10);
    if (end == val || *end) {
        printf("info string ignored value %s for option %s\n", val, name);
        return;
    }

    if (!strcasecmp(name, "Hash")) {
        stp_srch();
        set_hash(cl_i(v, 1, MAX_HASH));
    } else if (!strcasecmp(name, "Threads")) {
        stp_srch();
        int want = cl_i(v, 1, MAX_TH);
        init_th(want);
        if (n_th < want)
            printf("info string not enough memory, using %d threads\n", n_th);
        opt_th = n_th;
    } else if (!strcasecmp(name, "Move Overhead")) {
        opt_oh = cl_i(v, 0, MAX_OH);
    } else if (!strcasecmp(name, "MultiPV")) {
        stp_srch();
        opt_mpv = cl_i(v, 1, MAX_MPV);
    } else {
        printf("info string unknown option %s\n", name);
    }
}

static void run_bnch(int d) {
    static const char *fens[] = {
        START_FEN, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"};

    int64_t tot = 0, t0 = n_ms();
    int sv_th = opt_th, sv_mpv = opt_mpv;
    Thread *th = ths[0];

    /* save root so we can restore after bench; TT/hist get wiped */
    static uint64_t sv_hk[HK_CAP];
    Node sv_root = th->stk[0];
    int sv_hn = th->hn, sv_r0 = th->r0;
    memcpy(sv_hk, th->hk, sizeof(sv_hk));

    opt_th = 1;
    opt_mpv = 1;
    verb = 0;
    go_inf = 0;
    timed = 0;
    mate_lim = 0;
    sm_n = 0;
    sm_on = 0;
    max_dep = cl_i(d > 0 ? d : BENCH_DEPTH, 1, MAX_DEPTH);
    nod_lim = 0;

    for (size_t i = 0; i < sizeof(fens) / sizeof(fens[0]); i++) {
        new_gm();
        set_fen(&th->stk[0], fens[i]);
        rst_hk(th);
        soft_ms = NO_TLIM;
        hard_ms = NO_TLIM;
        arm_srch(0);
        /* spawn a real thread so it gets the big stack size */
        pthread_t tid;
        if (spawn(&tid, srch_m, NULL))
            pthread_join(tid, NULL);
        else
            srch_m(NULL);
        tot += th->lnod;
    }

    opt_th = sv_th;
    opt_mpv = sv_mpv;
    verb = 1;
    new_gm();
    th->stk[0] = sv_root;
    th->hn = sv_hn;
    th->r0 = sv_r0;
    memcpy(th->hk, sv_hk, sizeof(sv_hk));

    int64_t el = n_ms() - t0;
    printf("bench nodes %lld time %lld nps %lld\n", (long long)tot, (long long)el,
           (long long)(tot * 1000 / (el > 0 ? el : 1)));
}

static void uci_id(void) {
    puts("id name Inexorabilis 1");
    puts("id author Bui Hoang Bach");
    printf("option name Hash type spin default %d min 1 max %d\n", DEF_HASH, MAX_HASH);
    printf("option name Threads type spin default 1 min 1 max %d\n", MAX_TH);
    printf("option name Move Overhead type spin default %d min 0 max %d\n", DEF_OH, MAX_OH);
    printf("option name MultiPV type spin default 1 min 1 max %d\n", MAX_MPV);
    puts("option name Ponder type check default false");
    puts("option name Clear Hash type button");
    puts("uciok");
}

static void fr_all(void) {
    for (int i = 0; i < n_th; i++)
        free64(ths[i]);
    free64(tt);
}

int main(int argc, char **argv) {
    static char ln[65536];
    setvbuf(stdout, NULL, _IONBF, 0);
    init_tbl();
    ld_net();
    init_th(1);
    if (!n_th) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    set_hash(DEF_HASH);
    set_fen(&ths[0]->stk[0], START_FEN);
    rst_hk(ths[0]);

    if (argc > 1 && !strcmp(argv[1], "bench")) {
        run_bnch(argc > 2 ? atoi(argv[2]) : 0);
        fr_all();
        return 0;
    }

    while (fgets(ln, sizeof(ln), stdin)) {
        if (!strchr(ln, '\n') && !feof(stdin)) {
            int c;
            while ((c = getchar()) != EOF && c != '\n') {
            }
            puts("info string line too long, ignored");
            continue;
        }

        char *cmd = ln + strspn(ln, " \t");
        size_t len = strlen(cmd);
        while (len && strchr(" \t\r\n", cmd[len - 1]))
            cmd[--len] = 0;
        char *arg = cmd + strcspn(cmd, " \t");
        if (*arg)
            *arg++ = 0;

        if (!strcmp(cmd, "uci")) {
            uci_id();
        } else if (!strcmp(cmd, "isready")) {
            puts("readyok");
        } else if (!strcmp(cmd, "ucinewgame")) {
            stp_srch();
            new_gm();
        } else if (!strcmp(cmd, "stop")) {
            ASTORE(stp, 1);
            stp_srch();
        } else if (!strcmp(cmd, "ponderhit")) {
            if (AL_ACQ(pnd_f)) {
                ASTORE(clk_ms, n_ms());
                AS_REL(pnd_f, 0);
            }
        } else if (!strcmp(cmd, "setoption")) {
            cmd_opt(arg);
        } else if (!strcmp(cmd, "position")) {
            stp_srch();
            cmd_pos(arg);
        } else if (!strcmp(cmd, "go")) {
            cmd_go(arg);
        } else if (!strcmp(cmd, "eval")) {
            stp_srch();
            printf("eval cp %d\n", sc_hm(ev_ply(ths[0], 0), ths[0]->stk[0].h.hm));
        } else if (!strcmp(cmd, "perft") && *arg) {
            stp_srch();
            run_pft(cl_i(strtoll(arg, NULL, 10), 1, 10));
        } else if (!strcmp(cmd, "bench")) {
            stp_srch();
            run_bnch(cl_i(strtoll(arg, NULL, 10), 0, MAX_DEPTH));
        } else if (!strcmp(cmd, "quit")) {
            ASTORE(stp, 1);
            break;
        }
    }

    if (!pft_on && (go_inf || AL_ACQ(pnd_f) ||
                    (!mate_lim && !nod_lim && max_dep == MAX_DEPTH && hard_ms == NO_TLIM)))
        ASTORE(stp, 1);
    if (srch_on)
        pthread_join(m_tid, NULL);
    fr_all();
    return 0;
}
