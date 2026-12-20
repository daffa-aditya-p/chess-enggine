// Knight-NNUE 4.0 — High-Selectivity Native C++20 UCI Chess Engine
// Upgrades over 3.0 (all A/B-testable against v3.0 baseline):
//   P0 Correctness:
//     - Strict NNUE loading (never silently falls back to material)
//     - Exact repetition check (prior history excludes current root)
//     - Hard MAX_PLY guard before all PV / accumulator indexing
//     - givesChk check BEFORE LMP & Futility pruning
//     - Deeper qsearch (qd=10)
//   P1/P2 Speed & Search Selectivity:
//     - Truly lazy NNUE accumulator (skipped on TT/mate/etc. cutoffs)
//     - Finny tables (king-bucket+mirror accumulator diff cache)
//     - Correction History (Pawn key + Non-Pawn keys)
//     - Continuation History (1-ply & 2-ply) + Capture History
//     - Singular Extensions (+1 / +2 double / Multi-Cut / -1 negative)
//     - ARM NEON SIMD int16 accumulate & SCReLU dot product

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define USE_NEON 1
#endif

using U64 = uint64_t;
using S16 = int16_t;
using I32 = int32_t;
using I64 = int64_t;

static inline int pop_lsb(U64& x) { int s = __builtin_ctzll(x); x &= x - 1; return s; }
static inline int popcnt(U64 x) { return __builtin_popcountll(x); }
static inline int iabs(int x) { return x < 0 ? -x : x; }

// ---------------------------------------------------------------------------
// 1. Zobrist + Bitboards + Mailbox
// ---------------------------------------------------------------------------

static U64 g_z_piece[12][64];
static U64 g_z_castle[16];
static U64 g_z_ep[9];
static U64 g_z_turn;

static U64 splitmix64(U64& s) {
    U64 z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_zobrist() {
    U64 seed = 0x20261220ULL;
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++)
            g_z_piece[p][s] = splitmix64(seed);
    for (int c = 0; c < 16; c++) g_z_castle[c] = splitmix64(seed);
    for (int e = 0; e < 9; e++) g_z_ep[e] = splitmix64(seed);
    g_z_turn = splitmix64(seed);
}

struct Pos {
    U64 b[12]{};
    U64 occ_c[2]{};
    U64 key = 0;
    U64 pawn_key = 0;
    U64 nonpawn_key[2]{};
    int8_t mb[64];
    int turn = 0;   // 0=W, 1=B
    int castle = 0; // 1=K,2=Q,4=k,8=q
    int ep = -1;
    int half = 0;
    int full = 1;
};

static U64 g_knight[64], g_king[64], g_pawn[2][64], g_rays[8][64];
static const int DR[8] = {1, -1, 0, 0, 1, 1, -1, -1};
static const int DF[8] = {0, 0, 1, -1, 1, -1, 1, -1};
static const char PCS[] = "PNBRQKpnbrqk";
static const char START_FEN[] = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
static const int MAT_VAL[6] = {100, 320, 330, 500, 900, 20000};
static const uint8_t CASTLE_MASK[64] = {
    13,15,15,15,12,15,15,14,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
     7,15,15,15, 3,15,15,11
};

static void init_tables() {
    init_zobrist();
    for (int s = 0; s < 64; s++) {
        for (int t = 0; t < 64; t++) {
            int r = t / 8 - s / 8, f = t % 8 - s % 8;
            if (iabs(r) * iabs(f) == 2) g_knight[s] |= 1ULL << t;
            if ((r || f) && iabs(r) <= 1 && iabs(f) <= 1) g_king[s] |= 1ULL << t;
            if (iabs(f) == 1 && r == 1) g_pawn[0][s] |= 1ULL << t;
            if (iabs(f) == 1 && r == -1) g_pawn[1][s] |= 1ULL << t;
        }
        for (int d = 0; d < 8; d++) {
            int r = s / 8 + DR[d], f = s % 8 + DF[d];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                g_rays[d][s] |= 1ULL << (r * 8 + f);
                r += DR[d];
                f += DF[d];
            }
        }
    }
}

static inline U64 ray_atk(int s, U64 o, int start, int end) {
    U64 a = 0;
    for (int d = start; d < end; d++) {
        U64 r = g_rays[d][s], hit = r & o;
        if (hit) {
            int t = (d == 0 || d == 2 || d == 4 || d == 5) ? __builtin_ctzll(hit) : 63 - __builtin_clzll(hit);
            r ^= g_rays[d][t];
        }
        a |= r;
    }
    return a;
}
static inline U64 attackers_to(const Pos& p, int s, U64 o) {
    return (g_pawn[1][s] & p.b[0]) | (g_pawn[0][s] & p.b[6]) |
           (g_knight[s] & (p.b[1] | p.b[7])) |
           (g_king[s] & (p.b[5] | p.b[11])) |
           (ray_atk(s, o, 0, 4) & (p.b[3] | p.b[4] | p.b[9] | p.b[10])) |
           (ray_atk(s, o, 4, 8) & (p.b[2] | p.b[4] | p.b[8] | p.b[10]));
}
static inline bool is_attacked(const Pos& p, int s, int c) {
    U64 o = p.occ_c[0] | p.occ_c[1];
    int k = c * 6;
    if (g_pawn[1 - c][s] & p.b[k]) return true;
    if (g_knight[s] & p.b[k + 1]) return true;
    if (g_king[s] & p.b[k + 5]) return true;
    if (ray_atk(s, o, 0, 4) & (p.b[k + 3] | p.b[k + 4])) return true;
    if (ray_atk(s, o, 4, 8) & (p.b[k + 2] | p.b[k + 4])) return true;
    return false;
}
static inline bool in_check(const Pos& p, int c) {
    return !p.b[c * 6 + 5] || is_attacked(p, __builtin_ctzll(p.b[c * 6 + 5]), 1 - c);
}

static inline int mk_mv(int a, int b, int pr = 0) { return a | (b << 6) | (pr << 12); }
static inline int mv_from(int m) { return m & 63; }
static inline int mv_to(int m) { return (m >> 6) & 63; }
static inline int mv_promo(int m) { return (m >> 12) & 7; }

static std::string mv_uci(int m) {
    if (!m) return "0000";
    static const char* pr = " nbrq";
    std::string s;
    s.push_back('a' + (mv_from(m) & 7));
    s.push_back('1' + (mv_from(m) >> 3));
    s.push_back('a' + (mv_to(m) & 7));
    s.push_back('1' + (mv_to(m) >> 3));
    if (mv_promo(m)) s.push_back(pr[mv_promo(m)]);
    return s;
}

static int parse_uci_mv(const std::string& s) {
    if (s.size() < 4) return 0;
    int a = (s[0] - 'a') + (s[1] - '1') * 8;
    int b = (s[2] - 'a') + (s[3] - '1') * 8;
    int pr = 0;
    if (s.size() >= 5) {
        if (s[4] == 'n') pr = 1;
        else if (s[4] == 'b') pr = 2;
        else if (s[4] == 'r') pr = 3;
        else if (s[4] == 'q') pr = 4;
    }
    return mk_mv(a, b, pr);
}

static inline void toggle_corr_keys(Pos& q, int pc, int sq) {
    U64 zk = g_z_piece[pc][sq];
    q.key ^= zk;
    int pt = pc % 6;
    if (pt == 0) q.pawn_key ^= zk;
    else q.nonpawn_key[pc / 6] ^= zk;
}

static inline void compute_keys(Pos& p) {
    p.key = 0;
    p.pawn_key = 0;
    p.nonpawn_key[0] = 0;
    p.nonpawn_key[1] = 0;
    for (int s = 0; s < 64; s++)
        if (p.mb[s] >= 0) toggle_corr_keys(p, p.mb[s], s);
    p.key ^= g_z_castle[p.castle];
    p.key ^= g_z_ep[p.ep >= 0 ? (p.ep & 7) : 8];
    if (p.turn) p.key ^= g_z_turn;
}

static inline void play_move(const Pos& p, Pos& q, int m) {
    q = p;
    int a = mv_from(m), b = mv_to(m);
    int k = p.mb[a], v = p.mb[b], c = p.turn, base = c * 6, pr = mv_promo(m);
    int ep = p.ep;

    q.key ^= g_z_ep[ep >= 0 ? (ep & 7) : 8];
    q.key ^= g_z_castle[p.castle];
    q.ep = -1;
    q.half++;
    if (k % 6 == 0 || v >= 0) q.half = 0;

    U64 ma = 1ULL << a, mb = 1ULL << b;
    if (v >= 0) {
        q.b[v] ^= mb;
        q.occ_c[1 - c] ^= mb;
        toggle_corr_keys(q, v, b);
    }

    int placed = pr ? (base + pr) : k;
    q.b[k] ^= ma;
    q.b[placed] ^= mb;
    q.occ_c[c] ^= (ma | mb);
    q.mb[a] = -1;
    q.mb[b] = int8_t(placed);
    toggle_corr_keys(q, k, a);
    toggle_corr_keys(q, placed, b);

    if (k % 6 == 0) {
        if (b == ep && v < 0 && (a & 7) != (b & 7)) {
            int epSq = b + (c ? 8 : -8);
            int epP = (1 - c) * 6;
            U64 mep = 1ULL << epSq;
            q.b[epP] ^= mep;
            q.occ_c[1 - c] ^= mep;
            q.mb[epSq] = -1;
            toggle_corr_keys(q, epP, epSq);
        } else if (iabs(b - a) == 16) {
            q.ep = (a + b) >> 1;
        }
    } else if (k % 6 == 5 && iabs(b - a) == 2) {
        int rf = b > a ? a + 3 : a - 4;
        int rt = b > a ? a + 1 : a - 1;
        int rk = base + 3;
        U64 mrf = 1ULL << rf, mrt = 1ULL << rt;
        q.b[rk] ^= (mrf | mrt);
        q.occ_c[c] ^= (mrf | mrt);
        q.mb[rf] = -1;
        q.mb[rt] = int8_t(rk);
        toggle_corr_keys(q, rk, rf);
        toggle_corr_keys(q, rk, rt);
    }

    q.castle &= CASTLE_MASK[a] & CASTLE_MASK[b];
    q.key ^= g_z_castle[q.castle];
    q.key ^= g_z_ep[q.ep >= 0 ? (q.ep & 7) : 8];
    q.key ^= g_z_turn;
    q.turn = 1 - c;
    q.full += c;
}

static inline void play_null(const Pos& p, Pos& q) {
    q = p;
    q.key ^= g_z_ep[p.ep >= 0 ? (p.ep & 7) : 8];
    q.ep = -1;
    q.key ^= g_z_ep[8];
    q.key ^= g_z_turn;
    q.half++;
    q.turn = 1 - p.turn;
}

static inline void push_pawn_mv(int* out, int& n, int a, int b, bool promo, bool capsOnly) {
    if (promo) {
        out[n++] = mk_mv(a, b, 4);
        if (!capsOnly) {
            out[n++] = mk_mv(a, b, 3);
            out[n++] = mk_mv(a, b, 2);
            out[n++] = mk_mv(a, b, 1);
        }
    } else {
        out[n++] = mk_mv(a, b);
    }
}

static int gen_pseudo(const Pos& p, int* out, bool capsOnly) {
    int n = 0, c = p.turn, k = c * 6;
    U64 own = p.occ_c[c], enemy = p.occ_c[1 - c], o = own | enemy;
    U64 targetMask = capsOnly ? enemy : ~own;

    U64 pawns = p.b[k];
    int step = c ? -8 : 8;
    int promoRank = c ? 0 : 7;
    int startRank = c ? 6 : 1;
    while (pawns) {
        int s = pop_lsb(pawns);
        int b = s + step;
        if (b >= 0 && b < 64 && !(o & (1ULL << b))) {
            bool pr = (b >> 3) == promoRank;
            if (!capsOnly || pr) push_pawn_mv(out, n, s, b, pr, capsOnly);
            if (!capsOnly && (s >> 3) == startRank && !(o & (1ULL << (b + step))))
                out[n++] = mk_mv(s, b + step);
        }
        U64 a = g_pawn[c][s] & enemy;
        if (p.ep >= 0 && (g_pawn[c][s] & (1ULL << p.ep)) && (p.b[(1 - c) * 6] & (1ULL << (p.ep - step))))
            a |= 1ULL << p.ep;
        while (a) {
            int t = pop_lsb(a);
            push_pawn_mv(out, n, s, t, (t >> 3) == promoRank, capsOnly);
        }
    }

    U64 bb = p.b[k + 1];
    while (bb) {
        int s = pop_lsb(bb);
        U64 a = g_knight[s] & targetMask;
        while (a) out[n++] = mk_mv(s, pop_lsb(a));
    }
    bb = p.b[k + 2];
    while (bb) {
        int s = pop_lsb(bb);
        U64 a = ray_atk(s, o, 4, 8) & targetMask;
        while (a) out[n++] = mk_mv(s, pop_lsb(a));
    }
    bb = p.b[k + 3];
    while (bb) {
        int s = pop_lsb(bb);
        U64 a = ray_atk(s, o, 0, 4) & targetMask;
        while (a) out[n++] = mk_mv(s, pop_lsb(a));
    }
    bb = p.b[k + 4];
    while (bb) {
        int s = pop_lsb(bb);
        U64 a = ray_atk(s, o, 0, 8) & targetMask;
        while (a) out[n++] = mk_mv(s, pop_lsb(a));
    }
    bb = p.b[k + 5];
    if (bb) {
        int s = __builtin_ctzll(bb);
        U64 a = g_king[s] & targetMask;
        while (a) out[n++] = mk_mv(s, pop_lsb(a));
        if (!capsOnly && s == (c ? 60 : 4) && !is_attacked(p, s, 1 - c)) {
            int mask = c ? 4 : 1;
            if ((p.castle & mask) && (p.b[k + 3] & (1ULL << (s + 3))) &&
                !(o & ((1ULL << (s + 1)) | (1ULL << (s + 2)))) &&
                !is_attacked(p, s + 1, 1 - c))
                out[n++] = mk_mv(s, s + 2);
            if ((p.castle & (mask * 2)) && (p.b[k + 3] & (1ULL << (s - 4))) &&
                !(o & ((1ULL << (s - 1)) | (1ULL << (s - 2)) | (1ULL << (s - 3)))) &&
                !is_attacked(p, s - 1, 1 - c))
                out[n++] = mk_mv(s, s - 2);
        }
    }
    return n;
}

static int gen_legal(const Pos& p, int* out) {
    int tmp[256], m = gen_pseudo(p, tmp, false), n = 0;
    Pos q;
    for (int i = 0; i < m; i++) {
        play_move(p, q, tmp[i]);
        if (!in_check(q, p.turn)) out[n++] = tmp[i];
    }
    return n;
}

static bool see_ge(const Pos& p, int m, int threshold) {
    int from = mv_from(m), to = mv_to(m);
    int attacker = p.mb[from];
    int victim = p.mb[to];
    int promo = mv_promo(m);
    bool isEp = (attacker % 6 == 0 && to == p.ep && victim < 0 && (from & 7) != (to & 7));

    int swap = (victim >= 0 ? MAT_VAL[victim % 6] : (isEp ? 100 : 0)) - threshold;
    if (promo) swap += MAT_VAL[promo] - 100;
    if (swap < 0) return false;

    int nextAttacker = promo ? promo : (attacker % 6);
    swap = MAT_VAL[nextAttacker] - swap;
    if (swap <= 0) return true;

    U64 occ = (p.occ_c[0] | p.occ_c[1]) ^ (1ULL << from);
    if (isEp) occ ^= 1ULL << (to + (p.turn ? 8 : -8));
    if (victim >= 0) occ ^= 1ULL << to;
    U64 atk = attackers_to(p, to, occ) & occ;
    int side = 1 - p.turn;
    int res = 1;

    while (true) {
        U64 mine = atk & p.occ_c[side];
        if (!mine) break;
        int pt = 0;
        U64 bb = 0;
        for (; pt < 6; pt++) {
            bb = mine & p.b[side * 6 + pt];
            if (bb) break;
        }
        int sq = __builtin_ctzll(bb);
        occ ^= 1ULL << sq;
        if (pt == 0 || pt == 2 || pt == 4)
            atk |= ray_atk(to, occ, 4, 8) & (p.b[2] | p.b[4] | p.b[8] | p.b[10]);
        if (pt == 3 || pt == 4)
            atk |= ray_atk(to, occ, 0, 4) & (p.b[3] | p.b[4] | p.b[9] | p.b[10]);
        atk &= occ;
        side ^= 1;
        res ^= 1;
        swap = MAT_VAL[pt] - swap;
        if (swap < 0) {
            if (pt == 5 && (atk & p.occ_c[side])) res ^= 1;
            break;
        }
    }
    return res != 0;
}

static bool is_dead(const Pos& p) {
    if (p.b[0] | p.b[3] | p.b[4] | p.b[6] | p.b[9] | p.b[10]) return false;
    U64 b = p.b[2] | p.b[8], n = p.b[1] | p.b[7];
    if (popcnt(b | n) <= 1) return true;
    return !n && (!(b & 0x55aa55aa55aa55aaULL) || !(b & 0xaa55aa55aa55aa55ULL));
}

static bool parse_fen(const std::string& fen, Pos& p) {
    p = Pos{};
    std::memset(p.mb, -1, sizeof(p.mb));
    std::istringstream ss(fen);
    std::string board, stm, cast, ep;
    if (!(ss >> board >> stm >> cast >> ep)) return false;
    int r = 7, f = 0;
    for (char ch : board) {
        if (ch == '/') { if (f != 8 || r == 0) return false; r--; f = 0; }
        else if (ch >= '1' && ch <= '8') f += ch - '0';
        else {
            const char* ptr = std::strchr(PCS, ch);
            if (!ptr || f >= 8) return false;
            int idx = int(ptr - PCS), sq = r * 8 + f++;
            p.b[idx] |= 1ULL << sq;
            p.occ_c[idx / 6] |= 1ULL << sq;
            p.mb[sq] = int8_t(idx);
        }
    }
    if (r != 0 || f != 8 || popcnt(p.b[5]) != 1 || popcnt(p.b[11]) != 1) return false;
    p.turn = (stm == "b") ? 1 : 0;
    for (char c : cast) {
        if (c == 'K') p.castle |= 1;
        else if (c == 'Q') p.castle |= 2;
        else if (c == 'k') p.castle |= 4;
        else if (c == 'q') p.castle |= 8;
    }
    if (ep != "-" && ep.size() == 2) p.ep = (ep[0] - 'a') + 8 * (ep[1] - '1');
    ss >> p.half >> p.full;
    compute_keys(p);
    return true;
}

// ---------------------------------------------------------------------------
// 2. KNNUE001 Lazy Incremental int16 NNUE + Finny Tables + ARM NEON
// ---------------------------------------------------------------------------

static constexpr int NNUE_KB = 8, NNUE_INP = 768, NNUE_HID = 512, NNUE_OB = 8;
static constexpr int NNUE_QA = 255, NNUE_QB = 64, NNUE_SCALE = 400;
static constexpr size_t NNUE_EXPECTED_BYTES = 40 + size_t(NNUE_KB * NNUE_INP * NNUE_HID) * 2 + NNUE_HID * 2 + NNUE_OB * NNUE_HID * 2 * 2 + NNUE_OB * 4;

struct NnueNet {
    std::vector<uint8_t> raw;
    const S16* ftW = nullptr;
    const S16* ftB = nullptr;
    const S16* outW = nullptr;
    const I32* outB = nullptr;
    bool loaded = false;

    bool load(const std::string& path) {
        loaded = false;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        size_t sz = size_t(f.tellg());
        if (sz != NNUE_EXPECTED_BYTES) return false;
        raw.resize(sz);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(raw.data()), sz);
        if (std::memcmp(raw.data(), "KNNUE001", 8) != 0) return false;
        const uint32_t* h = reinterpret_cast<const uint32_t*>(raw.data() + 8);
        if (h[0] != NNUE_KB || h[1] != NNUE_INP || h[2] != NNUE_HID || h[3] != NNUE_OB ||
            h[4] != NNUE_QA || h[5] != NNUE_QB || h[6] != NNUE_SCALE) return false;
        size_t off = 40;
        ftW = reinterpret_cast<const S16*>(raw.data() + off); off += size_t(NNUE_KB * NNUE_INP * NNUE_HID) * 2;
        ftB = reinterpret_cast<const S16*>(raw.data() + off); off += NNUE_HID * 2;
        outW = reinterpret_cast<const S16*>(raw.data() + off); off += NNUE_OB * NNUE_HID * 2 * 2;
        outB = reinterpret_cast<const I32*>(raw.data() + off);
        loaded = true;
        return true;
    }
} g_nnue;

struct alignas(32) NnueAcc {
    S16 s[2][NNUE_HID];
    int bucket[2]{};
    int mirror[2]{};
    bool computed[2]{};
};

// Finny Table: cache per (perspective, bucket, mirror)
struct alignas(32) FinnyEntry {
    S16 s[NNUE_HID];
    U64 bb[12]{};
    bool valid = false;
};
static FinnyEntry g_finny[2][NNUE_KB][2];

static void reset_finny() {
    for (int p = 0; p < 2; p++)
        for (int b = 0; b < NNUE_KB; b++)
            for (int m = 0; m < 2; m++)
                g_finny[p][b][m].valid = false;
}

static inline int nnue_bucket(int ksq_c) {
    int r = ksq_c >> 3, f = ksq_c & 7, mf = f < 4 ? f : 7 - f;
    return (r >> 1) * 2 + (mf >> 1);
}
static inline int nnue_mirror(int ksq_c) { return (ksq_c & 7) >= 4 ? 7 : 0; }
static inline int nnue_feat(int persp, int piece_idx, int sq, int mir) {
    int side = (piece_idx / 6) == persp ? 0 : 1;
    return (side * 6 + (piece_idx % 6)) * 64 + (sq ^ (persp ? 56 : 0) ^ mir);
}

static inline void vec_add(S16* __restrict dst, const S16* __restrict row) {
#ifdef USE_NEON
    for (int i = 0; i < NNUE_HID; i += 8)
        vst1q_s16(dst + i, vaddq_s16(vld1q_s16(dst + i), vld1q_s16(row + i)));
#else
    for (int i = 0; i < NNUE_HID; i++) dst[i] = S16(dst[i] + row[i]);
#endif
}
static inline void vec_sub(S16* __restrict dst, const S16* __restrict row) {
#ifdef USE_NEON
    for (int i = 0; i < NNUE_HID; i += 8)
        vst1q_s16(dst + i, vsubq_s16(vld1q_s16(dst + i), vld1q_s16(row + i)));
#else
    for (int i = 0; i < NNUE_HID; i++) dst[i] = S16(dst[i] - row[i]);
#endif
}
static inline void vec_sub_add(S16* __restrict dst, const S16* __restrict src, const S16* __restrict subr, const S16* __restrict addr) {
#ifdef USE_NEON
    for (int i = 0; i < NNUE_HID; i += 8) {
        int16x8_t v = vsubq_s16(vld1q_s16(src + i), vld1q_s16(subr + i));
        vst1q_s16(dst + i, vaddq_s16(v, vld1q_s16(addr + i)));
    }
#else
    for (int i = 0; i < NNUE_HID; i++) dst[i] = S16(src[i] - subr[i] + addr[i]);
#endif
}

static void refresh_persp_finny(NnueAcc& acc, const Pos& p, int persp) {
    int ksq = __builtin_ctzll(p.b[persp * 6 + 5]);
    int ksq_c = ksq ^ (persp ? 56 : 0);
    int b = nnue_bucket(ksq_c), mir = nnue_mirror(ksq_c), mi = mir ? 1 : 0;
    acc.bucket[persp] = b;
    acc.mirror[persp] = mir;

    FinnyEntry& fe = g_finny[persp][b][mi];
    const S16* wb = g_nnue.ftW + size_t(b) * NNUE_INP * NNUE_HID;

    if (!fe.valid) {
        std::memcpy(fe.s, g_nnue.ftB, NNUE_HID * 2);
        for (int k = 0; k < 12; k++) {
            U64 bb = p.b[k];
            fe.bb[k] = bb;
            while (bb) vec_add(fe.s, wb + size_t(nnue_feat(persp, k, pop_lsb(bb), mir)) * NNUE_HID);
        }
        fe.valid = true;
    } else {
        for (int k = 0; k < 12; k++) {
            U64 cur = p.b[k], prev = fe.bb[k];
            U64 rem = prev & ~cur;
            U64 add = cur & ~prev;
            while (rem) vec_sub(fe.s, wb + size_t(nnue_feat(persp, k, pop_lsb(rem), mir)) * NNUE_HID);
            while (add) vec_add(fe.s, wb + size_t(nnue_feat(persp, k, pop_lsb(add), mir)) * NNUE_HID);
            fe.bb[k] = cur;
        }
    }
    std::memcpy(acc.s[persp], fe.s, NNUE_HID * 2);
    acc.computed[persp] = true;
}

static inline void refresh_acc(NnueAcc& acc, const Pos& p) {
    refresh_persp_finny(acc, p, 0);
    refresh_persp_finny(acc, p, 1);
}

// Lazy stack tracking per ply
static constexpr int MAX_PLY = 64;
static NnueAcc g_acc[MAX_PLY + 2];
static Pos g_ply_pos[MAX_PLY + 2];
static int g_ply_mv[MAX_PLY + 2];
static bool g_ply_null[MAX_PLY + 2];

static void ensure_acc(int ply) {
    if (g_acc[ply].computed[0] && g_acc[ply].computed[1]) return;
    if (ply <= 0) {
        refresh_acc(g_acc[0], g_ply_pos[0]);
        return;
    }
    if (!g_acc[ply - 1].computed[0] || !g_acc[ply - 1].computed[1]) {
        // Walk up to find nearest computed ancestor
        int top = ply - 1;
        while (top > 0 && !(g_acc[top].computed[0] && g_acc[top].computed[1])) top--;
        if (!(g_acc[top].computed[0] && g_acc[top].computed[1])) refresh_acc(g_acc[top], g_ply_pos[top]);
        for (int k = top + 1; k <= ply; k++) {
            if (g_ply_null[k]) {
                g_acc[k] = g_acc[k - 1];
            } else {
                const Pos& p = g_ply_pos[k - 1];
                const Pos& q = g_ply_pos[k];
                int m = g_ply_mv[k];
                int a = mv_from(m), b = mv_to(m), pc = p.mb[a], v = p.mb[b], c = p.turn, base = c * 6, pr = mv_promo(m);
                bool isEp = (pc % 6 == 0 && b == p.ep && v < 0 && (a & 7) != (b & 7));
                int epSq = b + (c ? 8 : -8), epP = (1 - c) * 6;
                bool isCastle = (pc % 6 == 5 && iabs(b - a) == 2);
                int rf = b > a ? a + 3 : a - 4, rt = b > a ? a + 1 : a - 1, rookP = base + 3;
                int placed = pr ? (base + pr) : pc;
                for (int persp = 0; persp < 2; persp++) {
                    int ksq_q = __builtin_ctzll(q.b[persp * 6 + 5]);
                    int ksq_c = ksq_q ^ (persp ? 56 : 0);
                    int nb = nnue_bucket(ksq_c), nmir = nnue_mirror(ksq_c);
                    if (pc == persp * 6 + 5 && (nb != g_acc[k - 1].bucket[persp] || nmir != g_acc[k - 1].mirror[persp])) {
                        refresh_persp_finny(g_acc[k], q, persp);
                        continue;
                    }
                    g_acc[k].bucket[persp] = g_acc[k - 1].bucket[persp];
                    g_acc[k].mirror[persp] = g_acc[k - 1].mirror[persp];
                    int mir = g_acc[k].mirror[persp];
                    const S16* wb = g_nnue.ftW + size_t(g_acc[k].bucket[persp]) * NNUE_INP * NNUE_HID;
                    vec_sub_add(g_acc[k].s[persp], g_acc[k - 1].s[persp],
                                wb + size_t(nnue_feat(persp, pc, a, mir)) * NNUE_HID,
                                wb + size_t(nnue_feat(persp, placed, b, mir)) * NNUE_HID);
                    if (v >= 0) vec_sub(g_acc[k].s[persp], wb + size_t(nnue_feat(persp, v, b, mir)) * NNUE_HID);
                    if (isEp) vec_sub(g_acc[k].s[persp], wb + size_t(nnue_feat(persp, epP, epSq, mir)) * NNUE_HID);
                    if (isCastle) {
                        vec_sub(g_acc[k].s[persp], wb + size_t(nnue_feat(persp, rookP, rf, mir)) * NNUE_HID);
                        vec_add(g_acc[k].s[persp], wb + size_t(nnue_feat(persp, rookP, rt, mir)) * NNUE_HID);
                    }
                    g_acc[k].computed[persp] = true;
                }
            }
        }
        return;
    }
    // Single-step update from computed ply-1
    if (g_ply_null[ply]) {
        g_acc[ply] = g_acc[ply - 1];
        return;
    }
    const Pos& p = g_ply_pos[ply - 1];
    const Pos& q = g_ply_pos[ply];
    int m = g_ply_mv[ply];
    int a = mv_from(m), b = mv_to(m), pc = p.mb[a], v = p.mb[b], c = p.turn, base = c * 6, pr = mv_promo(m);
    bool isEp = (pc % 6 == 0 && b == p.ep && v < 0 && (a & 7) != (b & 7));
    int epSq = b + (c ? 8 : -8), epP = (1 - c) * 6;
    bool isCastle = (pc % 6 == 5 && iabs(b - a) == 2);
    int rf = b > a ? a + 3 : a - 4, rt = b > a ? a + 1 : a - 1, rookP = base + 3;
    int placed = pr ? (base + pr) : pc;
    for (int persp = 0; persp < 2; persp++) {
        int ksq_q = __builtin_ctzll(q.b[persp * 6 + 5]);
        int ksq_c = ksq_q ^ (persp ? 56 : 0);
        int nb = nnue_bucket(ksq_c), nmir = nnue_mirror(ksq_c);
        if (pc == persp * 6 + 5 && (nb != g_acc[ply - 1].bucket[persp] || nmir != g_acc[ply - 1].mirror[persp])) {
            refresh_persp_finny(g_acc[ply], q, persp);
            continue;
        }
        g_acc[ply].bucket[persp] = g_acc[ply - 1].bucket[persp];
        g_acc[ply].mirror[persp] = g_acc[ply - 1].mirror[persp];
        int mir = g_acc[ply].mirror[persp];
        const S16* wb = g_nnue.ftW + size_t(g_acc[ply].bucket[persp]) * NNUE_INP * NNUE_HID;
        vec_sub_add(g_acc[ply].s[persp], g_acc[ply - 1].s[persp],
                    wb + size_t(nnue_feat(persp, pc, a, mir)) * NNUE_HID,
                    wb + size_t(nnue_feat(persp, placed, b, mir)) * NNUE_HID);
        if (v >= 0) vec_sub(g_acc[ply].s[persp], wb + size_t(nnue_feat(persp, v, b, mir)) * NNUE_HID);
        if (isEp) vec_sub(g_acc[ply].s[persp], wb + size_t(nnue_feat(persp, epP, epSq, mir)) * NNUE_HID);
        if (isCastle) {
            vec_sub(g_acc[ply].s[persp], wb + size_t(nnue_feat(persp, rookP, rf, mir)) * NNUE_HID);
            vec_add(g_acc[ply].s[persp], wb + size_t(nnue_feat(persp, rookP, rt, mir)) * NNUE_HID);
        }
        g_acc[ply].computed[persp] = true;
    }
}

static inline I64 screlu_dot(const S16* __restrict a, const S16* __restrict w) {
#ifdef USE_NEON
    int16x8_t vzero = vdupq_n_s16(0);
    int16x8_t vqa = vdupq_n_s16(NNUE_QA);
    int64x2_t acc0 = vdupq_n_s64(0), acc1 = vdupq_n_s64(0);
    for (int i = 0; i < NNUE_HID; i += 8) {
        int16x8_t x = vminq_s16(vmaxq_s16(vld1q_s16(a + i), vzero), vqa);
        int16x8_t wt = vld1q_s16(w + i);
        int32x4_t xw_lo = vmull_s16(vget_low_s16(x), vget_low_s16(wt));
        int32x4_t xw_hi = vmull_s16(vget_high_s16(x), vget_high_s16(wt));
        int32x4_t x_lo = vmovl_s16(vget_low_s16(x));
        int32x4_t x_hi = vmovl_s16(vget_high_s16(x));
        acc0 = vmlal_s32(acc0, vget_low_s32(xw_lo), vget_low_s32(x_lo));
        acc0 = vmlal_s32(acc0, vget_high_s32(xw_lo), vget_high_s32(x_lo));
        acc1 = vmlal_s32(acc1, vget_low_s32(xw_hi), vget_low_s32(x_hi));
        acc1 = vmlal_s32(acc1, vget_high_s32(xw_hi), vget_high_s32(x_hi));
    }
    return vaddvq_s64(vaddq_s64(acc0, acc1));
#else
    I64 sum = 0;
    for (int i = 0; i < NNUE_HID; i++) {
        int v = a[i]; if (v < 0) v = 0; else if (v > NNUE_QA) v = NNUE_QA;
        sum += I64(v * v) * I64(w[i]);
    }
    return sum;
#endif
}

static int eval_raw(const Pos& p, int ply) {
    ensure_acc(ply);
    int total = popcnt(p.occ_c[0] | p.occ_c[1]);
    int ob = std::min(NNUE_OB - 1, std::max(0, (total - 2) / 4));
    const S16* ow = g_nnue.outW + size_t(ob) * NNUE_HID * 2;
    I64 sum = g_nnue.outB[ob] + screlu_dot(g_acc[ply].s[p.turn], ow) + screlu_dot(g_acc[ply].s[1 - p.turn], ow + NNUE_HID);
    return int((sum * NNUE_SCALE) / (I64(NNUE_QA) * NNUE_QA * NNUE_QB));
}

// ---------------------------------------------------------------------------
// 3. Correction History, Continuation History, Capture History, TT
// ---------------------------------------------------------------------------

static constexpr int CORR_SIZE = 16384;
static constexpr int CORR_MASK = CORR_SIZE - 1;
static int g_corr_pawn[2][CORR_SIZE];
static int g_corr_np[2][2][CORR_SIZE]; // [stm][pieceColor][key]

static inline int correct_eval(const Pos& p, int raw) {
    int c = p.turn;
    int corr = 0;
    corr += g_corr_pawn[c][p.pawn_key & CORR_MASK];
    corr += g_corr_np[c][0][p.nonpawn_key[0] & CORR_MASK] / 2;
    corr += g_corr_np[c][1][p.nonpawn_key[1] & CORR_MASK] / 2;
    int v = raw + corr / 256;
    return std::max(-28000, std::min(28000, v));
}

static inline void update_corr(const Pos& p, int depth, int diff) {
    int c = p.turn;
    int w = std::min(depth * depth + 2 * depth + 1, 128);
    auto upd = [&](int& e) {
        int val = std::max(-12000, std::min(12000, diff * 256));
        e = (e * (256 - w) + val * w) / 256;
    };
    upd(g_corr_pawn[c][p.pawn_key & CORR_MASK]);
    upd(g_corr_np[c][0][p.nonpawn_key[0] & CORR_MASK]);
    upd(g_corr_np[c][1][p.nonpawn_key[1] & CORR_MASK]);
}

enum { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };
struct TTEntry {
    U64 key = 0;
    I32 move = 0;
    S16 score = 0;
    S16 staticEval = -32000;
    int8_t depth = -1;
    uint8_t flag_age = 0;
};

static std::vector<TTEntry> g_tt;
static size_t g_tt_mask = 0;
static uint8_t g_tt_age = 0;

static int g_killers[MAX_PLY][2];
static int g_counter[2][64][64];
static int g_history[2][64][64];
static S16 g_conthist[12][64][12][64]; // 1-ply & 2-ply continuation history (~1.2 MB)
static S16 g_caphist[12][64][6];       // capture history (~9 KB)
static int g_lmr[64][64];
static int g_static_hist[MAX_PLY];
static int g_prev_pc[MAX_PLY + 2];
static int g_prev_to[MAX_PLY + 2];
static U64 g_line[MAX_PLY + 2];
static U64 g_hist_hashes[2048];
static int g_hn = 0;
static Pos g_game;

// UCI options
static bool g_limit_strength = false;
static int g_uci_elo = 2200;
static int g_hash_mb = 64;
static std::string g_eval_file = "knight-nnue.bin";

// Search state
static int64_t g_nodes = 0;
static int64_t g_max_nodes = -1;
static std::chrono::steady_clock::time_point g_deadline;
static bool g_use_time = false;
static bool g_stop = false;
static int g_pv[MAX_PLY][MAX_PLY];
static int g_pv_len[MAX_PLY];

static void alloc_tt(int mb) {
    mb = std::max(4, std::min(512, mb));
    size_t bytes = size_t(mb) * 1024 * 1024;
    size_t count = 1;
    while (count * 2 * sizeof(TTEntry) <= bytes) count *= 2;
    g_tt.assign(count, TTEntry{});
    g_tt_mask = count - 1;
}

static void init_lmr() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            g_lmr[d][m] = std::max(0, int(0.8 + std::log(d) * std::log(m) / 2.2));
}

static inline int to_tt(int s, int ply) { return s > 29000 ? s + ply : (s < -29000 ? s - ply : s); }
static inline int from_tt(int s, int ply) { return s > 29000 ? s - ply : (s < -29000 ? s + ply : s); }
static inline bool is_cap(const Pos& p, int m) { return p.mb[mv_to(m)] >= 0 || (p.mb[mv_from(m)] % 6 == 0 && mv_to(m) == p.ep); }
static inline int cap_pt(const Pos& p, int m) { int v = p.mb[mv_to(m)]; return v >= 0 ? (v % 6) : 0; }
static inline bool has_non_pawn(const Pos& p, int c) { return (p.b[c * 6 + 1] | p.b[c * 6 + 2] | p.b[c * 6 + 3] | p.b[c * 6 + 4]) != 0; }

static inline void hist_upd_i32(int& hs, int bonus) {
    int c = std::max(-16384, std::min(16384, bonus));
    hs += c - (hs * iabs(c)) / 16384;
}
static inline void hist_upd_s16(S16& hs, int bonus) {
    int v = hs;
    int c = std::max(-16384, std::min(16384, bonus));
    v += c - (v * iabs(c)) / 16384;
    hs = S16(std::max(-16384, std::min(16384, v)));
}

static inline int cont_score(int ply, int pc, int to) {
    int s = 0;
    if (ply >= 1 && g_prev_pc[ply] >= 0) s += g_conthist[g_prev_pc[ply]][g_prev_to[ply]][pc][to];
    if (ply >= 2 && g_prev_pc[ply - 1] >= 0) s += g_conthist[g_prev_pc[ply - 1]][g_prev_to[ply - 1]][pc][to];
    return s;
}
static inline void cont_update(int ply, int pc, int to, int bonus) {
    if (ply >= 1 && g_prev_pc[ply] >= 0) hist_upd_s16(g_conthist[g_prev_pc[ply]][g_prev_to[ply]][pc][to], bonus);
    if (ply >= 2 && g_prev_pc[ply - 1] >= 0) hist_upd_s16(g_conthist[g_prev_pc[ply - 1]][g_prev_to[ply - 1]][pc][to], bonus / 2);
}

static inline bool check_stop() {
    if (g_stop) return true;
    if (g_max_nodes > 0 && g_nodes >= g_max_nodes) { g_stop = true; return true; }
    if (g_use_time && (g_nodes & 4095) == 0 && std::chrono::steady_clock::now() >= g_deadline) { g_stop = true; return true; }
    return false;
}

static int move_order(const Pos& p, int m, int ttMove, int ply, int prevMove) {
    if (m == ttMove) return 2000000;
    int a = p.mb[mv_from(m)], t = mv_to(m), b = p.mb[t], pr = mv_promo(m);
    if (pr) return 200000 + MAT_VAL[pr] + (b >= 0 ? MAT_VAL[b % 6] : 0);
    if (b >= 0) {
        int cpt = b % 6;
        return 50000 + 16 * MAT_VAL[cpt] - MAT_VAL[a % 6] + g_caphist[a][t][cpt];
    }
    if (a % 6 == 0 && t == p.ep) return 50000 + 1500 + g_caphist[a][t][0];
    if (ply < MAX_PLY) {
        if (m == g_killers[ply][0]) return 32000;
        if (m == g_killers[ply][1]) return 31000;
    }
    if (prevMove && m == g_counter[p.turn][mv_from(prevMove)][mv_to(prevMove)]) return 29000;
    return g_history[p.turn][mv_from(m)][t] + cont_score(ply, a, t);
}

static int qsearch(const Pos& p, int ply, int alpha, int beta, int qd) {
    if (check_stop()) return 0;
    if (ply >= MAX_PLY - 2) return correct_eval(p, eval_raw(p, ply));
    g_nodes++;
    if (p.half >= 100 || is_dead(p)) return 0;

    bool chk = in_check(p, p.turn);
    int stand = -32000;
    if (!chk) {
        stand = correct_eval(p, eval_raw(p, ply));
        if (qd <= 0) return stand;
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
    } else if (qd <= -2) {
        return correct_eval(p, eval_raw(p, ply));
    }

    int moves[256], n = gen_pseudo(p, moves, !chk);
    int scores[256];
    for (int i = 0; i < n; i++) scores[i] = move_order(p, moves[i], 0, ply, 0);

    int best = chk ? -32000 : stand;
    int legalCount = 0;
    Pos q;
    for (int i = 0; i < n; i++) {
        int j = i; for (int z = i + 1; z < n; z++) if (scores[z] > scores[j]) j = z;
        int m = moves[j]; moves[j] = moves[i]; scores[j] = scores[i];

        if (!chk && !mv_promo(m)) {
            int vp = p.mb[mv_to(m)];
            int gain = vp >= 0 ? MAT_VAL[vp % 6] : 100;
            if (stand + gain + 180 < alpha) continue;
            if (!see_ge(p, m, 0)) continue;
        }

        play_move(p, q, m);
        if (in_check(q, p.turn)) continue;
        legalCount++;

        g_ply_pos[ply + 1] = q;
        g_ply_mv[ply + 1] = m;
        g_ply_null[ply + 1] = false;
        g_acc[ply + 1].computed[0] = g_acc[ply + 1].computed[1] = false;

        int v = -qsearch(q, ply + 1, -beta, -alpha, qd - 1);
        if (g_stop) return 0;
        if (v > best) best = v;
        if (v > alpha) {
            alpha = v;
            if (alpha >= beta) break;
        }
    }
    if (chk && legalCount == 0) return -30000 + ply;
    return best;
}

static inline int lmp_limit(int depth, bool improving) {
    static const int base[6] = {0, 6, 10, 15, 22, 32};
    if (depth >= 6) return 1000;
    return improving ? base[depth] : (base[depth] * 2 / 3 + 1);
}

static int negamax(const Pos& p, int depth, int ply, int alpha, int beta, bool allowNull, int prevMove, int excludedMove) {
    if (ply >= MAX_PLY - 2) return correct_eval(p, eval_raw(p, ply));
    g_pv_len[ply] = ply;
    if (check_stop()) return 0;

    bool isRoot = (ply == 0);
    bool isPV = (beta - alpha > 1);
    U64 h = p.key;

    if (!isRoot) {
        // Exact repetition check: g_hist_hashes[0..g_hn-2] are strictly prior to root
        int reps = 0;
        for (int i = 0; i < g_hn - 1; i++) if (g_hist_hashes[i] == h) reps++;
        for (int i = 0; i < ply; i++) if (g_line[i] == h) reps++;
        if (p.half >= 100 || is_dead(p) || reps >= 2) return 0;
        // Also detect 2-fold inside current search line
        for (int i = 0; i < ply; i++) {
            if (g_line[i] == h && (ply - i) >= 4) return 0;
        }
        alpha = std::max(alpha, -30000 + ply);
        beta = std::min(beta, 30000 - ply - 1);
        if (alpha >= beta) return alpha;
    }

    bool chk = in_check(p, p.turn);
    if (chk && ply < MAX_PLY - 8) depth++;
    if (depth <= 0) return qsearch(p, ply, alpha, beta, 10);

    g_nodes++;
    g_line[ply] = h;
    int origAlpha = alpha;

    TTEntry& te = g_tt[h & g_tt_mask];
    bool ttHit = (!excludedMove && te.key == h && (te.flag_age & 3));
    int ttMove = ttHit ? te.move : 0;
    int ttFlag = ttHit ? (te.flag_age & 3) : TT_NONE;
    int ttScore = ttHit ? from_tt(te.score, ply) : 0;

    if (ttHit && !isRoot && !isPV && te.depth >= depth) {
        if (ttFlag == TT_EXACT) return ttScore;
        if (ttFlag == TT_ALPHA && ttScore <= alpha) return alpha;
        if (ttFlag == TT_BETA && ttScore >= beta) return beta;
    }

    int rawEval = -32000;
    int staticEval = -32000;
    if (!chk) {
        rawEval = (ttHit && te.staticEval > -31000) ? te.staticEval : eval_raw(p, ply);
        staticEval = correct_eval(p, rawEval);
    }
    g_static_hist[ply] = staticEval;
    bool improving = (!chk && ply >= 2 && g_static_hist[ply - 2] > -31000 && staticEval > g_static_hist[ply - 2]);

    // IIR
    if (depth >= 4 && !ttMove && !chk && !excludedMove) depth--;

    // RFP (uses CorrHist-adjusted staticEval!)
    if (!isRoot && !isPV && !chk && !excludedMove && depth <= 7 && beta < 29000 && alpha > -29000) {
        int margin = (improving ? 65 : 95) * depth;
        if (staticEval - margin >= beta) return staticEval;
    }

    // Razoring
    if (!isRoot && !isPV && !chk && !excludedMove && depth <= 2 && beta < 29000 && alpha > -29000) {
        if (staticEval + 240 * depth < alpha) {
            int rv = qsearch(p, ply, alpha, beta, 8);
            if (g_stop) return 0;
            if (rv < beta) return rv;
        }
    }

    // Null-Move Pruning (NMP)
    if (!isRoot && !isPV && !excludedMove && allowNull && !chk && depth >= 3 && staticEval >= beta && has_non_pawn(p, p.turn) && ply < MAX_PLY - 6) {
        int R = 3 + depth / 5 + std::min(3, (staticEval - beta) / 200);
        Pos np;
        play_null(p, np);
        g_ply_pos[ply + 1] = np;
        g_ply_mv[ply + 1] = 0;
        g_ply_null[ply + 1] = true;
        g_acc[ply + 1].computed[0] = g_acc[ply + 1].computed[1] = false;
        g_prev_pc[ply + 1] = -1;
        g_prev_to[ply + 1] = 0;
        int v = -negamax(np, depth - 1 - R, ply + 1, -beta, -beta + 1, false, 0, 0);
        if (g_stop) return 0;
        if (v >= beta && v < 29000) return beta;
    }

    int moves[256], n = gen_pseudo(p, moves, false);
    int scores[256];
    for (int i = 0; i < n; i++) scores[i] = move_order(p, moves[i], ttMove, ply, prevMove);

    int best = -32000, bestM = 0;
    int legalCount = 0;
    int quietsTried[64], nQuiets = 0;
    int capsTried[32], nCaps = 0;
    Pos q;

    for (int i = 0; i < n; i++) {
        int j = i; for (int z = i + 1; z < n; z++) if (scores[z] > scores[j]) j = z;
        int m = moves[j]; moves[j] = moves[i]; scores[j] = scores[i];

        if (m == excludedMove) continue;

        bool cap = is_cap(p, m);
        int pr = mv_promo(m);
        bool quiet = !cap && !pr;
        int pc = p.mb[mv_from(m)];
        int t = mv_to(m);

        // Pre-move bad capture SEE pruning (captures cannot give check if pruned rarely, still safe check below)
        if (!isRoot && !isPV && !chk && legalCount > 0 && best > -29000 && cap && !pr && depth <= 4) {
            if (!see_ge(p, m, -80 * depth)) continue;
        }

        play_move(p, q, m);
        if (in_check(q, p.turn)) continue;

        bool givesChk = in_check(q, q.turn);

        // P0 Fix: LMP & Futility Pruning AFTER checking givesChk (never prune checks!), BEFORE NNUE update!
        if (!isRoot && !isPV && !chk && !givesChk && legalCount > 0 && best > -29000 && quiet) {
            if (depth <= 5 && legalCount >= lmp_limit(depth, improving)) continue;
            if (depth <= 5 && staticEval + 100 + 110 * depth <= alpha) continue;
        }

        legalCount++;
        if (bestM == 0) bestM = m;

        // Singular Extensions (SE) + Double / Multi-Cut / Negative Extension
        int ext = 0;
        if (!isRoot && !excludedMove && m == ttMove && depth >= 7 && !chk &&
            te.depth >= depth - 3 && ttFlag != TT_ALPHA && iabs(ttScore) < 28000 && ply < MAX_PLY - 10) {
            int sBeta = ttScore - 2 * depth;
            int sDepth = (depth - 1) / 2;
            int sv = negamax(p, sDepth, ply, sBeta - 1, sBeta, false, prevMove, ttMove);
            if (g_stop) return 0;
            if (sv < sBeta) {
                ext = (!isPV && sv < sBeta - 25) ? 2 : 1;
            } else if (sBeta >= beta) {
                return sBeta; // Multi-Cut
            } else if (ttScore >= beta) {
                ext = -1;     // Negative extension
            }
        }

        // Lazy NNUE mark (NO accumulator work performed here!)
        g_ply_pos[ply + 1] = q;
        g_ply_mv[ply + 1] = m;
        g_ply_null[ply + 1] = false;
        g_acc[ply + 1].computed[0] = g_acc[ply + 1].computed[1] = false;
        g_prev_pc[ply + 1] = pc;
        g_prev_to[ply + 1] = t;

        int newDepth = depth - 1 + ext;
        int v;
        if (legalCount == 1) {
            v = -negamax(q, newDepth, ply + 1, -beta, -alpha, true, m, 0);
        } else {
            int red = 0;
            if (depth >= 3 && legalCount >= 3 && quiet && !chk && !givesChk) {
                red = g_lmr[std::min(63, depth)][std::min(63, legalCount)];
                if (isPV) red = std::max(0, red - 1);
                if (!improving) red++;
                int htot = g_history[p.turn][mv_from(m)][t] + cont_score(ply, pc, t);
                red -= htot / 5000;
                red = std::min(newDepth - 1, std::max(0, red));
            }
            v = -negamax(q, newDepth - red, ply + 1, -alpha - 1, -alpha, true, m, 0);
            if (!g_stop && v > alpha && red > 0)
                v = -negamax(q, newDepth, ply + 1, -alpha - 1, -alpha, true, m, 0);
            if (!g_stop && v > alpha && v < beta)
                v = -negamax(q, newDepth, ply + 1, -beta, -alpha, true, m, 0);
        }

        if (g_stop) return 0;
        if (v > best) {
            best = v;
            bestM = m;
            if (v > alpha) {
                alpha = v;
                g_pv[ply][ply] = m;
                for (int next = ply + 1; next < g_pv_len[ply + 1]; next++) g_pv[ply][next] = g_pv[ply + 1][next];
                g_pv_len[ply] = g_pv_len[ply + 1];
                if (alpha >= beta) {
                    int bonus = depth * depth * 12;
                    if (quiet) {
                        if (g_killers[ply][0] != m) { g_killers[ply][1] = g_killers[ply][0]; g_killers[ply][0] = m; }
                        if (prevMove) g_counter[p.turn][mv_from(prevMove)][mv_to(prevMove)] = m;
                        hist_upd_i32(g_history[p.turn][mv_from(m)][t], bonus);
                        cont_update(ply, pc, t, bonus);
                        for (int qi = 0; qi < nQuiets; qi++) {
                            int qm = quietsTried[qi];
                            int qpc = p.mb[mv_from(qm)], qt = mv_to(qm);
                            hist_upd_i32(g_history[p.turn][mv_from(qm)][qt], -bonus / 2);
                            cont_update(ply, qpc, qt, -bonus / 2);
                        }
                    } else if (cap && !pr) {
                        hist_upd_s16(g_caphist[pc][t][cap_pt(p, m)], bonus);
                        for (int ci = 0; ci < nCaps; ci++) {
                            int cm = capsTried[ci];
                            hist_upd_s16(g_caphist[p.mb[mv_from(cm)]][mv_to(cm)][cap_pt(p, cm)], -bonus / 2);
                        }
                    }
                    break;
                }
            }
        }
        if (quiet && nQuiets < 64) quietsTried[nQuiets++] = m;
        else if (cap && !pr && nCaps < 32) capsTried[nCaps++] = m;
    }

    if (legalCount == 0) return chk ? -30000 + ply : (excludedMove ? alpha : 0);

    if (!excludedMove) {
        uint8_t flag = uint8_t(best <= origAlpha ? TT_ALPHA : best >= beta ? TT_BETA : TT_EXACT);
        uint8_t oldAge = te.flag_age >> 2;
        if (!ttHit || te.key != h || oldAge != g_tt_age || depth >= te.depth || flag == TT_EXACT) {
            te.key = h;
            te.move = bestM;
            te.depth = int8_t(depth);
            te.score = S16(to_tt(best, ply));
            te.staticEval = chk ? S16(-32000) : S16(rawEval);
            te.flag_age = uint8_t((g_tt_age << 2) | flag);
        }
        if (!chk && iabs(best) < 28000 && (!bestM || !is_cap(p, bestM))) {
            if ((flag == TT_EXACT) || (flag == TT_BETA && best > staticEval) || (flag == TT_ALPHA && best < staticEval)) {
                update_corr(p, depth, best - rawEval);
            }
        }
    }
    return best;
}

static int elo_node_cap(int elo) {
    if (elo <= 1100) return 150;
    if (elo <= 1300) return 400;
    if (elo <= 1500) return 1200;
    if (elo <= 1700) return 3500;
    if (elo <= 1900) return 10000;
    if (elo <= 2100) return 30000;
    if (elo <= 2300) return 85000;
    if (elo <= 2500) return 220000;
    return 600000;
}

static U64 perft(const Pos& p, int depth) {
    if (depth == 0) return 1;
    int moves[256], n = gen_pseudo(p, moves, false);
    U64 nodes = 0;
    Pos q;
    for (int i = 0; i < n; i++) {
        play_move(p, q, moves[i]);
        if (in_check(q, p.turn)) continue;
        nodes += (depth == 1) ? 1 : perft(q, depth - 1);
    }
    return nodes;
}

static void go_search(int maxDepth, int movetimeMs, int64_t nodeLimit) {
    if (!g_nnue.loaded) {
        std::cout << "info string ERROR: NNUE not loaded: " << g_eval_file << std::endl;
        std::cout << "bestmove 0000" << std::endl;
        return;
    }
    g_nodes = 0;
    g_stop = false;
    g_tt_age = uint8_t((g_tt_age + 1) & 63);
    std::memset(g_killers, 0, sizeof(g_killers));
    std::memset(g_prev_pc, -1, sizeof(g_prev_pc));
    std::memset(g_prev_to, 0, sizeof(g_prev_to));
    for (int c = 0; c < 2; c++)
        for (int a = 0; a < 64; a++)
            for (int b = 0; b < 64; b++)
                g_history[c][a][b] >>= 1;

    g_max_nodes = nodeLimit;
    if (g_limit_strength) {
        int cap = elo_node_cap(g_uci_elo);
        g_max_nodes = (g_max_nodes > 0) ? std::min<int64_t>(g_max_nodes, cap) : cap;
    }

    auto start = std::chrono::steady_clock::now();
    if (movetimeMs > 0) {
        g_use_time = true;
        g_deadline = start + std::chrono::milliseconds(movetimeMs);
    } else {
        g_use_time = false;
    }

    g_ply_pos[0] = g_game;
    g_ply_mv[0] = 0;
    g_ply_null[0] = false;
    refresh_acc(g_acc[0], g_game);

    int legal[256], nLegal = gen_legal(g_game, legal);
    int bestMove = nLegal ? legal[0] : 0;
    int bestScore = 0;

    if (nLegal == 1) {
        std::cout << "info depth 1 nodes 1 pv " << mv_uci(bestMove) << "\n";
        std::cout << "bestmove " << mv_uci(bestMove) << std::endl;
        return;
    }

    for (int d = 1; d <= std::min(maxDepth, MAX_PLY - 4); d++) {
        int delta = 30;
        int alpha = -32000, beta = 32000;
        if (d >= 5 && bestScore > -28000 && bestScore < 28000) {
            alpha = std::max(-32000, bestScore - delta);
            beta = std::min(32000, bestScore + delta);
        }
        int score;
        while (true) {
            score = negamax(g_game, d, 0, alpha, beta, true, 0, 0);
            if (g_stop) break;
            if (score <= alpha) { alpha = std::max(-32000, alpha - delta); delta *= 2; }
            else if (score >= beta) { beta = std::min(32000, beta + delta); delta *= 2; }
            else break;
        }
        if (g_stop) break;
        bestScore = score;
        if (g_pv_len[0] > 0) bestMove = g_pv[0][0];

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        int64_t nps = (g_nodes * 1000) / std::max<int64_t>(1, ms);
        std::cout << "info depth " << d << " score ";
        if (score > 29000) std::cout << "mate " << ((30000 - score + 1) / 2);
        else if (score < -29000) std::cout << "mate -" << ((30000 + score + 1) / 2);
        else std::cout << "cp " << score;
        std::cout << " nodes " << g_nodes << " nps " << nps << " time " << ms << " pv";
        for (int i = 0; i < g_pv_len[0]; i++) std::cout << " " << mv_uci(g_pv[0][i]);
        std::cout << std::endl;
    }

    std::cout << "bestmove " << mv_uci(bestMove) << std::endl;
}

static void reset_search_tables() {
    std::fill(g_tt.begin(), g_tt.end(), TTEntry{});
    std::memset(g_history, 0, sizeof(g_history));
    std::memset(g_counter, 0, sizeof(g_counter));
    std::memset(g_conthist, 0, sizeof(g_conthist));
    std::memset(g_caphist, 0, sizeof(g_caphist));
    std::memset(g_corr_pawn, 0, sizeof(g_corr_pawn));
    std::memset(g_corr_np, 0, sizeof(g_corr_np));
    reset_finny();
}

int main(int argc, char** argv) {
    init_tables();
    init_lmr();
    alloc_tt(g_hash_mb);
    reset_search_tables();
    parse_fen(START_FEN, g_game);
    g_hist_hashes[0] = g_game.key;
    g_hn = 1;

    if (argc >= 2) g_eval_file = argv[1];
    if (!g_nnue.load(g_eval_file)) {
        std::cerr << "WARNING: NNUE file not loaded at startup: " << g_eval_file << std::endl;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name Knight-NNUE 4.0\n";
            std::cout << "id author Daffaadityp\n";
            std::cout << "option name Hash type spin default 64 min 4 max 512\n";
            std::cout << "option name EvalFile type string default knight-nnue.bin\n";
            std::cout << "option name UCI_LimitStrength type check default false\n";
            std::cout << "option name UCI_Elo type spin default 2200 min 1000 max 2800\n";
            std::cout << "uciok" << std::endl;
        } else if (cmd == "isready") {
            if (!g_nnue.loaded && !g_nnue.load(g_eval_file)) {
                std::cout << "info string ERROR: failed to load NNUE " << g_eval_file << std::endl;
            }
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            ss >> tok;
            while (ss >> tok && tok != "value") {
                if (!name.empty()) name += " ";
                name += tok;
            }
            std::getline(ss, val);
            if (!val.empty() && val[0] == ' ') val.erase(0, 1);
            if (name == "Hash") { g_hash_mb = std::stoi(val); alloc_tt(g_hash_mb); }
            else if (name == "EvalFile") { g_eval_file = val; g_nnue.load(g_eval_file); reset_finny(); }
            else if (name == "UCI_LimitStrength") { g_limit_strength = (val == "true" || val == "1"); }
            else if (name == "UCI_Elo") { g_uci_elo = std::max(1000, std::min(2800, std::stoi(val))); }
        } else if (cmd == "ucinewgame") {
            parse_fen(START_FEN, g_game);
            g_hist_hashes[0] = g_game.key;
            g_hn = 1;
            reset_search_tables();
        } else if (cmd == "position") {
            std::string kind;
            ss >> kind;
            Pos tmp;
            if (kind == "startpos") {
                parse_fen(START_FEN, g_game);
            } else if (kind == "fen") {
                std::string fen, t;
                while (ss >> t && t != "moves") {
                    if (!fen.empty()) fen += " ";
                    fen += t;
                }
                parse_fen(fen, g_game);
                if (t == "moves") {
                    g_hn = 1;
                    g_hist_hashes[0] = g_game.key;
                    std::string ms;
                    while (ss >> ms) {
                        play_move(g_game, tmp, parse_uci_mv(ms));
                        g_game = tmp;
                        if (g_hn < 2048) g_hist_hashes[g_hn++] = g_game.key;
                    }
                    continue;
                }
            }
            g_hn = 1;
            g_hist_hashes[0] = g_game.key;
            std::string t;
            if (ss >> t && t == "moves") {
                std::string ms;
                while (ss >> ms) {
                    play_move(g_game, tmp, parse_uci_mv(ms));
                    g_game = tmp;
                    if (g_hn < 2048) g_hist_hashes[g_hn++] = g_game.key;
                }
            }
        } else if (cmd == "go") {
            int maxDepth = 40, movetimeMs = 0, wtime = 0, btime = 0, winc = 0, binc = 0;
            int64_t nodeLimit = -1;
            std::string t;
            while (ss >> t) {
                if (t == "perft") {
                    int pd = 1; ss >> pd;
                    auto t0 = std::chrono::steady_clock::now();
                    U64 pn = perft(g_game, pd);
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "perft " << pd << " nodes " << pn << " time " << ms << "ms" << std::endl;
                    goto next_cmd;
                }
                else if (t == "depth") ss >> maxDepth;
                else if (t == "movetime") ss >> movetimeMs;
                else if (t == "nodes") ss >> nodeLimit;
                else if (t == "wtime") ss >> wtime;
                else if (t == "btime") ss >> btime;
                else if (t == "winc") ss >> winc;
                else if (t == "binc") ss >> binc;
            }
            if (movetimeMs == 0 && nodeLimit < 0 && (wtime || btime)) {
                int rem = g_game.turn ? btime : wtime;
                int inc = g_game.turn ? binc : winc;
                movetimeMs = std::max(50, std::min(rem / 4, rem / 25 + inc * 7 / 10));
            }
            if (movetimeMs == 0 && nodeLimit < 0 && maxDepth == 40) movetimeMs = 1000;
            go_search(maxDepth, movetimeMs, nodeLimit);
        } else if (cmd == "stop") {
            g_stop = true;
        } else if (cmd == "quit") {
            break;
        }
        next_cmd:;
    }
    return 0;
}
