// Knight-NNUE 2.0 — Standalone Native C++20 UCI Chess Engine
// Features: Bitboards, Incremental int16 KNNUE001 (8x768->512)x2->1x8 SCReLU,
//           PVS, Configurable TT Hash, NMP, LMR, RFP, Futility, IIR, Killers/History,
//           Quiescence, Mate Distance Pruning, UCI_LimitStrength & UCI_Elo (Full Strength default).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using U64 = uint64_t;
using S16 = int16_t;
using I32 = int32_t;
using I64 = int64_t;

static inline int pop_lsb(U64& x) { int s = __builtin_ctzll(x); x &= x - 1; return s; }
static inline int popcnt(U64 x) { return __builtin_popcountll(x); }
static inline int iabs(int x) { return x < 0 ? -x : x; }

// ---------------------------------------------------------------------------
// 1. Chess Board & Fast Bitboard Movegen
// ---------------------------------------------------------------------------

struct Pos {
    U64 b[12]{};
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

static void init_tables() {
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

static inline U64 occ(const Pos& p, int c) {
    U64 o = 0;
    for (int k = 0; k < 6; k++) o |= p.b[c * 6 + k];
    return o;
}
static inline int piece_at(const Pos& p, int s) {
    U64 m = 1ULL << s;
    for (int k = 0; k < 12; k++) if (p.b[k] & m) return k;
    return -1;
}
static inline U64 ray_atk(int s, U64 o, int start, int end) {
    U64 a = 0;
    for (int d = start; d < end; d++) {
        U64 r = g_rays[d][s], hit = r & o;
        if (hit) {
            int t = (DR[d] * 8 + DF[d] > 0) ? __builtin_ctzll(hit) : 63 - __builtin_clzll(hit);
            r ^= g_rays[d][t];
        }
        a |= r;
    }
    return a;
}
static inline bool is_attacked(const Pos& p, int s, int c) {
    U64 o = occ(p, 0) | occ(p, 1);
    int k = c * 6;
    return (g_pawn[1 - c][s] & p.b[k]) || (g_knight[s] & p.b[k + 1]) || (g_king[s] & p.b[k + 5]) ||
           (ray_atk(s, o, 0, 4) & (p.b[k + 3] | p.b[k + 4])) ||
           (ray_atk(s, o, 4, 8) & (p.b[k + 2] | p.b[k + 4]));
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

static inline void strip_rights(Pos& p, int s) {
    if (s == 0) p.castle &= ~2;
    if (s == 7) p.castle &= ~1;
    if (s == 56) p.castle &= ~8;
    if (s == 63) p.castle &= ~4;
}

static inline Pos play_move(Pos p, int m) {
    int a = mv_from(m), b = mv_to(m), k = piece_at(p, a), v = piece_at(p, b), c = p.turn, base = c * 6;
    int ep = p.ep;
    p.ep = -1;
    p.half++;
    if (k % 6 == 0 || v >= 0) p.half = 0;
    if (v >= 0) { p.b[v] &= ~(1ULL << b); strip_rights(p, b); }
    p.b[k] &= ~(1ULL << a);
    p.b[base + (mv_promo(m) ? mv_promo(m) : k % 6)] |= 1ULL << b;
    if (k % 6 == 0) {
        if (b == ep && v < 0 && (a & 7) != (b & 7)) p.b[(1 - c) * 6] &= ~(1ULL << (b + (c ? 8 : -8)));
        if (iabs(b - a) == 16) p.ep = (a + b) / 2;
    }
    if (k % 6 == 5) {
        p.castle &= c ? 3 : 12;
        if (iabs(b - a) == 2) {
            int rf = b > a ? a + 3 : a - 4, rt = b > a ? a + 1 : a - 1;
            p.b[base + 3] &= ~(1ULL << rf);
            p.b[base + 3] |= 1ULL << rt;
        }
    }
    if (k % 6 == 3) strip_rights(p, a);
    p.turn = 1 - c;
    p.full += c;
    return p;
}

static inline Pos play_null(const Pos& p) {
    Pos q = p; q.ep = -1; q.half++; q.turn = 1 - p.turn; return q;
}

static void add_if_legal(const Pos& p, int* out, int& n, int a, int b, bool pn = false) {
    if (p.b[(1 - p.turn) * 6 + 5] & (1ULL << b)) return;
    if (pn && (b / 8 == 0 || b / 8 == 7)) {
        for (int q = 1; q <= 4; q++) {
            int m = mk_mv(a, b, q);
            if (!in_check(play_move(p, m), p.turn)) out[n++] = m;
        }
    } else {
        int m = mk_mv(a, b);
        if (!in_check(play_move(p, m), p.turn)) out[n++] = m;
    }
}

static int gen_legal(const Pos& p, int* out) {
    int n = 0, c = p.turn, k = c * 6;
    U64 own = occ(p, c), enemy = occ(p, 1 - c), o = own | enemy;
    for (int t = 0; t < 6; t++) {
        U64 bb = p.b[k + t];
        while (bb) {
            int s = pop_lsb(bb);
            if (t == 0) {
                int step = c ? -8 : 8, b = s + step;
                if (b >= 0 && b < 64 && !(o & (1ULL << b))) {
                    add_if_legal(p, out, n, s, b, true);
                    if (s / 8 == (c ? 6 : 1) && !(o & (1ULL << (b + step)))) add_if_legal(p, out, n, s, b + step, true);
                }
                U64 a = g_pawn[c][s] & enemy;
                if (p.ep >= 0 && (g_pawn[c][s] & (1ULL << p.ep)) && (p.b[(1 - c) * 6] & (1ULL << (p.ep - step)))) a |= 1ULL << p.ep;
                while (a) add_if_legal(p, out, n, s, pop_lsb(a), true);
            } else {
                U64 a = (t == 1 ? g_knight[s] : t == 5 ? g_king[s] : t == 2 ? ray_atk(s, o, 4, 8) : t == 3 ? ray_atk(s, o, 0, 4) : ray_atk(s, o, 0, 8)) & ~own;
                while (a) add_if_legal(p, out, n, s, pop_lsb(a));
                if (t == 5 && s == (c ? 60 : 4) && !in_check(p, c)) {
                    int mask = c ? 4 : 1;
                    if ((p.castle & mask) && (p.b[k + 3] & (1ULL << (s + 3))) && !(o & ((1ULL << (s + 1)) | (1ULL << (s + 2)))) && !is_attacked(p, s + 1, 1 - c))
                        add_if_legal(p, out, n, s, s + 2);
                    if ((p.castle & (mask * 2)) && (p.b[k + 3] & (1ULL << (s - 4))) && !(o & ((1ULL << (s - 1)) | (1ULL << (s - 2)) | (1ULL << (s - 3)))) && !is_attacked(p, s - 1, 1 - c))
                        add_if_legal(p, out, n, s, s - 2);
                }
            }
        }
    }
    return n;
}

static bool is_dead(const Pos& p) {
    if (p.b[0] | p.b[3] | p.b[4] | p.b[6] | p.b[9] | p.b[10]) return false;
    U64 b = p.b[2] | p.b[8], n = p.b[1] | p.b[7];
    if (popcnt(b | n) <= 1) return true;
    return !n && (!(b & 0x55aa55aa55aa55aaULL) || !(b & 0xaa55aa55aa55aa55ULL));
}

static inline U64 mix64(U64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static U64 hash_pos(const Pos& p) {
    U64 h = 0;
    for (int k = 0; k < 12; k++) h ^= mix64(p.b[k] + 0x9e3779b97f4a7c15ULL * (k + 1));
    return h ^ mix64(1234567ULL + p.castle + 16 * p.turn + 32 * (p.ep + 1));
}

static bool parse_fen(const std::string& fen, Pos& p) {
    p = Pos{};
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
            p.b[ptr - PCS] |= 1ULL << (r * 8 + f++);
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
    return true;
}

// ---------------------------------------------------------------------------
// 2. KNNUE001 Incremental int16 Perspective NNUE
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
};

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
    for (int i = 0; i < NNUE_HID; i++) dst[i] = S16(dst[i] + row[i]);
}
static inline void vec_sub(S16* __restrict dst, const S16* __restrict row) {
    for (int i = 0; i < NNUE_HID; i++) dst[i] = S16(dst[i] - row[i]);
}

static void refresh_persp(NnueAcc& acc, const Pos& p, int persp) {
    int ksq = __builtin_ctzll(p.b[persp * 6 + 5]);
    int ksq_c = ksq ^ (persp ? 56 : 0);
    int b = nnue_bucket(ksq_c), mir = nnue_mirror(ksq_c);
    acc.bucket[persp] = b;
    acc.mirror[persp] = mir;
    std::memcpy(acc.s[persp], g_nnue.ftB, NNUE_HID * 2);
    const S16* wb = g_nnue.ftW + size_t(b) * NNUE_INP * NNUE_HID;
    for (int k = 0; k < 12; k++) {
        U64 bb = p.b[k];
        while (bb) {
            int s = pop_lsb(bb);
            vec_add(acc.s[persp], wb + size_t(nnue_feat(persp, k, s, mir)) * NNUE_HID);
        }
    }
}
static inline void refresh_acc(NnueAcc& acc, const Pos& p) {
    refresh_persp(acc, p, 0);
    refresh_persp(acc, p, 1);
}
static void update_acc(const NnueAcc& par, NnueAcc& ch, const Pos& p, const Pos& q, int m) {
    int a = mv_from(m), b = mv_to(m), k = piece_at(p, a), v = piece_at(p, b), c = p.turn, base = c * 6, pr = mv_promo(m);
    bool isEp = (k % 6 == 0 && b == p.ep && v < 0 && (a & 7) != (b & 7));
    int epSq = b + (c ? 8 : -8), epP = (1 - c) * 6;
    bool isCastle = (k % 6 == 5 && iabs(b - a) == 2);
    int rf = b > a ? a + 3 : a - 4, rt = b > a ? a + 1 : a - 1, rookP = base + 3;
    int placed = pr ? (base + pr) : k;
    for (int persp = 0; persp < 2; persp++) {
        int ksq_q = __builtin_ctzll(q.b[persp * 6 + 5]);
        int ksq_c = ksq_q ^ (persp ? 56 : 0);
        int nb = nnue_bucket(ksq_c), nmir = nnue_mirror(ksq_c);
        if (k == persp * 6 + 5 && (nb != par.bucket[persp] || nmir != par.mirror[persp])) {
            refresh_persp(ch, q, persp);
            continue;
        }
        ch.bucket[persp] = par.bucket[persp];
        ch.mirror[persp] = par.mirror[persp];
        std::memcpy(ch.s[persp], par.s[persp], NNUE_HID * 2);
        int mir = ch.mirror[persp];
        const S16* wb = g_nnue.ftW + size_t(ch.bucket[persp]) * NNUE_INP * NNUE_HID;
        vec_sub(ch.s[persp], wb + size_t(nnue_feat(persp, k, a, mir)) * NNUE_HID);
        if (v >= 0) vec_sub(ch.s[persp], wb + size_t(nnue_feat(persp, v, b, mir)) * NNUE_HID);
        if (isEp) vec_sub(ch.s[persp], wb + size_t(nnue_feat(persp, epP, epSq, mir)) * NNUE_HID);
        vec_add(ch.s[persp], wb + size_t(nnue_feat(persp, placed, b, mir)) * NNUE_HID);
        if (isCastle) {
            vec_sub(ch.s[persp], wb + size_t(nnue_feat(persp, rookP, rf, mir)) * NNUE_HID);
            vec_add(ch.s[persp], wb + size_t(nnue_feat(persp, rookP, rt, mir)) * NNUE_HID);
        }
    }
}

static int eval_nnue(const Pos& p, const NnueAcc& acc) {
    int total = popcnt(occ(p, 0) | occ(p, 1));
    int ob = std::min(NNUE_OB - 1, std::max(0, (total - 2) / 4));
    const S16* stm = acc.s[p.turn];
    const S16* nstm = acc.s[1 - p.turn];
    const S16* ow = g_nnue.outW + size_t(ob) * NNUE_HID * 2;
    I64 sum = g_nnue.outB[ob];
    for (int i = 0; i < NNUE_HID; i++) {
        int v = stm[i]; if (v < 0) v = 0; else if (v > NNUE_QA) v = NNUE_QA;
        sum += I64(v * v) * I64(ow[i]);
    }
    for (int i = 0; i < NNUE_HID; i++) {
        int v = nstm[i]; if (v < 0) v = 0; else if (v > NNUE_QA) v = NNUE_QA;
        sum += I64(v * v) * I64(ow[NNUE_HID + i]);
    }
    return int((sum * NNUE_SCALE) / (I64(NNUE_QA) * NNUE_QA * NNUE_QB));
}

static int eval_classical(const Pos& p) {
    int v = 0;
    for (int k = 0; k < 5; k++) v += (popcnt(p.b[p.turn * 6 + k]) - popcnt(p.b[(1 - p.turn) * 6 + k])) * MAT_VAL[k];
    return v;
}

// ---------------------------------------------------------------------------
// 3. Advanced Native Search (PVS + Hash TT + NMP + LMR + RFP + Futility + IIR)
// ---------------------------------------------------------------------------

enum { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };
struct TTEntry { U64 key = 0; I32 score = 0; I32 move = 0; int8_t depth = -1; uint8_t flag = 0; };

static std::vector<TTEntry> g_tt;
static size_t g_tt_mask = 0;
static int g_killers[64][2];
static int g_history[2][64][64];
static int g_lmr[64][64];
static int g_static_hist[64];
static NnueAcc g_acc[66];
static U64 g_line[66];
static U64 g_hist_hashes[2048];
static int g_hn = 0;
static Pos g_game;

// UCI options
static bool g_limit_strength = false; // false = FULL STRENGTH!
static int g_uci_elo = 2200;
static int g_hash_mb = 64;
static std::string g_eval_file = "knight-nnue.bin";
static std::mt19937 g_rng(2026);

// Search state
static int64_t g_nodes = 0;
static int64_t g_max_nodes = -1;
static std::chrono::steady_clock::time_point g_deadline;
static bool g_use_time = false;
static bool g_stop = false;
static int g_pv[64][64];
static int g_pv_len[64];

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
            g_lmr[d][m] = std::max(0, int(0.75 + std::log(d) * std::log(m) / 2.25));
}

static inline int to_tt(int s, int ply) { return s > 29000 ? s + ply : (s < -29000 ? s - ply : s); }
static inline int from_tt(int s, int ply) { return s > 29000 ? s - ply : (s < -29000 ? s + ply : s); }
static inline bool is_cap(const Pos& p, int m) { return piece_at(p, mv_to(m)) >= 0 || (piece_at(p, mv_from(m)) % 6 == 0 && mv_to(m) == p.ep); }
static inline bool has_non_pawn(const Pos& p, int c) { return (p.b[c * 6 + 1] | p.b[c * 6 + 2] | p.b[c * 6 + 3] | p.b[c * 6 + 4]) != 0; }
static inline int eval_pos(const Pos& p, int ply) { return g_nnue.loaded ? eval_nnue(p, g_acc[ply]) : eval_classical(p); }

static inline bool check_stop() {
    if (g_stop) return true;
    if (g_max_nodes > 0 && g_nodes >= g_max_nodes) { g_stop = true; return true; }
    if (g_use_time && (g_nodes & 2047) == 0 && std::chrono::steady_clock::now() >= g_deadline) { g_stop = true; return true; }
    return false;
}

static int move_order(const Pos& p, int m, int ttMove, int ply) {
    if (m == ttMove) return 2000000;
    int a = piece_at(p, mv_from(m)), b = piece_at(p, mv_to(m)), pr = mv_promo(m);
    if (pr) return 200000 + MAT_VAL[pr] + (b >= 0 ? MAT_VAL[b % 6] : 0);
    if (b >= 0) return 50000 + 16 * MAT_VAL[b % 6] - MAT_VAL[a % 6];
    if (is_cap(p, m)) return 50000 + 1500;
    if (ply < 64) {
        if (m == g_killers[ply][0]) return 10000;
        if (m == g_killers[ply][1]) return 9000;
    }
    return g_history[p.turn][mv_from(m)][mv_to(m)];
}

static int qsearch(const Pos& p, int ply, int alpha, int beta, int qd) {
    if (check_stop()) return 0;
    g_nodes++;
    int moves[256], n = gen_legal(p, moves);
    bool chk = in_check(p, p.turn);
    if (!n) return chk ? -30000 + ply : 0;
    if (p.half >= 100 || is_dead(p)) return 0;
    int stand = eval_pos(p, ply);
    if (ply >= 60 || qd <= 0) return stand;
    if (!chk) {
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
    }
    int scores[256], k = 0;
    for (int i = 0; i < n; i++) {
        int m = moves[i];
        if (!chk && !is_cap(p, m) && !mv_promo(m)) continue;
        moves[k] = m;
        scores[k++] = move_order(p, m, 0, ply);
    }
    if (!k) return stand;
    int best = chk ? -32000 : stand;
    for (int i = 0; i < k; i++) {
        int j = i; for (int z = i + 1; z < k; z++) if (scores[z] > scores[j]) j = z;
        int m = moves[j]; moves[j] = moves[i]; scores[j] = scores[i];
        if (!chk && !mv_promo(m)) {
            int vp = piece_at(p, mv_to(m));
            int gain = vp >= 0 ? MAT_VAL[vp % 6] : 100;
            if (stand + gain + 180 < alpha) continue;
        }
        Pos q = play_move(p, m);
        if (g_nnue.loaded) update_acc(g_acc[ply], g_acc[ply + 1], p, q, m);
        int v = -qsearch(q, ply + 1, -beta, -alpha, qd - 1);
        if (g_stop) return 0;
        if (v > best) best = v;
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }
    return best;
}

static int negamax(const Pos& p, int depth, int ply, int alpha, int beta, bool allowNull) {
    g_pv_len[ply] = ply;
    if (check_stop()) return 0;
    bool isRoot = (ply == 0);
    bool isPV = (beta - alpha > 1);
    U64 h = hash_pos(p);

    if (!isRoot) {
        int reps = 0;
        for (int i = 0; i < g_hn; i++) if (g_hist_hashes[i] == h) reps++;
        for (int i = 0; i < ply; i++) if (g_line[i] == h) reps++;
        if (p.half >= 100 || is_dead(p) || reps >= 2) return 0;
        // Mate distance pruning
        alpha = std::max(alpha, -30000 + ply);
        beta = std::min(beta, 30000 - ply - 1);
        if (alpha >= beta) return alpha;
    }

    bool chk = in_check(p, p.turn);
    if (chk && ply < 56) depth++;
    if (depth <= 0) return qsearch(p, ply, alpha, beta, 8);

    g_nodes++;
    g_line[ply] = h;
    int origAlpha = alpha;

    TTEntry& te = g_tt[h & g_tt_mask];
    int ttMove = 0;
    if (te.key == h && te.flag) {
        ttMove = te.move;
        if (!isRoot && !isPV && te.depth >= depth) {
            int ts = from_tt(te.score, ply);
            if (te.flag == TT_EXACT) return ts;
            if (te.flag == TT_ALPHA && ts <= alpha) return alpha;
            if (te.flag == TT_BETA && ts >= beta) return beta;
        }
    }

    int staticEval = eval_pos(p, ply);
    g_static_hist[ply] = staticEval;
    bool improving = (!chk && ply >= 2 && staticEval > g_static_hist[ply - 2]);

    // Internal Iterative Reduction (IIR)
    if (depth >= 4 && !ttMove && !chk) depth--;

    // Reverse Futility Pruning (RFP)
    if (!isRoot && !isPV && !chk && depth <= 3 && beta < 29000 && alpha > -29000) {
        int margin = (improving ? 85 : 120) * depth;
        if (staticEval - margin >= beta) return staticEval;
    }

    // Null-Move Pruning (NMP)
    if (!isRoot && !isPV && allowNull && !chk && depth >= 3 && staticEval >= beta && has_non_pawn(p, p.turn) && ply < 58) {
        int R = 3 + depth / 6;
        Pos np = play_null(p);
        if (g_nnue.loaded) g_acc[ply + 1] = g_acc[ply];
        int v = -negamax(np, depth - 1 - R, ply + 1, -beta, -beta + 1, false);
        if (g_stop) return 0;
        if (v >= beta && v < 29000) return beta;
    }

    int moves[256], n = gen_legal(p, moves);
    if (!n) return chk ? -30000 + ply : 0;

    int scores[256];
    for (int i = 0; i < n; i++) scores[i] = move_order(p, moves[i], ttMove, ply);

    int best = -32000, bestM = moves[0];
    for (int i = 0; i < n; i++) {
        int j = i; for (int z = i + 1; z < n; z++) if (scores[z] > scores[j]) j = z;
        int m = moves[j]; moves[j] = moves[i]; scores[j] = scores[i];

        bool quiet = !is_cap(p, m) && !mv_promo(m);
        Pos q = play_move(p, m);
        if (g_nnue.loaded) update_acc(g_acc[ply], g_acc[ply + 1], p, q, m);
        bool givesChk = in_check(q, q.turn);

        // Futility pruning on late quiet moves
        if (!isRoot && !isPV && !chk && !givesChk && quiet && depth <= 2 && best > -29000) {
            if (staticEval + (depth == 1 ? 150 : 280) <= alpha) continue;
        }

        int v;
        if (i == 0) {
            v = -negamax(q, depth - 1, ply + 1, -beta, -alpha, true);
        } else {
            int red = 0;
            if (depth >= 3 && i >= 3 && quiet && !chk && !givesChk) {
                red = g_lmr[std::min(63, depth)][std::min(63, i)];
                if (isPV) red = std::max(0, red - 1);
                if (!improving) red++;
                red = std::min(depth - 2, std::max(0, red));
            }
            v = -negamax(q, depth - 1 - red, ply + 1, -alpha - 1, -alpha, true);
            if (!g_stop && v > alpha && red > 0)
                v = -negamax(q, depth - 1, ply + 1, -alpha - 1, -alpha, true);
            if (!g_stop && v > alpha && v < beta)
                v = -negamax(q, depth - 1, ply + 1, -beta, -alpha, true);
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
                    if (quiet && ply < 64) {
                        if (g_killers[ply][0] != m) { g_killers[ply][1] = g_killers[ply][0]; g_killers[ply][0] = m; }
                        int& hs = g_history[p.turn][mv_from(m)][mv_to(m)];
                        hs = std::min(8000, hs + depth * depth);
                    }
                    break;
                }
            }
        }
    }

    te.key = h;
    te.move = bestM;
    te.depth = int8_t(depth);
    te.score = to_tt(best, ply);
    te.flag = uint8_t(best <= origAlpha ? TT_ALPHA : best >= beta ? TT_BETA : TT_EXACT);
    return best;
}

static int elo_node_cap(int elo) {
    // Smooth exponential mapping when UCI_LimitStrength=true (Full Strength disables cap completely)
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

static void go_search(int maxDepth, int movetimeMs, int64_t nodeLimit) {
    g_nodes = 0;
    g_stop = false;
    std::memset(g_killers, 0, sizeof(g_killers));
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

    if (g_nnue.loaded) refresh_acc(g_acc[0], g_game);

    int legal[256], nLegal = gen_legal(g_game, legal);
    int bestMove = nLegal ? legal[0] : 0;
    int bestScore = 0;

    if (nLegal == 1) {
        std::cout << "info depth 1 nodes 1 pv " << mv_uci(bestMove) << "\n";
        std::cout << "bestmove " << mv_uci(bestMove) << std::endl;
        return;
    }

    for (int d = 1; d <= maxDepth; d++) {
        int alpha = -32000, beta = 32000;
        if (d >= 5 && bestScore > -28000 && bestScore < 28000) {
            alpha = bestScore - 50;
            beta = bestScore + 50;
        }
        int score = negamax(g_game, d, 0, alpha, beta, true);
        if (!g_stop && (score <= alpha || score >= beta)) {
            score = negamax(g_game, d, 0, -32000, 32000, true);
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

int main(int argc, char** argv) {
    init_tables();
    init_lmr();
    alloc_tt(g_hash_mb);
    parse_fen(START_FEN, g_game);
    g_hist_hashes[0] = hash_pos(g_game);
    g_hn = 1;

    if (argc >= 2) g_eval_file = argv[1];
    g_nnue.load(g_eval_file);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name Knight-NNUE 2.0\n";
            std::cout << "id author Daffaadityp\n";
            std::cout << "option name Hash type spin default 64 min 4 max 512\n";
            std::cout << "option name EvalFile type string default knight-nnue.bin\n";
            std::cout << "option name UCI_LimitStrength type check default false\n";
            std::cout << "option name UCI_Elo type spin default 2200 min 1000 max 2800\n";
            std::cout << "uciok" << std::endl;
        } else if (cmd == "isready") {
            if (!g_nnue.loaded) g_nnue.load(g_eval_file);
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            ss >> tok; // name
            while (ss >> tok && tok != "value") {
                if (!name.empty()) name += " ";
                name += tok;
            }
            std::getline(ss, val);
            if (!val.empty() && val[0] == ' ') val.erase(0, 1);
            if (name == "Hash") { g_hash_mb = std::stoi(val); alloc_tt(g_hash_mb); }
            else if (name == "EvalFile") { g_eval_file = val; g_nnue.load(g_eval_file); }
            else if (name == "UCI_LimitStrength") { g_limit_strength = (val == "true" || val == "1"); }
            else if (name == "UCI_Elo") { g_uci_elo = std::max(1000, std::min(2800, std::stoi(val))); }
        } else if (cmd == "ucinewgame") {
            parse_fen(START_FEN, g_game);
            g_hist_hashes[0] = hash_pos(g_game);
            g_hn = 1;
            std::fill(g_tt.begin(), g_tt.end(), TTEntry{});
            std::memset(g_history, 0, sizeof(g_history));
        } else if (cmd == "position") {
            std::string kind;
            ss >> kind;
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
                    g_hist_hashes[0] = hash_pos(g_game);
                    std::string ms;
                    while (ss >> ms) {
                        int m = parse_uci_mv(ms);
                        g_game = play_move(g_game, m);
                        if (g_hn < 2048) g_hist_hashes[g_hn++] = hash_pos(g_game);
                    }
                    continue;
                }
            }
            g_hn = 1;
            g_hist_hashes[0] = hash_pos(g_game);
            std::string t;
            if (ss >> t && t == "moves") {
                std::string ms;
                while (ss >> ms) {
                    int m = parse_uci_mv(ms);
                    g_game = play_move(g_game, m);
                    if (g_hn < 2048) g_hist_hashes[g_hn++] = hash_pos(g_game);
                }
            }
        } else if (cmd == "go") {
            int maxDepth = 40, movetimeMs = 0, wtime = 0, btime = 0, winc = 0, binc = 0;
            int64_t nodeLimit = -1;
            std::string t;
            while (ss >> t) {
                if (t == "depth") ss >> maxDepth;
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
    }
    return 0;
}
