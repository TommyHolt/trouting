/* Trouting's hot loop: grid A* with negotiated congestion (PathFinder) costs,
 * and the occupancy bookkeeping that makes nets "see" each other.
 *
 * The grid: L copper layers of W x H cells, node = l*W*H + y*W + x.
 *
 * Static copper (pads, board edge, keepouts, holes, locked tracks) is a hard
 * block, precomputed in Python as, per node: d1 = distance (mm, minus the
 * clearance) to the nearest copper, n1 = its net, d2 = the same for the
 * nearest copper of any other net. There is a set for each clearance class
 * (the larger of the item's and the net's clearance is taken off); g_begin
 * picks the one for the net being routed. A net may put a track centreline
 * on a node when (n1 == net ? d2 : d1) >= its threshold (half width + margin).
 *
 * Other nets' routed copper is soft: each routed net stamps, into occ[k], a
 * band around its copper as wide as the spacing a shape of class k must keep
 * from it (class = a track width or a via diameter). So "may a track of
 * class k go here" is a single lookup: occ[k][node] counts the other nets in
 * the way. Overlap is allowed but costs more each iteration, plus a history
 * cost that remembers where the fights were: nets that have alternatives
 * move away, the one that needs the spot keeps it.
 *
 * Neck-down: a net may have a second, narrower track width. The search then
 * runs over two states per node (wide, narrow); narrow steps cost neck_cost
 * times more, so a track narrows only where the full width doesn't fit or
 * costs more than going thin (between fine-pitch pins, say). Search node
 * u = s*N + v, s = 1 for narrow.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

/* sc: the search generation that set g (24 bits) and how the search got here (8 bits:
 * 0-7 a step in direction d, P_SWITCH a change of width, P_VIA + l a via from layer l,
 * P_NONE a source). 8 bytes a state, not 12: memory per cell is what limits how many
 * setups run at once on a big board. */
typedef struct { float g; uint32_t sc; } snode_t;
enum { P_SWITCH = 8, P_VIA = 16, P_NONE = 255 };
#define GEN_MAX (1u << 24)
/* gm: the net-marking generation (24 bits) and the mark (8 bits) */
typedef struct { uint32_t gm; } mnode_t;
static const int PDX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, PDY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
typedef struct { float f, g; int32_t n; } hent_t;

typedef struct {
    int W, H, L, K;
    int64_t N;                 /* nodes = L*W*H */
    const float *D1, *D2;   /* C sets of L*W*H */
    const int32_t *N1;
    const float *d1, *d2;   /* the set in use */
    const int32_t *n1;
    int C;
    const uint8_t *via_block;
    uint16_t *occ;          /* K*N */
    float *hist;            /* N */
    float layer_cost[32];
    /* search scratch, 2*N: (state, node); what a step reads together is stored together */
    snode_t *sn;
    mnode_t *mk;            /* mark: 1 source, 2 target, 4 own copper (always allowed), 8 no via,
                               16 own copper for a narrow track, 32 a narrow track may go here */
    uint16_t *stamp_gen;
    uint32_t gen, sgen;
    uint32_t qgen;          /* search generation: in sn[].sc (a call may search more than once) */
    hent_t *seeds; int64_t nseeds, cseeds;
    int keepseeds;      /* 1: g_route1 reuses the seeds it kept last time (a second run of the same search) */
    int neck_region;
    float lane_mult;        /* a step onto an M_LANE node: this much of its length cost (1: no lanes) */
    uint32_t tgt_layers;
    void *gpu;              /* gpu.h, when there's a GPU guide */    /* bit l: a target on layer l (the estimate adds a via where there's none) */        /* narrow tracks only where marked M_NECK (else anywhere) */
    /* heap */
    hent_t *he;
    int64_t hcap, hlen;
    int64_t npop;           /* heap pops, all searches: the CPU's work (gpu.h compares its rate) */
} grid_t;

enum { M_SRC = 1, M_TGT = 2, M_OWN = 4, M_NOVIA = 8, M_OWN2 = 16, M_NECK = 32, M_LANE = 64 };

#include "gpu.h"

grid_t *g_new(int W, int H, int L, int K, int C, const float *d1, const float *d2, const int32_t *n1,
              const uint8_t *via_block, const float *layer_cost)
{
    grid_t *G = calloc(1, sizeof *G);
    G->W = W; G->H = H; G->L = L; G->K = K; G->C = C;
    G->N = (int64_t)L * W * H;
    G->D1 = d1; G->D2 = d2; G->N1 = n1; G->via_block = via_block;
    G->d1 = d1; G->d2 = d2; G->n1 = n1;
    for (int l = 0; l < L && l < 32; l++) G->layer_cost[l] = layer_cost[l];
    G->occ = calloc((size_t)K * G->N, sizeof *G->occ);
    G->hist = calloc(G->N, sizeof *G->hist);
    G->sn = calloc(2 * G->N, sizeof *G->sn);
    G->mk = calloc(G->N, sizeof *G->mk);
    G->stamp_gen = calloc(G->N, sizeof *G->stamp_gen);
    G->hcap = 1 << 20;
    G->he = malloc(G->hcap * sizeof *G->he);
    return G;
}

void g_free(grid_t *G)
{
    gpu_free(G);
    free(G->occ); free(G->hist); free(G->sn); free(G->mk); free(G->stamp_gen); free(G->he); free(G->seeds);
    free(G);
}

uint16_t *g_occ(grid_t *G) { return G->occ; }
float *g_hist(grid_t *G) { return G->hist; }

/* a new search generation (all sn[] entries become unset) */
static void qnext(grid_t *G)
{
    G->qgen++;
    if (G->qgen >= GEN_MAX) { for (int64_t i = 0; i < 2 * G->N; i++) G->sn[i].sc = 0; G->qgen = 1; }
}

/* ---- heap ----
 * Ordered by (f, -g, node): a total order, so the order any two entries come out in
 * doesn't depend on what else is in the queue (the GPU guide's pruning relies on it).
 * Of equal estimates the one further along comes first (the usual A* tie-break: it
 * heads for the target instead of widening the front), then the lower node. */
static inline int hless(const hent_t *a, const hent_t *b) { return a->f < b->f || (a->f == b->f && (a->g > b->g || (a->g == b->g && a->n < b->n))); }

static void hpush(grid_t *G, float f, float g, int32_t n)
{
    if (G->hlen == G->hcap) {
        G->hcap *= 2;
        G->he = realloc(G->he, G->hcap * sizeof *G->he);
    }
    const hent_t e = {f, g, n};
    int64_t i = G->hlen++;
    while (i > 0) {
        int64_t p = (i - 1) / 2;
        if (!hless(&e, &G->he[p])) break;
        G->he[i] = G->he[p]; i = p;
    }
    G->he[i] = e;
}

static int32_t hpop(grid_t *G, float *f)
{
    int32_t top = G->he[0].n;
    G->npop++;
    *f = G->he[0].f;
    hent_t last = G->he[--G->hlen];
    int64_t i = 0, n = G->hlen;
    for (;;) {
        int64_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && hless(&G->he[c + 1], &G->he[c])) c++;
        if (!hless(&G->he[c], &last)) break;
        G->he[i] = G->he[c]; i = c;
    }
    if (n) G->he[i] = last;
    return top;
}

static inline uint32_t mk(const grid_t *G, int64_t v) { return (G->mk[v].gm >> 8) == G->gen ? (G->mk[v].gm & 255) : 0; }

/* the search node sv came from (-1: a source) */
static inline int64_t parent_of(const grid_t *G, int64_t sv)
{
    int code = G->sn[sv].sc & 255;
    if (code == P_NONE) return -1;
    const int64_t N = G->N, WH = (int64_t)G->W * G->H;
    int s = sv >= N;
    int64_t n0 = sv - s * N;
    if (code < 8) {
        int64_t xy = n0 % WH;
        int x = xy % G->W, y = xy / G->W;
        return s * N + (n0 / WH) * WH + (int64_t)(y - PDY[code]) * G->W + (x - PDX[code]);
    }
    if (code == P_SWITCH) return (1 - s) * N + n0;
    return s * N + (int64_t)(code - P_VIA) * WH + n0 % WH;
}

static inline int static_ok(const grid_t *G, int64_t v, int net, float thr)
{
    float d = G->n1[v] == net ? G->d2[v] : G->d1[v];
    return d >= thr;
}

static inline int track_ok(const grid_t *G, int64_t v, int net, float thr, int narrow)
{
    if (narrow)
        return (mk(G, v) & M_OWN2) || ((!G->neck_region || (mk(G, v) & M_NECK)) && static_ok(G, v, net, thr));
    return static_ok(G, v, net, thr) || (mk(G, v) & M_OWN);
}

/* Narrow tracks only on cells marked M_NECK (on), or wherever they fit (off). */
void g_neck_region(grid_t *G, int on) { G->neck_region = on; }
/* The net's lane (M_LANE nodes, a differential pair's line): steps on it cost mult of a plain step. */
void g_lane(grid_t *G, float mult) { G->lane_mult = mult; }

static int via_ok(const grid_t *G, int64_t xy, int net, float vthr)
{
    int64_t WH = (int64_t)G->W * G->H;
    for (int l = 0; l < G->L; l++) {
        int64_t v = l * WH + xy;
        if (G->via_block[v] || (mk(G, v) & M_NOVIA)) return 0;
        if (!static_ok(G, v, net, vthr)) return 0;
    }
    return 1;
}

/* Start a search for a net of clearance class cc; then g_mark the srcs (M_SRC),
 * tgts (M_TGT), own (M_OWN), novia (M_NOVIA). */
void g_begin(grid_t *G, int cc)
{
    if (cc < 0 || cc >= G->C) cc = 0;
    G->d1 = G->D1 + cc * G->N; G->d2 = G->D2 + cc * G->N; G->n1 = G->N1 + cc * G->N;
    G->tgt_layers = 0;
    G->lane_mult = 1.0f;
    if (G->gpu) gpu_begin(G);
    G->gen++;
    if (G->gen >= GEN_MAX) { memset(G->mk, 0, G->N * sizeof *G->mk); G->gen = 1; }
    qnext(G);
}

void g_mark(grid_t *G, const int32_t *nodes, int64_t n, int bit)
{
    if (G->gpu && !(bit & M_LANE)) gpu_mark(G, nodes, n, bit);
    for (int64_t i = 0; i < n; i++) {
        int64_t v = nodes[i];
        if ((G->mk[v].gm >> 8) != G->gen) G->mk[v].gm = G->gen << 8;
        G->mk[v].gm |= (uint32_t)bit;
        if (bit & M_TGT) G->tgt_layers |= 1u << (v / ((int64_t)G->W * G->H));
    }
}

/* A* from every source node to the nearest target node.
 * kt / kv: occupancy class of this net's tracks / vias; kt2, thr2: its narrow
 * track's class and threshold, neck_cost: what a narrow step costs more
 * (0: the net has no narrow width), neck_switch: what a change of width costs.
 * turn_cost: a step in another direction than the step before it costs this
 * much more (against zig-zags that are as short as the straight way).
 * thr / vthr: static thresholds (mm) for a track / a via.
 * bbox: x0,y0,x1,y1 (inclusive) the search stays inside; tb: the targets' bbox for the heuristic.
 * Costs, in cells: a step costs its length * layer cost * (1 + hist) * (1 + pres * others),
 * a via via_cost * (1 + hist) * (1 + pres * others).
 * hard: other nets' copper is a wall, not a cost.
 * Writes the path target -> source into out (search nodes s*N + v, at most maxout);
 * returns its length, -1 if no path, -2 if the path didn't fit in out. */
static int64_t g_route1(grid_t *G, int net, int kt, int kv, float thr, float vthr,
                     int kt2, float thr2, float neck_cost, float neck_switch, float turn_cost,
                     float via_cost, float pres, float hmul, int hard,
                     int x0, int y0, int x1, int y1, int tx0, int ty0, int tx1, int ty1,
                     int32_t *out, int64_t maxout)
{
    const int W = G->W, H = G->H, L = G->L;
    const int64_t WH = (int64_t)W * H, N = G->N;
    const uint16_t *occv = G->occ + (int64_t)kv * N;
    const uint16_t *occs[2] = {G->occ + (int64_t)kt * N, G->occ + (int64_t)kt2 * N};
    const float thrs[2] = {thr, thr2}, mult[2] = {1.0f, neck_cost};
    const int S = neck_cost > 0 ? 2 : 1;
    const float SQ2 = 1.41421356f;
    static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    float minlc = 1e9f;
    for (int l = 0; l < L; l++) if (G->layer_cost[l] < minlc) minlc = G->layer_cost[l];
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= W) x1 = W - 1;
    if (y1 >= H) y1 = H - 1;
    /* A track on a layer with no target needs at least one via: add the cheapest a via can cost */
    const uint32_t tl = G->tgt_layers;
#define VT(l) ((void)tl, 0.0f)
#define HEUR(x, y, l) ({ int ddx = (x) < tx0 ? tx0 - (x) : (x) > tx1 ? (x) - tx1 : 0; \
                      int ddy = (y) < ty0 ? ty0 - (y) : (y) > ty1 ? (y) - ty1 : 0; \
                      int mn = ddx < ddy ? ddx : ddy, mx = ddx < ddy ? ddy : ddx; \
                      hmul * minlc * (mx - mn + SQ2 * mn) + VT(l); })

    /* the seeds g_seed queued: kept, since a call may search more than once */
    if (!G->keepseeds) {
        if (G->hlen > G->cseeds) { G->cseeds = G->hlen; G->seeds = realloc(G->seeds, G->cseeds * sizeof *G->seeds); }
        G->nseeds = 0;
        for (int64_t i = 0; i < G->hlen; i++) G->seeds[G->nseeds++] = (hent_t){G->sn[G->he[i].n].g, G->sn[G->he[i].n].g, G->he[i].n};
    }

    /* With a GPU guide (the exact cost to the targets, in a graph a little cheaper than
     * the real one): mode 1, A* led by the guide, finds a path fast and so a bound U on
     * the cost. Mode 2 then runs the plain search (the same order, the same estimate, as
     * mode 0, the CPU's) but never queues a node that can't be on a path within U. Such a
     * node can't change what the plain search does to any node that is within U (a total
     * order in the queue, and the guide being consistent, see to that), so when mode 2
     * finds a path within U it is the very path mode 0 would find, at a fraction of the
     * work. Otherwise (U was too tight) mode 0 runs. The GPU only ever saves time. */
    /* (lanes: the guide doesn't know them, so no guide) */
    const int UF = G->gpu && G->lane_mult == 1.0f && gpu_field(G, net, kt, kt2, kv, S, hard, thr, thr2, vthr, neck_cost, pres, via_cost, minlc, x0, y0, x1, y1);
    int mode = UF ? 1 : 0;
    float U = INFINITY;
#define GHP(v, x, y) (GH(G, v, x, y) * (1.0f - 1e-4f) - 1e-3f)    /* a little under the guide: rounding can't prune too much */
#define ORD(v, x, y, l) (mode == 1 ? GH(G, v, x, y) : HEUR(x, y, l))   /* modes 0, 2, 3: the CPU's order */
#define PRUNE(v, x, y, gv) (mode == 1 ? GH(G, v, x, y) == INFINITY : mode == 2 ? (gv) + GHP(v, x, y) > U : 0)
    int64_t found;
    static int64_t *p2; static int64_t cap2;      /* (debug check) */
    int64_t n2 = 0;
    float g2 = 0;
    for (;;) {
        qnext(G);
        const uint32_t gen = G->qgen;
        G->hlen = 0;
        for (int64_t i = 0; i < G->nseeds; i++) {
            int32_t sv = G->seeds[i].n;
            float g0 = G->seeds[i].f;
            int64_t v = sv % N;
            int xy = v % WH, x = xy % W, y = xy / W;
            if (PRUNE(v, x, y, g0)) continue;
            G->sn[sv].sc = gen << 8 | P_NONE; G->sn[sv].g = g0;
            hpush(G, g0 + ORD(v, x, y, v / WH), g0, sv);
        }
        found = -1;
        float f;
        while (G->hlen) {
            int64_t u = hpop(G, &f);
            if (G->sn[u].sc >> 8 != gen) continue;
            float gu = G->sn[u].g;
            int s = u >= N;
            int64_t n0 = u - s * N;                             /* the grid node */
            int l = n0 / WH, xy = n0 % WH, x = xy % W, y = xy / W;
            if (f > gu + ORD(n0, x, y, l) + 1e-3f) continue;        /* stale */
            if (mk(G, n0) & M_TGT) { found = u; break; }
            const uint16_t *occt = occs[s];
            /* the direction we came in (none after a via, a width change, or at a source) */
            int pdx = 0, pdy = 0;
            { int pc = G->sn[u].sc & 255; if (pc < 8) { pdx = DX[pc]; pdy = DY[pc]; } }
            for (int d = 0; d < 8; d++) {
                int nx = x + DX[d], ny = y + DY[d];
                if (nx < x0 || nx > x1 || ny < y0 || ny > y1) continue;
                int64_t v = l * WH + (int64_t)ny * W + nx;
                if (!track_ok(G, v, net, thrs[s], s)) continue;
                if (hard && occt[v]) continue;
                const float base = (d < 4 ? 1.0f : SQ2) * mult[s] * G->layer_cost[l];
                float c = base * (1.0f + G->hist[v]) * (1.0f + pres * occt[v]);
                /* a lane takes off part of the length, not of what the crowding costs:
                 * a pair still gives way where others need the room */
                if (mk(G, v) & M_LANE) c -= base * (1.0f - G->lane_mult);
                if ((pdx || pdy) && (DX[d] != pdx || DY[d] != pdy)) c += turn_cost;
                float gv = gu + c;
                int64_t sv = s * N + v;
                if (G->sn[sv].sc >> 8 != gen || gv < G->sn[sv].g) {
                    if (PRUNE(v, nx, ny, gv)) continue;
                    G->sn[sv].sc = gen << 8 | (uint32_t)d; G->sn[sv].g = gv;
                    hpush(G, gv + ORD(v, nx, ny, l), gv, sv);
                }
            }
            if (S == 2) {                                    /* change width here */
                int s2 = 1 - s;
                if (track_ok(G, n0, net, thrs[s2], s2) && !(hard && occs[s2][n0])) {
                    float gv = gu + neck_switch * (1.0f + pres * occs[s2][n0]);
                    int64_t sv = s2 * N + n0;
                    if ((G->sn[sv].sc >> 8 != gen || gv < G->sn[sv].g) && !PRUNE(n0, x, y, gv)) {
                        G->sn[sv].sc = gen << 8 | P_SWITCH; G->sn[sv].g = gv;
                        hpush(G, gv + ORD(n0, x, y, l), gv, sv);
                    }
                }
            }
            if (L > 1 && via_ok(G, xy, net, vthr)) {
                int o = 0;
                float hs = 0;
                for (int l2 = 0; l2 < L; l2++) {
                    int64_t v = l2 * WH + xy;
                    if (occv[v] > o) o = occv[v];
                    hs += G->hist[v];
                }
                float c = via_cost * (1.0f + hs / L) * (1.0f + pres * o);
                if (hard && o) goto novia;
                for (int l2 = 0; l2 < L; l2++) {
                    if (l2 == l) continue;
                    int64_t v = l2 * WH + xy;
                    if (!track_ok(G, v, net, thrs[s], s)) continue;
                    float gv = gu + c;
                    int64_t sv = s * N + v;
                    if ((G->sn[sv].sc >> 8 != gen || gv < G->sn[sv].g) && !PRUNE(v, x, y, gv)) {
                        G->sn[sv].sc = gen << 8 | (uint32_t)(P_VIA + l); G->sn[sv].g = gv;
                        hpush(G, gv + ORD(v, x, y, l2), gv, sv);
                    }
                }
            }
        novia:;
        }
        if (mode == 1) {
            if (found >= 0) {
                U = G->sn[found].g * (1.0f + 1e-4f) + 1e-2f;
                /* pruning is only safe where the guide is exact */
                mode = U < ((gpux_t *)G->gpu)->g.bnd ? 2 : 0;
                if (!mode) ((gpux_t *)G->gpu)->g.n_fallback++;
                continue;
            }
            /* the guide is exact until a source has a value: none had one, so there's no path */
            int reach = 0;
            for (int64_t i = 0; i < G->nseeds && !reach; i++) {
                int64_t v = G->seeds[i].n % N; int xy = v % WH;
                reach = GH(G, v, xy % W, xy / W) != INFINITY;
            }
            if (!reach && getenv("TR_GPU_CHECK")) { mode = 4; continue; }
            if (!reach) return -1;
            ((gpux_t *)G->gpu)->g.n_fallback++;
            mode = 0;
            continue;
        }
        if (mode == 2 && !(found >= 0 && G->sn[found].g <= U)) {
            ((gpux_t *)G->gpu)->g.n_fallback++;
            mode = 0;
            continue;
        }
        if (mode == 2 && getenv("TR_GPU_CHECK")) {
            /* debug: run the plain search too and compare */
            n2 = 0;
            for (int64_t v = found; v >= 0; v = parent_of(G, v)) {
                if (n2 == cap2) { cap2 = cap2 ? 2 * cap2 : 4096; p2 = realloc(p2, cap2 * sizeof *p2); }
                p2[n2++] = v;
            }
            g2 = G->sn[found].g;
            mode = 3;      /* = mode 0, then compare */
            continue;
        cmp:;
            static int nbad, nok;
            int64_t n0c = 0, same = 1;
            for (int64_t v = found; v >= 0; v = parent_of(G, v), n0c++)
                if (n0c >= n2 || p2[n0c] != v) same = 0;
            if (n0c != n2) same = 0;
            if (same) nok++;
            else if (nbad++ < 6) {
                fprintf(stderr, "CHECK net %d: pruned g %.4f (%ld nodes), plain g %.4f (%ld nodes), U %.4f, bnd %.4f, ok so far %d\n",
                        net, g2, (long)n2, found >= 0 ? G->sn[found].g : -1.0f, (long)n0c, U, ((gpux_t *)G->gpu)->g.bnd, nok);
                /* along the plain path: is the guide ever above what's left of it? */
                if (found >= 0) {
                    float gT = G->sn[found].g; int shown = 0;
                    for (int64_t v = found; v >= 0 && shown < 5; v = parent_of(G, v)) {
                        int64_t q = v % N; int xy = q % WH, x = xy % W, y = xy / W;
                        float left = gT - G->sn[v].g, h = GH(G, q, x, y);
                        if (h * (1.0f - 1e-4f) - 1e-3f > left) {
                            fprintf(stderr, "   guide too high at node %ld (layer %ld, x %d, y %d, state %d): guide %.4f, real left %.4f, g %.4f\n",
                                    (long)q, (long)(q / WH), x, y, (int)(v >= N), h, left, G->sn[v].g);
                            shown++;
                        }
                    }
                    if (!shown) fprintf(stderr, "   guide never too high on the plain path\n");
                }
            }
            break;
        }
        if (mode == 3) goto cmp;
        if (mode == 4) {
            static int nnp, nnpbad;
            nnp++;
            if (found >= 0 && nnpbad++ < 6) {
                int64_t q = found % N; int xy = q % WH;
                fprintf(stderr, "CHECK net %d: guide said no path, plain search found one (g %.4f, target layer %ld x %d y %d; box %d..%d x %d..%d; %d no-path calls so far)\n",
                        net, G->sn[found].g, (long)(q / WH), xy % W, xy / W, x0, x1, y0, y1, nnp);
                int64_t v = found; int k = 0;
                for (; v >= 0 && k < 400; v = parent_of(G, v), k++) {}
                /* where along the path does the guide turn infinite? */
                int shown = 0;
                for (v = found; v >= 0 && shown < 3; v = parent_of(G, v)) {
                    int64_t q2 = v % N; int xy2 = q2 % WH;
                    float h = GH(G, q2, xy2 % W, xy2 / W);
                    if (h == INFINITY) {
                        fprintf(stderr, "   guide infinite at layer %ld x %d y %d (g %.3f), rect %d..%d x %d..%d\n", (long)(q2 / WH), xy2 % W, xy2 / W,
                                G->sn[v].g, ((gpux_t *)G->gpu)->g.rx0, ((gpux_t *)G->gpu)->g.rx1, ((gpux_t *)G->gpu)->g.ry0, ((gpux_t *)G->gpu)->g.ry1);
                        shown++;
                    }
                }
            }
        }
        break;
    }
    if (found < 0) return -1;
    int64_t n = 0;
    for (int64_t v = found; v >= 0; v = parent_of(G, v)) {
        if (n >= maxout) return -2;
        out[n++] = v;
    }
    return n;
#undef HEUR
#undef VT
#undef GHP
#undef ORD
#undef PRUNE
}

/* g_route1, timed when the GPU could take it (gpu_want / gpu_learn in gpu.h) */
int64_t g_route(grid_t *G, int net, int kt, int kv, float thr, float vthr,
             int kt2, float thr2, float neck_cost, float neck_switch, float turn_cost,
             float via_cost, float pres, float hmul, int hard,
             int x0, int y0, int x1, int y1, int tx0, int ty0, int tx1, int ty1,
             int32_t *out, int64_t maxout)
{
#define ROUTE1 g_route1(G, net, kt, kv, thr, vthr, kt2, thr2, neck_cost, neck_switch, turn_cost, via_cost, pres, hmul, hard, \
                        x0, y0, x1, y1, tx0, ty0, tx1, ty1, out, maxout)
    gpux_t *X = G->gpu;
    const int64_t area = (int64_t)(x1 - x0 + 1) * (y1 - y0 + 1);
    if (!X || !X->on || area < X->g.minbox) return ROUTE1;
    /* how far the nearest source (the queue g_seed filled) is from the targets' box */
    int64_t dist = INT64_MAX;
    {
        const int64_t WH = (int64_t)G->W * G->H;
        for (int64_t i = 0; i < G->hlen; i++) {
            int64_t xy = (G->he[i].n % G->N) % WH;
            int x = xy % G->W, y = xy / G->W;
            int dx = x < tx0 ? tx0 - x : x > tx1 ? x - tx1 : 0, dy = y < ty0 ? ty0 - y : y > ty1 ? y - ty1 : 0;
            int64_t d = dx > dy ? dx : dy;
            if (d < dist) dist = d;
        }
        if (dist == INT64_MAX) dist = 0;
    }
    const int key = lb_key(area, dist);
    const int k0 = X->g.nbusy > 1 ? gpu_others(&X->g, 0) : 0;   /* on the GPU now */
    const int64_t pop0 = G->npop;
    const int w = gpu_want(X, key, k0);
    /* timing both ways: every other pair runs the CPU first, so neither run always
       finds the caches warm from the other */
    const int cpu_first = w == 2 && X->flip;
    X->want = w != 0 && !cpu_first;
    X->used = 0;
    X->pairing = w == 2;
    X->t_up = 0;
    X->tf = 0; X->kf = 0;
    double t0 = now_s();
    int64_t r = ROUTE1;
    double dt = now_s() - t0;
    if (w == 2 && (X->used || cpu_first)) {   /* and again the other way: the same path, timed */
        X->want = cpu_first;
        X->used = 0;
        G->keepseeds = 1;              /* the first run used up the queue g_seed filled */
        t0 = now_s();
        int64_t r2 = ROUTE1;
        double dt2 = now_s() - t0;
        G->keepseeds = 0;
        if (cpu_first && X->used) gpu_pair(X, key, dt2, dt);
        else if (!cpu_first) gpu_pair(X, key, dt, dt2);
        X->flip = !X->flip;
        X->pairing = 0;            /* (the GPU was busy for a CPU-first pair: none this time) */
        if (r2 != r) fprintf(stderr, "trouting gpu: net %d: %ld cells one way, %ld the other\n", net, (long)r, (long)r2);
        r = r2;
    } else {
        X->pairing = 0;
        if (!w) X->n_cpu++;
        gpu_spent(X, key, dt);
        if (!X->used) cpu_rate(X, k0, G->npop - pop0, dt);
    }
    X->want = 1;
    return r;
#undef ROUTE1
}

/* Seed the search with the source nodes (call after g_begin/g_mark, before g_route).
 * Sources that are not allowed for a track are skipped; a source in another net's
 * way costs what stepping onto it would (hard: it's skipped). Returns how many
 * were seeded. */
int64_t g_seed(grid_t *G, const int32_t *src, int64_t n, int net, float thr, float thr2, int narrow,
            int kt, int kt2, float pres, int hard,
            int tx0, int ty0, int tx1, int ty1, float hmul)
{
    const uint16_t *occs[2] = {G->occ + (int64_t)kt * G->N, G->occ + (int64_t)kt2 * G->N};
    const int64_t WH = (int64_t)G->W * G->H;
    float minlc = 1e9f;
    for (int l = 0; l < G->L; l++) if (G->layer_cost[l] < minlc) minlc = G->layer_cost[l];
    G->hlen = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++)
        for (int s = 0; s <= narrow; s++) {
            int64_t v = src[i];
            if (!track_ok(G, v, net, s ? thr2 : thr, s)) continue;
            int o = occs[s][v];
            if (hard && o) continue;
            int xy = v % WH, x = xy % G->W, y = xy / G->W;
            int ddx = x < tx0 ? tx0 - x : x > tx1 ? x - tx1 : 0;
            int ddy = y < ty0 ? ty0 - y : y > ty1 ? y - ty1 : 0;
            int mn = ddx < ddy ? ddx : ddy, mx = ddx < ddy ? ddy : ddx;
            int64_t sv = s * G->N + v;
            float g0 = G->hist[v] + pres * o;
            G->sn[sv].sc = G->qgen << 8 | P_NONE; G->sn[sv].g = g0;
            hpush(G, g0 + hmul * minlc * (mx - mn + 1.41421356f * mn), g0, sv);
            k++;
        }
    return k;
}

/* Add (sign=+1) or remove (sign=-1) one net's band to every class's occupancy.
 * nodes: the net's track nodes, thin[i]: node i is narrow (NULL: none are);
 * vias: the (layer 0) xy of its vias.
 * rt[k] / rt2[k] / rv[k]: band radius in cells around a track node / a narrow
 * track node / a via, for class k.
 * Each net counts once per cell (the bands of its own nodes are unioned). */
void g_stamp(grid_t *G, const int32_t *nodes, int64_t n, const uint8_t *thin, const int32_t *vias, int64_t nv,
             const float *rt, const float *rt2, const float *rv, int sign)
{
    const int W = G->W, H = G->H, L = G->L;
    const int64_t WH = (int64_t)W * H;
    for (int k = 0; k < G->K; k++) {
        uint16_t *occ = G->occ + (int64_t)k * G->N;
        G->sgen++;
        if (G->sgen > 65535) { memset(G->stamp_gen, 0, G->N * sizeof *G->stamp_gen); G->sgen = 1; }
        for (int pass = 0; pass < 2; pass++) {
            int64_t cnt = pass ? nv : n;
            for (int64_t i = 0; i < cnt; i++) {
                float r = pass ? rv[k] : (thin && thin[i]) ? rt2[k] : rt[k];
                int R = (int)ceilf(r);
                float r2 = r * r;
                int64_t c = pass ? vias[i] : nodes[i];
                int l0 = c / WH, xy = c % WH, cx = xy % W, cy = xy / W;
                int la = pass ? 0 : l0, lb = pass ? L - 1 : l0;
                for (int l = la; l <= lb; l++)
                    for (int dy = -R; dy <= R; dy++) {
                        int y = cy + dy;
                        if (y < 0 || y >= H) continue;
                        for (int dx = -R; dx <= R; dx++) {
                            int x = cx + dx;
                            if (x < 0 || x >= W || dx * dx + dy * dy >= r2) continue;
                            int64_t v = l * WH + (int64_t)y * W + x;
                            if (G->stamp_gen[v] == G->sgen) continue;
                            G->stamp_gen[v] = G->sgen;
                            occ[v] = (uint16_t)(occ[v] + sign);
                            if (G->gpu) gpu_pend(&((gpux_t *)G->gpu)->g, (int64_t)k * G->N + v);
                        }
                    }
            }
        }
    }
}

/* Nodes of a routed (and stamped) net that another net's band covers.
 * Writes them to out; returns how many. Adds hadd to their history if hadd > 0. */
int64_t g_conflicts(grid_t *G, const int32_t *nodes, int64_t n, const uint8_t *thin, const int32_t *vias, int64_t nv,
                 int kt, int kt2, int kv, float hadd, int32_t *out)
{
    const int64_t WH = (int64_t)G->W * G->H;
    const uint16_t *occt = G->occ + (int64_t)kt * G->N, *occt2 = G->occ + (int64_t)kt2 * G->N,
                   *occv = G->occ + (int64_t)kv * G->N;
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++)
        if (((thin && thin[i]) ? occt2 : occt)[nodes[i]] >= 2) {
            out[m++] = nodes[i];
            if (hadd > 0) G->hist[nodes[i]] += hadd;
        }
    for (int64_t i = 0; i < nv; i++)
        for (int l = 0; l < G->L; l++) {
            int64_t v = l * WH + vias[i];
            if (occv[v] >= 2) {
                out[m++] = v;
                if (hadd > 0) G->hist[v] += hadd;
            }
        }
    if (G->gpu && hadd > 0) for (int64_t i = 0; i < m; i++) gpu_hpend(&((gpux_t *)G->gpu)->g, out[i]);
    return m;
}

/* Python changed these occ (indices into all K classes) / hist entries itself: send them. */
void g_gpu_touch_occ(grid_t *G, const int32_t *idx, int64_t n) { if (G->gpu) for (int64_t i = 0; i < n; i++) gpu_pend(&((gpux_t *)G->gpu)->g, idx[i]); }
void g_gpu_touch_hist(grid_t *G, const int32_t *idx, int64_t n) { if (G->gpu) for (int64_t i = 0; i < n; i++) gpu_hpend(&((gpux_t *)G->gpu)->g, idx[i]); }

/* the searches' steps so far (heap pops): their work, the same on any machine */
int64_t g_npop(grid_t *G) { return G->npop; }
