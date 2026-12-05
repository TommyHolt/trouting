/* GPU side of the guide (see gpu.h): the exact cost from every cell of the search
 * box to the nearest target, as a wave over 16x16 tiles from the targets.
 *
 * h is INFINITY everywhere between searches; a search sets its targets to 0 and
 * wakes their tiles. An active tile loads itself (all layers, plus a one-cell rim)
 * into local memory, working out each cell's step cost from the mirrored state
 * exactly as core.c's track_ok / via_ok do, relaxes until nothing changes, writes
 * back, and wakes the neighbours whose shared edge changed. When no tile is
 * active, h is exact over the cells that matter.
 *
 * The graph is the search's, relaxed (no turn costs, no width changes, a cell
 * costs what its cheaper width costs), so h never exceeds the real cost: A* stays
 * exact with it. Bound: once a source has a value, cells that couldn't be on a
 * path within (1 + slack) of it are left at INFINITY.
 *
 * LMAX (layers) is set when the program is built.
 */
/* the same rounding on every GPU (no fused multiply-add): the same guide, so the same routes */
#pragma OPENCL FP_CONTRACT OFF
#define TS 16
#define R (TS + 2)
#define SQ2 1.41421356f
#define M_SRC 1
#define M_TGT 2
#define M_OWN 4
#define M_NOVIA 8
#define M_OWN2 16
#define M_NECK 32
enum { GP_NET, GP_CC, GP_KT, GP_KT2, GP_KV, GP_S, GP_HARD, GP_NECKREG, GP_GEN, GP_X0, GP_Y0, GP_X1, GP_Y1,
       GP_SX0, GP_SY0, GP_SX1, GP_SY1, GP_TOX, GP_TOY, GP_TI, GP_TI2, GP_TV, GP_NI };
enum { GF_THR, GF_THR2, GF_VTHR, GF_MULT0, GF_MULT1, GF_PRES, GF_VIACOST, GF_MINLC, GF_SLACK, GF_NF };

typedef struct {
    __global const uchar *r1, *r2; __global const ushort *n1;   /* see gpu.h: ranks, not distances */
    __global const uchar *vb; __global const uchar *occt, *occt2, *occv;
    __global const float *hist; __global const uint *mk;
    __constant const int *ip; __constant const float *fp; __constant const float *lc;
} st_t;

inline uint mk(const st_t *s, int v) { uint w = s->mk[v]; return (w >> 8) == (uint)s->ip[GP_GEN] ? (w & 0xFF) : 0; }

/* the distance >= threshold test of core.c's static_ok, as rank >= the threshold's index */
inline int static_ok(const st_t *s, int v, int ti)
{
    int r = s->n1[v] == (ushort)s->ip[GP_NET] ? s->r2[v] : s->r1[v];
    return r >= ti;
}

/* the cheaper width's cost per unit length of a step into v, or INFINITY */
inline float cell_w(const st_t *s, int v, int l)
{
    uint m = mk(s, v);
    float best = INFINITY, base = s->lc[l] * (1.0f + s->hist[v]);
    int hard = s->ip[GP_HARD];
    if (static_ok(s, v, s->ip[GP_TI]) || (m & M_OWN)) {
        int o = s->occt[v];
        if (!(hard && o)) best = s->fp[GF_MULT0] * base * (1.0f + s->fp[GF_PRES] * o);
    }
    if (s->ip[GP_S] == 2 && ((m & M_OWN2) || ((!s->ip[GP_NECKREG] || (m & M_NECK)) && static_ok(s, v, s->ip[GP_TI2])))) {
        int o = s->occt2[v];
        if (!(hard && o)) best = fmin(best, s->fp[GF_MULT1] * base * (1.0f + s->fp[GF_PRES] * o));
    }
    return best;
}

inline float via_c(const st_t *s, int xy, int WH)
{
    int o = 0;
    float hs = 0;
    for (int l = 0; l < LMAX; l++) {
        int v = l * WH + xy;
        if (s->vb[v] || (mk(s, v) & M_NOVIA) || !static_ok(s, v, s->ip[GP_TV])) return INFINITY;
        o = max(o, (int)s->occv[v]);
        hs += s->hist[v];
    }
    if (s->ip[GP_HARD] && o) return INFINITY;
    return s->fp[GF_VIACOST] * (1.0f + hs / LMAX) * (1.0f + s->fp[GF_PRES] * o);
}

__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void tile_relax(__global float *h, __global const uchar *D1, __global const uchar *D2, __global const ushort *N1,
                __global const uchar *vb, __global const uchar *occ, __global const float *hist,
                __global const uint *mkw, __constant const float *lc,
                __constant const int *ip, __constant const float *fp,
                __global const uchar *act, __global uchar *nact, __global int *any, __global int *best, __global int *rect,
                int maxit, int W, int H)
{
    int tx = ip[GP_TOX] + get_group_id(0), ty = ip[GP_TOY] + get_group_id(1), ntx = (W + TS - 1) / TS;
    if (!act[ty * ntx + tx]) return;
    const int WH = W * H, N = WH * LMAX, cc = ip[GP_CC];
    st_t s = {D1 + cc * N, D2 + cc * N, N1 + cc * N, vb, occ + ip[GP_KT] * N, occ + ip[GP_KT2] * N, occ + ip[GP_KV] * N,
              hist, mkw, ip, fp, lc};
    const int bx0 = ip[GP_X0], by0 = ip[GP_Y0], bx1 = ip[GP_X1], by1 = ip[GP_Y1];
    __local float lh[LMAX][R][R], lw[LMAX][R][R];
    __local int ch[3], edge[8];
    int lx = get_local_id(0), ly = get_local_id(1), li = ly * TS + lx;
    int x0 = tx * TS - 1, y0 = ty * TS - 1;
    for (int k = li; k < R * R; k += TS * TS) {
        int rx = k % R, ry = k / R, x = x0 + rx, y = y0 + ry;
        int in = x >= bx0 && y >= by0 && x <= bx1 && y <= by1;
        for (int l = 0; l < LMAX; l++) {
            int v = l * WH + y * W + x;
            lh[l][ry][rx] = in ? h[v] : INFINITY;
            lw[l][ry][rx] = in ? cell_w(&s, v, l) : INFINITY;
        }
    }
    if (li < 8) edge[li] = 0;
    if (li == 0) ch[0] = 0;
    int x = x0 + 1 + lx, y = y0 + 1 + ly, in = x >= bx0 && y >= by0 && x <= bx1 && y <= by1;
    float c = in && LMAX > 1 ? via_c(&s, y * W + x, WH) : INFINITY;
    uint tg = 0, sr = 0;
    float h0[LMAX];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int l = 0; l < LMAX; l++) {
        h0[l] = lh[l][ly + 1][lx + 1];
        if (in) {
            uint m = mk(&s, l * WH + y * W + x);
            if (m & M_TGT) tg |= 1u << l;
            if (m & M_SRC) sr |= 1u << l;
        }
    }
    /* the bound: the least a path from a source to here can cost, plus h, must stay within it */
    float bnd = as_float(*best) * (1.0f + fp[GF_SLACK]);
    int ddx = x < ip[GP_SX0] ? ip[GP_SX0] - x : x > ip[GP_SX1] ? x - ip[GP_SX1] : 0;
    int ddy = y < ip[GP_SY0] ? ip[GP_SY0] - y : y > ip[GP_SY1] ? y - ip[GP_SY1] : 0;
    float lim = bnd - fp[GF_MINLC] * ((float)abs(ddx - ddy) + SQ2 * (float)min(ddx, ddy));
    int it;
    for (it = 0; it < maxit; it++) {
        if (li == 0) ch[(it + 1) % 3] = 0;
        if (in)
            for (int l = 0; l < LMAX; l++) {
                if (((tg >> l) & 1) || isinf(lw[l][ly + 1][lx + 1])) continue;
                float b = lh[l][ly + 1][lx + 1];
                for (int dy = 0; dy <= 2; dy++)
                    for (int dx = 0; dx <= 2; dx++) {
                        if (dx == 1 && dy == 1) continue;
                        b = fmin(b, (((dx ^ 1) & (dy ^ 1)) ? SQ2 : 1.0f) * lw[l][ly + dy][lx + dx] + lh[l][ly + dy][lx + dx]);
                    }
                if (!isinf(c))
                    for (int l2 = 0; l2 < LMAX; l2++)
                        if (l2 != l && !isinf(lw[l2][ly + 1][lx + 1])) b = fmin(b, c + lh[l2][ly + 1][lx + 1]);
                if (b < lh[l][ly + 1][lx + 1] && b <= lim) { lh[l][ly + 1][lx + 1] = b; ch[it % 3] = 1; }
            }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!ch[it % 3]) break;
    }
    int changed = 0;
    float sbest = INFINITY;
    if (in)
        for (int l = 0; l < LMAX; l++) {
            float v = lh[l][ly + 1][lx + 1];
            if (v < h0[l]) {
                h[l * WH + y * W + x] = v; changed = 1;
                if ((sr >> l) & 1) sbest = fmin(sbest, v);
            }
        }
    if (!isinf(sbest)) atomic_min(best, as_int(sbest));
    if (changed) {
        int w_ = lx == 0, e_ = lx == TS - 1, n_ = ly == 0, s_ = ly == TS - 1;
        if (w_) edge[0] = 1;
        if (e_) edge[1] = 1;
        if (n_) edge[2] = 1;
        if (s_) edge[3] = 1;
        if (w_ && n_) edge[4] = 1;
        if (e_ && n_) edge[5] = 1;
        if (w_ && s_) edge[6] = 1;
        if (e_ && s_) edge[7] = 1;
    }
    __local int anych;
    if (li == 0) anych = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (changed) anych = 1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (li == 0) {
        if (anych) {
            atomic_min(&rect[0], tx * TS); atomic_min(&rect[1], ty * TS);
            atomic_max(&rect[2], min(tx * TS + TS - 1, W - 1)); atomic_max(&rect[3], min(ty * TS + TS - 1, H - 1));
        }
        const int ex[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, ey[8] = {0, 0, -1, 1, -1, -1, 1, 1};
        int nty = (H + TS - 1) / TS, a = 0;
        for (int k = 0; k < 8; k++) {
            int nx = tx + ex[k], ny = ty + ey[k];
            if (edge[k] && nx >= 0 && ny >= 0 && nx < ntx && ny < nty) { nact[ny * ntx + nx] = 1; a = 1; }
        }
        if (it == maxit) { nact[ty * ntx + tx] = 1; a = 1; }
        if (a) *any = 1;
    }
}

/* the targets: h = 0 (inside the box), their tiles (and those around) awake, the rectangle grown */
__kernel void seed_targets(__global float *h, __global const int *idx, int n, __constant const int *ip,
                           __global uchar *act, __global int *rect, int W, int H)
{
    int i = get_global_id(0);
    if (i >= n) return;
    int v = idx[i], WH = W * H, xy = v % WH, x = xy % W, y = xy / W;
    if (x < ip[GP_X0] || x > ip[GP_X1] || y < ip[GP_Y0] || y > ip[GP_Y1]) return;
    h[v] = 0.0f;
    /* its tile and the ones around it: a target on a tile's edge must wake the tile across
       the edge itself (it never "changes", so the edge rule below wouldn't) */
    int ntx = (W + TS - 1) / TS, nty = (H + TS - 1) / TS, tx = x / TS, ty = y / TS;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
            if (tx + dx >= 0 && ty + dy >= 0 && tx + dx < ntx && ty + dy < nty) act[(ty + dy) * ntx + tx + dx] = 1;
    atomic_min(&rect[0], x); atomic_min(&rect[1], y); atomic_max(&rect[2], x); atomic_max(&rect[3], y);
}

/* back to INFINITY over a rectangle, all layers */
__kernel void clear_rect(__global float *h, int x0, int y0, int x1, int y1, int W, int H)
{
    int x = x0 + get_global_id(0), y = y0 + get_global_id(1);
    if (x > x1 || y > y1) return;
    for (int l = 0; l < LMAX; l++) h[l * W * H + y * W + x] = INFINITY;
}

__kernel void init_inf(__global float *h, int n) { int i = get_global_id(0); if (i < n) h[i] = INFINITY; }
__kernel void clear8(__global uchar *a, int n) { int i = get_global_id(0); if (i < n) a[i] = 0; }
__kernel void occ_set(__global uchar *occ, __global const int *idx, __global const uchar *val, int n)
{ int i = get_global_id(0); if (i < n) occ[idx[i]] = val[i]; }
__kernel void hist_set(__global float *hist, __global const int *idx, __global const float *val, int n)
{ int i = get_global_id(0); if (i < n) hist[idx[i]] = val[i]; }
/* mk = generation << 8 | bits */
__kernel void mark(__global uint *mk, __global const int *idx, int n, uint gen, uint bit)
{
    int i = get_global_id(0);
    if (i >= n) return;
    int v = idx[i];
    uint w = mk[v];
    if ((w >> 8) != gen) w = gen << 8;
    mk[v] = w | bit;
}
