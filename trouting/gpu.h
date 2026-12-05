/* Optional GPU guide for g_route (included by core.c).
 *
 * OpenCL is loaded at run time (no headers, no link-time dependency): a machine
 * without a GPU driver runs exactly as before. The GPU keeps a mirror of what a
 * step's cost depends on (the static clearance sets, other nets' bands, history,
 * this search's marks), kept up to date with only what changes. For a large
 * search it computes the exact cost-to-target guide (gpu.cl) over the search box,
 * bounded to where a path could still win, and copies back the rectangle that
 * holds it; A* then uses that as its estimate and expands little more than the
 * path itself.
 */
#ifdef _WIN32
#include <windows.h>
#define DLOPEN(n) (void *)LoadLibraryA(n)
#define DLSYM(h, s) (void *)GetProcAddress((HMODULE)(h), s)
#define GETPID() GetCurrentProcessId()
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#define DLOPEN(n) dlopen(n, RTLD_NOW)
#define DLSYM(h, s) dlsym(h, s)
#define GETPID() getpid()
#endif

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_program, *cl_kernel, *cl_mem, *cl_event;
#define CL_DEVICE_TYPE_GPU 4
#define CL_MEM_READ_WRITE 1
#define CL_MEM_READ_ONLY 4
#define CL_MEM_COPY_HOST_PTR 32
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_DEVICE_NAME 0x102B

#define CLF(ret, name, args) static ret (*name) args;
CLF(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *))
CLF(cl_int, clGetDeviceIDs, (cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *))
CLF(cl_int, clGetDeviceInfo, (cl_device_id, cl_uint, size_t, void *, size_t *))
CLF(cl_context, clCreateContext, (const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *))
CLF(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_ulong, cl_int *))
CLF(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *))
CLF(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id *, const char *, void *, void *))
CLF(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_uint, size_t, void *, size_t *))
CLF(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *))
CLF(cl_mem, clCreateBuffer, (cl_context, cl_ulong, size_t, void *, cl_int *))
CLF(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *))
CLF(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *))
CLF(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *))
CLF(cl_int, clEnqueueWriteBuffer, (cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *))
CLF(cl_int, clEnqueueReadBufferRect, (cl_command_queue, cl_mem, cl_uint, const size_t *, const size_t *, const size_t *, size_t, size_t, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *))
CLF(cl_int, clFinish, (cl_command_queue))
CLF(cl_int, clFlush, (cl_command_queue))
CLF(cl_int, clReleaseMemObject, (cl_mem))

#define TS 16
enum { GP_NET, GP_CC, GP_KT, GP_KT2, GP_KV, GP_S, GP_HARD, GP_NECKREG, GP_GEN, GP_X0, GP_Y0, GP_X1, GP_Y1,
       GP_SX0, GP_SY0, GP_SX1, GP_SY1, GP_TOX, GP_TOY, GP_TI, GP_TI2, GP_TV, GP_NI };
enum { GF_THR, GF_THR2, GF_VTHR, GF_MULT0, GF_MULT1, GF_PRES, GF_VIACOST, GF_MINLC, GF_SLACK, GF_NF };

typedef struct {
    cl_context ctx; cl_command_queue q; cl_program prog;
    cl_kernel krelax, kocc_set, khist_set, kmark, kclear, kclr8, kseed;
    cl_mem R1, R2, N16, vb, occ, hist, mk, h, act[2], any, best, rect, lc, ip, fp, idx, val;
    /* The mirror is kept small (so more processes fit on a GPU) without changing a single
       answer: a step's static test is only ever "distance >= threshold", for a handful of
       thresholds (T, sorted), so the GPU keeps each distance's rank in T (how many of them
       it reaches) instead of the distance; nets as 16 bits, occ as 8 (a count above 255 turns
       the GPU off), and the marks as generation << 8 | bits in one word. */
    float T[255]; int nT;
    uint32_t mgen;
    size_t idxcap, valcap;
    int ntx, nty;
    /* changes waiting to be sent: occ (index into all K classes) and hist entries the
       host changed since the GPU last saw them, each listed once (the bitsets) */
    int32_t *pend; int64_t npend, cpend; uint8_t *pbit;
    int32_t *hpend; int64_t nhpend, chpend; uint8_t *hbit;
    /* the GPU is shared: a search uses it only if one of these locks is free right now */
#ifdef _WIN32
    HANDLE busy[8];
#else
    int busy[8];
#endif
    int nbusy, held;
    int64_t n_busy;
    /* every process with a GPU holds one of these while it lives: how many share it */
#ifdef _WIN32
    HANDLE pres[64];
#else
    int pres[64];
#endif
    int npres, pheld, nproc;
    double t_nproc;
    /* the host copy of the guide (full grid indexing, valid inside rect) */
    float *hh;
    int rx0, ry0, rx1, ry1;
    int sx0, sy0, sx1, sy1;      /* the sources' bbox, from g_mark */
    int64_t minbox;              /* boxes smaller than this stay on the CPU */
    float slack;
    float bnd;                   /* the guide is exact where (least cost from a source) + h <= bnd */
    double t_gpu; int64_t n_gpu, n_fallback;
    char dev[128];
} gpu_t;

static int cl_load(void)
{
    static int done, ok;
    if (done) return ok;
    done = 1;
    const char *libs[] = {"libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL", "OpenCL.dll"};
    void *h = 0;
    for (int i = 0; i < 4 && !h; i++) h = DLOPEN(libs[i]);
    if (!h) return 0;
#define CLG(name) if (!(*(void **)&name = DLSYM(h, #name))) return 0;
    CLG(clGetPlatformIDs) CLG(clGetDeviceIDs) CLG(clGetDeviceInfo) CLG(clCreateContext) CLG(clCreateCommandQueue)
    CLG(clCreateProgramWithSource) CLG(clBuildProgram) CLG(clGetProgramBuildInfo) CLG(clCreateKernel) CLG(clCreateBuffer)
    CLG(clSetKernelArg) CLG(clEnqueueNDRangeKernel) CLG(clEnqueueReadBuffer) CLG(clEnqueueWriteBuffer)
    CLG(clEnqueueReadBufferRect) CLG(clFinish) CLG(clFlush) CLG(clReleaseMemObject)
    ok = 1;
    return 1;
}

#define KARGS(k, ...) do { const void *_v[] = {__VA_ARGS__}; for (unsigned _i = 0; _i < sizeof _v / sizeof *_v; _i += 2) \
        clSetKernelArg(k, _i / 2, (size_t)(intptr_t)_v[_i], _v[_i + 1]); } while (0)
#define KM(b) (void *)sizeof(cl_mem), &(b)
#define KI(x) (void *)sizeof(int), &(x)
#define KL(x) (void *)sizeof(int64_t), &(x)

static void gpu_pend(gpu_t *P, int64_t i)
{
    if (P->pbit[i >> 3] & (1 << (i & 7))) return;
    P->pbit[i >> 3] |= 1 << (i & 7);
    if (P->npend == P->cpend) { P->cpend = P->cpend ? 2 * P->cpend : 1 << 16; P->pend = realloc(P->pend, P->cpend * sizeof *P->pend); }
    P->pend[P->npend++] = (int32_t)i;
}

static void gpu_hpend(gpu_t *P, int64_t i)
{
    if (P->hbit[i >> 3] & (1 << (i & 7))) return;
    P->hbit[i >> 3] |= 1 << (i & 7);
    if (P->nhpend == P->chpend) { P->chpend = P->chpend ? 2 * P->chpend : 1 << 16; P->hpend = realloc(P->hpend, P->chpend * sizeof *P->hpend); }
    P->hpend[P->nhpend++] = (int32_t)i;
}

/* idx (and, for a "set", the values gathered from host) to the GPU */
static void gpu_send_idx(gpu_t *P, const int32_t *idx, int64_t n)
{
    if ((size_t)n * 4 > P->idxcap) {
        if (P->idx) clReleaseMemObject(P->idx);
        P->idxcap = (size_t)n * 8;
        P->idx = clCreateBuffer(P->ctx, CL_MEM_READ_WRITE, P->idxcap, 0, 0);
    }
    clEnqueueWriteBuffer(P->q, P->idx, 1, 0, (size_t)n * 4, idx, 0, 0, 0);
}

static void gpu_send_val(gpu_t *P, const void *v, size_t bytes)
{
    if (bytes > P->valcap) {
        if (P->val) clReleaseMemObject(P->val);
        P->valcap = bytes * 2;
        P->val = clCreateBuffer(P->ctx, CL_MEM_READ_WRITE, P->valcap, 0, 0);
    }
    clEnqueueWriteBuffer(P->q, P->val, 1, 0, bytes, v, 0, 0, 0);
}

static size_t up(size_t n, size_t k) { return (n + k - 1) / k * k; }

static double now_s(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
#endif
}

/* Send what the host changed (the values as they are now) to the GPU. */
static void gpu_set(gpu_t *P, cl_kernel k, cl_mem dst, const void *src, size_t es, int32_t *idx, int64_t n, uint8_t *bits)
{
    if (!n) return;
    char *v = malloc(n * es);
    for (int64_t i = 0; i < n; i++) {
        memcpy(v + i * es, (const char *)src + (size_t)idx[i] * es, es);
        bits[idx[i] >> 3] &= ~(1 << (idx[i] & 7));
    }
    gpu_send_idx(P, idx, n);
    gpu_send_val(P, v, n * es);
    free(v);
    int nn = n;
    KARGS(k, KM(dst), KM(P->idx), KM(P->val), KI(nn));
    size_t g = up(n, 256);
    clEnqueueNDRangeKernel(P->q, k, 1, 0, &g, 0, 0, 0, 0);
}

/* occ as 8 bits; 0 if a count doesn't fit (then the GPU is left alone) */
static int gpu_set_occ(gpu_t *P, const uint16_t *occ, int32_t *idx, int64_t n, uint8_t *bits)
{
    if (!n) return 1;
    uint8_t *v = malloc(n);
    int ok = 1;
    for (int64_t i = 0; i < n; i++) {
        uint16_t o = occ[idx[i]];
        if (o > 255) ok = 0;
        v[i] = (uint8_t)o;
        bits[idx[i] >> 3] &= ~(1 << (idx[i] & 7));
    }
    if (ok) {
        gpu_send_idx(P, idx, n);
        gpu_send_val(P, v, n);
        int nn = n;
        KARGS(P->kocc_set, KM(P->occ), KM(P->idx), KM(P->val), KI(nn));
        size_t g = up(n, 256);
        clEnqueueNDRangeKernel(P->q, P->kocc_set, 1, 0, &g, 0, 0, 0, 0);
    }
    free(v);
    return ok;
}

static int rank_of(const float *T, int nT, float d)   /* how many of T are <= d */
{
    int lo = 0, hi = nT;
    while (lo < hi) { int m = (lo + hi) / 2; if (T[m] <= d) lo = m + 1; else hi = m; }
    return lo;
}

/* thr's index + 1 in T (adding it if new: *grew), or -1 if T can't hold it */
static int thr_index(gpu_t *P, float thr, int *grew)
{
    if (thr != thr) return -1;
    int i = 0;
    while (i < P->nT && P->T[i] < thr) i++;
    if (i < P->nT && P->T[i] == thr) return i + 1;
    if (P->nT == 255) return -1;
    memmove(P->T + i + 1, P->T + i, (P->nT - i) * sizeof *P->T);
    P->T[i] = thr; P->nT++;
    *grew = 1;
    return -2;   /* indices moved: look again */
}

/* the ranks of every distance in T, to the GPU */
static void gpu_ranks(grid_t *G, gpu_t *P)
{
    size_t n = (size_t)G->C * G->N;
    uint8_t *r = malloc(n);
    const float *src[2] = {G->D1, G->D2};
    cl_mem dst[2] = {P->R1, P->R2};
    for (int k = 0; k < 2; k++) {
        for (size_t i = 0; i < n; i++) r[i] = (uint8_t)rank_of(P->T, P->nT, src[k][i]);
        clEnqueueWriteBuffer(P->q, dst[k], 1, 0, n, r, 0, 0, 0);
    }
    free(r);
}

static int gpu_try(gpu_t *P)
{
    if (!P->nbusy) return 1;
    for (int i = 0; i < P->nbusy; i++) {
#ifdef _WIN32
        OVERLAPPED ov = {0};
        if (LockFileEx(P->busy[i], LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) { P->held = i; return 1; }
#else
        if (!flock(P->busy[i], LOCK_EX | LOCK_NB)) { P->held = i; return 1; }
#endif
    }
    return 0;
}

static void gpu_release(gpu_t *P)
{
    if (!P->nbusy) return;
#ifdef _WIN32
    OVERLAPPED ov = {0};
    UnlockFileEx(P->busy[P->held], 0, 1, 0, &ov);
#else
    flock(P->busy[P->held], LOCK_UN);
#endif
}

/* ---- the part that knows the grid (gpu.h is included after grid_t) ---- */
typedef struct { int bit; int64_t n; int32_t *idx; } mlist_t;
/* Each process learns whether the GPU pays (LB_NA > 1: per search size, log2 of the box's
   cells; LB_ND > 1: also by how far the nearest source is from the targets; both 1: one
   answer, all searches pooled, which the long searches dominate as they should). Both ways find
   the same path, so now and then a search runs both ways and the two times are compared
   on the very same search; sg and sc are recent means of those times, and the GPU is
   used where sg < sc (the total time, not the typical ratio, is what counts). The first
   two searches of a kind are timed so; after that one, whenever the searches since have
   taken LB_EXPLORE times what the last such test cost (its slower half). */
typedef struct { double sg, sc; int np; double since, cost; double sa, sf; } lb_t;   /* sa: the A* part of sg, sf: its guide alone on the GPU */
#define LB_DECAY 0.9
#define LB_FIRST 2
#define LB_NA 1
#define LB_ND 1
#define LB_EXPLORE 30.0

typedef struct {
    gpu_t g;
    mlist_t ml[8]; int nml;      /* this search's marks, sent only if the GPU is used */
    int on;                      /* g_gpu_enable */
    int want, used, adapt;       /* this search: may use the GPU / did; learn at all */
    lb_t lb[LB_NA * LB_ND];
    int64_t n_cpu, n_pair;       /* searches given to the CPU by choice; timed both ways */
    int flip;                    /* the next pair runs the CPU first */
    double t_up;                 /* this search's catch-up uploads (changes made while the CPU routed), timed when pairing */
    int pairing;
    int ip[GP_NI]; float fp[GF_NF];
    /* sharing the GPU: a GPU that runs one search at a time makes each search wait for
       the others', and a search sees its own wait, not what it adds to theirs. So each
       process learns how much slower a search is with k others on the GPU: the
       geometric mean of its seconds per box cell for each k, fitted to c (1 + k)^sp
       (sp 0: the GPU runs them side by side; 1: one after another). With k others,
       each of them takes ((k + 1) / k)^sp times as long for this one being there; a
       search timed both ways counts the GPU's time plus that. */
    double cm[17]; int64_t cn[17];   /* by twice the mean of the others on the GPU at its start and end */
    double sp;
    /* and the CPU: a GPU at work can slow every process's CPU searches (one that shares
       the CPU's power) or speed them up (the cores a process waiting on the GPU leaves
       to the others); each process learns its CPU searches' rate (heap pops a second)
       by how many are on the GPU, log rate = a + q k, and a GPU search is charged
       (1 - e^q) of its time for each process searching on the CPU meanwhile: the
       others, (nproc - 1 - k) of them, each this one's share phi of the time on the CPU */
    double rm[17]; int64_t rn[17];
    double q;
    double tcpu, twall, tlast;
    double tf, kf;               /* this search: the guide's seconds, the mean of others */
    int64_t n_shared;            /* GPU searches that had others on the GPU */
} gpux_t;

#define SH_DECAY 0.98
#define SH_MIN 10

/* How many of the other slots are taken (probed; one taken for a moment by this probe
   only sends another process to its next slot); mine: this process holds one */
static int gpu_others(gpu_t *P, int mine)
{
    int k = 0;
    for (int i = 0; i < P->nbusy; i++) {
        if (mine && i == P->held) continue;
#ifdef _WIN32
        OVERLAPPED ov = {0};
        if (LockFileEx(P->busy[i], LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) UnlockFileEx(P->busy[i], 0, 1, 0, &ov);
        else k++;
#else
        if (!flock(P->busy[i], LOCK_EX | LOCK_NB)) flock(P->busy[i], LOCK_UN);
        else k++;
#endif
    }
    return k;
}

/* one GPU search's time with k others on it (k2: twice their mean), then sp fitted again */
static void gpu_shared(gpux_t *X, int k2, double tf, int64_t area)
{
    if (tf <= 0 || area <= 0) return;
    double v = log(tf / (double)area);
    X->cm[k2] = X->cn[k2] ? SH_DECAY * X->cm[k2] + (1 - SH_DECAY) * v : v;
    X->cn[k2]++;
    if (k2) X->n_shared++;
    /* weighted least squares of cm = log c + sp log(1 + k) over the k seen often enough */
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < 17; i++) {
        if (X->cn[i] < SH_MIN) continue;
        double w = X->cn[i] < 200 ? (double)X->cn[i] : 200.0, x = log(1.0 + 0.5 * i), y = X->cm[i];
        sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
    }
    double d = sw * sxx - sx * sx;
    if (sw <= 0 || d <= 1e-9 * sw * sw) return;
    double p = (sw * sxy - sx * sy) / d;
    X->sp = p < 0 ? 0 : p > 1.5 ? 1.5 : p;
}

int g_gpu_init(grid_t *G, const char *src, int64_t minbox, float slack)
{
    if (!cl_load()) return 0;
    cl_platform_id pl[8]; cl_uint np = 0;
    if (clGetPlatformIDs(8, pl, &np) || !np) return 0;
    cl_device_id dev = 0; cl_uint nd;
    for (cl_uint i = 0; i < np && !dev; i++)
        if (clGetDeviceIDs(pl[i], CL_DEVICE_TYPE_GPU, 1, &dev, &nd)) dev = 0;
    if (!dev) return 0;
    gpux_t *X = calloc(1, sizeof *X);
    gpu_t *P = &X->g;
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof P->dev, P->dev, 0);
    cl_int e;
    P->ctx = clCreateContext(0, 1, &dev, 0, 0, &e); if (e) return 0;
    P->q = clCreateCommandQueue(P->ctx, dev, 0, &e); if (e) return 0;
    size_t sl = strlen(src);
    P->prog = clCreateProgramWithSource(P->ctx, 1, &src, &sl, &e); if (e) return 0;
    char opt[64]; snprintf(opt, sizeof opt, "-DLMAX=%d", G->L);
    if (clBuildProgram(P->prog, 1, &dev, opt, 0, 0)) {
        static char logb[20000];
        clGetProgramBuildInfo(P->prog, dev, CL_PROGRAM_BUILD_LOG, sizeof logb, logb, 0);
        fprintf(stderr, "trouting gpu: build failed:\n%s\n", logb);
        return 0;
    }
#define KK(var, name) P->var = clCreateKernel(P->prog, name, &e); if (e) return 0;
    KK(krelax, "tile_relax") KK(kocc_set, "occ_set") KK(khist_set, "hist_set")
    KK(kmark, "mark") KK(kclear, "clear_rect") KK(kclr8, "clear8") KK(kseed, "seed_targets")
    const int64_t N = G->N;
    const size_t C = G->C;
    cl_ulong RO = CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, RW = CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR;
    /* nets as 16 bits (net + 1; no net, < 0, is 0: a net routed is >= 0) and occ as 8, if they fit */
    uint16_t *n16 = malloc(C * N * 2);
    for (size_t i = 0; i < C * (size_t)N; i++) {
        if (G->N1[i] > 65534) { free(n16); return 0; }
        n16[i] = G->N1[i] < 0 ? 0 : (uint16_t)(G->N1[i] + 1);
    }
    uint8_t *o8 = malloc((size_t)G->K * N);
    for (size_t i = 0; i < (size_t)G->K * N; i++) {
        if (G->occ[i] > 255) { free(n16); free(o8); return 0; }
        o8[i] = (uint8_t)G->occ[i];
    }
    void *zero = calloc(N, 4);
    unsigned char *z8 = NULL;
#define BUF(var, flags, bytes, host) P->var = clCreateBuffer(P->ctx, flags, bytes, host, &e); if (e) { free(zero); free(n16); free(o8); free(z8); return 0; }
    BUF(R1, RW, C * N, zero) BUF(R2, RW, C * N, zero) BUF(N16, RO, C * N * 2, n16)
    BUF(vb, RO, N, (void *)G->via_block)
    BUF(occ, RW, (size_t)G->K * N, o8) BUF(hist, RW, N * 4, G->hist)
    BUF(mk, RW, N * 4, zero)
    free(n16); free(o8); n16 = NULL; o8 = NULL;
    for (int64_t i = 0; i < N; i++) ((float *)zero)[i] = INFINITY;
    BUF(h, RW, N * 4, zero)
    free(zero); zero = NULL;
    P->ntx = (G->W + TS - 1) / TS; P->nty = (G->H + TS - 1) / TS;
    z8 = calloc(P->ntx * P->nty, 1);
    BUF(act[0], RW, P->ntx * P->nty, z8) BUF(act[1], RW, P->ntx * P->nty, z8)
    free(z8); z8 = NULL;
    int zi[4] = {0};
    BUF(any, RW, 4, zi) BUF(best, RW, 4, zi) BUF(rect, RW, 16, zi)
    BUF(lc, RO, 32 * 4, G->layer_cost)
    BUF(ip, CL_MEM_READ_ONLY, GP_NI * 4, 0) BUF(fp, CL_MEM_READ_ONLY, GF_NF * 4, 0)
    P->hh = malloc(N * 4);
    P->pbit = calloc(((size_t)G->K * N + 7) / 8, 1);
    P->hbit = calloc((N + 7) / 8, 1);
    P->rx0 = P->ry0 = 1; P->rx1 = P->ry1 = 0;
    P->minbox = minbox; P->slack = slack;
    X->on = 1; X->adapt = 1; X->want = 1;
    G->gpu = X;
    return 1;
}

void g_gpu_enable(grid_t *G, int on) { if (G->gpu) ((gpux_t *)G->gpu)->on = on; }

/* Share the GPU through n lock files prefix-0.lock .. (a search that finds them all
   taken routes on the CPU, with the same result). */
int g_gpu_share(grid_t *G, const char *prefix, int n)
{
    gpu_t *P = &((gpux_t *)G->gpu)->g;
    char path[1024];
    for (int i = 0; i < n && P->nbusy < 8; i++) {
        snprintf(path, sizeof path, "%s-%d.lock", prefix, i);
#ifdef _WIN32
        HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, 0, OPEN_ALWAYS, 0, 0);
        if (h == INVALID_HANDLE_VALUE) return 0;
#else
        int h = open(path, O_RDWR | O_CREAT, 0666);
        if (h < 0) return 0;
#endif
        P->busy[P->nbusy++] = h;
    }
    P->pheld = -1;
    for (int i = 0; i < 64 && n > 1; i++) {
        snprintf(path, sizeof path, "%s-w%d.lock", prefix, i);
#ifdef _WIN32
        HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, 0, OPEN_ALWAYS, 0, 0);
        if (h == INVALID_HANDLE_VALUE) break;
        OVERLAPPED ov = {0};
        if (P->pheld < 0 && LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) P->pheld = i;
#else
        int h = open(path, O_RDWR | O_CREAT, 0666);
        if (h < 0) break;
        if (P->pheld < 0 && !flock(h, LOCK_EX | LOCK_NB)) P->pheld = i;
#endif
        P->pres[P->npres++] = h;
    }
    P->nproc = 1;
    return 1;
}

/* how many processes share the GPU (looked at every few seconds) */
static int gpu_nproc(gpu_t *P)
{
    double t = now_s();
    if (P->pheld < 0 || t - P->t_nproc < 5.0) return P->nproc;
    int k = 1;
    for (int i = 0; i < P->npres; i++) {
        if (i == P->pheld) continue;
#ifdef _WIN32
        OVERLAPPED ov = {0};
        if (LockFileEx(P->pres[i], LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) UnlockFileEx(P->pres[i], 0, 1, 0, &ov);
        else k++;
#else
        if (!flock(P->pres[i], LOCK_EX | LOCK_NB)) flock(P->pres[i], LOCK_UN);
        else k++;
#endif
    }
    P->nproc = k; P->t_nproc = t;
    return k;
}

void g_gpu_stats(grid_t *G, double *out)
{
    gpux_t *X = G->gpu;
    if (!X) return;
    out[0] = X->g.t_gpu; out[1] = X->g.n_gpu; out[2] = X->g.n_fallback; out[3] = X->g.n_busy; out[4] = X->n_cpu; out[5] = X->n_pair;
}

const char *g_gpu_name(grid_t *G) { return G->gpu ? ((gpux_t *)G->gpu)->g.dev : ""; }

static void gpu_begin(grid_t *G)
{
    gpux_t *X = G->gpu;
    for (int i = 0; i < X->nml; i++) free(X->ml[i].idx);
    X->nml = 0;
    X->g.sx0 = X->g.sy0 = 1 << 30; X->g.sx1 = X->g.sy1 = -1;
}

static void gpu_mark(grid_t *G, const int32_t *nodes, int64_t n, int bit)
{
    gpux_t *X = G->gpu;
    if (X->nml == 8 || !n) return;
    mlist_t *m = &X->ml[X->nml++];
    m->bit = bit; m->n = n; m->idx = malloc(n * 4); memcpy(m->idx, nodes, n * 4);
    if (bit & M_SRC) {
        int64_t WH = (int64_t)G->W * G->H;
        for (int64_t i = 0; i < n; i++) {
            int xy = nodes[i] % WH, x = xy % G->W, y = xy / G->W;
            if (x < X->g.sx0) X->g.sx0 = x;
            if (x > X->g.sx1) X->g.sx1 = x;
            if (y < X->g.sy0) X->g.sy0 = y;
            if (y > X->g.sy1) X->g.sy1 = y;
        }
    }
}

/* Compute the guide for this search on the GPU; 1 if it did (then GH() holds it). */
static int gpu_field(grid_t *G, int net, int kt, int kt2, int kv, int S, int hard, float thr, float thr2, float vthr,
                     float mult1, float pres, float via_cost, float minlc, int x0, int y0, int x1, int y1)
{
    gpux_t *X = G->gpu;
    gpu_t *P = &X->g;
    if (!X->on || (int64_t)(x1 - x0 + 1) * (y1 - y0 + 1) < P->minbox) return 0;
    if (!X->want || net < 0 || net > 65534) return 0;
    if (!gpu_try(P)) { P->n_busy++; return 0; }
    const int nothers = P->nbusy > 1 ? gpu_others(P, 1) : 0;   /* the searches it waits for */
    const double tu0 = now_s();
    int ok = gpu_set_occ(P, G->occ, P->pend, P->npend, P->pbit); P->npend = 0;
    if (!ok) { X->on = 0; gpu_release(P); return 0; }
    /* this search's thresholds in T (new ones: the ranks again) */
    int ti = -2, ti2 = 0, tv = 0, grew = 0;
    for (int tries = 0; tries < 4 && (ti == -2 || ti2 == -2 || tv == -2); tries++) {
        ti = thr_index(P, thr, &grew);
        ti2 = S == 2 ? thr_index(P, thr2, &grew) : 0;
        tv = G->L > 1 ? thr_index(P, vthr, &grew) : 0;
    }
    if (ti < 0 || ti2 < 0 || tv < 0) { gpu_release(P); return 0; }
    if (grew) gpu_ranks(G, P);
    if (++P->mgen == 0xFFFFFF) {   /* the marks' generations ran out: start again */
        void *z = calloc(G->N, 4);
        clEnqueueWriteBuffer(P->q, P->mk, 1, 0, G->N * 4, z, 0, 0, 0);
        free(z);
        P->mgen = 1;
    }
    gpu_set(P, P->khist_set, P->hist, G->hist, 4, P->hpend, P->nhpend, P->hbit); P->nhpend = 0;
    if (X->pairing) { clFinish(P->q); X->t_up = now_s() - tu0; }   /* not this search's cost: they'd be sent anyway */
    double t0 = now_s();
    int cc = (int)((G->d1 - G->D1) / G->N);
    int *ip = X->ip; float *fp = X->fp;
    ip[GP_NET] = net + 1; ip[GP_CC] = cc; ip[GP_TI] = ti; ip[GP_TI2] = ti2; ip[GP_TV] = tv; ip[GP_KT] = kt; ip[GP_KT2] = kt2; ip[GP_KV] = kv; ip[GP_S] = S; ip[GP_HARD] = hard;
    ip[GP_NECKREG] = G->neck_region; ip[GP_GEN] = (int)P->mgen;
    ip[GP_X0] = x0; ip[GP_Y0] = y0; ip[GP_X1] = x1; ip[GP_Y1] = y1;
    ip[GP_SX0] = P->sx0; ip[GP_SY0] = P->sy0; ip[GP_SX1] = P->sx1; ip[GP_SY1] = P->sy1;
    ip[GP_TOX] = x0 / TS; ip[GP_TOY] = y0 / TS;
    fp[GF_THR] = thr; fp[GF_THR2] = thr2; fp[GF_VTHR] = vthr; fp[GF_MULT0] = 1.0f; fp[GF_MULT1] = mult1;
    fp[GF_PRES] = pres; fp[GF_VIACOST] = via_cost; fp[GF_MINLC] = minlc; fp[GF_SLACK] = P->slack;
    clEnqueueWriteBuffer(P->q, P->ip, 0, 0, sizeof X->ip, X->ip, 0, 0, 0);
    clEnqueueWriteBuffer(P->q, P->fp, 0, 0, sizeof X->fp, X->fp, 0, 0, 0);
    int W = G->W, H = G->H, nt = P->ntx * P->nty;
    size_t gt = up(nt, 256);
    for (int k = 0; k < 2; k++) { KARGS(P->kclr8, KM(P->act[k]), KI(nt)); clEnqueueNDRangeKernel(P->q, P->kclr8, 1, 0, &gt, 0, 0, 0, 0); }
    static const int rect0[4] = {1 << 30, 1 << 30, -1, -1};
    static int inf_bits = 0x7f800000;
    clEnqueueWriteBuffer(P->q, P->rect, 0, 0, 16, rect0, 0, 0, 0);
    clEnqueueWriteBuffer(P->q, P->best, 0, 0, 4, &inf_bits, 0, 0, 0);
    /* this search's marks; the targets seed the wave */
    unsigned gen = P->mgen;
    for (int i = 0; i < X->nml; i++) {
        mlist_t *m = &X->ml[i];
        gpu_send_idx(P, m->idx, m->n);
        int n = m->n; unsigned bit = m->bit;
        KARGS(P->kmark, KM(P->mk), KM(P->idx), KI(n), KI(gen), KI(bit));
        size_t g = up(n, 256);
        clEnqueueNDRangeKernel(P->q, P->kmark, 1, 0, &g, 0, 0, 0, 0);
        if (bit & M_TGT) {
            cl_kernel ks = P->kseed;
            KARGS(ks, KM(P->h), KM(P->idx), KI(n), KM(P->ip), KM(P->act[0]), KM(P->rect), KI(W), KI(H));
            clEnqueueNDRangeKernel(P->q, ks, 1, 0, &g, 0, 0, 0, 0);
        }
    }
    size_t gr[2] = {(size_t)(x1 / TS - x0 / TS + 1) * TS, (size_t)(y1 / TS - y0 / TS + 1) * TS}, lr[2] = {TS, TS};
    int cur = 0, any = 1, maxit = 32, passes = 0;
    static const int zero = 0;
    while (any) {
        for (int k = 0; k < 4; k++, passes++) {
            clEnqueueWriteBuffer(P->q, P->any, 0, 0, 4, &zero, 0, 0, 0);
            KARGS(P->kclr8, KM(P->act[1 - cur]), KI(nt)); clEnqueueNDRangeKernel(P->q, P->kclr8, 1, 0, &gt, 0, 0, 0, 0);
            KARGS(P->krelax, KM(P->h), KM(P->R1), KM(P->R2), KM(P->N16), KM(P->vb), KM(P->occ), KM(P->hist),
                  KM(P->mk), KM(P->lc), KM(P->ip), KM(P->fp),
                  KM(P->act[cur]), KM(P->act[1 - cur]), KM(P->any), KM(P->best), KM(P->rect), KI(maxit), KI(W), KI(H));
            clEnqueueNDRangeKernel(P->q, P->krelax, 2, 0, gr, lr, 0, 0, 0);
            cur = 1 - cur;
        }
        clEnqueueReadBuffer(P->q, P->any, 1, 0, 4, &any, 0, 0, 0);
    }
    int rc[4];
    float bst;
    clEnqueueReadBuffer(P->q, P->rect, 1, 0, 16, rc, 0, 0, 0);
    clEnqueueReadBuffer(P->q, P->best, 1, 0, 4, &bst, 0, 0, 0);
    P->bnd = bst * (1.0f + P->slack);
    if (rc[2] >= rc[0]) {
        size_t org[3] = {(size_t)rc[0] * 4, (size_t)rc[1], 0}, reg[3] = {(size_t)(rc[2] - rc[0] + 1) * 4, (size_t)(rc[3] - rc[1] + 1), (size_t)G->L};
        clEnqueueReadBufferRect(P->q, P->h, 1, org, org, reg, (size_t)W * 4, (size_t)W * H * 4, (size_t)W * 4, (size_t)W * H * 4, P->hh, 0, 0, 0);
        /* and back to INFINITY for the next search, while A* runs */
        KARGS(P->kclear, KM(P->h), KI(rc[0]), KI(rc[1]), KI(rc[2]), KI(rc[3]), KI(W), KI(H));
        size_t gc[2] = {up(rc[2] - rc[0] + 1, 16), up(rc[3] - rc[1] + 1, 16)};
        clEnqueueNDRangeKernel(P->q, P->kclear, 2, 0, gc, 0, 0, 0, 0);
    }
    P->rx0 = rc[0]; P->ry0 = rc[1]; P->rx1 = rc[2]; P->ry1 = rc[3];
    clFlush(P->q);
    {
        const double tf = now_s() - t0;
        const int k1 = P->nbusy > 1 ? gpu_others(P, 1) : 0, k2 = nothers + k1 < 16 ? nothers + k1 : 16;
        gpu_shared(X, k2, tf, (int64_t)(x1 - x0 + 1) * (y1 - y0 + 1));
        X->tf = tf; X->kf = 0.5 * k2;
        if (getenv("TR_GPU_SHLOG")) fprintf(stderr, "shared pid %d: %.1f others, %.4fs, %ld cells, sp %.3f\n",
                                            (int)GETPID(), X->kf, tf, (long)((int64_t)(x1 - x0 + 1) * (y1 - y0 + 1)), X->sp);
    }
    gpu_release(P);
    P->t_gpu += now_s() - t0;
    P->n_gpu++;
    X->used = 1;
    (void)passes;
    return 1;
}

static int lg2(int64_t v, int top) { int b = 0; while (v > 1 && b < top - 1) { v >>= 1; b++; } return b; }
static int lb_key(int64_t area, int64_t dist) { return lg2(area, LB_NA) * LB_ND + lg2(dist + 1, LB_ND); }

/* 2: time this search both ways; else 1 GPU, 0 CPU */
/* a CPU search done (not one timed both ways): its rate, by those on the GPU at its start and end */
static void cpu_rate(gpux_t *X, int k0, int64_t pops, double dt)
{
    const double t = now_s();
    if (X->tlast > 0) {
        X->twall += t - X->tlast;
        if (X->twall > 60.0) { X->twall *= 0.5; X->tcpu *= 0.5; }
    }
    X->tlast = t;
    X->tcpu += dt;
    if (X->g.nbusy < 2 || pops < 1000 || dt < 1e-4) return;
    int k1 = gpu_others(&X->g, 0), k2 = k0 + k1 < 16 ? k0 + k1 : 16;
    double v = log((double)pops / dt);
    X->rm[k2] = X->rn[k2] ? SH_DECAY * X->rm[k2] + (1 - SH_DECAY) * v : v;
    X->rn[k2]++;
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < 17; i++) {
        if (X->rn[i] < SH_MIN) continue;
        double w = X->rn[i] < 200 ? (double)X->rn[i] : 200.0, x = 0.5 * i, y = X->rm[i];
        sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y;
    }
    double d = sw * sxx - sx * sx;
    if (sw <= 0 || d <= 1e-9 * sw * sw) return;
    double q = (sw * sxy - sx * sy) / d;
    X->q = q < -0.5 ? -0.5 : q > 0.5 ? 0.5 : q;
    if (getenv("TR_GPU_SHLOG") && X->rn[k2] % 200 == 0)
        fprintf(stderr, "cpu pid %d: q %.4f, %d processes, phi %.2f, sp %.3f\n", (int)GETPID(), X->q, X->g.nproc, X->twall > 0 ? X->tcpu / X->twall : 0, X->sp);
}

/* A GPU search's time with k others on the GPU: the A* part, the guide slowed by
   them, and what it adds to theirs (each of them takes ((k + 1) / k)^sp times as long) */
static double gpu_est(const gpux_t *X, const lb_t *B, double k)
{
    double f = pow(1.0 + k, X->sp), tf = B->sf * f;
    double e = B->sa + tf + (k > 0 ? tf * k * (1.0 - pow(k / (k + 1.0), X->sp)) : 0);
    /* and the others' CPU searches meanwhile */
    double phi = X->twall > 1.0 ? X->tcpu / X->twall : 0, m = (gpu_nproc((gpu_t *)&X->g) - 1 - k) * phi;
    if (m > 0) e += (1.0 - exp(X->q)) * tf * m;
    double lo = 0.25 * (B->sa + tf);
    return e > lo ? e : lo;
}

static int gpu_want(gpux_t *X, int key, int k)
{
    if (!X->adapt) return 1;
    lb_t *B = &X->lb[key];
    if (B->np < LB_FIRST || B->since > LB_EXPLORE * B->cost) return 2;
    return gpu_est(X, B, k) < B->sc;   /* the GPU, as busy as it is now */
}

static void gpu_pair(gpux_t *X, int key, double tg, double tc)
{
    lb_t *B = &X->lb[key];
    tg -= X->t_up;
    if (tg < 0) tg = 0;
    /* its guide as if alone on the GPU, and the rest */
    double tf = X->tf < tg ? X->tf : tg, ta = tg - tf, tf0 = tf / pow(1.0 + X->kf, X->sp);
    if (getenv("TR_GPU_PAIRLOG")) fprintf(stderr, "pair key %d (area 2^%d, dist 2^%d): gpu %.4fs (uploads %.4fs taken off), cpu %.4fs\n",
                                          key, key / LB_ND, key % LB_ND, tg, X->t_up, tc);
    B->sg = B->np ? LB_DECAY * B->sg + (1 - LB_DECAY) * tg : tg;
    B->sa = B->np ? LB_DECAY * B->sa + (1 - LB_DECAY) * ta : ta;
    B->sf = B->np ? LB_DECAY * B->sf + (1 - LB_DECAY) * tf0 : tf0;
    B->sc = B->np ? LB_DECAY * B->sc + (1 - LB_DECAY) * tc : tc;
    B->np++;
    B->cost = tg > tc ? tg : tc;
    B->since = 0;
    X->n_pair++;
}

static void gpu_spent(gpux_t *X, int key, double dt) { X->lb[key].since += dt; }

void g_gpu_adapt(grid_t *G, int on) { if (G->gpu) ((gpux_t *)G->gpu)->adapt = on; }

static inline float GH(const grid_t *G, int64_t v, int x, int y)
{
    const gpu_t *P = &((const gpux_t *)G->gpu)->g;
    return (x >= P->rx0 && x <= P->rx1 && y >= P->ry0 && y <= P->ry1) ? P->hh[v] : INFINITY;
}

CLF(cl_int, clReleaseKernel, (cl_kernel))
CLF(cl_int, clReleaseProgram, (cl_program))
CLF(cl_int, clReleaseCommandQueue, (cl_command_queue))
CLF(cl_int, clReleaseContext, (cl_context))

static void gpu_free(grid_t *G)
{
    gpux_t *X = G->gpu;
    if (!X) return;
    gpu_t *P = &X->g;
    clFinish(P->q);
    cl_mem *ms[] = {&P->R1, &P->R2, &P->N16, &P->vb, &P->occ, &P->hist, &P->mk, &P->h, &P->act[0], &P->act[1],
                    &P->any, &P->best, &P->rect, &P->lc, &P->ip, &P->fp, &P->idx, &P->val};
    for (unsigned i = 0; i < sizeof ms / sizeof *ms; i++) if (*ms[i]) clReleaseMemObject(*ms[i]);
    if (!clReleaseKernel) {
        void *h = 0;
        const char *libs[] = {"libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL", "OpenCL.dll"};
        for (int i = 0; i < 4 && !h; i++) h = DLOPEN(libs[i]);
        if (h) {
            *(void **)&clReleaseKernel = DLSYM(h, "clReleaseKernel"); *(void **)&clReleaseProgram = DLSYM(h, "clReleaseProgram");
            *(void **)&clReleaseCommandQueue = DLSYM(h, "clReleaseCommandQueue"); *(void **)&clReleaseContext = DLSYM(h, "clReleaseContext");
        }
    }
    if (clReleaseKernel) {
        cl_kernel ks[] = {P->krelax, P->kocc_set, P->khist_set, P->kmark, P->kclear, P->kclr8, P->kseed};
        for (unsigned i = 0; i < sizeof ks / sizeof *ks; i++) if (ks[i]) clReleaseKernel(ks[i]);
        clReleaseProgram(P->prog); clReleaseCommandQueue(P->q); clReleaseContext(P->ctx);
    }
    gpu_begin(G);
    for (int i = 0; i < P->nbusy; i++)
#ifdef _WIN32
        CloseHandle(P->busy[i]);
#else
        close(P->busy[i]);
#endif
    for (int i = 0; i < P->npres; i++)
#ifdef _WIN32
        CloseHandle(P->pres[i]);
#else
        close(P->pres[i]);
#endif
    free(P->pend); free(P->hpend); free(P->pbit); free(P->hbit); free(P->hh); free(X);
    G->gpu = 0;
}

#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
/* The first GPU's memory (bytes), 0 if there's none. */
int64_t g_gpu_mem(void)
{
    if (!cl_load()) return 0;
    cl_platform_id pl[8]; cl_uint np = 0, nd;
    if (clGetPlatformIDs(8, pl, &np) || !np) return 0;
    for (cl_uint i = 0; i < np; i++) {
        cl_device_id dev;
        cl_ulong mem = 0;
        if (!clGetDeviceIDs(pl[i], CL_DEVICE_TYPE_GPU, 1, &dev, &nd) &&
            !clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof mem, &mem, 0)) return (int64_t)mem;
    }
    return 0;
}

/* What this grid's mirror takes on the GPU (bytes). */
int64_t g_gpu_need(grid_t *G)
{
    int64_t N = G->N;
    return N * (4 * (int64_t)G->C + 1 + (int64_t)G->K + 4 + 4 + 4) + (N * 4 / 16);
}
