"""ctypes binding for core.c (compiled on first use, rebuilt when the source changes)."""
import ctypes as C
import hashlib
import os
import platform
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "core.c")


EXT = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"


def platform_tag():
    return "%s-%s" % (sys.platform, platform.machine().lower())


def src_hash():
    """core.c's hash, the same whatever line endings it was checked out with
    (git on Windows may give CRLF): it names the builds, and the prebuilt ones."""
    data = b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("core.c", "gpu.h"))
    return hashlib.sha1(data.replace(b"\r\n", b"\n")).hexdigest()[:12]


def _build(so):
    """Compile core.c to `so` with the first C compiler found; False if there is none."""
    for cc in ("gcc", "cc", "clang"):
        exe = shutil.which(cc)
        if not exe:
            continue
        os.makedirs(os.path.dirname(so), exist_ok=True)
        # into a file of our own, then renamed into place: with spawn (Windows, macOS)
        # every worker may build at once, and none may load a half-written library
        tmp = "%s.%d.tmp" % (so, os.getpid())
        base = [exe, "-O3", "-shared", "-fPIC", "-Wall", "-o", tmp, SRC, "-lm"] + (["-ldl"] if sys.platform.startswith("linux") else [])
        # -march=native: fastest here; some compilers (older Apple clang) don't know it
        if subprocess.run(base[:2] + ["-march=native"] + base[2:], capture_output=True).returncode:
            subprocess.check_call(base)
        try:
            os.replace(tmp, so)
        except OSError:              # Windows: another worker's build is in place and loaded
            if not os.path.exists(so):
                raise
            try:
                os.remove(tmp)
            except OSError:
                pass
        return True
    return False


def _lib():
    h = src_hash()
    so = os.path.join(HERE, "_build", "core-%s%s" % (h, EXT))
    # no compiler (KiCad's own Python, inside the snap, on Windows): a build that
    # came with Trouting for this platform and this core.c
    pre = os.path.join(HERE, "prebuilt", "core-%s-%s%s" % (h, platform_tag(), EXT))
    if not os.path.exists(so) and not os.path.exists(pre) and not _build(so):
        raise RuntimeError("trouting: no C compiler (gcc, cc or clang) to build its core with, and no "
                           "prebuilt core for %s (%s)" % (platform_tag(), os.path.basename(pre)))
    lib = C.CDLL(so if os.path.exists(so) else pre)
    P = C.c_void_p
    f, i, l = C.c_float, C.c_int, C.c_int64
    lib.g_new.restype = P
    lib.g_new.argtypes = [i, i, i, i, i, P, P, P, P, P]
    lib.g_free.argtypes = [P]
    lib.g_gpu_init.restype = i
    lib.g_gpu_init.argtypes = [P, C.c_char_p, l, f]
    lib.g_gpu_enable.argtypes = [P, i]
    lib.g_gpu_adapt.argtypes = [P, i]
    lib.g_gpu_share.restype = i
    lib.g_gpu_share.argtypes = [P, C.c_char_p, i]
    lib.g_gpu_stats.argtypes = [P, P]
    lib.g_gpu_name.restype = C.c_char_p
    lib.g_gpu_name.argtypes = [P]
    lib.g_gpu_touch_occ.argtypes = [P, P, l]
    lib.g_gpu_touch_hist.argtypes = [P, P, l]
    lib.g_npop.restype = l
    lib.g_npop.argtypes = [P]
    lib.g_gpu_mem.restype = l
    lib.g_gpu_mem.argtypes = []
    lib.g_gpu_need.restype = l
    lib.g_gpu_need.argtypes = [P]
    lib.g_occ.restype = P
    lib.g_occ.argtypes = [P]
    lib.g_hist.restype = P
    lib.g_hist.argtypes = [P]
    lib.g_begin.argtypes = [P, i]
    lib.g_mark.argtypes = [P, P, l, i]
    lib.g_neck_region.argtypes = [P, i]
    lib.g_lane.argtypes = [P, C.c_float]
    lib.g_seed.restype = l
    lib.g_seed.argtypes = [P, P, l, i, f, f, i, i, i, f, i, i, i, i, i, f]
    lib.g_route.restype = l
    lib.g_route.argtypes = [P, i, i, i, f, f, i, f, f, f, f, f, f, f, i, i, i, i, i, i, i, i, i, P, l]
    lib.g_stamp.argtypes = [P, P, l, P, P, l, P, P, P, i]
    lib.g_conflicts.restype = l
    lib.g_conflicts.argtypes = [P, P, l, P, P, l, i, i, i, f, P]
    return lib


LIB = _lib()

M_SRC, M_TGT, M_OWN, M_NOVIA, M_OWN2, M_NECK, M_LANE = 1, 2, 4, 8, 16, 32, 64


class Path(np.ndarray):
    """A routed path: its grid nodes (an int32 array), and .thin, which of them
    are narrow track (None: none). Anything sliced or joined from a path is a
    plain array of nodes again."""
    def __new__(cls, nodes, thin=None):
        p = np.asarray(nodes, np.int32).view(cls)
        p.thin = None if thin is None or not np.any(thin) else np.asarray(thin, bool)
        return p

    def __array_finalize__(self, obj):
        self.thin = None


def thin_of(p):
    t = getattr(p, "thin", None)
    return t if t is not None else np.zeros(len(p), bool)


def ptr(a):
    return a.ctypes.data_as(C.c_void_p)


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


_GPU_LOCK = None

# The searches' work in this process: their steps on the CPU (heap pops), which are
# the same on every machine (a search on the GPU takes fewer). ON_SEARCH(work), if
# set, is called before each one.
WORK = 0
ON_SEARCH = None


class Grid:
    def __init__(self, board, K, layer_cost):
        b = board
        self.keep = [np.ascontiguousarray(x) for x in (b.D1, b.D2, b.N1, b.via_block)]
        self.lc = np.asarray(layer_cost, np.float32)
        self.g = LIB.g_new(b.W, b.H, b.L, K, len(b.clrs), *[ptr(x) for x in self.keep], ptr(self.lc))
        self.N = b.L * b.WH
        self.K = K
        self.occ = np.ctypeslib.as_array(C.cast(LIB.g_occ(self.g), C.POINTER(C.c_uint16)), (K * self.N,))
        self.hist = np.ctypeslib.as_array(C.cast(LIB.g_hist(self.g), C.POINTER(C.c_float)), (self.N,))
        self.out = np.zeros(1 << 22, np.int32)
        self.empty = np.zeros(0, np.int32)
        self.gpu = False
        if os.environ.get("TR_GPU") and self._gpu_slot():
            src = open(os.path.join(HERE, "gpu.cl"), "rb").read()
            self.gpu = bool(LIB.g_gpu_init(self.g, src, int(os.environ.get("TR_GPU_MINBOX", "250000")),
                                           float(os.environ.get("TR_GPU_SLACK", "0.25"))))
            if self.gpu:
                # a search takes the GPU only when one of its TR_GPU_BUSY places (8) is free, else the CPU
                import tempfile
                pre = os.path.join(tempfile.gettempdir(), os.environ.get("TR_GPU_LOCKNAME", "trouting-gpu") + "-busy")
                LIB.g_gpu_share(self.g, pre.encode(), int(os.environ.get("TR_GPU_BUSY", "8")))
                # and only where it pays, as this process measures it (TR_GPU_ADAPT=0: always)
                LIB.g_gpu_adapt(self.g, int(os.environ.get("TR_GPU_ADAPT", "1")))

    def _gpu_slot(self):
        """One of TR_GPU_SLOTS lock files (parallel setups share the GPU: a few at a
        time, the rest route on the CPU). Held while this process lives."""
        global _GPU_LOCK
        if _GPU_LOCK is not None:        # this process has one already
            return True
        import tempfile
        # as many at once as fit in 60% of its memory (TR_GPU_SLOTS: a fixed number)
        mem, need = LIB.g_gpu_mem(), LIB.g_gpu_need(self.g)
        if not mem:
            return False
        n = int(os.environ.get("TR_GPU_SLOTS") or max(1, min(64, int(0.6 * mem / max(1, need)))))
        for k in range(n):
            f = open(os.path.join(tempfile.gettempdir(), os.environ.get("TR_GPU_LOCKNAME", "trouting-gpu") + "-%d.lock" % k), "a")
            try:
                if sys.platform == "win32":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _GPU_LOCK = f
                return True
            except OSError:
                f.close()
        return False

    def gpu_stats(self):
        out = np.zeros(6)
        if self.gpu:
            LIB.g_gpu_stats(self.g, ptr(out))
        return out

    def touch_occ(self, idx):
        if self.gpu:
            a = i32(idx)
            LIB.g_gpu_touch_occ(self.g, ptr(a), len(a))

    def touch_hist(self, idx):
        if self.gpu:
            a = i32(idx)
            LIB.g_gpu_touch_hist(self.g, ptr(a), len(a))

    def __del__(self):
        if getattr(self, "g", None) and self.gpu and os.environ.get("TR_GPU_STATS"):
            s = self.gpu_stats()
            with open(os.environ["TR_GPU_STATS"], "a") as f:
                f.write("pid %d N %d: %d gpu searches %.1fs, %d fallbacks, %d busy, %d cpu by choice, %d timed both ways\n" % (os.getpid(), self.N, s[1], s[0], s[2], s[3], s[4], s[5]))
        if getattr(self, "g", None):
            LIB.g_free(self.g)
            self.g = None

    def route(self, *a, **k):
        global WORK
        if ON_SEARCH is not None:
            ON_SEARCH(WORK)
        p0 = LIB.g_npop(self.g)
        r = self._route(*a, **k)
        WORK += LIB.g_npop(self.g) - p0
        if isinstance(r, int):       # (-3 no longer happens: the C side falls back itself)
            LIB.g_gpu_enable(self.g, 0)
            r = self._route(*a, **k)
            LIB.g_gpu_enable(self.g, 1)
            self.rescued = getattr(self, "rescued", 0) + (r is not None and not isinstance(r, int))
        return None if isinstance(r, int) else r

    def _route(self, net, cc, kt, kv, thr, vthr, src, tgt, own, novia, bbox, tbox,
              via_cost, pres, hmul=1.0, hard=False, kt2=None, thr2=None, own2=None, neck_cost=0.0, neck_switch=4.0, turn_cost=0.0, neck=None,
              lane=None, lane_mult=1.0):
        """A path (a Path, source first) or None. With neck_cost > 0 the track may
        narrow to class kt2 (threshold thr2, own copper own2) where it has to; with
        neck (nodes), only there. lane (nodes): steps on them cost lane_mult of a
        plain step (a differential pair's line, which the net keeps to)."""
        LIB.g_begin(self.g, cc)
        narrow = neck_cost > 0
        marks = [(src, M_SRC), (tgt, M_TGT), (own, M_OWN), (novia, M_NOVIA)]
        if narrow:
            marks += [(own, M_OWN2), (own2, M_OWN2), (neck, M_NECK)]
        LIB.g_neck_region(self.g, int(narrow and neck is not None))
        if lane is not None and len(lane) and lane_mult != 1.0:
            marks.append((lane, M_LANE))
            LIB.g_lane(self.g, lane_mult)
            hmul *= lane_mult            # (the estimate stays under the cost: the path stays the cheapest)
        for arr, bit in marks:
            if arr is not None and len(arr):
                a = i32(arr)
                LIB.g_mark(self.g, ptr(a), len(a), bit)
        s = i32(src)
        if not narrow:
            kt2, thr2 = kt, thr
        if LIB.g_seed(self.g, ptr(s), len(s), net, thr, thr2, int(narrow), kt, kt2, pres, int(hard),
                      *tbox, hmul) == 0:
            return None
        n = LIB.g_route(self.g, net, kt, kv, thr, vthr, kt2, thr2, neck_cost if narrow else 0.0, neck_switch, turn_cost,
                        via_cost, pres, hmul, int(hard), *bbox, *tbox, ptr(self.out), len(self.out))
        if n == -3:
            return -3
        if n < 0:
            return None
        u = self.out[:n][::-1]
        thin = u >= self.N
        nodes = np.where(thin, u - self.N, u)
        # a width change is two search nodes on one grid node: keep one, wide (the
        # wider stamp is the safe one; both widths fit there)
        if n > 1:
            same = np.r_[False, nodes[1:] == nodes[:-1]]
            if same.any():
                thin[np.nonzero(same)[0] - 1] = False
                keep = ~same
                nodes, thin = nodes[keep], thin[keep]
        return Path(nodes, thin)

    def stamp(self, nodes, thin, vias, rt, rt2, rv, sign):
        nodes, vias = i32(nodes), i32(vias)
        th = np.ascontiguousarray(thin, np.uint8) if thin is not None else None
        rt, rt2, rv = (np.asarray(x, np.float32) for x in (rt, rt2, rv))
        LIB.g_stamp(self.g, ptr(nodes), len(nodes), ptr(th) if th is not None else None,
                    ptr(vias), len(vias), ptr(rt), ptr(rt2), ptr(rv), sign)

    def conflicts(self, nodes, thin, vias, kt, kt2, kv, hadd=0.0):
        nodes, vias = i32(nodes), i32(vias)
        th = np.ascontiguousarray(thin, np.uint8) if thin is not None else None
        out = np.zeros(len(nodes) + len(vias) * 32 + 1, np.int32)
        m = LIB.g_conflicts(self.g, ptr(nodes), len(nodes), ptr(th) if th is not None else None,
                            ptr(vias), len(vias), kt, kt2, kv, hadd, ptr(out))
        return out[:m]
