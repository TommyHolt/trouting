"""Length matching for differential pairs, after routing: the shorter net of each
pair gets bumps (a meander, on the side away from its partner) on its longest
straight tracks until the two are as long, within the pair's skew rule (a
.kicad_dru `skew` constraint) or TOLERANCE without one. Each bump keeps the
clearance from every other net's copper on its layer, from holes and the board
edge; where none fits, the pair stays as routed and the log says so.

Lengths are the nets' copper, as the log's pair report gives them.
"""
import math

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from .board import poly_of, shape_of

TOLERANCE = 0.1           # mm the two may differ by, without a skew rule
MAX_BUMPS = 12            # on one track


class _Copper:
    """Copper on one layer, for clearance checks: shapes with their net and clearance."""
    def __init__(self):
        self.g, self.net, self.clr, self.src = [], [], [], []

    def add(self, g, net, clr, src=None):
        if not g.is_empty:
            self.g.append(g)
            self.net.append(net)
            self.clr.append(clr)
            self.src.append(src)          # the routed track it is, if one

    def near(self, bounds, r):
        x0, y0, x1, y1 = bounds
        b = self.b
        return np.nonzero((b[:, 0] <= x1 + r) & (b[:, 2] >= x0 - r) & (b[:, 1] <= y1 + r) & (b[:, 3] >= y0 - r))[0]

    def done(self):
        self.b = np.array([g.bounds for g in self.g], float).reshape(-1, 4)

    def clear(self, shape, net, mine):
        """True if shape (a piece of track) keeps its clearance from every other net's
        copper: mine is its own net's clearance (KiCad keeps the larger of the two)."""
        for i in self.near(shape.bounds, 3.0):
            if self.net[i] == net:
                continue
            if self.g[i].distance(shape) < max(mine, self.clr[i]) - 1e-6:
                return False
        return True


def _layers(d, out):
    """{layer: _Copper} of everything routed and fixed, tracks as their outlines."""
    rules = d["rules"]
    clr = lambda net: (d["nets"].get(net) or {}).get("clearance") or rules.get("min_clearance") or 0.0
    hole_clr = rules.get("hole_clearance") or 0.25
    L = {ln: _Copper() for ln in d["layers"]}
    for p in d["pads"]:
        for ln, rings in p["shapes"].items():
            if ln in L:
                L[ln].add(poly_of(rings), p["net"], p.get("clearance") or clr(p["net"]))
        if p.get("drill_r"):
            for c in L.values():
                c.add(Point(p["at"]).buffer(p["drill_r"]), p["net"], hole_clr)
    for s in d.get("copper_shapes", []):
        if s["layer"] in L:
            L[s["layer"]].add(shape_of(s), s["net"], clr(s["net"]))
    for t in list(d["tracks"]) + list(out["tracks"]):
        if t["layer"] in L:
            L[t["layer"]].add(LineString([t["a"], t["b"]]).buffer(t["w"] / 2), t["net"], clr(t["net"]), t)
    for v in list(d["vias"]) + list(out["vias"]):
        for c in L.values():
            c.add(Point(v["at"]).buffer(v["d"] / 2), v["net"], clr(v["net"]))
            if v.get("drill"):
                c.add(Point(v["at"]).buffer(v["drill"] / 2), v["net"], hole_clr)
    for h in d["holes"]:
        for c in L.values():
            c.add(Point(h["at"]).buffer(h["r"]), "", max(hole_clr, h.get("clearance") or 0.0))
    for k in d["keepouts"]:
        if k.get("tracks"):
            for ln in k["layers"]:
                if ln in L:
                    L[ln].add(shape_of(k), "", 0.0)
    for c in L.values():
        c.done()
    return L


def _pours(d, inner):
    """{layer: [(net, its pour's area on the board, pour clearance, min width)]}."""
    out = {}
    for z in d["pours"]:
        g = shape_of(z).intersection(inner)
        if g.is_empty or not z["net"]:
            continue
        clr = max(z.get("clearance") or 0.0, (d["nets"].get(z["net"]) or {}).get("clearance") or 0.0)
        for ln in z["layers"]:
            out.setdefault(ln, []).append((z["net"], g, clr, z.get("min_width") or 0.0))
    return out


def _pieces(region, obst, mw):
    f = region.difference(unary_union(obst)) if obst else region
    if mw > 0:
        f = f.buffer(-mw / 2).buffer(mw / 2)
    return [] if f.is_empty else list(getattr(f, "geoms", [f]))


def _groups(pieces, taps):
    """For each tap (a shape), the group of pieces it is in (pieces joined by a tap that
    touches several count as one), or None if it touches none."""
    parent = list(range(len(pieces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    hits = [[i for i, q in enumerate(pieces) if q.intersects(tp)] for tp in taps]
    for h in hits:
        for i in h[1:]:
            parent[find(i)] = find(h[0])
    return [find(h[0]) if h else None for h in hits]


def _pour_ends(cop, pours):
    """The ends of a poured net's tracks that touch nothing else of the net on the layer:
    the pour joins them, so it has to keep reaching them. [(point, net, room it needs)]"""
    out = []
    for pn, _, pclr, mw in pours:
        for i, src in enumerate(cop.src):
            if src is None or cop.net[i] != pn:
                continue
            for e in (src["a"], src["b"]):
                pt = Point(e)
                if any(j != i and cop.net[j] == pn and cop.g[j].distance(pt) < src["w"] / 2
                       for j in cop.near(pt.bounds, 0.5)):
                    continue
                out.append((pt, pn, pclr, max(mw, 0.2) + src["w"] / 2))
    return out


def _pours_ok(cop, pours, t, body, net, mine, ends=()):
    """True if the meander body, in place of track t, cuts no other net's pour on the
    layer apart: every bit of that net's copper near it that the pour joined to the
    rest (or to the copper further off) still is."""
    for pt, pn, pclr, room in ends:
        if pn != net and body.distance(pt) < max(pclr, mine) + room:
            return False
    x0, y0, x1, y1 = body.bounds
    win = box(x0 - 3.0, y0 - 3.0, x1 + 3.0, y1 + 3.0)
    old = LineString([t["a"], t["b"]]).buffer(t["w"] / 2)
    idx = cop.near(win.bounds, 0.5)
    for pn, area, pclr, mw in pours:
        if pn == net or not area.intersects(win):
            continue
        region = area.intersection(win)
        obst = [cop.g[i].buffer(max(pclr, cop.clr[i])) for i in idx if cop.net[i] != pn and cop.src[i] is not t]
        # the pour's own net's copper here, and the window's edge (the pour beyond it)
        taps = [cop.g[i] for i in idx if cop.net[i] == pn] + [win.exterior.buffer(0.01)]
        before = _groups(_pieces(region, obst + [old.buffer(max(pclr, mine))], mw), taps)
        after = _groups(_pieces(region, obst + [body.buffer(max(pclr, mine))], mw), taps)
        for i in range(len(taps)):
            if before[i] is None:
                continue
            if after[i] is None:
                return False
            for j in range(i):
                if before[j] is not None and before[j] == before[i] and after[j] != after[i]:
                    return False
    return True


def _meander(k, h, s):
    """k bumps of height h, s wide and s apart, corners cut at 45 degrees: the points,
    x along the track from 0, y out to the side; and the span along."""
    c = min(s, h) / 3.0
    pts = []
    for i in range(k):
        x = c + i * 2 * s
        pts += [(x - c, 0.0), (x, c), (x, h - c), (x + c, h), (x + s - c, h), (x + s, h - c), (x + s, c),
                (x + s + c, 0.0)]
    return pts, pts[-1][0]


def _gain(k, h, s):
    pts, span = _meander(k, h, s)
    return LineString(pts).length - span


def _height(k, need, s, cap):
    """The bump height that adds need mm with k bumps (at most cap)."""
    if _gain(k, cap, s) <= need:
        return cap
    lo, hi = 0.0, cap
    for _ in range(40):
        mid = (lo + hi) / 2
        if _gain(k, mid, s) < need:
            lo = mid
        else:
            hi = mid
    return hi


def _place(t, x0, side, k, h, s):
    """The meander on track t, starting x0 mm from its start, to one side (+1 left, -1
    right): its points on the board."""
    (ax, ay), (bx, by) = t["a"], t["b"]
    ln = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / ln, (by - ay) / ln
    vx, vy = -uy * side, ux * side
    pts, _ = _meander(k, h, s)
    return [(round(ax + ux * (x0 + x) + vx * y, 4), round(ay + uy * (x0 + x) + vy * y, 4)) for x, y in pts]


def _skew_rule(board, net):
    """The pair's skew limit from the .kicad_dru (mm), else None."""
    R = getattr(board, "rules", None)
    if R is None or not getattr(R, "rules", None):       # (a Rules is false without clearance rules)
        return None
    try:
        outs = R.single("skew", board.obj("Track", board.ni[net]), None, {})
    except Exception:
        return None
    vals = [o["max"] for o in outs if "max" in o]
    return min(vals) if vals else None


def _length(out, net):
    return sum(math.dist(t["a"], t["b"]) for t in out["tracks"] if t["net"] == net)


def match(out, pairs, board, log=None):
    """Even out each pair's two lengths in out (the router's result, changed in place).
    Returns lines for the log."""
    d = board.d
    lines = []
    copper = pours = None
    ends = {}                   # per layer: poured nets' track ends the pour joins
    for pr in pairs:
        p, n = pr["p"], pr["n"]
        lp, lq = _length(out, p), _length(out, n)
        if not lp or not lq:
            continue
        tol = _skew_rule(board, p)
        tol = TOLERANCE if tol is None else tol
        diff = abs(lp - lq)
        if diff <= tol:
            continue
        short, other = (p, n) if lp < lq else (n, p)
        if copper is None:
            copper = _layers(d, out)
        mine = (d["nets"].get(short) or {}).get("clearance") or d["rules"].get("min_clearance") or 0.0
        edge = d["rules"].get("edge_clearance") or 0.3
        inner = poly_of(d["outline"]).difference(poly_of(d.get("outline_holes", []))).buffer(-edge)
        if pours is None:
            pours = _pours(d, poly_of(d["outline"]).difference(poly_of(d.get("outline_holes", []))))
        need = diff - tol / 2          # aim at the middle of the tolerance
        added = 0.0
        tracks = sorted([t for t in out["tracks"] if t["net"] == short], key=lambda t: -math.dist(t["a"], t["b"]))
        for t in tracks:
            if need - added <= tol / 2:
                break
            w = t["w"]
            ln = math.dist(t["a"], t["b"])
            s = max(3 * w, w + mine)
            margin = max(2 * w, 0.3)
            room = ln - 2 * margin
            if room < 2 * s:
                continue
            cap = max(1.0, 5 * w)
            kmax = min(MAX_BUMPS, int((room + s) / (2 * s)))
            # the side away from the partner
            mid = ((t["a"][0] + t["b"][0]) / 2, (t["a"][1] + t["b"][1]) / 2)
            ux, uy = (t["b"][0] - t["a"][0]) / ln, (t["b"][1] - t["a"][1]) / ln
            part = [LineString([q["a"], q["b"]]) for q in out["tracks"] if q["net"] == other and q["layer"] == t["layer"]]

            def far(side):
                pt = Point(mid[0] - uy * side * (w + mine), mid[1] + ux * side * (w + mine))
                return min((g.distance(pt) for g in part), default=1e9)
            sides = sorted((1, -1), key=lambda sd: -far(sd))
            idx = next(i for i, q in enumerate(out["tracks"]) if q is t)

            def fits(x0, side, k, h):
                pts = _place(t, x0, side, k, h, s)
                body = LineString(pts).buffer(w / 2)
                return pts if (inner.contains(body) and copper[t["layer"]].clear(body, short, mine) and
                               _pours_ok(copper[t["layer"]], pours.get(t["layer"], []), t, body, short, mine,
                                         ends.setdefault(t["layer"], _pour_ends(copper[t["layer"]],
                                                                                pours.get(t["layer"], []))))) else None

            def spots(span):
                """Where the meander may start along the track: the middle first."""
                free = ln - 2 * margin - span
                return sorted({round(margin + free * f, 4) for f in (0.5, 0.0, 1.0, 0.25, 0.75)},
                              key=lambda x: abs(x - (ln - span) / 2)) if free >= 0 else []
            # all that is still missing, with as few bumps as do it; else the most that
            # fits here (lower bumps), and the rest on the next track
            done, best = None, None
            for side in sides:
                for k in range(1, kmax + 1):
                    h = _height(k, need - added, s, cap)
                    for x0 in spots(_meander(k, h, s)[1]):
                        pts = fits(x0, side, k, h)
                        if pts:
                            done = (pts, _gain(k, h, s))
                            break
                        lo, hi = w, h
                        if lo >= hi or not fits(x0, side, k, lo):
                            continue
                        for _ in range(8):
                            mid = (lo + hi) / 2
                            lo, hi = (mid, hi) if fits(x0, side, k, mid) else (lo, mid)
                        g = _gain(k, lo, s)
                        if best is None or g > best[1]:
                            best = (fits(x0, side, k, lo), g)
                    if done:
                        break
                if done:
                    break
            done = done or best
            if not done:
                continue
            pts, g = done
            a, b = tuple(t["a"]), tuple(t["b"])
            chain = [a] + pts + [b]
            new = [dict(t, a=list(chain[i]), b=list(chain[i + 1])) for i in range(len(chain) - 1)
                   if chain[i] != chain[i + 1]]
            out["tracks"][idx:idx + 1] = new
            for q in new:
                copper[t["layer"]].add(LineString([q["a"], q["b"]]).buffer(w / 2), short,
                                       (d["nets"].get(short) or {}).get("clearance") or 0.0)
            copper[t["layer"]].done()
            added += g
        lp2, lq2 = _length(out, p), _length(out, n)
        if added:
            lines.append("%s/%s: %.1f mm added to %s: now %.2f and %.2f mm (%.2f apart, within %.2g: %s)"
                         % (p, n, added, short, lp2, lq2, abs(lp2 - lq2), tol,
                            "yes" if abs(lp2 - lq2) <= tol + 1e-6 else "no, no more room"))
        else:
            lines.append("%s/%s: %.2f mm apart, no room on %s to even it out" % (p, n, diff, short))
    return lines
