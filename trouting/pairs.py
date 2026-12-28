"""Differential pairs: two nets routed side by side, at the pair's width and gap.

A pair is two nets KiCad would take as one: names that differ only in a last
+/-, P/N (before any trailing digits and _), as USB_D+/USB_D- or LVDS_P0/LVDS_N0;
DP/DM as well (USB_DP/USB_DM), which many USB parts name their pins.

Each pair is routed first, as one track as wide as both and the gap between
(its spine), from part to part: each part with pads of both nets is one end
(a connector, an ESD chip, the chip), and so are two series parts side by side,
one in each net (a pair's series resistors); the nets beyond those are a pair as
well. The spine stays on one layer. Then it
splits into the two nets' tracks, one each side of its centre, cut back
wherever they would come too close to other copper (near the parts: the other
net's pads). Those go to the router as tracks already on the board: it routes
the rest of the board around them, and joins their ends to the pads.
"""
import copy
import math

import numpy as np
from shapely.geometry import LineString
from shapely.ops import substring
from shapely.ops import unary_union

from .board import Board, poly_of
from .nets import complement, is_power

PAIR_CLASS = "~pair"
RES = 0.05                                       # the router's grid (mm)


def _centre(pads):
    return (sum(q["at"][0] for q in pads) / len(pads), sum(q["at"][1] for q in pads) / len(pads))


SERIES_NEAR = 5.0                       # (mm: a pair's two series resistors, or test points)


def find_pairs(d):
    """The pairs to route side by side: [{"p", "n", "ends", "refs", "of"}]. ends: where
    the pair starts and stops, each a list of (part, net) whose pads make that end:
    a part with pads of both nets (a connector, an ESD chip, the chip), or two parts
    side by side, one in each net: in series (a pair's series resistors), or test
    points. At least two
    ends, else there's nothing to run side by side. refs: the ends' names, for the log.

    The nets beyond a pair's series parts are a pair too (often ones KiCad named
    itself, as Net-(J1-D+-PadA6)), and so are the other two nets of a part with pads of
    both and just two more (a common mode choke); of: the pair they come from (whose
    width and gap they take), else None. Not supply nets (B+/B-), not poured ones,
    not ones with tracks already."""
    nets = d["nets"]
    poured = {z["net"] for z in d.get("pours", [])}
    only = set(d["route_nets"]) if d.get("route_nets") is not None else None
    routed = {t["net"] for t in d["tracks"]} | {v["net"] for v in d["vias"]}
    by_net, by_ref = {}, {}
    for q in d["pads"]:
        if q["net"] in nets:
            by_net.setdefault(q["net"], {}).setdefault(q["ref"], []).append(q)
        by_ref.setdefault(q["ref"], []).append(q)

    def free(m):
        """Net m may be part of a pair."""
        return (m in nets and m not in poured and m not in routed and not is_power(m, nets[m].get("class"))
                and (only is None or m in only))

    def beyond(ref, m):
        """Part ref in series on net m (two pads, the other on another net): that net;
        a part with pads of m only (a test point): ""; else None."""
        ps = by_ref.get(ref, [])
        other = {q["net"] for q in ps} - {m}
        if not other:
            return ""
        if len(ps) == 2 and len(other) == 1:
            return next(iter(other))
        return None

    def ends_of(p, n):
        """(ends, {(net beyond p, net beyond n): (part on p, part on n)})."""
        rp, rn = by_net.get(p, {}), by_net.get(n, {})
        ends = [[(r, p), (r, n)] for r in sorted(rp) if r in rn]
        cand = []
        for a in rp:
            xa = beyond(a, p)
            if a in rn or xa is None:
                continue
            for b in rn:
                xb = beyond(b, n)
                # (two in series, or two test points: not one of each)
                if b in rp or xb is None or bool(xa) != bool(xb) or (xa and xb == xa):
                    continue
                dd = math.dist(_centre(by_ref[a]), _centre(by_ref[b]))
                if dd <= SERIES_NEAR:
                    cand.append((dd, a, b, xa, xb))
        used, further = set(), {}
        for dd, a, b, xa, xb in sorted(cand):
            if a in used or b in used:
                continue
            used |= {a, b}
            ends.append([(a, p), (b, n)])
            if xa:
                further[(xa, xb)] = (a, b)
        return ends, further

    out, seen, todo = [], set(), []
    for p in sorted(nets):
        c = complement(p, nets)
        if c and c[1]:
            todo.append((p, c[0], None))
    while todo:
        p, n, of = todo.pop(0)
        if p in seen or n in seen or not (free(p) and free(n)):
            continue
        seen |= {p, n}
        ends, further = ends_of(p, n)
        # (a part with these two and just two more nets: those two are a pair as well)
        for r in sorted(set(by_net.get(p, {})) & set(by_net.get(n, {}))):
            rest = sorted({q["net"] for q in by_ref[r]} - {p, n})
            if len(rest) == 2:
                further.setdefault(tuple(rest), None)
        for (x, y) in further:
            todo.append((x, y, (p, n)))
        if len(ends) >= 2:
            refs = ["+".join(sorted({r for r, _ in e})) for e in ends]
            out.append({"p": p, "n": n, "ends": ends, "refs": refs, "of": of})
    return out


def dims(d, p, n, min_track):
    """(width, gap) of pair p/n: its net class's differential pair width and gap
    (the .kicad_pro), else its track width and clearance; never under the board's
    minimum track nor the two nets' clearance."""
    rp, rn = d["nets"][p], d["nets"][n]
    w = g = None
    for c in (rp.get("class") or "Default").split(","):
        nc = (d.get("netclasses") or {}).get(c.strip()) or {}
        if nc.get("dp_width"):
            w, g = nc["dp_width"], nc.get("dp_gap")
            break
    w = max(w or rp["width"], min_track)
    g = max(g or 0.0, rp["clearance"], rn["clearance"])
    return round(w, 4), round(g, 4)


def _has_dp(d, p):
    return any(((d.get("netclasses") or {}).get(c.strip()) or {}).get("dp_width")
               for c in (d["nets"][p].get("class") or "Default").split(","))


def _pads_on(pads, ln):
    gs = [poly_of(p["shapes"][ln]) for p in pads if ln in p["shapes"]]
    return unary_union(gs) if gs else None


def spine_board(d, pairs):
    """The board for routing the spines: each pair one net (~pair i), as wide as both
    tracks and the gap; at each of its parts, its pads and the hull around them are
    that net's copper (one end). Only the spines are routed."""
    d2 = copy.deepcopy(d)
    d2["netclasses"] = dict(d2.get("netclasses") or {})
    names = []
    for i, pr in enumerate(pairs):
        v = "%s%d" % (PAIR_CLASS, i)
        names.append(v)
        rp = d["nets"][pr["p"]]
        fat = 2 * pr["w"] + pr["g"] + 0.05          # (a cell more: the corners of the two lines)
        clr = max(rp["clearance"], d["nets"][pr["n"]]["clearance"])
        d2["nets"][v] = {"class": v, "clearance": clr, "width": fat, "via_d": rp["via_d"], "via_drill": rp["via_drill"]}
        d2["netclasses"][v] = {"clearance": clr, "width": fat, "via_d": rp["via_d"], "via_drill": rp["via_drill"]}
        for end in pr["ends"]:
            pads = [q for q in d2["pads"] if (q["ref"], q["net"]) in end]
            for q in pads:
                q["net"] = v
            for ln in d["layers"]:
                g = _pads_on(pads, ln)
                if g is not None and not g.is_empty:
                    h = g.convex_hull
                    d2["copper_shapes"].append({"net": v, "layer": ln, "polys": [list(h.exterior.coords)], "holes": [[]]})
    d2["route_nets"] = names
    return d2, names


def route_spines(d, pairs, log):
    """Route the pairs' spines on one layer each: {pair index: [polyline per path, as
    (layer name, [(x, y), ...])]}."""
    from .router import Options, Router
    d2, names = spine_board(d, pairs)
    b = Board(d2)
    o = Options()
    o.neck_cost = 0.0                    # the spine never narrows: both tracks would
    o.log = lambda *a: None
    r = Router(b, o)
    every = np.arange(b.L * b.WH, dtype=np.int32)
    for n in r.nets:
        r.novia[n] = every               # (one layer: a via pair is for later)
    r.run()
    out = {}
    for i, v in enumerate(names):
        n = b.ni[v]
        polys = []
        for path in r.paths.get(n, []):
            pts = [b.node_xy(int(x)) for x in path]
            xy = [(round(b.cx(x), 4), round(b.cy(y), 4)) for _, x, y in pts]
            xy = [p for k, p in enumerate(xy) if k == 0 or p != xy[k - 1]]
            if len(xy) >= 2:
                polys.append((b.layers[pts[0][0]], xy))
        out[i] = (polys, bool(r.failed.get(n)))
    return out


def _clean(xy):
    """A polyline without its collinear middle points."""
    out = [xy[0]]
    for k in range(1, len(xy) - 1):
        a, p, c = out[-1], xy[k], xy[k + 1]
        if abs((p[0] - a[0]) * (c[1] - p[1]) - (p[1] - a[1]) * (c[0] - p[0])) > 1e-9:
            out.append(p)
    out.append(xy[-1])
    return out


def _sides(xy, D, res):
    """The two lines beside the centre line xy (octilinear, on cell centres), left and
    right, each in xy's direction, at least D apart and on the grid: on a straight
    run a whole number of cells apart, on a diagonal one a whole number of the
    diagonal's steps (res / sqrt 2), so that grid tracks can lie exactly on them."""
    segs = []
    for a, c in zip(xy, xy[1:]):
        dx, dy = c[0] - a[0], c[1] - a[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-9:
            continue
        u = (dx / ln, dy / ln)
        diag = abs(abs(u[0]) - abs(u[1])) < 1e-6
        step = res / math.sqrt(2) if diag else res
        k = int(math.ceil(D / step - 1e-6))
        segs.append((a, c, u, (k // 2) * step, (k - k // 2) * step))
    if not segs:
        return None
    res_ = []
    for side in (0, 1):
        pts, prev = [], None
        for i, (a, c, u, o1, o2) in enumerate(segs):
            nrm = (-u[1], u[0]) if side == 0 else (u[1], -u[0])
            o = o1 if side == 0 else o2
            pa = (a[0] + nrm[0] * o, a[1] + nrm[1] * o)
            if i == 0:
                pts.append(pa)
            else:
                # the corner: where this offset line meets the last one
                (qa, qu) = prev
                det = qu[0] * u[1] - qu[1] * u[0]
                if abs(det) < 1e-9:
                    pts.append(pa)
                else:
                    t = ((pa[0] - qa[0]) * u[1] - (pa[1] - qa[1]) * u[0]) / det
                    pts.append((qa[0] + qu[0] * t, qa[1] + qu[1] * t))
            prev = (pa, u)
        a, c, u, o1, o2 = segs[-1]
        nrm = (-u[1], u[0]) if side == 0 else (u[1], -u[0])
        o = o1 if side == 0 else o2
        pts.append((c[0] + nrm[0] * o, c[1] + nrm[1] * o))
        res_.append([(round(x, 4), round(y, 4)) for x, y in pts])
    return res_


def _end_cost(ends, pads, p, n, lines):
    """For a choice of sides (lines: {net: line}), at each of the line's two ends: must
    the two nets' ways on from the line's end to their pads there cross? (Any pad of the
    net near the end will do: a USB-C connector has two of each, joined anyway.) And
    how long are the shortest ways? ([crossing at the start, at the end], length in all)."""
    cross, length = [], 0.0
    for e in ends:
        ways = {}
        for m in (p, n):
            at = lines[m][e]
            ds = sorted((math.dist(at, q["at"]), q["at"]) for q in pads[m])
            if not ds:
                ways[m] = []
                continue
            length += ds[0][0]
            ways[m] = [LineString([at, q]) for dd, q in ds if dd <= ds[0][0] + 1.5 and dd > 1e-9]
        cross.append(bool(ways[p] and ways[n] and all(a.crosses(b) for a in ways[p] for b in ways[n])))
    return cross, length


def _cut(xy, at_start, at_end, cut):
    """Polyline xy without cut mm at the start and/or end; None if too little is left."""
    line = LineString(xy)
    a, b = (cut if at_start else 0.0), line.length - (cut if at_end else 0.0)
    if b - a < 2 * cut:
        return None
    return [list(c) for c in substring(line, a, b).coords]


def lanes(d, pairs, spines):
    """The spines split into the two nets' lines, one each side of the centre:
    ([{"net", "layer", "xy"}], notes). Which net takes which side: the one where their
    ways on to their pads don't cross at the ends (else the shorter ways). Where they
    cross whichever side, the two have to swap over: the lines stop short of that end,
    to leave the router room for it."""
    out, notes = [], []
    res = RES
    for i, pr in enumerate(pairs):
        polys, failed = spines.get(i, ([], True))
        p, n, w, g = pr["p"], pr["n"], pr["w"], pr["g"]
        if not polys:
            notes.append("%s/%s: no room to run them side by side; routed as two nets" % (p, n))
            continue
        pads = {m: [q for q in d["pads"] if q["net"] == m] for m in (p, n)}
        cut = max(2.0, 4 * (w + g))
        run = 0.0
        for ln, xy in polys:
            xy = _clean(xy)
            sides = _sides(xy, w + g, res)
            if sides is None:
                continue
            left, right = sides
            choices = [{p: left, n: right}, {p: right, n: left}]
            costs = [_end_cost((0, -1), pads, p, n, c) for c in choices]
            k = min((0, 1), key=lambda k: (sum(costs[k][0]), costs[k][1]))
            lines, crossing = choices[k], costs[k][0]
            got = {m: _cut(lines[m], crossing[0], crossing[1], cut) if any(crossing) else lines[m] for m in (p, n)}
            if got[p] is None or got[n] is None:
                continue
            for m in (p, n):
                out.append({"net": m, "layer": ln, "xy": [list(a) for a in got[m]]})
            run += LineString(got[p]).length
        notes.append("%s/%s: side by side for up to %.1f mm (%.3g mm tracks, %.3g mm apart)%s"
                     % (p, n, run, w, g, "; not to every part" if failed else ""))
    return out, notes


def route_pairs(d, log):
    """The pairs' lines, for the router to keep each net to its own: (lanes, {net:
    track width}, pairs, notes). No pairs: ([], {}, [], [])."""
    pairs = find_pairs(d)
    if not pairs:
        return [], {}, [], []
    mt = d["rules"].get("min_track") or 0.0
    for pr in pairs:
        # (the nets beyond series parts: the pair's own width and gap, if their class has
        # none of its own)
        src = pr["of"] if pr["of"] and not _has_dp(d, pr["p"]) else (pr["p"], pr["n"])
        pr["w"], pr["g"] = dims(d, src[0], src[1], mt)
    spines = route_spines(d, pairs, log)
    out, notes = lanes(d, pairs, spines)
    widths = {m: pr["w"] for pr in pairs for m in (pr["p"], pr["n"])}
    return out, widths, pairs, notes


def report(out, pairs):
    """Lines for the log: each pair's two lengths as routed (out: the router's result),
    and how far the two run side by side (within the gap and a little more)."""
    from shapely.ops import unary_union as union
    lines = []
    for pr in pairs:
        segs = {m: [t for t in out["tracks"] if t["net"] == m] for m in (pr["p"], pr["n"])}
        ln = {m: sum(math.dist(t["a"], t["b"]) for t in ts) for m, ts in segs.items()}
        if not ln[pr["p"]] or not ln[pr["n"]]:
            continue
        side = 0.0
        for layer in {t["layer"] for t in segs[pr["p"]]}:
            a = [LineString([t["a"], t["b"]]) for t in segs[pr["p"]] if t["layer"] == layer and t["a"] != t["b"]]
            b = [LineString([t["a"], t["b"]]) for t in segs[pr["n"]] if t["layer"] == layer and t["a"] != t["b"]]
            if a and b:
                side += union(a).intersection(union(b).buffer(pr["w"] + pr["g"] + 0.02)).length
        lines.append("%s/%s: %.1f and %.1f mm long (%.1f mm apart), side by side for %.1f mm"
                     % (pr["p"], pr["n"], ln[pr["p"]], ln[pr["n"]], abs(ln[pr["p"]] - ln[pr["n"]]), side))
    return lines
