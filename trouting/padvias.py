"""Vias in large pads (--pad-vias): a grid of the net's own vias inside each big SMD
centre pad (one inside the ring of its part's other pins) whose net is poured on
another copper layer, such as a QFN's exposed pad or a module's ground pads over a
ground plane. They join the pad to the pour for current
and heat. The router takes them as copper already there, so it doesn't add a via of
its own beside the pad.

Off by default. A via in a pad lets solder run down its hole while the board is
soldered; the manufacturer can fill or tent them (via-in-pad) when that matters.
"""

from shapely.affinity import rotate
from shapely.geometry import LineString, MultiPoint, Point
import numpy as np

from .board import poly_of, shape_of

# the plugins' tick box
LABEL = ("Put vias in large centre pads over their net's pour, such as a QFN's ground pad\n"
         "(solder can run into open vias in a pad: have them filled or tented if that matters)")
MIN_AREA = 2.0        # mm^2: a pad this big or bigger gets vias
MIN_PITCH = 1.0       # mm between via centres, the usual thermal via grid
INSET = 0.05          # mm: each via's ring this far inside the pad's edge


def _via_size(d, net):
    r, rules = d["nets"][net], d["rules"]
    dv = max(r["via_d"], rules.get("min_via_d") or 0.0)
    dr = max(r["via_drill"], rules.get("min_via_drill") or 0.0)
    return dv, dr


def _obstacles(d):
    """Copper, holes and no-via keepouts, each (shape, net, its clearance): everything a
    via, which goes through every layer, must keep away from."""
    rules = d["rules"]
    clr = lambda net: (d["nets"].get(net) or {}).get("clearance") or rules.get("min_clearance") or 0.0
    copper, holes, keep = [], [], []
    for p in d["pads"]:
        g = poly_of([r for rings in p["shapes"].values() for r in rings])
        if not g.is_empty:
            copper.append((g, p["net"], p.get("clearance") or clr(p["net"])))
        if p.get("drill_r"):
            holes.append((Point(p["at"]).buffer(p["drill_r"]), p["net"]))
    for s in d.get("copper_shapes", []):
        g = shape_of(s)
        if not g.is_empty:
            copper.append((g, s["net"], clr(s["net"])))
    for t in d["tracks"]:
        copper.append((LineString([t["a"], t["b"]]).buffer(t["w"] / 2), t["net"], clr(t["net"])))
    for v in d["vias"]:
        copper.append((Point(v["at"]).buffer(v["d"] / 2), v["net"], clr(v["net"])))
        if v.get("drill"):
            holes.append((Point(v["at"]).buffer(v["drill"] / 2), v["net"]))
    for h in d["holes"]:
        g = Point(h["at"]).buffer(h["r"])
        holes.append((g, ""))
        copper.append((g, "", max(rules.get("hole_clearance") or 0.0, h.get("clearance") or 0.0)))
    for k in d["keepouts"]:
        if k.get("vias"):
            keep.append(shape_of(k))
    return copper, holes, keep


class _Boxes:
    """The shapes whose bounding box comes within r of a point (any shapely version)."""
    def __init__(self, shapes):
        self.b = np.array([g.bounds for g in shapes], float).reshape(-1, 4)

    def near(self, q, r):
        b = self.b
        return np.nonzero((b[:, 0] <= q.x + r) & (b[:, 2] >= q.x - r) &
                          (b[:, 1] <= q.y + r) & (b[:, 3] >= q.y - r))[0]


def _grid(inner, at, rot, pitch):
    """Points on a grid of this pitch, turned with the pad and centred on it, that lie
    in inner."""
    flat = rotate(inner, -rot, origin=tuple(at))
    x0, y0, x1, y1 = flat.bounds
    nx, ny = int((x1 - x0) / pitch + 1e-9) + 1, int((y1 - y0) / pitch + 1e-9) + 1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pts = []
    for i in range(nx):
        for j in range(ny):
            q = Point(cx + (i - (nx - 1) / 2) * pitch, cy + (j - (ny - 1) / 2) * pitch)
            if flat.contains(q):
                pts.append(rotate(q, rot, origin=tuple(at)))
    return pts


def pad_vias(d, min_area=MIN_AREA):
    """The vias to add, as the routes write them ({"net", "at", "d", "drill", "layers"}),
    and per pad how many: ([vias], [(pad name, net, count)])."""
    rules = d["rules"]
    layers = d["layers"]
    only = set(d["route_nets"]) if d.get("route_nets") is not None else None
    outline = poly_of(d["outline"]).difference(poly_of(d.get("outline_holes", [])))
    edge = rules.get("edge_clearance") or 0.3
    h2h = rules.get("hole_to_hole") or 0.25
    hole_clr = rules.get("hole_clearance") or 0.25
    pours = {}
    for z in d["pours"]:
        for ln in z["layers"]:
            pours.setdefault(z["net"], {}).setdefault(ln, []).append(shape_of(z))
    copper, holes, keep = _obstacles(d)
    c_tree = _Boxes([g for g, _, _ in copper])
    h_tree = _Boxes([g for g, _ in holes])
    k_tree = _Boxes(keep)
    by_ref = {}
    for p in d["pads"]:
        by_ref.setdefault(p["ref"], []).append(p)
    out, per_pad = [], []
    for p in d["pads"]:
        net = p["net"]
        if not net or net not in d["nets"] or p.get("drill_r") or (only is not None and net not in only):
            continue
        # a centre pad: inside the ring of its part's other pins (a QFN's exposed pad, a
        # module's ground pads), not a connector's mounting tab or a capacitor's end
        ring = [q["at"] for q in by_ref[p["ref"]] if q["num"] != p["num"]]
        if len(ring) < 3 or not MultiPoint(ring).convex_hull.contains(Point(p["at"])):
            continue
        on = [ln for ln in p["shapes"] if ln in layers]
        g = poly_of([r for ln in on for r in p["shapes"][ln]])
        if len(on) != 1 or g.area < min_area:
            continue
        # a pour of the net on another layer, under the pad
        under = [s for ln, ss in pours.get(net, {}).items() if ln != on[0] for s in ss if s.intersects(g)]
        if not under:
            continue
        dv, dr = _via_size(d, net)
        mine = d["nets"][net].get("clearance") or rules.get("min_clearance") or 0.0
        pitch = max(MIN_PITCH, 1.5 * dv, dr + h2h)
        inner = g.buffer(-(dv / 2 + INSET))
        if inner.is_empty:
            continue
        cand = _grid(inner, p["at"], p.get("rot", 0.0), pitch)
        if not cand:          # too narrow for a grid line through its middle: its centre, if it fits
            c = Point(p["at"])
            cand = [c] if inner.contains(c) else []
        placed = []
        for q in cand:
            if not any(s.contains(q) for s in under):
                continue
            if not outline.buffer(-(dv / 2 + edge)).contains(q):
                continue
            ok = True
            for i in c_tree.near(q, dv / 2 + 2.0):
                og, onet, oc = copper[i]
                if onet == net and onet:
                    continue
                dist = og.distance(q)
                if dist < dv / 2 + max(mine, oc) - 1e-6 or dist < dr / 2 + hole_clr - 1e-6:
                    ok = False
                    break
            if ok:
                for i in h_tree.near(q, dr / 2 + h2h + 2.0):
                    if holes[i][0].distance(q) < dr / 2 + h2h - 1e-6:
                        ok = False
                        break
            if ok:
                ok = not any(keep[i].distance(q) < dv / 2 for i in k_tree.near(q, dv / 2))
            if ok:
                placed.append({"net": net, "at": [round(q.x, 4), round(q.y, 4)], "d": dv, "drill": dr,
                               "layers": [layers[0], layers[-1]], "locked": False, "added": True})
        if placed:
            out += placed
            per_pad.append(("%s.%s" % (p["ref"], p["num"]), net, len(placed)))
    return out, per_pad


def add_pad_vias(board_json, log, min_area=MIN_AREA):
    """Put the vias in the dumped board, as copper already there; says what it added."""
    import json
    with open(board_json, encoding="utf-8") as fh:
        d = json.load(fh)
    vias, per_pad = pad_vias(d, min_area)
    if not vias:
        log("vias in large pads: no centre pad of %g mm^2 or more over its net's pour on another layer had room" % min_area)
        return 0
    d["vias"] += vias
    with open(board_json, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    nets = sorted({n for _, n, _ in per_pad})
    log("vias in large pads: %d in %d pads (%s): %s" % (
        len(vias), len(per_pad), ", ".join(nets),
        ", ".join("%s %d" % (name, k) for name, _, k in per_pad[:10]) + (", ..." if len(per_pad) > 10 else "")))
    return len(vias)


def added_vias(d):
    """The vias add_pad_vias put in, for the routes to write."""
    return [{k: v[k] for k in ("net", "at", "d", "drill", "layers")} for v in d["vias"] if v.get("added")]
