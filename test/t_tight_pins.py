"""Fine-pitch chips with no room to spare (no KiCad needed):

    python3 test/t_tight_pins.py

A 0.4 mm pitch chip with 0.2 mm pads, 0.2 mm tracks and 0.2 mm clearance leaves a track on a pad's
centre line exactly the clearance from the neighbouring pads: it fits, with nothing to spare."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.affinity import rotate  # noqa: E402
from shapely.geometry import LineString, Point, box  # noqa: E402
from trouting.board import Board  # noqa: E402
from trouting.router import STEPS, Options, Router, step_reach  # noqa: E402

fails = []


def check(what, got, want):
    ok = got == want or (isinstance(want, float) and abs(got - want) < 1e-9)
    print("%s %-66s %s" % ("ok  " if ok else "FAIL", what, got))
    if not ok:
        fails.append(what)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def chip_board(pitch=0.4, pad_w=0.2, clr=0.2, track=0.2, n=6, dy=0.0):
    """A QFN-like chip (n pads on each side, pad_w x 0.6) at (20, 20); every pad joined to a pad of
    its own 5 mm out. dy: the left side's pads shifted by this much (mm), off the grid."""
    nets, pads = {}, []
    rules = {"min_clearance": clr, "min_track": track, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
             "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.3, "via_sizes": []}

    def add(ref, num, net, x, y, w, h):
        pads.append({"ref": ref, "num": num, "net": net, "at": [x, y], "shapes": {"F.Cu": [rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2)]},
                     "pad_type": "SMD", "override": None, "zone_connection": -1, "rot": 0.0, "spoke_angle": 90.0, "clearance": clr})
    k = 0
    for side in range(4):
        ux, uy = [(-1, 0), (0, -1), (1, 0), (0, 1)][side]          # outward
        for i in range(n):
            k += 1
            t = (i - (n - 1) / 2) * pitch
            net = "N%d" % k
            nets[net] = {"class": "Default", "clearance": clr, "width": track, "via_d": 0.6, "via_drill": 0.3}
            x, y = 20 + ux * 1.9 - uy * t, 20 + uy * 1.9 + ux * t
            if side == 0:
                y += dy
            w, h = (0.6, pad_w) if ux else (pad_w, 0.6)
            add("U1", str(k), net, round(x, 4), round(y, 4), w, h)
            tt = (i - (n - 1) / 2) * 1.0
            add("J%d" % (side + 1), str(i + 1), net, round(20 + ux * 8 - uy * tt, 4), round(20 + uy * 8 + ux * tt, 4), 0.6, 0.6)
    return {"layers": ["F.Cu", "B.Cu"], "rules": rules, "nets": nets, "pads": pads, "holes": [], "keepouts": [], "pours": [],
            "tracks": [], "vias": [], "footprints": [], "copper_shapes": [], "mask_openings": [], "outline": [rect(8, 8, 32, 32)],
            "outline_holes": [], "outline_missing": False, "dru": None, "netclasses": {}}


def route(d, **opt):
    o = Options()
    o.log = lambda *a: None
    o.via_cost = 8.0
    o.max_rounds = 40
    for k, v in opt.items():
        setattr(o, k, v)
    r = Router(Board(d), o)
    r.run()
    return r, r.result()


def worst_gap(d, out, clr):
    """The smallest distance, beyond the clearance, between copper of two nets (mm; negative: a violation).
    Tracks and vias are measured by their centre lines and centres, exactly (no buffered polygons)."""
    items = []                                     # (layer, geometry, radius, net)
    for p in d["pads"]:
        for ln, rings in p["shapes"].items():
            items.append((ln, shapely.Polygon(rings[0]), 0.0, p["net"]))
    for t in out["tracks"]:
        items.append((t["layer"], LineString([t["a"], t["b"]]), t["w"] / 2, t["net"]))
    for v in out["vias"]:
        for ln in d["layers"]:
            items.append((ln, Point(v["at"]), v["d"] / 2, v["net"]))
    worst = 1e9
    for i, (la, ga, ra, na) in enumerate(items):
        for lb, gb, rb, nb in items[i + 1:]:
            if la == lb and na != nb:
                worst = min(worst, ga.distance(gb) - ra - rb - clr)
    return worst


def brute_reach(d, via_a=False, via_b=False, res=0.05):
    """step_reach by brute force, with shapely: the nodes (dx^2 + dy^2) from which steps stay d cells apart."""
    steps = [(0, 0)] if via_a else STEPS
    others = [(0, 0)] if via_b else STEPS
    worst, R = 0, int(math.ceil(d)) + 3
    for ax, ay in steps:
        for bx, by in others:
            for ox in range(-R, R + 1):
                for oy in range(-R, R + 1):
                    A, B = LineString([(0, 0), (ax, ay)]) if (ax or ay) else Point(0, 0), \
                        LineString([(ox, oy), (ox + bx, oy + by)]) if (bx or by) else Point(ox, oy)
                    if A.distance(B) < d - 1e-6 / res:
                        worst = max(worst, min((x - p) ** 2 + (y - q) ** 2 for x, y in ((ox, oy), (ox + bx, oy + by))
                                               for p, q in ((0, 0), (ax, ay))) + 1)
    return worst


def corner_board(clr=0.2, track=0.2, seed=3):
    """Net T's two pads far apart, and 60 pads of other nets, rectangles, rounded ones and discs, turned and
    off the grid, with corners and curves to pass."""
    d = chip_board()
    d["pads"], d["nets"] = [], {n: {"class": "Default", "clearance": clr, "width": track, "via_d": 0.6, "via_drill": 0.3} for n in "TA"}
    add = lambda net, num, shape: d["pads"].append({"ref": "X", "num": num, "net": net, "at": list(shape.centroid.coords[0]),
                                                    "shapes": {"F.Cu": [list(shape.exterior.coords)[:-1]]}, "pad_type": "SMD",
                                                    "override": None, "zone_connection": -1, "rot": 0.0, "spoke_angle": 90.0, "clearance": clr})
    add("T", "1", box(10, 10, 10.5, 10.5))
    add("T", "2", box(30, 30, 30.5, 30.5))
    rng = np.random.default_rng(seed)
    for i in range(60):
        x, y = 13 + 2 * (i % 8) + rng.uniform(0, 1), 13 + 2 * (i // 8) + rng.uniform(0, 1)
        w, h, rad = rng.uniform(0.2, 0.9), rng.uniform(0.2, 0.9), rng.choice([0.0, 0.05, 0.15])
        shape = rotate(box(x - w / 2, y - h / 2, x + w / 2, y + h / 2), rng.uniform(0, 90)) if i % 3 else Point(x, y).buffer(w / 2, quad_segs=4)
        add("A", str(i), shape.buffer(rad, quad_segs=4) if rad else shape)
    return d


def exact_step(d, pads, a, b):
    """Distance beyond the clearance from the step a-b to the pads (shapely)."""
    return min(LineString([a, b]).distance(shapely.Polygon(p["shapes"]["F.Cu"][0])) - p["clearance"] for p in pads)


if __name__ == "__main__":
    # ---- steps between grid nodes: how far apart nodes of two paths must be ----
    for d_mm, want in ((0.2, 14), (0.3, 35), (0.4, 62), (0.45, 81)):
        got = round(step_reach(d_mm / 0.05, False, False, 0.05) ** 2 + 0.5)
        check("track to track %.2f mm: nodes need dx^2+dy^2 >= %d (brute force %d)" % (d_mm, want, brute_reach(d_mm / 0.05)), got, want)
    check("a via to a track 0.4 mm, brute force", round(step_reach(8.0, True, False, 0.05) ** 2 + 0.5), brute_reach(8.0, True, False))
    check("a via to a via 0.5 mm, brute force", round(step_reach(10.0, True, True, 0.05) ** 2 + 0.5), brute_reach(10.0, True, True))

    # ---- a node closer to copper than the margin: used only when its steps keep the clearance ----
    d = corner_board()
    b = Board(d)
    r = Router(b, Options())
    pads = [p for p in d["pads"] if p["net"] != "T"]
    n = b.ni["T"]
    ws = [0.2]
    xs, ys = np.meshgrid(np.arange(*[b.to_cell(12, 12)[0], b.to_cell(30, 12)[0]]), np.arange(*[b.to_cell(12, 12)[1], b.to_cell(12, 30)[1]]))
    cells = (ys * b.W + xs).ravel()
    room = b.static_d(n, cells)
    band = cells[(room >= 0.1 - 1e-6) & (room < 0.11)]
    safe = r.safe_cells(n, ws, 0, cells, np.zeros(0, np.int32))
    check("cells just under the margin from the copper", len(band) > 500, True)
    check("some of them are safe, some not", 0 < len(safe) < len(band), True)
    unsafe = np.setdiff1d(band, safe)
    steps_of = lambda v: [(b.cx(v % b.W + dx), b.cy(v // b.W + dy), dx, dy) for dx, dy in STEPS]
    worst_safe, hit = 1.0, 0
    for v in safe:
        for (x, y, dx, dy), u in zip(steps_of(v), [v + dy * b.W + dx for dx, dy in STEPS]):
            if b.static_d(n, np.array([u]))[0] >= 0.1 - 1e-6:
                worst_safe = min(worst_safe, exact_step(d, pads, (b.cx(v % b.W), b.cy(v // b.W)), (x, y)) - 0.1)
    for v in unsafe:
        hit += any(b.static_d(n, np.array([v + dy * b.W + dx]))[0] >= 0.1 - 1e-6 and
                   exact_step(d, pads, (b.cx(v % b.W), b.cy(v // b.W)), (x, y)) < 0.1 - 1e-6 for x, y, dx, dy in steps_of(v))
    check("every step from a safe node keeps the clearance (to 1 nm)", worst_safe >= -1e-6, True)
    check("every node left out has a step that doesn't", hit, len(unsafe))
    print("   %d nodes in the band, %d safe, %d left out" % (len(band), len(safe), len(unsafe)))

    # ---- a chip with no room to spare ----
    d = chip_board()
    r, out = route(d)
    check("zero-slack chip: every net routed", len(out["unrouted"]), 0)
    check("zero-slack chip: nothing closer than the rule (1 nm)", worst_gap(d, out, 0.2) >= -1e-6, True)
    check("zero-slack chip: the pads are named", len(out["tight_pins"]["exact"]), 16)
    print("   %d tracks, %d vias, smallest gap beyond the rule %.6f mm" % (len(out["tracks"]), len(out["vias"]), worst_gap(d, out, 0.2)))
    # safe cells go into the net's own marks: they stay a track's cells only, nothing else
    b = r.b
    mine = {n: set(c[0].tolist()) for n, (c, _) in r.tight.items()}
    check("a net's safe cells are in no other net's own cells", sum(len(mine[n] & (set(r.own[m].tolist()) - mine.get(m, set())))
                                                                       for n in mine for m in r.nets if m != n), 0)
    check("no net is in another's way (occupancy checked on safe cells too)", sum(len(r.conflicts(n)) for n in r.nets), 0)
    ends = 0
    for n in r.nets:                      # a path ends in a pad or on the net's own track, never on a safe cell
        cells = set(np.concatenate([t["cells"] for t in b.terminals[n]]).tolist())
        on = set(int(v) for p_ in r.paths[n] for v in p_)
        for p_ in r.paths[n]:
            for e in (int(p_[0]), int(p_[-1])):
                ends += e not in cells and sum(e in set(int(v) for v in q) for q in r.paths[n]) < 2
    check("every path end is in a pad or on another path of its net", ends, 0)
    r, out = route(d, tight_pins=False)
    check("the same chip without exact distances: nets stay open", len(out["unrouted"]), 16)

    # ---- the pads' centre lines must be on the grid, off it by no more than the room each side has (here clearance 0.19: 0.01) ----
    for clr, dy, left in ((0.2, 0.002, 4), (0.19, 0.005, 0), (0.19, 0.01, 0), (0.19, 0.0101, 4), (0.19, 0.02, 4)):
        d = chip_board(clr=clr, dy=dy)
        r, out = route(d)
        check("pads off the grid by %.3f mm, 0.4 pitch, clearance %.2f: left side open" % (dy, clr),
              len([u for u in out["unrouted"] if int(u["net"][1:]) <= 6]), left)
        check("   ... and nothing closer than the rule", worst_gap(d, out, clr) >= -1e-6, True)
        if r.tight:
            check("   ... the off-grid pads are listed", len(out["tight_pins"]["off_grid"]) > 0, True)

    # ---- no pad that needs it: the same tracks and vias as with the option off ----
    for pitch in (0.5, 0.65):
        d = chip_board(pitch=pitch)
        a, b_ = route(d, tight_pins=False)[1], route(d, tight_pins=True)[1]
        check("pitch %.2f: no tight pad, same tracks and vias as without" % pitch, (a["tracks"], a["vias"]) == (b_["tracks"], b_["vias"]), True)
        check("   ... and nothing in the result about it", "tight_pins" in b_, False)

    if fails:
        sys.exit("FAILED: " + ", ".join(fails))
    print("all ok")
