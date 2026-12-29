"""Length matching of differential pairs (no KiCad needed):

    python3 test/t_tune.py
    TROUTING_PLUGIN_DIR=.../plugins KICAD_PYTHON test/t_tune.py   (the package as KiCad installs it)

Two nets run side by side, one 1 mm longer: the shorter gets bumps on the side away
from its partner until they are within the tolerance, kept clear of other copper;
where there is no room, the tracks stay as they were."""
import copy
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.environ.get("TROUTING_PLUGIN_DIR")
sys.path[:0] = [PLUG, os.path.join(PLUG, "_deps")] if PLUG else [ROOT]
from shapely.geometry import LineString  # noqa: E402

from trouting.board import Board  # noqa: E402
from trouting.tune import TOLERANCE, match  # noqa: E402

fails = []


def check(what, got, want=True):
    ok = got == want
    print("%s %-70s %s" % ("ok  " if ok else "FAIL", what, got))
    if not ok:
        fails.append(what)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def board(dru=None):
    clr = 0.2
    rules = {"min_clearance": clr, "min_track": 0.15, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
             "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.3, "via_sizes": []}
    nets = {n: {"class": "Default", "clearance": clr, "width": 0.2, "via_d": 0.6, "via_drill": 0.3}
            for n in ("D+", "D-", "X")}
    pads = []
    for ref, x in (("J1", 10), ("U1", 30)):
        for net, y in (("D+", 20.0), ("D-", 20.4)):
            pads.append({"ref": ref, "num": net, "net": net, "at": [x, y],
                         "shapes": {"F.Cu": [rect(x - 0.15, y - 0.1, x + 0.15, y + 0.1)]}, "pad_type": "SMD",
                         "override": None, "zone_connection": -1, "rot": 0.0, "spoke_angle": 90.0, "clearance": clr})
    return {"layers": ["F.Cu", "B.Cu"], "rules": rules, "nets": nets, "pads": pads, "holes": [], "keepouts": [],
            "pours": [], "tracks": [], "vias": [], "footprints": [], "copper_shapes": [], "mask_openings": [],
            "outline": [rect(5, 10, 35, 30)], "outline_holes": [], "outline_missing": False, "dru": dru,
            "netclasses": {}}


def routed():
    """D+ straight along y = 20, D- 0.4 mm below it with a 0.5 mm jog down and back at
    the far end: 1 mm longer."""
    t = lambda net, a, b: {"net": net, "layer": "F.Cu", "a": a, "b": b, "w": 0.2}
    return {"tracks": [t("D+", [10, 20], [30, 20]),
                       t("D-", [10, 20.4], [27, 20.4]), t("D-", [27, 20.4], [27, 20.9]),
                       t("D-", [27, 20.9], [28, 20.9]), t("D-", [28, 20.9], [28, 20.4]),
                       t("D-", [28, 20.4], [30, 20.4])],
            "vias": [], "unrouted": []}


def length(out, net):
    return sum(math.dist(t["a"], t["b"]) for t in out["tracks"] if t["net"] == net)


PAIR = [{"p": "D+", "n": "D-", "w": 0.2, "g": 0.2}]

b = Board(board())
out = routed()
lines = match(out, PAIR, b)
print("   ", lines)
check("1 mm apart before: within %g mm after" % TOLERANCE, abs(length(out, "D+") - length(out, "D-")) <= TOLERANCE, True)
bumps = [t for t in out["tracks"] if t["net"] == "D+" and min(t["a"][1], t["b"][1]) < 20 - 1e-6]
check("the bumps are on D+, the shorter, on the side away from D-", bool(bumps) and
      all(t["a"][1] <= 20 + 1e-9 and t["b"][1] <= 20 + 1e-9 for t in out["tracks"] if t["net"] == "D+"), True)
d_minus = sorted((t["a"], t["b"]) for t in routed()["tracks"] if t["net"] == "D-")
check("D- is left as it was", sorted((t["a"], t["b"]) for t in out["tracks"] if t["net"] == "D-"), d_minus)
segs = [LineString([t["a"], t["b"]]) for t in out["tracks"] if t["net"] == "D+"]
ends = {tuple(p) for s in segs for p in (s.coords[0], s.coords[-1])}
check("D+ still one line from pad to pad", (10.0, 20.0) in ends and (30.0, 20.0) in ends
      and sum(s.length for s in segs) > 20, True)

# another net's track just above D+: no bump may come within the clearance of it
blk = board()
x = {"net": "X", "layer": "F.Cu", "a": [10, 19.0], "b": [30, 19.0], "w": 0.2}
out2 = routed()
out2["tracks"].append(x)
lines2 = match(out2, PAIR, Board(blk))
print("   ", lines2)
xs = LineString([x["a"], x["b"]])
gap = min(LineString([t["a"], t["b"]]).distance(xs) for t in out2["tracks"] if t["net"] == "D+") - 0.2
check("bumps keep the clearance from another net's track", gap >= 0.2 - 1e-6, True)

# no room at all: X right against D+ on the outer side; D- on the other
out3 = routed()
out3["tracks"].append(dict(x, a=[10, 19.6], b=[30, 19.6]))
before = copy.deepcopy(out3)
lines3 = match(out3, PAIR, Board(board()))
check("no room: the tracks stay as routed", out3["tracks"], before["tracks"])
check("  and the log says so", any("no room" in s for s in lines3), True)

# a skew rule in the .kicad_dru: its limit, not the default
dru = '(version 1)\n(rule pair_skew (condition "A.inDiffPair(\'*\')") (constraint skew (max 2mm)))\n'
out4 = routed()
match(out4, PAIR, Board(board(dru)))
check("within the board's skew rule (2 mm) already: nothing to do", out4["tracks"], routed()["tracks"])

print("\n" + ("all ok" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
