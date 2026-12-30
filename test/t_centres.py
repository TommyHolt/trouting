"""Tracks on to pad centres (no KiCad needed):

    python3 test/t_centres.py
    TROUTING_PLUGIN_DIR=.../plugins KICAD_PYTHON test/t_centres.py   (the package as KiCad installs it)

A track goes on to its pad's centre: straight on, then 45 degrees. The straight-on
part lengthens the track itself, so no piece of it lies wholly inside the pad in line
with the track (KiCad's Cleanup Tracks and Vias would offer to delete it)."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.environ.get("TROUTING_PLUGIN_DIR")
sys.path[:0] = [PLUG, os.path.join(PLUG, "_deps")] if PLUG else [ROOT]
from shapely.geometry import LineString, Polygon  # noqa: E402
from trouting.board import Board  # noqa: E402
from trouting.router import Options, Router  # noqa: E402

fails = []


def check(what, got, want=True):
    ok = got == want
    print("%s %-70s %s" % ("ok  " if ok else "FAIL", what, got))
    if not ok:
        fails.append(what)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def board():
    """J1.1 and J2.1 (SIG, 1.6 x 1.6 mm), J2's a little lower than J1's: the track
    comes in level and bends to J2's centre inside the pad."""
    clr = 0.2
    rules = {"min_clearance": clr, "min_track": 0.15, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
             "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.3, "via_sizes": []}
    nets = {"SIG": {"class": "Default", "clearance": clr, "width": 0.25, "via_d": 0.6, "via_drill": 0.3}}
    pads = []
    for ref, x, y in (("J1", 12.0, 20.0), ("J2", 28.0, 20.35)):
        pads.append({"ref": ref, "num": "1", "net": "SIG", "at": [x, y],
                     "shapes": {"F.Cu": [rect(x - 0.8, y - 0.8, x + 0.8, y + 0.8)]},
                     "pad_type": "SMD", "override": None, "zone_connection": 0, "rot": 0.0, "spoke_angle": 90.0,
                     "clearance": clr})
    return {"layers": ["F.Cu", "B.Cu"], "rules": rules, "nets": nets, "pads": pads, "holes": [], "keepouts": [],
            "pours": [], "tracks": [], "vias": [], "footprints": [], "copper_shapes": [], "mask_openings": [],
            "outline": [rect(5, 10, 35, 30)], "outline_holes": [], "outline_missing": False, "dru": None,
            "netclasses": {}}


d = board()
r = Router(Board(d), Options())
r.o.log = lambda *a: None
r.run()
out = r.result()
tr = out["tracks"]
check("routed", out["unrouted"], [])
for p in d["pads"]:
    c = p["at"]
    check("a track ends at %s's centre" % p["ref"],
          any(math.dist(t["a"], c) < 1e-3 or math.dist(t["b"], c) < 1e-3 for t in tr))


def direction(t):
    dx, dy = t["b"][0] - t["a"][0], t["b"][1] - t["a"][1]
    L = math.hypot(dx, dy)
    return dx / L, dy / L


inline = []
for p in d["pads"]:
    pad = Polygon(p["shapes"]["F.Cu"][0]).buffer(1e-6)
    for t in tr:
        if not pad.contains(LineString([t["a"], t["b"]])):
            continue
        # a neighbour sharing an end and in line with it
        for o in tr:
            if o is t or not any(math.dist(e, f) < 1e-6 for e in (t["a"], t["b"]) for f in (o["a"], o["b"])):
                continue
            (ax, ay), (bx, by) = direction(t), direction(o)
            if abs(ax * by - ay * bx) < 1e-6:
                inline.append((p["ref"], t["a"], t["b"]))
check("no piece wholly inside a pad in line with the track it goes on from", inline, [])
for p in d["pads"]:
    inside = [t for t in tr if Polygon(p["shapes"]["F.Cu"][0]).buffer(1e-6).contains(LineString([t["a"], t["b"]]))]
    check("inside %s: one piece, the 45-degree one to its centre" % p["ref"],
          [abs(abs(t["b"][0] - t["a"][0]) - abs(t["b"][1] - t["a"][1])) < 1e-3 for t in inside], [True])

print("\n" + ("all ok" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
