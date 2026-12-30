"""Net ties, and the time the search for parts to move gets (no KiCad needed):

    python3 test/t_nettie.py
    TROUTING_PLUGIN_DIR=.../plugins KICAD_PYTHON test/t_nettie.py   (the package as KiCad installs it)

A net tie joins two nets with a piece of copper of no net between its pads; each net
must still reach its own pad (the bridge isn't in the way), and the board routes."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.environ.get("TROUTING_PLUGIN_DIR")
sys.path[:0] = [PLUG, os.path.join(PLUG, "_deps")] if PLUG else [ROOT]
from shapely.geometry import Point  # noqa: E402
from trouting.board import Board, shape_of, split_net_ties  # noqa: E402
from trouting.router import Options, Router  # noqa: E402
from trouting.suggest import suggest_budget  # noqa: E402

fails = []


def check(what, got, want=True):
    ok = got == want
    print("%s %-70s %s" % ("ok  " if ok else "FAIL", what, got))
    if not ok:
        fails.append(what)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def board():
    """A net tie NT1 (tiny pads of GND and AGND, 0.3 mm apart, a bridge of no net
    between them) in the middle; J1 has a GND and an AGND pad left and right of it."""
    clr = 0.2
    rules = {"min_clearance": clr, "min_track": 0.15, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
             "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.3, "via_sizes": []}
    nets = {n: {"class": "Default", "clearance": clr, "width": 0.25, "via_d": 0.6, "via_drill": 0.3}
            for n in ("GND", "AGND")}
    pads = []

    def add(ref, num, net, x, y, w, h):
        pads.append({"ref": ref, "num": num, "net": net, "at": [x, y],
                     "shapes": {"F.Cu": [rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2)]},
                     "pad_type": "SMD", "override": None, "zone_connection": 0, "rot": 0.0, "spoke_angle": 90.0,
                     "clearance": 0.000001 if ref == "NT1" else clr})
    add("NT1", "1", "AGND", 19.85, 20, 0.15, 0.15)
    add("NT1", "2", "GND", 20.15, 20, 0.15, 0.15)
    add("J1", "1", "AGND", 12, 20, 1.0, 1.0)
    add("J1", "2", "GND", 28, 20, 1.0, 1.0)
    bridge = {"layer": "F.Cu", "net": "", "polys": [rect(19.85, 19.925, 20.15, 20.075)], "holes": [[]], "ref": "NT1"}
    return {"layers": ["F.Cu", "B.Cu"], "rules": rules, "nets": nets, "pads": pads, "holes": [], "keepouts": [],
            "pours": [], "tracks": [], "vias": [], "footprints": [], "copper_shapes": [bridge], "mask_openings": [],
            "outline": [rect(5, 10, 35, 30)], "outline_holes": [], "outline_missing": False, "dru": None,
            "netclasses": {}}


d = board()
d2 = split_net_ties(d)
check("a short bridge: all of it within the clearance of the pads, so it goes", d2["copper_shapes"], [])
dl = board()
dl["pads"] = [dict(p, at=[p["at"][0] + (-0.6 if p["num"] == "1" else 0.6), 20], shapes={"F.Cu": [rect(
    p["at"][0] + (-0.6 if p["num"] == "1" else 0.6) - 0.075, 19.925, p["at"][0] + (-0.6 if p["num"] == "1" else 0.6) + 0.075,
    20.075)]}) if p["ref"] == "NT1" else p for p in dl["pads"]]
dl["copper_shapes"][0]["polys"] = [rect(19.25, 19.925, 20.75, 20.075)]
mid = [(round(min(x for x, _ in c["polys"][0]), 3), round(max(x for x, _ in c["polys"][0]), 3), c["net"])
       for c in split_net_ties(dl)["copper_shapes"]]
check("a long one: its middle stays, of no net (the clearance from each pad cut off)", mid, [(19.525, 20.475, "")])
check("the board given is left as it is", [c["net"] for c in d["copper_shapes"]], [""])
lone = board()
lone["pads"] = [p for p in lone["pads"] if not (p["ref"] == "NT1" and p["net"] == "GND")]
check("copper touching pads of one net only: left alone", split_net_ties(lone) is lone, True)

b = Board(d)
o = Options()
o.log = lambda *a: None
r = Router(b, o)
r.run()
check("both nets reach the net tie's pads", r.result()["unrouted"], [])


def via_blocked(x, y):
    i = int((y - b.oy) / b.res) * b.W + int((x - b.ox) / b.res)
    return bool(b.via_block[i])


# KiCad holds a via's hole 0.25 mm from the bridge, the tied nets' vias too: centres
# 0.25 + 0.15 (half the 0.3 drill) from it
check("a via 0.33 mm from the bridge: kept out (its hole would come too close)", via_blocked(20.0, 20.4), True)
check("a via 0.43 mm from it: allowed", via_blocked(20.0, 20.5), False)
br = shape_of(d["copper_shapes"][0])
near = [v["at"] for v in r.result()["vias"] if br.distance(Point(v["at"])) < 0.25 + v["drill"] / 2 - 1e-6]
check("no routed via's hole within the hole clearance of the bridge", near, [])

# ---- the search for parts to move: how long ----
check("a board routed in 30 s, 8 at a time: a minute", suggest_budget(30, 8), 60.0)
check("200 s, 4 at a time: two rounds, twice that", suggest_budget(200, 4), 800.0)
check("over the 15 minutes: never more", suggest_budget(400, 4), 900.0)
check("52 minutes a route (a big board): not started", suggest_budget(3096, 2), None)

print("\n" + ("all ok" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
