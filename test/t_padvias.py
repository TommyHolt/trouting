"""Vias in large centre pads, --pad-vias (no KiCad needed):

    python3 test/t_padvias.py
    TROUTING_PLUGIN_DIR=.../plugins KICAD_PYTHON test/t_padvias.py   (the package as KiCad installs it)

A QFN-like part with a 3 x 3 mm exposed GND pad over a GND pour on the back gets a
grid of GND vias in that pad, kept clear of other nets' copper on every layer; the
router then takes the pad as joined to the pour."""
import copy
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.environ.get("TROUTING_PLUGIN_DIR")
sys.path[:0] = [PLUG, os.path.join(PLUG, "_deps")] if PLUG else [ROOT]
from trouting.board import Board  # noqa: E402
from trouting.padvias import pad_vias  # noqa: E402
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
    """U1 at (20, 20): a 3 x 3 mm GND pad in the middle, pins on all four sides (GND,
    SIG and spare ones); C1, a part with two big pads; J1 with a GND and a SIG pin.
    GND is poured over the whole back."""
    clr = 0.2
    rules = {"min_clearance": clr, "min_track": 0.15, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
             "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.3, "via_sizes": []}
    nets = {n: {"class": "Default", "clearance": clr, "width": 0.25, "via_d": 0.6, "via_drill": 0.3}
            for n in ("GND", "SIG")}
    pads = []

    def add(ref, num, net, x, y, w, h):
        pads.append({"ref": ref, "num": num, "net": net, "at": [x, y],
                     "shapes": {"F.Cu": [rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2)]},
                     "pad_type": "SMD", "override": None, "zone_connection": -1, "rot": 0.0, "spoke_angle": 90.0,
                     "clearance": clr})
    add("U1", "9", "GND", 20, 20, 3.0, 3.0)
    for i, (x, y) in enumerate([(18, 22.6), (22, 22.6), (18, 17.4), (22, 17.4), (17.4, 18), (17.4, 22),
                                (22.6, 18), (22.6, 22)]):
        add("U1", str(i + 1), "SIG" if i == 0 else ("GND" if i == 1 else ""), x, y, 0.3, 0.3)
    add("C1", "1", "GND", 30, 14, 1.6, 1.6)
    add("C1", "2", "", 30, 16.5, 1.6, 1.6)
    add("J1", "1", "GND", 10, 26, 1.0, 1.0)
    add("J1", "2", "SIG", 12, 26, 1.0, 1.0)
    pour = {"ref": "Z1", "net": "GND", "layers": ["B.Cu"], "priority": 0, "clearance": clr, "min_width": 0.2,
            "thermal_gap": 0.5, "spoke_width": 0.5, "pad_connection": 1, "polys": [rect(5, 10, 35, 30)], "holes": [[]]}
    return {"layers": ["F.Cu", "B.Cu"], "rules": rules, "nets": nets, "pads": pads, "holes": [], "keepouts": [],
            "pours": [pour], "tracks": [], "vias": [], "footprints": [], "copper_shapes": [], "mask_openings": [],
            "outline": [rect(5, 10, 35, 30)], "outline_holes": [], "outline_missing": False, "dru": None,
            "netclasses": {}}


d = board()
vias, per_pad = pad_vias(d)
check("the exposed pad gets a 3 x 3 grid of the net's vias", per_pad, [("U1.9", "GND", 9)])
check("a 1 mm pitch, centred on the pad", sorted(tuple(v["at"]) for v in vias)[:2], [(19.0, 19.0), (19.0, 20.0)])
check("GND's own via size, through all layers", (vias[0]["d"], vias[0]["drill"], vias[0]["layers"]),
      (0.6, 0.3, ["F.Cu", "B.Cu"]))
check("not the capacitor's big pad (no ring of pins around it)", any(v["at"][0] > 25 for v in vias), False)

dt = board()          # a SIG track kept on the back, right under the pad's middle row
dt["tracks"].append({"net": "SIG", "layer": "B.Cu", "a": [15, 20], "b": [25, 20], "w": 0.25, "locked": True})
vt, _ = pad_vias(dt)
check("another net's track on the back: the vias keep clear of it", sorted({v["at"][1] for v in vt}), [19.0, 21.0])
check("  (as far as the clearance asks)",
      min(abs(v["at"][1] - 20) for v in vt) >= 0.3 + 0.125 + 0.2 - 1e-9, True)

dn = board()
dn["pours"] = []
check("no pour of the net on another layer: no vias", pad_vias(dn)[0], [])
dr = board()
dr["route_nets"] = ["SIG"]
check("routing only other nets: no vias", pad_vias(dr)[0], [])

# the router: the pad is joined to the pour through them, no via of its own beside it
dv = copy.deepcopy(d)
dv["vias"] += vias
b = Board(dv)
o = Options()
o.log = lambda *a: None
r = Router(b, o)
r.run()
out = r.result()
check("the board routes", out["unrouted"], [])
near = [v for v in out["vias"] if v["net"] == "GND" and math.dist(v["at"], (20, 20)) < 3.0]
check("no via of the router's own beside the pad", near, [])

print("\n" + ("all ok" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
