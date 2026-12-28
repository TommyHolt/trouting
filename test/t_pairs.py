"""Differential pairs side by side, and the progress line (no KiCad needed):

    python3 test/t_pairs.py
    TROUTING_PLUGIN_DIR=.../plugins KICAD_PYTHON test/t_pairs.py   (the package as KiCad installs it)

Which nets make a pair; the two lines beside a pair's centre line, on the grid and the
gap apart; and a small board (a connector, a chip, a part in between) routed with its
pair: both nets keep to their lines, side by side at the gap."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.environ.get("TROUTING_PLUGIN_DIR")
sys.path[:0] = [PLUG, os.path.join(PLUG, "_deps")] if PLUG else [ROOT]
from shapely.geometry import LineString  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from trouting.board import Board  # noqa: E402
from trouting.cli import status_line  # noqa: E402
from trouting.nets import complement, is_power, pair_names, pairs_label  # noqa: E402
from trouting.pairs import _sides, dims, find_pairs, report, route_pairs  # noqa: E402
from trouting.router import Options, Router  # noqa: E402

fails = []


def check(what, got, want=True):
    ok = got == want
    print("%s %-70s %s" % ("ok  " if ok else "FAIL", what, got))
    if not ok:
        fails.append(what)


# ---- which nets pair up ----
names = {"/USB_D+", "/USB_D-", "LVDS_P0", "LVDS_N0", "USB_DP", "USB_DM", "DP", "DN", "CLK_P", "RX", "B+", "B-", "GND"}
check("USB_D+ pairs with USB_D-", complement("/USB_D+", names), ("/USB_D-", True))
check("USB_D- is the negative one", complement("/USB_D-", names), ("/USB_D+", False))
check("LVDS_N0 pairs with LVDS_P0 (trailing digits)", complement("LVDS_N0", names), ("LVDS_P0", False))
check("USB_DP pairs with USB_DM", complement("USB_DP", names), ("USB_DM", True))
check("DP pairs with DN", complement("DP", names), ("DN", True))
check("CLK_P has no CLK_N: no pair", complement("CLK_P", names), None)
check("RX: no pair", complement("RX", names), None)
check("B+/B- are supply (battery)", is_power("B+") and is_power("B-"))
check("the pairs the plugins offer", pair_names({n: "Default" for n in names}),
      ["USB_D+/USB_D-", "DP/DN", "LVDS_P0/LVDS_N0", "USB_DP/USB_DM"])     # (by full name: /USB_D+ first)
check("their checkbox", pairs_label(["DP/DN", "USB_D+/USB_D-"]),
      "Route differential pairs side by side, at their net class's pair width and gap (2: DP/DN, USB_D+/USB_D-)")

# ---- the two lines beside a centre line ----
left, right = _sides([(0, 0), (0, 10)], 0.45, 0.05)
check("straight: a whole number of cells apart, at least the distance",
      round(LineString(left).distance(LineString(right)), 4), 0.45)
left, right = _sides([(0, 0), (0, 10)], 0.292, 0.05)
check("straight, 0.292 mm asked: 0.3 (the next whole cell)", round(LineString(left).distance(LineString(right)), 4), 0.3)
left, right = _sides([(0, 0), (5, 5)], 0.45, 0.05)
d = LineString(left).distance(LineString(right))
check("diagonal: at least the distance, within a diagonal step", 0.45 - 1e-9 <= d <= 0.45 + 0.05 / math.sqrt(2), True)


# ---- a board with a pair ----
def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def pair_board(dp=None):
    """J1 (pads at x 10) and U1 (pads at x 40) joined by D+/D-, with a 3 mm part in the
    way on both layers (R1, net X) at x 25: the pair bends around it."""
    clr, track = 0.2, 0.25
    rules = {"min_clearance": clr, "min_track": 0.15, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
             "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.3, "via_sizes": []}
    nets = {n: {"class": "USB" if n.startswith("D") else "Default", "clearance": clr, "width": track,
                "via_d": 0.6, "via_drill": 0.3} for n in ("D+", "D-", "X")}
    pads = []

    def add(ref, num, net, x, y, w, h, layers=("F.Cu",)):
        pads.append({"ref": ref, "num": num, "net": net, "at": [x, y],
                     "shapes": {ln: [rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2)] for ln in layers},
                     "pad_type": "SMD", "override": None, "zone_connection": -1, "rot": 0.0, "spoke_angle": 90.0,
                     "clearance": clr})
    add("J1", "2", "D-", 10, 19.5, 1.0, 0.6)
    add("J1", "3", "D+", 10, 20.5, 1.0, 0.6)
    add("U1", "1", "D-", 40, 19.75, 0.8, 0.3)
    add("U1", "2", "D+", 40, 20.25, 0.8, 0.3)
    add("R1", "1", "X", 25, 20, 3.0, 3.0, ("F.Cu", "B.Cu"))
    classes = {"USB": dict(dp or {})}
    return {"layers": ["F.Cu", "B.Cu"], "rules": rules, "nets": nets, "pads": pads, "holes": [], "keepouts": [],
            "pours": [], "tracks": [], "vias": [], "footprints": [], "copper_shapes": [], "mask_openings": [],
            "outline": [rect(5, 10, 45, 30)], "outline_holes": [], "outline_missing": False, "dru": None,
            "netclasses": classes}


d = pair_board()
pairs = find_pairs(d)
check("the pair is found, with both parts", [(p["p"], p["n"], p["refs"]) for p in pairs], [("D+", "D-", ["J1", "U1"])])
check("no pair size in the net class: its track width and clearance", dims(d, "D+", "D-", 0.15), (0.25, 0.2))
d2 = pair_board({"dp_width": 0.3, "dp_gap": 0.15})
check("the net class's pair size (a gap under the clearance: the clearance)", dims(d2, "D+", "D-", 0.15), (0.3, 0.2))
d3 = pair_board()
d3["tracks"] = [{"net": "D+", "layer": "F.Cu", "a": [10, 20.5], "b": [12, 20.5], "w": 0.25, "locked": True}]
check("a pair with tracks already: left as it is", find_pairs(d3), [])


def series_board():
    """The pair through series resistors R3 (D+) and R4 (D-) side by side at x 25, with
    a pull-up R5 from D+ to 3V3 next to them; KiCad's own names on the J1 side."""
    d = pair_board()
    d["pads"] = [q for q in d["pads"] if q["ref"] != "R1"]
    for q in d["pads"]:
        if q["ref"] == "J1":
            q["net"] = {"D+": "Net-(J1-D+-Pad3)", "D-": "Net-(J1-D--Pad2)"}[q["net"]]
    for m in ("Net-(J1-D+-Pad3)", "Net-(J1-D--Pad2)", "3V3"):
        d["nets"][m] = dict(d["nets"]["X"], **{"class": "Default"})

    def add(ref, num, net, x, y):
        d["pads"].append(dict(d["pads"][0], ref=ref, num=num, net=net, at=[x, y],
                              shapes={"F.Cu": [rect(x - 0.3, y - 0.25, x + 0.3, y + 0.25)]}))
    add("R3", "1", "Net-(J1-D+-Pad3)", 24, 20.5)
    add("R3", "2", "D+", 26, 20.5)
    add("R4", "1", "Net-(J1-D--Pad2)", 24, 19.5)
    add("R4", "2", "D-", 26, 19.5)
    add("R5", "1", "D+", 26, 22)
    add("R5", "2", "3V3", 24, 22)
    return d


ds = series_board()
sp = {(p["p"], p["n"]): (p["refs"], p["of"]) for p in find_pairs(ds)}
check("through series resistors: the pair, from the resistors to the chip", sp.get(("D+", "D-")), (["U1", "R3+R4"], None))
check("and the nets beyond them, KiCad's own names (not the pull-up's 3V3)",
      sp.get(("Net-(J1-D+-Pad3)", "Net-(J1-D--Pad2)")), (["J1", "R3+R4"], ("D+", "D-")))
dt = pair_board()
dt["pads"] = [q for q in dt["pads"] if q["ref"] not in ("R1", "U1")]
dt["pads"] += [dict(dt["pads"][0], ref="TP1", num="1", net="D+", at=[30, 20.6]),
               dict(dt["pads"][0], ref="TP2", num="1", net="D-", at=[30, 19.4])]
check("two test points side by side, one in each net: an end",
      [p["refs"] for p in find_pairs(dt)], [["J1", "TP1+TP2"]])
ds["netclasses"]["USB"] = {"dp_width": 0.3, "dp_gap": 0.15}
lanes_s, widths_s, pairs_s, notes_s = route_pairs(ds, print)
check("the nets beyond take the pair's width", widths_s.get("Net-(J1-D+-Pad3)"), 0.3)
check("a line for each of the four nets", sorted({x["net"] for x in lanes_s}),
      sorted(["D+", "D-", "Net-(J1-D+-Pad3)", "Net-(J1-D--Pad2)"]))

lanes, widths, pairs, notes = route_pairs(d, print)
check("a line for each net", sorted(x["net"] for x in lanes), ["D+", "D-"])
d["lanes"] = lanes
for m, w in widths.items():
    d["nets"][m]["width"] = w
b = Board(d)
o = Options()
o.log = lambda *a: None
o.via_cost = 8.0
r = Router(b, o)
r.run()
out = r.result()
check("everything routed", out["unrouted"], [])
for m in ("D+", "D-"):
    n = b.ni[m]
    lane = set(r.lanes[n].tolist())
    cells = [int(v) for p in r.paths[n] for v in p]
    on = sum(1 for v in cells if v in lane)
    check("%s keeps to its line (most of its path on it)" % m, on > 0.6 * len(cells))
segs = {m: [LineString([t["a"], t["b"]]) for t in out["tracks"] if t["net"] == m and t["a"] != t["b"]] for m in ("D+", "D-")}
gap = unary_union(segs["D+"]).distance(unary_union(segs["D-"])) - 0.25
check("the two never closer than the gap", gap >= 0.2 - 1e-6, True)
lines = report(out, pairs)
side = float(lines[0].split("side by side for ")[1].split()[0])
check("side by side at the gap for most of the way (%s)" % lines[0], side >= 15.0)

# ---- the progress line ----
check("progress: the setup with the fewest nets in a fight",
      status_line([(5, 3, 10, 7), (9, 1, 4, 2), (1, 40, 90, -1)], 3, 12, 130),
      "  routing: 3 of 12 setups done; round 9, 2 nets still in a fight (2:10)")
check("progress: all still in the first round",
      status_line([(1, 40, 90, -1), (1, 60, 90, -1)], 0, 12, 65),
      "  routing: 0 of 12 setups done; first round: 60 of 90 nets routed (1:05)")
check("progress: nothing started yet", status_line([], 0, 12, 3), "  routing: 0 of 12 setups done (0:03)")

print("\nall ok" if not fails else "\n%d FAILED: %s" % (len(fails), ", ".join(fails)))
sys.exit(1 if fails else 0)
