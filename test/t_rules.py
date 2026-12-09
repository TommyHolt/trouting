"""Custom design rules (.kicad_dru) as Trouting reads them, against how KiCad's DRC
evaluates them (drc_engine.cpp, pcbexpr_*.cpp in KiCad 9):

    python3 test/t_rules.py            # the rules engine on its own (no KiCad needed)
    python3 test/t_rules.py --route    # also route the demo board under test/rules/demo.kicad_dru
                                       # and check KiCad's DRC finds nothing new
                                       # (TROUTING_JOBS=n: that many setups at once)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from trouting.rules import UNKNOWN, Expr, Rules, parse  # noqa: E402

CLASSES = {"Default": {"clearance": 0.2, "width": 0.25}, "Power": {"clearance": 0.3, "width": 0.5},
           "HV": {"clearance": 0.5, "width": 0.3}}
BOARD = {"min_clearance": 0.1, "min_track": 0.1}


def track(net, cls="Default", layer="F.Cu", **kw):
    return dict({"type": "Track", "net": net, "netclass": cls, "layers": [layer]}, **kw)


def via(net, cls="Default", **kw):
    return dict({"type": "Via", "net": net, "netclass": cls, "via_type": "Through", "plated": True,
                 "layers": ["F.Cu", "B.Cu"]}, **kw)


def pad(net, cls="Default", kind="SMD", ref="U1", **kw):
    return dict({"type": "Pad", "net": net, "netclass": cls, "pad_type": kind, "plated": kind != "NPTH, mechanical",
                 "ref": ref, "layers": ["F.Cu"]}, **kw)


fails = []


def check(what, got, want):
    ok = abs(got - want) < 1e-9 if isinstance(want, float) else got == want
    print("%s %-62s %s" % ("ok  " if ok else "FAIL", what, got))
    if not ok:
        fails.append(what)


def clr(text, a, b, layer="F.Cu"):
    return Rules(text, BOARD, CLASSES).clearance(a, b, layer)


# ---- the implicit rules: net classes, the larger of two, the board minimum ----
check("no rules: the larger class clearance", clr("", track("A"), track("B", "Power")), 0.3)
check("rules: pad override beats the class", clr("", pad("A", override=0.4), track("B")), 0.4)
check("override under the board minimum: the minimum",
      Rules("", {"min_clearance": 0.15}, CLASSES).clearance(pad("A", override=0.12), track("B"), "F.Cu"), 0.15)

# ---- custom rules: last match wins, both ways round, a rule can go below the class ----
R1 = """(version 1)
(rule "pad to track" (constraint clearance (min 0.35mm)) (condition "A.Type == 'Pad' && B.Type == 'Track'"))
(rule "tracks close" (constraint clearance (min 0.12mm)) (condition "A.Type == 'track' && B.Type == A.Type"))
"""
check("pad-track rule (A pad, B track)", clr(R1, pad("A"), track("B")), 0.35)
check("pad-track rule tried the other way round", clr(R1, track("B"), pad("A")), 0.35)
check("track-track rule below the class (Default 0.2)", clr(R1, track("A"), track("B")), 0.12)
check("no rule for pad-via: the class", clr(R1, pad("A"), via("B")), 0.2)
check("type names compare without case ('track')", clr(R1, track("A"), track("B")), 0.12)
check("the pad's own clearance beats a rule", clr(R1, pad("A", override=0.25), track("B")), 0.25)
R2 = R1 + """(rule "later wins" (constraint clearance (min 0.4mm)) (condition "A.Type == 'Track'"))"""
check("a later rule wins over an earlier one", clr(R2, track("A"), track("B")), 0.4)

# ---- net names, classes, wildcards, layers, undefined properties ----
R3 = """(version 1)
(rule "hv" (constraint clearance (min 1.5mm)) (condition "A.NetClass == 'HV' && B.NetClass != 'HV'"))
(rule "usb" (constraint clearance (min 0.15mm)) (condition "A.NetName == 'USB_D?' && B.NetName == 'USB_D?'"))
(rule "inner" (layer inner) (constraint clearance (min 0.11mm)) (condition "A.Type == 'Track'"))
(rule "smd only" (constraint clearance (min 0.33mm)) (condition "A.Pad_Type == 'SMD' && B.Type == 'Via'"))
(rule "netclass fn" (constraint clearance (min 0.6mm)) (condition "A.hasNetclass('Pow*') && B.Type == 'Via'"))
"""
check("HV to another class", clr(R3, track("A", "HV"), track("B")), 1.5)
check("HV to HV: the class", clr(R3, track("A", "HV"), track("B", "HV")), 0.5)
check("wildcard net names", clr(R3, track("USB_DP"), track("USB_DM")), 0.15)
check("(layer inner) on an inner layer", clr(R3, track("A", layer="In1.Cu"), track("B", layer="In1.Cu"), "In1.Cu"), 0.11)
check("(layer inner) not on an outer one", clr(R3, track("A"), track("B")), 0.2)
check("Pad_Type of a pad", clr(R3, pad("A"), via("B")), 0.33)
check("Pad_Type of a track is undefined: no match", clr(R3, track("A"), via("B")), 0.2)
check("hasNetclass with a wildcard", clr(R3, track("A", "Power"), via("B")), 0.6)
e = Expr("A.Pad_Type != 'SMD'")
check("undefined != anything is false (KiCad)", e.eval(track("A"), None, "F.Cu"), False)
check("unknown function: unknown", Expr("A.intersectsArea('x')").eval(track("A"), None, "F.Cu"), UNKNOWN)
R4 = """(version 1)
(rule "area" (constraint clearance (min 0.9mm)) (condition "A.intersectsArea('hv') && B.Type == 'Track'"))"""
check("an unknown condition: the stricter value", clr(R4, track("A"), track("B")), 0.9)

# ---- sizes and the file ----
R5 = """(version 1)
(rule "gnd wide" (constraint track_width (min 0.4mm) (opt 0.6mm)) (condition "A.NetName == 'GND'"))
(rule "edge" (constraint edge_clearance (min 0.5mm)) (condition "A.Type == 'Track'"))"""
rs = Rules(R5, BOARD, CLASSES)
o = rs.single("track_width", track("GND"), "F.Cu", {"min": 0.1, "opt": 0.25})
check("track_width opt for GND", o[0]["opt"], 0.6)
o = rs.single("track_width", track("X"), "F.Cu", {"min": 0.1, "opt": 0.25})
check("track_width untouched for another net", o[0]["opt"], 0.25)
o = rs.pair("edge_clearance", track("X"), {"type": "Graphic", "net": None, "layers": ["Edge.Cuts"]}, "F.Cu", {"min": 0.0})
check("edge clearance for tracks", o[0]["min"], 0.5)
check("units: mil", parse('(version 1)(rule "x" (constraint clearance (min 5mil)))')[0].constraints["clearance"][0]["min"],
      0.127)
bad = Rules('(version 1)(rule "x" (constraint clearance (min 0.3mm)) (condition "A.Type == \'Pad\'")', BOARD, CLASSES)
check("a file that doesn't parse: no rules (as KiCad)", (bool(bad.rules), bad.error is not None), (False, True))
check("a condition that can't be read: may match, the stricter value",
      clr('(version 1)(rule "x" (constraint clearance (min 0.3mm)) (condition "A.Type =="))', track("A"), track("B")), 0.3)
check("only non-routing rules: no rules mode",
      bool(Rules('(version 1)(rule "s" (constraint min_resolved_spokes 1) (condition "A.NetName == \'GND\'"))',
                 BOARD, CLASSES)), False)

# ---- the whole way: route the demo under strict rules, KiCad's DRC checks ----
if "--route" in sys.argv:
    work = tempfile.mkdtemp(prefix="trouting-rules-")
    try:
        for ext in (".kicad_pcb", ".kicad_pro"):
            shutil.copy(os.path.join(ROOT, "examples", "demo", "demo" + ext), os.path.join(work, "demo" + ext))
        shutil.copy(os.path.join(ROOT, "test", "rules", "demo.kicad_dru"), os.path.join(work, "demo.kicad_dru"))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "trouting.py"), os.path.join(work, "demo.kicad_pcb"),
                            "-o", os.path.join(work, "out.kicad_pcb"), "--no-suggest"] +
                           (["--jobs", os.environ["TROUTING_JOBS"]] if os.environ.get("TROUTING_JOBS") else []),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = r.stdout + r.stderr
        print("\n".join(l for l in out.splitlines() if not l.startswith("  setup")))
        check("routed with the custom rules read", "custom rules: 7 read" in out, True)
        check("all connections routed", "all connections routed" in out, True)
        check("KiCad DRC: 0 unconnected", bool(re.search(r"KiCad DRC: 0 unconnected", out)), True)
        check("KiCad DRC: no new violations", "no new violations" in out, True)
    finally:
        shutil.rmtree(work, ignore_errors=True)

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
