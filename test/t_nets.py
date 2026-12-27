"""Routing only some nets.

    python3 test/t_nets.py                                   which nets --nets picks (no KiCad needed)
    snap run --shell kicad -c "python3 test/t_nets.py BOARD.kicad_pcb [REF]"
                                                             and the plugin, in KiCad's Python

With a board: selects footprint REF (default: the one with the most nets) as in the PCB
editor, checks that its supply and ground nets are left out, routes only the nets of the
selection as the plugin does, and checks that every other net's tracks and vias are
exactly as before and that nothing else was routed.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from trouting.nets import is_power, pick_nets, selection, selection_label  # noqa: E402

fails = []


def check(what, got, want):
    ok = got == want
    print("%s  %-58s %s" % ("ok  " if ok else "FAIL", what, got if ok else "%r, wanted %r" % (got, want)))
    if not ok:
        fails.append(what)


NETS = {"GND": "Default", "+3V3": "Power", "/USB_D+": "USB", "/USB_D-": "USB", "/mcu/CLK": "Default",
        "Net-(R1-Pad2)": "Default", "/bus[0]": "Default", "": "Default"}
check("wildcard, without the sheet path", pick_nets("USB_D*", NETS), ({"/USB_D+", "/USB_D-"}, []))
check("full name with its path", pick_nets("/mcu/CLK", NETS), ({"/mcu/CLK"}, []))
check("name without its path", pick_nets("CLK", NETS), ({"/mcu/CLK"}, []))
check("net class", pick_nets("class:Power", NETS), ({"+3V3"}, []))
check("class wildcard", pick_nets("class:U*", NETS), ({"/USB_D+", "/USB_D-"}, []))
check("several, with spaces", pick_nets(" GND , +3V3 ", NETS), ({"GND", "+3V3"}, []))
check("a name with [ ] as typed", pick_nets("/bus[0]", NETS), ({"/bus[0]"}, []))
check("parentheses", pick_nets("Net-(R1-Pad2)", NETS), ({"Net-(R1-Pad2)"}, []))
check("parts that name no net are reported", pick_nets("GND,USB_X*,class:Nope", NETS),
      ({"GND"}, ["USB_X*", "class:Nope"]))
check("the no-net net is never picked", pick_nets("*", NETS)[0], set(n for n in NETS if n))
check("case matters, as in KiCad", pick_nets("gnd", NETS), (set(), ["gnd"]))
check("the plugin's checkbox", selection_label({"GND", "/USB_D+", "/USB_D-", "+3V3", "/mcu/CLK"}),
      "Route only the nets of the selection (5: +3V3, /USB_D+, /USB_D-, /mcu/CLK, ...)")
check("the checkbox names what it leaves out", selection_label({"/USB_D+"}, {"GND", "+3V3"}),
      "Route only the nets of the selection (1: /USB_D+)\nleaving out supply and ground: +3V3, GND")
POWER = ["GND", "/GND", "AGND", "GNDA", "+3V3", "+5V", "-12V", "VCC", "VDDA", "VBUS", "VIN", "3V3"]
SIGNAL = ["/USB_D+", "/USB_D-", "CLK", "Net-(R1-Pad2)", "VIN_SENSE", "VBUS_DET", "SWDIO", "VREF", "GPIO5V"]
check("supply and ground names", [n for n in POWER if not is_power(n)], [])
check("signal names", [n for n in SIGNAL if is_power(n)], [])
check("a power net class", is_power("Net-(L1-Pad2)", "Power"), True)
PW = {"GND", "+3V3"}
check("a part: its signals, not its supply and ground", selection(set(), {"GND", "+3V3", "SDA", "SCL"}, PW),
      ({"SDA", "SCL"}, {"GND", "+3V3"}))
check("a ground track selected as well", selection({"GND"}, {"GND", "+3V3", "SDA"}, PW),
      ({"GND", "SDA"}, {"+3V3"}))
check("a part with only supply and ground", selection(set(), {"GND", "+3V3"}, PW), ({"GND", "+3V3"}, set()))
check("only tracks selected", selection({"GND", "SDA"}, set(), PW), ({"GND", "SDA"}, set()))

if len(sys.argv) > 1:
    import pcbnew
    sys.path.insert(0, os.environ.get("TROUTING_PLUGIN_DIR") or os.path.join(ROOT, "plugin"))
    import trouting_kicad  # noqa: E402
    import trouting_plugin as tp  # noqa: E402

    board = pcbnew.LoadBoard(sys.argv[1])
    fps = {f.GetReference(): f for f in board.GetFootprints()}
    nets_of = lambda f: {p.GetNetname() for p in f.Pads()
                         if p.GetNetCode() > 0 and not p.GetNetname().startswith("unconnected-(")}
    ref = sys.argv[2] if len(sys.argv) > 2 else max(fps, key=lambda r: (len(nets_of(fps[r])), r))
    check("nothing selected yet", trouting_kicad.selected_nets(board), (set(), set()))
    fps[ref].SetSelected()
    sel, left = trouting_kicad.selected_nets(board)
    check("selecting %s selects its nets" % ref, sel | left, nets_of(fps[ref]))
    zoned = {z.GetNetname() for z in board.Zones() if not z.GetIsRuleArea() and z.GetNetCode() > 0}
    check("its supply and ground nets are left out", {n for n in sel if n in zoned or is_power(n)}, set())
    print("selected %s: routing %s; leaving out %s" % (ref, ", ".join(sorted(sel)), ", ".join(sorted(left))))

    def copper(only_others):
        out = set()
        for t in board.GetTracks():
            if (t.GetNetname() not in sel) == only_others:
                out.add((t.GetClass(), t.GetNetname(), t.GetLayer(), t.GetStart().x, t.GetStart().y,
                         t.GetEnd().x, t.GetEnd().y, t.GetWidth()))
        return out
    before = copper(True)
    print("routing only %d nets (%s); %d tracks and vias of other nets on the board"
          % (len(sel), ", ".join(sorted(sel)), len(before)), flush=True)
    res, new = tp.route_board(board, tp.find_python(), suggest=False, tries=3, only=sel,
                              poll=lambda lines: True)
    if res is None:
        print("FAILED:\n" + "\n".join(new[-20:]))
        os._exit(1)
    print(tp.summary(res))
    check("the other nets' copper is untouched", copper(True) == before, True)
    check("all new copper is on the selected nets", {it.GetNetname() for it in new} <= sel, True)
    check("unrouted lists only selected nets", {u["net"] for u in res["out"]["unrouted"]} <= sel, True)

print("\n" + ("all ok" if not fails else "FAILED: " + "; ".join(fails)))
sys.stdout.flush()
os._exit(1 if fails else 0)          # (KiCad's bindings can crash at teardown)
