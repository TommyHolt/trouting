"""Write test/boards/slot.kicad_pcb: two 12-pin headers joined pin to pin, with a
30 x 10 mm cable slot (a cut-out on Edge.Cuts) between them, so every track has to
go around one end of the slot and keep the edge clearance from it.

    python3 test/make_slot.py
"""
import os
import uuid

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boards", "slot.kicad_pcb")


def u():
    return str(uuid.uuid4())


def header(ref, x):
    pads = " ".join(
        f'(pad "{k + 1}" thru_hole circle (at 0 {k * 2.54:.2f}) (size 1.7 1.7) (drill 1.0) '
        f'(layers "*.Cu" "*.Mask") (net {k + 1} "S{k + 1}") (uuid "{u()}"))' for k in range(12))
    return f'''(footprint "test:Header_1x12" (layer "F.Cu") (uuid "{u()}") (at {x} 106)
  (property "Reference" "{ref}" (at 0 -2 0) (layer "F.SilkS") (uuid "{u()}") (effects (font (size 1 1) (thickness 0.15))))
  (property "Value" "Conn" (at 0 31 0) (layer "F.Fab") (uuid "{u()}") (effects (font (size 1 1) (thickness 0.15))))
  (fp_rect (start -1.5 -1.5) (end 1.5 29.4) (stroke (width 0.05) (type default)) (fill no) (layer "F.CrtYd") (uuid "{u()}"))
  {pads})'''


def edge(x0, y0, x1, y1):
    return (f'(gr_rect (start {x0} {y0}) (end {x1} {y1}) (stroke (width 0.1) (type default)) '
            f'(fill no) (layer "Edge.Cuts") (uuid "{u()}"))')


nets = " ".join(['(net 0 "")'] + [f'(net {i} "S{i}")' for i in range(1, 13)])
pcb = f'''(kicad_pcb (version 20241229) (generator "pcbnew") (generator_version "9.0")
 (general (thickness 1.6) (legacy_teardrops no))
 (paper "A4")
 (layers (0 "F.Cu" signal) (2 "B.Cu" signal) (25 "Edge.Cuts" user) (5 "F.SilkS" user "F.Silkscreen")
  (1 "F.Mask" user) (3 "B.Mask" user) (31 "F.CrtYd" user "F.Courtyard") (35 "F.Fab" user))
 (setup (pad_to_mask_clearance 0))
 {nets}
 {header("J1", 105)}
 {header("J2", 155)}
 {edge(100, 100, 160, 140)}
 {edge(125, 105, 135, 135)}
)
'''
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write(pcb)
print("wrote", OUT)
