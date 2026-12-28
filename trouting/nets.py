"""Which nets to route: --nets on the command line, the selection in the plugins;
which of them are differential pairs.
Only the standard library: KiCad's side imports this too."""
import re
from fnmatch import fnmatchcase

# KiCad's power symbols (+3V3, +5V, -12V) and the usual supply and ground names
_POWER_NAME = re.compile(r"(?i)(?:[+-].+|(?:V|B|BAT|VBAT)[+-]|[ADPC]?GND\w*|V(?:CC|DD|SS|EE)\w*|VBAT|VBUS|VIN|VSYS|VMOT|V?\d+V\d*)$")
_POWER_CLASS = re.compile(r"(?i)power|pwr|supply|gnd|ground")


def pick_nets(spec, nets):
    """The nets a spec names, and the parts of it that name none. spec: comma-separated
    net names, with * and ? as wildcards ("USB_D*,/CLK"); a name matches with or without
    its sheet path (USB_D+ is /mcu/USB_D+ too); class:NAME takes every net of a net class.
    nets: {net name: net class name}. Returns (set of net names, [parts naming no net])."""
    out, none = set(), []
    names = [n for n in nets if n]
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if part.lower().startswith("class:"):
            c = part[6:].strip()
            got = {n for n in names if fnmatchcase(nets[n] or "Default", c)}
        elif part in nets:
            got = {part}            # as typed: a name can hold [ ] that fnmatch would read
        else:
            got = {n for n in names if fnmatchcase(n, part) or fnmatchcase(n.rsplit("/", 1)[-1], part)}
        if got:
            out |= got
        else:
            none.append(part)
    return out, none


def is_power(name, net_class=None):
    """A supply or ground net, by its name (with or without the sheet path) or its net class."""
    return bool(_POWER_NAME.match(name.rsplit("/", 1)[-1]) or
                (net_class and _POWER_CLASS.search(net_class)))


def selection(direct, of_parts, power):
    """The nets to route for a selection in the editor, and the ones left out.
    direct: nets of selected tracks, vias, zones and pads; of_parts: nets of the pads of
    selected footprints; power: the supply and ground nets of the board. Selecting a part
    means its signals: its supply and ground nets reach across the board and are routed
    only when a track, zone or pad of theirs is selected, or the part has nothing else."""
    left = {n for n in of_parts - direct if n in power}
    nets = (direct | of_parts) - left
    if not nets:
        nets, left = left, set()
    return nets, left


def _names(names):
    names = sorted(names)
    return ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")


def selection_label(names, left=()):
    """The plugins' checkbox for routing only the selected nets."""
    return "Route only the nets of the selection (%d: %s)%s" % (
        len(names), _names(names), "\nleaving out supply and ground: %s" % _names(left) if left else "")


def complement(name, names):
    """(the other net's name, True if this is the positive one), or None: the net in
    names that KiCad's rule pairs it with (a last +/- or P/N, before trailing digits
    and _: USB_D+/USB_D-, LVDS_P0/LVDS_N0), or DP with DM (USB_DP/USB_DM)."""
    i = len(name)
    while i > 0 and (name[i - 1].isdigit() or name[i - 1] == "_"):
        i -= 1
    if i == 0:
        return None
    flip = {"+": "-", "-": "+", "P": "N", "N": "P"}
    head, c, tail = name[:i - 1], name[i - 1], name[i:]
    cands = []
    if c in flip:
        cands.append((head + flip[c] + tail, c in "+P"))
    if name[:i].endswith(("DP", "DM")):
        cands.append((name[:i - 2] + ("DM" if c == "P" else "DP") + tail, c == "P"))
    for other, pos in cands:
        if other in names and other != name:
            return other, pos
    return None


def pair_names(nets):
    """The differential pairs among nets ({name: net class}), as "P/N" labels: names
    complement() pairs up, not supply nets. (Pairs whose nets have tracks already, or
    no two parts in common, the router leaves as two nets; this doesn't know.)"""
    out = []
    for p in sorted(nets):
        c = complement(p, nets) if p else None
        if c and c[1] and not is_power(p, nets[p]) and not is_power(c[0], nets[c[0]]):
            out.append("%s/%s" % (p.rsplit("/", 1)[-1], c[0].rsplit("/", 1)[-1]))
    return out


def pairs_label(pairs):
    """The plugins' checkbox for differential pairs, naming the board's (pair_names)."""
    shown = ", ".join(pairs[:3]) + (", ..." if len(pairs) > 3 else "")
    return ("Route differential pairs side by side, at their net class's pair width and gap (%d: %s)"
            % (len(pairs), shown))
