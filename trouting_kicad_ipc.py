#!/usr/bin/env python3
"""The KiCad half of Trouting for KiCad 11 and later, through KiCad's IPC API
(kicad-python), which replaced the pcbnew Python module. It writes and reads the
same JSON as trouting_kicad.py, so the router is the same for both.

    python3 trouting_kicad_ipc.py dump  board.kicad_pcb board.json [--rip-up] [--nets=SPEC] [--kicad-cli PATH]
    python3 trouting_kicad_ipc.py apply board.kicad_pcb routes.json out.kicad_pcb [--rip-up] [--nets=SPEC] [--kicad-cli PATH]
    python3 trouting_kicad_ipc.py fills board.kicad_pcb fills.json [--kicad-cli PATH]

From the command line it starts KiCad's headless API server (kicad-cli api-server)
on the board. The plugin calls dump_board() and apply_routes() on the board open
in the PCB editor instead. --nets=SPEC: as in trouting_kicad.py.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time

from kipy import KiCad
from kipy.board_types import ArcTrack, BoardArc, BoardBezier, BoardCircle, BoardPolygon, BoardRectangle, \
    BoardSegment, BoardText, BoardTextBox, Track, Via, Zone
from kipy.geometry import Vector2
from kipy.proto.board import board_types_pb2 as bt
from kipy.proto.common.types import base_types_pb2
from kipy.util.board_layer import is_copper_layer
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.affinity import affine_transform
from shapely.ops import polygonize, unary_union

L = bt.BoardLayer
EPS = 2000                      # nm: polygon approximation error for round shapes
SNAP = 20000                    # nm: outline line ends this close are joined
F_CU, B_CU = L.Value("BL_F_Cu"), L.Value("BL_B_Cu")
F_MASK, B_MASK = L.Value("BL_F_Mask"), L.Value("BL_B_Mask")
F_CRTYD, B_CRTYD = L.Value("BL_F_CrtYd"), L.Value("BL_B_CrtYd")
EDGE = L.Value("BL_Edge_Cuts")
NPTH = bt.PadType.Value("PT_NPTH")
# zone connection, as pcbnew numbers it: -1 as the zone says, 0 none, 1 thermal, 2 solid, 3 thermal if PTH
ZCONN = {0: -1, 1: -1, 2: 0, 3: 1, 4: 2, 5: 3}
TEARDROP = bt.ZoneType.Value("ZT_TEARDROP")
RULE_AREA = bt.ZoneType.Value("ZT_RULE_AREA")
POWER_PINS = {base_types_pb2.ElectricalPinType.Value("EPT_POWER_INPUT"),
              base_types_pb2.ElectricalPinType.Value("EPT_POWER_OUTPUT")}


def say(msg):
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass


def mm(v):
    return round(v / 1e6, 5)


def pt(v):
    return [mm(v.x), mm(v.y)]


# ---- geometry: KiCad's shapes as shapely, and shapely as the JSON's lists of points ----
def arc_points(a, b, c, step=None):
    """Points along the arc from a through b to c (nm, each with .x .y), every EPS of sagitta."""
    ax, ay, bx, by, cx, cy = a.x, a.y, b.x, b.y, c.x, c.y
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return [(ax, ay), (cx, cy)]
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    t0, t1, tm = (math.atan2(p[1] - uy, p[0] - ux) for p in ((ax, ay), (cx, cy), (bx, by)))
    # sweep from t0 to t1 passing tm
    def ccw(s, e):
        return (e - s) % (2 * math.pi)
    sweep = ccw(t0, t1)
    if ccw(t0, tm) > sweep:
        sweep -= 2 * math.pi
    da = 2 * math.acos(max(-1.0, min(1.0, 1 - EPS / max(r, 1.0))))
    n = max(2, int(math.ceil(abs(sweep) / max(da, 1e-3))))
    return [(ux + r * math.cos(t0 + sweep * k / n), uy + r * math.sin(t0 + sweep * k / n)) for k in range(n + 1)]


def polyline_points(pl):
    """A PolyLine's points (nm), its arcs as points."""
    out = []
    for node in pl.nodes:
        if node.has_arc:
            a = node.arc
            out += arc_points(a.start, a.mid, a.end)
        else:
            out.append((node.point.x, node.point.y))
    return out


def pwh_shapely(p):
    """A PolygonWithHoles as a shapely Polygon."""
    ext = polyline_points(p.outline)
    if len(ext) < 3:
        return None
    return Polygon(ext, [h for h in (polyline_points(h) for h in p.holes) if len(h) >= 3]).buffer(0)


def shapely_lists(g):
    """(polys, holes) as the JSON has them (mm)."""
    if g is None or g.is_empty:
        return [], []
    gs = list(g.geoms) if isinstance(g, MultiPolygon) else [g] if isinstance(g, Polygon) else \
        [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]
    polys, holes = [], []
    for p in gs:
        polys.append([[mm(x), mm(y)] for x, y in list(p.exterior.coords)[:-1]])
        holes.append([[[mm(x), mm(y)] for x, y in list(h.coords)[:-1]] for h in p.interiors])
    return polys, holes


# ---- pad shapes, made as KiCad's own pad-to-polygon code makes them ----
# The API's pad polygons are coarser than the old dump's (a round pad: 16 sides where
# KiCad's 2 µm error gives 32 or more), which moves the routes a little. These follow
# KiCad's TransformShapeToPolygon (pad.cpp, convert_basic_shapes_to_polygon.cpp) with
# the old dump's error, so both versions read a board the same. Custom pads: the API's.
PSS = bt.PadStackShape
PST = bt.PadStackType


def _kiround(v):
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def _rot(x, y, deg):
    """KiCad's RotatePoint: integer nm, exact at the quarter turns."""
    a = deg % 360.0
    if a == 0:
        return x, y
    if a == 90:
        return y, -x
    if a == 180:
        return -x, -y
    if a == 270:
        return -y, x
    s, c = math.sin(math.radians(a)), math.cos(math.radians(a))
    return _kiround(y * s + x * c), _kiround(y * c - x * s)


def _segs(r, err=EPS, deg=360.0):
    """KiCad's GetArcToSegmentCount."""
    r, err = max(1, r), max(1, err)
    inc = min(360.0 / 8, math.degrees(math.acos(1.0 - err / r)) * 2)
    return max(_kiround(abs(deg) / inc), 2)


def _circle(cx, cy, r):
    n = max(16, _segs(r))
    n = (n + 7) // 8 * 8
    d = 360.0 / n
    out, a = [], d / 2
    while a < 360.0:
        x, y = _rot(r, 0, a)
        out.append((x + cx, y + cy))
        a += d
    return out


def _oval(sx, sy, ex, ey, width):
    r = width // 2
    n = max(16, _segs(r))
    n = (n + 7) // 8 * 8
    d = 360.0 / n
    px, py = ex - sx, ey - sy
    ox, oy = sx, sy
    if px < 0:
        px, py, ox, oy = -px, -py, ex, ey
    ang = math.degrees(math.atan2(py, px))
    L_ = _kiround(math.hypot(px, py))
    pts = [(L_, r)]
    a = d / 2
    while a < 180.0:
        x, y = _rot(0, r, a)
        pts.append((x + L_, y))
        a += d
    pts += [(L_, -r), (0, -r)]
    a = d / 2
    while a < 180.0:
        pts.append(_rot(0, -r, a))
        a += d
    pts.append((0, r))
    hw = width // 2
    pts = [(min(max(x, -r - 2), r + L_ + 2), min(max(y, -hw), hw)) for x, y in pts]
    out = []
    for x, y in pts:
        x, y = _rot(x, y, -ang)
        out.append((x + ox, y + oy))
    return out


def _corner_list(corners, err=EPS):
    """KiCad's CornerListToPolygon, error inside, no inflation: corners are (x, y, radius)."""
    out = []
    n = len(corners)
    ix, iy = corners[0][0] - corners[-1][0], corners[0][1] - corners[-1][1]
    for k in range(n):
        cx, cy, rad = corners[k]
        nx, ny = corners[(k + 1) % n][0], corners[(k + 1) % n][1]
        ox_, oy_ = nx - cx, ny - cy
        if not rad:
            out.append((cx, cy))
        else:
            if (ix == 0 and oy_ == 0) or (iy == 0 and ox_ == 0):
                end, tan2 = 90.0, 1.0
            else:
                cosv = (ix * ox_ + iy * oy_) / (math.hypot(ix, iy) * math.hypot(ox_, oy_))
                ang = math.acos(max(-1.0, min(1.0, cosv)))
                tan2 = math.tan((math.pi - ang) / 2)
                end = math.degrees(ang)
            ns = max(16, _segs(rad))
            step = 360.0 / ns
            last = end
            if last > 0:
                while last > step:
                    last -= step
            else:
                while last < -step:
                    last += step
            pos = step if last == 0 else (step + last) / 2
            dist = int(rad / tan2) if tan2 > 0 else 0
            il = math.hypot(ix, iy)
            sx, sy = cx - _kiround(ix * dist / il), cy - _kiround(iy * dist / il)
            px, py = -iy, ix                                    # Perpendicular()
            pl = math.hypot(px, py)
            ccx, ccy = sx + _kiround(px * rad / pl), sy + _kiround(py * rad / pl)
            # the arc's end: its start mirrored in the line from the corner to the centre
            dx, dy = ccx - cx, ccy - cy
            dd = dx * dx + dy * dy
            t = ((sx - cx) * dx + (sy - cy) * dy) / dd if dd else 0
            fx, fy = cx + t * dx, cy + t * dy
            exy = (_kiround(2 * fx - sx), _kiround(2 * fy - sy))
            out.append((sx, sy))
            ax, ay = sx - ccx, sy - ccy
            while pos < end:
                x, y = _rot(ax, ay, -pos)
                out.append((x + ccx, y + ccy))
                pos += step
            out.append(exy)
        ix, iy = ox_, oy_
    return out


def _dedup_corners(cs):
    prev = cs[0][:2]
    for k in range(len(cs) - 1, -1, -1):
        if cs[k][:2] == prev:
            del cs[k]
        else:
            prev = cs[k][:2]


def _place(pts, deg, x0, y0):
    if deg % 360.0:
        pts = [_rot(x, y, deg) for x, y in pts]
    return [(x + x0, y + y0) for x, y in pts]


def _trapezoid(x0, y0, w, h, deg, ddx, ddy):
    sx, sy = w // 2, h // 2
    cs = [[-sx + ddy, -sy - ddx, 0], [sx - ddy, -sy + ddx, 0], [sx + ddy, sy - ddx, 0], [-sx - ddy, sy + ddx, 0]]
    if abs(ddy) == abs(sx) or abs(ddx) == abs(sy):
        _dedup_corners(cs)
    return _place(_corner_list(cs), deg, x0, y0)


def _roundrect(x0, y0, w, h, deg, radius, cratio, corners):
    sx, sy = w // 2, h // 2
    cs = [[-sx, -sy, radius], [sx, -sy, radius], [sx, sy, radius], [-sx, sy, radius]]
    if corners:
        shorter = min(w, h)
        ch = max(0, _kiround(cratio * shorter))
        sign = [0, 1, -1, 0, 0, -1, 1, 0]
        pos = 0
        for cc, bit in enumerate((1, 2, 8, 4)):        # top left, top right, bottom right, bottom left
            if corners & bit:
                cs[pos][2] = 0
                if ch:
                    cs.insert(pos + 1, list(cs[pos]))
                    cs[pos][0] += sign[(2 * cc) & 7] * ch
                    cs[pos][1] += sign[(2 * cc - 2) & 7] * ch
                    cs[pos + 1][0] += sign[(2 * cc + 1) & 7] * ch
                    cs[pos + 1][1] += sign[(2 * cc - 1) & 7] * ch
                    pos += 1
            pos += 1
        if bin(corners).count("1") > 1 and 2 * ch >= shorter:
            _dedup_corners(cs)
    return _place(_corner_list(cs), deg, x0, y0)


def _stack_layer(ps, layer):
    """The padstack's entry for a copper layer."""
    cl = list(ps.copper_layers)
    if not cl:
        return None
    if len(cl) == 1 or ps.type == PST.Value("PST_NORMAL"):
        return cl[0]
    exact = ps.copper_layer(layer)
    if exact is not None:
        return exact
    if ps.type == PST.Value("PST_FRONT_INNER_BACK") and layer not in (F_CU, B_CU):
        return next((c for c in cl if c.layer not in (F_CU, B_CU)), None)
    return None


def pad_polygon(p, layer):
    """The pad's copper on a layer as shapely, as KiCad 9 makes it; None: ask the API."""
    try:
        ps = p.padstack
        pl = _stack_layer(ps, layer)
        if pl is None:
            return None
        shape = pl.shape
        w, h = pl.size.x, pl.size.y
        if w <= 0 or h <= 0:
            return None
        deg = ps.angle.degrees
        x0, y0 = p.position.x, p.position.y
        ofx, ofy = pl.offset.x, pl.offset.y
        if ofx or ofy:
            ofx, ofy = _rot(ofx, ofy, deg)
            x0, y0 = x0 + ofx, y0 + ofy
        dx, dy = w // 2, h // 2
        if shape == PSS.Value("PSS_CIRCLE") or (shape == PSS.Value("PSS_OVAL") and dx == dy):
            pts = _circle(x0, y0, dx)
        elif shape == PSS.Value("PSS_OVAL"):
            hw = min(dx, dy)
            ex, ey = _rot(dx - hw, dy - hw, deg)
            pts = _oval(x0 - ex, y0 - ey, x0 + ex, y0 + ey, hw * 2)
        elif shape in (PSS.Value("PSS_RECTANGLE"), PSS.Value("PSS_TRAPEZOID")):
            td = pl.trapezoid_delta if shape == PSS.Value("PSS_TRAPEZOID") else None
            pts = _trapezoid(x0, y0, w, h, deg, int(td.x / 2) if td else 0, int(td.y / 2) if td else 0)
        elif shape in (PSS.Value("PSS_ROUNDRECT"), PSS.Value("PSS_CHAMFEREDRECT")):
            rr = _kiround(min(w, h) * pl.corner_rounding_ratio)      # a chamfered pad can be rounded too
            corners = 0
            if shape == PSS.Value("PSS_CHAMFEREDRECT"):
                c = pl.chamfered_corners
                corners = (1 if c.top_left else 0) | (2 if c.top_right else 0) | \
                          (4 if c.bottom_left else 0) | (8 if c.bottom_right else 0)
            pts = _roundrect(x0, y0, w, h, deg, rr, pl.chamfer_ratio if corners else 0, corners)
        else:
            return None
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
        return g if not g.is_empty else None
    except Exception:
        return None


def shape_geometry(s, outline_only=False):
    """A board shape as shapely: its stroke and, when filled, its area. outline_only: the
    centre line only (for edge cuts and courtyards, which are chained into polygons)."""
    w = 0
    try:
        w = s.attributes.stroke.width
    except Exception:
        pass
    filled = False
    try:
        filled = s.attributes.fill.filled
    except Exception:
        pass
    line, area = None, None
    if isinstance(s, BoardSegment):
        line = LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)])
    elif isinstance(s, BoardArc):
        line = LineString(arc_points(s.start, s.mid, s.end))
    elif isinstance(s, BoardCircle):
        c, r = s.center, (s.radius() if callable(s.radius) else s.radius)
        ring = Point(c.x, c.y).buffer(r, quad_segs=max(8, int(math.pi / (2 * math.acos(max(-1, 1 - EPS / max(r, 1)))))))
        line = ring.exterior
        area = ring if filled else None
    elif isinstance(s, BoardRectangle):
        a, b = s.top_left, s.bottom_right
        box = Polygon([(a.x, a.y), (b.x, a.y), (b.x, b.y), (a.x, b.y)])
        line, area = box.exterior, box if filled else None
    elif isinstance(s, BoardPolygon):
        ps = [g for g in (pwh_shapely(p) for p in s.polygons) if g is not None]
        if ps:
            u = unary_union(ps)
            line = u.boundary
            area = u if filled else None
    elif isinstance(s, BoardBezier):
        p0, p1, p2, p3 = s.start, s.control1, s.control2, s.end
        n = 32
        pts = []
        for k in range(n + 1):
            t = k / n
            a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
            pts.append((a * p0.x + b * p1.x + c * p2.x + d * p3.x, a * p0.y + b * p1.y + c * p2.y + d * p3.y))
        line = LineString(pts)
    if outline_only:
        return line
    parts = []
    if line is not None and w > 0:
        parts.append(line.buffer(w / 2, quad_segs=8))
    if area is not None:
        parts.append(area)
    return unary_union(parts) if parts else None


def stroke_geometry(s, w):
    """A text stroke (a plain Segment, Arc, Polygon... of the text's shapes) as shapely."""
    n = type(s).__name__
    try:
        if n == "Segment":
            return LineString([(s.start.x, s.start.y), (s.end.x, s.end.y)]).buffer(max(w, 1) / 2)
        if n == "Arc":
            return LineString(arc_points(s.start, s.mid, s.end)).buffer(max(w, 1) / 2)
        if n == "Polygon":
            ps = [g for g in (pwh_shapely(p) for p in s.polygons) if g is not None]
            return unary_union(ps) if ps else None
        if n == "Circle":
            r = s.radius() if callable(s.radius) else s.radius
            return Point(s.center.x, s.center.y).buffer(r + w / 2)
    except Exception:
        return None
    return None


def chain_polygons(lines):
    """Closed polygons from drawn lines (board outline, courtyard): the faces, the
    ones inside an odd number of others as holes."""
    if not lines:
        return []
    segs = []
    for g in lines:
        if g is None or g.is_empty:
            continue
        if g.geom_type in ("LineString", "LinearRing"):
            segs.append(list(g.coords))
        else:
            segs += [list(x.coords) for x in getattr(g, "geoms", [])]
    # ends closer than SNAP become one point (drawn lines often miss by a micron)
    ends = []
    for c in segs:
        for p in (c[0], c[-1]):
            for q in ends:
                if abs(p[0] - q[0]) <= SNAP and abs(p[1] - q[1]) <= SNAP:
                    break
            else:
                ends.append(p)
    def snap(p):
        for q in ends:
            if abs(p[0] - q[0]) <= SNAP and abs(p[1] - q[1]) <= SNAP:
                return q
        return p
    segs = [LineString([snap(c[0])] + c[1:-1] + [snap(c[-1])]) for c in segs if len(c) >= 2]
    rings = [Polygon(f.exterior) for f in polygonize(unary_union(segs))]
    rings.sort(key=lambda p: -p.area)
    # how many other rings each one lies inside: even, an outline; odd, a hole in one
    depth = [sum(1 for o in rings[:i] if o.contains(r.representative_point())) for i, r in enumerate(rings)]
    res = []
    for i, r in enumerate(rings):
        if depth[i] % 2:
            continue
        hs = [rings[j].exterior for j in range(i + 1, len(rings))
              if depth[j] == depth[i] + 1 and r.contains(rings[j].representative_point())]
        res.append(Polygon(r.exterior, hs))
    return res


# ---- design rules ----
def _project_file(board):
    try:
        p = board.document.project.path
        n = board.document.project.name
        if p and n:
            f = os.path.join(p, n + ".kicad_pro")
            if os.path.exists(f):
                return f
    except Exception:
        pass
    try:
        f = os.path.splitext(board.document.board_filename)[0] + ".kicad_pro"
        for d in (getattr(board.document.project, "path", ""), ""):
            g = os.path.join(d, f) if d else f
            if os.path.exists(g):
                return g
    except Exception:
        pass
    return None


def design_rules(board, pro_path=None):
    """The board's minimums and predefined via sizes (mm): from the API where this
    kicad-python has it, else from the .kicad_pro (as KiCad saved it)."""
    r = {"min_clearance": 0.0, "min_track": 0.0, "min_connection": 0.0, "min_via_d": 0.5, "min_via_drill": 0.3,
         "min_via_annular": 0.1, "hole_clearance": 0.25, "hole_to_hole": 0.25, "edge_clearance": 0.5, "via_sizes": []}
    if hasattr(board, "get_design_rules"):
        try:
            dr = board.get_design_rules()
            dr = getattr(dr, "rules", dr)
            c = dr.constraints
            r.update(min_clearance=mm(c.min_clearance), min_track=mm(c.min_track_width),
                     min_connection=mm(c.min_connection_width), min_via_d=mm(c.min_via_size),
                     min_via_drill=mm(c.min_through_drill), min_via_annular=mm(c.min_via_annular_width),
                     hole_clearance=mm(c.hole_clearance), hole_to_hole=mm(c.hole_to_hole_min),
                     edge_clearance=mm(c.copper_edge_clearance))
            r["via_sizes"] = [[mm(v.diameter), mm(v.drill)] for v in dr.predefined_sizes.vias if v.diameter > 0 and v.drill > 0]
            return r
        except Exception:
            pass
    f = pro_path or _project_file(board)
    if f:
        try:
            with open(f, encoding="utf-8") as fh:
                ds = json.load(fh)["board"]["design_settings"]
            rr = ds.get("rules", {})
            for k, j in (("min_clearance", "min_clearance"), ("min_track", "min_track_width"),
                         ("min_connection", "min_connection"), ("min_via_d", "min_via_diameter"),
                         ("min_via_drill", "min_through_hole_diameter"), ("min_via_annular", "min_via_annular_width"),
                         ("hole_clearance", "min_hole_clearance"), ("hole_to_hole", "min_hole_to_hole"),
                         ("edge_clearance", "min_copper_edge_clearance")):
                if j in rr:
                    r[k] = round(float(rr[j]), 5)
            r["via_sizes"] = [[v["diameter"], v["drill"]] for v in ds.get("via_dimensions", [])
                              if v.get("diameter", 0) > 0 and v.get("drill", 0) > 0]
        except Exception:
            pass
    return r


def default_clearance(board, netrules, rules, pro_path=None):
    """The Default net class's clearance (mm): what a pad of no net keeps, as DRC has it."""
    for r in netrules.values():
        if r["class"] == "Default":
            return r["clearance"]
    f = pro_path or _project_file(board)
    if f:
        try:
            with open(f, encoding="utf-8") as fh:
                for c in json.load(fh)["net_settings"]["classes"]:
                    if c.get("name") == "Default" and c.get("clearance"):
                        return round(float(c["clearance"]), 5)
        except Exception:
            pass
    return rules["min_clearance"] or 0.2


def net_rules(board, nets, rules):
    out = {}
    try:
        classes = board.get_netclass_for_nets(nets)
    except Exception:
        classes = {}
    for n in nets:
        if not n.name:
            continue
        nc = classes.get(n.name)
        def get(name, fallback):
            v = getattr(nc, name, None) if nc is not None else None
            return mm(v) if v and v > 0 else fallback
        out[n.name] = {"class": nc.name if nc is not None else "Default",
                       "clearance": get("clearance", rules["min_clearance"] or 0.2),
                       "width": get("track_width", 0.25), "via_d": get("via_diameter", 0.6),
                       "via_drill": get("via_drill", 0.3)}
    return out


# ---- dump ----
def ripped(item, rip_up, only):
    """Does rip-up take this track, via or teardrop up? only: the nets being routed (None: all)."""
    return rip_up and (only is None or (item.net.name if item.net else "") in only)


def selected_nets(board):
    """The nets of what is selected in the PCB editor, and the ones left out (see
    trouting.nets.selection): selected tracks, vias, zones (not rule areas) and pads, and
    the pads of selected footprints, without their supply and ground nets: those with a
    power pin, a copper zone, or a power name or net class. KiCad's own nets on unused pins
    (unconnected-...) have nothing to route and are left out. Returns (nets, left out)."""
    from trouting.nets import is_power, selection
    direct, of_parts, power = set(), set(), set()
    try:
        items = board.get_selection()
    except Exception:
        return set(), set()
    for it in items:
        pads = getattr(getattr(it, "definition", None), "pads", None)     # a footprint: its pads
        for x in (pads if pads is not None else [it]):
            if isinstance(x, Zone) and x.type == RULE_AREA:
                continue
            net = getattr(x, "net", None)
            if net is None or not net.name:
                continue
            (of_parts if pads is not None else direct).add(net.name)
            pin = getattr(getattr(x, "symbol_pin", None), "type", None)
            if pin in POWER_PINS:
                power.add(net.name)
    if of_parts - direct - power:
        try:
            power |= {z.net.name for z in board.get_zones() if z.type != RULE_AREA and z.net and z.net.name}
            classes = board_nets(board)
        except Exception:
            classes = {}
        power |= {n for n in of_parts if is_power(n, classes.get(n))}
    keep = lambda ns: {n for n in ns if not n.startswith("unconnected-(")}
    return selection(keep(direct), keep(of_parts), power)


def board_nets(board):
    """{net name: net class name}, for picking nets by name or class."""
    return {n: r["class"] for n, r in net_rules(board, board.get_nets(), design_rules(board)).items()}


def dump_board(k, board, path, rip_up, pro_path=None, only=None, unmatched=()):
    """Write what the router needs to path. only: route only these nets (names; None: all).
    unmatched: the parts of --nets that named no net, passed on for the message."""
    layers = sorted(l for l in board.get_enabled_layers() if is_copper_layer(l))
    layers = [F_CU] + [l for l in layers if l not in (F_CU, B_CU)] + ([B_CU] if B_CU in layers else [])
    names = [board.get_layer_name(l) for l in layers]
    lname = dict(zip(layers, names))
    rules = design_rules(board, pro_path)
    nets = board.get_nets()
    netrules = net_rules(board, nets, rules)
    no_net_clearance = default_clearance(board, netrules, rules, pro_path)
    d = {"layers": names, "rules": rules, "nets": netrules,
         "pads": [], "holes": [], "keepouts": [], "pours": [], "tracks": [], "vias": [], "footprints": [],
         "copper_shapes": [], "mask_openings": []}

    def add_copper(g, layer, net, ref):
        if g is None or g.is_empty or layer not in lname:
            return
        polys, holes = shapely_lists(g)
        if not polys:
            return
        e = {"layer": lname[layer], "net": net, "polys": polys, "holes": holes}
        if ref is not None:
            e["ref"] = ref
        d["copper_shapes"].append(e)

    def add_mask(g, side, ref):
        if g is None or g.is_empty:
            return
        polys, holes = shapely_lists(g)
        if polys:
            e = {"side": side, "polys": polys, "holes": holes}
            if ref is not None:
                e["ref"] = ref
            d["mask_openings"].append(e)

    def drawn(items, ref):
        """Shapes and text of a footprint (ref) or of the board (None)."""
        texts = []
        for s in items:
            if isinstance(s, (BoardText, BoardTextBox)) or type(s).__name__ == "Field":
                texts.append(s)
                continue
            lay = getattr(s, "layer", None)
            if lay is None:
                continue
            if is_copper_layer(lay):
                net = ""
                try:
                    net = s.net.name if s.net else ""
                except Exception:
                    pass
                add_copper(shape_geometry(s), lay, net, ref)
            elif lay in (F_MASK, B_MASK):
                add_mask(shape_geometry(s), "F" if lay == F_MASK else "B", ref)
        # copper text: KiCad gives its strokes as shapes
        cu_texts = []
        for t in texts:
            lay = getattr(t, "layer", None)
            if lay is None or not is_copper_layer(lay):
                continue
            if type(t).__name__ == "Field":
                if not t.visible:
                    continue
                t = t.text
            cu_texts.append(t)
        # copper text counts as the box around its strokes, as in pcbnew (a track
        # through it would short)
        strokes = []
        if cu_texts:
            try:
                strokes = k.get_text_as_shapes([t.as_text() if hasattr(t, "as_text") else t for t in cu_texts])
            except Exception:
                strokes = []
        for i, t in enumerate(cu_texts):
            box = None
            if i < len(strokes):
                try:
                    w = t.attributes.stroke_width
                except Exception:
                    w = 0
                gs = [g for g in (stroke_geometry(x, w) for x in strokes[i].shapes) if g is not None]
                if gs:
                    x0, y0, x1, y1 = unary_union(gs).bounds
                    box = (x0, y0, x1, y1)
            if box is None:
                try:
                    bb = board.get_item_bounding_box(t)
                    box = (bb.pos.x, bb.pos.y, bb.pos.x + bb.size.x, bb.pos.y + bb.size.y)
                except Exception:
                    continue
            x0, y0, x1, y1 = box
            add_copper(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), t.layer, "", ref)

    fps = board.get_footprints()
    seen = {}
    for f in fps:
        seen[f.id.value] = seen.get(f.id.value, 0) + 1
    pads, pad_fp = [], []
    for f in fps:
        for p in f.definition.pads:
            pads.append(p)
            pad_fp.append(f)
    need_box = []
    for f in fps:
        ref = f.reference_field.text.value
        flipped = f.layer == B_CU
        cy = chain_polygons([shape_geometry(s, outline_only=True) for s in f.definition.shapes
                             if s.layer == (B_CRTYD if flipped else F_CRTYD)])
        bbox = None
        if seen[f.id.value] == 1:           # (a repeated id would give another footprint's box)
            try:
                bb = board.get_item_bounding_box(f)
                bbox = [mm(bb.pos.x), mm(bb.pos.y), mm(bb.pos.x + bb.size.x), mm(bb.pos.y + bb.size.y)]
            except Exception:
                bbox = None
        if bbox is None:
            need_box.append((len(d["footprints"]), f))
        d["footprints"].append({"ref": ref, "at": pt(f.position), "rot": round(f.orientation.degrees, 3),
                                "side": "B" if flipped else "F", "locked": f.locked,
                                "courtyard": shapely_lists(unary_union(cy))[0] if cy else [], "bbox": bbox})
        drawn(list(f.definition.shapes) + list(getattr(f, "texts_and_fields", [])), ref)

    presence = board.check_padstack_presence_on_layers(pads, layers) if pads else {}
    shapes = {l: board.get_pad_shapes_as_polygons(pads, l) for l in layers} if pads else {}
    # pads with a repeated id (copied in a file by hand): the API answers for one of
    # them; the others of the same shape get its answer, moved to where they are
    by_pid = {}
    for i, p in enumerate(pads):
        by_pid.setdefault(p.id.value, []).append(i)
    shift = {}                                 # pad index -> (index answered for, dx, dy)
    for group in (g for g in by_pid.values() if len(g) > 1):
        l0 = next((l for l in layers if shapes[l][group[0]] is not None), None)
        if l0 is None:
            continue
        c = pwh_shapely(shapes[l0][group[0]])
        if c is None:
            continue
        c = c.centroid
        src = min(group, key=lambda i: math.hypot(pads[i].position.x - c.x, pads[i].position.y - c.y))
        for i in group:
            if i != src:
                shift[i] = (src, pads[i].position.x - pads[src].position.x, pads[i].position.y - pads[src].position.y)
    pad_box = {}
    mask_shapes = {}
    for i, p in enumerate(pads):
        f = pad_fp[i]
        ref = f.reference_field.text.value
        npth = p.pad_type == NPTH
        ps = p.padstack
        if npth:
            dr = ps.drill.diameter
            h = {"ref": ref, "at": pt(p.position), "r": mm(max(dr.x, dr.y)) / 2}
            c = own_override(p, f)
            if c:
                h["clearance"] = c
            d["holes"].append(h)
        zs = ps.zone_settings
        ov = own_override(p, f)
        e = {"ref": ref, "num": p.number, "net": "" if npth else (p.net.name if p.net else ""),
             "at": pt(p.position), "shapes": {}, "pad_type": PAD_TYPE.get(p.pad_type, "SMD"),
             # its own clearance (or its footprint's): for custom rules, which it beats
             "override": ov if ov else None,
             "zone_connection": ZCONN.get(zs.zone_connection, -1) if zs else -1,
             "rot": round(ps.angle.degrees, 3),
             "spoke_angle": round(zs.thermal_spokes.angle.degrees, 3) if zs else 90.0}
        net = e["net"]
        src, dx, dy = shift.get(i, (i, 0, 0))
        pres = presence.get(pads[src], {})
        for l, n in zip(layers, names):
            if pres.get(l):
                g = shapes[l][src]
                if g is not None:
                    own_g = pad_polygon(p, l)
                    if own_g is not None:
                        g = own_g
                    else:
                        g = pwh_shapely(g)
                        if dx or dy:
                            g = affine_transform(g, [1, 0, 0, 1, dx, dy])
                    e["shapes"][n] = shapely_lists(g)[0]
                    pad_box.setdefault(id(f), []).append(g.bounds)
        if not e["shapes"]:
            # a mask-only pad
            on = set(ps.layers)
            for ml, side in ((F_MASK, "F"), (B_MASK, "B")):
                if ml not in on:
                    continue
                if ml not in mask_shapes:
                    mask_shapes[ml] = board.get_pad_shapes_as_polygons(pads, ml)
                g = mask_shapes[ml][i]
                if g is not None:
                    add_mask(pwh_shapely(g), side, ref)
            continue
        # its clearance as DRC has it: its own override, else its footprint's, else its
        # class's; never below the board's minimum
        own = own_override(p, f)
        if own is None:
            own = rules["hole_clearance"] if npth else netrules[net]["clearance"] if net in netrules else no_net_clearance
        e["clearance"] = max(own, rules["min_clearance"])
        if npth:
            ring = max(e["shapes"].values(), key=lambda r: sum(len(x) for x in r))
            for n in names:
                e["shapes"].setdefault(n, ring)
        if not npth and ps.drill and (ps.drill.diameter.x > 0 or ps.drill.diameter.y > 0):
            dr = ps.drill.diameter
            e["drill_r"] = mm(max(dr.x, dr.y)) / 2
        d["pads"].append(e)
    drawn(list(board.get_shapes()) + list(board.get_text()), None)
    for k_, f in need_box:
        bs = list(pad_box.get(id(f), []))
        for s_ in f.definition.shapes:
            g = shape_geometry(s_)
            if g is not None and not g.is_empty:
                bs.append(g.bounds)
        if bs:
            d["footprints"][k_]["bbox"] = [mm(min(b[0] for b in bs)), mm(min(b[1] for b in bs)),
                                            mm(max(b[2] for b in bs)), mm(max(b[3] for b in bs))]

    zones = [(z, None, None) for z in board.get_zones()]
    for f in fps:
        # a footprint's zones come in its own coordinates: placed on the board here
        a = math.radians(f.orientation.degrees)
        place = [math.cos(a), math.sin(a), -math.sin(a), math.cos(a), f.position.x, f.position.y]
        zones += [(z, f.reference_field.text.value, place) for z in f.definition.items if isinstance(z, Zone)]
    for z, zref, place in zones:
        if z.type == TEARDROP and ripped(z, rip_up, only):
            continue
        zl = [lname[l] for l in layers if l in set(z.layers)]
        g = pwh_shapely(z.outline)
        if place and g is not None:
            g = affine_transform(g, place)
        polys, holes = shapely_lists(g)
        if z.type == RULE_AREA:
            ra = z.rule_area_settings
            d["keepouts"].append({"ref": zref, "name": z.name, "layers": zl,
                                  "tracks": ra.keepout_tracks, "vias": ra.keepout_vias, "pads": ra.keepout_pads,
                                  "pours": ra.keepout_copper, "polys": polys, "holes": holes})
        elif zl and z.type in (bt.ZoneType.Value("ZT_COPPER"), TEARDROP):
            cn = z.connection
            d["pours"].append({"ref": zref, "net": z.net.name if z.net else "", "layers": zl,
                               "priority": z.priority, "clearance": mm(z.clearance or 0),
                               "min_width": mm(z.min_thickness), "thermal_gap": mm(cn.thermal_spokes.gap),
                               "spoke_width": mm(cn.thermal_spokes.width),
                               "pad_connection": ZCONN.get(cn.zone_connection, 1),
                               "polys": polys, "holes": holes})

    for t in board.get_tracks():
        if not t.locked and ripped(t, rip_up, only):
            continue
        e = {"net": t.net.name if t.net else "", "layer": lname.get(t.layer, str(t.layer)),
             "a": pt(t.start), "b": pt(t.end), "w": mm(t.width), "locked": t.locked}
        if isinstance(t, ArcTrack):
            e["mid"] = pt(t.mid)
        d["tracks"].append(e)
    for v in board.get_vias():
        if not v.locked and ripped(v, rip_up, only):
            continue
        dl = v.padstack.drill
        top, bot = dl.start_layer, dl.end_layer
        d["vias"].append({"net": v.net.name if v.net else "", "at": pt(v.position), "d": mm(v.diameter),
                          "drill": mm(v.drill_diameter), "layers": [lname.get(top, names[0]), lname.get(bot, names[-1])],
                          "locked": v.locked})

    edges = [shape_geometry(s, outline_only=True) for s in board.get_shapes() if s.layer == EDGE]
    for f in fps:
        edges += [shape_geometry(s, outline_only=True) for s in f.definition.shapes if s.layer == EDGE]
    outline = chain_polygons(edges)
    d["outline"] = [shapely_lists(o)[0][0] for o in outline]
    d["outline_holes"] = [h for o in outline for h in shapely_lists(o)[1][0]]
    if not d["outline"]:
        xs = [p["at"][0] for p in d["pads"]] or [0.0]
        ys = [p["at"][1] for p in d["pads"]] or [0.0]
        x0, y0, x1, y1 = min(xs) - 5, min(ys) - 5, max(xs) + 5, max(ys) + 5
        d["outline"] = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]
        d["outline_missing"] = True

    d["pads"].sort(key=lambda e: (e["ref"], e["num"], e["at"]))
    d["footprints"].sort(key=lambda e: e["ref"])
    d["dru"], d["netclasses"] = project_rules(pro_path or _project_file(board))
    if only is not None:
        d["route_nets"] = sorted(only)
        d["nets_unmatched"] = list(unmatched)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    say("dumped %d copper layers, %d footprints, %d pads, %d nets, %d tracks, %d vias%s"
        % (len(names), len(d["footprints"]), len(d["pads"]), len(d["nets"]),
           len(d["tracks"]), len(d["vias"]), " (NO board outline, using bounding box)" if d.get("outline_missing") else ""))


def project_rules(pro_path):
    """The board's custom rules (.kicad_dru text, or None) and its net classes from
    the .kicad_pro: {name: {"clearance", "width", "via_d", "via_drill", "dp_width",
    "dp_gap"}} (mm; the last two: its differential pairs' track width and gap)."""
    base = os.path.splitext(pro_path)[0] if pro_path else None
    dru, classes = None, {}
    if base and os.path.exists(base + ".kicad_dru"):
        try:
            with open(base + ".kicad_dru", encoding="utf-8") as fh:
                dru = fh.read()
        except OSError:
            pass
    if base and os.path.exists(base + ".kicad_pro"):
        try:
            with open(base + ".kicad_pro", encoding="utf-8") as fh:
                for c in json.load(fh)["net_settings"]["classes"]:
                    classes[c["name"]] = {k: round(float(c[j]), 5) for k, j in
                                          (("clearance", "clearance"), ("width", "track_width"),
                                           ("via_d", "via_diameter"), ("via_drill", "via_drill"),
                                           ("dp_width", "diff_pair_width"), ("dp_gap", "diff_pair_gap")) if c.get(j)}
        except Exception:
            pass
    return dru, classes


PAD_TYPE = {bt.PadType.Value("PT_PTH"): "Through-hole", bt.PadType.Value("PT_SMD"): "SMD",
            bt.PadType.Value("PT_EDGE_CONNECTOR"): "Edge connector", NPTH: "NPTH, mechanical"}


def own_override(p, f):
    """A pad's own clearance, or its footprint's, in mm (None: neither set; 0 is set)."""
    for v in (getattr(p, "copper_clearance_override", None),
              getattr(getattr(f, "overrides", None), "copper_clearance", None) if f else None):
        if v is not None:
            return mm(v)
    return None


# ---- apply ----
def apply_routes(board, r, rip_up, message="Trouting", only=None):
    """Put routes {"tracks", "vias"} on the board in one undoable step (taking the
    unlocked copper off first, with rip_up: only that of the nets in only, when given)
    and refill the zones."""
    nets = {n.name: n for n in board.get_nets()}
    layers = [l for l in board.get_enabled_layers() if is_copper_layer(l)]
    lid = {board.get_layer_name(l): l for l in layers}
    commit = board.begin_commit()
    try:
        if rip_up:
            gone = [t for t in board.get_tracks() if not t.locked and ripped(t, rip_up, only)] + \
                   [v for v in board.get_vias() if not v.locked and ripped(v, rip_up, only)] + \
                   [z for z in board.get_zones() if z.type == TEARDROP and ripped(z, rip_up, only)]
            if gone:
                board.remove_items(gone)
        new = []
        for t in r["tracks"]:
            s = Track()
            s.start = Vector2.from_xy(round(t["a"][0] * 1e6), round(t["a"][1] * 1e6))
            s.end = Vector2.from_xy(round(t["b"][0] * 1e6), round(t["b"][1] * 1e6))
            s.width = round(t["w"] * 1e6)
            s.layer = lid[t["layer"]]
            s.net = nets[t["net"]]
            new.append(s)
        for v in r["vias"]:
            s = Via()
            s.position = Vector2.from_xy(round(v["at"][0] * 1e6), round(v["at"][1] * 1e6))
            s.diameter = round(v["d"] * 1e6)
            s.drill_diameter = round(v["drill"] * 1e6)
            a, b = v.get("layers", [None, None])
            if a in lid and b in lid and (lid[a], lid[b]) != (F_CU, B_CU):
                s.type = bt.ViaType.Value("VT_BLIND_BURIED")
                s.padstack.drill.start_layer, s.padstack.drill.end_layer = lid[a], lid[b]
            s.net = nets[v["net"]]
            new.append(s)
        if new:
            new = board.create_items(new)      # as KiCad made them, with their ids (to remove them again)
        board.push_commit(commit, message)
    except Exception:
        board.drop_commit(commit)
        raise
    if board.get_zones():
        board.refill_zones(block=True, max_poll_seconds=600)
    return new


def fills(board, path):
    names = {l: board.get_layer_name(l) for l in board.get_enabled_layers() if is_copper_layer(l)}
    out = []
    for z in board.get_zones():
        if z.type != bt.ZoneType.Value("ZT_COPPER"):
            continue
        for l, ps in z.filled_polygons.items():
            for p in ps:
                g = pwh_shapely(p)
                polys, holes = shapely_lists(g)
                for o, h in zip(polys, holes):
                    out.append({"net": z.net.name if z.net else "", "layer": names.get(l, str(l)), "outline": o, "holes": h})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    say("%d filled pieces" % len(out))


# ---- headless: KiCad's API server on one board ----
class Server:
    """kicad-cli api-server on a board, and a client connected to it."""

    def __init__(self, cli, board_path, timeout=120):
        self.sock = os.path.join(tempfile.gettempdir(), "trouting-%d-%d.sock" % (os.getpid(), int(time.time() * 1000) % 100000))
        self.proc = subprocess.Popen([cli, "api-server", "--socket", self.sock, os.path.abspath(board_path)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = time.time()
        while True:
            try:
                self.kicad = KiCad(socket_path="ipc://" + self.sock, client_name="trouting")
                self.kicad.get_version()
                self.board = self.kicad.get_board()
                return
            except Exception:
                if self.proc.poll() is not None or time.time() - t > timeout:
                    self.close()
                    raise RuntimeError("KiCad's API server didn't start (%s api-server)" % cli)
                time.sleep(0.3)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except Exception:
                self.proc.kill()
        try:
            os.remove(self.sock)
        except OSError:
            pass


def find_cli():
    for c in (os.environ.get("KICAD_CLI"), "kicad-cli",
              "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"):
        if c and (os.path.isabs(c) and os.path.exists(c) or not os.path.isabs(c)):
            from shutil import which
            p = c if os.path.isabs(c) else which(c)
            if p:
                return p
    return None


if __name__ == "__main__":
    argv = sys.argv[1:]
    cli = None
    if "--kicad-cli" in argv:
        i = argv.index("--kicad-cli")
        cli = argv[i + 1]
        del argv[i:i + 2]
    rip = "--rip-up" in argv
    spec = next((a.split("=", 1)[1] for a in argv if a.startswith("--nets=")), None)
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 3:
        sys.exit(__doc__)
    cli = cli or find_cli()
    if not cli:
        sys.exit("trouting_kicad_ipc: no kicad-cli found (--kicad-cli PATH)")
    pro = os.path.splitext(os.path.abspath(args[1]))[0] + ".kicad_pro"
    s = Server(cli, args[1])
    try:
        only, unmatched = None, []
        if spec is not None:
            from trouting.nets import pick_nets          # beside this script
            only, unmatched = pick_nets(spec, board_nets(s.board))
        if args[0] == "dump":
            dump_board(s.kicad, s.board, args[2], rip, pro if os.path.exists(pro) else None, only, unmatched)
        elif args[0] == "fills":
            fills(s.board, args[2])
        elif args[0] == "apply":
            with open(args[2], encoding="utf-8") as fh:
                r = json.load(fh)
            apply_routes(s.board, r, rip, only=only)
            for ext in (".kicad_pcb", ".kicad_pro", ".kicad_prl"):   # KiCad won't save over an old project
                f = os.path.splitext(os.path.abspath(args[3]))[0] + ext
                if os.path.exists(f):
                    os.remove(f)
            s.board.save_as(os.path.abspath(args[3]), overwrite=True)
            say("applied %d tracks, %d vias -> %s" % (len(r["tracks"]), len(r["vias"]), args[3]))
        else:
            sys.exit(__doc__)
    finally:
        s.close()
