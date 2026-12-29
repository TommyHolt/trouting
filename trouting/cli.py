"""trouting: an autorouter for KiCad boards.

examples:
  trouting board.kicad_pcb                      route in place (keeps board.kicad_pcb.trouting-bak)
  trouting board.kicad_pcb -o routed.kicad_pcb  write the result somewhere else
  trouting board.kicad_pcb --keep-tracks        keep the existing tracks, route the rest
  trouting board.kicad_pcb --nets "USB_D*,/CLK" route only these nets, leave the rest as it is
  trouting board.kicad_pcb --png routed.png     also draw the result
  trouting board.kicad_pcb --pad-vias           also put vias in large pads over their net's plane
  trouting board.kicad_pcb --plane-cost 1000    keep signal tracks off the plane layers where it can
  trouting board.kicad_pcb --plane-cost 1000 --plane-layers In1.Cu,In2.Cu
                                                the same, with the plane layers named

Close the board in KiCad first (or reload it after). Several router setups run
at once and the best result is kept: fewest unrouted connections, then fewest
vias, then the shortest copper. KiCad's DRC runs on the result, and any
violation that wasn't on the board before is listed.
"""
import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

from trouting import keep_awake

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KICAD_SIDE = os.path.join(HERE, "trouting_kicad.py")
KICAD_SIDE_IPC = os.path.join(HERE, "trouting_kicad_ipc.py")          # KiCad 11 on: its IPC API

# the portfolio: (via cost, plane layer cost); cheap vias first, they won most tests
SETUPS = [(8.0, 2.5), (8.0, 1.5), (11.0, 2.5), (6.0, 2.5), (10.0, 1.5), (13.0, 2.5),
          (7.0, 1.5), (15.0, 2.5), (9.0, 2.0), (12.0, 1.5), (5.0, 2.0), (8.0, 1.0)]


# ---- KiCad: its Python (snap, system or Windows install) and kicad-cli ----
def installed_kicad():
    """KiCad's own Python and its kicad-cli, on Windows (Program Files) and macOS
    (KiCad.app): $KICAD_PYTHON, else the newest KiCad found. (None, None): none."""
    import glob
    found = []
    if sys.platform == "darwin":
        for apps in ("/Applications", os.path.expanduser("~/Applications")):
            found += glob.glob(os.path.join(apps, "KiCad*", "KiCad.app", "Contents", "Frameworks",
                                            "Python.framework", "Versions", "*", "bin", "python3"))
    else:
        for base in {os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramW6432", ""),
                     os.path.expandvars(r"%LOCALAPPDATA%\Programs")}:
            if base:
                found += glob.glob(os.path.join(base, "KiCad", "*", "bin", "python.exe"))

    def home(p):        # the folder named for the version: ...\KiCad\9.0 or /Applications/KiCad (9)
        return p.split(".app" + os.sep)[0].rsplit(os.sep, 1)[0] if ".app" + os.sep in p else \
            os.path.dirname(os.path.dirname(p))

    def version(p):
        return tuple(int(x) for x in re.findall(r"\d+", os.path.basename(home(p)))) or (0,)

    exe = os.environ.get("KICAD_PYTHON") or (max(found, key=version) if found else None)
    if not exe:
        return None, None
    near = os.path.join(os.path.dirname(exe), "kicad-cli.exe")                # Windows: beside python.exe
    if ".app" + os.sep in exe:                                                 # macOS: in KiCad.app
        near = os.path.join(exe.split(".app" + os.sep)[0] + ".app", "Contents", "MacOS", "kicad-cli")
    return exe, near if os.path.exists(near) else shutil.which("kicad-cli")


def kicad_clis():
    """The kicad-cli programs installed: $KICAD_CLI, the one on PATH, and those in the
    usual install places (macOS KiCad.app, Windows Program Files)."""
    import glob
    found = [os.environ.get("KICAD_CLI"), shutil.which("kicad-cli")]
    if sys.platform == "darwin":
        for apps in ("/Applications", os.path.expanduser("~/Applications")):
            found += glob.glob(os.path.join(apps, "KiCad*", "KiCad.app", "Contents", "MacOS", "kicad-cli"))
    elif os.name == "nt":
        for base in {os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramW6432", ""),
                     os.path.expandvars(r"%LOCALAPPDATA%\Programs")}:
            if base:
                found += glob.glob(os.path.join(base, "KiCad", "*", "bin", "kicad-cli.exe"))
    return list(dict.fromkeys(f for f in found if f and os.path.exists(f)))


def cli_version(cli):
    """(major, minor) of a kicad-cli, (0, 0) if it won't say."""
    try:
        r = subprocess.run([cli, "version"], capture_output=True, text=True, timeout=60)
        m = re.search(r"(\d+)\.(\d+)", r.stdout)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    except (OSError, subprocess.SubprocessError):
        return (0, 0)


def ipc_kicad():
    """kicad-cli of KiCad 11 or later (10.99 being its nightly), when that is the newest
    KiCad here: it has no pcbnew module, Trouting talks to it through its IPC API.
    TROUTING_KICAD=ipc or =pcbnew decides instead. None: use pcbnew."""
    want = os.environ.get("TROUTING_KICAD", "").lower()
    if want == "pcbnew":
        return None
    best = max(((cli_version(c), c) for c in kicad_clis()), default=((0, 0), None))
    if want == "ipc" or best[0] >= (10, 99):
        return best[1]
    return None


def kicad():
    """How to run a script under KiCad's Python, a work dir it can see, and kicad-cli.
    KiCad 11 on: py is "ipc" (the script runs here, through KiCad's IPC API)."""
    cli = ipc_kicad()
    if cli:
        try:
            import kipy  # noqa: F401
        except ImportError:
            sys.exit("trouting: KiCad %d.%d talks to Trouting through its IPC API, which needs the Python "
                     "package kicad-python here: %s -m pip install kicad-python"
                     % (cli_version(cli) + (sys.executable,)))
        return "ipc", tempfile.mkdtemp(prefix="trouting-"), cli
    try:
        subprocess.run([sys.executable, "-c", "import pcbnew"], check=True, capture_output=True)
        py = [sys.executable]
        work = tempfile.mkdtemp(prefix="trouting-")
        cli = shutil.which("kicad-cli") or shutil.which(os.path.join(os.path.dirname(sys.executable), "kicad-cli")) \
            or installed_kicad()[1]              # macOS: KiCad's Python is in KiCad.app, kicad-cli elsewhere in it
    except subprocess.CalledProcessError:
        if os.name == "nt" or sys.platform == "darwin":
            exe, cli = installed_kicad()
            if not exe:
                where = ("its python.exe (in KiCad's bin folder)" if os.name == "nt" else
                         "the python3 inside KiCad.app (Contents/Frameworks/Python.framework/Versions/*/bin)")
                sys.exit("trouting: can't find KiCad's Python (pcbnew). Install KiCad, or set KICAD_PYTHON to "
                         + where)
            return [exe], tempfile.mkdtemp(prefix="trouting-"), cli
        if not shutil.which("snap") or not os.path.exists("/snap/bin/kicad"):
            sys.exit("trouting: can't find KiCad's Python (pcbnew), neither installed nor as the snap")
        py = None                                   # through snap run
        # the snap sees only its own common dir and non-hidden home dirs
        base = os.path.expanduser("~/snap/kicad/common/trouting")
        os.makedirs(base, exist_ok=True)
        work = tempfile.mkdtemp(prefix="run-", dir=base)
        cli = "/snap/bin/kicad.kicad-cli"
    return py, work, cli


def run_kicad(py, args, timeout=600, cli=None):
    if py == "ipc":
        cmd = [sys.executable, KICAD_SIDE_IPC] + args + (["--kicad-cli", cli] if cli else [])
    elif py:
        cmd = py + [KICAD_SIDE] + args
    else:
        q = " ".join("'%s'" % a.replace("'", "'\\''") for a in [KICAD_SIDE] + args)
        cmd = ["snap", "run", "--shell", "kicad", "-c", "python3 " + q]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=env)
    out = [l for l in (r.stdout + r.stderr).splitlines()
           if l.strip() and not re.match(r"(\d\d:\d\d:\d\d: Debug|swig/python detected)", l)]
    if r.returncode != 0:
        sys.exit("trouting: KiCad step failed (%s):\n  %s" % (args[0], "\n  ".join(out[-10:])))
    return out


def drc(cli, pcb, work, name):
    """{violation type: count} and the number of unconnected pads, by KiCad's DRC."""
    if not cli:
        return None, None
    rpt = os.path.join(work, name + "-drc.txt")
    subprocess.run([cli, "pcb", "drc", "-o", rpt, pcb], capture_output=True)
    if not os.path.exists(rpt):
        return None, None
    with open(rpt, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    counts = {}
    for m in re.finditer(r"^\[(\w+)\]", txt, re.M):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    m = re.search(r"Found (\d+) unconnected", txt)
    return counts, int(m.group(1)) if m else None


# ---- routing, several setups at once ----
_BOARD = None
_PNG_DIR = None                                  # set when --png is asked for: each setup draws its result here
DEFAULT_MINUTES = None                           # the routing's time, all setups together (None: no limit)
_UNTIL = None                                    # when the routing has to be done (time.time()), or None
_STOP = None                                     # file the setups read when to stop: work budget, not before (time.time());
                                                 # after it, a slot per setup where it says how it's getting on
_STOP_MM = None
_SLOT = None                                     # this worker's setup: its slot in _STOP
SLOT = struct.Struct("<iiii")                    # round (0: the rounds are over), nets routed in it, nets to route in it,
                                                 # nets in a fight after the round before (-1: none yet)


class _Stopped(Exception):
    pass


def _check_stop(work):
    """Before each search: stop this setup when a full route is in and this one has
    searched more than the budget (see route_portfolio)."""
    global _STOP_MM
    if _STOP_MM is None:
        import mmap
        with open(_STOP, "r+b") as fh:
            _STOP_MM = mmap.mmap(fh.fileno(), 0)
    budget, not_before = struct.unpack_from("<dd", _STOP_MM, 0)
    if budget > 0 and work > budget and time.time() > not_before:
        raise _Stopped()


def _progress(rnd, done, todo, fights):
    """The router's progress, into this setup's slot (the parent reads it to say how
    the setups are getting on)."""
    _check_stop(-1)                                  # (maps the file; work -1 never stops)
    if _SLOT is not None and len(_STOP_MM) >= 16 + SLOT.size * (_SLOT + 1):
        SLOT.pack_into(_STOP_MM, 16 + SLOT.size * _SLOT, rnd, done, todo, fights)


def _route_slot(item):
    """_route for setup item = (its slot, the setup)."""
    global _SLOT
    _SLOT = item[0]
    return _route(item[1])


def _route(setup):
    from .router import Options, Router
    via_cost, plane_cost = setup
    o = Options()
    o.via_cost, o.plane_layer_cost = via_cost, plane_cost
    if _UNTIL is not None:
        # what's left of the routing's time, less a tenth for what comes after the
        # negotiation (the endgame and the clean-up), at least a minute
        o.max_secs = max(60.0, 0.9 * (_UNTIL - time.time()))
    o.log = lambda *a: None
    if _STOP:
        o.on_progress = _progress
    t = time.time()
    from . import core
    core.WORK, core.ON_SEARCH = 0, _check_stop if _STOP else None
    try:
        r = Router(_BOARD, o).run()
    except _Stopped:
        return {"setup": setup, "stopped": True, "work": core.WORK, "secs": round(time.time() - t, 1)}
    finally:
        core.ON_SEARCH = None
    out = r.result()
    length = sum(((t_["a"][0] - t_["b"][0]) ** 2 + (t_["a"][1] - t_["b"][1]) ** 2) ** 0.5 for t_ in out["tracks"])
    n_unrouted = len(out["unrouted"])
    hot = [[float(_BOARD.cx(v % _BOARD.WH % _BOARD.W)), float(_BOARD.cy(v % _BOARD.WH // _BOARD.W))]
           for h in r.hot for v in h[:1]]
    # where the fights were, more finely (for the placement suggestions)
    hot_all = [[float(_BOARD.cx(int(v) % _BOARD.WH % _BOARD.W)), float(_BOARD.cy(int(v) % _BOARD.WH // _BOARD.W))]
               for h in r.hot for v in h[:: max(1, len(h) // 20)]]
    png = None
    if _PNG_DIR:
        from .render import render
        png = os.path.join(_PNG_DIR, "setup-%g-%g.png" % setup)
        render(r, png)
    return {"setup": setup, "out": out, "unrouted": n_unrouted, "vias": len(out["vias"]), "png": png,
            "length": round(length, 1), "hot": hot, "hot_all": hot_all, "rounds": len(r.history), "secs": round(time.time() - t, 1),
            "stitches": getattr(r, "stitches", 0), "out_of_time": r.out_of_time,
            "stalled": getattr(r, "stalled", False), "history": r.history, "work": core.WORK}


def _init_route(board_json, png_dir, until=None, stop=None):
    """Each worker's board (on Windows a worker is a fresh Python and reads it itself)."""
    global _BOARD, _PNG_DIR, _BOARD_FROM, _UNTIL, _STOP, _STOP_MM
    _PNG_DIR, _UNTIL = png_dir, until
    if stop != _STOP:
        _STOP, _STOP_MM = stop, None
    if _BOARD is None or _BOARD_FROM != board_json:
        from .board import Board
        with open(board_json, encoding="utf-8") as fh:
            _BOARD = Board(json.load(fh))
        _BOARD_FROM = board_json


_BOARD_FROM = None


def worker_bytes(b, fork):
    """Memory a worker needs for board b, measured (within some 5%, a little over) on
    big boards: per grid node (cells times layers) the search's own (26 bytes) and an
    occupancy count per shape class (2 bytes each: track and via classes, two more for
    narrow and exact ones); per cell, maps of a layer made while routing (25 bytes);
    150 MB besides. A spawned worker (Windows, macOS) reads the board again: its
    distance fields too (13 bytes a node per clearance class), which forked ones share."""
    rules = b.net_rule
    K = (len({(r["width"], b.cc[n]) for n, r in enumerate(rules)})
         + len({(r["via_d"], r["via_drill"], b.cc[n]) for n, r in enumerate(rules)}) + 2)
    N = b.W * b.H * b.L
    each = (26 + 2 * K) * N + 25 * b.W * b.H + (150 << 20)
    return each if fork else each + (12 * len(b.clrs) + 1) * N


def fit_jobs(jobs, n_items, log):
    """jobs, cut to the workers that fit in free memory for the board read last (see
    worker_bytes)."""
    from .parallel import fit_jobs as fit, use_fork
    b = _BOARD
    each = worker_bytes(b, use_fork())
    want = max(1, min(jobs, n_items))
    n, free = fit(want, each)
    if n < want:
        log("  %d at a time instead of %d: each needs about %d MB and %d MB of memory is free"
            % (n, want, each >> 20, free >> 20))
    return n


def set_plane_layers(board_json, text, log):
    """Name the plane layers in a dumped board ("In1.Cu,In2.Cu"; empty: none), in place
    of the ones found from the pours. ValueError if one isn't a copper layer there."""
    with open(board_json, encoding="utf-8") as fh:
        d = json.load(fh)
    names = [n.strip() for n in text.split(",") if n.strip()]
    bad = [n for n in names if n not in d["layers"]]
    if bad:
        raise ValueError("no copper layer %s on this board (it has %s)"
                         % (", ".join(bad), ", ".join(d["layers"])))
    d["plane_layers"] = names
    with open(board_json, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    log("  plane layers: %s" % (", ".join(names) or "none"))


def plane_options(cost, layers, board_layers):
    """The plugins' two plane fields, as typed: (plane cost, plane layers) for trouting.job,
    None for a field left empty (the setups' own costs, the layers found from the pours).
    ValueError says what is wrong."""
    c = None
    if cost.strip():
        try:
            c = float(cost)
        except ValueError:
            raise ValueError("Plane layer cost: %r is not a number" % cost.strip()) from None
        if not c >= 1:
            raise ValueError("Plane layer cost: at least 1, what a track on a signal layer costs")
    n = [x.strip() for x in layers.split(",") if x.strip()] or None
    if n:
        bad = [x for x in n if x not in board_layers]
        if bad:
            raise ValueError("Plane layers: no copper layer %s on this board (it has %s)"
                             % (", ".join(bad), ", ".join(board_layers)))
        n = ",".join(n)
    return c, n


def portfolio(tries, plane_cost=None):
    """The first tries setups. plane_cost: one plane layer cost for all of them
    instead of each setup's own, which leaves the different via costs."""
    if plane_cost is None:
        return SETUPS[:tries]
    return [(v, plane_cost) for v in dict.fromkeys(v for v, _ in SETUPS)][:tries]


def lay_pairs(board_json, log):
    """Differential pairs side by side (see pairs.py): a copy of the dumped board with
    each pair's lines (lanes) and track width, and the pairs; no pairs: (board_json, [])."""
    from .pairs import route_pairs
    t = time.time()
    with open(board_json, encoding="utf-8") as fh:
        d = json.load(fh)
    lanes, widths, pairs, notes = route_pairs(d, log)
    if not pairs:
        return board_json, []
    log("differential pairs (%.1fs):" % (time.time() - t))
    for note in notes:
        log("  " + note)
    # (a pair with no room for its lines still gets the pair's width and exact distances:
    # a board routed as a pair has its two nets just the gap apart)
    d["lanes"] = lanes
    d["pair_nets"] = sorted(widths)
    for m, w in widths.items():
        d["nets"][m]["width"] = w
    out = os.path.splitext(board_json)[0] + "-pairs.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    return out, pairs


def status_line(slots, done, total, secs):
    """One line on how the routing is getting on: slots, each running setup's
    (round, nets routed in it, nets to route in it, nets in a fight)."""
    head = "  routing: %d of %d setups done" % (done, total)
    tail = " (%d:%02d)" % divmod(int(secs), 60)
    fought = [s for s in slots if s[0] > 1 and s[3] >= 0]
    if fought:
        r = min(fought, key=lambda s: (s[3], -s[0]))
        return head + "; round %d, %d net%s still in a fight" % (r[0], r[3], "" if r[3] == 1 else "s") + tail
    first = [s for s in slots if s[0] == 1 and s[2]]
    if first:
        r = max(first, key=lambda s: s[1] / s[2])
        return head + "; first round: %d of %d nets routed" % (r[1], r[2]) + tail
    if any(s[0] == 0 and s[2] == 0 and s[3] >= 0 for s in slots):
        return head + "; tidying up a finished one" + tail
    return head + tail


def route_portfolio(board_json, tries, jobs, log, png_dir=None, minutes="default", plane_cost=None, pairs=True,
                    progress=30.0, tune=True):
    """Route the board with tries setups, jobs at a time; the best result. minutes:
    the time they get all together (each stops when it's up and keeps its best
    try; "default": DEFAULT_MINUTES, None or 0: no limit). plane_cost: the cost of
    a track on a plane layer, for every setup (None: each setup's own). pairs: lay
    the differential pairs side by side first; tune: then even out their lengths. progress: while no setup finishes,
    say how they are getting on every this many seconds (None: never)."""
    t = time.time()
    laid = []
    if pairs:
        board_json, laid = lay_pairs(board_json, log)
    if minutes == "default":
        minutes = DEFAULT_MINUTES
    until = t + 60.0 * minutes if minutes else None
    # when a setup routes everything, the others may take three times the search steps
    # it took (the same on any machine), and at least 20 s more
    fd, stop = tempfile.mkstemp(prefix="trouting-stop-")
    os.write(fd, struct.pack("<dd", 0.0, 0.0) + SLOT.pack(-1, 0, 0, -1) * max(1, tries))
    os.close(fd)
    _init_route(board_json, png_dir, until)
    log("board read: %d x %d cells x %d layers, %d nets to join (%.1fs)"
        % (_BOARD.W, _BOARD.H, _BOARD.L, sum(1 for ts in _BOARD.terminals.values() if len(ts) > 1), time.time() - t))
    if _BOARD.fanout_via:
        sizes = sorted({v for _, v in _BOARD.fanout_via.values()})
        log("  %d nets on fine-pitch pins take the board's smaller via size (%s)"
            % (len(_BOARD.fanout_via), ", ".join("%g/%g mm" % s for s in sizes)))
    R = _BOARD.rules
    if R:
        log("  custom rules: %d read from the .kicad_dru" % len(R.rules))
    for note in _BOARD.rule_notes:
        log("  " + note)
    if _BOARD.only is not None:
        names = sorted(_BOARD.net_names[n] for n in _BOARD.only)
        log("  routing only %d net%s: %s; the other nets stay as they are"
            % (len(names), "" if len(names) == 1 else "s",
               ", ".join(names[:12]) + (", ..." if len(names) > 12 else "")))
    if R and R.unknown_rules:
        log("  rules whose condition Trouting can't evaluate, taken as applying where that is stricter: "
            + ", ".join(sorted(R.unknown_rules)))
    setups = portfolio(tries, plane_cost)
    from .parallel import pmap
    results, stopped, least, not_before = [], 0, None, 0.0
    n_jobs = fit_jobs(jobs, len(setups), log)
    _init_route(board_json, png_dir, until, stop)
    try:
        # forked workers share the board read above; spawned ones read it again
        t_route, finished = time.time(), set()

        def tick():
            with open(stop, "rb") as fh:
                raw = fh.read()
            slots = [SLOT.unpack_from(raw, 16 + SLOT.size * i) for i in range(len(setups))
                     if i not in finished and len(raw) >= 16 + SLOT.size * (i + 1)]
            log(status_line([x for x in slots if x[0] >= 0], len(finished), len(setups), time.time() - t_route))

        for res in pmap(_route_slot, list(enumerate(setups)), n_jobs, init=_init_route,
                        initargs=(board_json, png_dir, until, stop), tick=tick if progress else None,
                        every=progress or 10.0):
            finished.add(setups.index(res["setup"]))
            if res.get("stopped"):
                stopped += 1
                continue
            log("  setup via %4.1f, plane %.1f: %2d unrouted, %3d vias, %6.0f mm  (%d rounds, %.0fs%s)"
                % (res["setup"] + (res["unrouted"], res["vias"], res["length"], res["rounds"], res["secs"],
                                   ", out of time" if res["out_of_time"] else
                                   ", no calmer round" if res.get("stalled") else "")))
            results.append(res)
            # a setup routed everything: the others may take three times the search steps
            # of the leanest full route, to do it with fewer vias. Counted in steps, not
            # seconds, so which setups finish is the same on a faster machine. (Measured
            # on the whole test set: three times loses no via against no cut at all, and
            # saves the setups that would run for hours and not finish.)
            if res["unrouted"] == 0 and (least is None or res["work"] < least):
                least = res["work"]
                not_before = not_before or time.time() + 20.0
                with open(stop, "r+b") as fh:
                    fh.write(struct.pack("<dd", 3.0 * least, not_before))
    finally:
        _init_route(board_json, png_dir, until)
        try:
            os.remove(stop)
        except OSError:
            pass
    if stopped:
        log("  (stopped %d setups: a full route is in, and they had three times its search steps)" % stopped)
    results.sort(key=lambda r: (r["unrouted"], r["vias"], r["length"]))
    best = results[0]
    from .padvias import added_vias
    extra = added_vias(_BOARD.d)        # --pad-vias: copper already there to the router, new to the board
    if extra:
        best["out"]["vias"] = extra + best["out"]["vias"]
    if laid and tune:
        from .tune import match
        lines = match(best["out"], laid, _BOARD)
        if lines:
            log("differential pairs, lengths evened out:")
            for line in lines:
                log("  " + line)
    if laid:
        from .pairs import report
        log("differential pairs as routed:")
        for line in report(best["out"], laid):
            log("  " + line)
    return best


def main(argv=None):
    keep_awake(os.getpid())
    head, _, rest = __doc__.partition("\n\n")
    ap = argparse.ArgumentParser(prog="trouting", description="Trouting: " + head.split(": ", 1)[1], epilog=rest,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("board", help="the .kicad_pcb to route (its .kicad_pro and .kicad_dru are read from beside it)")
    ap.add_argument("-o", "--output", metavar="FILE",
                    help="write the routed board here instead of over BOARD (routing in place keeps a .trouting-bak)")
    ap.add_argument("--keep-tracks", action="store_true",
                    help="keep the tracks and vias already on the board and route only what is missing "
                         "(by default only locked tracks are kept)")
    ap.add_argument("--nets", metavar="NETS",
                    help="route only these nets, comma-separated, with * and ? as wildcards; a name "
                         "matches with or without its sheet path, class:NAME takes a net class "
                         "(\"USB_D*,/CLK,class:Power\"). The other nets' tracks stay as they are")
    ap.add_argument("--no-pairs", action="store_true",
                    help="route differential pairs (USB_D+/USB_D-, LVDS_P0/LVDS_N0, USB_DP/USB_DM) as two "
                         "nets like any other, instead of side by side at their net class's pair width and gap")
    ap.add_argument("--tries", type=int, default=len(SETUPS), metavar="N",
                    help="router setups to try, best result kept (1-%d, default %%(default)s)" % len(SETUPS))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4, metavar="N",
                    help="setups to run at the same time (default: one per core, %(default)s here)")
    ap.add_argument("--max-minutes", type=float, metavar="M",
                    help="time the routing gets, all setups together: when it's up, each setup "
                         "keeps its best try (default: no limit)")
    ap.add_argument("--plane-cost", type=float, metavar="C",
                    help="what a track on a plane layer costs, against 1 on a signal layer, in every "
                         "setup (default: 1.0 to 2.5, by setup). A high cost such as 1000 keeps "
                         "the planes whole: a net goes there only when it has no other way")
    ap.add_argument("--plane-layers", metavar="L1,L2",
                    help="the plane layers, by name, for --plane-cost and the setups' plane costs "
                         "(default: for each net poured over a quarter of the board, the lowest "
                         "layer where its pour is near its biggest). Empty: no plane layers")
    ap.add_argument("--pad-vias", action="store_true",
                    help="put a grid of vias in each large SMD pad (2 mm^2 or more) whose net is poured on another "
                         "layer, such as a QFN's exposed ground pad over a ground plane, where they keep clearance. "
                         "Solder can run down an open via in a pad: have them filled or tented if that matters")
    ap.add_argument("--suggest-minutes", type=float, default=15.0, metavar="M",
                    help="the most time the search for parts to move may take (each move is checked by routing "
                         "the board again; skipped when that can't fit; default %(default)g)")
    ap.add_argument("--no-suggest", action="store_true",
                    help="if the board doesn't route fully, don't look for parts to move or rotate")
    ap.add_argument("--png", metavar="FILE",
                    help="also draw the routed board to this PNG: front tracks red, back blue, vias white")
    a = ap.parse_args(argv)
    if a.plane_cost is not None and a.plane_cost < 1:
        ap.error("--plane-cost is at least 1, what a track on a signal layer costs")
    log = lambda m: print(m, flush=True)

    src = os.path.abspath(a.board)
    if not os.path.exists(src):
        sys.exit("trouting: no such board: " + a.board)
    out = os.path.abspath(a.output) if a.output else src
    py, work, cli = kicad()
    t0 = time.time()
    try:
        w_src = os.path.join(work, "in.kicad_pcb")
        shutil.copy(src, w_src)
        for ext in (".kicad_pro", ".kicad_dru"):        # rules and net classes live here
            side = os.path.splitext(src)[0] + ext
            if os.path.exists(side):
                shutil.copy(side, os.path.join(work, "in" + ext))
        rip = [] if a.keep_tracks else ["--rip-up"]
        if a.nets is not None:
            rip.append("--nets=" + a.nets)          # the KiCad side picks them, for dump and apply alike
        j = os.path.join(work, "board.json")
        log("reading %s" % os.path.basename(src))
        for l in run_kicad(py, ["dump", w_src, j] + rip, cli=cli):
            log("  " + l)
        if a.nets is not None:
            with open(j, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("nets_unmatched") or not d.get("route_nets"):
                sys.exit("trouting: --nets: no net on this board matches %s"
                         % ", ".join(d.get("nets_unmatched") or [a.nets]))
        if a.plane_layers is not None:
            try:
                set_plane_layers(j, a.plane_layers, log)
            except ValueError as e:
                sys.exit("trouting: --plane-layers: %s" % e)
        if a.pad_vias:
            from .padvias import add_pad_vias
            add_pad_vias(j, log)
        before, before_unc = drc(cli, w_src, work, "before")

        best = route_portfolio(j, a.tries, a.jobs, log, work if a.png else None,
                               "default" if a.max_minutes is None else a.max_minutes, a.plane_cost,
                               pairs=not a.no_pairs)
        routes = os.path.join(work, "routes.json")
        with open(routes, "w", encoding="utf-8") as fh:
            json.dump(best["out"], fh)
        w_out = os.path.join(work, "out.kicad_pcb")
        log("best: via cost %.1f, plane cost %.1f" % best["setup"])
        tp = best["out"].get("tight_pins")
        if tp:
            log("  pads no track can leave with the usual margin: exact distances at %s%s%s" % (
                ", ".join(tp["exact"]) or "-", "; off the grid: " + ", ".join(tp["off_grid"]) if tp["off_grid"] else "",
                "; no way out even so: " + ", ".join(tp["stuck"]) if tp["stuck"] else ""))
        for l in run_kicad(py, ["apply", w_src, routes, w_out] + rip, cli=cli):
            log("  " + l)
        for ext in (".kicad_pro", ".kicad_dru"):        # the DRC after: by the board's own rules too
            side, dst = os.path.join(work, "in" + ext), os.path.join(work, "out" + ext)
            if os.path.exists(side) and not os.path.exists(dst):
                shutil.copy(side, dst)
        after, after_unc = drc(cli, w_out, work, "after")

        if out == src:
            bak = src + ".trouting-bak"
            shutil.copy(src, bak)
            log("backup: %s" % bak)
        shutil.copy(w_out, out)
        log("wrote %s  (%.0fs)" % (out, time.time() - t0))
        if a.png and best.get("png"):
            shutil.copy(best["png"], a.png)
            log("drew %s" % a.png)

        # a board that didn't route: which part to move or rotate (each checked by routing)
        sugg = None
        if best["out"]["unrouted"] and not a.no_suggest:
            from .suggest import suggest, suggest_budget
            log("\nlooking for parts to move or rotate:")
            jobs = fit_jobs(a.jobs, a.jobs, log)
            budget = suggest_budget(best["secs"], jobs, a.suggest_minutes)
            if budget is None:
                log("  skipped: each move would be checked by routing the board again, %.0f minutes each, %d at a "
                    "time (--suggest-minutes M to give it more than %g minutes)" % (best["secs"] / 60, jobs, a.suggest_minutes))
            else:
                planes = {_BOARD.net_names[n] for n in _BOARD.planes}
                sugg = suggest(_BOARD.d, planes, best["out"]["unrouted"], best["hot_all"], best["setup"],
                               jobs, log, res=_BOARD.res, budget=budget)

        # report
        u = best["out"]["unrouted"]
        if u:
            log("\nnot routed (%d):" % len(u))
            for x in u:
                log("  %-24s %s" % (x["net"], ", ".join(x.get("pads", [])) or "(crowded)"))
            if best["hot"]:
                log("  crowded at: " + "; ".join("(%.2f, %.2f)" % tuple(h) for h in best["hot"][:6]))
            if sugg:
                log("to make it route, move or rotate a part (each checked by routing the board with it):")
                for g in sugg[:5]:
                    left = "routes fully" if not g["unrouted"] else "%d left unrouted" % g["unrouted"]
                    log("  %-50s %s" % (g["text"], left))
            elif sugg is not None:
                log("no single move or rotation of a nearby part made it route better")
        else:
            log("\nall connections routed")
        # where wide nets had to narrow (a designer will want to know: current)
        neck = {}
        for t_ in best["out"]["tracks"]:
            r = _BOARD.d["nets"][t_["net"]]
            if t_["w"] < r["width"] - 1e-6:
                neck.setdefault((t_["net"], t_["w"], r["width"]), [0.0])[0] += math.dist(t_["a"], t_["b"])
        if neck:
            log("narrowed where the full width didn't fit:")
            for (net, w, full), (mm,) in sorted(neck.items(), key=lambda kv: -kv[1][0]):
                log("  %-24s %5.1f mm at %.3g mm (class width %.3g)" % (net, mm, w, full))
        if after is not None:
            log("KiCad DRC: %s unconnected pads (was %s)" % (after_unc, before_unc))
            skip = ("silk", "lib_footprint", "text_", "unconnected_items")
            new = {k: v - (before or {}).get(k, 0) for k, v in after.items()
                   if v > (before or {}).get(k, 0) and not k.startswith(skip)}
            for k, v in sorted(new.items()):
                log("  new: %d x %s" % (v, k))
            if not new:
                log("  no new violations")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
