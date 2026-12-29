"""Route a dumped board (JSON from trouting_kicad.dump) and write the result as
JSON: what the KiCad plugin runs, in a process of its own.

    python3 -m trouting.job board.json result.json [--tries N] [--jobs N] [--no-suggest]
                                                   [--plane-cost C] [--plane-layers L1,L2] [--pad-vias]

Progress goes to stdout, a line at a time. result.json holds the routes
({"tracks", "vias", "unrouted"}) and, when not everything routed, the checked
placement suggestions.
"""
import argparse
import json
import os
import sys
import time

from . import cli


def watch_parent(pid):
    """Exit when process pid is gone: the plugin passes KiCad's own, so when KiCad exits,
    crashed or not, the routing stops instead of running on for nobody. The workers
    watch this process in turn (parallel._watch_parent), so they stop too. (Not by
    reading a pipe from KiCad: on Windows a thread blocked reading one stalls the rest
    of the process.)"""
    import threading
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        h = k32.OpenProcess(0x00100000, False, pid)        # SYNCHRONIZE
        if not h:
            return
        gone = lambda: k32.WaitForSingleObject(h, 0) == 0  # WAIT_OBJECT_0: it has exited
    else:
        gone = lambda: os.getppid() != pid                 # orphans get a new parent

    def watch():
        while not gone():
            time.sleep(1.0)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trouting.job")
    ap.add_argument("board_json")
    ap.add_argument("result_json")
    ap.add_argument("--tries", type=int, default=len(cli.SETUPS))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-suggest", action="store_true")
    ap.add_argument("--no-pairs", action="store_true", help="as trouting's --no-pairs")
    ap.add_argument("--plane-cost", type=float, metavar="C", help="as trouting's --plane-cost")
    ap.add_argument("--plane-layers", metavar="L1,L2", help="as trouting's --plane-layers")
    ap.add_argument("--pad-vias", action="store_true", help="as trouting's --pad-vias")
    ap.add_argument("--parent-pid", type=int, metavar="PID",
                    help="stop when this process (KiCad) is gone")
    a = ap.parse_args(argv)
    if a.plane_cost is not None and a.plane_cost < 1:
        ap.error("--plane-cost is at least 1, what a track on a signal layer costs")
    if a.parent_pid:
        watch_parent(a.parent_pid)
    log = lambda m: print(m, flush=True)

    t0 = time.time()
    if a.pad_vias:
        from .padvias import add_pad_vias
        add_pad_vias(a.board_json, log)
    if a.plane_layers is not None:
        try:
            cli.set_plane_layers(a.board_json, a.plane_layers, log)
        except ValueError as e:
            sys.exit("Plane layers: %s" % e)
    best = cli.route_portfolio(a.board_json, a.tries, a.jobs, log, plane_cost=a.plane_cost, pairs=not a.no_pairs,
                               progress=5.0)          # (the plugins show the last line: often)
    b = cli._BOARD
    res = {"out": best["out"], "setup": best["setup"], "hot": best["hot"], "suggestions": []}
    log("best: %d unrouted, %d vias (%.0fs)" % (best["unrouted"], best["vias"], time.time() - t0))
    if best["out"]["unrouted"] and not a.no_suggest:
        from .suggest import suggest, suggest_budget
        jobs = cli.fit_jobs(a.jobs, a.jobs, log)
        budget = suggest_budget(best["secs"], jobs)
        if budget is None:
            log("not looking for parts to move: each would be checked by routing the board again, "
                "%.0f minutes each, %d at a time" % (best["secs"] / 60, jobs))
            sugg = []
        else:
            log("looking for parts to move or rotate")
            planes = {b.net_names[n] for n in b.planes}
            sugg = suggest(b.d, planes, best["out"]["unrouted"], best["hot_all"], best["setup"],
                           jobs, log, res=b.res, budget=budget)
        res["suggestions"] = [{"text": g["text"], "unrouted": g["unrouted"], "vias": g["vias"],
                               "ref": g["move"][1], "rot": g["move"][2], "dx": g["move"][3], "dy": g["move"][4]}
                              for g in sugg[:6]]
    with open(a.result_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    log("done (%.0fs)" % (time.time() - t0))


if __name__ == "__main__":
    main()
