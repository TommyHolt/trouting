"""Trouting as a KiCad 11 plugin (IPC API): route the board open in the PCB editor.

KiCad runs this in a Python environment of the plugin's own, with the packages
in requirements.txt. It reads the board through KiCad's API, routes it in a
process of its own (so it can be cancelled), and puts the routes into the open
board as one step: Ctrl+Z takes them out again. Its windows are tkinter; where
a Python has no tkinter it routes with the usual settings and says so in KiCad's
messages.
"""
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.realpath(__file__))
# packaged: trouting/ sits beside this file; from a checkout: one folder up
ROOT = HERE if os.path.isdir(os.path.join(HERE, "trouting")) else os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import trouting  # noqa: E402
import trouting_kicad_ipc as tk_ipc  # noqa: E402

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}       # CREATE_NO_WINDOW
TITLE = "Trouting"


def log(msg):
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass


# ---- the router, in a process of its own ----
class Child:
    def __init__(self, cmd):
        kw = {"start_new_session": True} if os.name == "posix" else \
             {"creationflags": NO_WINDOW["creationflags"] | subprocess.CREATE_NEW_PROCESS_GROUP}
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH", "")) if p),
                   PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
        trouting.keep_awake(self.p.pid)            # macOS: don't idle-sleep mid-route
        self.q = queue.Queue()
        self.lines = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))

    def new_lines(self):
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                break
        self.lines += out
        return out

    def stop(self):
        try:
            if os.name == "posix":
                os.killpg(self.p.pid, signal.SIGTERM)     # the router's worker processes too
            else:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.p.pid)], capture_output=True, **NO_WINDOW)
                self.p.kill()
        except Exception:
            pass


def start_router(board_json, result_json, tries, suggest, plane_cost=None, plane_layers=None, pairs=True,
                 pad_vias=False):
    cmd = [sys.executable, "-u", "-m", "trouting.job", board_json, result_json, "--tries", str(tries),
           "--jobs", os.environ.get("TROUTING_JOBS") or str(os.cpu_count() or 4),
           "--parent-pid", str(os.getpid())]
    if not suggest:
        cmd.append("--no-suggest")
    if not pairs:
        cmd.append("--no-pairs")
    if pad_vias:
        cmd.append("--pad-vias")
    if plane_cost is not None:
        cmd += ["--plane-cost", str(plane_cost)]
    if plane_layers is not None:
        cmd += ["--plane-layers", plane_layers]
    return Child(cmd)


def summary(res):
    out = res["out"]
    u = out["unrouted"]
    if not u:
        return "All connections routed: %d tracks, %d vias." % (len(out["tracks"]), len(out["vias"]))
    lines = ["%d connection%s not routed:" % (len(u), "s" if len(u) > 1 else "")]
    for x in u[:12]:
        lines.append("    %s  %s" % (x["net"], ", ".join(x.get("pads", []))))
    if len(u) > 12:
        lines.append("    ...")
    return "\n".join(lines)


def move_part(board, s):
    """Make a suggested move: turn the footprint about its origin, then shift it."""
    from kipy.geometry import Angle, Vector2
    for fp in board.get_footprints():
        if fp.reference_field.text.value == s["ref"]:
            if s["rot"]:
                fp.orientation = Angle.from_degrees(fp.orientation.degrees + s["rot"])
            if s["dx"] or s["dy"]:
                fp.position = Vector2.from_xy(fp.position.x + round(s["dx"] * 1e6), fp.position.y + round(s["dy"] * 1e6))
            board.update_items([fp])
            return True
    return False


def copper_layer_names(board):
    """The board's copper layers by name, as the dump names them."""
    return [board.get_layer_name(l) for l in board.get_enabled_layers() if tk_ipc.is_copper_layer(l)]


# ---- the windows ----
class UI:
    """tkinter windows: the options, the progress (with Cancel), the result."""

    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title(TITLE)

    def _window(self):
        w = self.tk.Toplevel(self.root)
        w.title(TITLE)
        w.resizable(False, False)
        w.attributes("-topmost", True)
        f = self.ttk.Frame(w, padding=14)
        f.pack(fill="both", expand=True)
        return w, f

    def _run(self, w):
        w.update_idletasks()
        sw, sh = w.winfo_screenwidth(), w.winfo_screenheight()
        w.geometry("+%d+%d" % ((sw - w.winfo_reqwidth()) // 2, (sh - w.winfo_reqheight()) // 3))
        w.lift()
        w.focus_force()
        w.protocol("WM_DELETE_WINDOW", lambda: self._close(w, None))
        self._result = None
        self.root.wait_window(w)
        return self._result

    def _close(self, w, result):
        self._result = result
        w.destroy()

    def options(self, board_layers, selection=(), left=(), pairs=()):
        tk, ttk = self.tk, self.ttk
        w, f = self._window()
        ttk.Label(f, text="Routes every net of the board. Unlocked tracks and vias are replaced;\n"
                          "locked ones stay. Ctrl+Z undoes it all.").pack(anchor="w", pady=(0, 10))
        # something selected in the editor: route only its nets, the rest stays as it is
        only = tk.BooleanVar(value=bool(selection))
        if selection:
            from trouting.nets import selection_label
            ttk.Checkbutton(f, text=selection_label(selection, left), variable=only).pack(anchor="w", pady=(0, 4))
        # differential pairs on the board: side by side, unless unticked
        side = tk.BooleanVar(value=True)
        if pairs:
            from trouting.nets import pairs_label
            ttk.Checkbutton(f, text=pairs_label(pairs), variable=side).pack(anchor="w", pady=(0, 4))
        keep, sugg = tk.BooleanVar(value=False), tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Keep the tracks already on the board (route only what is missing)",
                        variable=keep).pack(anchor="w")
        ttk.Checkbutton(f, text="If it doesn't route fully, look for parts to move or rotate",
                        variable=sugg).pack(anchor="w", pady=(4, 4))
        from trouting.padvias import LABEL
        pv = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text=LABEL, variable=pv).pack(anchor="w", pady=(0, 8))
        row = ttk.Frame(f)
        row.pack(anchor="w")
        ttk.Label(row, text="Router setups to try (more: better result, longer):").pack(side="left")
        tries = tk.IntVar(value=12)
        ttk.Spinbox(row, from_=1, to=12, width=4, textvariable=tries).pack(side="left", padx=8)
        grid = ttk.Frame(f)
        grid.pack(anchor="w", pady=(8, 0))
        cost, layers = tk.StringVar(), tk.StringVar()
        ttk.Label(grid, text="Plane layer cost (1000 keeps tracks off the planes):").grid(row=0, column=0, sticky="w")
        ttk.Entry(grid, width=18, textvariable=cost).grid(row=0, column=1, padx=8, pady=2)
        ttk.Label(grid, text="Plane layers (such as In1.Cu,In2.Cu):").grid(row=1, column=0, sticky="w")
        ttk.Entry(grid, width=18, textvariable=layers).grid(row=1, column=1, padx=8, pady=2)
        ttk.Label(f, text="Empty: each setup's own cost, and the plane layers found from the pours.").pack(
            anchor="w", pady=(4, 0))
        btns = ttk.Frame(f)
        btns.pack(anchor="e", pady=(14, 0))

        def ok():
            try:
                n = max(1, min(12, int(tries.get())))
            except Exception:
                n = 12
            from trouting.cli import plane_options
            try:
                pc, pl = plane_options(cost.get(), layers.get(), board_layers)
            except ValueError as e:
                from tkinter import messagebox
                messagebox.showerror(TITLE, str(e), parent=w)
                return
            self._close(w, {"keep": keep.get(), "suggest": sugg.get(), "tries": n,
                            "plane_cost": pc, "plane_layers": pl,
                            "only": set(selection) if selection and only.get() else None,
                            "pairs": bool(side.get()), "pad_vias": bool(pv.get())})
        ttk.Button(btns, text="Cancel", command=lambda: self._close(w, None)).pack(side="right")
        ttk.Button(btns, text="Route", command=ok, default="active").pack(side="right", padx=8)
        w.bind("<Return>", lambda e: ok())
        w.bind("<Escape>", lambda e: self._close(w, None))
        return self._run(w)

    def progress(self, child):
        """Show the router's last line until it's done; True: it finished, False: cancelled."""
        ttk = self.ttk
        w, f = self._window()
        ttk.Label(f, text="Routing the board...").pack(anchor="w")
        bar = ttk.Progressbar(f, mode="indeterminate", length=420)
        bar.pack(fill="x", pady=8)
        bar.start(12)
        line = ttk.Label(f, text="", width=64)
        line.pack(anchor="w")
        clock = ttk.Label(f, text="")
        clock.pack(anchor="w", pady=(4, 0))
        t0 = time.time()

        def cancel():
            child.stop()
            self._close(w, False)
        ttk.Button(f, text="Cancel", command=cancel).pack(anchor="e", pady=(10, 0))

        def tick():
            for l in child.new_lines():
                if l.strip():
                    line.config(text=l.strip()[:80])
            clock.config(text="%d:%02d" % divmod(int(time.time() - t0), 60))
            if child.p.poll() is not None:
                child.new_lines()
                self._close(w, True)
                return
            w.after(150, tick)
        w.after(150, tick)
        w.protocol("WM_DELETE_WINDOW", cancel)
        r = self._run(w)
        return bool(r)

    def result(self, res):
        """The result; a suggestion picked to make and route again, or None."""
        tk, ttk = self.tk, self.ttk
        w, f = self._window()
        ttk.Label(f, text=summary(res), justify="left").pack(anchor="w")
        sugg = res.get("suggestions") or []
        lb = None
        if sugg:
            ttk.Label(f, text="To make it route, move or rotate a part "
                              "(each was checked by routing the board with it):").pack(anchor="w", pady=(10, 4))
            lb = tk.Listbox(f, height=min(6, len(sugg)), width=70, exportselection=False)
            for g in sugg:
                lb.insert("end", "%s:  %s" % (g["text"], "routes fully" if not g["unrouted"] else
                                              "%d left unrouted" % g["unrouted"]))
            lb.selection_set(0)
            lb.pack(fill="x")
        elif res["out"]["unrouted"]:
            ttk.Label(f, text="No single move or rotation of a nearby part made it route better.").pack(anchor="w", pady=(10, 0))
        ttk.Label(f, text="Run the DRC to check the result.").pack(anchor="w", pady=(10, 0))
        if res.get("log"):
            ttk.Label(f, text="The full log: " + res["log"]).pack(anchor="w", pady=(4, 0))
        btns = ttk.Frame(f)
        btns.pack(anchor="e", pady=(14, 0))
        ttk.Button(btns, text="Close", command=lambda: self._close(w, None)).pack(side="right")
        if sugg:
            def move():
                sel = lb.curselection()
                self._close(w, sugg[sel[0]] if sel else None)
            ttk.Button(btns, text="Make this move and route again", command=move).pack(side="right", padx=8)
        return self._run(w)

    def error(self, text):
        from tkinter import messagebox
        messagebox.showerror(TITLE, text, parent=self.root)

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass


def make_ui():
    if os.environ.get("TROUTING_NO_UI"):
        return None
    try:
        return UI()
    except Exception as e:        # no tkinter, or no display
        log("Trouting: no window (%s); routing with the usual settings" % (str(e).splitlines() or ["?"])[0])
        return None


# ---- the plugin ----
def route_once(k, board, ui, opts):
    """Dump, route (cancellable), apply. Returns (result, new items) or (None, None)."""
    work = tempfile.mkdtemp(prefix="trouting-")
    try:
        bj, rj = os.path.join(work, "board.json"), os.path.join(work, "result.json")
        tk_ipc.dump_board(k, board, bj, rip_up=not opts["keep"], only=opts.get("only"))
        ch = start_router(bj, rj, opts["tries"], opts["suggest"], opts.get("plane_cost"), opts.get("plane_layers"),
                          opts.get("pairs", True), opts.get("pad_vias", False))
        if ui:
            if not ui.progress(ch):
                ch.new_lines()
                trouting.save_log(tk_ipc._project_file(board), ch.lines + ["(cancelled)"])
                return None, None                  # cancelled
        else:
            while ch.p.poll() is None:
                for l in ch.new_lines():
                    log(l)
                time.sleep(0.3)
        ch.p.wait()
        ch.new_lines()
        saved = trouting.save_log(tk_ipc._project_file(board), ch.lines + ([] if ch.p.returncode == 0 else ["(stopped)"]))
        if ch.p.returncode != 0 or not os.path.exists(rj):
            text = "The router stopped with an error:\n\n" + "\n".join(ch.lines[-15:])
            if saved:
                text += "\n\nThe full log: " + saved
            ui.error(text) if ui else log(text)
            return None, None
        with open(rj, encoding="utf-8") as fh:
            res = json.load(fh)
        res["log"] = saved
        new = tk_ipc.apply_routes(board, res["out"], rip_up=not opts["keep"], message="Trouting",
                                  only=opts.get("only"))
        return res, new
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    from kipy import KiCad
    k = KiCad(client_name="trouting")
    board = k.get_board()
    ui = make_ui()
    try:
        from trouting.nets import pair_names
        opts = ui.options(copper_layer_names(board), *tk_ipc.selected_nets(board),
                          pair_names(tk_ipc.board_nets(board))) if ui else \
            {"keep": False, "suggest": False, "tries": 12}
        if not opts:
            return
        while True:
            res, new = route_once(k, board, ui, opts)
            if res is None:
                return
            if not ui:
                log(summary(res))
                return
            pick = ui.result(res)
            if pick is None:
                return
            # take out what this run put in, make the move, and route again
            try:
                if new:
                    board.remove_items(new)
            except Exception:
                pass
            move_part(board, pick)
    finally:
        if ui:
            ui.close()


if __name__ == "__main__":
    main()
