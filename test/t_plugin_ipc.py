"""The KiCad 11 plugin's routing without its windows, through KiCad's headless API server:

    python3 test/t_plugin_ipc.py BOARD.kicad_pcb OUT.kicad_pcb [--kicad-cli PATH]

Opens the board in `kicad-cli api-server`, routes it as the plugin would (the
routes go into the open board as one step); if it doesn't route fully, makes
the best suggested move (as "Make this move and route again" does), routes
again, and saves the result for KiCad's DRC. Needs the packages in
plugin_ipc/requirements.txt.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUG = os.environ.get("TROUTING_PLUGIN_DIR") or os.path.join(ROOT, "plugin_ipc")
sys.path[:0] = [PLUG, ROOT]
import trouting_action as ta  # noqa: E402
import trouting_kicad_ipc as tk_ipc  # noqa: E402

argv = sys.argv[1:]
cli = None
if "--kicad-cli" in argv:
    i = argv.index("--kicad-cli")
    cli = argv[i + 1]
    del argv[i:i + 2]
board_path, out = argv
cli = cli or tk_ipc.find_cli()
s = tk_ipc.Server(cli, board_path)
try:
    k, board = s.kicad, s.board
    print("KiCad", k.get_version(), flush=True)
    t = time.time()
    opts = {"keep": False, "suggest": True, "tries": 12}
    res, new = ta.route_once(k, board, None, opts)
    if res is None:
        print("FAILED")
        sys.exit(1)
    print(ta.summary(res), "(%.0fs)" % (time.time() - t), flush=True)
    for g in res["suggestions"]:
        print("  suggestion:", g["text"], g["unrouted"], "unrouted")
    if res["suggestions"]:
        pick = res["suggestions"][0]
        board.remove_items(new)
        if not ta.move_part(board, pick):
            print("FAILED: no footprint", pick["ref"])
            sys.exit(1)
        print("made the move: " + pick["text"], flush=True)
        res, new = ta.route_once(k, board, None, dict(opts, suggest=False))
        print(ta.summary(res), flush=True)
    for ext in (".kicad_pcb", ".kicad_pro", ".kicad_prl"):      # KiCad won't save over an old project
        f = os.path.splitext(os.path.abspath(out))[0] + ext
        if os.path.exists(f):
            os.remove(f)
    board.save_as(os.path.abspath(out), overwrite=True)
    print("saved", out, flush=True)
finally:
    s.close()
