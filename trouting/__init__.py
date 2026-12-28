"""Trouting: an autorouter for KiCad boards."""
__version__ = "0.5.3"


def keep_awake(pid):
    """macOS: no idle sleep while process `pid` runs (a route takes minutes; the
    screen may still turn off). Elsewhere, and without caffeinate, nothing."""
    import shutil
    import subprocess
    import sys
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(pid)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def save_log(board_file, lines):
    """The plugins' run log, written next to the board as trouting.log (a board not
    saved yet: in the temporary folder), for a look later or to send along with a
    question. The file's path, or None if it can't be written."""
    import os
    import tempfile
    folder = os.path.dirname(board_file) if board_file else ""
    for d in ([folder] if folder else []) + [tempfile.gettempdir()]:
        path = os.path.join(d, "trouting.log")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            return path
        except OSError:
            continue
    return None
