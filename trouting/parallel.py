"""Run a function over items in worker processes, results as they come.

Two ways, one interface:
- fork (Linux): Python's multiprocessing pool needs POSIX semaphores, which
  KiCad's snap (where the plugin runs) doesn't allow. This needs only fork and
  pipes: each worker gets the parent's memory (the board, built once) and sends
  its result back, pickled, through a pipe.
- spawn (Windows, which has no fork; macOS, where forking a process that has
  loaded Apple's frameworks, as numpy does, can crash the child): a
  multiprocessing pool. Each worker starts a fresh Python, so it runs
  init(*initargs) itself to build what it needs.

TROUTING_SPAWN=1 uses spawn where fork exists too (to test that path).
"""
import os
import pickle
import sys
import time
import traceback


class Timeout(Exception):
    """The deadline passed; .left = how many items were still running or waiting."""

    def __init__(self, left):
        super().__init__("%d left" % left)
        self.left = left


def _watch_parent(alive):
    """In a worker: exit when the process that started it is gone (killed, or
    timed out), instead of routing on for nobody."""
    import threading

    def watch():
        while alive():
            time.sleep(1.0)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _spawn_init(init, initargs):
    import multiprocessing as mp
    parent = mp.parent_process()
    if parent is not None:
        _watch_parent(parent.is_alive)
    if init:
        init(*initargs)


def free_memory():
    """Bytes of RAM free for new work without swapping (what the system could hand
    out now), or None when it can't be told."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform == "darwin":
            import re
            import subprocess
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
            page = int(re.search(r"page size of (\d+)", out).group(1))
            pages = sum(int(m.group(1)) for k in ("Pages free", "Pages inactive", "Pages speculative")
                        for m in [re.search(k + r":\s+(\d+)", out)] if m)
            return pages * page
        elif os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys
    except Exception:
        pass
    return None


def fit_jobs(jobs, each):
    """How many workers needing `each` bytes apiece to run at once: at most jobs, and
    no more than fit in 70% of the free RAM (at least 1), so routing never pushes
    the machine into swap. Returns (workers, free bytes or None)."""
    free = free_memory()
    if not free or each <= 0:
        return max(1, jobs), free
    return max(1, min(jobs, int(0.7 * free // each))), free


def use_fork():
    return hasattr(os, "fork") and sys.platform != "darwin" and not os.environ.get("TROUTING_SPAWN")


def pmap(fn, items, jobs, deadline=lambda: None, init=None, initargs=(), tick=None, every=10.0):
    """Yield fn(item) for each item, in the order they finish, at most `jobs` at
    once. init(*initargs) prepares the workers (sets the globals fn reads); fn,
    init and the items must be picklable (module-level functions) for spawn.
    deadline() is asked again and again: a time.time() after which the workers
    still running are stopped (raises Timeout), or None. tick(): called every
    `every` seconds while none finishes (to say how they are getting on)."""
    if use_fork():
        if init:
            init(*initargs)
        return _pmap_fork(fn, items, jobs, deadline, tick, every)
    return _pmap_spawn(fn, items, jobs, deadline, init, initargs, tick, every)


def _wait(deadline, tick, every):
    """How long to wait for a result: (seconds or None for ever, True if that is the
    deadline's)."""
    dl = deadline()
    left = None if dl is None else max(0.0, dl - time.time())
    if tick is not None and (left is None or every < left):
        return every, False
    return left, True


def _pmap_fork(fn, items, jobs, deadline, tick=None, every=10.0):
    import select
    import signal
    pending = list(items)
    running = {}                                   # read fd -> [pid, chunks]
    try:
        while pending or running:
            while pending and len(running) < max(1, jobs):
                item = pending.pop(0)
                r, w = os.pipe()
                pid = os.fork()
                if pid == 0:                           # the worker
                    os.close(r)
                    ppid = os.getppid()
                    _watch_parent(lambda: os.getppid() == ppid)
                    try:
                        out = ("ok", fn(item))
                    except BaseException:
                        out = ("err", traceback.format_exc())
                    try:
                        data = pickle.dumps(out)
                        with os.fdopen(w, "wb") as fh:
                            fh.write(data)
                    finally:
                        os._exit(0)
                os.close(w)
                running[r] = [pid, []]
            wait, final = _wait(deadline, tick, every)
            ready, _, _ = select.select(list(running), [], [], wait)
            if not ready:
                if final:
                    raise Timeout(len(running) + len(pending))
                tick()
                continue
            for fd in ready:
                chunk = os.read(fd, 1 << 20)
                if chunk:
                    running[fd][1].append(chunk)
                    continue
                pid, chunks = running.pop(fd)
                os.close(fd)
                os.waitpid(pid, 0)
                status, val = pickle.loads(b"".join(chunks)) if chunks else ("err", "a worker died")
                if status == "err":
                    raise RuntimeError("worker failed:\n" + val)
                yield val
    finally:                                       # stopped early (deadline, error, caller gone)
        for fd, (pid, _) in running.items():
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except OSError:
                pass
            os.close(fd)


def _call(fn, item):
    try:
        return ("ok", fn(item))
    except BaseException:
        return ("err", traceback.format_exc())


def _pmap_spawn(fn, items, jobs, deadline, init, initargs, tick=None, every=10.0):
    import functools
    import multiprocessing as mp
    items = list(items)
    if not items:
        return
    n = max(1, min(jobs, len(items), 61))          # Windows waits on at most 63 handles
    pool = mp.get_context("spawn").Pool(n, initializer=_spawn_init, initargs=(init, initargs))
    try:
        it = pool.imap_unordered(functools.partial(_call, fn), items)
        for done in range(len(items)):
            while True:
                wait, final = _wait(deadline, tick, every)
                try:
                    status, val = it.next(wait)
                    break
                except mp.TimeoutError:
                    if final:
                        raise Timeout(len(items) - done)
                    tick()
            if status == "err":
                raise RuntimeError("worker failed:\n" + val)
            yield val
    finally:
        pool.terminate()                           # stops the workers still running
        pool.join()
