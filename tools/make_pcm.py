"""Build the KiCad Plugin and Content Manager packages:
dist/trouting-<version>-pcm.zip (KiCad 9 and 10: a SWIG plugin) and
dist/trouting-<version>-kicad11-pcm.zip (KiCad 11 on: an IPC API plugin).

    python3 tools/make_pcm.py [--cores DIR]
    python3 tools/make_pcm.py --mac-cores-to DIR      (on a Mac: only build its cores)

Install one in KiCad: Plugin and Content Manager > Install from File.
KiCad 11 takes no SWIG plugins, and the KiCad 11 package says it needs KiCad 10.99
(11's nightly) or later, so each KiCad picks its own from a listing that has
both. They need different version numbers there: --ipc-version.
The zip holds the plugin, the router, prebuilt cores (KiCad's own Python has no
C compiler to build one with), and the PCM metadata.
- Linux: built with gcc.
- Windows: cross-compiled with MinGW, x86_64-w64-mingw32-gcc if it is
  installed, else in a Debian container with Docker.
- macOS (arm64 and x86_64): built with clang when this runs on a Mac. Elsewhere
  they come from --cores DIR, the core-*-darwin-*.dylib files built on a Mac
  (the GitHub workflow does that). Without them the zip is for Linux and Windows.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from trouting import __version__  # noqa: E402

META = {
    "$schema": "https://go.kicad.org/pcm/schemas/v1",
    "name": "Trouting",
    "description": "Autorouter: routes every net at once, keeps differential pairs side by side, and suggests parts to move when a board won't route.",
    "description_full": (
        "Trouting (short for Tommy's routing) routes the open board from the PCB editor. It routes every "
        "net at once with negotiated congestion, stitches GND into its pour with short tracks and vias, "
        "uses the board's own net classes and rules, and puts the result in the open board (Ctrl+Z undoes it). "
        "It can route only the nets you select, runs differential pairs side by side at their net class's pair "
        "width and gap with their lengths evened out, can put vias in a QFN's ground pad, and shows how far it has got while it works. When a board can't be routed as placed, it suggests which part to move or rotate, each suggestion "
        "checked by routing the board with it.\n\nOn first use it installs numpy, scipy and shapely into its "
        "own folder with KiCad's pip (it asks first). %s."),
    "identifier": "com.github.tommyholt.trouting",
    "type": "plugin",
    "author": {"name": "Tommy Holt", "contact": {"web": "https://github.com/TommyHolt/trouting"}},
    "license": "MIT",
    "resources": {"homepage": "https://github.com/TommyHolt/trouting"},
    "tags": ["routing", "autorouter", "pcb"],
    # The SWIG plugin ends with KiCad 10: KiCad fills a missing patch number with 999, so "10.0" keeps
    # every 10.0.x and leaves out the 10.99 nightlies and KiCad 11, which have no SWIG
    "versions": [{"version": __version__, "status": "testing", "kicad_version": "9.0",
                  "kicad_version_max": "10.0", "platforms": []}],
}
FULL_IPC = (
    "Trouting (short for Tommy's routing) routes the open board from the PCB editor. It routes every "
    "net at once with negotiated congestion, stitches GND into its pour with short tracks and vias, "
    "uses the board's own net classes and rules, and puts the result in the open board (Ctrl+Z undoes it). "
    "It can route only the nets you select, runs differential pairs side by side at their net class's pair "
    "width and gap with their lengths evened out, can put vias in a QFN's ground pad, and shows how far it has got while it works. When a board can't be routed as placed, it suggests which part to move or rotate, each suggestion "
    "checked by routing the board with it.\n\nKiCad installs numpy, scipy, shapely and kicad-python into "
    "the plugin's own Python environment. %s.")


FLAGS = ["-O3", "-shared", "-Wall"]       # portable: no -march=native, it runs on other people's CPUs
MINGW_IMAGE = "trouting-mingw"
MINGW_DOCKERFILE = b"FROM debian:bookworm-slim\nRUN apt-get update && apt-get install -y gcc-mingw-w64-x86-64\n"


def build_linux(src, out):
    subprocess.check_call(["gcc"] + FLAGS + ["-fPIC", "-o", out, src, "-lm", "-ldl"])


def build_windows(src, out):
    cc = shutil.which("x86_64-w64-mingw32-gcc")
    if cc:
        subprocess.check_call([cc] + FLAGS + ["-static-libgcc", "-o", out, src])
        return
    if not shutil.which("docker"):
        sys.exit("make_pcm: need x86_64-w64-mingw32-gcc or docker to build the Windows core")
    if subprocess.run(["docker", "image", "inspect", MINGW_IMAGE], capture_output=True).returncode:
        subprocess.run(["docker", "build", "-q", "-t", MINGW_IMAGE, "-"], input=MINGW_DOCKERFILE, check=True)
    d = os.path.dirname(out)
    subprocess.check_call(["docker", "run", "--rm", "--user", "%d:%d" % (os.getuid(), os.getgid()),
                           "-v", "%s:/src:ro" % os.path.dirname(src), "-v", "%s:/out" % d, MINGW_IMAGE,
                           "x86_64-w64-mingw32-gcc"] + FLAGS + ["-static-libgcc", "-o", "/out/" + os.path.basename(out),
                                                                "/src/core.c"])


def build_mac(src, out, arch):
    subprocess.check_call(["clang"] + FLAGS + ["-fPIC", "-arch", arch, "-mmacosx-version-min=11.0",
                                               "-o", out, src])


PLATFORMS = {"linux": "Linux", "windows": "Windows", "macos": "macOS"}


def main():
    ap = argparse.ArgumentParser(description="build the KiCad PCM zip")
    ap.add_argument("--cores", help="folder with prebuilt macOS cores (core-<hash>-darwin-<arch>.dylib)")
    ap.add_argument("--mac-cores-to", metavar="DIR", help="on a Mac: build just its cores, into DIR")
    ap.add_argument("--ipc-version", default=__version__,
                    help="the KiCad 11 package's version number (default: %(default)s)")
    a = ap.parse_args()
    src = os.path.join(ROOT, "trouting", "core.c")
    data = b"".join(open(os.path.join(ROOT, "trouting", f), "rb").read() for f in ("core.c", "gpu.h"))
    h = hashlib.sha1(data.replace(b"\r\n", b"\n")).hexdigest()[:12]      # as trouting/core.py names it
    if a.mac_cores_to:
        os.makedirs(a.mac_cores_to, exist_ok=True)
        for arch in ("arm64", "x86_64"):
            build_mac(src, os.path.join(a.mac_cores_to, "core-%s-darwin-%s.dylib" % (h, arch)), arch)
        print("built the macOS cores into", a.mac_cores_to)
        return
    pre_dir = os.path.join(ROOT, "trouting", "prebuilt")
    os.makedirs(pre_dir, exist_ok=True)
    # named as trouting/core.py looks for them: core-<hash>-<sys.platform>-<machine><ext>
    cores = [os.path.join(pre_dir, "core-%s-linux-x86_64.so" % h), os.path.join(pre_dir, "core-%s-win32-amd64.dll" % h)]
    build_linux(src, cores[0])
    build_windows(src, cores[1])
    platforms = ["linux", "windows"]
    mac = [os.path.join(pre_dir, "core-%s-darwin-%s.dylib" % (h, arch)) for arch in ("arm64", "x86_64")]
    if sys.platform == "darwin":
        for c, arch in zip(mac, ("arm64", "x86_64")):
            build_mac(src, c, arch)
    elif a.cores:
        for c in mac:
            got = os.path.join(a.cores, os.path.basename(c))
            if not os.path.exists(got):     # built from another core.c/gpu.h, or not at all
                sys.exit("make_pcm: no %s in %s (in there: %s)" % (os.path.basename(c), a.cores,
                         ", ".join(os.path.basename(f) for f in glob.glob(os.path.join(a.cores, "*"))) or "nothing"))
            shutil.copy(got, c)
    if all(os.path.exists(c) for c in mac):
        cores += mac
        platforms.append("macos")
    meta = json.loads(json.dumps(META))
    meta["versions"][0]["platforms"] = platforms
    names = [PLATFORMS[p] for p in platforms]
    names = ", ".join(names[:-1]) + " and " + names[-1]
    meta["description_full"] %= names

    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    out = os.path.join(ROOT, "dist", "trouting-%s-pcm.zip" % __version__)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata.json", json.dumps(meta, indent=2))
        z.write(os.path.join(ROOT, "plugin", "icon-64.png"), "resources/icon.png")
        for f in ("__init__.py", "trouting_plugin.py", "trouting_wheels.py", "icon.png"):
            z.write(os.path.join(ROOT, "plugin", f), "plugins/" + f)
        z.write(os.path.join(ROOT, "trouting_kicad.py"), "plugins/trouting_kicad.py")
        for f in sorted(os.listdir(os.path.join(ROOT, "trouting"))):
            if f.endswith((".py", ".c", ".h", ".cl")):
                z.write(os.path.join(ROOT, "trouting", f), "plugins/trouting/" + f)
        for c in cores:
            z.write(c, "plugins/trouting/prebuilt/" + os.path.basename(c))
    print("wrote %s (%d kB), cores for %s" % (out, os.path.getsize(out) // 1024, names))

    # KiCad 11 on: the IPC plugin (KiCad makes its Python environment from requirements.txt)
    meta = json.loads(json.dumps(META))
    meta["description_full"] = FULL_IPC % names
    meta["versions"][0].update(version=a.ipc_version, kicad_version="10.99", runtime="ipc", platforms=platforms)
    del meta["versions"][0]["kicad_version_max"]
    out = os.path.join(ROOT, "dist", "trouting-%s-kicad11-pcm.zip" % a.ipc_version)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata.json", json.dumps(meta, indent=2))
        z.write(os.path.join(ROOT, "plugin", "icon-64.png"), "resources/icon.png")
        for f in ("plugin.json", "requirements.txt", "trouting_action.py", "icon-24.png", "icon-48.png"):
            z.write(os.path.join(ROOT, "plugin_ipc", f), "plugins/" + f)
        z.write(os.path.join(ROOT, "trouting_kicad_ipc.py"), "plugins/trouting_kicad_ipc.py")
        for f in sorted(os.listdir(os.path.join(ROOT, "trouting"))):
            if f.endswith((".py", ".c", ".h", ".cl")):
                z.write(os.path.join(ROOT, "trouting", f), "plugins/trouting/" + f)
        for c in cores:
            z.write(c, "plugins/trouting/prebuilt/" + os.path.basename(c))
    print("wrote %s (%d kB), cores for %s" % (out, os.path.getsize(out) // 1024, names))


if __name__ == "__main__":
    main()
