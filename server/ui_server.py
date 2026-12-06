"""Web UI for modelator: http://127.0.0.1:8093/ (python ui_server.py [--port N] [--no-load] [--open]).

Serves server/ui/index.html and runs the engine server (serve.py) as a child process: Load starts it with the
settings from the Settings page, Unload ends it (which frees both GPUs' memory and the RAM it held). Chat and live
drafting changes go to the engine; its /v1 API stays usable by other clients. An engine already running on the
engine port (start-modelator.bat) is used as it is, and Unload stops it too.

Endpoints (local only; see server/httpguard.py):
  GET  /                       the page
  GET  /api/state              engine state, GPUs, engine status
  GET  /api/schema             every setting (server/settings.py), drafting modes, presets
  GET  /api/config             saved settings (modelator.json) and the resolved values
  POST /api/config             {"values": {...}}: save settings
  POST /api/load               {"settings": {...}} (optional overrides of the saved ones): start the engine
  POST /api/unload             stop it
  POST /api/live               {"drafts": k, "p_draft": p, "p_verify": v} or {"mode": m}: drafting while running
  GET  /api/stats              the engine's request stats + GPU / RAM samples of the last minutes
  GET  /api/setup              checks of the files, the engine build, GPUs, RAM and Python packages
  GET  /api/find?dir=PATH      model files and tokenizer folders under a folder (for the Setup page)
  GET  /api/tests              the test list, the current run and past results
  POST /api/tests/run          {"ids": [...], "unload": bool, "force": bool}
  POST /api/tests/stop
  /v1/..., POST /api/mode      passed to the engine
"""
import argparse, atexit, collections, ctypes, http.client, json, os, platform, re, struct, subprocess, sys, threading
import time
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as cfg  # noqa: E402
import test_runner as tests  # noqa: E402
from httpguard import local_request_ok  # noqa: E402

ROOT = cfg.ROOT
WORK = os.path.join(ROOT, ".work")
# GPU processes that are always there and do not matter
QUIET = re.compile(r"steam\.exe|EpicGamesLauncher|EOSOverlayRenderer|dwm\.exe|explorer\.exe", re.I)
WIN = os.name == "nt"


# ------------------------------------------------------------------ the engine process
class Engine:
    """the engine server process (serve.py), started here or found running on the engine port"""

    def __init__(self, port):
        self.port = port
        self.proc = None
        self.started = None
        self.values = None        # settings it was started with
        self.log = collections.deque(maxlen=400)
        self.lock = threading.Lock()
        self.exit_code = None
        self.loaded_s = None
        self.stopped_by_user = False

    def _reader(self, proc):
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.log.append(line)
                m = re.search(r"loaded in ([\d.]+) s", line)
                if m:
                    self.loaded_s = float(m.group(1))
        proc.wait()
        self.exit_code = proc.returncode

    def health(self):
        try:
            # short timeout: on Windows a connect to a closed port waits instead of failing at once
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=0.4)
            c.request("GET", "/health")
            ok = c.getresponse().status == 200
            c.close()
            return ok
        except OSError:
            return False

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def state(self):
        alive = self.alive()
        healthy = self.health()
        if alive:
            st = "ready" if healthy else "loading"
        elif healthy:
            st = "ready"  # started outside the UI
        elif self.proc is not None and self.exit_code not in (None, 0) and not self.stopped_by_user:
            st = "error"
        else:
            st = "stopped"
        return {"engine": st, "external": healthy and not alive, "pid": self.proc.pid if alive else None,
                "since_s": time.time() - self.started if (alive and self.started) else None, "port": self.port,
                "loaded_s": self.loaded_s, "exit_code": self.exit_code if not alive else None,
                "log": list(self.log)[-40:]}

    def load(self, values):
        with self.lock:
            if self.alive() or self.health():
                raise RuntimeError("the engine is already running")
            self.port = values["engine_port"]
            if self.health():
                raise RuntimeError(f"something already answers on port {self.port}")
            os.makedirs(WORK, exist_ok=True)
            sf = os.path.join(WORK, "engine_settings.json")
            with open(sf, "w", encoding="utf-8") as f:
                json.dump(values, f, indent=1)
            self.log.clear()
            self.exit_code = None
            self.loaded_s = None
            self.stopped_by_user = False
            cmd = [sys.executable, "-I", os.path.join(HERE, "serve.py"), "--settings-file", sf]
            self.log.append("starting the engine: " + ", ".join(f"{k}={values[k]}" for k in values
                                                               if values[k] != cfg.BY_KEY[k].default
                                                               and cfg.BY_KEY[k].group != "files"))
            env = dict(os.environ, **cfg.engine_env(values), PYTHONUNBUFFERED="1")
            self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env)
            self.started, self.values = time.time(), dict(values)
            threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def unload(self):
        with self.lock:
            pid = self.proc.pid if self.alive() else port_pid(self.port)
            if pid is None:
                return False
            self.stopped_by_user = True
            kill_tree(pid)
            if self.proc is not None:
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
            self.log.append("stopped (GPU memory and RAM released)")
            return True

    def request(self, method, path, body=None, timeout=5):
        """(status, parsed JSON or None) from the engine"""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, body=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"} if body is not None else {})
            r = c.getresponse()
            data = r.read()
            try:
                return r.status, json.loads(data)
            except ValueError:
                return r.status, None
        except OSError:
            return None, None
        finally:
            c.close()


def kill_tree(pid):
    if WIN:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), 9)
        except OSError:
            pass


def port_pid(port):
    """pid of the process listening on 127.0.0.1:port (netstat), or None"""
    if not WIN:
        return None
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for ln in out.splitlines():
        f = ln.split()
        if len(f) >= 5 and f[1].endswith(f":{port}") and f[3] == "LISTENING":
            return int(f[4])
    return None


# ------------------------------------------------------------------ processes, memory, GPUs
class _PE32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


def proc_tree(root):
    """root and its descendants (a venv's python.exe is a launcher: the engine runs in its child process)"""
    if not root or not WIN:
        return {root} if root else set()
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PE32)]
    snap = k32.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    parent = {}
    e = _PE32()
    e.dwSize = ctypes.sizeof(e)
    ok = k32.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        parent[e.th32ProcessID] = e.th32ParentProcessID
        ok = k32.Process32NextW(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    tree, grew = {root}, True
    while grew:
        add = {c for c, p in parent.items() if p in tree and c not in tree}
        tree |= add
        grew = bool(add)
    return tree


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
        [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                        "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


def procs_ram_mb(pids):
    """working set of these processes, MiB"""
    if not WIN or not pids:
        return None
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wintypes.HANDLE
    total = 0
    for pid in pids:
        h = k32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
        if not h:
            continue
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            total += pmc.WorkingSetSize
        k32.CloseHandle(h)
    return total / 2 ** 20


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + \
        [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                           "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def system_ram():
    if not WIN:
        return None
    ms = _MS()
    ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return {"total_mb": ms.ullTotalPhys / 2 ** 20, "free_mb": ms.ullAvailPhys / 2 ** 20}


_gpu_cache = {"t": 0.0, "v": [], "pids": None}


def gpus(engine_pids, max_age=1.0):
    """per GPU: name, memory, load, and the other programs using it"""
    if time.time() - _gpu_cache["t"] < max_age and _gpu_cache["pids"] == engine_pids:
        return _gpu_cache["v"]
    res = []
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        apps = [x.split(", ") for x in a.strip().splitlines() if x.strip()]
        for ln in q.strip().splitlines():
            i, uuid, name, used, tot, util = [x.strip() for x in ln.split(",")]
            others = []
            for ap in apps:
                if len(ap) < 3 or ap[0].strip() != uuid:
                    continue
                pname = os.path.basename(ap[2].strip())
                if QUIET.search(pname) or ap[1].strip() in {str(x) for x in engine_pids}:
                    continue
                others.append(f"{pname} (pid {ap[1].strip()})")
            res.append({"index": int(i), "name": name.replace("NVIDIA GeForce ", ""), "mem_used_mb": float(used),
                        "mem_total_mb": float(tot), "util": float(util), "others": sorted(set(others))})
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    _gpu_cache.update(t=time.time(), v=res, pids=engine_pids)
    return res


class Sampler:
    """GPU load / memory and engine RAM once a second while a page is open (the Stats page's timeline)"""

    def __init__(self, eng):
        self.eng = eng
        self.samples = collections.deque(maxlen=900)
        self.last_client = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def touch(self):
        self.last_client = time.time()

    def _loop(self):
        while True:
            time.sleep(1.0)
            if time.time() - self.last_client > 30:
                continue
            pid = self.eng.proc.pid if self.eng.alive() else None
            tree = proc_tree(pid) if pid else set()
            g = gpus(tree, max_age=0.5)
            self.samples.append({"t": time.time(), "gpus": [{"util": x["util"], "mem_mb": x["mem_used_mb"]} for x in g],
                                 "engine_ram_mb": procs_ram_mb(tree) if tree else None})


# ------------------------------------------------------------------ setup checks
def pe_exports(path):
    """exported names of a Windows DLL (read from the file; the DLL is not loaded)"""
    try:
        with open(path, "rb") as f:
            d = f.read()
        pe = struct.unpack_from("<I", d, 0x3C)[0]
        if d[pe:pe + 4] != b"PE\0\0":
            return []
        nsec, optsize = struct.unpack_from("<H", d, pe + 6)[0], struct.unpack_from("<H", d, pe + 20)[0]
        opt = pe + 24
        ddir = opt + (112 if struct.unpack_from("<H", d, opt)[0] == 0x20B else 96)
        exp_rva = struct.unpack_from("<I", d, ddir)[0]
        secs = opt + optsize

        def off(rva):
            for i in range(nsec):
                vsize, va, rawsize, rawptr = struct.unpack_from("<IIII", d, secs + 40 * i + 8)
                if va <= rva < va + max(vsize, rawsize):
                    return rva - va + rawptr
            raise ValueError("rva outside the sections")
        e = off(exp_rva)
        n, names = struct.unpack_from("<I", d, e + 24)[0], off(struct.unpack_from("<I", d, e + 32)[0])
        out = []
        for i in range(n):
            o = off(struct.unpack_from("<I", d, names + 4 * i)[0])
            out.append(d[o:d.index(b"\0", o)].decode("ascii", "replace"))
        return out
    except (OSError, ValueError, struct.error):
        return []


def file_info(p, gguf=False):
    p = cfg.abspath(p)
    if not p:
        return {"path": "", "ok": False, "problem": "not set"}
    if not os.path.exists(p):
        return {"path": p, "ok": False, "problem": "not found"}
    st = os.stat(p)
    info = {"path": p, "ok": True, "size_mb": st.st_size / 2 ** 20, "modified": st.st_mtime}
    if gguf:
        with open(p, "rb") as f:
            if f.read(4) != b"GGUF":
                info.update(ok=False, problem="not a GGUF file")
    return info


def setup_report(values):
    r = {"files": {}, "platform": platform.platform(), "python": sys.version.split()[0]}
    r["files"]["model"] = file_info(values["model"], gguf=True)
    r["files"]["ngram"] = file_info(values["ngram"], gguf=True)
    td = cfg.abspath(values["tokenizer"])
    miss = [f for f in ("tokenizer.json", "chat_template.jinja") if not td or not os.path.exists(os.path.join(td, f))]
    r["files"]["tokenizer"] = {"path": td, "ok": bool(td) and not miss,
                               "problem": ("not set" if not td else "missing " + ", ".join(miss)) if miss else None}
    dll = file_info(values["engine_dll"])
    if dll["ok"]:
        ex = set(pe_exports(dll["path"])) if WIN else set()
        dll["features"] = {"drafting_switch": "mdl_spec_set" in ex, "long_context_options": "mdl_create4" in ex,
                           "all_settings": "mdl_create_kv" in ex}
    r["files"]["engine_dll"] = dll
    r["files"]["engine_exe"] = file_info(values["engine_exe"])
    # GPUs
    gl = []
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        for ln in q.stdout.strip().splitlines():
            f = [x.strip() for x in ln.split(",")]
            if len(f) >= 6:
                gl.append({"index": int(f[0]), "name": f[1], "mem_total_mb": float(f[2]), "mem_used_mb": float(f[3]),
                           "driver": f[4], "compute_cap": f[5]})
        r["nvidia_smi"] = q.returncode == 0
    except (OSError, subprocess.TimeoutExpired, ValueError):
        r["nvidia_smi"] = False
    r["gpus"] = gl
    r["ram"] = system_ram()
    # Python packages the server needs
    pk = {}
    try:
        from importlib import metadata
        for name in ("tokenizers", "jinja2", "numpy"):
            try:
                pk[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pk[name] = None
    except ImportError:
        pass
    r["packages"] = pk
    # build tools (only needed to build the engine)
    cuda = os.environ.get("CUDA_PATH", "")
    r["build"] = {"cuda_path": cuda, "nvcc": bool(cuda and os.path.exists(os.path.join(cuda, "bin", "nvcc.exe"))),
                  "vswhere": os.path.exists(os.path.expandvars(
                      r"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe")) if WIN else False}
    # what the engine needs (two NVIDIA GPUs, sm_86 or newer as built; ~21 GB of weights over both; ~23 GB of RAM)
    checks = []
    checks.append(("Two NVIDIA GPUs", len(gl) >= 2,
                   f"{len(gl)} found" + ("" if len(gl) >= 2 else ": the engine needs two (dense weights and the first "
                                                                 "layers' experts on one, the rest on the other)")))
    vram = sum(g["mem_total_mb"] for g in gl[:2]) / 1024 if gl else 0
    checks.append(("About 22 GB of VRAM on the two GPUs", vram >= 21.5,
                   f"{vram:.1f} GB on GPUs 0 and 1 (weights ~19 GB plus caches)"))
    caps = [g["compute_cap"] for g in gl[:2]]
    built = {"8.6", "12.0"}
    checks.append(("GPU architecture the engine is built for", all(c in built for c in caps) if caps else False,
                   f"compute capability {', '.join(caps) or '?'}; build.bat targets 8.6 and 12.0 (add others in "
                   f"build.bat's ARCH line)"))
    ram = r["ram"]["total_mb"] / 1024 if r["ram"] else 0
    checks.append(("About 32 GB of RAM or more", ram >= 30, f"{ram:.0f} GB (the n-gram table alone is ~22 GB)"))
    checks.append(("Python packages", all(pk.get(n) for n in ("tokenizers", "jinja2")),
                   ", ".join(f"{k} {v or 'MISSING'}" for k, v in pk.items())))
    r["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
    return r


def find_files(root, max_depth=3, limit=300):
    """GGUF files and tokenizer folders under root"""
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(root):
        raise ValueError(f"not a folder: {root}")
    ggufs, toks, n = [], [], 0
    base = root.rstrip("\\/").count(os.sep)
    for d, subdirs, files in os.walk(root):
        if d.count(os.sep) - base >= max_depth:
            subdirs[:] = []
        subdirs[:] = [s for s in subdirs if not s.startswith(".") and s not in ("node_modules", "__pycache__")]
        fs = set(files)
        if "tokenizer.json" in fs:
            toks.append({"path": d, "template": "chat_template.jinja" in fs})
        for f in files:
            if f.lower().endswith((".gguf", ".gguf_file")):
                p = os.path.join(d, f)
                try:
                    ggufs.append({"path": p, "size_mb": os.path.getsize(p) / 2 ** 20})
                except OSError:
                    pass
        n += 1
        if n > 4000 or len(ggufs) > limit:
            break
    return {"root": root, "gguf": ggufs[:limit], "tokenizers": toks[:50]}


# ------------------------------------------------------------------ HTTP
def make_handler(eng, sampler, runner, ui_port):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _err(self, code, msg, **extra):
            self._json(code, dict({"error": {"message": msg}}, **extra))

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return self.rfile.read(n) if n else b""

        def _guard(self):
            bad = local_request_ok(self, ui_port)
            if bad:
                self._err(403, bad)
                return False
            return True

        def _engine_pids(self):
            """the engine server's processes and a running test's modelator.exe (not 'other programs')"""
            pid = eng.proc.pid if eng.alive() else (port_pid(eng.port) if eng.health() else None)
            pids = proc_tree(pid) if pid else set()
            tp = runner.proc
            if tp is not None and tp.poll() is None:
                pids.add(tp.pid)
            return pids

        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            p = u.path
            if p in ("/", "/index.html"):
                with open(os.path.join(HERE, "ui", "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if p == "/api/state":
                sampler.touch()
                st = eng.state()
                pids = self._engine_pids()
                st["gpus"] = gpus(pids)
                st["engine_ram_mb"] = procs_ram_mb(pids)
                st["ram"] = system_ram()
                st["status"] = eng.request("GET", "/api/status")[1] if st["engine"] == "ready" else None
                st["engine_values"] = (eng.request("GET", "/api/settings")[1] or {}).get("values") \
                    if st["engine"] == "ready" else None
                st["tests_running"] = runner.snapshot()["running"]
                return self._json(200, st)
            if p == "/api/schema":
                return self._json(200, {"groups": cfg.GROUPS, "settings": [s.schema() for s in cfg.SETTINGS],
                                        "modes": cfg.DRAFT_MODES, "presets": cfg.PRESETS,
                                        "config_path": cfg.CONFIG_PATH})
            if p == "/api/config":
                try:
                    saved, err = cfg.load_config(), None
                except (ValueError, OSError) as e:
                    saved, err = {}, str(e)
                return self._json(200, {"saved": saved, "values": dict(cfg.defaults(), **saved), "error": err,
                                        "path": cfg.CONFIG_PATH})
            if p == "/api/stats":
                sampler.touch()
                es = eng.request("GET", "/api/stats")[1] if eng.health() else None
                gl = gpus(self._engine_pids())
                return self._json(200, {"engine": es, "samples": list(sampler.samples),
                                        "gpu_names": [g["name"] for g in gl],
                                        "gpu_totals_mb": [g["mem_total_mb"] for g in gl]})
            if p == "/api/setup":
                try:
                    v = cfg.resolve()
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json(200, setup_report(v))
            if p == "/api/find":
                try:
                    d = parse_qs(u.query).get("dir", [""])[0]
                    return self._json(200, find_files(d))
                except (ValueError, OSError) as e:
                    return self._err(400, str(e))
            if p == "/api/tests":
                return self._json(200, {"tests": tests.public_list(), "state": runner.snapshot(),
                                        "history": runner.history(100)})
            if p.startswith("/v1/") or p.startswith("/health"):
                return self._proxy("GET", None)
            self._err(404, "not found")

        def do_POST(self):
            if not self._guard():
                return
            raw = self._body()
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self._err(400, "the body is not valid JSON")
            p = urlparse(self.path).path
            if p == "/api/config":
                try:
                    cur = cfg.load_config()
                except (ValueError, OSError):
                    cur = {}
                try:
                    saved = cfg.save_config(dict(cur, **(body.get("values") or {})))
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json(200, {"saved": saved, "values": dict(cfg.defaults(), **saved)})
            if p == "/api/load":
                if runner.snapshot()["running"]:
                    return self._err(409, "tests are running (they use the GPUs); stop them first")
                try:
                    v = cfg.resolve(body.get("settings") or {})
                    _, errs = cfg.validate(v)
                    if errs:
                        raise ValueError("; ".join(errs))
                    eng.load(v)
                except (RuntimeError, ValueError) as e:
                    return self._err(409, str(e))
                return self._json(200, {"ok": True})
            if p == "/api/unload":
                return self._json(200, {"ok": eng.unload()})
            if p == "/api/live":
                code, j = eng.request("POST", "/api/settings", body)
                if code is None:
                    return self._err(503, "the engine is not running (Load it first)")
                return self._json(code, j)
            if p == "/api/tests/run":
                ids = body.get("ids") or []
                st = eng.state()
                if st["engine"] in ("ready", "loading"):
                    if not body.get("unload"):
                        return self._err(409, "the tests load their own copy of the model: unload the engine first",
                                         need_unload=True)
                    eng.unload()
                    # an engine that is shutting down stays listed on the GPUs for a few seconds (freeing its
                    # pinned memory): wait until it is gone before checking for other programs
                    for _ in range(30):
                        time.sleep(1)
                        if not any(g["others"] for g in gpus(set(), max_age=0)):
                            break
                others = sorted({o for g in gpus(set(), max_age=0) for o in g["others"]})
                if others and not body.get("force"):
                    return self._err(409, "other programs are using the GPUs: " + ", ".join(others), gpu_busy=others)
                try:
                    v = cfg.resolve(body.get("settings") or {})
                    runner.start(ids, v)
                except (RuntimeError, ValueError) as e:
                    return self._err(409, str(e))
                return self._json(200, runner.snapshot())
            if p == "/api/tests/stop":
                runner.stop()
                return self._json(200, runner.snapshot())
            if p.startswith("/api/mode") or p.startswith("/v1/"):
                return self._proxy("POST", raw)
            self._err(404, "not found")

        def _proxy(self, method, body):
            """pass the request to the engine; event streams are relayed as they arrive"""
            c = http.client.HTTPConnection("127.0.0.1", eng.port, timeout=3600)
            try:
                c.request(method, self.path, body=body,
                          headers={"Content-Type": "application/json"} if body is not None else {})
                r = c.getresponse()
            except OSError:
                c.close()
                return self._err(503, "the engine is not running (Load it first)")
            try:
                ctype = r.getheader("Content-Type", "application/json")
                if ctype.startswith("text/event-stream"):
                    self.send_response(r.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = r.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    self._send(r.status, r.read(), ctype)
            except OSError:
                pass  # the browser went away (Stop): closing the engine connection ends the generation
            finally:
                c.close()
    return H


def main():
    ap = argparse.ArgumentParser(description="modelator web UI")
    ap.add_argument("--port", type=int, default=None, help="UI port (setting ui_port, default 8093)")
    ap.add_argument("--no-load", action="store_true", help="do not start the engine with the UI")
    ap.add_argument("--mode", default=None, choices=list(cfg.DRAFT_MODES), help="drafting preset for the first load")
    ap.add_argument("--ctx", type=int, default=None, help="context for the first load")
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()
    try:
        v = cfg.resolve()
        cfg_err = None
    except ValueError as e:
        v, cfg_err = cfg.defaults(), str(e)
    ui_port = a.port or v["ui_port"]
    eng = Engine(v["engine_port"])
    runner = tests.Runner()
    sampler = Sampler(eng)

    @atexit.register
    def _stop():
        if eng.alive():
            kill_tree(eng.proc.pid)
        runner.stop()

    over = {}
    if a.mode:
        m = cfg.DRAFT_MODES[a.mode]
        over.update(drafts=m["drafts"], p_draft=m["p_draft"], p_verify=m["p_verify"])
    if a.ctx:
        over["ctx"] = a.ctx
    ready = not cfg_err and all(os.path.exists(cfg.abspath(v[k]) or "?") for k in ("model", "ngram", "engine_dll"))
    if cfg_err:
        print("config error:", cfg_err, flush=True)
    if not a.no_load and ready and not eng.health():
        try:
            eng.load(dict(v, **cfg.validate(over, partial=True)[0]))
        except (RuntimeError, ValueError) as e:
            print("could not start the engine:", e, flush=True)
    elif not ready:
        print("model files or the engine build are not set up yet: open the Setup page", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", ui_port), make_handler(eng, sampler, runner, ui_port))
    url = f"http://127.0.0.1:{ui_port}/"
    print(f"modelator UI on {url} (engine API on http://127.0.0.1:{eng.port}/v1); Ctrl+C stops both", flush=True)
    if a.open:
        if WIN:
            os.startfile(url)
        else:
            import webbrowser
            webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
