# -*- coding: utf-8 -*-
"""本地 Web 服务 v2（stdlib ThreadingHTTPServer，无额外依赖）。

新增：
  * 模型注册表（models/ 自动扫描 SD1.5 / SDXL）
  * POST /api/autotag    WD14 自动打标（写同名 .txt）
  * GET  /api/trigger-md 读取 out/<name>/<name>.md（激活提示词 markdown）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from lora_studio import __version__, config as C, dataset_core, devices, estimator, export_core, tagger  # noqa: E402

WEB_DIR = APP_DIR / "web"

IS_WIN = os.name == "nt"


class Job:
    def __init__(self, kind: str, cmd: list[str], name: str, log_path: Path):
        self.id = f"j{int(time.time())}"
        self.kind = kind
        self.cmd = cmd
        self.name = name
        self.log_path = log_path
        self.state = "running"          # running | done | error | cancelled
        self.rc: int | None = None
        self.started = time.time()
        self.ended: float | None = None
        self.lines: deque[str] = deque(maxlen=4000)
        self.progress: dict = {}
        self.phase = ""
        self.prepared: dict | None = None
        self.export_result: dict | None = None
        self.trigger_md: dict | None = None
        self.model_info: dict | None = None
        self.error = ""
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def add_line(self, line: str) -> None:
        line = line.rstrip("\r\n")
        with self._lock:
            self.lines.append(line)
            try:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:  # noqa: BLE001
                pass
        if line.startswith("@@PROGRESS "):
            try:
                self.progress = json.loads(line[len("@@PROGRESS "):])
            except Exception:  # noqa: BLE001
                pass
        elif line.startswith("@@EVENT "):
            try:
                ev = json.loads(line[len("@@EVENT "):])
            except Exception:  # noqa: BLE001
                return
            t = ev.get("type")
            if t == "phase":
                self.phase = ev.get("name", "")
            elif t == "prepared":
                self.prepared = ev
            elif t == "export_done":
                self.export_result = ev.get("result")
            elif t == "trigger_md":
                self.trigger_md = ev
            elif t == "model":
                self.model_info = ev
            elif t == "error":
                self.error = ev.get("message", "")
            elif t == "done":
                self.phase = "done"

    def snapshot(self) -> dict:
        with self._lock:
            log_tail = list(self.lines)[-160:]
        return {
            "id": self.id, "kind": self.kind, "name": self.name,
            "state": self.state, "rc": self.rc, "phase": self.phase,
            "started": self.started, "ended": self.ended,
            "elapsed": round((self.ended or time.time()) - self.started, 1),
            "progress": self.progress, "prepared": self.prepared,
            "export": self.export_result, "error": self.error,
            "trigger_md": self.trigger_md, "model": self.model_info,
            "log_tail": log_tail, "cmd": self.cmd,
        }


_STATE = {
    "job": None,
}


def _env_for_child() -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    cache = APP_DIR / "cache" / "tmp"
    cache.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(cache)
    env["TMP"] = str(cache)
    env.setdefault("HF_HOME", str(APP_DIR / "cache" / "hf"))
    return env


def _start_job(kind: str, worker_args: list[str], name: str) -> Job:
    if _STATE["job"] is not None and _STATE["job"].state == "running":
        raise RuntimeError("已有任务在运行，请等待结束或先取消")
    logs = C.logs_dir()
    log_path = logs / f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    cmd = [sys.executable, "-u", str(APP_DIR / "train_worker.py")] + worker_args
    job = Job(kind, cmd, name, log_path)
    _STATE["job"] = job
    creation = 0x08000000 if IS_WIN else 0   # CREATE_NO_WINDOW
    proc = subprocess.Popen(
        cmd, cwd=str(APP_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        env=_env_for_child(), creationflags=creation)
    job.proc = proc

    def reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                job.add_line(line)
        except Exception:  # noqa: BLE001
            pass
        rc = proc.wait()
        job.rc = rc
        job.ended = time.time()
        if job.state == "cancelled":
            pass
        elif rc == 0:
            job.state = "done"
        else:
            job.state = "error"
            if not job.error:
                job.error = f"进程退出码 {rc}"

    threading.Thread(target=reader, daemon=True).start()
    return job


# --------------------------------------------------------------------------- #
# 文件夹选择（tkinter 在子进程里弹原生窗口）
# --------------------------------------------------------------------------- #
_TK_SNIPPET = r"""
import sys
try:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes('-topmost', True)
    except Exception:
        pass
    p = filedialog.askdirectory(title='选择训练素材文件夹')
    sys.stdout.write(p or '')
except Exception as e:
    sys.stderr.write(str(e))
    sys.exit(1)
"""


def pick_folder_dialog(timeout: int = 600) -> str:
    creation = 0x08000000 if IS_WIN else 0
    env = _env_for_child()
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run([sys.executable, "-c", _TK_SNIPPET], capture_output=True,
                       timeout=timeout, env=env, creationflags=creation)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or b"").decode("utf-8", "replace")[:200] or "无法打开文件夹选择窗口")
    return p.stdout.decode("utf-8", "replace").strip()


def browse(folder: str) -> dict:
    if not folder:
        folder = str(Path.home())
    p = Path(folder)
    if not p.is_dir():
        p = p.parent if p.parent.is_dir() else Path.home()
    dirs = []
    try:
        for e in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if e.is_dir() and not e.name.startswith("."):
                dirs.append({"name": e.name, "path": str(e)})
    except Exception:  # noqa: BLE001
        pass
    parent = str(p.parent) if p.parent != p else ""
    return {"folder": str(p), "parent": parent, "dirs": dirs[:200]}


def make_thumb(path: str, size: int = 168) -> bytes:
    from PIL import Image
    import io
    p = Path(path)
    if p.suffix.lower() not in dataset_core.IMG_EXTS or not p.is_file():
        raise ValueError("不是图片文件")
    with Image.open(p) as im:
        im = im.convert("RGB")
        im.thumbnail((size * 2, size * 2))
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        return buf.getvalue()


# --------------------------------------------------------------------------- #
# 参数整理
# --------------------------------------------------------------------------- #
def _train_defaults(cfg: dict) -> dict:
    t = cfg.get("train", {})
    c = cfg.get("caption", {})
    return {
        "family": t.get("family", "sd15"),
        "rank": t.get("rank", 16), "alpha": t.get("alpha", 16),
        "lr": t.get("lr", 1e-4), "repeats": t.get("repeats", 10),
        "epochs": t.get("epochs", 5), "resolution": t.get("resolution", 512),
        "save_every": t.get("save_every", 200), "log_every": t.get("log_every", 20),
        "grad_checkpoint": t.get("grad_checkpoint", True),
        "target_steps": t.get("target_steps", 1200),
        "trigger": c.get("trigger", ""), "template": c.get("template", "a photo of {trigger}, high quality"),
        "caption_mode": c.get("mode", "auto"),
        "tagger_threshold": cfg.get("tagger", {}).get("threshold", 0.35),
    }


def build_worker_args(body: dict, cfg: dict, prepare_only: bool = False) -> list[str]:
    name = str(body.get("name") or "").strip()
    if not name:
        raise ValueError("请填写输出名称")
    if any(ch in name for ch in '\\/:*?"<>|') or name.startswith("."):
        raise ValueError("输出名称不能包含 \\ / : * ? \" < > | 等字符")
    t = _train_defaults(cfg)
    g = lambda k, d=None: body.get(k, t.get(k, d))  # noqa: E731

    model_ref = str(body.get("model") or "").strip()
    family = str(body.get("family") or "auto")
    m = C.find_model(cfg, model_ref) if model_ref else None
    if m is None:
        sc = C.scan_models(cfg)
        want = None if family in ("", "auto") else family
        cands = [x for x in sc["models"] if want is None or x["family"] == want]
        if not cands:
            raise ValueError("没有可用底模：先运行 scripts\\download_models.py（--set sd15 / --set sdxl-base / --set animagine）")
        m = cands[0]
    fam = m["family"]

    args = [
        "--name", name,
        "--family", fam,
        "--model", m["id"],
        "--backend", str(body.get("backend") or cfg.get("default_backend", "xpu")),
        "--dtype", str(body.get("dtype") or cfg.get("default_dtype", "auto")),
        "--trigger", str(g("trigger") or ""),
        "--negative", str(body.get("negative") or ""),
        "--caption-mode", str(g("caption_mode") or "auto"),
        "--template", str(g("template") or "a photo of {trigger}, high quality"),
        "--resolution", str(int(body.get("resolution") or (1024 if fam == "sdxl" else 512))),
        "--repeats", str(max(1, int(g("repeats", 10)))),
        "--epochs", str(max(1, int(g("epochs", 5)))),
        "--rank", str(max(1, int(g("rank", 16)))),
        "--alpha", str(int(g("alpha", 16) or 0)),
        "--lr", str(float(g("lr", 1e-4))),
        "--threads", str(int(cfg.get("threads_cpu", 10) or 10)),
        "--log-every", str(max(1, int(g("log_every", 20)))),
        "--save-every", str(max(0, int(g("save_every", 200)))),
    ]
    if body.get("vae"):
        args += ["--vae", str(body["vae"])]
    manual = body.get("manual_steps")
    if manual not in (None, "", 0, "0"):
        args += ["--steps", str(max(1, int(manual)))]
    if not bool(g("grad_checkpoint", True)):
        args.append("--no-grad-checkpoint")
    if body.get("resume"):
        args += ["--resume", str(body["resume"])]
        if body.get("total_steps"):
            args += ["--total-steps", str(int(body["total_steps"]))]
    if body.get("skip_prepare"):
        args.append("--skip-prepare")
    else:
        src = str(body.get("folder") or "").strip()
        if not src or not Path(src).is_dir():
            raise ValueError("请选择有效的训练素材文件夹")
        args += ["--src", src]
    if prepare_only:
        args.append("--prepare-only")
    if body.get("no_export"):
        args.append("--no-export")
    return args


# --------------------------------------------------------------------------- #
# HTTP Handler
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = f"LoRAStudio/{__version__}"

    def log_message(self, fmt, *args):  # 静音
        pass

    # ---------- helpers ----------
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:  # noqa: BLE001
            pass

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _err(self, msg: str, code: int = 400) -> None:
        self._json({"ok": False, "error": msg}, code)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8-sig"))   # 容忍 UTF-8 BOM（PowerShell 写文件常带）
        except Exception:  # noqa: BLE001
            return {}

    def do_OPTIONS(self):  # noqa: N802
        self._send(204, b"", "text/plain")

    # ---------- GET ----------
    def do_GET(self):  # noqa: N802
        try:
            u = urllib.parse.urlparse(self.path)
            path = u.path
            q = urllib.parse.parse_qs(u.query)
            if path in ("/", "/index.html"):
                f = WEB_DIR / "index.html"
                if not f.exists():
                    return self._err("web/index.html 缺失", 500)
                return self._send(200, f.read_bytes(), "text/html; charset=utf-8")
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            if path == "/api/state":
                return self._json(self._state())
            if path == "/api/models":
                return self._json({"ok": True, **C.scan_models(C.load_config())})
            if path == "/api/job":
                j = _STATE["job"]
                return self._json({"ok": True, "job": j.snapshot() if j else None})
            if path == "/api/thumb":
                p = (q.get("path") or [""])[0]
                try:
                    data = make_thumb(p)
                    return self._send(200, data, "image/jpeg")
                except Exception as e:  # noqa: BLE001
                    return self._err(str(e), 404)
            if path == "/api/env":
                return self._json({"ok": True, "env": devices.probe_environment(refresh=True)})
            if path == "/api/trigger-md":
                name = (q.get("name") or [""])[0].strip()
                if not name or any(ch in name for ch in '\\/:*?"<>|'):
                    return self._err("缺少或非法 name")
                md = C.outputs_dir() / name / f"{name}.md"
                if not md.exists():
                    return self._err("还没有生成提示词 md（训练完成后自动生成）", 404)
                return self._json({"ok": True, "name": name, "path": str(md),
                                   "content": md.read_text(encoding="utf-8")})
            return self._err("not found", 404)
        except Exception as e:  # noqa: BLE001
            return self._err(f"{type(e).__name__}: {e}", 500)

    # ---------- POST ----------
    def do_POST(self):  # noqa: N802
        try:
            u = urllib.parse.urlparse(self.path)
            path = u.path
            body = self._read_json()
            if path == "/api/pick-folder":
                try:
                    p = pick_folder_dialog()
                    return self._json({"ok": True, "path": p})
                except Exception as e:  # noqa: BLE001
                    return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"})
            if path == "/api/browse":
                return self._json({"ok": True, **browse(str(body.get("folder") or ""))})
            if path == "/api/scan":
                folder = str(body.get("folder") or "").strip()
                res = dataset_core.scan_folder(folder)
                return self._json({"ok": True, **res})
            if path == "/api/estimate":
                res = estimator.estimate(body, devices.probe_environment())
                return self._json({"ok": True, "estimate": res})
            if path == "/api/autotag":
                return self._handle_autotag(body)
            if path == "/api/start":
                return self._handle_start(body)
            if path == "/api/cancel":
                return self._handle_cancel()
            if path == "/api/export":
                name = str(body.get("name") or "").strip()
                if not name:
                    return self._err("缺少 name")
                work = C.outputs_dir() / name
                res = export_core.export_all(work, name, body.get("ckpt") or None)
                return self._json({"ok": True, "result": res})
            return self._err("not found", 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._err(f"{type(e).__name__}: {e}", 500)

    # ---------- handlers ----------
    def _handle_autotag(self, body: dict) -> None:
        folder = str(body.get("folder") or "").strip()
        if not folder or not Path(folder).is_dir():
            return self._err("请先选择有效的素材文件夹")
        cfg = C.load_config()
        trigger = str(body.get("trigger") or "")
        threshold = float(body.get("threshold") or cfg.get("tagger", {}).get("threshold", 0.35))
        overwrite = bool(body.get("overwrite"))
        try:
            res = tagger.autotag_folder(folder, trigger=trigger, threshold=threshold,
                                        overwrite=overwrite, models_dir=C.models_dir(cfg))
            return self._json({"ok": True, **res})
        except FileNotFoundError as e:
            return self._err(str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._err(f"{type(e).__name__}: {e}")

    def _state(self) -> dict:
        cfg = C.load_config()
        env = devices.probe_environment()
        sc = C.scan_models(cfg)
        outputs = []
        try:
            for d in sorted(C.outputs_dir().iterdir()):
                if d.is_dir() and (d / "adapter").exists():
                    cks = sorted([p.name for p in d.glob("ckpt-*")], key=lambda s: s)
                    outputs.append({"name": d.name, "ckpts": cks[-3:],
                                    "has_export": (d / "export").exists(),
                                    "has_md": (d / f"{d.name}.md").exists()})
        except Exception:  # noqa: BLE001
            pass
        datasets = []
        try:
            for d in sorted(C.datasets_dir().iterdir()):
                if d.is_dir() and (d / "dataset").exists():
                    rep = d / "dataset" / "report.json"
                    n = 0
                    if rep.exists():
                        try:
                            n = json.loads(rep.read_text(encoding="utf-8")).get("n_images", 0)
                        except Exception:  # noqa: BLE001
                            pass
                    datasets.append({"name": d.name, "images": n})
        except Exception:  # noqa: BLE001
            pass
        j = _STATE["job"]
        return {
            "ok": True, "version": __version__,
            "app_dir": str(APP_DIR),
            "config": {
                "default_backend": cfg.get("default_backend", "xpu"),
                "default_dtype": cfg.get("default_dtype", "auto"),
                "threads_cpu": cfg.get("threads_cpu", 10),
                "models_dir": str(C.models_dir(cfg)),
                **{"train": _train_defaults(cfg)},
            },
            "models": sc["models"], "vaes": sc["vaes"], "tagger": sc["tagger"],
            "models_dir": sc["dir"],
            "env": env,
            "nvidia_smi": devices.has_nvidia_smi(),
            "job": j.snapshot() if j else None,
            "outputs": outputs, "datasets": datasets,
        }

    def _handle_start(self, body: dict) -> None:
        cfg = C.load_config()
        backend = str(body.get("backend") or cfg.get("default_backend", "xpu"))
        ok, reason = devices.backend_available(backend)
        if not ok:
            return self._json({"ok": False, "error": f"设备后端 {backend} 不可用：{reason}"})
        prepare_only = bool(body.get("prepare_only"))
        try:
            args = build_worker_args(body, cfg, prepare_only=prepare_only)
        except Exception as e:  # noqa: BLE001
            return self._json({"ok": False, "error": str(e)})
        kind = "prepare" if prepare_only else "train"
        try:
            job = _start_job(kind, args, str(body.get("name") or ""))
        except Exception as e:  # noqa: BLE001
            return self._json({"ok": False, "error": str(e)})
        return self._json({"ok": True, "job_id": job.id, "log": str(job.log_path)})

    def _handle_cancel(self) -> None:
        j = _STATE["job"]
        if not j or not j.proc or j.state != "running":
            return self._json({"ok": False, "error": "没有正在运行的任务"})
        j.state = "cancelled"
        try:
            if IS_WIN:
                subprocess.run(["taskkill", "/PID", str(j.proc.pid), "/T", "/F"],
                               capture_output=True, timeout=10)
            else:
                j.proc.terminate()
        except Exception:  # noqa: BLE001
            try:
                j.proc.kill()
            except Exception:  # noqa: BLE001
                pass
        j.ended = time.time()
        return self._json({"ok": True})


def serve(host: str = "127.0.0.1", port: int = 8790) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"LoRA Studio {__version__} -> http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
