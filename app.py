# -*- coding: utf-8 -*-
"""LoRA Studio v2 启动入口。

  python app.py               启动服务并打开浏览器
  python app.py --no-browser  不自动开浏览器
  python app.py --port 8790
"""
from __future__ import annotations

import argparse
import threading
import time
import webbrowser

from lora_studio import __version__, config as C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    cfg = C.load_config()
    C.ensure_example_config()
    host = args.host or cfg.get("server_host", "127.0.0.1")
    port = args.port or int(cfg.get("server_port", 8790))

    url = f"http://{host}:{port}"
    sc = C.scan_models(cfg)
    print(f"LoRA Studio {__version__}  (SD1.5 + SDXL)")
    print(f"  模型目录: {sc['dir']}")
    if sc["models"]:
        for m in sc["models"]:
            print(f"    [{m['family']:<4}] {m['id']}  ({m['kind']}, {m['size_gb']} GB)")
    else:
        print("    （空）先运行 scripts\\download_models.py --list 查看可下载的底模")
    print(f"  自动打标: {'可用 ' + sc['tagger']['id'] if sc['tagger'] else '未安装（download_models.py --set tagger）'}")
    print(f"  打开浏览器: {url}")

    if not args.no_browser:
        def _open():
            time.sleep(1.0)
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=_open, daemon=True).start()

    from server import serve
    serve(host, port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
