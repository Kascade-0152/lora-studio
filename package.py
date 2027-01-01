# -*- coding: utf-8 -*-
"""把 LoRA Studio 打成便于分发的 zip（不含模型 / 虚拟环境 / 输出）。

  python package.py                      # dist/lora-studio-<ver>.zip
  python package.py --out path.zip

打包内容：app.py / server.py / train_worker.py / lora_studio/ / web/ / setup/ / scripts/ /
          start.bat / config.example.json / README.md / LICENSE / THIRD_PARTY_NOTICES.md / .gitignore
不包含：.venv、models/、data/、out/、logs/、cache/、dist/、config.json、__pycache__
（模型用 scripts\\download_models.py 从官方地址下载）
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from lora_studio import __version__  # noqa: E402

INCLUDE = [
    "app.py", "server.py", "train_worker.py", "package.py",
    "start.bat", "start.sh", "config.example.json", "README.md", "LICENSE",
    "THIRD_PARTY_NOTICES.md", ".gitignore",
    "lora_studio", "web", "setup", "scripts",
]
SKIP_PARTS = {"__pycache__", ".venv", "data", "out", "logs", "cache", "dist",
              "models", "config.json", ".git"}


def _iter_files(root: Path):
    for item in INCLUDE:
        p = root / item
        if p.is_file():
            yield p, p.relative_to(root)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not any(part in SKIP_PARTS for part in f.parts):
                    if f.suffix in (".pyc", ".pyo", ".log"):
                        continue
                    yield f, f.relative_to(root)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    name = f"lora-studio-{__version__}"
    out = Path(args.out) if args.out else APP_DIR / "dist" / f"{name}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f, rel in _iter_files(APP_DIR):
            z.write(f, f"{name}/{rel.as_posix()}")
            count += 1
    print(f"打包完成: {out}  ({count} 个文件, {out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
